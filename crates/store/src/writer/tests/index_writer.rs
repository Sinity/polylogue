use super::*;
use crate::fixture::writer::{WriterArchive, prose, sid, step};
use polylogue_model::missing::{Missing, MissingKind};
use polylogue_sources::chain_names::EarlierRows;

/// The private index follows the same committed inputs and authored rows as
/// the serving writer. Its lifetime and flush are independent of capture.
#[test]
fn another_index_follows_the_existing_archive_writer() {
    let mut fixture = WriterArchive::new();
    fixture.write("before", prose("before", 1, 1, "captured before startup"));
    let archive_sender = fixture.writer.archive().clone();
    let before = archive_sender.committed_position();

    let candidate = IndexWriter::start(
        &fixture.archive,
        fixture.archive.prepare_replacement().unwrap(),
        archive_sender.commit_reader(),
        crate::completion::CommitEvents::default(),
        true,
    )
    .unwrap();

    let wait_for = |position| {
        let published = &candidate.queue.published;
        let (state, _) = published
            .changed
            .wait_timeout_while(
                published.state.locked(),
                std::time::Duration::from_secs(30),
                |state| !state.position.index_covers(&position),
            )
            .unwrap();
        assert!(state.position.index_covers(&position));
    };
    wait_for(before);
    fixture.write("during", prose("during", 1, 2, "captured while building"));
    fixture.note("tag", Some("during"), None, "session:claude-code:during");
    let during = archive_sender.committed_position();
    assert!(during.inputs > before.inputs);
    assert!(during.authored > before.authored);
    wait_for(during);

    let serving = fixture.reads().unwrap();
    let selected = serving.reader().unwrap();
    let session = sid("during");
    assert_eq!(selected.messages(&session, false).unwrap().len(), 1);
    assert!(selected.item_state(&session).unwrap().unwrap().entries > 0);
    let private = candidate.queue.read_pool(1, 8 << 20).unwrap();
    let reader = private.reader().unwrap();
    assert_ne!(
        reader.index_identity().unwrap(),
        selected.index_identity().unwrap()
    );
    assert!(reader.messages(&session, false).unwrap().is_empty());
    assert!(
        index_position(reader.conn().unwrap())
            .unwrap()
            .index_covers(&during)
    );

    let contracts = [crate::ParserContract::Expected {
        origin: "claude-code".into(),
        version: "synthetic=2".into(),
    }];
    let files = |missing: Vec<Missing>| {
        missing
            .into_iter()
            .filter(|item| item.origin.is_some())
            .collect::<Vec<_>>()
    };
    let current_counts = files(selected.missing(&contracts).unwrap());
    assert_eq!(
        current_counts,
        [Missing::files(
            MissingKind::FilesReadAgain,
            "claude-code",
            2
        )]
    );
    assert_eq!(
        files(reader.missing(&contracts).unwrap()),
        [Missing::files(MissingKind::FilesNotRead, "claude-code", 2)]
    );
    assert_eq!(
        files(selected.missing_during_catch_up(&contracts).unwrap()),
        current_counts
    );
    drop(reader);

    // Replay the existing bytes into the private index. Its resulting
    // summaries and content commits belong to that index alone.
    let source = selected.latest_chain("input-during").unwrap().unwrap();
    let mut parsed = step(
        "input-during",
        "claude-code",
        "/p/during",
        Output {
            sessions: vec![Session::new(session.clone(), SessionKind::Main)],
            messages: vec![row(
                0,
                text_message("replayed", "during", Role::User, "replayed text", None),
            )],
            ..Output::default()
        },
        0,
        source.stored - 1,
    );
    parsed.observation = None;
    parsed.change = Change::Reparse {
        chain: source.chain,
    };
    assert!(fixture.writer.flush().unwrap().errors.is_empty());
    let serving_events = fixture.writer.completion_commits();
    let candidate_events = candidate.queue.commits.locked().subscribe();
    let mut writer = fixture.writer.sender();
    writer.index = candidate.queue.clone();
    // Both writers hold the same archive. Only the candidate can
    // consume a checkpoint from its own empty generation.
    let base = private
        .reader()
        .unwrap()
        .parse_checkpoint(
            &parsed.input,
            source.chain,
            parsed.length,
            &parsed.parse[0].parse_version,
        )
        .unwrap();
    let wrong = fixture
        .writer
        .enqueue_parse(
            parsed.clone().parsed(base.clone()),
            Vec::new(),
            Waits::Reader,
        )
        .unwrap();
    assert!(matches!(
        wrong.recv().unwrap(),
        Err(StoreError::SourceChanged(_))
    ));
    writer
        .enqueue_parse(parsed.parsed(base), Vec::new(), Waits::Reader)
        .unwrap()
        .recv()
        .unwrap()
        .unwrap();
    assert!(writer.flush_rows().unwrap().errors.is_empty());
    let reader = private.reader().unwrap();
    let checkpoint = reader.chain_state("input-during", source.chain).unwrap();
    let mut names = writer
        .chain_rows(
            "input-during",
            source.chain,
            checkpoint.version().unwrap(),
            checkpoint.parsed_to(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        names
            .latest_opened(&session)
            .unwrap()
            .unwrap()
            .native()
            .as_str(),
        "replayed"
    );
    drop(names);
    assert!(candidate_events.try_recv().unwrap().content);
    assert!(matches!(
        serving_events.try_recv(),
        Err(TryRecvError::Empty)
    ));
    drop(reader);
    drop((private, writer));
    drop(candidate);

    // The serving summary worker still answers after the other writer stops.
    selected
        .index_files()
        .unwrap()
        .summaries
        .ask(session)
        .unwrap()
        .wait(selected.limit(), fixture.archive.stop())
        .unwrap();

    fixture.write(
        "after",
        prose("after", 1, 3, "captured after stopping the candidate"),
    );
    assert!(archive_sender.committed_position().inputs > during.inputs);
}

fn checkpoint(w: &TestArchive, reading: &Batch) -> ParseCheckpoint {
    let reads = w.writer.read_pool(1, 8 << 20).unwrap();
    reads
        .reader()
        .unwrap()
        .parse_checkpoint(
            &reading.input,
            1,
            reading.length,
            &reading.parse[0].parse_version,
        )
        .unwrap()
}

fn commit_part(w: &TestArchive, reading: Batch, base: ParseCheckpoint) -> Result<ParseCheckpoint> {
    w.writer
        .enqueue_parse(reading.parsed(base), vec![], Waits::Nobody)?
        .recv_timeout(std::time::Duration::from_secs(30))
        .unwrap()
}

#[test]
fn publication_rollback_rejects_suffix_when_counter_and_offset_repeat() {
    use crate::fault::{self, Action};
    let w = test_archive();
    let mut prefix = w
        .commit_source(batch("retry", Route::Live, 0, vec![], &[]), &SOURCE_RECORD)
        .unwrap();
    let mut suffix = prefix.clone();
    prefix.parse[0].parsed_upto = 50;
    prefix.parse[0].at_end = false;
    suffix.parse[0].reset = false;
    suffix.parse[0].start = 50;
    let base = checkpoint(&w, &prefix);
    assert_eq!(base.parsed_to(), 0);
    let (signal, cue) = crossbeam_channel::bounded(1);
    w.writer.wake_catch_up(signal);
    fault::arm("write.batch_commit", "", Action::Fail, 0, 1);
    let lost = commit_part(&w, prefix.clone(), base.clone()).unwrap();
    assert_eq!(lost.parsed_to(), 50);
    assert!(!w.writer.flush_rows().unwrap().errors.is_empty());
    fault::clear();
    cue.recv_timeout(std::time::Duration::from_secs(10))
        .unwrap();
    assert!(matches!(
        lost.receipt().unwrap().outcome(),
        Some(PublicationOutcome::RolledBack(_))
    ));
    assert_eq!(checkpoint(&w, &prefix).parsed_to(), 0);
    let actual = commit_part(&w, prefix, base).unwrap();
    assert!(lost.state.is_some());
    assert_eq!(lost.state, actual.state);
    assert!(matches!(
        commit_part(&w, suffix.clone(), lost),
        Err(StoreError::SourceChanged(_))
    ));
    let last = commit_part(&w, suffix, actual).unwrap();
    assert_eq!(last.parsed_to(), 100);
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    assert!(matches!(
        last.receipt().unwrap().outcome(),
        Some(PublicationOutcome::Visible)
    ));
    let pool = w.writer.read_pool(1, 8 << 20).unwrap();
    assert_eq!(
        pool.reader()
            .unwrap()
            .chain_state("retry", 1)
            .unwrap()
            .parsed_to(),
        100
    );
}

/// An export's parse goes on only after the deliveries it has committed of
/// the same bytes: one sent again, one that leaves another out and one of
/// another length are refused and change nothing.
#[test]
fn an_export_delivery_is_written_only_after_the_one_before_it() {
    let w = test_archive();
    let input = blake3::hash(&SOURCE_RECORD).to_string();
    let deliver = |number: u64, at_end: bool| {
        let id = format!("m{number}");
        let message = text_message(&id, "s", Role::User, "text", None);
        let mut export = batch(&input, Route::Export, 0, vec![row(0, message)], &["s"]);
        let part = &mut export.parse[0];
        if !at_end {
            (part.parsed_upto, part.at_end) = (0, false);
        }
        (part.delivery, part.reset) = (Some(number), number == 0);
        w.commit_source(export, &SOURCE_RECORD).unwrap()
    };
    let pool = ReadPool::open(&w.archive).unwrap();
    let state = || pool.reader().unwrap().chain_state(&input, 1).unwrap();
    let length = SOURCE_RECORD.len() as u64;
    let refused = |number, at_end| {
        let before = state();
        let answer = w.store_reading(deliver(number, at_end), None);
        assert!(
            matches!(answer, Err(StoreError::StalePart { .. })),
            "{number}: {answer:?}"
        );
        assert_eq!(state(), before, "{number}");
    };
    refused(1, false);
    w.store_reading(deliver(0, false), None).unwrap();
    refused(2, false);
    w.store_reading(deliver(1, false), None).unwrap();
    refused(1, false);
    refused(3, true);
    assert_eq!((state().parsed_to(), state().deliveries(length)), (0, 2));
    // The same items of a longer export can be in another order.
    assert_eq!(state().deliveries(length + 1), 0);

    w.store_reading(deliver(2, true), None).unwrap();
    assert_eq!((state().parsed_to(), state().resume()), (length, None));
    refused(2, true);
    let messages = pool.reader().unwrap().messages(&sid("s"), false).unwrap();
    assert_eq!(messages.len(), 3);
}

#[test]
fn publication_lost_reply_and_equal_cursor_replacement_cannot_reapply_old_work() {
    let w = test_archive();
    let reading = |text| {
        batch(
            "reply",
            Route::Live,
            0,
            vec![row(10, text_message("m", "reply", Role::User, text, None))],
            &["reply"],
        )
    };
    let mut replacement = Replacement::new().unwrap();
    replacement
        .push(reading("replacement").parse.remove(0))
        .unwrap();
    let reading = w
        .commit_source(reading("original"), &SOURCE_RECORD)
        .unwrap();
    // Source commit has its own write in the report. Isolate the
    // index unit whose acknowledgement the caller loses.
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    let initial = checkpoint(&w, &reading);
    drop(
        w.writer
            .enqueue_parse(
                reading.clone().parsed(initial.clone()),
                vec![],
                Waits::Reader,
            )
            .unwrap(),
    );
    let written = w.writer.flush_rows().unwrap();
    assert!(written.errors.is_empty(), "{written:?}");
    assert_eq!((written.batches, written.messages), (1, 1));
    let pool = w.writer.read_pool(1, 8 << 20).unwrap();
    let original = pool.reader().unwrap().chain_state("reply", 1).unwrap();
    assert_eq!(original.parsed_to(), 100);
    assert_eq!(texts(&w, "reply"), ["original"]);
    let old = checkpoint(&w, &reading);
    assert_eq!(old.parsed_to(), 100);
    assert!(matches!(
        commit_part(&w, reading.clone(), initial),
        Err(StoreError::SourceChanged(_))
    ));
    assert!(old.current(&pool.reader().unwrap()).unwrap());
    assert_eq!(w.writer.flush_rows().unwrap().batches, 0);
    w.writer
        .replace_chain(reading.input.clone(), 1, 100, replacement)
        .unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(reader.chain_state("reply", 1).unwrap(), original);
    assert!(!old.current(&reader).unwrap());
    drop(reader);
    assert!(matches!(
        commit_part(&w, reading, old),
        Err(StoreError::SourceChanged(_))
    ));
    assert_eq!(texts(&w, "reply"), ["replacement"]);
}
