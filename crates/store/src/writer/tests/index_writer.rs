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

    let directory = tempfile::tempdir_in(&fixture.archive.root).unwrap();
    let path = directory.path().join("index.db");
    let conn = Connection::open(&path).unwrap();
    crate::schema::ensure_index(&conn).unwrap();
    crate::archive::index_instance::rotate(&conn).unwrap();
    drop(conn);
    let candidate = IndexWriter::start(
        &fixture.archive,
        fixture.archive.index_files_at(&path).unwrap(),
        archive_sender.commit_reader(),
        crate::completion::CommitEvents::default(),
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
    writer.send(parsed).unwrap();
    assert!(writer.flush_rows().unwrap().errors.is_empty());
    let reader = private.reader().unwrap();
    assert!(reader.item_state(&session).unwrap().unwrap().entries > 0);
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
