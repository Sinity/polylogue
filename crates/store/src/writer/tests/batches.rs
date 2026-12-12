//! The index writer's open batch (docs/architecture.md, index commits):
//! what a reader sees of it, what commits it, and what a batch that does
//! not commit leaves.
use super::*;
use crate::fault::{self, Action};
use crate::staging::PreparedBatch;
use std::collections::BTreeMap;
use std::time::Duration;

fn group(w: &TestArchive, inputs: &[&str]) -> Vec<PreparedBatch> {
    inputs
        .iter()
        .map(|input| {
            let mut batch = batch(
                input,
                Route::Live,
                0,
                vec![row(0, text_message(input, input, Role::User, input, None))],
                &[input],
            );
            let bytes: Vec<u8> = input.bytes().cycle().take(100).collect();
            let (blob, file) = w.archive.prepare_blob(&bytes).unwrap();
            batch.new_blob = Some(blob);
            PreparedBatch {
                batch,
                files: file.into_iter().collect(),
            }
        })
        .collect()
}

/// Every message a reader sees, by session.
fn read(w: &TestArchive) -> BTreeMap<String, Vec<String>> {
    let conn = crate::archive::open_read(&w.archive.paths.index_db()).unwrap();
    let mut seen = BTreeMap::<String, Vec<String>>::new();
    let rows: Vec<(String, String)> = conn
        .prepare(
            "SELECT s.native_id, m.id FROM message m JOIN session s ON s.pk = m.session_pk
             ORDER BY s.native_id, m.session_order",
        )
        .unwrap()
        .query_map([], |r| <(String, String)>::try_from(r))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    for (session, message) in rows {
        seen.entry(session).or_default().push(message);
    }
    seen
}

/// Each session's commit number and each input's parsed length, as a
/// reader sees them.
fn positions(w: &TestArchive) -> (BTreeMap<String, i64>, BTreeMap<String, i64>) {
    let conn = crate::archive::open_read(&w.archive.paths.index_db()).unwrap();
    let pairs = |sql: &str| -> BTreeMap<String, i64> {
        conn.prepare(sql)
            .unwrap()
            .query_map([], |r| <(String, i64)>::try_from(r))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap()
    };
    (
        pairs("SELECT native_id, commit_number FROM session"),
        pairs(
            "SELECT i.id, p.parsed_length FROM parse_state p JOIN input_key i ON i.pk = p.input_pk",
        ),
    )
}

#[test]
fn archive_admission_returns_while_the_index_commit_is_held() {
    let w = test_archive();
    let sender = w.writer.sender();
    let mut original = group(&w, &["accepted-input"]);
    original[0].batch.parse.clear();

    // In the same writer, hold the transaction of a different input.
    fault::arm("write.index_commit", "", Action::Hold, 0, 1);
    let unrelated = sender
        .enqueue_group(group(&w, &["unrelated"]), Waits::Nobody)
        .unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(30)));
    let (sent, received) = std::sync::mpsc::sync_channel(1);
    let ready = std::thread::spawn(move || sent.send(sender.admit_group(original)).unwrap());
    let result = received.recv_timeout(Duration::from_secs(5));
    let index_was_held = fault::held();
    fault::release();
    ready.join().unwrap();

    let result = result
        .expect("the archive receipt waited for the unrelated index commit")
        .unwrap();
    assert!(index_was_held);
    assert!(result.position.inputs > 0);
    assert_eq!(result.outcome.len(), 1);
    let accepted = result.outcome.into_iter().next().unwrap().unwrap();
    assert_eq!(accepted.input, "accepted-input");
    let stored = w
        .archive
        .stored_chain(&accepted.input, accepted.chain, 100)
        .unwrap();
    assert_eq!(accepted.length, stored.length);
    unrelated.recv_timeout(Duration::from_secs(30)).unwrap();
    fault::clear();
}

#[test]
fn a_live_group_commits_the_catch_up_batch_it_arrives_in() {
    let w = test_archive();
    let sender = w.writer.sender();
    // Hold the writer after the catch-up rows have been written into its
    // open transaction. The capture thread can combine separate groups.
    fault::arm("write.index_commit", "", Action::Hold, 0, 1);
    let catch_up = sender
        .enqueue_group(group(&w, &["old-1", "old-2"]), Waits::Nobody)
        .unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(30)));
    assert_eq!(
        read(&w),
        BTreeMap::new(),
        "a reader sees nothing of the open batch"
    );
    // A live group arrives behind them while catch-up groups keep coming,
    // which would hold the batch open for more. Its answer means its rows
    // are readable, and it brings the catch-up groups written before it
    // along.
    let live = sender.enqueue_live_group(group(&w, &["live"])).unwrap();
    sender.capture.wait_handed_on();
    let stop = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for n in 0.. {
                if stop.load(std::sync::atomic::Ordering::Acquire) {
                    break;
                }
                let name = format!("more-{n}");
                drop(sender.enqueue_group(group(&w, &[name.as_str()]), Waits::Nobody));
                std::thread::sleep(Duration::from_millis(5));
            }
        });
        fault::release();
        let answered = live.recv_timeout(Duration::from_secs(10));
        stop.store(true, std::sync::atomic::Ordering::Release);
        for result in answered.expect("answered while catch-up groups still arrive") {
            result.unwrap();
        }
    });
    fault::clear();
    let seen = read(&w);
    for input in ["live", "old-1", "old-2"] {
        assert_eq!(
            seen.get(input),
            Some(&vec![format!("claude-code:{input}")]),
            "{seen:?}"
        );
    }
    for result in catch_up.try_recv().expect("answered by then") {
        result.unwrap();
    }
}

#[test]
fn background_counts_read_committed_branch_marks() {
    let w = test_archive();
    let sender = w.writer.sender();
    // Keep the automatically scheduled summaries from taking this session.
    // Run the same background pass below, with its writes going through the
    // real writer queue and an unrelated catch-up group ahead of its marks.
    let pause = sender.pause_summary_for_test();
    let message = |id, parent| {
        let mut message = text_message(id, "branched", Role::User, id, None);
        message.parent = parent;
        row(0, message)
    };
    let root = MessageId::parse("claude-code:root").unwrap();
    let mut branched = batch(
        "branched",
        Route::Live,
        0,
        vec![
            message("root", None),
            message("active", Some(root.clone())),
            message("abandoned", Some(root)),
        ],
        &["branched"],
    );
    branched.parse[0].output.events.push(
        polylogue_model::Event {
            session: Some(sid("branched")),
            kind: "active_leaf".into(),
            at: None,
            at_quality: polylogue_model::TimeQuality::Unknown,
            at_precision: None,
            at_until: None,
            after: Some(MessageId::parse("claude-code:active").unwrap()),
            range: None,
            data: Json::Null,
        }
        .into(),
    );
    w.store_reading(branched, Some(&SOURCE_RECORD)).unwrap();
    pause.wait().unwrap();

    let unrelated = batch(
        "unrelated",
        Route::Live,
        0,
        vec![row(
            0,
            text_message("unrelated", "unrelated", Role::User, "catch-up", None),
        )],
        &["unrelated"],
    );
    let mut unrelated = Some(w.commit_source(unrelated, &SOURCE_RECORD).unwrap());
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    let read = crate::archive::open_read(&w.archive.index_db()).unwrap();
    crate::summary::Pass::for_archive(&w.archive)
        .run(
            &read,
            &mut |write| {
                if let Some(catch_up) = unrelated.take() {
                    // The writer takes this step next, after writing the
                    // catch-up group into its still-open transaction.
                    struct Release;
                    impl Drop for Release {
                        fn drop(&mut self) {
                            fault::release();
                        }
                    }
                    fault::arm("write.index_commit", "", Action::Hold, 0, 1);
                    let release = Release;
                    sender.send(catch_up)?;
                    assert!(fault::wait_held_within(Duration::from_secs(30)));
                    let (reply, received) = std::sync::mpsc::sync_channel(1);
                    sender
                        .index
                        .send(IndexWriterMessage::SummaryWrite(
                            Box::new(write),
                            false,
                            reply,
                        ))
                        .unwrap();
                    drop(release);
                    return received.recv_timeout(Duration::from_secs(30)).unwrap();
                }
                sender
                    .index
                    .ask(|reply| IndexWriterMessage::SummaryWrite(Box::new(write), false, reply))
            },
            &|| false,
            false,
            &mut || Ok(()),
        )
        .unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    fault::clear();
    let state = read
        .query_row(
            "SELECT s.message_count,
                    (SELECT count(*) FROM message m WHERE m.session_pk=s.pk AND m.on_active_path=1),
                    (SELECT count(*) FROM summary_pending d WHERE d.session_pk=s.pk)
             FROM session s WHERE s.id='claude-code:branched'",
            [],
            |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, i64>(2)?,
                ))
            },
        )
        .unwrap();
    assert_eq!(state, (2, 2, 0), "stored count, active rows, pending");
    pause.release();
}

#[test]
fn retrying_the_first_group_still_waits_for_the_outer_commit() {
    let w = test_archive();
    let sender = w.writer.sender();
    // The combined write fails after its rows are staged. Its individual
    // retries succeed, then the batch that contains those retries fails.
    fault::arm("write.index_commit", "", Action::Fail, 0, 1);
    fault::arm("write.batch_commit", "", Action::Fail, 0, 1);
    let answers = sender.store_group(group(&w, &["first", "second"])).unwrap();
    fault::clear();
    assert_eq!(answers.len(), 2);
    assert!(answers.iter().all(Result::is_err));
    assert!(read(&w).is_empty());
    assert!(positions(&w).1.is_empty());
}

#[test]
fn a_batch_that_does_not_commit_leaves_the_index_at_the_commit_before_it() {
    let w = test_archive();
    let sender = w.writer.sender();
    for results in [
        sender.store_group(group(&w, &["a"])).unwrap(),
        sender.store_group(group(&w, &["b"])).unwrap(),
    ] {
        for result in results {
            result.unwrap();
        }
    }
    let committed = (read(&w), positions(&w));
    assert_eq!(committed.0.len(), 2);

    // Two more inputs are stored and their rows written into one batch,
    // whose commit fails.
    fault::arm("write.batch_commit", "", Action::Fail, 0, 1);
    let answer = sender
        .enqueue_group(group(&w, &["c", "d"]), Waits::Nobody)
        .unwrap();
    let report = w.writer.flush_rows().unwrap();
    fault::clear();
    // The group was answered when its rows were written; the flush, which
    // waits for the commit, reports that it did not happen.
    drop(answer);
    assert_eq!(report.errors.len(), 1, "{:?}", report.errors);
    assert_eq!(
        (read(&w), positions(&w)),
        committed,
        "the index is as the commit before the batch left it"
    );

    // Their bytes are stored and their chains have no parse position, so
    // they are parsed again from stored bytes; what was committed is not
    // written again.
    for input in ["c", "d"] {
        let mut again = group(&w, &[input]).remove(0).batch;
        again.change = Change::Reparse { chain: 1 };
        again.observation = None;
        again.new_blob = None;
        sender.send(again).unwrap();
    }
    let report = w.writer.flush_rows().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let (messages, (sessions, parsed)) = (read(&w), positions(&w));
    assert_eq!(
        messages.keys().collect::<Vec<_>>(),
        ["a", "b", "c", "d"],
        "{messages:?}"
    );
    assert_eq!(parsed.len(), 4, "{parsed:?}");
    for session in ["a", "b"] {
        assert_eq!(sessions[session], committed.1.0[session]);
    }
}

/// An archive whose index writer copies its log after every commit of 4 KiB
/// or more and holds its work back past `bytes` of log for at most `hold`.
fn archive_with_log_limit(bytes: u64, hold: Duration) -> TestArchive {
    let dir = tempfile::tempdir().unwrap();
    let (archive, lock) = Archive::open_or_create(&dir.path().join("archive")).unwrap();
    let archive = archive.with_index_log_limit(crate::archive::IndexLogLimit {
        copy_after: 4 << 10,
        bytes,
        hold,
    });
    let writer = Writer::start(&archive).unwrap();
    TestArchive {
        _dir: dir,
        archive,
        _lock: lock,
        writer,
    }
}

fn log_size(w: &TestArchive) -> u64 {
    let mut log = w.archive.paths.index_db().into_os_string();
    log.push("-wal");
    std::fs::metadata(log).map_or(0, |m| m.len())
}

fn messages_seen(w: &TestArchive) -> usize {
    read(w).values().map(Vec::len).sum()
}

/// Catch-up groups, each committed in a batch of its own.
fn write_apart(w: &TestArchive, names: std::ops::Range<usize>) {
    let sender = w.writer.sender();
    for n in names {
        drop(
            sender
                .enqueue_group(group(w, &[format!("g{n}").as_str()]), Waits::Nobody)
                .unwrap(),
        );
        std::thread::sleep(Duration::from_millis(300));
    }
}

/// A reader on an earlier state of the index log keeps every copy short of
/// its end. Once the log passes its limit the writer holds back the work
/// nobody waits for until the reader ends, so the log stays under its limit
/// and one batch, and is truncated once the reader has gone
/// (docs/architecture.md, index commits).
#[test]
fn a_log_past_its_limit_holds_catch_up_until_the_reader_ends() {
    const LIMIT: u64 = 256 << 10;
    let w = archive_with_log_limit(LIMIT, Duration::from_secs(120));
    write_apart(&w, 0..1);
    let reader = crate::archive::open_read(&w.archive.paths.index_db()).unwrap();
    reader
        .execute_batch("BEGIN; SELECT count(*) FROM message;")
        .unwrap();
    write_apart(&w, 1..30);
    let held_at = messages_seen(&w);
    let largest = log_size(&w);
    assert!(
        held_at < 30,
        "catch-up was held back: {held_at} of 30 written"
    );
    let batch = largest.saturating_sub(LIMIT);
    assert!(
        largest < LIMIT + (128 << 10),
        "the log stays under its limit and one batch: {largest} bytes ({batch} past it)"
    );
    reader.execute_batch("COMMIT").unwrap();
    drop(reader);
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while messages_seen(&w) < 30 {
        assert!(
            std::time::Instant::now() < deadline,
            "the held work was written"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    let record = crate::writer::record();
    assert!(record.copies_stopped_short > 0);
    assert!(record.log_held > Duration::ZERO);
}

/// A reader that outlasts the hold does not stop the writer: past the hold
/// it goes on writing, and the log grows past its limit.
#[test]
fn the_writer_goes_on_after_the_hold() {
    const LIMIT: u64 = 256 << 10;
    let w = archive_with_log_limit(LIMIT, Duration::from_secs(1));
    write_apart(&w, 0..1);
    let reader = crate::archive::open_read(&w.archive.paths.index_db()).unwrap();
    reader
        .execute_batch("BEGIN; SELECT count(*) FROM message;")
        .unwrap();
    write_apart(&w, 1..30);
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while messages_seen(&w) < 30 {
        assert!(
            std::time::Instant::now() < deadline,
            "the writer went on while the reader stayed"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(crate::writer::record().largest_log_bytes > LIMIT);
    reader.execute_batch("COMMIT").unwrap();
}
