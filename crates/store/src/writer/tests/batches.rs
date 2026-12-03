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
    sender.0.capture.wait_handed_on();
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
    let pause = sender.pause_derive_for_test();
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
    branched.parse[0]
        .output
        .events
        .push(polylogue_model::Event {
            session: Some(sid("branched")),
            kind: "active_leaf".into(),
            at: None,
            at_quality: polylogue_model::TimeQuality::Unknown,
            at_precision: None,
            at_until: None,
            after: Some(MessageId::parse("claude-code:active").unwrap()),
            range: None,
            data: Json::Null,
        });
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
    crate::summary::Pass::active()
        .unwrap()
        .run(
            &read,
            &mut |write| {
                if let Some(catch_up) = unrelated.take() {
                    // The writer takes this wave next, after writing the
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
                        .0
                        .send(IndexWriterMessage::DeriveWrite(
                            Box::new(write),
                            false,
                            reply,
                        ))
                        .unwrap();
                    drop(release);
                    return received.recv_timeout(Duration::from_secs(30)).unwrap();
                }
                sender
                    .0
                    .ask(|reply| IndexWriterMessage::DeriveWrite(Box::new(write), false, reply))
            },
            &|| false,
            &Vec::new,
            false,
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
fn a_rejected_background_wave_returns_before_the_batch_commits() {
    let w = test_archive();
    let sender = w.writer.sender();
    let pause = sender.pause_derive_for_test();
    for result in sender.store_group(group(&w, &["first"])).unwrap() {
        result.unwrap();
    }
    pause.wait().unwrap();
    let next = batch(
        "second-input",
        Route::Live,
        0,
        vec![row(
            0,
            text_message("second", "first", Role::User, "catch-up", None),
        )],
        &["first"],
    );
    let mut next = Some(w.commit_source(next, &SOURCE_RECORD).unwrap());
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    let reader = crate::archive::open_read(&w.archive.index_db()).unwrap();
    let mut rejected = false;
    crate::summary::Pass::active()
        .unwrap()
        .run(
            &reader,
            &mut |write| {
                assert!(write.precedes_folds());
                // The wave was computed before the new row. Give the row
                // to the writer first so the wave is stale at apply time.
                fault::arm("write.index_commit", "", Action::Hold, 0, 1);
                sender.send(next.take().expect("one wave"))?;
                let held = fault::wait_held_within(Duration::from_secs(30));
                let (reply, received) = std::sync::mpsc::sync_channel(1);
                let sent = sender.0.send(IndexWriterMessage::DeriveWrite(
                    Box::new(write),
                    false,
                    reply,
                ));
                // The wave has no applied marks, so its result cannot
                // depend on whether the pending parse rows commit.
                fault::arm("write.batch_commit", "", Action::Fail, 0, 1);
                fault::release();
                assert!(held);
                sent.unwrap();
                let result = received.recv_timeout(Duration::from_secs(30)).unwrap()?;
                assert_eq!(result, [false]);
                rejected = true;
                Ok(result)
            },
            &|| false,
            &Vec::new,
            false,
        )
        .unwrap();
    assert!(rejected);
    let report = w.writer.flush_rows().unwrap();
    fault::clear();
    assert_eq!(report.errors.len(), 1);
    assert_eq!(read(&w)["first"], ["claude-code:first"]);
    pause.release();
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
