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
    // The writer takes the first catch-up group into its batch and stops
    // inside the second: the batch is open with the first group's rows.
    fault::arm("write.catch_up_rows", "", Action::Hold, 1, 1);
    let first = sender
        .enqueue_group(group(&w, &["old-1"]), Waits::Nobody)
        .unwrap();
    let second = sender
        .enqueue_group(group(&w, &["old-2"]), Waits::Nobody)
        .unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(30)));
    assert_eq!(
        read(&w),
        BTreeMap::new(),
        "a reader sees nothing of the open batch"
    );
    assert!(first.try_recv().is_err(), "and its sender is not answered");
    // A live group arrives behind them while catch-up groups keep coming,
    // which would hold the batch open for more. Its answer means its rows
    // are readable, and it brings the catch-up groups written before it
    // along.
    let live = sender.enqueue_live_group(group(&w, &["live"])).unwrap();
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
    for answer in [first, second] {
        for result in answer.try_recv().expect("answered with the same commit") {
            result.unwrap();
        }
    }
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
    assert!(
        answer.recv().unwrap().iter().all(Result::is_err),
        "the senders are told"
    );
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
