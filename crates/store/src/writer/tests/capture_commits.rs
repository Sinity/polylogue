//! The capture thread's commits: groups that arrive while the index writer
//! has not taken in the groups stored before them share one segment sync
//! and one `inputs.db` commit.
use super::*;
use crate::fault::{self, Action};
use crate::staging::PreparedBatch;
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

fn group(w: &TestArchive, input: &str) -> Vec<PreparedBatch> {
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
    vec![PreparedBatch {
        batch,
        files: file.into_iter().collect(),
    }]
}

/// The `inputs.db` commit that stored each input's first revision.
fn commits(w: &TestArchive) -> BTreeMap<String, i64> {
    let conn = crate::archive::open_read(&w.archive.paths.inputs_db()).unwrap();
    conn.prepare("SELECT input,commit_number FROM revision")
        .unwrap()
        .query_map([], |r| <(String, i64)>::try_from(r))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
}

#[test]
fn groups_arriving_while_the_index_writer_is_busy_share_one_capture_commit() {
    let w = test_archive();
    let sender = w.writer.sender();
    // The index writer takes the first group in and stops inside its
    // transaction.
    fault::arm("write.catch_up_rows", "", Action::Hold, 0, 1);
    let mut answers = vec![
        sender
            .enqueue_group(group(&w, "first"), Waits::Nobody)
            .unwrap(),
    ];
    assert!(fault::wait_held_within(Duration::from_secs(30)));
    // The index writer has taken in every stored group: the next one is
    // stored at once, and waits for the index writer.
    answers.push(
        sender
            .enqueue_group(group(&w, "second"), Waits::Nobody)
            .unwrap(),
    );
    let started = Instant::now();
    while !commits(&w).contains_key("second") {
        assert!(started.elapsed() < Duration::from_secs(30));
        std::thread::sleep(Duration::from_millis(5));
    }
    // These arrive while "second" waits for the index writer: one commit.
    for input in ["third", "fourth", "fifth"] {
        answers.push(
            sender
                .enqueue_group(group(&w, input), Waits::Nobody)
                .unwrap(),
        );
    }
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(commits(&w).len(), 2, "nothing more is committed meanwhile");
    fault::release();
    for answer in answers {
        for result in answer.recv().unwrap() {
            result.unwrap();
        }
    }
    fault::clear();
    let commits = commits(&w);
    assert_eq!(commits.len(), 5);
    assert_ne!(commits["first"], commits["second"]);
    assert_ne!(commits["second"], commits["third"]);
    assert_eq!(commits["third"], commits["fourth"]);
    assert_eq!(commits["third"], commits["fifth"]);
}

#[test]
fn a_group_arriving_while_the_index_writer_is_idle_is_committed_at_once() {
    let w = test_archive();
    let sender = w.writer.sender();
    for input in ["one", "two"] {
        let answer = sender
            .enqueue_group(group(&w, input), Waits::Nobody)
            .unwrap();
        for result in answer.recv().unwrap() {
            result.unwrap();
        }
    }
    let commits = commits(&w);
    assert_ne!(commits["one"], commits["two"]);
}
