//! Original commits share a sync only with work already queued.
use super::*;
use crate::fault::{self, Action};
use crate::fixture::changes::PreparedBatch;
use std::collections::BTreeMap;
use std::time::Duration;

fn group(w: &TestArchive, input: &str) -> Vec<PreparedBatch> {
    let mut batch = batch(
        input,
        Route::Live,
        0,
        vec![row(0, text_message(input, input, Role::User, input, None))],
        &[input],
    );
    batch.parse.clear();
    let bytes: Vec<u8> = input.bytes().cycle().take(100).collect();
    let file = w.archive.prepare_bytes(bytes.as_slice()).unwrap();
    vec![PreparedBatch::new(batch, vec![file])]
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
fn queued_originals_share_one_commit_through_the_next_live_change() {
    let w = test_archive();
    let sender = w.writer.sender();
    let store = |input: &str, live| {
        sender
            .archive()
            .enqueue_originals(
                vec![sender.archive().steps(group(&w, input)).unwrap()],
                live,
            )
            .unwrap()
    };
    // Pause after the first turn is sealed. The next four requests are
    // waiting for commit before the writer chooses its next turn.
    fault::arm("capture.between_put_and_commit", "", Action::Hold, 0, 1);
    let release = fault::ReleaseOnDrop;
    let first = store("first", false);
    assert!(fault::wait_held_within(Duration::from_secs(30)));
    let backlog = store("backlog", false);
    let another = store("another", false);
    let live = store("live", true);
    let later = store("later", false);
    drop(release);

    let mut positions = BTreeMap::new();
    for answer in [first, backlog, another, live, later] {
        let receipt = answer.recv_timeout(Duration::from_secs(30)).unwrap();
        assert_eq!(receipt.outcome.len(), 1);
        let original = receipt.outcome.into_iter().next().unwrap().unwrap();
        positions.insert(original.input, receipt.position.inputs as i64);
    }
    fault::clear();
    assert_eq!(positions, commits(&w));
    assert!(positions["first"] < positions["backlog"]);
    assert_eq!(positions["backlog"], positions["another"]);
    assert_eq!(positions["another"], positions["live"]);
    assert!(positions["live"] < positions["later"]);
}

#[test]
fn a_single_original_commits_without_a_later_submission() {
    let w = test_archive();
    let sender = w.writer.sender();
    for input in ["one", "two"] {
        let receipt = sender.archive().commit_batches(group(&w, input)).unwrap();
        assert_eq!(receipt.outcome[0].as_ref().unwrap().input, input);
    }
    let commits = commits(&w);
    assert_ne!(commits["one"], commits["two"]);
}
