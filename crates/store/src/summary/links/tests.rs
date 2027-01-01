use crate::fixture::writer::*;
use serde_json::json;

#[test]
fn no_task_from_prose_or_claim_commands() {
    // docs/agents.md: "A command's name or arguments, including a tracker's
    // exact claim command, establish no task state." A Bead ID in a prompt,
    // read with `bd show`, or claimed with `bd update --claim` gives no task.
    let mut w = WriterArchive::new();
    let mut a = prose("a", 1, 1_000, "please work on demo-ony.7 next");
    a.extend(bash(
        "a",
        2,
        2_000,
        "bd show demo-ony.7",
        true,
        "demo-ony.7 · Work graph",
    ));
    w.write("a", a);
    w.write(
        "b",
        bash(
            "b",
            1,
            1_000,
            "bd --actor me update demo-ony.7 --claim",
            true,
            "✓ claimed",
        ),
    );
    assert_eq!(w.live_task("a"), json!({"task": null}));
    assert_eq!(w.live_task("b"), json!({"task": null}));

    w.write(
        "b",
        bash(
            "b",
            2,
            5_000,
            "bd close demo-ony.7 --reason done",
            true,
            "✓ closed",
        ),
    );
    assert_eq!(w.live_task("b"), json!({"task": null}));
}

#[test]
fn commits_and_pull_requests_come_from_the_output_of_the_commands_that_made_them() {
    let mut w = WriterArchive::new();
    let mut m = bash("s", 1, 1_000, "bd update demo-9 --claim", true, "");
    m.extend(bash(
        "s",
        2,
        4_000,
        "git add -A && git commit -m 'store: fix'",
        true,
        "[lane-x 1a2b3c4] store: fix\n 1 file changed",
    ));
    m.extend(bash(
        "s",
        3,
        5_000,
        "gh pr create --fill",
        true,
        "https://github.com/Sinity/polylogue/pull/6300\n",
    ));
    w.write("s", m);
    assert_eq!(
        w.rows("SELECT commit_hash, evidence FROM commit_link"),
        vec![json!({"commit_hash": "1a2b3c4", "evidence": "commit-output"})]
    );
    assert_eq!(
        w.rows("SELECT repo, number FROM pull_request_link"),
        vec![json!({"repo": "Sinity/polylogue", "number": 6300})]
    );
    assert_eq!(w.live_task("s")["task"], json!(null));
}

#[test]
fn deriving_again_changes_nothing() {
    let mut w = WriterArchive::new();
    let mut m = bash("s", 1, 1_000, "bd update demo-1 --claim", true, "");
    m.extend(bash(
        "s",
        2,
        2_000,
        "git commit -m fixture",
        true,
        "[main 1a2b3c4] fixture",
    ));
    m.extend(bash(
        "s",
        3,
        3_000,
        "gh pr create --fill",
        true,
        "https://github.com/Sinity/polylogue/pull/6300\n",
    ));
    w.write("s", m);
    let links = |w: &WriterArchive| {
        (
            w.rows("SELECT commit_hash, evidence FROM commit_link"),
            w.rows("SELECT repo, number, url FROM pull_request_link"),
        )
    };
    let before = links(&w);
    assert_eq!(
        before,
        (
            vec![json!({"commit_hash": "1a2b3c4", "evidence": "commit-output"})],
            vec![json!({
                "repo": "Sinity/polylogue",
                "number": 6300,
                "url": "https://github.com/Sinity/polylogue/pull/6300"
            })]
        )
    );
    assert_eq!(w.writer.summarize().unwrap(), 0);
    assert_eq!(links(&w), before);
}

#[test]
fn output_mentions_do_not_establish_a_commit_or_live_task() {
    let mut w = WriterArchive::new();
    w.write(
        "s",
        bash(
            "s",
            1,
            1000,
            "bd update demo-9 --claim",
            true,
            "[main 1a2b3c4] unrelated output https://github.com/example/demo/issues/9",
        ),
    );
    assert_eq!(w.live_task("s")["task"], json!(null));
    assert_eq!(
        w.rows("SELECT count(*) AS n FROM commit_link"),
        vec![json!({"n":0})]
    );
    assert_eq!(
        w.rows("SELECT number FROM issue_link"),
        vec![json!({"number":9})]
    );
}

#[test]
fn compound_commands_keep_text_and_result_source() {
    for output_in_body in [false, true] {
        let mut w = WriterArchive::new();
        let output = "[work 1a2b3c4] store: improve work reads\nhttps://github.com/Sinity/polylogue/pull/6300\n";
        w.write(
            "s",
            bash(
                "s",
                1,
                1_000,
                "git commit -m 'store: improve work reads' && gh pr create --fill",
                true,
                output,
            ),
        );
        let mut index = rusqlite::Connection::open(w.archive.index_db()).unwrap();
        crate::content::register_group_body(&index).unwrap();
        if output_in_body {
            let body = serde_json::to_vec(
                &json!({"type":"tool_result", "outcome":{"kind":"ok"}, "output":output}),
            )
            .unwrap();
            let result: i64 = index.query_row("SELECT b.pk FROM tool_call t JOIN message m ON m.id=t.result_message_id JOIN block b ON b.message_pk=m.pk AND b.position=t.result_position", [], |r| r.get(0)).unwrap();
            index
                .execute("UPDATE block SET text_id=NULL WHERE pk=?1", [result])
                .unwrap();
            crate::content::rewrite_piece(&index, "block", result, Some(&body), None).unwrap();
        }
        let session_pk = index
            .query_row("SELECT pk FROM session WHERE id='claude-code:s'", [], |r| {
                r.get(0)
            })
            .unwrap();
        let tx = index.transaction().unwrap();
        from_start(&tx, session_pk);
        tx.commit().unwrap();
        assert_eq!(w.rows("SELECT c.commit_hash, c.evidence, c.evidence_block_pk=t.call_block_pk AS original_call FROM commit_link c JOIN tool_call t ON t.session_pk=c.session_pk"),
            vec![json!({"commit_hash":"1a2b3c4", "evidence":"commit-output", "original_call":1})]);
        assert_eq!(
            w.rows("SELECT repo, number, evidence FROM pull_request_link"),
            vec![json!({"repo":"Sinity/polylogue", "number":6300, "evidence":"gh-output"})]
        );
    }
}

/// The session links as stored, and as deriving every session again gives.
fn stored_and_derived(w: &WriterArchive) -> (Vec<serde_json::Value>, Vec<serde_json::Value>) {
    let links = |conn: &rusqlite::Connection| -> Vec<serde_json::Value> {
        let mut rows = Vec::new();
        for sql in [
            "SELECT json_array(session_pk, commit_hash, evidence_block_pk, evidence) FROM commit_link ORDER BY 1",
            "SELECT json_array(session_pk, repo, number, url, evidence) FROM pull_request_link ORDER BY 1",
        ] {
            let mut statement = conn.prepare(sql).unwrap();
            for row in statement.query_map([], |r| r.get::<_, String>(0)).unwrap() {
                rows.push(serde_json::from_str(&row.unwrap()).unwrap());
            }
        }
        rows
    };
    let mut conn = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    crate::content::register_group_body(&conn).unwrap();
    let stored = links(&conn);
    let tx = conn
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
        .unwrap();
    let sessions: Vec<i64> = tx
        .prepare("SELECT pk FROM session")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    for pk in sessions {
        from_start(&tx, pk);
    }
    let derived = links(&tx);
    tx.rollback().unwrap();
    (stored, derived)
}

#[test]
fn links_after_append_equal_full_recompute() {
    let mut w = WriterArchive::new();
    let mut seen = Vec::new();
    let mut check = |w: &WriterArchive, stage: &str| {
        let (stored, derived) = stored_and_derived(w);
        assert_eq!(stored, derived, "{stage}");
        seen.push(stored);
    };
    w.write("s", prose("s", 1, 1_000, "commit the fix"));
    check(&w, "new session");
    w.write(
        "s",
        bash(
            "s",
            2,
            2_000,
            "git commit -m 'store: fix'",
            true,
            "[lane-x 1a2b3c4] store: fix\n 1 file changed",
        ),
    );
    check(&w, "call and result appended together");
    // A late result: the call is written first, its output later.
    let mut pr = bash(
        "s",
        3,
        3_000,
        "gh pr create --fill",
        true,
        "https://github.com/Sinity/polylogue/pull/6300\n",
    );
    let result = pr.pop().unwrap();
    w.write("s", pr);
    check(&w, "call without result");
    w.write("s", vec![result]);
    check(&w, "late result");
    assert_eq!(
        w.rows("SELECT repo, number, evidence FROM pull_request_link"),
        vec![json!({"repo": "Sinity/polylogue", "number": 6300, "evidence": "gh-output"})]
    );
    // A rewrite: a snapshot states the commit's output again, differently.
    w.write_snapshot(
        "s",
        bash(
            "s",
            2,
            2_000,
            "git commit -m 'store: fix'",
            true,
            "[lane-x 5e6f7a8] store: fix\n 1 file changed",
        ),
    );
    check(&w, "rewritten output");
    assert_eq!(
        w.rows("SELECT commit_hash, evidence FROM commit_link"),
        vec![json!({"commit_hash": "5e6f7a8", "evidence": "commit-output"})]
    );
    // Another session's commit leaves this session's links alone.
    w.write(
        "t",
        bash("t", 1, 4_000, "git commit -m x", true, "[main 9b8c7d6] x"),
    );
    check(&w, "another session");
    // The same commit and pull request reported again by calls timed before
    // the ones already stored but later in session order (docs/measures.md,
    // commit and pull-request links): the calls first in session order stay
    // the recorded ones, so nothing changes.
    w.write(
        "t",
        bash(
            "t",
            2,
            6_000,
            "gh pr create --fill",
            true,
            "https://github.com/Sinity/polylogue/pull/6400/files\n",
        ),
    );
    check(&w, "pull request");
    let mut earlier = bash("t", 3, 3_000, "git commit -m x", true, "[main 9b8c7d6] x");
    earlier.extend(bash(
        "t",
        4,
        2_000,
        "gh pr create --fill",
        true,
        "https://github.com/Sinity/polylogue/pull/6400.\n",
    ));
    w.write("t", earlier);
    check(
        &w,
        "same commit and pull request arriving out of time order",
    );
    seen.dedup();
    assert_eq!(seen.len(), 6, "{seen:?}");
}

#[test]
fn links_derived_by_the_earlier_rules_are_derived_again() {
    // Version 1 is the previous release, and #6808 also shipped version 2.
    for version in [1, 2] {
        verify_link_upgrade(version);
    }
}

fn verify_link_upgrade(version: i64) {
    let mut w = WriterArchive::new();
    w.write(
        "s",
        bash(
            "s",
            1,
            1_000,
            "gh pr create --fill",
            true,
            "https://github.com/Sinity/polylogue/pull/6300/files\n",
        ),
    );
    // An index the earlier rules derived: the raw URL token, at their version.
    let conn = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    crate::content::register_group_body(&conn).unwrap();
    conn.execute(
        "UPDATE pull_request_link SET url='https://github.com/Sinity/polylogue/pull/6300/files'",
        [],
    )
    .unwrap();
    crate::summary::tests::age_ordered_rule(&conn, "links", version);
    drop(conn);
    w.writer.summarize().unwrap();
    assert_eq!(
        w.rows("SELECT url FROM pull_request_link"),
        vec![json!({"url": "https://github.com/Sinity/polylogue/pull/6300"})]
    );
}

/// The session's links folded from its first row, written in `tx`.
fn from_start(tx: &rusqlite::Transaction<'_>, pk: i64) {
    let folded = crate::summary::ordered::OrderedSummaryDriver {
        conn: tx,
        end_states: None,
    }
    .session(pk, &crate::summary::Key::start())
    .unwrap();
    super::apply(tx, pk, &folded.after, folded.output.links.as_ref().unwrap()).unwrap();
}

#[test]
fn issue_link_keeps_earliest_call_in_either_arrival_order() {
    for order in [[1, 2], [2, 1]] {
        let mut w = WriterArchive::new();
        for n in order {
            let (command, output) = if n == 1 {
                (
                    "cargo test",
                    "see [bug](https://github.com/Example/Morrow/issues/42#details)",
                )
            } else {
                (
                    "gh issue create",
                    "https://github.com/example/morrow/issues/42",
                )
            };
            w.write_from(
                &format!("route{n}"),
                polylogue_model::Session::new(sid("s"), polylogue_model::SessionKind::Main),
                bash("s", n, i64::from(n) * 1000, command, n == 2, output),
            );
        }
        assert_eq!(w.rows("SELECT repo,number,t.call_id FROM issue_link i JOIN tool_call t ON t.call_block_pk=i.evidence_block_pk"),vec![json!({"repo":"example/morrow","number":42,"call_id":"t1"})]);
    }
}

#[test]
fn replay_writes_only_the_links_whose_evidence_changed() {
    use super::{CallLinks, Key};
    let mut w = WriterArchive::new();
    w.write("s", prose("s", 1, 1_000, "a message"));
    let mut db = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    let tx = db.transaction().unwrap();
    let session = tx
        .query_row("SELECT pk FROM session", [], |r| r.get::<_, i64>(0))
        .unwrap();
    let block = tx
        .query_row("SELECT pk FROM block", [], |r| r.get::<_, i64>(0))
        .unwrap();
    let first = Key::message(&[1], "a");
    let later = Key::message(&[2], "b");
    let mut found = CallLinks::default();
    found
        .commits
        .insert("1234567".into(), (block, first.clone()));
    found
        .issues
        .insert(("example/repo".into(), 1), (block, later.clone()));
    found.pulls.insert(
        (
            "example/repo".into(),
            2,
            "https://github.com/example/repo/pull/2".into(),
        ),
        later.clone(),
    );
    found
        .urls
        .insert("https://example.org/page".into(), later.clone());
    let write = |after: &Key, links: &CallLinks| {
        let before = tx.total_changes();
        let (_, steps) =
            crate::fixture::steps(&*tx, |_| super::apply(&tx, session, after, links).unwrap());
        let changes = tx.total_changes() - before;
        eprintln!("link replay: {changes} writes in {steps} steps");
        changes
    };
    assert_eq!(write(&Key::start(), &found), 4);
    let unchanged = write(&Key::start(), &found);
    // A resumed fold discovers the same commit later. Its earlier evidence wins.
    found.commits.insert("1234567".into(), (block, later));
    found.urls.clear();
    let suffix = write(&first, &found);
    assert_eq!(write(&first, &CallLinks::default()), 2);
    assert_eq!(write(&Key::start(), &CallLinks::default()), 1);
    assert_eq!((unchanged, suffix), (0, 1));
}
