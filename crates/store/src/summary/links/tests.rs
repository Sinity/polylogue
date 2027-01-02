use crate::fixture::writer::*;
use polylogue_model::{Session, SessionKind};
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
            "SELECT json_array(session_pk, commit_hash, evidence_block_pk, evidence,hex(row_key)) FROM commit_link ORDER BY 1",
            "SELECT json_array(session_pk, repo, number, url, evidence,hex(row_key)) FROM pull_request_link ORDER BY 1",
            "SELECT json_array(session_pk,repo,number,evidence_block_pk,hex(row_key)) FROM issue_link ORDER BY 1",
            "SELECT json_array(session_pk,url,hex(row_key)) FROM session_url ORDER BY 1",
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

fn age_links(conn: &rusqlite::Connection) {
    conn.execute_batch(
        "UPDATE summary_state SET version='4' WHERE name='links';
         UPDATE meta SET value=json_set(value,'$.links','4') WHERE key='summary_versions';",
    )
    .unwrap();
}

fn from_start(tx: &rusqlite::Transaction<'_>, pk: i64) {
    let mut output = crate::summary::Output::default();
    super::compute(
        tx,
        pk,
        &mut output,
        super::Impact::messages(super::Key::start()),
    )
    .unwrap();
    let (from, found) = output.links.unwrap();
    super::apply(tx, pk, &from, &found).unwrap();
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
    let write = |from: &Key, links: &CallLinks| {
        let before = tx.total_changes();
        let (_, steps) = crate::fixture::steps(&*tx, |_| {
            super::apply(&tx, session, &super::Impact::messages(from.clone()), links).unwrap()
        });
        let changes = tx.total_changes() - before;
        eprintln!("link replay: {changes} writes in {steps} steps");
        changes
    };
    assert_eq!(write(&Key::start(), &found), 4);
    let unchanged = write(&Key::start(), &found);
    // A resumed fold discovers the same commit later. Its earlier evidence wins.
    found
        .commits
        .insert("1234567".into(), (block, later.clone()));
    found.urls.clear();
    let suffix = write(&later, &found);
    assert_eq!(write(&later, &CallLinks::default()), 2);
    assert_eq!(write(&Key::start(), &CallLinks::default()), 1);
    assert_eq!((unchanged, suffix), (0, 1));
}

fn page(at: i64, url: &str) -> polylogue_model::Event {
    let mut e = event(
        "claude-code:s",
        polylogue_model::SESSION_URL_EVENT,
        at,
        None,
    );
    e.data = json!({"url":url});
    e
}

#[test]
fn a_link_rule_refresh_recovers_evidence_without_reading_ordered_states() {
    let mut w = WriterArchive::new();
    let mut rows = bash(
        "s",
        1,
        1000,
        "git commit -m x",
        false,
        "[main 1234567] nope\nhttps://github.com/Example/Morrow/issues/7",
    );
    rows.extend(bash(
        "s",
        2,
        2000,
        "gh pr create",
        false,
        "https://github.com/example/morrow/pull/42",
    ));
    rows.extend(bash(
        "s",
        3,
        3000,
        "git commit -m x",
        true,
        "[main 7654321] yes\nhttps://github.com/example/morrow/issues/7",
    ));
    rows.extend(bash(
        "s",
        4,
        4000,
        "gh pr create --fill",
        true,
        "https://github.com/example/morrow/pull/11/files",
    ));
    w.events.push(page(500, "https://example.org/one"));
    w.events.push(page(600, "https://example.org/one"));
    w.write("s", rows);
    w.writer.stop();
    let mut db = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    let (fresh, derived) = stored_and_derived(&w);
    assert_eq!(fresh, derived);
    assert_eq!(fresh.len(), 4);
    age_links(&db);
    db.execute_batch(
        "DELETE FROM summary_resume; DELETE FROM commit_link; DELETE FROM issue_link;
        UPDATE pull_request_link SET url='https://example.org/stale'; DELETE FROM session_url;",
    )
    .unwrap();
    use crate::selection::ProviderPage;
    let provider_page = || {
        let pool = w.reads().unwrap();
        let reader = pool.reader().unwrap();
        reader.provider_page(&sid("s")).unwrap()
    };
    assert_eq!(provider_page(), ProviderPage::Pending);
    let before = crate::summary::rows_summarized();
    let (_, steps) = crate::fixture::steps(&mut db, |db| {
        assert_eq!(crate::summary::run(db).unwrap(), 1)
    });
    eprintln!("links-only refresh: {steps} VM steps");
    assert_eq!(crate::summary::rows_summarized(), before);
    let known = ProviderPage::Known("https://example.org/one".into());
    assert_eq!(provider_page(), known);
    crate::lineage::mark_pending(&db, "claude-code:s").unwrap();
    assert_eq!(provider_page(), known);
    assert_eq!(crate::summary::run(&mut db).unwrap(), 1);
    assert_eq!(stored_and_derived(&w).0, fresh);
    assert_eq!(
        w.rows("SELECT commit_hash FROM commit_link"),
        [json!({"commit_hash":"7654321"})]
    );
    assert_eq!(
        w.rows("SELECT url FROM pull_request_link"),
        [json!({"url":"https://github.com/example/morrow/pull/11"})]
    );
    assert_eq!(w.rows("SELECT i.number,t.call_id FROM issue_link i JOIN tool_call t ON t.call_block_pk=i.evidence_block_pk"),
        [json!({"number":7,"call_id":"t1"})]);
    assert_eq!(
        w.rows("SELECT url FROM session_url"),
        [json!({"url":"https://example.org/one"})]
    );
    assert_eq!(crate::summary::run(&mut db).unwrap(), 0);
}

#[test]
fn a_correction_rejects_an_in_flight_links_only_refresh_and_moves_first_evidence() {
    use crate::summary;
    let session = || Session::new(sid("s"), SessionKind::Main);
    let mut w = WriterArchive::new();
    let duplicate = |n, at| {
        bash(
            "s",
            n,
            at,
            "git commit -m x",
            true,
            "[main abcdef0] x\nhttps://github.com/example/morrow/issues/12",
        )
    };
    w.events.push(page(500, "https://example.org/gone"));
    w.write_from("early", session(), duplicate(1, 1000));
    w.write_from("late", session(), duplicate(2, 3000));
    let evidence =
        "SELECT call_id FROM commit_link c JOIN tool_call t ON t.call_block_pk=c.evidence_block_pk";
    assert_eq!(w.rows(evidence), [json!({"call_id":"t1"})]);
    let mut db = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    let versions = summary::builtin_versions();
    age_links(&db);
    summary::mark_moved_versions(&mut db, &versions).unwrap();
    let mut held = None;
    let interrupted = summary::Pass::new(&versions).run(
        &db,
        &mut |write| {
            assert!(write.sessions[0].folded.is_none());
            assert!(write.sessions[0].output.links.is_some());
            held = Some(write);
            Err(crate::StoreError::WriterGone)
        },
        &|| false,
        true,
        &mut || Ok(()),
    );
    assert!(matches!(interrupted, Err(crate::StoreError::WriterGone)));
    let pause = w.writer.sender().pause_summary_for_test();
    w.reparse_session_underived(
        "early",
        session(),
        bash("s", 1, 1000, "git commit -m x", false, "no commit"),
    );
    pause.wait().unwrap();
    let rejected = summary::apply(&db, &held.unwrap(), &versions).unwrap();
    assert_eq!(rejected.accepted, [false]);
    assert_eq!(
        w.rows("SELECT version FROM summary_state WHERE name='links'"),
        [json!({"version":"4"})]
    );
    pause.release();
    w.writer.summarize().unwrap();
    assert_eq!(w.rows(evidence), [json!({"call_id":"t2"})]);
    assert!(w.rows("SELECT url FROM session_url").is_empty());
    let (stored, derived) = stored_and_derived(&w);
    assert_eq!(stored, derived);
    assert_eq!(stored.len(), 2);
}

#[test]
fn the_link_suffix_seeks_to_the_changed_call() {
    let mut w = WriterArchive::new();
    let mut rows = Vec::new();
    for i in 1..=64 {
        rows.extend(bash(
            "s",
            i,
            i64::from(i) * 1000,
            "git commit -m x",
            true,
            &format!("[main {i:07x}] x"),
        ));
    }
    w.write("s", rows);
    let pk = w.session_pk("claude-code:s");
    let db = crate::archive::open_read(&w.archive.index_db()).unwrap();
    let last = db
        .query_row(
            "SELECT session_order,id FROM message WHERE session_pk=?1 AND role='assistant'
        ORDER BY session_order DESC,id DESC LIMIT 1",
            [pk],
            |r| {
                Ok(super::Key::message(
                    &r.get::<_, Vec<u8>>(0)?,
                    &r.get::<_, String>(1)?,
                ))
            },
        )
        .unwrap();
    let read = |from| {
        let mut out = crate::summary::Output::default();
        let (_, steps) = crate::fixture::steps(&db, |conn| {
            super::compute(conn, pk, &mut out, super::Impact::messages(from)).unwrap()
        });
        (out.links.unwrap().1.commits, steps)
    };
    let (all, full) = read(super::Key::start());
    let (tail, short) = read(last);
    assert_eq!(all.len(), 64);
    assert_eq!(tail.len(), 1);
    assert_eq!(tail["0000040"], all["0000040"]);
    eprintln!("link output scan: {short} steps for the last call vs {full} for all");
    assert!(short < full / 4);
}
