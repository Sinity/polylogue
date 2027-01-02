use crate::fixture::writer::*;
use polylogue_model::{Json, Session, SessionKind};
use serde_json::json;

fn one(w: &WriterArchive, sql: &str) -> Json {
    w.rows(sql).into_iter().next().unwrap_or(Json::Null)
}

/// Leave one result at a previous rule, with its checkpoint still decodable.
pub(crate) fn age_ordered_rule(conn: &rusqlite::Connection, name: &str, version: i64) -> String {
    let stamp = version.to_string();
    assert_ne!(stamp, super::VERSIONS[name]);
    conn.execute(
        "UPDATE summary_state SET version=?1 WHERE name=?2",
        [&stamp, name],
    )
    .unwrap();
    conn.execute(
        "UPDATE meta SET value=json_set(value,?1,?2) WHERE key='summary_versions'",
        rusqlite::params![format!("$.{name}"), stamp],
    )
    .unwrap();
    stamp
}

#[test]
fn one_write_refreshes_both_families_once_and_only_for_accepted_children() {
    let mut w = WriterArchive::new();
    for name in ["old", "new"] {
        w.write(name, prose(name, 1, 1000, "root"));
    }
    for i in 0..33 {
        let name = format!("child{i}");
        w.write(&name, prose(&name, 1, 2000 + i, "child"));
    }
    w.writer.stop();
    let db = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    let key = |name: &str| -> i64 {
        db.query_row(
            "SELECT pk FROM session WHERE id=?1",
            [sid(name).to_string()],
            |r| r.get(0),
        )
        .unwrap()
    };
    let lineage = |name| polylogue_model::read::SessionLineage {
        root: Some(sid(name)),
        depth: Some(1),
        root_pending: false,
        issue: None,
    };
    let mut write = super::Write {
        sessions: vec![],
        claims: vec![],
        finish: true,
    };
    for i in 0..33 {
        let pk = key(&format!("child{i}"));
        super::lineage::apply(&db, pk, &lineage("old")).unwrap();
        super::mark(
            &db,
            pk,
            &crate::summary::Impact::messages(super::Key::start()),
            None,
        )
        .unwrap();
        write.sessions.push(super::SessionWrite {
            pk,
            token: super::Token::read(&db, pk).unwrap().unwrap().0,
            stamps: vec![],
            output: super::Output {
                lineage: Some(lineage("new")),
                ..Default::default()
            },
            folded: None,
            transcript: None,
        });
    }
    let stale = key("child0");
    super::mark(
        &db,
        stale,
        &crate::summary::Impact::messages(super::Key::start()),
        None,
    )
    .unwrap();
    db.execute_batch(
        "CREATE TEMP TABLE refreshed(pk INTEGER PRIMARY KEY);
        CREATE TEMP TRIGGER count_refresh AFTER UPDATE OF logical_active_at ON session BEGIN
            INSERT INTO refreshed VALUES (new.pk); END;
        CREATE TEMP TRIGGER fail_refresh BEFORE UPDATE OF logical_active_at ON session BEGIN
            SELECT RAISE(ABORT, 'fixture'); END;",
    )
    .unwrap();
    let versions = super::builtin_versions();
    assert!(super::apply(&db, &write, &versions).is_err());
    assert_eq!(
        crate::lineage::stored_root(&db, key("child32")).unwrap(),
        Some(key("old"))
    );
    db.execute_batch("DROP TRIGGER fail_refresh").unwrap();
    let applied = super::apply(&db, &write, &versions).unwrap();
    assert!(!applied.accepted[0]);
    assert_eq!(applied.accepted[1..], [true; 32]);
    assert_eq!(
        db.query_row("SELECT count(*) FROM refreshed", [], |r| r.get::<_, i64>(0))
            .unwrap(),
        34
    );
    assert_eq!(
        crate::lineage::stored_root(&db, stale).unwrap(),
        Some(key("old"))
    );
    assert!(super::Token::read(&db, stale).unwrap().is_some());
    for (root, latest) in [("old", "child0"), ("new", "child32")] {
        assert!(db.query_row("SELECT r.logical_active_at = c.last_active_at FROM session r, session c WHERE r.pk=?1 AND c.pk=?2",
            [key(root), key(latest)], |r| r.get::<_, bool>(0)).unwrap());
    }
}

#[test]
fn a_shell_call_s_command_is_normalized_by_the_derive_step() {
    let mut w = WriterArchive::new();
    w.write("a", bash("a", 1, 1_000, "cargo test -p x", true, "ok"));
    assert_eq!(
        one(&w, "SELECT action, command_norm FROM tool_call"),
        json!({"action": "shell", "command_norm": "cargo test"})
    );
    // Nothing changed: nothing is derived again.
    assert_eq!(w.writer.summarize().unwrap(), 0);
}

#[test]
fn an_append_publishes_new_counts_without_rewriting_current_rule_versions() {
    let mut w = WriterArchive::new();
    w.write("a", prose("a", 1, 1_000, "one"));
    crate::archive::open_write(&w.archive.index_db(), 1)
        .unwrap()
        .execute_batch(
            "CREATE TABLE stamp_write(name TEXT);
             CREATE TRIGGER rewritten AFTER UPDATE ON summary_state BEGIN
                 INSERT INTO stamp_write VALUES (new.name); END;
             CREATE TRIGGER added AFTER INSERT ON summary_state BEGIN
                 INSERT INTO stamp_write VALUES (new.name); END;",
        )
        .unwrap();
    w.write("a", prose("a", 2, 2_000, "two"));
    assert!(w.rows("SELECT name FROM stamp_write").is_empty());
    assert_eq!(
        one(&w, "SELECT message_count FROM session"),
        json!({"message_count": 2})
    );
}

#[test]
fn a_reopened_fold_reaches_a_renamed_command_in_its_saved_prefix() {
    let mut w = WriterArchive::new();
    w.write("a", bash("a", 1, 1_000, "cargo test -p x", true, "ok"));
    w.writer.stop();
    let mut index =
        crate::archive::open_write(&w.archive.index_db(), crate::archive::cache::SETUP).unwrap();
    // Establish a settled index and an end checkpoint under the old name.
    index
        .execute("UPDATE tool_call SET command_norm = 'legacy name'", [])
        .unwrap();
    super::mark_every_session(&index).unwrap();
    assert_eq!(super::run(&mut index).unwrap(), 1);
    let tool_time = "SELECT key, ms FROM session_party_time WHERE party = 'tool'";
    assert_eq!(one(&w, tool_time), json!({"key": "legacy name", "ms": 1}));

    index
        .execute_batch(
            "UPDATE summary_state SET version='1' WHERE name='command_norm';
             UPDATE meta SET value=json_set(value,'$.command_norm','1') WHERE key='summary_versions';",
        )
        .unwrap();
    let versions = super::builtin_versions();
    super::mark_moved_versions(&mut index, &versions).unwrap();
    let interrupted = super::Pass::new(&versions).run(
        &index,
        &mut |write| {
            if write.precedes_folds() {
                super::apply(&index, &write, &versions)
            } else {
                Err(crate::StoreError::WriterGone)
            }
        },
        &|| false,
        true,
        &mut || Ok(()),
    );
    assert!(matches!(interrupted, Err(crate::StoreError::WriterGone)));
    assert_eq!(
        one(&w, "SELECT command_norm FROM tool_call"),
        json!({"command_norm": "cargo test"})
    );
    assert_eq!(one(&w, tool_time), json!({"key": "legacy name", "ms": 1}));
    drop(index);

    w.restart();
    w.writer.summarize().unwrap();
    assert_eq!(one(&w, tool_time), json!({"key": "cargo test", "ms": 1}));
}

#[test]
fn a_call_left_behind_has_passed_without_result() {
    let mut w = WriterArchive::new();
    let mut msgs = call(
        "a",
        1,
        1_000,
        "Bash",
        Some("sleep 1"),
        Json::Null,
        Ok("unused"),
    );
    // Drop the result: the call never gets one.
    msgs.truncate(1);
    w.write("a", msgs);
    assert_eq!(
        w.rows(&calls_with_reasons("t.at"))
            .into_iter()
            .map(|row| row["outcome_reason"].clone())
            .collect::<Vec<_>>(),
        vec![json!("no_result")]
    );
    // A later model response: the harness moved on without a result.
    w.write("a", bash("a", 2, 2_000, "true", true, ""));
    assert_eq!(
        w.rows(&calls_with_reasons("t.at"))
            .into_iter()
            .map(|row| row["outcome_reason"].clone())
            .collect::<Vec<_>>(),
        vec![json!("passed_without_result"), json!(null)]
    );
}

#[test]
fn a_prompt_title_is_cut_after_eighty_characters_with_an_ellipsis() {
    let exact = "a".repeat(80);
    assert_eq!(super::title::title_of(&exact), Some(exact.clone()));
    let long = "b".repeat(81);
    assert_eq!(
        super::title::title_of(&long),
        Some(format!("{}…", "b".repeat(80)))
    );
    // Only the first non-blank line is used.
    assert_eq!(
        super::title::title_of("\n  \n  second line \nthird"),
        Some("second line".to_owned())
    );
}

#[test]
fn a_session_without_a_title_is_named_by_its_first_prompt() {
    let mut w = WriterArchive::new();
    w.write(
        "a",
        prose("a", 1, 1_000, "\n  Fix the flaky crash test\nplease"),
    );
    assert_eq!(
        one(&w, "SELECT title, prompt_title FROM session"),
        json!({"title": null, "prompt_title": "Fix the flaky crash test"})
    );
}

#[test]
fn the_first_prompt_still_decides_the_title_after_a_checkpoint() {
    for first in [
        None,
        Some("<fork-boilerplate>Continue the work</fork-boilerplate>"),
    ] {
        let mut before = bash("a", 1, 1_000, "true", true, "");
        if let Some(first) = first {
            before.extend(prose("a", 2, 2_000, first));
        }
        let after = prose("a", 3, 3_000, "The next prompt");
        let mut resumed = WriterArchive::new();
        resumed.write("a", before.clone());
        assert!(!resumed.rows("SELECT rows FROM summary_resume").is_empty());
        resumed.restart();
        resumed.write("a", after.clone());

        let mut uninterrupted = WriterArchive::new();
        before.extend(after);
        uninterrupted.write("a", before);
        let expected = if first.is_none() {
            json!({"prompt_title": "The next prompt"})
        } else {
            json!({"prompt_title": null})
        };
        assert_eq!(
            one(&uninterrupted, "SELECT prompt_title FROM session"),
            expected
        );
        assert_eq!(one(&resumed, "SELECT prompt_title FROM session"), expected);
    }
}

#[test]
fn an_old_title_checkpoint_is_recomputed_without_a_new_message() {
    let mut w = WriterArchive::new();
    w.write(
        "a",
        prose("a", 1, 1_000, "<fork-boilerplate>Resume</fork-boilerplate>"),
    );
    w.write("a", prose("a", 2, 2_000, "A later prompt"));
    let conn =
        crate::archive::open_write(&w.archive.index_db(), crate::archive::cache::SETUP).unwrap();
    // A checkpoint from an older title rule that lost the untitled prompt.
    discard_encoding(&conn);
    age_ordered_rule(&conn, "title", 7);
    conn.execute("UPDATE session SET prompt_title='A later prompt'", [])
        .unwrap();
    drop(conn);

    // The summary worker recomputes the moved title at start; `derive`
    // waits for it.
    w.restart();
    w.writer.summarize().unwrap();
    assert_eq!(
        one(&w, "SELECT prompt_title FROM session"),
        json!({"prompt_title": null})
    );
    assert_eq!(w.writer.summarize().unwrap(), 0);
}

/// Simulate a checkpoint whose encoding this build cannot use.
fn discard_encoding(conn: &rusqlite::Connection) {
    assert!(
        conn.execute("UPDATE summary_resume SET state=X'7B7D'", [])
            .unwrap()
            > 0
    );
}

#[test]
fn an_unreadable_checkpoint_costs_only_the_next_edit_of_that_session() {
    let mut w = WriterArchive::new();
    for name in ["a", "b"] {
        w.write(name, prose(name, 1, 1000, "row"));
    }
    let published = "SELECT native_id,summary_commit_number,prompt_title FROM session ORDER BY id";
    let before = w.rows(published);
    w.writer.stop();
    let counts = "SELECT native_id,message_count FROM session ORDER BY id";
    let db =
        crate::archive::open_write(&w.archive.index_db(), crate::archive::cache::SETUP).unwrap();
    discard_encoding(&db);
    // A compressed but structurally unusable entry must also miss.
    db.execute(
        "UPDATE summary_resume SET state=?1 WHERE session_pk=(SELECT pk FROM session WHERE native_id='a')",
        [crate::encoding::pack_bytes(b"{}").unwrap()]).unwrap();
    drop(db);
    w.restart();
    assert_eq!(w.writer.summarize().unwrap(), 0);
    assert_eq!(w.rows(published), before);
    w.write("a", prose("a", 2, 2000, "append"));
    assert_eq!(
        w.rows(counts),
        vec![
            json!({"native_id":"a","message_count":2}),
            json!({"native_id":"b","message_count":1})
        ]
    );
    assert_eq!(w.rows(published)[1], before[1]);
    assert_eq!(
        one(
            &w,
            "SELECT group_concat(native_id) AS untouched FROM summary_resume r JOIN session s ON s.pk=r.session_pk WHERE r.state=X'7B7D'"
        ),
        json!({"untouched":"b"})
    );
    w.restart();
    w.write("a", prose("a", 3, 3000, "next"));
    assert_eq!(w.rows(counts)[0]["message_count"], 3);
    w.write("b", prose("b", 2, 3000, "edit after miss"));
    assert_eq!(w.rows(counts)[1]["message_count"], 2);
}

#[test]
fn older_completion_checkpoints_cannot_supply_message_groups() {
    let mut w = WriterArchive::new();
    w.write("a", prose("a", 1, 1_000, "A prompt"));
    w.write("a", prose("a", 2, 2_000, "Second prompt"));
    let groups = "SELECT value,count FROM session_field_count WHERE field='own' ORDER BY value";
    let fresh = w.rows(groups);
    assert!(!fresh.is_empty());
    w.writer.stop();
    let index =
        crate::archive::open_write(&w.archive.index_db(), crate::archive::cache::SETUP).unwrap();
    age_ordered_rule(&index, "values", 3);
    index
        .execute(
            "DELETE FROM session_field_count WHERE field IN ('own','own_span')",
            [],
        )
        .unwrap();
    discard_encoding(&index);
    drop(index);
    w.restart();
    w.writer.summarize().unwrap();
    assert_eq!(w.rows(groups), fresh);
    assert_eq!(w.writer.summarize().unwrap(), 0);
}

#[test]
fn reopening_replaces_work_spans_that_lacked_the_message_id() {
    let mut w = WriterArchive::new();
    w.write("a", bash("a", 1, 1_000, "cd /w/api && make", true, "ok"));
    let spans = "SELECT hex(from_order) AS start, places, basis FROM work_span";
    let fresh = w.rows(spans);
    w.writer.stop();
    let index =
        crate::archive::open_write(&w.archive.index_db(), crate::archive::cache::SETUP).unwrap();
    age_ordered_rule(&index, "work", 1);
    assert_eq!(
        index.execute(
            "UPDATE work_span SET from_order = (SELECT session_order FROM message WHERE written_by='model')",
            [],
        ).unwrap(),
        1
    );
    drop(index);

    w.restart();
    w.writer.summarize().unwrap();
    assert_eq!(w.rows(spans), fresh);
    assert_eq!(w.writer.summarize().unwrap(), 0);
}

#[test]
fn an_old_settled_message_count_uses_the_rows_until_it_is_recomputed() {
    let mut w = WriterArchive::new();
    w.write("a", prose("a", 1, 1_000, "A prompt"));
    w.writer.stop();
    let mut index =
        crate::archive::open_write(&w.archive.index_db(), crate::archive::cache::SETUP).unwrap();
    // A count from before marks had to commit before a fold ran. It was
    // stored as current, so there is no pending mark for it.
    index
        .execute("UPDATE session SET message_count=2", [])
        .unwrap();
    age_ordered_rule(&index, "counts", 1);
    assert_eq!(
        one(&w, "SELECT count(*) AS n FROM summary_pending"),
        json!({"n": 0})
    );
    super::mark_moved_versions(&mut index, &super::builtin_versions()).unwrap();
    drop(index);
    let query = format!(
        "SELECT s.message_count AS stored, {} AS shown,
                EXISTS(SELECT 1 FROM summary_pending d WHERE d.session_pk=s.pk) AS pending
         FROM session s",
        crate::session_sql::count("s", "message_count")
    );
    assert_eq!(
        one(&w, &query),
        json!({"stored": 2, "shown": 1, "pending": 1}),
    );

    w.restart();
    w.writer.summarize().unwrap();
    assert_eq!(
        one(&w, &query),
        json!({"stored": 1, "shown": 1, "pending": 0}),
    );
}

#[test]
fn a_summary_upgrade_logs_its_population_once_and_recomputes_after_reopen() {
    use rusqlite::hooks::{AuthAction, AuthContext, Authorization};

    let mut w = WriterArchive::new();
    w.write("a", prose("a", 1, 1_000, "First prompt"));
    w.write("b", prose("b", 1, 2_000, "Second prompt"));
    let titles = "SELECT prompt_title FROM session ORDER BY id";
    let lines = "SELECT session_pk, position, hex(source_key), hex(body)
                 FROM transcript_line ORDER BY session_pk, position";
    let expected = (w.rows(titles), w.rows(lines));
    assert!(!expected.1.is_empty());
    w.writer.stop();

    let root = w.archive.index_db();
    let open = || crate::archive::open_write(&root, crate::archive::cache::SETUP).unwrap();
    let mut index = open();
    let session = w.session_pk("claude-code:a");
    let line_version = |conn: &rusqlite::Connection| {
        crate::items::line_version(conn, session)
            .unwrap()
            .unwrap()
            .versions
    };
    let old_cursor = line_version(&index);
    // A perfectly decodable joint state that says the wrong thing about
    // the first prompt. Neither the edited nor the rule-only session can
    // inherit that decision on its next append.
    assert!(
        index
            .execute(
                "UPDATE summary_resume SET state=(
        SELECT state FROM summary_resume WHERE session_pk=?1 ORDER BY rows DESC LIMIT 1
    ) WHERE session_pk<>?1",
                [session]
            )
            .unwrap()
            > 0
    );
    index
        .execute_batch(
            "CREATE TRIGGER protect_other_results
        BEFORE UPDATE OF live_facts, tool_counts, message_count ON session
        WHEN OLD.native_id='b' BEGIN SELECT RAISE(ABORT,'unrelated publication'); END;",
        )
        .unwrap();
    let old_stamp = age_ordered_rule(&index, "title", 7);
    index
        .execute_batch(
            "UPDATE session SET prompt_title='Old title';
             INSERT INTO summary_pending (session_pk, from_order)
                 SELECT pk, X'FF' FROM session WHERE id='claude-code:a';",
        )
        .unwrap();
    super::mark_moved_versions(&mut index, &super::builtin_versions()).unwrap();
    drop(index);
    assert_eq!(
        w.rows(
            "SELECT s.id, hex(d.from_order) AS mark FROM summary_pending d
                JOIN session s ON s.pk=d.session_pk ORDER BY s.id"
        ),
        vec![
            json!({"id": "claude-code:a", "mark": "FF"}),
            json!({"id": "claude-code:b", "mark": "FF"}),
        ]
    );

    // While the upgrade work is still pending, reopening with the same
    // binary must not even read the session or due population to plan it.
    let mut index = open();
    index
        .authorizer(Some(|context: AuthContext<'_>| match context.action {
            AuthAction::Read {
                table_name: "session" | "summary_pending",
                ..
            } => Authorization::Deny,
            _ => Authorization::Allow,
        }))
        .unwrap();
    super::mark_moved_versions(&mut index, &super::builtin_versions()).unwrap();
    drop(index);
    w.restart();
    w.writer.summarize().unwrap();
    assert_eq!(&(w.rows(titles), w.rows(lines)), &expected);
    let current_cursor = line_version(&open());
    assert_eq!(current_cursor, old_cursor);
    open()
        .execute_batch("DROP TRIGGER protect_other_results")
        .unwrap();
    w.restart();
    w.write("b", prose("b", 2, 3000, "Later"));
    assert_eq!(w.rows(titles), expected.0);
    assert_eq!(w.writer.summarize().unwrap(), 0);

    let versions = super::builtin_versions();
    let prefix = format!(
        "summaries: rule changes (title {old_stamp} -> {}) made 2 sessions pending (1 newly queued) in ",
        versions["title"],
    );
    let records = crate::log::recent(crate::log::KEPT);
    let [elapsed]: [&str; 1] = records
        .iter()
        .filter_map(|record| record.text.strip_prefix(&prefix))
        .collect::<Vec<_>>()
        .try_into()
        .expect("the committed upgrade is logged once");
    assert!(elapsed.strip_suffix('s').unwrap().parse::<f64>().unwrap() >= 0.0);
}

fn upgrade_tool_counts(unrelated: u32) -> u64 {
    let mut w = WriterArchive::new();
    let mut messages = bash("a", 1, 1_000, "exit 1", false, "failed");
    for n in 0..unrelated {
        messages.extend(prose("a", n, 2_000 + i64::from(n) * 20, "later"));
    }
    w.write("a", messages);
    let query = "SELECT error_count, tool_counts FROM session";
    let expected = json!({"error_count": 1, "tool_counts": "[[\"Bash\",\"error\",1]]"});
    assert_eq!(one(&w, query), expected);
    w.writer.stop();
    let mut index = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    // The preceding release stored only error pairs under the same ordered stamp.
    index
        .execute_batch(
            "DELETE FROM summary_state WHERE name='tool_counts';
         UPDATE meta SET value=json_remove(value,'$.tool_counts') WHERE key='summary_versions';",
        )
        .unwrap();
    index
        .execute("UPDATE session SET tool_counts=?1", [r#"[["Bash",1]]"#])
        .unwrap();
    let options = crate::fixture::options::query_options(
        "2026-10-29T12:00:00Z",
        "Etc/UTC",
        0,
        &["claude-code"],
    );
    let program = crate::query::compile("tool_calls | group by outcome", &options).unwrap();
    let read = || {
        let pool = w.reads().unwrap();
        let reader = pool.reader().unwrap();
        let mut page = reader.query_page(&program, None).unwrap();
        assert!(!page.more);
        assert_eq!(page.rows.len(), 1);
        crate::query::execute::present(&program, &mut page.rows[0]).unwrap();
        assert_eq!(page.rows, [json!({"outcome": "error", "count": 1})]);
    };
    read();
    super::mark_moved_versions(&mut index, &super::builtin_versions()).unwrap();
    drop(index);
    read();
    let mut index = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    let versions = super::builtin_versions();
    let prepared = super::Prepared::at(&index, 1, super::Allowance::Shared(16), &versions)
        .unwrap()
        .unwrap();
    assert!(!prepared.ordered);
    assert_eq!(prepared.kib, 1, "charge the one call, not the transcript");
    {
        let invalidate = "DELETE FROM transcript_state";
        index.execute_batch("SAVEPOINT partial").unwrap();
        index.execute(invalidate, []).unwrap();
        let partial = super::Prepared::read(&index, 1, super::Allowance::Shared(16), &versions)
            .unwrap()
            .unwrap();
        assert!(partial.ordered, "{invalidate}");
        index
            .execute_batch("ROLLBACK TO partial; RELEASE partial")
            .unwrap();
    }
    // Even losing all resumable states must not cause a replay.
    index.execute("DELETE FROM summary_resume", []).unwrap();
    let before = super::rows_summarized();
    let (_, steps) = crate::fixture::steps(&mut index, |conn| {
        assert_eq!(super::run(conn).unwrap(), 1);
    });
    assert_eq!(super::rows_summarized(), before);
    assert_eq!(one(&w, query), expected);
    read();
    assert_eq!(super::run(&mut index).unwrap(), 0);
    steps
}

#[test]
fn adding_tool_counts_skips_the_ordered_fold_and_reads_calls_until_publication() {
    let short = upgrade_tool_counts(0);
    let long = upgrade_tool_counts(1200);
    println!(
        "tool-only upgrade, one call with 0 and 1,200 unrelated messages: {short} and {long} SQLite steps"
    );
    assert!(long <= short * 2, "{short} -> {long}");
}

#[test]
fn message_rules_rebuild_missing_results_without_replaying_the_session() {
    let mut w = WriterArchive::new();
    let mut messages = bash("a", 1, 1000, "cargo test", false, "failed");
    messages[0].usage.input = Some(41);
    messages[0].usage.output = Some(7);
    w.write("a", messages);
    w.writer.stop();
    let mut db = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    // Independently damage each *outdated* result. No ordered checkpoint
    // remains from which the worker could recover it.
    db.execute_batch(
        "DELETE FROM summary_resume;
         DELETE FROM session_tokens;
         DELETE FROM session_triage;
         UPDATE session SET tool_counts=NULL, error_count=0;
         DELETE FROM summary_state WHERE name IN ('tool_counts','triage','tokens');
         UPDATE meta SET value=json_remove(value,'$.tokens','$.triage','$.tool_counts')
           WHERE key='summary_versions';",
    )
    .unwrap();
    let before = super::rows_summarized();
    assert_eq!(super::run(&mut db).unwrap(), 1);
    assert_eq!(super::rows_summarized(), before);
    assert_eq!(
        one(&w, "SELECT input, output FROM session_tokens"),
        json!({"input":41,"output":7})
    );
    assert_eq!(
        one(
            &w,
            "SELECT failure_streak, unrecovered_failures FROM session_triage"
        ),
        json!({"failure_streak":1,"unrecovered_failures":1})
    );
    assert_eq!(
        one(&w, "SELECT error_count, tool_counts FROM session"),
        json!({"error_count":1,"tool_counts":"[[\"Bash\",\"error\",1]]"})
    );
    assert_eq!(super::run(&mut db).unwrap(), 0);
}

#[test]
fn ancestry_alone_needs_no_transcript_but_a_concurrent_edit_does() {
    let mut w = WriterArchive::new();
    w.write("a", prose("a", 1, 1000, "one"));
    w.writer.stop();
    let mut db = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    db.execute_batch("DELETE FROM summary_resume; DELETE FROM session_lineage;")
        .unwrap();
    crate::lineage::mark_pending(&db, "claude-code:a").unwrap();
    crate::lineage::mark_pending(&db, "claude-code:a").unwrap();
    let before = super::rows_summarized();
    assert_eq!(super::run(&mut db).unwrap(), 1);
    assert_eq!(super::rows_summarized(), before);
    assert_eq!(
        one(&w, "SELECT root,depth FROM session_lineage"),
        json!({"root":"claude-code:a","depth":0})
    );
    // A real mark without a row key can be mixed with a lineage change.
    crate::lineage::mark_pending(&db, "claude-code:a").unwrap();
    super::mark(
        &db,
        1,
        &crate::summary::Impact::messages(super::Key::past_every_row()),
        None,
    )
    .unwrap();
    assert_eq!(super::run(&mut db).unwrap(), 1);
    assert_eq!(super::rows_summarized(), before + 1);
}

/// A stale grouped-call result cannot clear an edit or expose the old
/// pairs as triples. A real mark at the end is also distinct from a
/// version-only mark, even if neither has been marked a second time.
#[test]
fn a_tool_counts_refresh_loses_to_a_concurrent_change() {
    let mut w = WriterArchive::new();
    w.write("a", bash("a", 1, 1_000, "exit 1", false, "failed"));
    w.writer.stop();
    let mut index = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    let versions = super::builtin_versions();
    index
        .execute_batch(
            "DELETE FROM summary_state WHERE name='tool_counts';
         UPDATE meta SET value=json_remove(value,'$.tool_counts') WHERE key='summary_versions';
         UPDATE session SET tool_counts=NULL;",
        )
        .unwrap();
    super::mark_moved_versions(&mut index, &versions).unwrap();
    let mut pending = None;
    let interrupted = super::Pass::new(&versions).run(
        &index,
        &mut |write| {
            assert!(write.finishes());
            assert!(write.sessions[0].folded.is_none());
            pending = Some(write);
            Err(crate::StoreError::WriterGone)
        },
        &|| false,
        true,
        &mut || Ok(()),
    );
    assert!(matches!(interrupted, Err(crate::StoreError::WriterGone)));
    let current = || {
        let pool = w.reads().unwrap();
        let reader = pool.reader().unwrap();
        super::is_current(reader.conn().unwrap(), "tool_counts", 1).unwrap()
    };
    assert!(!current());
    super::mark(
        &index,
        1,
        &crate::summary::Impact::messages(super::Key::start()),
        None,
    )
    .unwrap();
    let stale = super::apply(&index, &pending.unwrap(), &versions).unwrap();
    assert_eq!(stale.accepted, [false]);
    assert!(!current());
    assert_eq!(super::run(&mut index).unwrap(), 1);
    assert!(current());

    index
        .execute("DELETE FROM summary_state WHERE name='tool_counts'", [])
        .unwrap();
    super::mark(
        &index,
        1,
        &crate::summary::Impact::messages(super::Key::past_every_row()),
        None,
    )
    .unwrap();
    let prepared = super::Prepared::at(&index, 1, super::Allowance::Shared(16), &versions)
        .unwrap()
        .unwrap();
    assert_eq!(prepared.token.marked, 0);
    assert!(prepared.ordered);
    assert_eq!(super::run(&mut index).unwrap(), 1);
    assert!(current());
}

/// Two inputs about one session, written in the given order.
fn two_inputs(early_first: bool) -> Json {
    let mut w = WriterArchive::new();
    let mut early = Session::new(sid("s"), SessionKind::Subagent);
    early.offer_cwd("/a");
    early.offer_title("early", polylogue_model::TitleSource::Generated);
    early.git_branch = Some("main".into());
    early.tool_version = Some("1.0".into());
    early.mode = Some("interactive".into());
    let mut late = Session::new(sid("s"), SessionKind::Main);
    late.offer_cwd("/b");
    late.offer_cwd("/a");
    late.offer_title("late", polylogue_model::TitleSource::Generated);
    late.git_branch = Some("dev".into());
    late.mode = Some("bg".into());
    let writes = [
        ("in-early", early, prose("s", 1, 1_000, "first")),
        ("in-late", late, prose("s", 2, 5_000, "second")),
    ];
    let order: Vec<usize> = if early_first { vec![0, 1] } else { vec![1, 0] };
    for i in order {
        let (input, s, m) = writes[i].clone();
        w.write_from(input, s, m);
    }
    one(
        &w,
        "SELECT kind, title, title_source, cwd_json, cwd, branch, harness_version, mode FROM session",
    )
}

#[test]
fn session_facts_do_not_depend_on_arrival_order() {
    // A session's own facts: kind from the earliest input, an
    // equal-precedence title and the branch from the latest, working
    // directories by first use.
    let expected = json!({
        "kind": "subagent", "title": "late", "title_source": "generated",
        "cwd_json": "[\"/a\",\"/b\"]", "cwd": "/b", "branch": "dev", "harness_version": "1.0", "mode": "bg"
    });
    assert_eq!(two_inputs(true), expected);
    assert_eq!(two_inputs(false), expected);
}

#[test]
fn session_read_preserves_every_recorded_fact() {
    let mut w = WriterArchive::new();
    let mut session = Session::new(sid("export:identity"), SessionKind::Subagent);
    session.offer_title("An exact title", polylogue_model::TitleSource::Custom);
    session.offer_cwd("/first");
    session.offer_cwd("/second");
    session.git_branch = Some("topic".into());
    session.tool_version = Some("1.2.3".into());
    session.started = polylogue_model::Timestamp::from_unix_ms(1234);
    session.mode = Some("bg".into());
    w.write_session(
        session.clone(),
        prose("export:identity", 1, 1234, "A message"),
    );
    let reads = crate::ReadPool::open(&w.archive).unwrap();
    let reader = reads.reader().unwrap();
    assert_eq!(reader.session(&session.id).unwrap(), Some(session.clone()));
    let messages = reader.messages(&session.id, false).unwrap();
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].session, session.id);
    assert_eq!(
        messages[0].blocks,
        [polylogue_model::Block::Text {
            text: "A message".into()
        }]
    );
    assert_eq!(
        messages[0].at,
        polylogue_model::Timestamp::from_unix_ms(1234)
    );
}

/// A subagent forked with its parent's context: its first user message is
/// the harness's fork instructions, and its metadata names the task.
fn forked_subagent(w: &mut WriterArchive, description: Option<&str>) {
    use polylogue_model::{Event, Output, TimeQuality};
    w.write("parent", prose("parent", 1, 1_000, "Plan the migration"));
    let child = sid("agent-fork");
    let messages = prose(
        "agent-fork",
        1,
        2_000,
        "<fork-boilerplate>\nYou are a worker fork.\n</fork-boilerplate>\nRun the audit",
    );
    let mut events = vec![Event {
        session: Some(child.clone()),
        kind: "fork_context".into(),
        at: None,
        at_quality: TimeQuality::Unknown,
        at_precision: None,
        at_until: None,
        after: None,
        range: Some((0, 1)),
        data: json!({"type":"fork-context-ref","parentSessionId":"parent"}),
    }];
    if let Some(description) = description {
        events.push(Event {
            session: Some(child.clone()),
            kind: "subagent_meta".into(),
            at: None,
            at_quality: TimeQuality::Unknown,
            at_precision: None,
            at_until: None,
            after: None,
            range: Some((1, 2)),
            data: json!({"agentType":"fork","description":description}),
        });
    }
    let output = Output {
        sessions: vec![Session::new(child.clone(), SessionKind::Subagent)],
        messages: messages
            .into_iter()
            .enumerate()
            .map(|(i, message)| polylogue_model::MessageRow {
                response: None,
                page_text: false,
                id_kind: polylogue_model::IdKind::Native,
                offset: i as u64,
                end: i as u64 + 1,
                message,
                attributes: Default::default(),
            })
            .collect(),
        links: vec![polylogue_model::Link {
            kind: polylogue_model::LinkKind::Spawn,
            copies_prefix: true,
            reason: None,
            parent: sid("parent"),
            child,
            branch_point: Some(polylogue_model::MessageId::parse("claude-code:parent-p1").unwrap()),
            call_id: None,
            evidence: "fork-context-ref".into(),
        }],
        events: events.into_iter().map(Into::into).collect(),
        ..Output::default()
    };
    w.write_output(
        "input-agent-fork",
        "claude-code",
        "/p/agent-fork",
        output,
        2,
    );
    w.writer.summarize().unwrap();
}

#[test]
fn a_display_title_without_a_prose_prompt_is_unknown() {
    // The fork instructions are not a prompt, and the spawning call's
    // description is not a title: the display title stays unknown.
    for description in [Some("Audit the identity schemes"), None] {
        let mut w = WriterArchive::new();
        forked_subagent(&mut w, description);
        assert_eq!(
            one(
                &w,
                "SELECT prompt_title FROM session WHERE id = 'claude-code:agent-fork'"
            ),
            json!({"prompt_title": null})
        );
    }
}

#[test]
fn fork_with_parents_shows_inherited_count() {
    let mut w = WriterArchive::new();
    forked_subagent(&mut w, Some("Audit"));
    let pool = crate::ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    let child = sid("agent-fork");
    let selection = reader.select_messages(&child, true).unwrap();
    assert!(selection.parents().complete(), "{:?}", selection.parents());
    // The parent's prompt up to the branch point comes before the fork's
    // own message.
    let shown = reader.messages(&child, true).unwrap();
    assert_eq!(shown.len(), 2, "{shown:?}");
}

/// SQLite steps of a summary pass after one of `sessions` summarized
/// sessions changed.
fn summary_steps(sessions: i64) -> u64 {
    let mut index = rusqlite::Connection::open_in_memory().unwrap();
    crate::schema::create_index(&index).unwrap();
    crate::sql_functions::register(&index).unwrap();
    index
        .execute(
            "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < ?1)
             INSERT INTO session(id, origin, native_id, kind, commit_number)
             SELECT 'test:s' || i, 'test', 's' || i, 'main', 1 FROM n",
            [sessions],
        )
        .unwrap();
    crate::summary::mark_every_session(&index).unwrap();
    super::run(&mut index).unwrap();
    crate::summary::mark(
        &index,
        1,
        &crate::summary::Impact::messages(super::Key::start()),
        None,
    )
    .unwrap();
    // Statements the first pass cached are prepared again after a schema
    // change, a number of times that depends on that pass's history; the
    // measured pass starts with none cached.
    index.flush_prepared_statement_cache();
    let (summarized, steps) = crate::fixture::steps(&mut index, |index| super::run(index).unwrap());
    assert_eq!(summarized, 1);
    steps
}

#[test]
fn summary_discovery_steps_independent_of_session_count() {
    let (small, large) = (summary_steps(10), summary_steps(2_000));
    assert!(large <= small + 100, "{small} steps became {large}");
}

/// Before each pass over a session its size is estimated against an
/// allowance. A live session holds hundreds of thousands of events.
#[test]
fn a_session_over_half_the_allowance_by_row_count_alone_skips_payloads() {
    let index = rusqlite::Connection::open_in_memory().unwrap();
    crate::schema::create_index(&index).unwrap();
    crate::sql_functions::register(&index).unwrap();
    index
        .execute_batch(
            "PRAGMA foreign_keys = OFF;
             INSERT INTO session(id, origin, native_id, kind, commit_number)
             VALUES ('test:s', 'test', 's', 'main', 1);
             WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 200)
             INSERT INTO event(id, session_pk, position, kind, session_order, statement_pk)
             SELECT 'e' || i, 1, i, 'queue', CAST(i AS BLOB), i FROM n;
             DROP TABLE event_parse;",
        )
        .unwrap();
    assert_eq!(super::owners::estimate_kib(&index, 1, 199).unwrap(), 200);
    assert_eq!(super::owners::estimate_kib(&index, 1, 399).unwrap(), 400);
    // Two exactly half-sized folds might fit. Inspect the payload sizes.
    assert!(super::owners::estimate_kib(&index, 1, 400).is_err());

    // Even when the background budget could cover every row, admission
    // must not reopen an unbounded history of payloads on every append.
    let extend = |start: i64, end: i64| {
        index
            .execute(
                "WITH RECURSIVE n(i) AS (SELECT ?1 UNION ALL SELECT i+1 FROM n WHERE i < ?2)
             INSERT INTO event(id, session_pk, position, kind, session_order, statement_pk)
             SELECT 'e' || i, 1, i, 'queue', CAST(i AS BLOB), i FROM n",
                [start, end],
            )
            .unwrap();
    };
    let measure = || {
        let budget = crate::memory::SUMMARY_WORK >> 10;
        let (charge, steps) = crate::fixture::steps(&index, |_| {
            super::owners::estimate_kib(&index, 1, budget).unwrap()
        });
        assert!(charge > budget);
        steps
    };
    extend(201, 17_000);
    let first = measure();
    extend(17_001, 34_000);
    let second = measure();
    eprintln!("fold admission 17000 vs 34000 events: {first} vs {second} VM steps");
    assert_eq!(first, second);
    // A prior large publication needs no second population walk. An
    // underestimate, including one made stale by growth, still counts.
    index
        .execute("UPDATE session SET message_count=17000 WHERE pk=1", [])
        .unwrap();
    let solo = measure();
    assert!(solo * 100 < second, "{solo} vs {second}");
    index
        .execute("UPDATE session SET message_count=1 WHERE pk=1", [])
        .unwrap();
    assert!(measure() > solo * 100);
}

/// Writes sessions `from..to` from one input of their own, each a prompt and
/// 20 shell calls, so shell calls are most of the archive's calls, as in a
/// real one.
fn write_shell_sessions(w: &mut WriterArchive, from: u32, to: u32) {
    let mut sessions = Vec::new();
    let mut messages = Vec::new();
    for n in from..to {
        let name = format!("bulk{n}");
        sessions.push(Session::new(sid(&name), SessionKind::Main));
        messages.extend(prose(&name, 0, 1_000, "run the tests"));
        for call in 1..=20 {
            messages.extend(bash(
                &name,
                call,
                1_000 + i64::from(call) * 10,
                "cargo test",
                true,
                "ok",
            ));
        }
    }
    let records = messages.len() as u64;
    let output = polylogue_model::Output {
        sessions,
        messages: messages
            .into_iter()
            .enumerate()
            .map(|(i, message)| polylogue_model::MessageRow {
                response: None,
                page_text: false,
                id_kind: polylogue_model::IdKind::Native,
                offset: i as u64,
                end: i as u64 + 1,
                message,
                attributes: Default::default(),
            })
            .collect(),
        ..polylogue_model::Output::default()
    };
    w.write_output(
        &format!("input-bulk-{from}"),
        "claude-code",
        &format!("/p/bulk-{from}"),
        output,
        records,
    );
}

/// SQLite steps of computing every summary of the session `name` from its
/// first row, as after a rebuild, on an index without planner statistics.
fn steps_to_summarize_from_start(w: &WriterArchive, name: &str) -> u64 {
    let mut index = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    crate::sql_functions::register(&index).unwrap();
    index
        .execute_batch("DROP TABLE IF EXISTS sqlite_stat1")
        .unwrap();
    let pk: i64 = index
        .query_row(
            "SELECT pk FROM session WHERE id = ?1",
            [format!("claude-code:{name}")],
            |r| r.get(0),
        )
        .unwrap();
    index
        .execute("DELETE FROM summary_state WHERE session_pk = ?1", [pk])
        .unwrap();
    crate::summary::mark(
        &index,
        pk,
        &crate::summary::Impact::messages(super::Key::start()),
        None,
    )
    .unwrap();
    let (summarized, steps) = crate::fixture::steps(&mut index, |index| super::run(index).unwrap());
    assert_eq!(summarized, 1);
    steps
}

/// Each summary reads its session's rows through an index led by the
/// session (docs/measures.md: derived data is computed at session grain), so
/// its cost does not grow with the calls other sessions hold, even where
/// one action is most of the archive's calls and the planner has no
/// statistics.
#[test]
fn summarizing_a_session_costs_the_same_however_many_calls_other_sessions_hold() {
    let mut w = WriterArchive::new();
    write_shell_sessions(&mut w, 0, 10);
    let mut target = prose("target", 0, 1_000, "fix the build");
    target.extend(bash("target", 1, 1_010, "cargo build", false, "error"));
    target.extend(bash("target", 2, 1_020, "cargo build", true, "ok"));
    w.write("target", target);
    let reads = crate::ReadPool::with_budget(&w.archive, 1, 8 << 20).unwrap();
    assert_eq!(
        reads
            .reader()
            .unwrap()
            .query(
                "SELECT command_norm FROM tool_call
                 WHERE session_pk=(SELECT pk FROM session WHERE id='claude-code:target')
                 ORDER BY at",
                &[],
            )
            .unwrap(),
        vec![
            json!({"command_norm":"cargo build"}),
            json!({"command_norm":"cargo build"}),
        ]
    );
    drop(reads);
    // Rows of other sessions on both sides of the target's in every index,
    // so a range read ends at a neighbour's row in both measurements.
    for from in [10, 20] {
        write_shell_sessions(&mut w, from, from + 10);
    }
    let before = steps_to_summarize_from_start(&w, "target");
    for from in (30..110).step_by(10) {
        write_shell_sessions(&mut w, from, from + 10);
    }
    // Not exactly equal: the passed-without-result update takes a few steps
    // fewer once more rows surround the session's. A read of other
    // sessions' calls adds thousands.
    let after = steps_to_summarize_from_start(&w, "target");
    assert!(after <= before, "{before} steps became {after}");

    let index = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    let plan: Vec<String> = index
        .prepare(&format!(
            "EXPLAIN QUERY PLAN {}",
            super::tool_calls::SHELL_CALLS
        ))
        .unwrap()
        .query_map([1], |r| r.get(3))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    assert_eq!(plan.len(), 1, "{plan:?}");
    assert!(
        plan[0].starts_with("SEARCH tool_call USING INDEX tool_call_")
            && plan[0].contains("(session_pk=?"),
        "{plan:?}"
    );
}

#[test]
fn noop_derive_leaves_session_changed() {
    let mut w = WriterArchive::new();
    w.write("a", prose("a", 1, 1_000, "a first prompt"));
    let state = |w: &WriterArchive| {
        (
            w.rows("SELECT id, commit_number FROM session ORDER BY id"),
            w.rows("SELECT value FROM meta WHERE key = 'commit_number'"),
        )
    };
    let before = state(&w);
    assert_eq!(w.writer.summarize().unwrap(), 0);
    assert_eq!(state(&w), before);
    // A derive that has work moves no session's `changed` either: the later
    // session keeps the counter of the write that stored its rows.
    let pause = w.writer.sender().pause_summary_for_test();
    w.write_underived("b", prose("b", 1, 2_000, "another prompt"));
    pause.wait().unwrap();
    let stored_at: i64 = state(&w).1[0]["value"].as_str().unwrap().parse().unwrap();
    let stored =
        w.rows("SELECT commit_number FROM session WHERE id = 'claude-code:b'")[0]["commit_number"]
            .as_i64()
            .unwrap();
    assert!(stored <= stored_at);
    pause.release();
    w.writer.summarize().unwrap();
    let (sessions, counter) = state(&w);
    let counter: i64 = counter[0]["value"].as_str().unwrap().parse().unwrap();
    assert!(counter > stored_at, "the derive wrote after the rows");
    assert_eq!(sessions[0], before.0[0]);
    assert_eq!(sessions[1]["commit_number"].as_i64().unwrap(), stored);
}

#[test]
fn user_write_served_between_derive_commits() {
    let w = WriterArchive::new();
    let sessions = 2_000;
    let output = polylogue_model::Output {
        sessions: (0..sessions)
            .map(|n| Session::new(sid(&format!("s{n}")), SessionKind::Main))
            .collect(),
        messages: (0..sessions)
            .map(|n| polylogue_model::MessageRow {
                response: None,
                page_text: false,
                id_kind: polylogue_model::IdKind::Native,
                offset: n,
                end: n + 1,
                message: prose(&format!("s{n}"), 1, 1_000, "a prompt").remove(0),
                attributes: Default::default(),
            })
            .collect(),
        ..polylogue_model::Output::default()
    };
    let mut w = w;
    w.write_output("input-many", "claude-code", "/p/many", output, sessions);
    // The first derive installs the built index; then, as after their rows
    // changed, every session is pending again.
    w.writer.summarize().unwrap();
    let index = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    index
        .execute(
            "INSERT INTO summary_pending(session_pk, from_order) SELECT pk, X'' FROM session WHERE true
             ON CONFLICT(session_pk) DO UPDATE SET from_order = X''",
            [],
        )
        .unwrap();
    let pending = || -> i64 {
        index
            .query_row("SELECT count(*) FROM summary_pending", [], |r| r.get(0))
            .unwrap()
    };
    let sender = w.writer.sender();
    let object = polylogue_query::plan::prepare(
        "sessions where title:between",
        &polylogue_query::Bindings::default(),
    )
    .unwrap()
    .query_object()
    .unwrap();
    let pause = crate::fault::pause("write.user_queued", object.id.to_string());
    std::thread::scope(|scope| {
        let deriving = scope.spawn(|| sender.summarize().unwrap());
        // The user write is queued once the derive has committed its first
        // transaction.
        while pending() == i64::try_from(sessions).unwrap() {
            std::thread::yield_now();
        }
        let writing = scope.spawn(|| {
            sender
                .archive()
                .query_objects(vec![object.clone()], None)
                .unwrap()
        });
        pause.wait().unwrap();
        let remaining = pending();
        assert!(
            remaining > 0 && remaining < i64::try_from(sessions).unwrap(),
            "{remaining}"
        );
        pause.release();
        writing.join().unwrap();
        assert!(deriving.join().unwrap() > 0);
    });
    assert_eq!(pending(), 0);
}

#[test]
fn a_lookup_answers_for_the_sessions_under_it_and_changes_none_of_their_rows() {
    let mut w = WriterArchive::new();
    for (name, cwd) in [
        ("a", "/r/project/x/sub"),
        ("b", "/r/project/x"),
        ("c", "/r/project/xy"),
        ("d", "/r/other"),
    ] {
        let mut s = Session::new(sid(name), SessionKind::Main);
        s.offer_cwd(cwd);
        w.write_session(s, prose(name, 1, 1_000, "hi"));
    }
    let state = |w: &WriterArchive| {
        w.rows(&format!(
            "SELECT id, {} AS repo, commit_number, summary_commit_number FROM session s ORDER BY id",
            crate::places::attribution::session("s", "repo")
        ))
    };
    let before = state(&w);
    // A lookup collector's record, written on an input of its own.
    let mut lookup = crate::fixture::writer::step(
        "input-lookups",
        "repo-lookup",
        "repo-lookup:/r/project/x",
        polylogue_model::Output {
            directories: vec![crate::fixture::writer::checkout(
                "/r/project/x",
                Some("https://example.com/x"),
                &["abc"],
            )],
            ..polylogue_model::Output::default()
        },
        0,
        1,
    );
    let mut raw = lookup.clone();
    raw.parse.clear();
    let stored = w
        .writer
        .store_bytes(w.archive.prepare_bytes(&b"r\n"[..]).unwrap(), raw)
        .unwrap();
    lookup.change = crate::Change::Reparse {
        chain: stored.chain,
    };
    lookup.observation = None;
    w.writer.send(lookup).unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    // Two sessions lie under the lookup.
    w.writer.summarize().unwrap();
    let after = state(&w);
    let repo = "example.com/x";
    for (before, after) in before.iter().zip(&after) {
        let under = ["claude-code:a", "claude-code:b"].contains(&after["id"].as_str().unwrap());
        for column in ["commit_number", "summary_commit_number"] {
            assert_eq!(after[column], before[column], "{after}");
        }
        assert_eq!(
            after["repo"],
            if under { json!(repo) } else { Json::Null },
            "{after}"
        );
    }
}

/// Waits up to a minute for `done`; a writer that waited for the held
/// derivation would never answer.
fn within_a_minute<T>(done: &std::sync::mpsc::Receiver<T>, what: &str) -> T {
    done.recv_timeout(std::time::Duration::from_secs(60))
        .unwrap_or_else(|_| panic!("{what} waited for the held derivation"))
}

#[test]
fn a_held_derivation_does_not_hold_parse_commits() {
    let mut w = WriterArchive::new();
    let sender = w.writer.sender();
    // The summary thread stops after computing its unordered step, as a slow
    // derivation would, before the writer is sent anything. The summary
    // worker runs after each commit, so it is held before the first one.
    let pause = sender.pause_summary_for_test();
    w.write_underived("a", prose("a", 1, 1_000, "the first session"));
    let installed = w.archive.index_db();
    let index = || rusqlite::Connection::open(&installed).unwrap();
    let title = |id: &str| -> Option<String> {
        index()
            .query_row(
                "SELECT prompt_title FROM session WHERE id = ?1",
                [format!("claude-code:{id}")],
                |r| r.get(0),
            )
            .unwrap()
    };
    std::thread::scope(|scope| {
        let deriving = scope.spawn(|| sender.summarize().unwrap());
        pause.wait().unwrap();
        let (written, done) = std::sync::mpsc::sync_channel(1);
        let w = &mut w;
        let writing = scope.spawn(move || {
            for n in 0..3 {
                w.write_underived(
                    &format!("b{n}"),
                    prose(&format!("b{n}"), 1, 2_000, "parsed meanwhile"),
                );
                written.send(()).unwrap();
            }
        });
        for _ in 0..3 {
            within_a_minute(&done, "a parse commit");
        }
        writing.join().unwrap();
        for n in 0..3 {
            let rows: i64 = index()
                .query_row(
                    "SELECT count(*) FROM message m JOIN session s ON s.pk = m.session_pk
                     WHERE s.id = ?1",
                    [format!("claude-code:b{n}")],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(rows, 1);
        }
        // Nothing of the held pass is stored yet.
        assert_eq!(title("a"), None);
        pause.release();
        deriving.join().unwrap();
    });
    // The held pass and the passes after it summarize every session.
    w.writer.summarize().unwrap();
    assert_eq!(title("a").as_deref(), Some("the first session"));
    assert_eq!(title("b0").as_deref(), Some("parsed meanwhile"));
}

#[test]
fn a_value_computed_from_rows_that_changed_is_not_stored() {
    let mut w = WriterArchive::new();
    let sender = w.writer.sender();
    // Held before the first commit: the summary worker runs after each one.
    let pause = sender.pause_summary_for_test();
    w.write_underived("a", prose("a", 1, 1_000, "the first prompt"));
    let installed = w.archive.index_db();
    let state = || -> (Option<i64>, i64, i64, i64) {
        rusqlite::Connection::open(&installed)
            .unwrap()
            .query_row(
                "SELECT (SELECT sp.last_at FROM session_timing sp WHERE sp.session_pk = s.pk),
                        s.message_count,
                        (SELECT count(*) FROM summary_pending d WHERE d.session_pk = s.pk),
                        (SELECT count(*) FROM summary_state d WHERE d.session_pk = s.pk)
                 FROM session s WHERE s.id = 'claude-code:a'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .unwrap()
    };
    std::thread::scope(|scope| {
        let deriving = scope.spawn(|| sender.summarize().unwrap());
        // Computed from the session's first message; the second arrives
        // before the writer is sent the values.
        pause.wait().unwrap();
        let (written, done) = std::sync::mpsc::sync_channel(1);
        let w = &mut w;
        scope.spawn(move || {
            w.write_underived("a", prose("a", 2, 3_000, "a later prompt"));
            written.send(()).unwrap();
        });
        within_a_minute(&done, "the append");
        // The next pass, which the append asked for, is held too, so what
        // the first one stored can be read before anything else runs.
        let next = sender.pause_summary_for_test();
        pause.release();
        next.wait().unwrap();
        // Nothing the first pass computed was stored, and the session is
        // still pending.
        assert_eq!(state(), (None, 0, 1, 0));
        next.release();
        deriving.join().unwrap();
    });
    w.writer.summarize().unwrap();
    assert_eq!(state(), (Some(3_000), 2, 0, super::rules().count() as i64));
}

#[test]
fn a_stop_reaches_the_summary_thread_before_writer_teardown() {
    let mut w = WriterArchive::new();
    let sender = w.writer.sender();
    let stop = w.archive.stop().clone();
    // Held before the first commit: the summary worker runs after each one.
    let pause = sender.pause_summary_for_test();
    w.write_underived("a", prose("a", 1, 1_000, "the first session"));
    std::thread::scope(|scope| {
        let deriving = scope.spawn(|| sender.summarize());
        pause.wait().unwrap();
        stop.cancel();
        pause.release();
        assert!(matches!(
            deriving.join().unwrap(),
            Err(crate::StoreError::WriterGone)
        ));
    });
    // The pass remains pending instead of being reported fully derived. Its
    // already committed steps are valid and the next writer finishes it.
    let index = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    assert_eq!(
        index
            .query_row("SELECT count(*) FROM summary_pending", [], |r| r
                .get::<_, i64>(0))
            .unwrap(),
        1
    );
    drop(index);
    drop(w.writer);
    // The next writer's summary worker finishes it at start.
    let writer = crate::writer::Writer::start(&w.archive.reopened()).unwrap();
    writer.summarize().unwrap();
    let index = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    assert_eq!(
        index
            .query_row("SELECT count(*) FROM summary_pending", [], |r| r
                .get::<_, i64>(0))
            .unwrap(),
        0
    );
}

mod revealed_lines;

/// The summary worker's cost of an append follows the append: one message
/// appended to a session of 10,000 is folded from the state the previous
/// run kept, reading only the new row, and gives what folding every row
/// from the start gives; only its own transcript lines are written.
#[test]
fn appending_one_message_to_a_long_session_reads_the_appended_row() {
    let mut w = WriterArchive::new();
    let mut messages = Vec::new();
    for n in 0..10_000 {
        messages.extend(prose("s", n, 1_000 + i64::from(n) * 20, "a question"));
    }
    w.write("s", messages);
    // The summary worker computes the append and is held before applying
    // it, so the session stays pending from the appended row.
    let pause = w.writer.sender().pause_summary_for_test();
    let before = super::lines::counted::now();
    w.write_underived("s", prose("s", 10_000, 500_000, "one more question"));
    pause.wait().unwrap();
    let index = crate::archive::open_read(&w.archive.index_db()).unwrap();
    crate::sql_functions::register(&index).unwrap();
    let (pk, from): (i64, Vec<u8>) = index
        .query_row(
            "SELECT s.pk, d.from_order FROM session s JOIN summary_pending d ON d.session_pk = s.pk
             WHERE s.id = 'claude-code:s'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap();
    let run = super::ordered::OrderedSummaryDriver {
        conn: &index,
        end_states: None,
    };
    let appended = run.session(pk, &super::Key(from)).unwrap();
    assert_eq!(appended.read, 1);
    let whole = run.session(pk, &super::Key::start()).unwrap();
    assert_eq!(whole.read, 10_001);
    // Layout visits only the append. It takes the new entries from
    // composition and writes only the two new lines.
    let after = super::lines::counted::now();
    assert_eq!([1, 2, 3].map(|i| after[i] - before[i]), [1, 0, 2]);
    // An older fold mark must not widen the next transcript change.
    for n in 1..=3 {
        let before = super::lines::counted::now();
        w.write_underived(
            "s",
            prose("s", 10_000 + n, 500_000 + i64::from(n), "a new prompt"),
        );
        let after = super::lines::counted::now();
        assert_eq!([1, 2, 3].map(|i| after[i] - before[i]), [1, 0, 2]);
    }
    pause.release();
    assert_eq!(appended.output.counts, whole.output.counts);
    assert_eq!(appended.output.values, whole.output.values);
    assert_eq!(
        serde_json::to_value(appended.output.span.as_deref()).unwrap(),
        serde_json::to_value(whole.output.span.as_deref()).unwrap()
    );
}

/// A session appended to while it is folded from its first row keeps the
/// fold's states before the append: the fold's outputs are stale and are
/// not applied, but the next fold resumes near the append instead of from
/// the first row. Without this a session appended to faster than a whole
/// fold takes is folded from its first row for ever.
#[test]
fn a_fold_outrun_by_an_append_keeps_its_states_before_the_append() {
    let mut w = WriterArchive::new();
    let mut messages = Vec::new();
    for n in 0..3_000 {
        messages.extend(prose("s", n, 1_000 + i64::from(n) * 20, "a question"));
    }
    w.write("s", messages);
    // A change reaching the first row (as a whole composition does) marks
    // the summarized session pending from there.
    {
        let index = rusqlite::Connection::open(w.archive.index_db()).unwrap();
        let pk: i64 = index
            .query_row(
                "SELECT pk FROM session WHERE id = 'claude-code:s'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        super::mark(
            &index,
            pk,
            &crate::summary::Impact::messages(super::Key::start()),
            None,
        )
        .unwrap();
        let marks = || {
            index
                .query_row(
                    "SELECT count(*) FROM summary_mark WHERE session_pk=?1",
                    [pk],
                    |r| r.get::<_, i64>(0),
                )
                .unwrap()
        };
        assert_eq!(marks(), 0);
        // A later mark can be needed to salvage a fold taken at zero.
        super::mark(
            &index,
            pk,
            &crate::summary::Impact::messages(super::Key::past_every_row()),
            None,
        )
        .unwrap();
        assert_eq!(marks(), 1);
    }
    let pause = w.writer.sender().pause_summary_for_test();
    w.write_underived("s", prose("s", 3_000, 500_000, "one more question"));
    // The fold from the first row is computed and held before it applies,
    // and the session is appended to meanwhile.
    pause.wait().unwrap();
    w.write_underived("s", prose("s", 3_001, 500_100, "and another"));
    let before = super::rows_summarized();
    pause.release();
    w.writer.summarize().unwrap();
    let read = super::rows_summarized() - before;
    assert!(
        read <= super::ordered::EVERY + 1,
        "the fold after the append read {read} rows"
    );
    let index = crate::archive::open_read(&w.archive.index_db()).unwrap();
    let (count, pending): (i64, i64) = index
        .query_row(
            "SELECT message_count, (SELECT count(*) FROM summary_pending)
             FROM session WHERE id = 'claude-code:s'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap();
    assert_eq!((count, pending), (3_002, 0));
}

#[test]
fn rejected_fold_keeps_the_first_issue_evidence() {
    let links = "SELECT repo, number, t.call_id FROM issue_link i
                 JOIN tool_call t ON t.call_block_pk=i.evidence_block_pk";
    let call = || {
        bash(
            "s",
            1,
            1_000,
            "inspect",
            true,
            "https://github.com/example/morrow/issues/7",
        )
    };
    let expected = [json!({"repo":"example/morrow", "number":7, "call_id":"t1"})];
    let mut w = WriterArchive::new();
    w.write("s", prose("s", 0, 100, "investigate"));
    let pause = w.writer.sender().pause_summary_for_test();
    w.write_underived("s", call());
    pause.wait().unwrap();
    w.write_underived("s", prose("s", 2, 2_000, "later"));
    pause.release();
    w.writer.summarize().unwrap();
    assert_eq!(w.rows(links), expected);

    let mut clean = WriterArchive::new();
    let mut rows = prose("s", 0, 100, "investigate");
    rows.extend(call());
    rows.extend(prose("s", 2, 2_000, "later"));
    clean.write("s", rows);
    assert_eq!(clean.rows(links), expected);
}

const INTERVALS: &str =
    "SELECT ordinal, message, position, call, party, activity, mode, started_at,
    ended_at, evidence, cause, tokens, coverage, next_check FROM session_interval ORDER BY ordinal";

/// The next fold resumes after the rows a rejected one read, so the
/// intervals of those rows are kept from the rejected fold, with the check
/// that followed each edit whether it came before or after the rejection,
/// also when a later call a script ran has the session's intervals read whole.
#[test]
fn a_rejected_fold_keeps_the_intervals_before_the_append() {
    let edit = || {
        let mut edit = call(
            "s",
            1,
            1_000,
            "Edit",
            None,
            serde_json::Value::Null,
            Ok("done"),
        );
        for block in &mut edit[0].blocks {
            if let polylogue_model::Block::ToolCall { action, .. } = block {
                *action = polylogue_model::ToolAction::FileEdit;
            }
        }
        edit
    };
    let check = |n, at| bash("s", n, at, "cargo test", true, "passed");
    for (checked_before, script) in [(true, false), (false, false), (true, true), (false, true)] {
        let mut outrun = edit();
        let mut later = prose("s", 4, 4_000, "later");
        if checked_before {
            outrun.extend(check(2, 2_000));
        } else {
            later.extend(check(5, 5_000));
        }
        if script {
            let mut ran = bash("s", 3, 3_000, "ls", true, "listed");
            for block in &mut ran[0].blocks {
                if let polylogue_model::Block::ToolCall { run_by_script, .. } = block {
                    *run_by_script = true;
                }
            }
            outrun.extend(ran);
        }
        let mut w = WriterArchive::new();
        w.write("s", prose("s", 0, 100, "change it"));
        let pause = w.writer.sender().pause_summary_for_test();
        w.write_underived("s", outrun.clone());
        pause.wait().unwrap();
        w.write_underived("s", later.clone());
        pause.release();
        w.writer.summarize().unwrap();

        let mut clean = WriterArchive::new();
        let mut rows = prose("s", 0, 100, "change it");
        rows.extend(outrun);
        rows.extend(later);
        clean.write("s", rows);
        let expected = clean.rows(INTERVALS);
        assert_eq!(
            expected
                .iter()
                .filter(|row| !row["next_check"].is_null())
                .count(),
            1,
            "{expected:?}"
        );
        assert_eq!(w.rows(INTERVALS), expected, "{checked_before} {script}");
    }
}

/// A recorded clock changes the interval of a call before it; withdrawing
/// the record gives the call its own times again.
#[test]
fn a_withdrawn_clock_leaves_no_interval_it_timed() {
    let session = || Session::new(sid("s"), SessionKind::Main);
    let mut w = WriterArchive::new();
    w.write("s", prose("s", 0, 100, "check it"));
    w.write("s", bash("s", 1, 1_000, "cargo test", true, "passed"));
    let expected = w.rows(INTERVALS);
    let mut clock = event(
        "claude-code:s",
        "item_time",
        1_500,
        Some("claude-code:s-r1"),
    );
    clock.data = json!({"item_id":"t1", "started_at_ms":1_200, "completed_at_ms":1_400});
    w.events.push(clock);
    w.write_from("clock", session(), vec![]);
    let timed = w.rows(INTERVALS);
    assert!(
        timed.iter().any(|row| row["evidence"] == "item_time"),
        "{timed:?}"
    );
    w.reparse_session("clock", session(), vec![]);
    assert_eq!(w.rows(INTERVALS), expected);
}

#[test]
fn rejected_fold_withdraws_issue_evidence_when_only_the_result_changes() {
    let mut w = WriterArchive::new();
    let session = || Session::new(sid("s"), SessionKind::Main);
    let mut pair = bash(
        "s",
        1,
        1_000,
        "inspect",
        true,
        "https://github.com/example/morrow/issues/7",
    );
    let result = pair.pop().unwrap();
    w.write("s", pair);
    w.write_from("result", session(), vec![result]);
    let links = "SELECT number FROM issue_link";
    assert_eq!(w.rows(links), [json!({"number":7})]);

    // Replacing a different input leaves the call block and its link intact
    // until the new fold publishes.
    let mut replacement = bash("s", 1, 1_000, "inspect", true, "no reference");
    let pause = w.writer.sender().pause_summary_for_test();
    w.reparse_session_underived("result", session(), vec![replacement.pop().unwrap()]);
    pause.wait().unwrap();
    assert_eq!(w.rows(links), [json!({"number":7})]);
    w.write_underived("s", prose("s", 2, 2_000, "later"));
    pause.release();
    w.writer.summarize().unwrap();
    assert!(w.rows(links).is_empty());
}

#[test]
fn copied_call_time_follows_result_visibility_in_both_session_orders() {
    use polylogue_model::{Block, LinkKind, Timestamp};

    let timing = "SELECT tool_sum_ms, tool_untimed, tool_no_result FROM session_timing t
                  JOIN session s ON s.pk=t.session_pk WHERE s.id='claude-code:b'";
    let timed = json!({"tool_sum_ms":2000, "tool_untimed":0, "tool_no_result":0});
    let untimed = json!({"tool_sum_ms":null, "tool_untimed":1, "tool_no_result":0});
    for child_first in [false, true] {
        let mut w = WriterArchive::new();
        let mut origin = bash("a", 1, 1_000, "inspect original", true, "done");
        origin[0].blocks.push(Block::Text {
            text: "original".into(),
        });
        origin[1].at = Timestamp::from_unix_ms(3_000);
        origin[1].parent = Some(origin[0].id.clone());
        let mut sibling = prose("a", 2, 4_000, "other branch").remove(0);
        sibling.parent = Some(origin[0].id.clone());
        origin.push(sibling);
        let mut copy = bash("b", 1, 1_000, "inspect copy", true, "unused").remove(0);
        copy.id = origin[0].id.clone();
        copy.blocks.push(Block::Text {
            text: "copy".into(),
        });
        if child_first {
            w.write("b", prose("b", 0, 100, "begin"));
        }
        w.write("a", origin);
        w.links
            .push(link(LinkKind::Fork, "claude-code:a", "claude-code:b"));
        w.write("b", vec![copy]);
        assert_eq!(
            w.session_pk("claude-code:b") < w.session_pk("claude-code:a"),
            child_first
        );
        assert_eq!(
            w.rows(
                "SELECT m.copy_of, t.result_message_id FROM tool_call t
                    JOIN block b ON b.pk=t.call_block_pk JOIN message m ON m.pk=b.message_pk
                    WHERE m.copy_of IS NOT NULL"
            ),
            [json!({"copy_of":"claude-code:a-c1","result_message_id":"claude-code:a-r1"})]
        );
        assert_eq!(one(&w, timing), timed);
        for (at, leaf, expected) in [
            (5_000, "claude-code:a-p2", &untimed),
            (6_000, "claude-code:a-r1", &timed),
        ] {
            let mut marker = event("claude-code:a", "active_leaf", at, Some(leaf));
            let start = w.next_byte("input-a");
            marker.range = Some((start, start + 1));
            w.events.push(marker);
            w.write("a", vec![]);
            assert_eq!(&one(&w, timing), expected);
            if expected == &untimed {
                // A settled copy written before visibility reached other sessions.
                w.writer.stop();
                let conn = rusqlite::Connection::open(w.archive.index_db()).unwrap();
                conn.execute(
                    "UPDATE session_timing SET tool_sum_ms=2000, tool_untimed=0
                     WHERE session_pk=(SELECT pk FROM session WHERE id='claude-code:b')",
                    [],
                )
                .unwrap();
                age_ordered_rule(&conn, "session_span", 4);
            }
            w.restart();
            w.writer.summarize().unwrap();
            assert_eq!(&one(&w, timing), expected);
        }
    }
}

#[test]
fn an_append_during_a_reparse_still_removes_the_old_pull_request_link() {
    let mut w = WriterArchive::new();
    w.write(
        "s",
        bash(
            "s",
            1,
            1_000,
            "gh pr create --fill",
            true,
            "https://github.com/owner/repo/pull/7",
        ),
    );
    let links = "SELECT repo, number FROM pull_request_link";
    assert_eq!(w.rows(links), [json!({"repo":"owner/repo", "number":7})]);

    let pause = w.writer.sender().pause_summary_for_test();
    w.reparse_session_underived(
        "input-s",
        Session::new(sid("s"), SessionKind::Main),
        prose("s", 2, 2_000, "a replacement without a link"),
    );
    pause.wait().unwrap();
    w.write_underived("s", prose("s", 3, 3_000, "a later append"));
    pause.release();
    w.writer.summarize().unwrap();
    assert!(w.rows(links).is_empty());
}

/// Publication includes the new lines. A read never leaves its snapshot
/// to wait for a pass that can only publish at a later position.
#[test]
fn a_transcript_read_after_a_commit_shows_the_new_lines() {
    let mut w = WriterArchive::new();
    w.write("s", prose("s", 0, 1_000, "a first question"));
    let pool = crate::ReadPool::open(&w.archive).unwrap();
    let old = pool.reader().unwrap();
    let before = old.item_index(&sid("s")).unwrap().unwrap();
    let pause = w.writer.sender().pause_summary_for_test();
    w.write_underived("s", prose("s", 1, 2_000, "a later question"));
    pause.wait().unwrap();
    let reader = pool.reader().unwrap();
    let position = reader.read_position().unwrap();
    let after = reader.item_index(&sid("s")).unwrap().unwrap();
    assert_eq!(reader.read_position().unwrap(), position);
    assert_eq!(old.item_index(&sid("s")).unwrap().unwrap(), before);
    assert_eq!(after.entries.len(), before.entries.len() * 2);
    assert_eq!(after.entries[..before.entries.len()], before.entries[..]);
    assert_eq!(after.append_seq, before.append_seq + 1);
    assert_eq!(after.rewrite_version, before.rewrite_version);
    assert_eq!(
        after.entries,
        super::lines::computed_entries(reader.conn().unwrap(), after.session_pk).unwrap()
    );
    assert!(!super::is_current(reader.conn().unwrap(), "counts", after.session_pk).unwrap());
    pause.release();
    w.writer.summarize().unwrap();
    assert_eq!(reader.read_position().unwrap(), position);
    assert!(!super::is_current(reader.conn().unwrap(), "counts", after.session_pk).unwrap());
    drop(old);
    let settled = pool.reader().unwrap();
    assert!(super::is_current(settled.conn().unwrap(), "counts", after.session_pk).unwrap());
    assert_eq!(settled.item_index(&sid("s")).unwrap().unwrap(), after);
}

/// Calls and results belong to the requested session even with repeated IDs.
#[test]
fn call_lookup_is_scoped_to_the_session() {
    let mut w = WriterArchive::new();
    w.write("s", prose("s", 0, 1_000, "a question"));
    w.write("s", bash("s", 1, 2_000, "true", true, "done"));
    w.write("other", bash("other", 1, 3_000, "false", false, "failed"));
    let reads = w.reads().unwrap();
    let reader = reads.reader().unwrap();
    let index = reader.item_index(&sid("s")).unwrap().unwrap();
    let entries = reader.item_calls(index.session_pk, "t1").unwrap();
    use polylogue_model::read::EntryKind::{Call, Result};
    assert_eq!(
        entries.iter().map(|row| row.entry.kind).collect::<Vec<_>>(),
        [Call, Result]
    );
    assert!(
        entries
            .iter()
            .all(|row| row.entry.call_id.as_deref() == Some("t1"))
    );
    assert!(
        reader
            .item_calls(index.session_pk, "missing")
            .unwrap()
            .is_empty()
    );
}

/// A run streams the session's rows and keeps states that do not grow with
/// the session: folding from the first row across 100 Git commits keeps
/// states of the same size near the end as near the start
/// (the links found are written, not carried in the state).
#[test]
fn a_run_from_the_first_row_keeps_states_flat_in_the_rows() {
    let mut w = WriterArchive::new();
    let mut messages = Vec::new();
    for n in 0..2_000u32 {
        let at = 1_000 + i64::from(n) * 20;
        if n % 20 == 0 {
            messages.extend(bash(
                "s",
                n,
                at,
                &format!("git commit -m step{n}"),
                true,
                &format!("[main {:07x}] step", 0x1000000 + n),
            ));
        } else {
            messages.extend(prose("s", n, at, "a question"));
        }
    }
    w.write_underived("s", messages);
    let index = crate::archive::open_read(&w.archive.index_db()).unwrap();
    crate::sql_functions::register(&index).unwrap();
    let pk: i64 = index
        .query_row(
            "SELECT pk FROM session WHERE id = 'claude-code:s'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    let run = super::ordered::OrderedSummaryDriver {
        conn: &index,
        end_states: None,
    }
    .session(pk, &super::Key::start())
    .unwrap();
    assert!(run.read >= 2_000, "{}", run.read);
    let sizes: Vec<usize> = run.kept.iter().map(|k| k.state.len()).collect();
    let (early, late) = (sizes[0], sizes[sizes.len() - 2]);
    // Counters gain digits; nothing is held per row or per commit.
    assert!(late <= early + 64, "a state of {early} bytes became {late}");
    w.writer.summarize().unwrap();
    assert_eq!(
        one(&w, "SELECT count(*) AS n FROM commit_link"),
        json!({"n":100})
    );
}

/// A long session keeps few saved fold states, and no large end state: a
/// state can grow with the session (here the time of 2,800 distinct
/// programs), so states are kept at every 512th row only near the end and
/// at doubling distances before it, and an end state over 64 KB is left for
/// the next run to recompute from the last kept one.
#[test]
fn a_long_session_keeps_only_dense_and_power_of_two_fold_states() {
    let mut w = WriterArchive::new();
    let mut messages = Vec::new();
    for n in 0..3_200u32 {
        messages.extend(bash(
            "long",
            n,
            1_000 + i64::from(n) * 20,
            &format!("tool{n} run"),
            true,
            "1",
        ));
    }
    w.write_underived("long", messages);
    let index = crate::archive::open_read(&w.archive.index_db()).unwrap();
    crate::sql_functions::register(&index).unwrap();
    let pk: i64 = index
        .query_row(
            "SELECT pk FROM session WHERE id = 'claude-code:long'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    let run = super::ordered::OrderedSummaryDriver {
        conn: &index,
        end_states: None,
    }
    .session(pk, &super::Key::start())
    .unwrap();
    let expected = [
        512, 1_024, 2_048, 2_560, 3_072, 3_584, 4_096, 4_608, 5_120, 5_632, 6_144,
    ];
    assert_eq!(run.read, 6_400);
    assert_eq!(
        run.kept.iter().map(|state| state.rows).collect::<Vec<_>>(),
        expected
    );
    drop(run);
    drop(index);
    w.writer.summarize().unwrap();
    let index = crate::archive::open_read(&w.archive.index_db()).unwrap();
    let states: Vec<(u64, usize)> = index
        .prepare("SELECT rows, state FROM summary_resume ORDER BY rows")
        .unwrap()
        .query_map([], |row| {
            Ok((row.get::<_, u64>(0)?, row.get::<_, Vec<u8>>(1)?))
        })
        .unwrap()
        .map(|row| {
            let (rows, packed) = row.unwrap();
            let raw = crate::encoding::unpack_bytes(&packed).unwrap();
            assert!(packed.len() < raw.len());
            (rows, raw.len())
        })
        .collect();
    // The end state is larger than the limit and was not kept.
    let largest = states.iter().map(|&(_, bytes)| bytes).max().unwrap();
    assert!(
        largest > 64 << 10,
        "the fixture's states are large: {largest}"
    );
    assert_eq!(
        states.iter().map(|&(rows, _)| rows).collect::<Vec<_>>(),
        expected
    );
}

/// A fold resumes from the session's saved state: ten messages appended to
/// a session of 20,000 rows do not read the session again.
#[test]
fn appending_to_a_long_session_folds_only_about_what_was_appended() {
    let mut w = WriterArchive::new();
    let messages = (0..20_000u32)
        .flat_map(|n| prose("s", n, 1_000 + i64::from(n) * 20, "a question"))
        .collect();
    w.write("s", messages);
    w.writer.stop();
    w.restart();
    let before = crate::summary::rows_summarized();
    let more = (20_000..20_010u32)
        .flat_map(|n| prose("s", n, 1_000 + i64::from(n) * 20, "one more question"))
        .collect();
    w.write("s", more);
    let folded = crate::summary::rows_summarized() - before;
    assert!(folded < 100, "{folded} rows folded for ten messages");
}

/// Whether a response's boundaries are known is read from the message: the
/// reasons of unanswered calls and the response population agree on it. A
/// session-wide `response_boundaries_unknown` event makes a scope's response
/// figures unknown and is not read per message; its parsers mark every
/// message of the session too. The response population read the event per
/// message as well and left out the response that settles the call here.
#[test]
fn the_reasons_of_calls_and_the_response_population_read_one_boundary_rule() {
    let mut w = WriterArchive::new();
    let mut msgs = call(
        "a",
        1,
        1_000,
        "Bash",
        Some("sleep 1"),
        Json::Null,
        Ok("unused"),
    );
    msgs.truncate(1);
    msgs.extend(bash("a", 2, 2_000, "true", true, ""));
    w.write_sessions_with_events([(
        Session::new(sid("a"), SessionKind::Main),
        msgs,
        vec![event(
            "claude-code:a",
            "response_boundaries_unknown",
            500,
            None,
        )],
    )]);
    assert_eq!(
        w.rows(&calls_with_reasons("t.at"))
            .into_iter()
            .map(|row| row["outcome_reason"].clone())
            .collect::<Vec<_>>(),
        vec![json!("passed_without_result"), json!(null)]
    );
    assert_eq!(
        one(
            &w,
            &format!(
                "SELECT count(*) AS responses FROM message m WHERE {}",
                crate::session_sql::response_rows()
            )
        ),
        json!({"responses": 2})
    );
}

#[test]
fn a_moved_ordered_rule_marks_each_behind_session_once_and_skips_a_current_one() {
    let mut w = WriterArchive::new();
    w.write("a", prose("a", 1, 1_000, "First prompt"));
    w.write("b", prose("b", 1, 2_000, "Second prompt"));
    w.write("c", prose("c", 1, 3_000, "Third prompt"));
    w.writer.stop();
    let mut index =
        crate::archive::open_write(&w.archive.index_db(), crate::archive::cache::SETUP).unwrap();
    let current = super::VERSIONS["values"].clone();
    let stamps = |index: &rusqlite::Connection| -> Vec<(String, String, String)> {
        index
            .prepare(
                "SELECT s.id, d.name, d.version FROM summary_state d
                 JOIN session s ON s.pk = d.session_pk
                 ORDER BY s.id, d.name",
            )
            .unwrap()
            .query_map([], |r| <(String, String, String)>::try_from(r))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap()
    };
    // Every declared calculation has one stamp.
    let versions = super::builtin_versions();
    let settled: Vec<_> = ["a", "b", "c"]
        .into_iter()
        .flat_map(|id| {
            versions.iter().map(move |(&name, version)| {
                (
                    format!("claude-code:{id}"),
                    name.to_owned(),
                    version.clone(),
                )
            })
        })
        .collect();
    assert_eq!(stamps(&index), settled);

    // An earlier build with an older values rule derived every session;
    // `c` was computed again under the current rules before the move was
    // recorded.
    let old = age_ordered_rule(&index, "values", 3);
    let c = w.session_pk("claude-code:c");
    index
        .execute(
            "UPDATE summary_state SET version=?1 WHERE name='values' AND session_pk=?2",
            rusqlite::params![current, c],
        )
        .unwrap();
    let commit_of_c = "SELECT summary_commit_number FROM session WHERE id='claude-code:c'";
    let c_commit: Option<i64> = index.query_row(commit_of_c, [], |r| r.get(0)).unwrap();
    assert_ne!(old, current);

    let pending = |index: &rusqlite::Connection| -> Vec<(String, i64)> {
        index
            .prepare(
                "SELECT s.id, d.marked FROM summary_pending d
                 JOIN session s ON s.pk = d.session_pk ORDER BY s.id",
            )
            .unwrap()
            .query_map([], |r| <(String, i64)>::try_from(r))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap()
    };
    // Existing work must retain both its token and its earlier starting
    // point. The version move only has to add b.
    index
        .execute(
            "INSERT INTO summary_pending(session_pk, from_order, marked)
         SELECT pk, X'01', 3 FROM session WHERE id='claude-code:a'",
            [],
        )
        .unwrap();
    super::mark_moved_versions(&mut index, &super::builtin_versions()).unwrap();
    let marked = vec![
        ("claude-code:a".to_owned(), 3),
        ("claude-code:b".to_owned(), 0),
    ];
    assert_eq!(pending(&index), marked);
    assert_eq!(
        index
            .query_row(
                "SELECT hex(from_order) FROM summary_pending WHERE marked=3",
                [],
                |r| r.get::<_, String>(0)
            )
            .unwrap(),
        "01"
    );
    // Recording the move again marks nothing more.
    super::mark_moved_versions(&mut index, &super::builtin_versions()).unwrap();
    assert_eq!(pending(&index), marked);

    assert_eq!(super::run(&mut index).unwrap(), 2);
    assert_eq!(stamps(&index), settled);
    assert_eq!(
        index
            .query_row(commit_of_c, [], |r| r.get::<_, Option<i64>>(0))
            .unwrap(),
        c_commit
    );
    assert!(pending(&index).is_empty());
    assert_eq!(super::run(&mut index).unwrap(), 0);
}

#[test]
fn clock_rollback_does_not_strand_pending_summaries() {
    let index = rusqlite::Connection::open_in_memory().unwrap();
    crate::schema::create_index(&index).unwrap();
    crate::sql_functions::register(&index).unwrap();
    index.execute("INSERT INTO session(id, origin, native_id, kind, commit_number) VALUES ('test:s','test','s','main',1)", []).unwrap();
    super::mark_every_session(&index).unwrap();
    index
        .execute(
            "UPDATE summary_pending SET waiting_since=?1",
            [jiff::Timestamp::now().as_millisecond() + 3_600_000],
        )
        .unwrap();
    let versions = &*super::VERSIONS;
    let done = super::Pass::new(versions)
        .run(
            &index,
            &mut |write| super::apply(&index, &write, versions),
            &|| false,
            false,
            &mut || Ok(()),
        )
        .unwrap();
    assert_eq!(done, 1);
}

#[test]
fn late_clocks_resume_from_the_nearest_compatible_prefix() {
    let mut w = WriterArchive::new();
    w.write(
        "s",
        (0..2561)
            .flat_map(|n| prose("s", n, 1000 + i64::from(n) * 20, "prompt"))
            .collect(),
    );
    let mut index = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    crate::sql_functions::register(&index).unwrap();
    // Keep the source's row order fixed while varying its final clock.
    let tx = index.transaction().unwrap();
    let (pk, from) = tx
        .query_row(
            "SELECT session_pk, session_order, id FROM message ORDER BY session_order DESC LIMIT 1",
            [],
            |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    super::Key::message(&r.get::<_, Vec<u8>>(1)?, &r.get::<_, String>(2)?),
                ))
            },
        )
        .unwrap();
    let driver = super::ordered::OrderedSummaryDriver {
        conn: &tx,
        end_states: None,
    };
    for (clock, prefix) in [(2560, 2560), (2200, 2048), (1100, 1024), (0, 0)] {
        assert_eq!(
            tx.execute(
                "UPDATE message SET at = ?1 WHERE id = 'claude-code:s-p2560'",
                [1000 + clock * 20]
            )
            .unwrap(),
            1
        );
        let resumed = driver.session(pk, &from).unwrap();
        assert_eq!(resumed.read, 2561 - prefix);
        let whole = driver.session(pk, &super::Key::start()).unwrap();
        assert_eq!(resumed.output.counts, whole.output.counts);
        assert_eq!(resumed.output.values, whole.output.values);
        assert_eq!(
            serde_json::to_value(resumed.output.span.as_deref()).unwrap(),
            serde_json::to_value(whole.output.span.as_deref()).unwrap()
        );
    }
}

#[test]
fn first_transcript_counts_each_input_that_states_a_message() {
    let mut w = WriterArchive::new();
    for (input, n) in [("left", 1), ("right", 2)] {
        let mut rows = prose("s", 0, 1000, "shared");
        rows.extend(prose("s", n, 1000 + i64::from(n) * 1000, "own"));
        w.write_from(input, Session::new(sid("s"), SessionKind::Main), rows);
    }
    let index = crate::archive::open_read(&w.archive.index_db()).unwrap();
    crate::sql_functions::register(&index).unwrap();
    let pk = w.session_pk("claude-code:s");
    let driver = super::ordered::OrderedSummaryDriver {
        conn: &index,
        end_states: None,
    };
    let start = super::Key::start();
    let first = driver
        .resume(pk, &start, Some(&start), None, Some("claude-code:s"))
        .unwrap();
    let rebuilt = driver.session(pk, &start).unwrap();
    assert_eq!(first.output.inputs, rebuilt.output.inputs);
    let spans = serde_json::to_value(first.output.inputs).unwrap();
    let mut actual: Vec<_> = spans["inputs"]
        .as_object()
        .unwrap()
        .values()
        .map(|span| (span[0].as_i64().unwrap(), span[1].as_i64().unwrap()))
        .collect();
    actual.sort_unstable();
    assert_eq!(actual, [(1000, 2000), (1000, 3000)]);
}

/// A single session gets the entire batch even if it is oversized. Its
/// admission should not read event payload rows that its suffix won't use.
#[test]
fn a_fold_alone_reserves_the_batch_without_reading_the_old_events() {
    let mut w = WriterArchive::new();
    w.events = (1..=1024)
        .map(|n| event("claude-code:s", "queue", n, None))
        .collect();
    w.write("s", prose("s", 1, 2000, "question"));
    w.write("other", prose("other", 1, 3000, "another question"));
    w.writer.stop();
    let index = crate::archive::open_write(&w.archive.index_db(), 16).unwrap();
    let pk = w.session_pk("claude-code:s");
    let other = w.session_pk("claude-code:other");
    for id in [pk, other] {
        super::mark(
            &index,
            id,
            &crate::summary::Impact::messages(super::Key::past_every_row()),
            None,
        )
        .unwrap();
    }
    let budget = 32_768;
    let pass = super::Pass::new(&super::VERSIONS).with_work_kib(budget);
    let measure = |mut pending| {
        crate::fixture::steps(&index, |_| {
            pass.commit_batch(&index, &mut pending, false, &|| false)
                .unwrap()
        })
    };
    let (alone, small) = measure(std::collections::VecDeque::from([pk]));
    let (sized, measured) = crate::fixture::steps(&index, |_| {
        super::Prepared::at(
            &index,
            pk,
            super::Allowance::Shared(budget),
            &super::VERSIONS,
        )
        .unwrap()
        .unwrap()
    });
    let (together, _) = measure(std::collections::VecDeque::from([pk, other]));
    eprintln!("fold admission 1024 events {measured} measured vs {small} held alone VM steps");
    let mut pending = std::collections::VecDeque::from([pk, other]);
    let limited = super::Pass::new(&super::VERSIONS).with_work_kib(1_800);
    let (heavy, steps) = crate::fixture::steps(&index, |_| {
        limited
            .commit_batch(&index, &mut pending, false, &|| false)
            .unwrap()
    });
    eprintln!("large fold alone {steps} VM steps");
    assert_eq!(heavy.sessions.len(), 1);
    assert_eq!(pending, [other]);
    assert!(steps * 2 < measured);
    assert_eq!(alone.kib, budget);
    assert_eq!(alone.sessions.len(), 1);
    assert_eq!(together.sessions.len(), 2);
    assert!((1024..budget).contains(&sized.kib));
    assert_eq!(together.sessions[0].kib, sized.kib);
    assert!(together.kib > sized.kib);
    assert!(small * 10 < measured);
}

#[test]
fn triage_uses_one_command_history_for_open_and_longest_failures() {
    use crate::session_sql::ROW_FACTS;
    let mut w = WriterArchive::new();
    let mut messages = Vec::new();
    for n in 0..512 {
        let (cmd, ok) = match n % 8 {
            0 | 2 | 4 => ("cargo build", false),
            6 => ("cargo build", true),
            1 => ("cargo test", true),
            3 | 5 => ("cargo test", false),
            // Exit one means no match and cannot start another streak.
            _ => ("rg needle", false),
        };
        messages.extend(bash("s", n, 1000 + i64::from(n) * 20, cmd, ok, "result"));
    }
    w.write("s", messages);
    let pk = w.session_pk("claude-code:s");
    w.writer.stop();
    let conn = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    let scalar = format!("SELECT {}", ROW_FACTS.map(|(_, sql)| sql("?1")).join(", "));
    let (before, separate) = crate::fixture::steps(&conn, |_| {
        conn.query_row(&scalar, [pk], |row| {
            Ok([row.get::<_, i64>(0)?, row.get(1)?, row.get(2)?, row.get(3)?])
        })
        .unwrap()
    });
    let (after, combined) =
        crate::fixture::steps(&conn, |_| super::triage::facts(&conn, pk).unwrap().0);
    eprintln!("triage 512 calls {separate} separate vs {combined} combined VM steps");
    assert_eq!(before, [0, 0, 1, 3]);
    assert_eq!(after, before);
    assert!(combined < separate);

    // Keep an outstanding failure across the cut. A late result can
    // extend its streak, resolve it, or leave the call open.
    let order = |at: i64| {
        conn.query_row("SELECT session_order FROM message WHERE session_pk=?1 ORDER BY session_order DESC LIMIT 1 OFFSET ?2",rusqlite::params![pk,at],|r|r.get::<_,Vec<u8>>(0)).unwrap()
    };
    let earlier = order(600);
    let later = order(64);
    let moved = super::triage::Prefix::read(&conn, pk, &earlier)
        .unwrap()
        .unwrap()
        .advance(&conn, pk, &earlier, &later)
        .unwrap()
        .unwrap();
    assert_eq!(moved.finish(&conn, pk, &later).unwrap().unwrap().0, before);
    let dirty = order(8);
    let mut prefix = super::ordered::recent(&conn, pk, &dirty, None)
        .unwrap()
        .unwrap();
    let finish = |p: &super::ordered::MessagePrefix| {
        p.commands
            .as_ref()
            .unwrap()
            .finish(&conn, pk, &p.through)
            .unwrap()
            .unwrap()
    };
    assert_eq!(finish(&prefix).0, before);
    let original: (String, i64) = conn
        .query_row(
            "SELECT result_message_id,result_position FROM tool_call WHERE call_id='t510'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap();
    for outcome in ["error", "ok"] {
        let n = conn
            .execute(
                "UPDATE tool_call SET outcome=?1,
                 result_message_id=CASE WHEN ?1='ok' THEN ?2 END,
                 result_position=CASE WHEN ?1='ok' THEN ?3 END WHERE call_id='t510'",
                rusqlite::params![outcome, original.0, original.1],
            )
            .unwrap();
        assert_eq!(n, 1);
        let ((next, actual), steps) = crate::fixture::steps(&conn, |_| {
            let next = super::ordered::recent(&conn, pk, &dirty, Some(prefix))
                .unwrap()
                .unwrap();
            let facts = finish(&next);
            (next, facts)
        });
        let oracle = super::triage::facts(&conn, pk).unwrap();
        assert_eq!(actual.0, oracle.0);
        assert_eq!(actual.0[1], i64::from(outcome == "error"));
        eprintln!("late result: {steps} steps vs {combined}");
        assert!(steps * 2 < combined);
        prefix = next;
    }
    assert!(
        super::ordered::recent(&conn, pk, &order(64), Some(prefix))
            .unwrap()
            .is_none()
    );
}

#[test]
fn an_old_fold_cannot_consume_the_next_publications_marks() {
    let mut w = WriterArchive::new();
    w.write("s", prose("s", 1, 1000, "question"));
    w.writer.summarize().unwrap();
    w.writer.flush().unwrap();
    let pk = w.session_pk("claude-code:s");
    w.writer.stop();
    let db = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    crate::sql_functions::register(&db).unwrap();
    let versions = super::builtin_versions();
    let dirty = || {
        super::mark(
            &db,
            pk,
            &crate::summary::Impact::messages(super::Key::start()),
            None,
        )
        .unwrap();
        super::mark(
            &db,
            pk,
            &crate::summary::Impact::messages(super::Key::past_every_row()),
            None,
        )
        .unwrap();
    };
    dirty();
    let mut last = None;
    super::Pass::new(&versions)
        .run(
            &db,
            &mut |write| {
                let applied = super::apply(&db, &write, &versions)?;
                if write.finishes() {
                    last = Some(write);
                }
                Ok(applied)
            },
            &|| false,
            true,
            &mut || Ok(()),
        )
        .unwrap();
    let old = last.unwrap();
    assert!(old.sessions[0].folded.is_some());
    dirty();
    let pending = super::Token::read(&db, pk).unwrap().unwrap().0;
    assert_eq!(pending.marked, old.sessions[0].token.marked);
    assert_ne!(pending.summary, old.sessions[0].token.summary);
    assert_eq!(
        super::apply(&db, &old, &versions).unwrap().accepted,
        [false]
    );
    assert_eq!(
        db.query_row(
            "SELECT count(*) FROM summary_mark WHERE session_pk=?1 AND marked=?2",
            rusqlite::params![pk, pending.marked],
            |r| r.get::<_, i64>(0)
        )
        .unwrap(),
        1
    );
}

#[test]
fn a_small_append_leaves_the_process_prefix_off_the_writer() {
    use super::{live, ordered::Key};
    let mut w = WriterArchive::new();
    w.write("s", prose("s", 0, 100, "question"));
    w.writer.summarize().unwrap();
    w.writer.flush().unwrap();
    let pk = w.session_pk("claude-code:s");
    let conn = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    conn.execute(
        "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<4096)
         INSERT INTO live_process(session_pk,boot_id,pid,start,parent_pid,role,opened)
         SELECT ?1,'test',i,1,1,'child',x'01' FROM n",
        [pk],
    )
    .unwrap();
    let after = Key(vec![2]);
    let emitted = live::LiveSummaryOutput::default();
    let apply = |replace| {
        crate::fixture::steps(&conn, |db| {
            live::apply(db, pk, &after, replace, &emitted, 1).unwrap()
        })
        .1
    };
    let old = apply(true);
    let (tail, read) =
        crate::fixture::steps(&conn, |db| live::processes_after(db, pk, &after).unwrap());
    assert!(!tail);
    let writer = apply(tail);
    eprintln!("process writer steps {old} -> {writer}, worker {read}");
    assert!(writer * 10 < old);
    assert!(writer + read < old);
    conn.execute(
        "UPDATE live_process SET ended=x'03',ended_by='exit',ended_at=99 WHERE pid=1",
        [],
    )
    .unwrap();
    assert!(live::processes_after(&conn, pk, &after).unwrap());
    conn.execute("UPDATE live_process SET opened=x'04' WHERE pid=2", [])
        .unwrap();
    apply(true);
    assert_eq!(conn.query_row("SELECT count(*) FROM live_process WHERE ended IS NULL AND ended_at IS NULL AND ended_by IS NULL", [], |r| r.get::<_,usize>(0)).unwrap(), 4095);
    assert!(!live::processes_after(&conn, pk, &after).unwrap());
}

#[test]
fn a_resumed_unplaced_tail_keeps_its_predecessor_for_the_next_change() {
    use super::ordered::{Key, OrderedSummaryDriver};
    let mut w = WriterArchive::new();
    let mut tail = event("claude-code:s", "queue", 100, None);
    tail.at = None;
    tail.at_precision = None;
    tail.at_quality = polylogue_model::TimeQuality::Unknown;
    w.events.push(tail);
    w.write(
        "s",
        (1..=64)
            .map(|i| {
                message(
                    &i.to_string(),
                    "s",
                    polylogue_model::Role::Assistant,
                    i,
                    vec![],
                )
            })
            .collect(),
    );
    let pk = w.session_pk("claude-code:s");
    w.writer.stop();
    let db = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    crate::sql_functions::register(&db).unwrap();
    // Simulate a tail too large to persist between periodic checkpoints.
    db.execute("DELETE FROM summary_resume WHERE session_pk=?1", [pk])
        .unwrap();
    let cache = std::sync::Mutex::default();
    let driver = OrderedSummaryDriver {
        conn: &db,
        end_states: Some(&cache),
    };
    let mut run = driver.session(pk, &Key::start()).unwrap();
    assert_eq!(run.read, 65);
    assert!(!run.processes_intact);
    let from = db
        .query_row(
            "SELECT session_order, id FROM event WHERE session_pk=?1 AND kind='queue'",
            [pk],
            |r| {
                Ok(Key::event(
                    &r.get::<_, Vec<u8>>(0)?,
                    &r.get::<_, String>(1)?,
                ))
            },
        )
        .unwrap();
    assert!(from.is_unplaced());
    for commit in 1..=3 {
        cache.lock().unwrap().publish(pk, run.end.unwrap(), commit);
        run = driver
            .resume(pk, &from, Some(&from), Some(commit), None)
            .unwrap();
        assert_eq!(run.read, 1, "after publication {commit}");
        assert!(run.processes_intact);
    }
    cache.lock().unwrap().publish(pk, run.end.unwrap(), 4);
    let stale = driver
        .resume(pk, &from, Some(&from), Some(3), None)
        .unwrap();
    assert_eq!(stale.read, 65);
    assert!(!stale.processes_intact);
}

#[test]
fn an_event_append_preserves_message_intervals_only_at_a_published_end() {
    use super::ordered::{Key, OrderedSummaryDriver};
    for messages in [0, 512] {
        let mut w = WriterArchive::new();
        w.events
            .push(event("claude-code:s", "item_time", 20_000, None));
        w.write(
            "s",
            (1..=messages)
                .flat_map(|i| prose("s", i, i64::from(i) * 10, "prompt"))
                .collect(),
        );
        let pk = w.session_pk("claude-code:s");
        let db = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
        let cache = std::sync::Mutex::default();
        let driver = OrderedSummaryDriver {
            conn: &db,
            end_states: Some(&cache),
        };
        let seed = driver.session(pk, &Key::start()).unwrap();
        let prior = serde_json::to_value(seed.output.span.as_deref()).unwrap();
        assert!(seed.output.whole_intervals.is_some());
        let key = |kind: &str| {
            db.query_row(
                "SELECT session_order,id FROM event WHERE session_pk=?1 AND kind=?2",
                rusqlite::params![pk, kind],
                |r| {
                    Ok(Key::event(
                        &r.get::<_, Vec<u8>>(0)?,
                        &r.get::<_, String>(1)?,
                    ))
                },
            )
            .unwrap()
        };
        let commit = || {
            db.query_row(
                "SELECT summary_commit_number FROM session WHERE pk=?1",
                [pk],
                |r| r.get::<_, i64>(0),
            )
            .unwrap()
        };
        let old = commit();
        cache.lock().unwrap().publish(pk, seed.end.unwrap(), old);
        // Publishing ancestry advances the fence without changing any input
        // to the ordered fold. The next append should still read just its tail.
        crate::lineage::mark_pending(&db, "claude-code:s").unwrap();
        let versions = super::builtin_versions();
        let done = super::Pass::new(&versions)
            .run(
                &db,
                &mut |write| {
                    assert!(write.sessions[0].folded.is_none());
                    let applied = super::apply(&db, &write, &versions)?;
                    if let Some(update) = applied.end_states(write) {
                        update(&mut cache.lock().unwrap());
                    }
                    Ok(applied)
                },
                &|| false,
                true,
                &mut || Ok(()),
            )
            .unwrap();
        assert_eq!(done, 1);
        let published = commit();
        assert_ne!(old, published);
        w.events.push(event("claude-code:s", "queue", 30_000, None));
        w.write_from("side", Session::new(sid("s"), SessionKind::Main), vec![]);
        let from = key("queue");
        let (append, short) = crate::fixture::steps(&db, |_| {
            driver
                .resume(pk, &from, Some(&from), Some(published), None)
                .unwrap()
        });
        assert_eq!(append.read, 1);
        if messages == 0 {
            assert!(append.output.whole_intervals.is_some());
            assert_ne!(
                serde_json::to_value(append.output.span.as_deref()).unwrap(),
                prior
            );
            continue;
        }
        assert!(append.output.span.is_none() && append.output.whole_intervals.is_none());
        cache.lock().unwrap().publish(pk, append.end.unwrap(), 2);
        // A new side record arrives between the final clock and the
        // previously published queue event. A rewind can revisit that
        // clock, but its contribution is already in the published span.
        w.events
            .push(event("claude-code:s", "notice", 25_000, None));
        w.write_from("notice", Session::new(sid("s"), SessionKind::Main), vec![]);
        let notice = key("notice");
        let (rewound, revisited) = crate::fixture::steps(&db, |_| {
            driver
                .resume(pk, &notice, Some(&notice), Some(2), None)
                .unwrap()
        });
        assert!(rewound.read >= 2);
        assert!(rewound.output.span.is_none() && rewound.output.whole_intervals.is_none());
        cache.lock().unwrap().publish(pk, rewound.end.unwrap(), 2);
        let (stale, full) = crate::fixture::steps(&db, |_| {
            driver
                .resume(pk, &notice, Some(&notice), Some(1), None)
                .unwrap()
        });
        assert_eq!(
            serde_json::to_value(stale.output.span.as_deref()).unwrap(),
            prior
        );
        assert!(stale.output.whole_intervals.is_some());
        eprintln!("event append, rewind and full replay: {short}/{revisited}/{full} steps");
        assert!(revisited < full);
        assert!(short < full / 2);
        cache.lock().unwrap().publish(pk, stale.end.unwrap(), 3);
        w.events
            .push(event("claude-code:s", "task_complete", 40_000, None));
        w.write_from("clock", Session::new(sid("s"), SessionKind::Main), vec![]);
        let next = driver
            .resume(
                pk,
                &key("task_complete"),
                Some(&key("task_complete")),
                Some(3),
                None,
            )
            .unwrap();
        assert!(next.output.whole_intervals.is_some());
        assert_eq!(next.output.previous_span, stale.output.span);

        // The new event precedes the published tail but follows every
        // message. Rediscover the clocks without rebuilding message inputs.
        cache.lock().unwrap().publish(pk, next.end.unwrap(), 4);
        w.events
            .push(event("claude-code:s", "item_time", 35_000, None));
        // Keep a surviving row past the completion so its withdrawal
        // actually visits the cache rather than reading an empty suffix.
        w.events.push(event("claude-code:s", "later", 45_000, None));
        w.write_from("late", Session::new(sid("s"), SessionKind::Main), vec![]);
        let (late, kept) = crate::fixture::steps(&db, |_| {
            driver
                .resume(pk, &from, Some(&from), Some(4), None)
                .unwrap()
        });
        // An independent reference must not replace the very candidate
        // whose published clocks the next change needs to invalidate.
        let cold = OrderedSummaryDriver {
            conn: &db,
            end_states: None,
        };
        let (whole, rebuilt) = crate::fixture::steps(&db, |_| cold.session(pk, &from).unwrap());
        assert!(late.output.whole_intervals.is_some());
        assert_eq!(late.output.previous_span, next.output.span);
        assert!(whole.output.previous_span.is_none());
        assert_eq!(late.output.whole_intervals, whole.output.whole_intervals);
        assert_eq!(
            serde_json::to_value(late.output.span.as_deref()).unwrap(),
            serde_json::to_value(whole.output.span.as_deref()).unwrap()
        );
        eprintln!("late event, published messages {kept} vs {rebuilt} steps");
        assert!(kept < rebuilt);
        cache.lock().unwrap().publish(pk, late.end.unwrap(), 5);
        // A dropped completion leaves no new clock at its old key.
        // Its old membership still invalidates the interval proof.
        let dropped = key("task_complete");
        w.writer.stop();
        let write = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
        write
            .execute(
                "DELETE FROM event WHERE session_pk=?1 AND kind='task_complete'",
                [pk],
            )
            .unwrap();
        let withdrawal = driver
            .resume(pk, &dropped, Some(&dropped), Some(5), None)
            .unwrap();
        assert!(withdrawal.output.whole_intervals.is_some());
        assert_eq!(withdrawal.output.previous_span, late.output.span);
        let oracle = cold.session(pk, &Key::start()).unwrap();
        assert_eq!(
            withdrawal.output.whole_intervals,
            oracle.output.whole_intervals
        );
        assert_eq!(withdrawal.output.span, oracle.output.span);
        // Reject that candidate. An unchanged input prefix can survive
        // rejection, but no output of the rejected write is published.
        cache.lock().unwrap().settle(
            pk,
            super::ordered::EndStateVersion::Candidate(withdrawal.end.unwrap()),
            super::ordered::EndStateVersion::Retry {
                commit: 5,
                unchanged: 0,
                processes_intact: false,
            },
        );
        let retry = driver
            .resume(pk, &dropped, Some(&dropped), Some(5), None)
            .unwrap();
        assert!(retry.output.previous_span.is_none());
        assert_eq!(retry.output.whole_intervals, oracle.output.whole_intervals);
        assert_eq!(retry.output.span, oracle.output.span);
        // Eviction before acknowledgment cannot resurrect the candidate.
        *cache.lock().unwrap() = Default::default();
        cache.lock().unwrap().publish(pk, retry.end.unwrap(), 6);
        let evicted = driver
            .resume(pk, &dropped, Some(&dropped), Some(6), None)
            .unwrap();
        assert!(evicted.output.previous_span.is_none());
        assert_eq!(
            evicted.output.whole_intervals,
            oracle.output.whole_intervals
        );
        assert_eq!(evicted.output.span, oracle.output.span);
    }
}

#[test]
fn compaction_after_published_messages_keeps_call_counts_and_triage() {
    use super::{
        Kind, counts,
        ordered::{Key, MessageChange, OrderedSummaryDriver},
        triage,
    };
    let mut w = WriterArchive::new();
    w.write(
        "s",
        (1..=128)
            .flat_map(|i| {
                bash(
                    "s",
                    i,
                    1000 + i64::from(i) * 50,
                    "cargo build",
                    i % 3 == 0,
                    "result",
                )
            })
            .collect(),
    );
    let pk = w.session_pk("claude-code:s");
    let db = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    crate::sql_functions::register(&db).unwrap();
    let cache = std::sync::Mutex::default();
    let driver = OrderedSummaryDriver {
        conn: &db,
        end_states: Some(&cache),
    };
    let seed = driver.session(pk, &Key::start()).unwrap();
    cache.lock().unwrap().publish(pk, seed.end.unwrap(), 1);
    let mut compaction = event("claude-code:s", "compaction", 30_000, None);
    compaction.data = serde_json::to_value(polylogue_model::CompactionBoundary::default()).unwrap();
    w.events.push(compaction);
    w.write_from("side", Session::new(sid("s"), SessionKind::Main), vec![]);
    let from = db
        .query_row(
            "SELECT session_order,id FROM event WHERE kind='compaction'",
            [],
            |r| {
                Ok(Key::event(
                    &r.get::<_, Vec<u8>>(0)?,
                    &r.get::<_, String>(1)?,
                ))
            },
        )
        .unwrap();
    let run = driver.resume(pk, &from, None, Some(1), None).unwrap();
    assert!(matches!(run.messages, MessageChange::Unchanged));
    let tx = db.unchecked_transaction().unwrap();
    tx.execute("UPDATE session SET compaction_count=0 WHERE pk=?1", [pk])
        .unwrap();
    let mut out = run.output;
    let measure = |messages: &MessageChange, out: &mut super::Output| {
        crate::fixture::steps(&db, |_| {
            for rule in [counts::TOOL_COUNTS, triage::SUMMARY] {
                let Kind::Messages(compute) = rule.kind else {
                    unreachable!()
                };
                compute(&db, pk, out, messages).unwrap();
            }
            counts::apply(&tx, pk, out).unwrap();
        })
        .1
    };
    let fast = measure(&run.messages, &mut out);
    assert!(out.triage.is_none());
    let stored = || {
        db.query_row("SELECT tool_call_count,error_count,tool_counts,compaction_count FROM session WHERE pk=?1",[pk],|r| <(i64,i64,String,i64)>::try_from(r)).unwrap()
    };
    let kept = stored();
    assert_eq!((kept.0, kept.3), (128, 1));
    let full = measure(&MessageChange::Replay, &mut out);
    assert!(out.triage.is_some());
    assert_eq!(stored(), kept);
    eprintln!("call and triage replay vs compaction: {full}/{fast} steps");
    assert!(fast < full / 2);
}

#[test]
fn appended_calls_merge_the_published_groups_without_reading_old_blocks() {
    use super::{
        Kind, counts,
        ordered::{Key, MessageChange, OrderedSummaryDriver},
    };
    let mut w = WriterArchive::new();
    w.write(
        "s",
        (1..=128)
            .flat_map(|i| {
                bash(
                    "s",
                    i,
                    1000 + i64::from(i) * 50,
                    "cargo build",
                    i % 3 == 0,
                    "result",
                )
            })
            .collect(),
    );
    let pk = w.session_pk("claude-code:s");
    let db = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    crate::sql_functions::register(&db).unwrap();
    let mut more = bash("s", 129, 30000, "cargo build", false, "result");
    more.extend(call(
        "s",
        130,
        31000,
        "Read",
        None,
        Json::Null,
        Ok("result"),
    ));
    let mut open = bash("s", 134, 35000, "cargo test", true, "result");
    open.truncate(1);
    for (n, messages) in [
        more,
        prose("s", 131, 32000, "next step"),
        bash("s", 132, 33000, "cargo build", true, "result"),
        bash("s", 133, 34000, "cargo build", true, "result"),
        open,
    ]
    .into_iter()
    .enumerate()
    {
        let cache = std::sync::Mutex::default();
        let driver = OrderedSummaryDriver {
            conn: &db,
            end_states: Some(&cache),
        };
        let seeded = driver.session(pk, &Key::start()).unwrap();
        let commit = db
            .query_row(
                "SELECT summary_commit_number FROM session WHERE pk=?1",
                [pk],
                |row| row.get(0),
            )
            .unwrap();
        cache
            .lock()
            .unwrap()
            .publish(pk, seeded.end.unwrap(), commit);
        let pause = w.writer.sender().pause_summary_for_test();
        w.write_underived("s", messages);
        pause.wait().unwrap();
        let (token, pending) = super::Token::read(&db, pk).unwrap().unwrap();
        let next = driver
            .resume(
                pk,
                &pending.from,
                pending.message_from.as_ref(),
                token.summary,
                None,
            )
            .unwrap();
        assert!(matches!(next.messages, MessageChange::Appended { .. }));
        let measure = |change| {
            let mut out = driver.session(pk, &Key::start()).unwrap().output;
            let steps = |rule: super::Summary, out: &mut super::Output| {
                let Kind::Messages(compute) = rule.kind else {
                    unreachable!()
                };
                crate::fixture::steps(&db, |_| compute(&db, pk, out, &change).unwrap()).1
            };
            let groups = steps(counts::TOOL_COUNTS, &mut out);
            let triage = steps(super::triage::SUMMARY, &mut out);
            ((out.tools.unwrap(), out.triage.unwrap().0), groups, triage)
        };
        let (merged, fast, triage) = measure(next.messages);
        let (expected, full, replay) = measure(MessageChange::Replay);
        assert_eq!(merged, expected);
        eprintln!("append {n}, groups {full}->{fast}, triage {replay}->{triage}");
        assert!(fast < full / 2);
        if n == 1 {
            assert_eq!(merged.1[0], 1);
        }
        if n == 4 {
            assert_eq!(merged.1[1], 1);
        }
        assert_eq!(merged.1[2], i64::from(n < 2));
        if matches!(n, 1 | 3 | 4) {
            assert!(triage < replay / 2);
        }
        pause.release();
        w.writer.summarize().unwrap();
    }
}

#[test]
fn a_rewind_past_published_processes_only_writes_changed_lines() {
    use super::ordered::{Key, OrderedSummaryDriver};
    let mut w = WriterArchive::new();
    let mut start = event("claude-code:s", "process_started", 100, None);
    start.data = json!({"pid": 7, "start": 10, "boot_id": "test"});
    w.events.push(start);
    w.events.push(event("claude-code:s", "queue", 300, None));
    w.write("s", prose("s", 1, 50, "question"));
    let pk = w.session_pk("claude-code:s");
    w.writer.stop();
    let db = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    crate::sql_functions::register(&db).unwrap();
    db.execute("DELETE FROM summary_resume WHERE session_pk=?1", [pk])
        .unwrap();
    let cache = std::sync::Mutex::default();
    let driver = OrderedSummaryDriver {
        conn: &db,
        end_states: Some(&cache),
    };
    let key = |kind: &str| {
        db.query_row(
            "SELECT session_order,id FROM event WHERE session_pk=?1 AND kind=?2",
            rusqlite::params![pk, kind],
            |r| {
                Ok(Key::event(
                    &r.get::<_, Vec<u8>>(0)?,
                    &r.get::<_, String>(1)?,
                ))
            },
        )
        .unwrap()
    };
    let opening = key("process_started");
    let late = key("queue");
    let seed = driver.session(pk, &Key::start()).unwrap();
    assert_eq!(seed.output.live.first_row(), Some(&opening));
    cache.lock().unwrap().publish(pk, seed.end.unwrap(), 1);
    let unchanged = driver
        .resume(pk, &late, Some(&late), Some(1), None)
        .unwrap();
    assert!(unchanged.after < opening);
    assert!(unchanged.processes_intact);
    assert!(unchanged.output.live.first_row().is_none());
    cache.lock().unwrap().publish(pk, unchanged.end.unwrap(), 2);
    for (from, commit) in [(&opening, 2), (&late, 1)] {
        let replay = driver
            .resume(pk, from, Some(from), Some(commit), None)
            .unwrap();
        assert!(!replay.processes_intact);
        assert_eq!(replay.output.live.first_row(), Some(&opening));
    }
}
