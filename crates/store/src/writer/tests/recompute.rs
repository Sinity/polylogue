//! Group recomputes (docs/architecture.md, the index's table groups): an
//! index whose group rule moved drops that group and its dependents at
//! open, and `recompute_step` fills them again. Each test compares the
//! recomputed groups with the same groups filled by the ordinary writer
//! from the same inputs.
use super::*;
use crate::fixture::arrivals::{recomputed, reopen_with_changed_rule, settled};

fn hook(w: &TestArchive, input: &str, kind: &str, at: i64) {
    let mut hooks = batch(input, Route::Live, 0, Vec::new(), &["s"]);
    hooks.parse[0].output.push_event(Event {
        at_quality: polylogue_model::TimeQuality::Intrinsic,
        at_precision: Some(polylogue_model::Precision::Instant),
        at_until: None,
        session: Some(sid("s")),
        kind: kind.into(),
        at: Timestamp::from_unix_ms(at),
        after: None,
        range: Some((1, 2)),
        data: serde_json::json!({"notification_type": "other"}),
    });
    w.store_reading(hooks, Some(&SOURCE_RECORD)).unwrap();
}

/// A session with prose, a tool call and its result, hook events that give
/// it live state, and a side file of another tool beside it.
fn filled() -> TestArchive {
    let w = test_archive();
    let mut call = call_message("call", "c1");
    call.at = Timestamp::from_unix_ms(2_000);
    let mut result = text_message("result", "s", Role::User, "", None);
    result.at = Timestamp::from_unix_ms(3_000);
    result.blocks = vec![Block::ToolResult {
        reported_duration_ms: None,
        call_id: Some("c1".into()),
        outcome: ToolOutcome::Ok,
        output: Some("needle in the output Straße Łódź".into()),
        data: None,
        attachments: Vec::new(),
        output_file: None,
    }];
    let chat = batch(
        "chat",
        Route::Live,
        0,
        vec![
            row(
                1,
                text_message("prompt", "s", Role::User, "find the needle", None),
            ),
            row(2, call),
            row(3, result),
        ],
        &["s"],
    );
    w.store_reading(chat, Some(&SOURCE_RECORD)).unwrap();
    for (input, kind, at) in [
        ("hook-a", "hook_permission_request", 1_000),
        ("hook-b", "hook_stop", 2_000),
        ("hook-c", "hook_notification", 4_000),
    ] {
        hook(&w, input, kind, at);
    }
    let session = "0f4c8b1e-2d3a-4b5c-8d9e-1a2b3c4d5e6f";
    let mut todo = batch("todo", Route::Live, 0, Vec::new(), &[]);
    todo.input.format = "tool-context".into();
    let path = format!("/home/op/.claude/todos/{session}-agent-{session}.json");
    let observation = todo.observation.as_mut().unwrap();
    observation.path_bytes = path.clone().into_bytes();
    observation.path = path;
    todo.parse.clear();
    w.store_reading(todo, Some(&SOURCE_RECORD)).unwrap();
    let message_only = batch(
        "message-without-session-record",
        Route::Live,
        0,
        vec![row(
            1,
            text_message(
                "message-only",
                "unlisted",
                Role::User,
                "a message without a session header",
                None,
            ),
        )],
        &[],
    );
    w.store_reading(message_only, Some(&SOURCE_RECORD)).unwrap();
    let mut detached = batch("input-events", Route::Capture, 0, Vec::new(), &[]);
    detached.input.format = "hermes".into();
    detached.parse[0].output.events.extend(
        [
            super::input_events::event((1, 2), "first"),
            super::input_events::event((4, 5), "second"),
        ]
        .map(Into::into),
    );
    w.store_reading(detached, Some(&SOURCE_RECORD)).unwrap();
    for id in ["first-document", "second-document"] {
        let doc = super::documents::document(id, "this document has no session", 1);
        w.store_reading(super::documents::doc_batch(id, doc), Some(&SOURCE_RECORD))
            .unwrap();
    }
    settled(&w);
    w
}

/// The tables `group` declares.
fn tables(group: &str) -> Vec<&'static str> {
    let group = crate::schema::groups::GROUPS
        .iter()
        .find(|g| g.name == group)
        .unwrap();
    group
        .steps
        .iter()
        .flat_map(|sql| sql.lines())
        .filter_map(|line| line.strip_prefix("CREATE TABLE "))
        .map(|rest| rest.split([' ', '(']).next().unwrap())
        .collect()
}

/// Every row of `groups`' tables by natural keys: row keys (`pk`) and the
/// commit numbers a row was written at are left out, and a column naming a
/// session, message, event, document or block row names its ID. What the
/// summary worker keeps to continue later runs depends on how the rows
/// arrived. Omit its fold checkpoints (`summary_resume`, one per run's end)
/// and compare the summaries' outputs whole.
fn rows(w: &TestArchive, groups: &[&str]) -> Vec<String> {
    let conn = crate::archive::open_read(&w.archive.index_db()).unwrap();
    crate::search::files::attach(&conn).unwrap();
    let mut out = Vec::new();
    for group in groups {
        for table in tables(group) {
            if table == "summary_resume" {
                continue;
            }
            let columns: Vec<String> = conn
                .prepare("SELECT name FROM pragma_table_info(?1) ORDER BY cid")
                .unwrap()
                .query_map([table], |r| r.get(0))
                .unwrap()
                .collect::<rusqlite::Result<_>>()
                .unwrap();
            let values: Vec<String> = columns
                .iter()
                .filter(|c| {
                    *c != "pk"
                        && *c != "marked"
                        && !c.ends_with("commit_number")
                })
                .map(|c| match c.as_str() {
                    "session_pk" => "(SELECT id FROM session WHERE pk=t.session_pk)".to_owned(),
                    "message_pk" => "(SELECT id FROM message WHERE pk=t.message_pk)".to_owned(),
                    "event_pk" => "(SELECT id FROM event WHERE pk=t.event_pk)".to_owned(),
                    "document_pk" => "(SELECT id FROM document WHERE pk=t.document_pk)".to_owned(),
                    c if c.ends_with("block_pk") => format!(
                        "(SELECT m.id||'#'||b.position FROM block b JOIN message m ON m.pk=b.message_pk WHERE b.pk=t.{c})"
                    ),
                    c => format!("t.\"{c}\""),
                })
                .map(|value| format!("CASE WHEN typeof({value})='blob' THEN hex({value}) ELSE {value} END"))
                .collect();
            let mut found: Vec<String> = conn
                .prepare(&format!(
                    "SELECT json_array({}) FROM \"{table}\" t",
                    values.join(",")
                ))
                .unwrap()
                .query_map([], |r| r.get::<_, String>(0))
                .unwrap()
                .map(|row| format!("{table} {}", row.unwrap()))
                .collect();
            found.sort();
            out.extend(found);
        }
        if *group == "live" {
            // Live facts are columns of the session row (group `parse`),
            // which the live recompute clears and replays.
            let mut live: Vec<String> = conn
                .prepare("SELECT json_array(id, live_facts, live_last_at) FROM session")
                .unwrap()
                .query_map([], |r| r.get::<_, String>(0))
                .unwrap()
                .map(|row| format!("session live {}", row.unwrap()))
                .collect();
            live.sort();
            out.extend(live);
        }
        if *group == "search" {
            let ids = conn
                .prepare("SELECT rowid FROM output.output_fts ORDER BY rowid")
                .unwrap()
                .query_map([], |r| r.get::<_, i64>(0))
                .unwrap()
                .collect::<rusqlite::Result<Vec<_>>>()
                .unwrap();
            let totals: (i64, i64) = conn
                .query_row("SELECT entries,tokens FROM output.search_file", [], |r| {
                    r.try_into()
                })
                .unwrap();
            out.push(format!("output entries {ids:?} totals {totals:?}"));
            let mut prose: Vec<String> = conn
                .prepare(
                    "SELECT json_array(p.kind, m.id, d.id, p.at, p.at_until, p.own, p.eligible, p.length)
                     FROM prose(NULL) p
                     LEFT JOIN message m ON p.kind <> 3 AND m.pk = p.message
                     LEFT JOIN document d ON p.kind = 3 AND d.pk = p.message",
                )
                .unwrap()
                .query_map([], |r| r.get(0))
                .unwrap()
                .collect::<rusqlite::Result<_>>()
                .unwrap();
            prose.sort();
            out.push(format!("prose {prose:?}"));
            let commands: i64 = conn
                .query_row(
                    "SELECT count(*) FROM tool_call_trigram WHERE tool_call_trigram MATCH ?1",
                    [crate::search::holds_every_sequence("cargo")],
                    |r| r.get(0),
                )
                .unwrap();
            out.push(format!("tool_call_trigram cargo {commands}"));
        }
    }
    out
}

/// Two conversations stating one message, which a live capture of the
/// second shows in its session: the first's active path runs through it.
fn branched() -> TestArchive {
    let w = filled();
    let message = |id: &str, session: &str, parent: Option<&str>, at: i64| {
        let mut message = text_message(id, session, Role::Assistant, id, None);
        message.parent = parent.map(|p| MessageId::parse(&format!("claude-code:{p}")).unwrap());
        message.at = Timestamp::from_unix_ms(at);
        message
    };
    let mut first = batch(
        "first",
        Route::Capture,
        0,
        vec![
            row(1, message("root", "first", None, 1_000)),
            row(2, message("shared", "first", Some("root"), 2_000)),
            row(3, message("leaf", "first", Some("shared"), 3_000)),
        ],
        &["first"],
    );
    first.parse[0].output.push_event(Event {
        at_quality: polylogue_model::TimeQuality::Intrinsic,
        at_precision: Some(polylogue_model::Precision::Instant),
        at_until: None,
        session: Some(sid("first")),
        kind: "active_leaf".into(),
        at: Timestamp::from_unix_ms(3_000),
        after: Some(MessageId::parse("claude-code:leaf").unwrap()),
        range: Some((3, 4)),
        data: serde_json::Value::Null,
    });
    w.store_reading(first, Some(&SOURCE_RECORD)).unwrap();
    let second = batch(
        "second",
        Route::Live,
        0,
        vec![row(1, message("shared", "second", None, 2_000))],
        &["second"],
    );
    w.store_reading(second, Some(&SOURCE_RECORD)).unwrap();
    settled(&w);
    w
}

/// The group, every group that depends on it, and the queue the open left.
fn check(group: &str, dropped: &[&str]) {
    check_over(filled(), group, dropped);
}

fn check_over(fresh: TestArchive, group: &str, dropped: &[&str]) {
    let expected = rows(&fresh, dropped);
    assert!(!expected.is_empty());
    let (w, queued) = recomputed(fresh, group);
    assert_eq!(queued, dropped);
    let actual = rows(&w, dropped);
    if actual != expected {
        let missing: Vec<_> = expected.iter().filter(|r| !actual.contains(r)).collect();
        let extra: Vec<_> = actual.iter().filter(|r| !expected.contains(r)).collect();
        panic!(
            "{group} recompute differs from a fresh fill:\nmissing {missing:#?}\nextra {extra:#?}"
        );
    }
}

#[test]
fn a_summary_recompute_equals_a_fresh_fill() {
    check("summary", &["summary"]);
}

#[test]
fn rebuilding_summaries_preserves_path_dependencies_and_transcript_versions() {
    let fresh = branched();
    let layout = |w: &TestArchive| {
        let conn = crate::archive::open_read(&w.archive.index_db()).unwrap();
        let paths = conn.prepare("SELECT p.message_id, s.id FROM active_path_elsewhere p JOIN session s ON s.pk = p.session_pk")
            .unwrap().query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)))
            .unwrap().collect::<rusqlite::Result<Vec<_>>>().unwrap();
        assert_eq!(
            paths,
            [(
                "claude-code:shared".to_owned(),
                "claude-code:first".to_owned()
            )]
        );
        conn.prepare("SELECT s.id, t.state, l.position, l.body FROM transcript_state t JOIN session s ON s.pk = t.session_pk JOIN transcript_line l ON l.session_pk = s.pk ORDER BY s.id, l.position")
            .unwrap().query_map([], |row| Ok((row.get::<_, String>(0)?,row.get::<_, Vec<u8>>(1)?,row.get::<_, i64>(2)?,row.get::<_, Vec<u8>>(3)?)))
            .unwrap().collect::<rusqlite::Result<Vec<_>>>().unwrap()
    };
    let expected = layout(&fresh);
    assert!(expected.iter().any(|row| row.0 == "claude-code:first"));
    let (w, queued) = recomputed(fresh, "summary");
    assert_eq!(queued, ["summary"]);
    assert_eq!(layout(&w), expected);
}

#[test]
fn an_append_during_a_stop_fold_keeps_the_closed_intervals() {
    let w = test_archive();
    hook(&w, "hook-a", "hook_permission_request", 1_000);
    settled(&w);

    let pause = w.writer.sender().pause_summary_for_test();
    hook(&w, "hook-b", "hook_stop", 2_000);
    pause.wait().unwrap();
    hook(&w, "hook-c", "hook_notification", 4_000);
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    pause.release();
    settled(&w);

    assert_eq!(
        w.rows("SELECT aspect, value, started_at, ended_at, closed_by FROM live_interval ORDER BY aspect"),
        [
            serde_json::json!({"aspect":"activity", "value":"waiting", "started_at":1000, "ended_at":2000, "closed_by":"hook_stop"}),
            serde_json::json!({"aspect":"waiting_on", "value":"permission", "started_at":1000, "ended_at":2000, "closed_by":"hook_stop"}),
        ]
    );
}

#[test]
fn a_live_recompute_equals_a_fresh_fill() {
    check("live", &["live"]);
}

#[test]
fn a_capture_facts_recompute_equals_a_fresh_fill() {
    let fresh = filled();
    assert!(
        rows(&fresh, &["capture_facts"])
            .iter()
            .any(|row| row.starts_with("side_file ")),
        "the fixture has a side file"
    );
    drop(fresh);
    check("capture_facts", &["capture_facts"]);
}

#[test]
fn numbered_output_files_are_replaced_without_rebuilding_command_postings() {
    let w = filled();
    let output = |w: &TestArchive| {
        let conn = crate::archive::open_read(&w.archive.index_db()).unwrap();
        crate::search::files::output_path(&conn).unwrap().unwrap()
    };
    let old = output(&w);
    // The previous release had numbered databases and no output.db.
    // Leave their directory in place until the catalog selects a new set.
    let w = w.reopen_after(|index| {
        std::fs::rename(&old, old.with_file_name("0.db")).unwrap();
        let conn = rusqlite::Connection::open(index).unwrap();
        // A non-default FTS setting identifies the original trigram table.
        conn.execute_batch(
            "INSERT INTO tool_call_trigram(tool_call_trigram, rank) VALUES ('automerge', 8);
             UPDATE meta SET value = json_set(value, '$.search.rule', 2)
             WHERE key = 'group_versions';",
        )
        .unwrap();
    });
    let selected = output(&w);
    let automerge: i64 = crate::archive::open_read(&w.archive.index_db())
        .unwrap()
        .query_row(
            "SELECT v FROM tool_call_trigram_config WHERE k = 'automerge'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(automerge, 8);
    // A stop after selection, before any refill, keeps the pending work.
    let w = w.reopen_after(|_| {});
    assert_eq!(output(&w), selected);
    assert_eq!(w.writer.recompute_step(1).unwrap().unwrap().group, "search");
    assert!(w.writer.recompute_step(1).unwrap().is_none());
    settled(&w);
    let new = output(&w);
    assert_ne!(old, new);
    let file = rusqlite::Connection::open(new).unwrap();
    let matches: i64 = file
        .query_row(
            "SELECT count(*) FROM output_fts WHERE output_fts MATCH 'strasse lodz'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(matches, 1);
}

#[test]
fn runtime_search_recompute_replaces_stale_files_and_refills_both_indexes() {
    let w = filled();
    let fresh = rows(&w, &["search"]);
    let conn = crate::archive::open_read(&w.archive.index_db()).unwrap();
    let path = crate::search::files::output_path(&conn).unwrap().unwrap();
    rusqlite::Connection::open(&path)
        .unwrap()
        .execute(
            "INSERT INTO output_fts(rowid,body) VALUES(999996,'orphan')",
            [],
        )
        .unwrap();
    assert_ne!(rows(&w, &["search"]), fresh);
    w.writer.again(Again::Group("search".into())).unwrap();
    assert_ne!(
        crate::search::files::output_path(&conn).unwrap().unwrap(),
        path
    );
    assert_eq!(w.writer.recompute_step(1).unwrap().unwrap().group, "search");
    settled(&w);
    assert_eq!(rows(&w, &["search"]), fresh);
}

#[test]
fn a_search_rule_change_selects_the_new_files_on_the_open_writer() {
    let _archive: TestArchive = filled().reopen_after(|index| {
        let conn = crate::archive::open_write(index, 8).unwrap();
        conn.execute(
            "UPDATE meta SET value = json_set(value, '$.search.rule', 0)
             WHERE key = 'group_versions'",
            [],
        )
        .unwrap();
        crate::schema::ensure_index(&conn).unwrap();
        crate::search::files::verify_identity(&conn).unwrap();
    });
}

#[test]
fn a_search_rule_change_allows_replacing_calls_before_text_refill() {
    let w = reopen_with_changed_rule(filled(), "search");
    let mut read = batch("chat", Route::Live, 0, Vec::new(), &["s"]);
    let head = w.head(&read.input.id).unwrap();
    let mut parse = Replacement::new().unwrap();
    parse.push(read.parse.remove(0)).unwrap();
    w.writer
        .replace_chain(read.input, head.chain, head.length, parse)
        .unwrap();
    let conn = crate::archive::open_read(&w.archive.index_db()).unwrap();
    let count: i64 = conn
        .query_row("SELECT count(*) FROM tool_call", [], |r| r.get(0))
        .unwrap();
    assert_eq!(count, 0);
}

#[test]
fn a_search_recompute_equals_a_fresh_fill() {
    check("search", &["search"]);
}

/// Full-text files that do not belong to the index are replaced by an empty
/// set and filled by the search recompute; the rest of the index stays.
#[test]
fn invalid_search_files_recompute_search_and_keep_the_index() {
    let fresh = filled();
    let expected = rows(&fresh, &["parse", "search"]);
    let w = fresh.reopen_after(|index| {
        let conn = rusqlite::Connection::open(index).unwrap();
        crate::search::files::attach(&conn).unwrap();
        conn.execute("UPDATE output.search_file SET id = 'other'", [])
            .unwrap();
    });
    let mut queued = Vec::new();
    while let Some(progress) = w.writer.recompute_step(1).unwrap() {
        queued.push(progress.group);
    }
    assert_eq!(queued, ["search"]);
    settled(&w);
    assert_eq!(rows(&w, &["parse", "search"]), expected);
}

/// What the index keeps of inputs.db commits is the same whether they are
/// taken in at once, newest first in steps of one commit (as a fresh index
/// follows the archive), or oldest first in steps (as a recompute does):
/// every step reads the newest facts as of the last commit.
#[test]
fn capture_facts_taken_in_steps_in_either_direction_equal_one_pass() {
    let (mut writer, archive, _lock, _dir) = filled().into_parts();
    writer.stop();
    drop(writer);
    let mut conn = rusqlite::Connection::open(archive.paths.index_db()).unwrap();
    crate::source::attach(
        &conn,
        &archive.paths,
        &[crate::source::ArchiveSchema::Inputs],
    )
    .unwrap();
    crate::sql_functions::register(&conn).unwrap();
    let through: u64 = conn
        .query_row(
            "SELECT max(n) FROM (SELECT max(commit_number) AS n FROM inputs.observation
             UNION ALL SELECT max(commit_number) FROM inputs.revision)",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert!(through > 3, "the fixture spans several commits");
    let taken = |conn: &mut rusqlite::Connection, steps: &[(u64, u64)]| -> Vec<String> {
        let tx = conn.transaction().unwrap();
        tx.execute_batch(
            "DELETE FROM catch_up_order; DELETE FROM side_file; DELETE FROM stored_chain;",
        )
        .unwrap();
        for &(after, upto) in steps {
            crate::writer::capture::take_in_inputs(&tx, after, upto).unwrap();
        }
        let rows = tx
            .prepare(
                "SELECT 'order ' || input || ' ' || format || ' ' || ifnull(observed_at, '-')
                 FROM catch_up_order
                 UNION ALL SELECT 'side ' || input || ' ' || origin || ' ' || kind || ' ' || ifnull(session_id, '-')
                 FROM side_file
                 UNION ALL SELECT 'chain ' || input || ' ' || chain || ' ' || format || ' ' || reads || refused || finished
                     || ' ' || stored || ' ' || parsed || ' ' || parser_version || ' ' || parsed_to || ' ' || seen_to
                 FROM stored_chain
                 UNION ALL SELECT 'total ' || format || ' ' || parser_version || ' ' || grew || waits || ' ' || chains || ' ' || stored
                 FROM chain_total ORDER BY 1",
            )
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<rusqlite::Result<Vec<String>>>()
            .unwrap();
        tx.rollback().unwrap();
        rows
    };
    let once = taken(&mut conn, &[(0, through)]);
    assert!(once.iter().any(|row| row.starts_with("side ")), "{once:#?}");
    for kind in ["order ", "chain ", "total "] {
        assert!(once.iter().any(|row| row.starts_with(kind)), "{once:#?}");
    }
    let newest_first: Vec<(u64, u64)> = (1..=through).rev().map(|k| (k - 1, k)).collect();
    assert_eq!(taken(&mut conn, &newest_first), once);
    let oldest_first: Vec<(u64, u64)> = (1..=through).map(|k| (k - 1, k)).collect();
    assert_eq!(taken(&mut conn, &oldest_first), once);
}

#[test]
fn rebuilding_work_indexes_keeps_summaries_without_queueing_a_refill() {
    let fresh = filled();
    let expected = rows(&fresh, &["summary"]);
    assert!(!expected.is_empty());
    let reopened = reopen_with_changed_rule(fresh, "work_indexes");
    let reopened = reopen_with_changed_rule(reopened, "spawn_cards");
    let reopened = reopen_with_changed_rule(reopened, "key_blocks");
    assert_eq!(rows(&reopened, &["summary"]), expected);
    assert!(reopened.writer.recompute_step(1).unwrap().is_none());
}

#[test]
fn corrected_future_file_time_keeps_its_place_after_rebuild() {
    let w = test_archive();
    for (input, start, seen, modified) in [
        ("corrected", 0, 1000, 4_070_908_800_000_i64),
        ("newer", 0, 3000, 2500),
        ("corrected", 100, 4000, 2000),
    ] {
        let mut reading = batch(input, Route::Live, start, vec![], &[]);
        reading.parse.clear();
        let observation = reading.observation.as_mut().unwrap();
        observation.seen_at_ms = seen;
        observation.facts = Some(crate::FileFacts {
            device: 1,
            inode: if input == "newer" { 2 } else { 1 },
            size: start + 100,
            mtime_ns: i128::from(modified) * 1_000_000,
            ctime_ns: i128::from(seen) * 1_000_000,
        });
        w.store_reading(reading, Some(&SOURCE_RECORD)).unwrap();
    }
    settled(&w);
    let check = |w: &TestArchive| {
        assert_eq!(
            w.rows(
                "SELECT input, observed_at FROM catch_up_order ORDER BY observed_at DESC, input"
            ),
            vec![
                serde_json::json!({"input":"newer","observed_at":2500}),
                serde_json::json!({"input":"corrected","observed_at":2000})
            ]
        );
    };
    check(&w);
    let (rebuilt, _) = recomputed(w, "capture_facts");
    check(&rebuilt);
}
