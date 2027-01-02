//! Query plans of the default pages and of conditions on indexed columns,
//! read with `EXPLAIN QUERY PLAN` against the production schema.

use super::*;
use polylogue_model::ToolAction;

fn plan(reader: &crate::read::Reader<'_>, sql: &str) -> Vec<String> {
    reader
        .query(&format!("EXPLAIN QUERY PLAN {sql}"), &[])
        .unwrap()
        .into_iter()
        .map(|row| row["detail"].as_str().unwrap().to_owned())
        .collect()
}

fn page_plan(f: &WriterArchive, text: &str) -> Vec<String> {
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let program = crate::query::compile(text, &options()).unwrap();
    plan(
        &reader,
        &program.statements.page(
            &program.order,
            program.params.len(),
            None,
            false,
            crate::query::PageColumns::All,
        ),
    )
}

fn ids(f: &WriterArchive, text: &str, field: &str) -> Vec<String> {
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.page_size = None;
    options.fields = vec![field.into()];
    let selected = reader.prepare_query_selection(text, &options).unwrap();
    all_rows(&reader, &selected)
        .into_iter()
        .map(|row| row.values[field].as_str().unwrap_or_default().to_owned())
        .collect()
}

/// The steps of a default page's plan outside correlated subqueries: what
/// the page itself reads, not the per-row values it computes.
fn page_steps(f: &WriterArchive, text: &str) -> Vec<String> {
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let program = crate::query::compile(text, &options()).unwrap();
    let sql = program.statements.page(
        &program.order,
        program.params.len(),
        None,
        false,
        crate::query::PageColumns::All,
    );
    let rows = reader
        .query(&format!("EXPLAIN QUERY PLAN {sql}"), &[])
        .unwrap();
    let mut inner = std::collections::HashSet::new();
    let mut steps = Vec::new();
    for row in rows {
        let (id, parent) = (row["id"].as_i64().unwrap(), row["parent"].as_i64().unwrap());
        let detail = row["detail"].as_str().unwrap().to_owned();
        if inner.contains(&parent) || detail.starts_with("CORRELATED SCALAR SUBQUERY") {
            inner.insert(id);
            continue;
        }
        steps.push(detail);
    }
    steps
}

/// The default page of every unit reads its rows in the order of an index
/// and stops after the page: no step sorts the whole result, and no step
/// reads every message, event or tool call (docs/query.md, paging). A sort
/// of the last terms orders only rows that share the index's leading terms
/// as the index is walked, so it is allowed. What a correlated subquery does
/// for one row is the cost of a column, not of the page.
#[test]
fn default_pages_read_in_index_order() {
    let f = fixture();
    for unit in polylogue_query::units::Unit::all() {
        let text = unit.name();
        let Ok(program) = crate::query::compile(text, &options()) else {
            continue;
        };
        // A derived relation, and a unit whose rows are computed (`files`,
        // `turns`), is computed whole before its page.
        let spec = crate::query::units::spec(unit);
        if program.statements.hydration.is_none() || !spec.reads_a_table() {
            continue;
        }
        // The units over the large tables, and links, read in an index's
        // order. The others (live intervals, processes, the change feed and
        // the archive's units) hold few rows, sorted at read.
        use polylogue_query::units::Unit as U;
        let in_index_order = matches!(
            unit,
            U::Sessions
                | U::Messages
                | U::Blocks
                | U::ToolCalls
                | U::Events
                | U::Documents
                | U::SessionLinks
        );
        let steps = page_steps(&f, text);
        let mut undated = false;
        for step in &steps {
            undated |= step == "UNION ALL";
            // Tool calls that share a time, the undated ones included, are
            // ordered by their message ID and block position, which the
            // time index cannot hold.
            let shared_time = unit == polylogue_query::units::Unit::ToolCalls && undated;
            assert!(
                !in_index_order
                    || !step.starts_with("USE TEMP B-TREE")
                    || step.contains(" LAST ")
                    || shared_time,
                "{text}: {steps:#?}"
            );
            for table in ["message", "event", "tool_call"] {
                // A scan of a whole table reads every row; a scan in an
                // index's order stops after the page.
                assert!(
                    !(step.starts_with("SCAN ") && step.ends_with(&format!(" {table}")))
                        && step != &format!("SCAN {table}"),
                    "{text}: {steps:#?}"
                );
            }
        }
    }
    for (text, index) in [
        ("messages", "message_time"),
        ("events", "event_time"),
        ("sessions", "session_logical_active"),
    ] {
        let steps = page_plan(&f, text);
        assert!(
            steps
                .iter()
                .any(|step| step.contains(&format!("INDEX {index}"))),
            "{text}: {steps:#?}"
        );
    }
}

/// A time bound compiles to comparisons of the time's columns, so its page
/// seeks a range of the time index and reads no stored time bytes.
#[test]
fn time_bounds_seek_the_time_index() {
    let f = fixture();
    for (text, index) in [
        ("messages where since:2026-01-01", "message_time (at>?)"),
        (
            "messages where until:2026-01-01",
            "message_time (at>? AND at<?)",
        ),
        ("events where since:2026-01-01", "event_time (at>?)"),
    ] {
        let steps = page_plan(&f, text);
        assert!(
            steps.iter().any(|step| step.contains(index)),
            "{text}: {steps:#?}"
        );
    }
    let program = crate::query::compile(
        "messages where since:2026-01-01 until:2026-02-01",
        &options(),
    )
    .unwrap();
    let keyed = &program.statements;
    assert!(keyed.hydration.is_some(), "messages are read by key");
    for function in ["pl_time", "at_time", "json_extract", " OR "] {
        assert!(
            !keyed.selected.contains(function),
            "{function}: {}",
            keyed.selected
        );
    }
}

/// A time condition holds when the whole period of a row's time meets it,
/// fails when none does and is otherwise unknown, which neither it nor its
/// negation matches; `since:` and `until:` select the times that overlap
/// the window (docs/query.md, times).
#[test]
fn time_conditions_test_whole_periods() {
    use polylogue_model::{Precision, TimeAccuracy, TimeQuality, Timestamp};
    let mut f = WriterArchive::new();
    let ms = |ms| Timestamp::from_unix_ms(ms).unwrap();
    let mut messages = vec![];
    for (id, time) in [
        (
            "test:instant",
            Some((1_000, TimeAccuracy::intrinsic(Precision::Instant))),
        ),
        (
            "test:period",
            Some((
                500,
                TimeAccuracy {
                    quality: TimeQuality::Intrinsic,
                    precision: Some(Precision::Bounded),
                    until: Some(ms(2_500)),
                },
            )),
        ),
        (
            "test:second",
            Some((3_000, TimeAccuracy::intrinsic(Precision::Second))),
        ),
        ("test:undated", None),
    ] {
        let mut message = said("test:periods", id, Role::User, None, Some("a prompt"));
        if let Some((at, accuracy)) = time {
            message.at = Some(ms(at));
            message.at_quality = accuracy.quality;
            message.at_precision = accuracy.precision;
            message.at_until = accuracy.until;
        }
        messages.push(message);
    }
    f.write_session(session_of("test:periods"), messages);
    let t = |s: u32| format!("1970-01-01T00:00:0{s}Z");
    for (condition, expected) in [
        (
            format!("since:{}", t(2)),
            &["test:period", "test:second"][..],
        ),
        // `until:` a second ends with that second.
        (
            format!("until:{}", t(1)),
            &["test:period", "test:instant"][..],
        ),
        (format!("until:{}", t(0)), &["test:period"][..]),
        (
            format!("at >= {}", t(1)),
            &["test:instant", "test:second"][..],
        ),
        (format!("NOT at >= {}", t(1)), &[][..]),
        (
            format!("at < {}", t(3)),
            &["test:period", "test:instant"][..],
        ),
        (format!("NOT at < {}", t(3)), &["test:second"][..]),
        (
            format!("at < {} OR at >= {}", t(1), t(3)),
            &["test:second"][..],
        ),
        (
            "at:*".to_owned(),
            &["test:period", "test:instant", "test:second", "test:undated"][..],
        ),
    ] {
        assert_eq!(
            ids(&f, &format!("messages where {condition}"), "id"),
            expected,
            "{condition}"
        );
    }
    // The session's latest activity is the latest period's: [3, 4) s.
    for (condition, expected) in [
        (format!("since:{}", t(3)), &["test:periods"][..]),
        (format!("last_active >= {}", t(3)), &["test:periods"][..]),
        (format!("last_active > {}", t(3)), &[][..]),
    ] {
        assert_eq!(
            ids(&f, &format!("sessions where {condition}"), "id"),
            expected,
            "{condition}"
        );
    }
}

/// Reading in index order keeps the documented order: dated rows oldest
/// first, rows without a time after them.
#[test]
fn undated_messages_follow_dated_ones() {
    let mut f = WriterArchive::new();
    f.write_session(
        session_of("test:order"),
        [
            ("test:undated", None),
            ("test:late", Some(2_000)),
            ("test:early", Some(1_000)),
        ]
        .into_iter()
        .map(|(id, at)| said("test:order", id, Role::User, at, Some("a prompt")))
        .collect(),
    );
    assert_eq!(
        ids(&f, "messages", "id"),
        ["test:early", "test:late", "test:undated"]
    );
}

/// `outcome:` compares the stored column, so with `action:` the
/// `tool_call_action` index answers both conditions.
#[test]
fn outcome_condition_uses_tool_call_action_index() {
    let f = fixture();
    let steps = page_plan(&f, "tool_calls where action:shell outcome:error");
    assert!(
        steps
            .iter()
            .any(|step| step.contains("INDEX tool_call_action (action=? AND <expr>=?)")),
        "{steps:#?}"
    );
}

#[test]
fn a_bounded_failure_query_seeks_dates_and_retains_unpaired_failures() {
    let mut fixture = WriterArchive::new();
    let session = "test:failure-window";
    let mut messages = Vec::new();
    for (name, at, outcome, coarse) in [
        ("old", 100, Some(ToolOutcome::Error { reason: None }), false),
        (
            "coarse",
            4_900,
            Some(ToolOutcome::Error { reason: None }),
            true,
        ),
        (
            "recent",
            6_000,
            Some(ToolOutcome::Error { reason: None }),
            false,
        ),
        ("ok", 7_000, Some(ToolOutcome::Ok), false),
        ("unpaired", 5_500, None, false),
        // No result and begun before the bound: whether it reached the
        // bound is unknown, so a bound neither keeps nor rejects it.
        ("stale", 300, None, false),
    ] {
        let mut call = message_in(
            session,
            &format!("test:{name}"),
            Role::Assistant,
            at,
            vec![shell_block(name, name)],
        );
        if coarse {
            call.at_precision = Some(polylogue_model::Precision::Second);
        }
        messages.push(call);
        if let Some(outcome) = outcome {
            messages.push(message_in(
                session,
                &format!("test:{name}-result"),
                Role::User,
                at + 1,
                vec![result_block(name, outcome, "synthetic result")],
            ));
        }
    }
    messages.sort_by_key(|message| message.at);
    fixture.write_session(session_of(session), messages);
    // Model a terminal failure reported without a paired result.
    let index = rusqlite::Connection::open(fixture.archive.paths.index_db()).unwrap();
    assert_eq!(index.execute(
        "UPDATE tool_call SET outcome='error' WHERE call_id='unpaired' AND result_message_id IS NULL",
        [],
    ).unwrap(), 1);
    drop(index);

    // Whatever the outcome asked for, or none: calls with a result seek a
    // range of times and calls without one are read beside them.
    for (query, index, expected) in [
        (
            "tool_calls where since:1970-01-01T00:00:05Z",
            "INDEX tool_call_result_time",
            // `coarse` began in second 4 but its result, exact to the
            // millisecond, came at 4.901 s: it ended before the bound.
            &["unpaired", "recent", "ok"][..],
        ),
        (
            "tool_calls where since:1970-01-01T00:00:05Z outcome:ok",
            "INDEX tool_call_outcome_time",
            &["ok"][..],
        ),
    ] {
        let steps = page_plan(&fixture, query);
        assert!(
            steps
                .iter()
                .any(|step| step.contains(index) && step.contains("at>?")),
            "{query}: {steps:#?}"
        );
        assert_eq!(ids(&fixture, query, "command"), expected, "{query}");
    }
    // Failed calls without a time bound are counted from the failed calls
    // alone: a listing's count, a count by day and a narrowed count.
    for query in [
        "tool_calls where outcome:error",
        "tool_calls where outcome:error | group by day(at) | count",
        "tool_calls where outcome:error tool:Bash | count",
    ] {
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        let program = crate::query::compile(query, &options()).unwrap();
        let statements = &program.statements;
        let statement = match statements.hydration {
            None => statements.selected.clone(),
            Some(_) => statements.count(false),
        };
        let steps = plan(&reader, &statement);
        assert!(
            steps
                .iter()
                .any(|step| step.contains("INDEX tool_call_failure_time")),
            "{query}: {steps:#?}"
        );
    }
    let query = "tool_calls where outcome:error since:1970-01-01T00:00:05Z";
    let steps = page_plan(&fixture, query);
    assert!(
        steps
            .iter()
            .any(|step| step.contains("INDEX tool_call_outcome_time") && step.contains("at>?")),
        "{steps:#?}"
    );

    // Within outcome:error the added alternative can never match. The OR
    // keeps the time condition out of the optimizer's required conjuncts.
    let oracle =
        "tool_calls where outcome:error AND (since:1970-01-01T00:00:05Z OR outcome:pending)";
    let expected = ["unpaired", "recent"];
    assert_eq!(ids(&fixture, oracle, "command"), expected);
    assert_eq!(ids(&fixture, query, "command"), expected);
}

#[test]
fn named_session_drives_a_page_of_shell_calls() {
    let mut fixture = WriterArchive::new();
    for (id, calls) in [
        (
            "test:target",
            &[
                (ToolAction::Shell, "cargo test", 1),
                (ToolAction::Shell, "cargo Test", 2),
                (ToolAction::Shell, "cargo build", 3),
                (ToolAction::FileRead, "cargo test", 4),
            ][..],
        ),
        (
            "test:target-other",
            &[(ToolAction::Shell, "cargo test", 5)][..],
        ),
    ] {
        // Each call is its own message at its time, its result beside it.
        let mut messages = vec![];
        for (n, &(action, command, at)) in calls.iter().enumerate() {
            let call_id = format!("{id}-{n}");
            let mut block = shell_block(&call_id, command);
            if let Block::ToolCall { action: kind, .. } = &mut block {
                *kind = action;
            }
            messages.push(message_in(
                id,
                &format!("{id}:m{n}"),
                Role::Assistant,
                at,
                vec![block],
            ));
            messages.push(message_in(
                id,
                &format!("{id}:r{n}"),
                Role::User,
                at,
                vec![result_block(&call_id, ToolOutcome::Ok, "")],
            ));
        }
        fixture.write_session(session_of(id), messages);
    }
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.page_size = Some(100);
    let program = crate::query::compile(
        "tool_calls where session:test:target action:shell command_norm:\"cargo test\" \
         | fields command,command_norm",
        &options,
    )
    .unwrap();
    let sql = program.statements.page(
        &program.order,
        program.params.len(),
        None,
        false,
        crate::query::PageColumns::All,
    );
    let mut params = program.params.clone();
    params.push(crate::SqlValue::Int(101));
    let plan = reader
        .query(&format!("EXPLAIN QUERY PLAN {sql}"), &params)
        .unwrap();
    assert!(
        plan.iter().any(|step| step["detail"]
            .as_str()
            .is_some_and(|detail| detail.contains("INDEX tool_call_session (session_pk=?"))),
        "{plan:#?}"
    );

    let page = reader.query_page(&program, None).unwrap();
    assert!(!page.more);
    let commands: Vec<_> = page
        .rows
        .into_iter()
        .map(|mut row| {
            crate::query::execute::present(&program, &mut row).unwrap();
            (row["command"].clone(), row["command_norm"].clone())
        })
        .collect();
    assert_eq!(
        commands,
        [
            (
                serde_json::json!("cargo test"),
                serde_json::json!("cargo test")
            ),
            (
                serde_json::json!("cargo Test"),
                serde_json::json!("cargo Test")
            ),
        ]
    );
}

/// `pending` is the stored `unknown` call the session's live state names as
/// open; `unknown` leaves it out; stored outcomes match as stored.
#[test]
fn pending_outcome_matches_open_live_call() {
    let mut f = WriterArchive::new();
    let mut messages = vec![];
    for (id, outcome) in [
        ("test:open", None),
        ("test:lost", None),
        ("test:failed", Some(ToolOutcome::Error { reason: None })),
        ("test:done", Some(ToolOutcome::Ok)),
    ] {
        let call_id = format!("{id}-call");
        messages.push(message_in(
            "test:calls",
            id,
            Role::Assistant,
            1,
            vec![shell_block(&call_id, "true")],
        ));
        if let Some(outcome) = outcome {
            messages.push(message_in(
                "test:calls",
                &format!("{id}:r"),
                Role::User,
                2,
                vec![result_block(&call_id, outcome, "synthetic output")],
            ));
        }
    }
    // The session's hooks say the first call is running.
    let mut running = crate::fixture::writer::event("test:calls", "hook_pre_tool_use", 3, None);
    running.data = serde_json::json!({"tool_name": "Bash", "tool_use_id": "test:open-call"});
    f.events = vec![running];
    f.write_session(session_of("test:calls"), messages);
    f.writer.summarize().unwrap();
    {
        let mut group_options = options();
        group_options.page_size = Some(10);
        group_options.fields.clear();
        let pool = f.reads().unwrap();
        let reader = pool.reader().unwrap();
        for query in [
            "tool_calls | group by tool | count",
            "tool_calls | group by outcome | count",
            "tool_calls where outcome:error | group by tool | count",
            "tool_calls where tool:Bash since:1d | count",
        ] {
            let program = crate::query::compile(query, &group_options).unwrap();
            let steps = plan(&reader, &program.statements.selected);
            if query.contains("by outcome") {
                assert!(
                    steps.iter().any(|d| d.contains("session_open_call")),
                    "{steps:#?}"
                );
                assert!(
                    steps
                        .iter()
                        .any(|d| d.contains("tool_call_pairing") && d.contains("call_id=")),
                    "{steps:#?}"
                );
            }
            assert!(
                steps
                    .iter()
                    .any(|step| step.contains("COVERING INDEX session_call_counts")),
                "{query}: {steps:#?}"
            );
        }
        let grouped = |query: &str| {
            let program = crate::query::compile(query, &group_options).unwrap();
            let mut rows = reader.query_page(&program, None).unwrap().rows;
            for row in &mut rows {
                crate::query::execute::present(&program, row).unwrap();
            }
            rows
        };
        assert_eq!(grouped("tool_calls | group by tool | count")[0]["count"], 4);
        assert_eq!(
            grouped("tool_calls where outcome:error | group by tool | count")[0]["count"],
            1
        );
        let groups = grouped("tool_calls | group by outcome | count");
        assert!(
            groups
                .iter()
                .any(|row| row["outcome"] == "pending" && row["count"] == 1)
        );
        assert!(
            groups
                .iter()
                .any(|row| row["outcome"].is_null() && row["count"] == 1)
        );
    }
    let messages = |text: &str| {
        let mut found = ids(&f, text, "message");
        found.sort();
        found
    };
    assert_eq!(messages("tool_calls where outcome:pending"), ["test:open"]);
    assert_eq!(messages("tool_calls where outcome:unknown"), ["test:lost"]);
    assert_eq!(messages("tool_calls where outcome:Error"), ["test:failed"]);
    assert_eq!(
        messages("tool_calls where outcome:ok OR outcome:pending"),
        ["test:done", "test:open"]
    );
    assert_eq!(
        messages("tool_calls where NOT outcome:unknown"),
        ["test:done", "test:failed", "test:open"]
    );
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.page_size = None;
    options.fields = vec!["message".into(), "outcome".into()];
    let selected = reader
        .prepare_query_selection("tool_calls where message:test:open", &options)
        .unwrap();
    reader
        .visit_selection::<StoreError>(&selected, crate::read::VisitFrom::First, |row| {
            assert_eq!(row.values["outcome"], "pending");
            Ok(ControlFlow::Continue(()))
        })
        .unwrap();
    drop(reader);
    drop(pool);
    f.writer.stop();
    let db = crate::archive::open_write(&f.archive.index_db(), 64).unwrap();
    // Only the ID changes. Stored outcomes and multiplicities stay valid.
    db.execute(
        "UPDATE tool_call SET call_id='test:open-call' WHERE call_id='test:lost-call'",
        [],
    )
    .unwrap();
    options.page_size = Some(10);
    options.fields.clear();
    let groups = crate::query::compile("tool_calls | group by outcome | count", &options).unwrap();
    for (open, expected) in [
        (Some("test:open-call"), 2),
        (Some("test:done-call"), 0),
        (Some("missing"), 0),
        (None, 0),
    ] {
        db.execute(
            "UPDATE session SET live_last_at=NULL, live_facts=json_set(live_facts,'$.open_call.call_id',?1)",
            [open],
        )
        .unwrap();
        let pool = f.reads().unwrap();
        let reader = pool.reader().unwrap();
        let mut rows = reader.query_page(&groups, None).unwrap().rows;
        for row in &mut rows {
            crate::query::execute::present(&groups, row).unwrap();
        }
        let count = |key: serde_json::Value| {
            rows.iter()
                .filter(|row| row["outcome"] == key)
                .map(|row| row["count"].as_u64().unwrap())
                .sum::<u64>()
        };
        assert_eq!(count(serde_json::json!("pending")), expected);
        assert_eq!(count(serde_json::Value::Null), 2 - expected);
        assert_eq!(count(serde_json::json!("ok")), 1);
        assert_eq!(count(serde_json::json!("error")), 1);
    }
}

/// Parents are found through the `session_link_child` index, and a
/// session's links of either end read both link indexes rather than the
/// whole table.
#[test]
fn parent_links_use_index() {
    let f = fixture();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    for sql in [
        "SELECT parent_id FROM session_link WHERE child_id = ?1 AND kind <> 'reference' AND (kind = 'fork' OR copies_prefix = 1)",
        "SELECT pk FROM session_link WHERE parent_id = ?1 OR child_id = ?1",
    ] {
        let steps = plan(&reader, sql);
        assert!(
            steps
                .iter()
                .any(|step| step.contains("USING INDEX session_link_child")),
            "{sql}: {steps:#?}"
        );
        assert!(
            !steps.iter().any(|step| step == "SCAN session_link"),
            "{sql}: {steps:#?}"
        );
    }
    let steps = plan(
        &reader,
        "SELECT pk FROM session_link WHERE parent_id = ?1 OR child_id = ?1",
    );
    assert!(
        steps.iter().any(|step| step.contains("session_link_key")),
        "{steps:#?}"
    );
}

/// An attachment reads each page parent's children through the parent's
/// key, however many children other sessions have.
#[test]
fn attachment_reads_children_through_each_parent_key() {
    let mut f = WriterArchive::new();
    // One session of 3,000 messages and one of three.
    f.write_many(crate::fixture::writer::many_sessions(
        "/synthetic",
        1,
        3_000,
        0,
        1_800_000_000_000,
    ));
    f.write_session(
        session_of("test:small"),
        (0..3)
            .map(|m| {
                let role = if m % 2 == 0 {
                    Role::User
                } else {
                    Role::Assistant
                };
                said(
                    "test:small",
                    &format!("test:small:m{m}"),
                    role,
                    Some(1_800_000_060_000 + m),
                    None,
                )
            })
            .collect(),
    );
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let program = crate::query::compile(
        "sessions with messages(id, role)[role:assistant, last:1]",
        &options(),
    )
    .unwrap();
    let steps = plan(&reader, &program.attach[0].sql);
    let parents = steps
        .iter()
        .position(|step| step.starts_with("SCAN _parents"));
    let children = steps
        .iter()
        .position(|step| step.starts_with("SEARCH m USING INDEX") && step.contains("session_pk=?"));
    assert!(
        matches!((parents, children), (Some(p), Some(c)) if p < c),
        "{steps:#?}"
    );
    assert!(
        !steps
            .iter()
            .any(|step| step == "SCAN m" || step.starts_with("SCAN m ")),
        "{steps:#?}"
    );
}

/// A grouping with the `first N` or `agg …` after it reads the rows
/// entering the grouping once: the unit's rows are scanned once however
/// many such stages follow.
#[test]
fn per_group_stages_read_the_rows_entering_them_once() {
    let f = fixture();
    for (text, alias) in [
        ("sessions | group by origin | first 1", "s"),
        ("sessions | group by origin | count", "s"),
        (
            "sessions | group by origin | agg count(), min(started)",
            "s",
        ),
        (
            "sessions | group by origin | first 2 | group by repo | first 1 | group by origin | count",
            "s",
        ),
        ("messages | group by role | first 1", "m"),
    ] {
        let steps = page_plan(&f, text);
        let scans = steps
            .iter()
            .filter(|step| {
                step.strip_prefix("SCAN ")
                    .is_some_and(|rest| rest == alias || rest.starts_with(&format!("{alias} ")))
            })
            .count();
        assert_eq!(scans, 1, "{text}: {steps:#?}");
    }
}

/// Few rows have an answer to a field, so a condition on one starts from
/// the answers and finds their rows by ID, in a page and in a count.
#[test]
fn a_condition_on_a_field_starts_from_its_answers() {
    let f = fixture();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    for text in [
        "sessions where activity/primary:research",
        "messages where activity/primary:known",
        "orders where delegation/autonomy:low",
        "orders where delegation/autonomy.why:disagree",
        "orders where delegation/autonomy:known | count",
    ] {
        let selected = reader.prepare_query_selection(text, &options()).unwrap();
        let program = selected.program();
        let steps = plan(
            &reader,
            &program.statements.page(
                &program.order,
                program.params.len(),
                None,
                false,
                crate::query::PageColumns::All,
            ),
        );
        let by_id_from_the_answers = steps.windows(3).any(|step| {
            step[0].ends_with("(id=?)")
                && step[1].starts_with("LIST SUBQUERY")
                && step[2] == "SEARCH ac USING PRIMARY KEY (field=?)"
        });
        assert!(by_id_from_the_answers, "{text}: {steps:#?}");
    }
}

/// A landing can have many source commits, most with no observed call.
/// Look up each ID before reading tool rows, including subagents' rows.
#[test]
fn head_commit_starts_with_the_log_entry_instead_of_walking_all_calls() {
    let f = fixture();
    let steps = page_steps(
        &f,
        "tool_calls where head_commit:0123456789abcdef0123456789abcdef01234567 | fields id, session, head_commits, head_attribution",
    );
    assert!(
        steps.iter().any(|d| d.contains("live_head_move_commit"))
            && steps.iter().any(|d| d.contains("tool_call_pairing"))
            && steps.iter().any(|d| d.starts_with("SEARCH t USING INTEGER PRIMARY KEY"))
            // The untimed half can probe at IS NULL by equality. Walking
            // the entire time range looking for a rare hash is the defect.
            && !steps.iter().any(|d| d.starts_with("SCAN t ")
                || (d.contains("tool_call_time") && !d.contains("(at=?)"))),
        "{steps:#?}"
    );
}
