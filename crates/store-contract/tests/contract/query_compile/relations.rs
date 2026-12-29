use super::*;
use serde_json::{Value, json};

fn fixture() -> WriterArchive {
    written(repo_sessions())
}

fn repo_sessions() -> Vec<(Session, Vec<Message>)> {
    [("a", "east", 1), ("b", "east", 3), ("c", "west", 5)]
        .into_iter()
        .map(|(id, repo, tokens)| {
            let session = format!("claude-code:{id}");
            let mut response = message_in(
                &session,
                &format!("claude-code:m-{id}"),
                Role::Assistant,
                1_000,
                vec![],
            );
            response.usage = polylogue_model::Usage {
                input: Some(tokens),
                ..Default::default()
            };
            let placed = Session {
                cwd: vec![format!("/checkouts/{repo}")],
                ..session_of(&session)
            };
            (placed, vec![response])
        })
        .collect()
}

/// The message `id` of `session` (full IDs) in `role` at `at` ms, with no
/// model and so no cost.
fn plain(session: &str, id: &str, role: Role, at: i64) -> Message {
    let mut message = message_in(session, id, role, at, vec![]);
    message.model = None;
    message
}

fn rows(fixture: &WriterArchive, text: &str) -> Vec<Value> {
    rows_with(fixture, text, compile(text, &opts()))
}

#[test]
fn projected_time_comparisons_keep_the_source_period() {
    let session = "claude-code:time";
    let early = plain(session, "claude-code:early", Role::Assistant, 1_125);
    let late = plain(session, "claude-code:late", Role::Assistant, 1_875);
    let mut coarse = plain(session, "claude-code:coarse", Role::Assistant, 1_000);
    coarse.at_precision = Some(polylogue_model::Precision::Second);
    coarse.at_until = polylogue_model::Timestamp::from_unix_seconds(2);
    let mut unknown = plain(session, "claude-code:unknown", Role::Assistant, 0);
    unknown.at = None;
    unknown.at_quality = polylogue_model::TimeQuality::Unknown;
    unknown.at_precision = None;
    let fixture = written(vec![(
        session_of(session),
        vec![early, coarse, late, unknown],
    )]);
    for (query, expected) in [
        (
            "messages where at < 1970-01-01T00:00:01.500Z | fields id",
            "claude-code:early",
        ),
        (
            "messages | fields id, at | where at < 1970-01-01T00:00:01.500Z | fields id",
            "claude-code:early",
        ),
        (
            "messages | fields id, at as stamp | fields id, stamp as recorded | where recorded < 1970-01-01T00:00:01.500Z | fields id",
            "claude-code:early",
        ),
        (
            "messages where at between 1970-01-01T00:00:01.000Z and 1970-01-01T00:00:01.500Z | fields id",
            "claude-code:early",
        ),
        (
            "messages | fields id, at as stamp | where stamp between 1970-01-01T00:00:01.000Z and 1970-01-01T00:00:01.500Z | fields id",
            "claude-code:early",
        ),
        (
            "messages | fields id, at as stamp | where NOT (stamp < 1970-01-01T00:00:01.500Z) | fields id",
            "claude-code:late",
        ),
        (
            "messages where at:1970-01-01T00:00:01.125Z | fields id",
            "claude-code:early",
        ),
        (
            "messages | fields id, at as stamp | where stamp:1970-01-01T00:00:01.125Z | fields id",
            "claude-code:early",
        ),
        (
            "messages | fields id, at as stamp | where NOT (stamp:1970-01-01T00:00:01.125Z) | fields id",
            "claude-code:late",
        ),
        (
            "messages | fields id as left_id | join (messages | fields id as right_id, at as stamp) on left_id = right_id | fields left_id as id, match.stamp as recorded | where recorded < 1970-01-01T00:00:01.500Z | fields id",
            "claude-code:early",
        ),
        (
            "messages | fields id as left_id | join (messages | fields id as right_id, at as stamp) on left_id = right_id | fields left_id as id, match.stamp as recorded | where NOT (recorded < 1970-01-01T00:00:01.500Z) | fields id",
            "claude-code:late",
        ),
        (
            "messages | fields id, at as stamp | where stamp:unknown | fields id",
            "claude-code:unknown",
        ),
    ] {
        assert_eq!(
            rows(&fixture, query),
            vec![json!({"id": expected})],
            "{query}"
        );
    }
}

#[test]
fn scalar_predicates_keep_their_meaning_in_saved_and_projected_reads() {
    let fixture = fixture();
    let definitions = named(&[(
        "saved-token-counts",
        "sessions | fields id, input_tokens as used",
    )]);
    for query in [
        "sessions where abs(input_tokens - 3) between 1 and 3 AND abs(input_tokens - 3) != 1 | sort by id | fields id",
        "sessions | fields id, input_tokens as used | where abs(used - 3) between 1 and 3 AND abs(used - 3) != 1 | sort by id | fields id",
        "query:saved-token-counts | where abs(used - 3) between 1 and 3 AND abs(used - 3) != 1 | sort by id | fields id",
    ] {
        assert_eq!(
            rows_with(&fixture, query, compile_named(query, &definitions)),
            [
                json!({"id": "claude-code:a"}),
                json!({"id": "claude-code:c"})
            ],
            "{query}"
        );
    }
}

fn rows_with(
    fixture: &WriterArchive,
    text: &str,
    program: Result<Program, QueryError>,
) -> Vec<Value> {
    let program = program.unwrap_or_else(|error| panic!("{text}: {error}"));
    let reads = fixture.reads().unwrap();
    let reader = reads.reader().unwrap();
    presented(&reader, text, &program)
}

fn presented(
    reader: &polylogue_store::read::Reader<'_>,
    text: &str,
    program: &Program,
) -> Vec<Value> {
    let mut rows = reader
        .query_rows(program)
        .unwrap_or_else(|error| panic!("{text}: {error}"));
    for row in &mut rows {
        polylogue_store::query::execute::present(program, row).unwrap();
    }
    rows
}

#[test]
fn aliases_keep_row_identity_and_order_slots() {
    let fixture = fixture();
    assert_eq!(
        rows(
            &fixture,
            "sessions | sort by id desc | limit 2 | fields id as _pk, input_tokens as _id, repo as _o0 | where _id < 4 | fields _pk, _id, _o0"
        ),
        [json!({"_pk":"claude-code:b", "_id":3, "_o0":"east"})]
    );
}

#[test]
fn nested_membership_keeps_positional_bindings_and_empty_output_declarations() {
    use query_language::catalog::FieldKind;

    let fixture = fixture();
    let reads = fixture.reads().unwrap();
    let reader = reads.reader().unwrap();
    let options = Options {
        page_size: Some(1),
        ..opts()
    };
    let query = |conditions| {
        format!(
            "sessions where repo:east AND id in (sessions where {conditions} | group by id) \
             | fields input_tokens as _pk, id as session_ref | sort by _pk"
        )
    };
    let run = |text: &str| {
        let plan = polylogue_query::compile(text, &options).unwrap();
        let program = lower(&plan, &options).unwrap();
        let mut page = reader.query_page(&program, None).unwrap();
        if page.more {
            let first = &page.rows[0];
            let after: Vec<_> = program
                .order
                .iter()
                .map(|key| first[&key.column].clone())
                .collect();
            let next = reader.query_page(&program, Some(&after)).unwrap();
            assert!(!next.more);
            page.rows.extend(next.rows);
        }
        for row in &mut page.rows {
            polylogue_store::query::execute::present(&program, row).unwrap();
        }
        (plan.query_id(), program.output_schema().clone(), page.rows)
    };

    let (original, schema, rows) = run(&query("repo:east AND input_tokens > 0"));
    let (reordered, reordered_schema, reordered_rows) =
        run(&query("input_tokens > 0 AND repo:east"));
    assert_eq!(original, reordered);
    assert_eq!(schema, reordered_schema);
    assert_eq!(
        rows,
        [
            json!({"_pk":1,"session_ref":"claude-code:a"}),
            json!({"_pk":3,"session_ref":"claude-code:b"})
        ]
    );
    assert_eq!(rows, reordered_rows);
    assert_eq!(
        schema
            .fields
            .iter()
            .map(|field| field.name.as_str())
            .collect::<Vec<_>>(),
        ["_pk", "session_ref"]
    );
    assert_eq!(schema.fields[1].kind, FieldKind::Reference);
    assert_eq!(schema.fields[1].unit.as_deref(), Some("sessions"));

    let (_, empty_schema, empty) = run(&query("repo:west AND input_tokens > 0"));
    assert!(empty.is_empty());
    assert_eq!(empty_schema, schema);
}

#[test]
fn groups_aggregate_original_rows_after_field_selection() {
    let fixture = fixture();
    assert_eq!(
        rows(
            &fixture,
            "sessions | fields repo as region, input_tokens as n | group by region | agg sum(n) as total | where count > 1"
        ),
        [json!({"region":"east", "count":2, "total":4, "unknown_n":0, "partial_n":0})]
    );
}

#[test]
fn aggregate_outputs_reject_collisions_and_keep_shared_evidence_once() {
    for (query, column) in [
        (
            "sessions | group by origin | agg count() as origin",
            "origin",
        ),
        (
            "sessions | fields input_tokens as m, input_tokens as n | agg sum(m) as unknown_n, count(n)",
            "unknown_n",
        ),
        (
            "sessions | fields input_tokens as m, input_tokens as n | agg count(n), sum(m) as unknown_n",
            "unknown_n",
        ),
        (
            "sessions | fields input_tokens as n | agg sum(n) as unknown_n",
            "unknown_n",
        ),
    ] {
        let Err(error) = compile(query, &opts()) else {
            panic!("duplicate {column} accepted: {query}");
        };
        assert!(matches!(error, QueryError::Invalid { .. }), "{error}");
        assert!(error.to_string().contains(column), "{error}");
    }
    let query = "sessions | fields input_tokens as n | agg sum(n), count(n)";
    let plan = compile(query, &opts()).unwrap();
    assert_eq!(
        plan.columns
            .iter()
            .filter(|column| column.name == "unknown_n")
            .count(),
        1
    );
    assert_eq!(
        rows(&fixture(), query),
        vec![json!({"sum_n":9,"count_n":3,"unknown_n":0,"partial_n":0})]
    );
}

#[test]
fn session_model_groups_count_each_recorded_membership_once() {
    let fixture = written(
        [
            ("a", &["alpha", "beta", "beta"][..]),
            ("b", &["alpha"][..]),
            ("c", &[][..]),
        ]
        .into_iter()
        .map(|(id, models)| {
            let session = format!("claude-code:{id}");
            let mut messages = vec![plain(
                &session,
                &format!("claude-code:{id}-prompt"),
                Role::User,
                1000,
            )];
            for (i, model) in models.iter().enumerate() {
                let mut response = plain(
                    &session,
                    &format!("claude-code:{id}-{i}"),
                    Role::Assistant,
                    2000 + i as i64,
                );
                response.model = Some((*model).into());
                messages.push(response);
            }
            (session_of(&session), messages)
        })
        .collect(),
    );
    assert_eq!(
        rows(&fixture, "sessions | group by model | count"),
        [
            json!({"model":"alpha", "count":2}),
            json!({"model":null, "count":1}),
            json!({"model":"beta", "count":1}),
        ]
    );
    assert_eq!(
        rows(
            &fixture,
            "sessions where model:beta | group by model as used, model as again | count"
        ),
        [
            json!({"used":"alpha", "again":"alpha", "count":1}),
            json!({"used":"beta", "again":"beta", "count":1}),
        ]
    );
    assert_eq!(
        rows(
            &fixture,
            "sessions | sort by id | group by model | first 1 | fields id"
        ),
        [json!({"id":"claude-code:a"}), json!({"id":"claude-code:c"})]
    );
    assert_eq!(
        rows(&fixture, "sessions | group by repo | count"),
        [json!({"repo":null, "count":3})]
    );
}

#[test]
fn grouped_counts_skip_unmarked_message_pages() {
    let mut sessions = repo_sessions();
    let (session, messages) = &mut sessions[0];
    let session_id = session.id.to_string();
    // Each call adds a message page, but no session or group.
    messages.extend((0..128).map(|i| {
        let id = format!("claude-code:call-{i}");
        let mut message = message_in(
            &session_id,
            &id,
            Role::Assistant,
            2000 + i,
            vec![shell_block(&id, "date")],
        );
        message.production.phase = Some("x".repeat(2048));
        message
    }));
    let fixture = written(sessions);
    for (query, expected) in [
        (
            "sessions | group by repo | count",
            vec![
                json!({"repo":"east", "count":2}),
                json!({"repo":"west", "count":1}),
            ],
        ),
        (
            "tool_calls | group by tool | count",
            vec![json!({"tool":"Bash","count":128})],
        ),
    ] {
        // Start each query with a fresh page cache.
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        let program = c(query);
        reader.take_page_reads().unwrap();
        let answer = presented(&reader, query, &program);
        let pages = reader.take_page_reads().unwrap();
        assert_eq!(answer, expected, "{query}");
        assert!(
            pages < 64,
            "{query}: read {pages} pages for 128 unmarked calls"
        );
        // A scan of the padded messages must still miss at least half the pages.
        let scan = reader
            .query(
                "SELECT count(*) AS n FROM message WHERE length(attrs_json) >= 2048",
                &[],
            )
            .unwrap();
        assert_eq!(scan[0]["n"], 128);
        let remaining = reader.take_page_reads().unwrap();
        assert!(
            remaining >= 64,
            "{query}: only {remaining} more pages to scan"
        );
    }
}

#[test]
fn call_counts_keep_visible_messages_unnamed_tools_and_script_children() {
    use polylogue_model::ToolAction;
    use polylogue_store::fixture::writer::event;

    let mut fixture = WriterArchive::new();
    let branch = "claude-code:branch";
    let script = "claude-code:script";
    let hidden = "claude-code:hidden";
    let call = |session, id, blocks| message_in(session, id, Role::Assistant, 1000, blocks);
    let mut wrapper = shell_block("wrapper", "run");
    let mut child = shell_block("child", "echo ok");
    let mut unnamed = shell_block("unnamed", "echo more");
    if let Block::ToolCall { action, .. } = &mut wrapper {
        *action = ToolAction::Code;
    }
    if let Block::ToolCall { run_by_script, .. } = &mut child {
        *run_by_script = true;
    }
    if let Block::ToolCall { tool, .. } = &mut unnamed {
        *tool = None;
    }
    fixture.write_sessions_with_events([
        (
            session_of(branch),
            vec![
                call(branch, "claude-code:on", vec![shell_block("on", "date")]),
                call(
                    branch,
                    "claude-code:off",
                    vec![shell_block("a", "ls"), shell_block("b", "pwd")],
                ),
            ],
            vec![event(branch, "active_leaf", 2000, Some("claude-code:on"))],
        ),
        // As Codex records a code cell: the cell's call, each command it
        // ran as its own message, then the cell's result.
        (
            session_of(script),
            vec![
                call(script, "claude-code:run", vec![wrapper, unnamed]),
                call(script, "claude-code:ran", vec![child]),
                message_in(
                    script,
                    "claude-code:run-result",
                    Role::User,
                    1000,
                    vec![result_block(
                        "wrapper",
                        polylogue_model::ToolOutcome::Ok,
                        "done",
                    )],
                ),
            ],
            vec![],
        ),
        (
            session_of(hidden),
            vec![call(
                hidden,
                "claude-code:secret",
                vec![shell_block("private", "date")],
            )],
            vec![],
        ),
    ]);
    fixture.note("hidden", None, None, "session:claude-code:hidden");
    let shown = [
        json!({"tool":"Bash", "count":2}),
        json!({"tool":null, "count":1}),
    ];
    for query in [
        "tool_calls | group by tool | count",
        "tool_calls | sort by at desc | fields tool | group by tool | agg count()",
        "tool_calls where tool:* | group by tool | count",
    ] {
        assert_eq!(rows(&fixture, query), shown, "{query}");
    }
    assert_eq!(rows(&fixture, "tool_calls | count"), [json!({"count":3})]);
    assert_eq!(
        rows(&fixture, "tool_calls where action:* | count"),
        [json!({"count":4})]
    );
    assert_eq!(
        rows(&fixture, "tool_calls where hidden:* | count"),
        [json!({"count":4})]
    );
    assert_eq!(
        rows(&fixture, "tool_calls | limit 1 | count"),
        [json!({"count":1})]
    );

    // The writer publishes a changed duplicate mark and the pending
    // session together. The old summary must not hide the change.
    fixture.writer.stop();
    let writer = polylogue_store::archive::open_write(&fixture.archive.index_db(), 64).unwrap();
    writer
        .execute_batch(
            "BEGIN;
             UPDATE message SET duplicate_of='claude-code:run' WHERE id='claude-code:on';
             INSERT INTO summary_pending(session_pk, from_order)
             SELECT session_pk, session_order FROM message WHERE id='claude-code:on';
             COMMIT;",
        )
        .unwrap();
    assert_eq!(rows(&fixture, "tool_calls | count"), [json!({"count":2})]);
}

/// A count of failed calls narrowed by session conditions reads the tool
/// and outcome counts for current sessions and the calls of pending ones, in
/// every spelling, and answers what the calls themselves answer.
#[test]
fn counts_of_failed_calls_agree_with_their_calls_in_every_spelling() {
    use polylogue_model::{Block, ToolOutcome};

    let mut fixture = WriterArchive::new();
    for (id, repo, tool, failures) in [
        ("named", "east", Some("Shell"), 2),
        ("unnamed", "east", None, 1),
        ("west", "west", Some("Read"), 1),
        ("hidden", "west", Some("Shell"), 1),
    ] {
        let session = format!("claude-code:{id}");
        let mut messages = vec![];
        for n in 0..failures {
            let call_id = format!("call-{n}");
            let mut call = shell_block(&call_id, "exit 1");
            if let Block::ToolCall { tool: name, .. } = &mut call {
                *name = tool.map(str::to_owned);
            }
            messages.push(message_in(
                &session,
                &format!("{session}-call-{n}"),
                Role::Assistant,
                10 * n + 1,
                vec![call],
            ));
            messages.push(message_in(
                &session,
                &format!("{session}-result-{n}"),
                Role::User,
                10 * n + 2,
                vec![result_block(
                    &call_id,
                    ToolOutcome::Error { reason: None },
                    "failure",
                )],
            ));
        }
        // Every question includes this session. Its successful calls add
        // no failures, but a pending session must inspect them all.
        if id == "named" {
            messages.extend(shell_turn(&session, "claude-code:success", &["true"; 512]));
        }
        let placed = Session {
            cwd: vec![format!("/checkouts/{repo}")],
            ..session_of(&session)
        };
        fixture.write_session(placed, messages);
    }
    fixture.note("hidden", None, None, "session:claude-code:hidden");
    // Each count in two spellings the summary answers, and the same count
    // with a condition no summary holds, which reads the calls.
    let questions = [
        (
            "tool_calls where outcome:error | group by tool | count",
            "tool_calls | where outcome:error | group by tool | agg count()",
        ),
        (
            "tool_calls where outcome:error session.repo:east | group by tool | count",
            "tool_calls where session.repo:east outcome:error | group by tool | agg count()",
        ),
        (
            "tool_calls where outcome:error | group by tool, session.repo | agg count() as n",
            "tool_calls where (outcome:error) | group by tool, session.repo | agg count() as n",
        ),
        (
            "tool_calls where outcome:error hidden:* | group by session.repo | count",
            "tool_calls where hidden:* outcome:error | group by session.repo | count",
        ),
        (
            "tool_calls where outcome:error NOT session.repo:west | count",
            "tool_calls where NOT session.repo:west outcome:error | agg count()",
        ),
        // Stages that keep every row and name fields as themselves do not
        // change what is counted.
        (
            "tool_calls where outcome:error | fields tool | group by tool | count",
            "tool_calls where outcome:error | sort by at | group by tool | count",
        ),
        (
            "tool_calls where outcome:error | sort by at desc | fields tool, at | count",
            "tool_calls where outcome:error | fields tool | sort by tool | agg count()",
        ),
    ];
    let calls = |text: &str| {
        text.replacen(
            "outcome:error",
            "outcome:error (outcome:error OR outcome:ok)",
            1,
        )
    };
    let mut with_fields = opts();
    with_fields.fields = vec!["tool".into(), "session.title".into()];
    let normal = opts();
    let spellings = questions
        .iter()
        .flat_map(|(a, b)| [(*a, &normal), (*b, &normal)])
        .chain([(questions[0].0, &with_fields)]);
    let measured = |fixture: &WriterArchive, text: &str, options: &Options| {
        let limit = polylogue_store::read::limit::ReadLimit::without_deadline(Default::default())
            .with_statement_costs();
        let pool = fixture.reads().unwrap();
        let program = compile(text, options).unwrap();
        limit.scope(|| {
            let reader = pool.reader().unwrap();
            let start = limit.statement_steps();
            let answer = presented(&reader, text, &program);
            (answer, limit.statement_steps() - start)
        })
    };
    let mut expected = vec![];
    for (text, options) in spellings {
        let answer = rows(&fixture, &calls(text));
        assert!(!answer.is_empty(), "{text}");
        let (actual, steps) = measured(&fixture, text, options);
        assert_eq!(actual, answer, "{text}");
        expected.push((text, options, answer, steps));
    }
    // A name a skipped stage dropped, or one that does not exist, is
    // refused on both paths: binding refuses it before either is lowered.
    for text in [
        "tool_calls where outcome:error | fields tool | group by repo | count",
        "tool_calls where outcome:error | sort by nonexistent | group by tool | count",
    ] {
        assert!(compile(text, &opts()).is_err(), "{text}");
        assert!(compile(&calls(text), &opts()).is_err(), "{text}");
    }
    // `child.` reads the sessions a call spawned, not the call's session:
    // the calls answer it.
    for text in [
        "tool_calls where outcome:error child.kind:subagent | group by tool | count",
        "tool_calls where outcome:error child.kind:subagent | count",
    ] {
        assert_eq!(rows(&fixture, text), rows(&fixture, &calls(text)), "{text}");
    }
    assert_eq!(
        expected[0].2,
        [
            json!({"tool":"Shell", "count":2}),
            json!({"tool":null, "count":1}),
            json!({"tool":"Read", "count":1})
        ]
    );
    // A pending session's stored counts are not read: its calls are.
    fixture.writer.stop();
    let writer = polylogue_store::archive::open_write(&fixture.archive.index_db(), 64).unwrap();
    writer
        .execute_batch(
            "INSERT INTO summary_pending(session_pk, from_order)
         SELECT pk, X'' FROM session WHERE id='claude-code:named';
         UPDATE session SET tool_counts='[[\"Shell\",\"error\",100]]' WHERE id='claude-code:named';",
        )
        .unwrap();
    for &(text, options, ref answer, ready) in &expected {
        let (actual, pending) = measured(&fixture, text, options);
        assert_eq!(&actual, answer, "{text}");
        assert!(
            ready > 0 && ready * 2 < pending,
            "{text}: {ready} steps with current counts, {pending} with 512 extra calls to inspect"
        );
    }
    // A settled session with an obsolete counts stamp also reads its calls.
    writer
        .execute_batch(
            "DELETE FROM summary_pending;
             UPDATE summary_state SET version='0' WHERE name='tool_counts'
             AND session_pk=(SELECT pk FROM session WHERE id='claude-code:named');",
        )
        .unwrap();
    for &(text, options, ref answer, _) in &expected {
        assert_eq!(
            &rows_with(&fixture, text, compile(text, options)),
            answer,
            "{text}"
        );
    }
}

#[test]
fn failed_call_counts_follow_late_script_evidence_and_results() {
    use polylogue_model::{MessageId, ToolAction, ToolOutcome};
    use polylogue_store::fixture::writer::event;

    let id = "claude-code:late";
    let make_message = |name: &str, role, at, parent: Option<&str>, blocks| {
        let mut message = message_in(id, name, role, at, blocks);
        message.parent = parent.map(|id| MessageId::parse(id).unwrap());
        message
    };
    let call = |id, name: Option<&str>, kind, script| {
        let mut call = shell_block(id, "exit 1");
        let Block::ToolCall {
            tool,
            action,
            run_by_script,
            ..
        } = &mut call
        else {
            unreachable!()
        };
        *tool = name.map(str::to_owned);
        *action = kind;
        *run_by_script = script;
        call
    };
    let failed = |id| result_block(id, ToolOutcome::Error { reason: None }, "failed");
    let before = vec![
        make_message(
            "claude-code:calling",
            Role::Assistant,
            1,
            None,
            vec![
                call("bash", Some("Bash"), ToolAction::Shell, false),
                call("code", Some("Bash"), ToolAction::Code, false),
                call("edit", Some("Edit"), ToolAction::Other, false),
                call("unnamed", None, ToolAction::Other, false),
                call("delayed", Some("Read"), ToolAction::Other, false),
            ],
        ),
        make_message(
            "claude-code:results",
            Role::User,
            2,
            Some("claude-code:calling"),
            ["bash", "code", "edit", "unnamed"].map(failed).to_vec(),
        ),
    ];
    let off_path = make_message(
        "claude-code:script",
        Role::Assistant,
        3,
        Some("claude-code:calling"),
        vec![call("script", Some("Bash"), ToolAction::Shell, true)],
    );
    let result = make_message(
        "claude-code:delayed-result",
        Role::User,
        4,
        Some("claude-code:results"),
        vec![failed("delayed")],
    );
    let active = |time, leaf| event(id, "active_leaf", time, Some(leaf));
    let assert_groups = |fixture: &WriterArchive, expected: Value| {
        for query in [
            "tool_calls where outcome:error | group by tool | count",
            "tool_calls where outcome:error | group by tool | agg count()",
        ] {
            let actual = rows(fixture, query);
            assert_eq!(actual.len(), expected.as_array().unwrap().len(), "{query}");
            for group in expected.as_array().unwrap() {
                assert!(actual.contains(group), "{query}: {actual:?}");
            }
        }
    };
    let projected = |fixture: &WriterArchive| {
        let row = &fixture.rows("SELECT error_count, tool_counts FROM session")[0];
        let counts: Value = serde_json::from_str(row["tool_counts"].as_str().unwrap()).unwrap();
        (row["error_count"].as_u64().unwrap(), counts)
    };
    let mut fixture = WriterArchive::new();
    fixture.events = vec![active(2, "claude-code:results")];
    fixture.write("late", before.clone());
    assert_groups(
        &fixture,
        json!([{"tool":"Bash","count":2}, {"tool":"Edit","count":1}, {"tool":null,"count":1}]),
    );
    let outstanding = (
        4,
        json!([
            [null, "error", 1],
            ["Bash", "error", 2],
            ["Edit", "error", 1],
            ["Read", "unknown", 1]
        ]),
    );
    assert_eq!(projected(&fixture), outstanding);
    fixture.write("late", vec![off_path.clone()]);
    assert_eq!(
        fixture.rows("SELECT on_active_path FROM message WHERE id='claude-code:script'"),
        [json!({"on_active_path":0})]
    );
    // The scripted command came after the script's result and is off the
    // active path: it is no counted command of that script, so the
    // script's failure still counts.
    assert_groups(
        &fixture,
        json!([{"tool":"Bash","count":2}, {"tool":"Edit","count":1}, {"tool":null,"count":1}]),
    );
    assert_eq!(projected(&fixture), outstanding);
    assert_eq!(
        rows(&fixture, "tool_calls where outcome:error | limit 2 | count"),
        [json!({"count":2})]
    );

    fixture.restart();
    fixture.events = vec![active(4, "claude-code:delayed-result")];
    fixture.write("late", vec![result.clone()]);
    let expected = json!([{"tool":"Bash","count":2},{"tool":"Edit","count":1},{"tool":"Read","count":1},{"tool":null,"count":1}]);
    assert_groups(&fixture, expected.clone());
    assert_eq!(
        projected(&fixture),
        (
            5,
            json!([
                [null, "error", 1],
                ["Bash", "error", 2],
                ["Edit", "error", 1],
                ["Read", "error", 1]
            ])
        )
    );
    let mut fresh = WriterArchive::new();
    fresh.events = vec![
        active(2, "claude-code:results"),
        active(4, "claude-code:delayed-result"),
    ];
    fresh.write(
        "late",
        before.into_iter().chain([off_path, result]).collect(),
    );
    assert_groups(&fresh, expected);
    assert_eq!(projected(&fresh), projected(&fixture));
}

#[test]
fn key_join_preserves_pair_multiplicity_and_projected_aliases() {
    let fixture = fixture();
    let answer = rows(
        &fixture,
        "sessions | fields id as left_id, repo as region | join (sessions | fields id as right_id, repo as region) on region = region | fields left_id, match.right_id as right_id | sort by left_id, right_id",
    );
    assert_eq!(
        answer,
        [
            json!({"left_id":"claude-code:a", "right_id":"claude-code:a"}),
            json!({"left_id":"claude-code:a", "right_id":"claude-code:b"}),
            json!({"left_id":"claude-code:b", "right_id":"claude-code:a"}),
            json!({"left_id":"claude-code:b", "right_id":"claude-code:b"}),
            json!({"left_id":"claude-code:c", "right_id":"claude-code:c"}),
        ]
    );
}

#[test]
fn step_order_counts_every_call_before_filtering_and_ignores_message_sequence_gaps() {
    // Prompts between the two calling messages leave a gap in message
    // positions that holds no call.
    let session = "claude-code:steps";
    let mut messages = shell_turn(session, "claude-code:first", &["first", "middle"]);
    messages.extend((0..3).map(|n| prompt_in(session, &format!("claude-code:gap-{n}"), 1_001)));
    messages.extend(shell_turn(session, "claude-code:last", &["last"]));
    let fixture = written(vec![(session_of(session), messages)]);
    assert_eq!(
        rows(
            &fixture,
            "sessions where exists tool_calls(command:last) | matches | fields step.command as command, step.position as ordinal"
        ),
        [json!({"command":"last", "ordinal":3})]
    );
    assert!(rows(&fixture, "tool_calls where command = first AND before(tool_calls where command = last) within 1 step").is_empty());
    assert_eq!(
        rows(
            &fixture,
            "tool_calls where command = first AND before(tool_calls where command = last) within 2 steps | fields command, match.distance"
        ),
        [json!({"command":"first", "match.distance":2})]
    );
    assert_eq!(
        rows(
            &fixture,
            "tool_calls where command = first AND before(tool_calls where command = middle) within 1 step | fields command, match.distance"
        ),
        [json!({"command":"first", "match.distance":1})]
    );
}

#[test]
fn distinct_uses_row_identity_after_field_selection() {
    let fixture = fixture();
    assert_eq!(
        rows(&fixture, "sessions | sort by id | fields repo | distinct"),
        [
            json!({"repo":"east"}),
            json!({"repo":"east"}),
            json!({"repo":"west"})
        ]
    );
}

#[test]
fn diff_aligns_logical_values_when_the_two_queries_use_different_sql_slots() {
    let fixture = fixture();
    let answer = rows(
        &fixture,
        "sessions | sort by id | limit 2 | fields id as label, input_tokens as n | diff (sessions | sort by id | offset 1 | fields input_tokens as n, id as label) | fields label, n, change, old_rank, new_rank",
    );
    assert_eq!(
        answer,
        [
            json!({"label":"claude-code:a", "n":1, "change":"joined", "old_rank":null, "new_rank":1}),
            json!({"label":"claude-code:b", "n":3, "change":"moved", "old_rank":1, "new_rank":2}),
            json!({"label":"claude-code:c", "n":5, "change":"left", "old_rank":2, "new_rank":null}),
        ]
    );
}

#[test]
fn historical_read_positions_refuse_without_substituting_current_membership() {
    for text in [
        "sessions | as of seq 42",
        "sessions | fields id | as of 2026-10-02",
        "sessions | group by repo | as of seq 42",
    ] {
        let error = compile(text, &opts()).unwrap_err();
        assert_eq!(
            error.kind(),
            polylogue_model::Code::NotYetAvailable,
            "{text}: {error}"
        );
        assert!(error.to_string().contains("seen_by:"), "{error}");
    }
}

#[test]
fn selections_accept_the_full_unsigned_count_domain() {
    let fixture = fixture();
    assert_eq!(
        rows(
            &fixture,
            "sessions | limit 18446744073709551615 | fields id | sort by id"
        )
        .len(),
        3
    );
    assert!(rows(&fixture, "sessions | offset 18446744073709551615").is_empty());
}

#[test]
fn explicit_pick_keeps_the_outer_row_and_its_order() {
    let session = "claude-code:outer";
    let mut messages = vec![];
    for (id, role, at) in [
        ("claude-code:early", Role::User, 1000),
        ("claude-code:late", Role::User, 9000),
        ("claude-code:outer-message", Role::Assistant, 10000),
    ] {
        let mut message = plain(session, id, role, at);
        if id == "claude-code:early" {
            // 250 nano-USD an input token: one dollar.
            message.model = Some("claude-3-haiku-20240307".into());
            message.usage = polylogue_model::Usage {
                input: Some(4_000_000),
                output: Some(0),
                ..Default::default()
            };
        }
        messages.push(message);
    }
    let fixture = written(vec![(session_of(session), messages)]);
    assert_eq!(
        rows(
            &fixture,
            "sessions where id = claude-code:outer AND after(messages where role:user) within 20s | fields id, match.id, match.distance"
        ),
        [json!({"id":"claude-code:outer", "match.id":"claude-code:late", "match.distance":-1.0})]
    );
    assert_eq!(
        rows(
            &fixture,
            "sessions where id = claude-code:outer AND after(messages where role:user) within 20s pick first by at | fields id, match.id, match.distance"
        ),
        [json!({"id":"claude-code:outer", "match.id":"claude-code:early", "match.distance":-9.0})]
    );
    assert_eq!(
        rows(
            &fixture,
            "sessions where id = claude-code:outer AND after(messages where role:user) within 20s pick first by abs(match.distance) desc | fields match.id, abs(match.distance) as elapsed | where elapsed > 5s"
        ),
        [json!({"match.id":"claude-code:early", "elapsed":9.0})]
    );
    for direction in ["asc", "desc"] {
        assert_eq!(
            rows(
                &fixture,
                &format!(
                    "sessions where id = claude-code:outer AND after(messages where role:user) within 20s pick first by cost {direction} | fields match.id"
                )
            ),
            [json!({"match.id":"claude-code:early"})]
        );
    }
    assert_eq!(
        rows(
            &fixture,
            "sessions where id = claude-code:outer AND after(messages where role:user | fields at as moment) within 20s pick first by match.id desc | where match.moment = 1970-01-01T00:00:09Z | fields id"
        ),
        [json!({"id":"claude-code:outer"})]
    );
}

#[test]
fn explicit_absolute_distance_choice_orders_by_exact_nanoseconds() {
    use polylogue_model::{Precision, TimeQuality, Timestamp};
    let session = "claude-code:precise";
    let mut messages = vec![];
    for (id, role, at) in [
        ("claude-code:outer", Role::Assistant, "1970-01-01T00:00:00Z"),
        (
            "claude-code:z-near",
            Role::User,
            "9999-12-30T00:00:00.000000001Z",
        ),
        (
            "claude-code:a-far",
            Role::User,
            "9999-12-30T00:00:00.000000002Z",
        ),
    ] {
        let mut message = plain(session, id, role, 0);
        message.at = Some(Timestamp::parse_rfc3339(at).unwrap());
        message.at_quality = TimeQuality::Intrinsic;
        message.at_precision = Some(Precision::Instant);
        message.at_until = None;
        messages.push(message);
    }
    let fixture = written(vec![(session_of(session), messages)]);
    assert_eq!(
        rows(
            &fixture,
            "messages where id = claude-code:outer AND before(messages where role:user) within 3000000d pick first by abs(match.distance) | fields match.id"
        ),
        [json!({"match.id":"claude-code:z-near"})]
    );
}

#[test]
fn filters_read_a_grouped_join_column_from_its_materialized_slot() {
    let fixture = fixture();
    assert_eq!(
        rows(
            &fixture,
            "sessions | join (sessions | group by repo) on repo = repo | where match.count > 1 | fields id | sort by id"
        ),
        [json!({"id":"claude-code:a"}), json!({"id":"claude-code:b"})]
    );
}

#[test]
fn order_conditions_read_the_matching_input_row() {
    let session = "claude-code:outer";
    let messages = [
        ("claude-code:prior", Role::User, 9000),
        ("claude-code:a", Role::User, 8000),
        ("claude-code:b", Role::User, 7000),
        ("claude-code:outer-message", Role::Assistant, 10000),
    ]
    .into_iter()
    .map(|(id, role, at)| plain(session, id, role, at))
    .collect();
    let fixture = written(vec![(session_of(session), messages)]);
    let initial = "sessions where id = claude-code:outer AND after(messages where id = claude-code:prior) within 20s";
    let a = "after(messages where id = claude-code:a) within 20s";
    let b = "after(messages where id = claude-code:b) within 20s";
    let absent = "after(messages where id = claude-code:missing) within 20s";
    let selected = |condition: &str| {
        rows(
            &fixture,
            &format!("{initial} | where {condition} | fields id, match.id"),
        )
    };
    let prior = [json!({"id":"claude-code:outer", "match.id":"claude-code:prior"})];
    for condition in [
        format!("{a} AND {b}"),
        format!("{b} AND {a}"),
        format!("{a} OR {b}"),
        format!("{b} OR {a}"),
        format!("NOT {absent}"),
    ] {
        assert_eq!(selected(&condition), prior, "{condition}");
    }
    let next = [json!({"id":"claude-code:outer", "match.id":"claude-code:a"})];
    for condition in [
        format!("{a} AND match.id = claude-code:prior"),
        format!("match.id = claude-code:prior AND {a}"),
        format!("{a} AND ({b} OR NOT {absent})"),
    ] {
        assert_eq!(selected(&condition), next, "{condition}");
    }
    assert!(selected(&format!("{a} AND match.id = claude-code:a")).is_empty());
}

#[test]
fn projected_natural_matches_follow_the_bound_field_kind_and_unicode_case_rules() {
    let fixture = written(
        [
            ("claude-code:École-A", "/work/src"),
            ("claude-code:ecole-B", "/work2/src"),
            ("claude-code:third", "/work"),
        ]
        .into_iter()
        .map(|(id, cwd)| {
            let call = message_in(
                id,
                &format!("{id}-message"),
                Role::Assistant,
                1_000,
                vec![shell_block(&format!("{id}-call"), "cat")],
            );
            let placed = Session {
                cwd: vec![cwd.into()],
                ..session_of(id)
            };
            (placed, vec![call])
        })
        .collect(),
    );
    assert_eq!(
        rows(
            &fixture,
            "sessions | fields text(id) as label | where label:éCOLE"
        ),
        [json!({"label":"claude-code:École-A"})]
    );
    assert_eq!(
        rows(
            &fixture,
            "sessions | fields text(id) as label | where label:ecole"
        ),
        [json!({"label":"claude-code:ecole-B"})]
    );
    assert!(
        rows(
            &fixture,
            r#"sessions | fields id as refid | where refid:"claude-code:école-A""#
        )
        .is_empty()
    );
    assert_eq!(
        rows(
            &fixture,
            r#"sessions | fields id as refid | where refid:"claude-code:École-A""#
        ),
        [json!({"refid":"claude-code:École-A"})]
    );
    assert!(
        rows(
            &fixture,
            "tool_calls | fields tool as exact | where exact:bash"
        )
        .is_empty()
    );
    assert_eq!(
        rows(
            &fixture,
            "tool_calls | fields tool as exact | where exact:Bash"
        )
        .len(),
        3
    );
    assert_eq!(
        rows(
            &fixture,
            "tool_calls | fields text(tool) as plain | where plain:ASH"
        )
        .len(),
        3
    );
    assert_eq!(
        rows(
            &fixture,
            "sessions | fields text(id) as outer_id | join (sessions | fields text(id) as label | where label:éCOLE) on outer_id = label | fields outer_id, match.label"
        ),
        [json!({"outer_id":"claude-code:École-A", "match.label":"claude-code:École-A"})]
    );
    let paths = [json!({"p":"/work"}), json!({"p":"/work/src"})];
    assert_eq!(
        rows(
            &fixture,
            "sessions | fields cwd as p | where p ^ /work | sort by p"
        ),
        paths
    );
    assert_eq!(
        rows(
            &fixture,
            "sessions | fields cwd as p | where p:/work | sort by p"
        ),
        paths
    );
    assert_eq!(
        rows(
            &fixture,
            "sessions | fields text(cwd) as p | where p ^ /work"
        )
        .len(),
        3
    );
}

#[test]
fn direct_and_projected_cwd_prefixes_match_path_components() {
    let fixture = written(
        [
            ("case", vec!["/Work/src"]),
            ("child", vec!["/work/src"]),
            ("moved", vec!["/work/old", "/work2/new"]),
            ("root", vec!["/work"]),
            ("sibling", vec!["/work2/src"]),
            ("unknown", vec![]),
        ]
        .into_iter()
        .map(|(name, directories)| {
            let id = format!("claude-code:{name}");
            let session = Session {
                cwd: directories.into_iter().map(str::to_owned).collect(),
                ..session_of(&id)
            };
            let message = plain(&id, &format!("{id}-message"), Role::User, 1_000);
            (session, vec![message])
        })
        .collect(),
    );
    let direct = "sessions where cwd ^ /work";
    let projected = "sessions | fields id, cwd as p | where p ^ /work";
    for (query, expected) in [
        (direct, &["child", "root"][..]),
        (projected, &["child", "root"]),
        ("messages | sessions where cwd ^ /work", &["child", "root"]),
        ("sessions where cwd ^ /work/", &["child", "root"]),
        (
            "sessions where NOT cwd ^ /work",
            &["case", "moved", "sibling"],
        ),
        (
            "sessions | fields id, cwd as p | where NOT p ^ /work",
            &["case", "moved", "sibling"],
        ),
        (
            "sessions where text(cwd) ^ /work",
            &["child", "moved", "root", "sibling"],
        ),
        (
            "sessions | fields id, text(cwd) as p | where p ^ /work",
            &["child", "moved", "root", "sibling"],
        ),
        ("sessions where cwd:/work", &["child", "moved", "root"]),
    ] {
        let expected: Vec<_> = expected
            .iter()
            .map(|name| json!({"id": format!("claude-code:{name}")}))
            .collect();
        assert_eq!(
            rows(&fixture, &format!("{query} | fields id | sort by id")),
            expected,
            "{query}"
        );
    }

    use polylogue_store::{StoreError, read::VisitFrom};
    use std::ops::ControlFlow;

    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    for query in [direct, projected] {
        let prepared = reader
            .prepare_query_selection(&format!("{query} | fields id | sort by id"), &opts())
            .unwrap();
        let mut first_position = None;
        let mut targets = Vec::new();
        reader
            .visit_selection::<StoreError>(&prepared, VisitFrom::First, |row| {
                targets.push(row.target.unwrap().to_string());
                first_position = Some(row.position);
                Ok(ControlFlow::Break(()))
            })
            .unwrap();
        assert_eq!(targets, ["session:claude-code:child"], "{query}");
        reader
            .visit_selection::<StoreError>(
                &prepared,
                VisitFrom::After(first_position.as_ref().unwrap()),
                |row| {
                    targets.push(row.target.unwrap().to_string());
                    Ok(ControlFlow::Continue(()))
                },
            )
            .unwrap();
        assert_eq!(
            targets,
            ["session:claude-code:child", "session:claude-code:root"],
            "{query}"
        );
    }
}

#[test]
fn text_matches_read_the_input_alias_beside_order_row() {
    let session = "claude-code:outer";
    let messages = [
        ("claude-code:prior", Role::User, 9000),
        ("claude-code:next", Role::User, 8000),
        ("claude-code:outer-message", Role::Assistant, 10000),
    ]
    .into_iter()
    .map(|(id, role, at)| plain(session, id, role, at))
    .collect();
    let fixture = written(vec![(session_of(session), messages)]);
    let initial = "sessions where id = claude-code:outer AND after(messages where id = claude-code:prior) within 20s | fields id, text(match.id) as prior";
    let order = "after(messages where id = claude-code:next) within 20s";
    for predicate in [
        format!("{order} AND prior:PRIOR"),
        format!("prior:PRIOR AND {order}"),
    ] {
        assert_eq!(
            rows(
                &fixture,
                &format!("{initial} | where {predicate} | fields prior, match.id")
            ),
            [json!({"prior":"claude-code:prior", "match.id":"claude-code:next"})]
        );
    }
}

#[test]
fn grouped_references_keep_metadata_not_row_targets() {
    use polylogue_store::{StoreError, selection::RowIdentity};
    use std::ops::ControlFlow;
    let fixture = fixture();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    for text in ["sessions | group by id", "sessions | agg min(id)"] {
        let prepared = reader.prepare_query_selection(text, &opts()).unwrap();
        assert_eq!(
            prepared.program().columns[0].reference,
            Some(ColumnReference::Session)
        );
        let mut seen = 0;
        reader
            .visit_selection::<StoreError>(
                &prepared,
                polylogue_store::read::VisitFrom::First,
                |row| {
                    assert!(row.target.is_none(), "{text}");
                    assert!(
                        matches!(
                            row.identity,
                            Some(RowIdentity::Group { .. } | RowIdentity::Summary)
                        ),
                        "{text}"
                    );
                    seen += 1;
                    Ok(ControlFlow::Continue(()))
                },
            )
            .unwrap();
        assert!(seen > 0);
    }
}

#[test]
fn unit_aggregates_keep_child_rows_and_unknowns() {
    // A successful call records no exit code; failed calls record theirs.
    let session = "claude-code:aggregates";
    let mut messages = vec![];
    for (id, priced, exits) in [
        ("claude-code:one", true, vec![Some(2), None]),
        ("claude-code:two", false, vec![Some(1)]),
    ] {
        let calls: Vec<_> = (0..exits.len()).map(|n| format!("{id}-{n}")).collect();
        let mut call = plain(session, id, Role::Assistant, 1_000);
        call.blocks = calls.iter().map(|c| shell_block(c, "make")).collect();
        if priced {
            // 250 nano-USD an input token: two dollars.
            call.model = Some("claude-3-haiku-20240307".into());
            call.usage = polylogue_model::Usage {
                input: Some(8_000_000),
                output: Some(0),
                ..Default::default()
            };
        }
        let results = plain(session, &format!("{id}-results"), Role::User, 1_001);
        let results = Message {
            blocks: calls
                .iter()
                .zip(&exits)
                .map(|(c, exit)| {
                    let outcome = match exit {
                        None => ToolOutcome::Ok,
                        Some(code) => ToolOutcome::Error {
                            reason: Some(polylogue_model::ErrorReason::ExitCode(*code)),
                        },
                    };
                    result_block(c, outcome, "out")
                })
                .collect(),
            ..results
        };
        messages.extend([call, results]);
    }
    let fixture = written(vec![(session_of(session), messages)]);
    assert_eq!(
        rows(&fixture, "sessions | agg count(), sum(cost) as total"),
        [json!({"count":1, "total":2, "unknown_cost":0, "partial_cost":1, "unpriced_cost":1})]
    );
    for projection in ["", "| fields cost", "| fields cost as n | fields n as cost"] {
        assert_eq!(
            rows(&fixture, &format!("sessions {projection} | agg sum(cost)")),
            [json!({"sum_cost":2, "unknown_cost":0, "partial_cost":1, "unpriced_cost":1})]
        );
    }
    assert_eq!(
        rows(&fixture, "sessions | fields cost as n | agg avg(n)"),
        [json!({"avg_n":2, "unknown_n":0, "partial_n":1, "unpriced_n":1})]
    );
    assert_eq!(
        rows(&fixture, "sessions | fields 3usd as cost | agg sum(cost)"),
        [json!({"sum_cost":3, "unknown_cost":0})]
    );
    assert_eq!(
        rows(
            &fixture,
            "messages where role:assistant | agg count(), sum(cost) as total"
        ),
        [json!({"count":2, "total":2, "unknown_cost":1, "unpriced_cost":1})]
    );
    assert_eq!(
        rows(
            &fixture,
            "tool_calls | sort by exit_code desc | limit 2 | agg count(), sum(exit_code) as total"
        ),
        [json!({"count":2, "total":3, "unknown_exit_code":0})]
    );
    assert_eq!(
        rows(
            &fixture,
            "tool_calls | group by message | agg count(), sum(exit_code) as total | sort by message"
        ),
        [
            json!({"message":"claude-code:one", "count":2, "total":2, "unknown_exit_code":1}),
            json!({"message":"claude-code:two", "count":1, "total":1, "unknown_exit_code":0})
        ]
    );
}

#[test]
fn explanation_clauses_use_bound_syntax_instead_of_original_byte_spans() {
    let clauses = |text: &str| -> Vec<String> {
        let explanation =
            polylogue_store::query::explain::query(text, &opts().bindings(), &opts()).unwrap();
        let clauses = explanation.why.clauses.into_iter();
        clauses.map(|clause| clause.clause).collect()
    };
    let written = clauses(
        "messages where active:* (((active:false AND (active:false OR active:false)) AND active:false)) walrus",
    );
    assert!(written.iter().any(|clause| clause.contains("active")));
    assert!(written.iter().any(|clause| clause.contains("walrus")));
    let unicode = clauses("messages where model:\"Żółw\" AND active:false");
    assert!(unicode.iter().any(|clause| clause.contains("Żółw")));
}

#[test]
fn expression_lowering_does_not_slice_formatted_text_at_original_positions() {
    let text = format!(
        "sessions where {}repo:east{} | fields input_tokens",
        "(".repeat(24),
        ")".repeat(24)
    );
    let fixture = fixture();
    assert_eq!(
        rows(&fixture, &text),
        [json!({"input_tokens":3}), json!({"input_tokens":1})]
    );
}

#[test]
fn annotation_aggregates_keep_the_selected_rowid_scope() {
    let fixture = fixture();
    fixture.note("note", None, Some("one"), "session:claude-code:a");
    fixture.note("note", None, Some("two"), "session:claude-code:b");
    assert_eq!(
        rows(&fixture, "annotations where kind:note | agg count()"),
        [json!({"count":2})]
    );
    assert_eq!(
        rows(
            &fixture,
            "annotations where kind:note | group by kind | count"
        ),
        [json!({"kind":"note", "count":2})]
    );
}

#[test]
fn order_relation_over_a_unit_without_stored_time_is_unavailable() {
    let Err(error) = compile("sessions where before(annotations) within 20s", &opts()) else {
        panic!("annotations have no stored time to order by");
    };
    match error {
        polylogue_query::QueryError::Unavailable { reason } => {
            assert!(reason.contains("no stored time to order by"), "{reason}");
        }
        other => panic!("expected Unavailable, got {other:?}"),
    }
}

/// A code cell's failure counts unless a command it ran counts in its
/// place: one between the cell's call and its result, on the shown path.
/// Another cell's command never stands in for it.
#[test]
fn a_code_cell_is_represented_only_by_its_own_counted_commands() {
    use polylogue_model::{MessageId, ToolAction, ToolOutcome};
    let id = "claude-code:cells";
    let message = |name: &str, role, at, parent: Option<&str>, blocks| {
        let mut message = message_in(id, name, role, at, blocks);
        message.parent = parent.map(|id| MessageId::parse(id).unwrap());
        message
    };
    let call = |call_id: &str, action, script| {
        let mut call = shell_block(call_id, "exit 1");
        if let Block::ToolCall {
            action: a,
            run_by_script,
            ..
        } = &mut call
        {
            *a = action;
            *run_by_script = script;
        }
        call
    };
    let failed = |call_id| result_block(call_id, ToolOutcome::Error { reason: None }, "failed");
    let mut fixture = WriterArchive::new();
    fixture.write(
        "cells",
        vec![
            // Cell A fails before it runs anything.
            message(
                "claude-code:a",
                Role::Assistant,
                1,
                None,
                vec![call("a", ToolAction::Code, false)],
            ),
            message(
                "claude-code:a-r",
                Role::User,
                2,
                Some("claude-code:a"),
                vec![failed("a")],
            ),
            // Cell B runs one command, which fails, and then fails itself.
            message(
                "claude-code:b",
                Role::Assistant,
                3,
                Some("claude-code:a-r"),
                vec![call("b", ToolAction::Code, false)],
            ),
            message(
                "claude-code:b-cmd",
                Role::Assistant,
                4,
                Some("claude-code:b"),
                vec![call("b-cmd", ToolAction::Shell, true), failed("b-cmd")],
            ),
            message(
                "claude-code:b-r",
                Role::User,
                5,
                Some("claude-code:b-cmd"),
                vec![failed("b")],
            ),
        ],
    );
    // A counts; B is represented by its command.
    assert_eq!(
        rows(&fixture, "tool_calls where outcome:error | count"),
        [json!({"count":2})]
    );
    assert_eq!(
        fixture.rows("SELECT error_count FROM session"),
        [json!({"error_count":2})]
    );
}
