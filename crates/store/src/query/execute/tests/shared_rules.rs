use super::*;
use crate::fixture::writer::event;
use polylogue_model::{MessageId, Usage, live};

/// A hook event of `session` (a full ID) at `at` ms from the harness
/// process `test-boot`/1, with the hook's `data` besides.
fn hook(session: &str, kind: &str, at: i64, mut data: serde_json::Value) -> polylogue_model::Event {
    let object = data.as_object_mut().unwrap();
    object.insert("boot_id".into(), "test-boot".into());
    object.insert("harness_pid".into(), 1.into());
    object.insert("harness_start".into(), 1.into());
    let mut line = event(session, &format!("{}{kind}", live::HOOK_PREFIX), at, None);
    line.data = data;
    line
}

#[test]
fn an_idle_live_root_is_running_in_every_live_read() {
    let mut f = WriterArchive::new();
    let now = options().clock.now.as_millisecond();
    let at = now - 2 * live::STALE_FOR_MS;
    // A structured edit, then the turn's stop, both from a live harness
    // process: the root is alive and idle long after its last event.
    f.events.push(hook(
        "test:idle",
        "post_tool_use",
        at - 1,
        serde_json::json!({"tool_name": "Edit", "tool_input": {"file_path": "src/main.rs"}}),
    ));
    f.events
        .push(hook("test:idle", "stop", at, serde_json::json!({})));
    let mut session = Session::new(SessionId::parse("test:idle").unwrap(), SessionKind::Main);
    session.offer_cwd("/a/b");
    f.write_session(session, vec![prompt("test:idle", "test:idle-prompt", at)]);
    // A replayed session shell has neither growth time nor live evidence.
    f.write_session(
        Session::new(SessionId::parse("test:undated").unwrap(), SessionKind::Main),
        vec![],
    );
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    assert_eq!(
        group_rows(&r, "sessions where running:false | count")[0]["count"],
        1
    );
    let candidates = r.running_candidates(now).unwrap();
    assert_eq!(candidates.at(now).len(), 1);
    assert_eq!(candidates.at(now)[0].state, live::LiveState::Idle);
    assert_eq!(candidates.roots()[0].session, "test:idle");
    let peers = r.live_under(&["/a".into()], None, now).unwrap();
    assert_eq!(peers.len(), 1);
    assert_eq!(peers[0].state, live::LiveState::Idle);
    assert_eq!(peers[0].session.session.id.to_string(), "test:idle");
    assert_eq!(candidates.edited_files(now)[0].files, ["src/main.rs"]);
    assert!(candidates.untils(now).is_empty());
    assert_eq!(
        group_rows(&r, "sessions where running:true | count")[0]["count"],
        1
    );
}

#[test]
fn waiting_finds_live_processes_and_recent_hook_events() {
    let mut f = WriterArchive::new();
    let now = options().clock.now.as_millisecond();
    let window = live::LIVE_WINDOW_MS;
    // The last event's time, and the harness process when one was observed.
    for (n, (id, at, process)) in [
        ("test:process", now - 2 * live::STALE_FOR_MS, true),
        ("test:at-window", now - window, false),
        ("test:past-window", now - window - 1, false),
        ("test:ended", now - 1000, true),
    ]
    .into_iter()
    .enumerate()
    {
        let mut asked = hook(
            id,
            "permission_request",
            at,
            serde_json::json!({"tool_name": "Bash"}),
        );
        let data = asked.data.as_object_mut().unwrap();
        if process {
            data.insert("harness_pid".into(), (n + 1).into());
        } else {
            for key in ["boot_id", "harness_pid", "harness_start"] {
                data.remove(key);
            }
        }
        f.events.push(asked);
        if id == "test:ended" {
            f.events
                .push(hook(id, "session_end", now, serde_json::json!({})));
        }
        let session = Session::new(SessionId::parse(id).unwrap(), SessionKind::Main);
        f.write_session(session, vec![prompt(id, &format!("{id}-prompt"), at)]);
    }
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let ids = |query: &str| {
        let mut ids: Vec<String> = group_rows(&r, query)
            .iter()
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect();
        ids.sort();
        ids
    };
    let waiting = ["test:at-window", "test:process"];
    assert_eq!(ids("sessions where waiting:true"), waiting);
    assert_eq!(ids("sessions where live:waiting"), waiting);
    assert_eq!(
        ids("sessions where waiting:false"),
        ["test:ended", "test:past-window"]
    );
}

/// A response of `codex:cost` after `parent`, by `model`, with `input` and
/// `output` tokens.
fn response(id: &str, parent: &str, model: &str, input: u64, output: u64) -> Message {
    let mut m = message_in("codex:cost", id, Role::Assistant, 1_000, vec![]);
    m.parent = Some(MessageId::parse(parent).unwrap());
    m.model = Some(model.into());
    m.usage = Usage {
        input: Some(input),
        output: Some(output),
        ..Usage::default()
    };
    m
}

#[test]
fn token_totals_distinguish_partial_complete_and_absent_responses() {
    let mut f = WriterArchive::new();
    let mut missing = response("codex:missing", "codex:known", "test", 9, 2);
    missing.usage.input = None;
    f.write_session(
        Session::new(SessionId::parse("codex:cost").unwrap(), SessionKind::Main),
        vec![
            prompt("codex:cost", "codex:prompt", 1_000),
            response("codex:known", "codex:prompt", "test", 0, 5),
            missing,
        ],
    );
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    for unit in ["sessions", "turns"] {
        let total = &group_rows(
            &r,
            &format!("{unit} | agg sum(input_tokens), sum(output_tokens), sum(reasoning_tokens)"),
        )[0];
        assert_eq!(total["sum_input_tokens"], 0, "{total}");
        assert_eq!(total["partial_input_tokens"], 1);
        assert_eq!(total["unknown_input_tokens"], 0);
        assert_eq!(total["sum_output_tokens"], 7);
        assert_eq!(total["partial_output_tokens"], 0);
        assert!(total["sum_reasoning_tokens"].is_null());
        assert_eq!(total["unknown_reasoning_tokens"], 1);
        assert_eq!(total["partial_reasoning_tokens"], 0);
    }
}

/// A copy of the cloud session on one page: its prompt, then `responses` as
/// the provider's name for each, its model and its input and output tokens,
/// under message IDs of the copy's own.
fn copied_out(session: &str, responses: &[(&str, &str, u64, u64)]) -> polylogue_model::Output {
    let id = SessionId::parse(session).unwrap();
    let mut page = event(session, polylogue_model::SESSION_URL_EVENT, 1_000, None);
    page.data = serde_json::json!({"url": "https://claude.ai/code/session_01SyntheticTwoCopies01"});
    let mut messages = vec![crate::fixture::writer::row(
        0,
        prompt(session, &format!("{session}-prompt"), 1_000),
    )];
    for (n, (name, model, input, output)) in responses.iter().enumerate() {
        let mut stated = response(
            &format!("{session}-{name}"),
            &format!("{session}-prompt"),
            model,
            *input,
            *output,
        );
        stated.session = id.clone();
        stated.at = polylogue_model::Timestamp::from_unix_ms(2_000 + n as i64);
        messages.push(polylogue_model::MessageRow {
            response: Some((*name).into()),
            ..crate::fixture::writer::row(1 + n as u64, stated)
        });
    }
    polylogue_model::Output {
        sessions: vec![Session::new(id, SessionKind::Main)],
        events: vec![page.into()],
        messages,
        ..Default::default()
    }
}

/// Two copies of a cloud session name its messages differently, and every
/// unit's total still holds each response of the model once.
#[test]
fn a_response_that_two_copies_of_a_session_hold_is_in_every_total_once() {
    const PRICED: &str = "claude-3-haiku-20240307";
    let shared = [
        ("msg-shared", PRICED, 4, 2),
        ("msg-unpriced", "synthetic-unpriced", 1, 9),
    ];
    let later = [shared[0], shared[1], ("msg-later", PRICED, 8, 1)];
    let mut copies = [
        ("test:copy-a", copied_out("test:copy-a", &shared)),
        ("test:copy-b", copied_out("test:copy-b", &later)),
    ];
    for _ in 0..2 {
        copies.reverse();
        let mut f = WriterArchive::new();
        for (name, copy) in &copies {
            f.write_output(name, "test", &format!("/{name}.jsonl"), copy.clone(), 4);
        }
        let pool = f.reads().unwrap();
        let r = pool.reader().unwrap();
        for unit in ["sessions", "turns", "messages"] {
            let total = &group_rows(
                &r,
                &format!("{unit} | agg sum(cost), sum(input_tokens), sum(output_tokens)"),
            )[0];
            // 3 500 nano-USD for the shared response and 3 250 for the later
            // one; the third has no price.
            assert_eq!(total["sum_cost"], 0.000_006_75, "{unit}: {total}");
            assert_eq!(total["unpriced_cost"], 1, "{unit}: {total}");
            assert_eq!(total["sum_input_tokens"], 13, "{unit}: {total}");
            assert_eq!(total["sum_output_tokens"], 12, "{unit}: {total}");
        }
        // Every message of both copies is still a row, and what no price is
        // known for is said of the responses counted alone.
        let rows = &group_rows(
            &r,
            "messages where role:assistant | agg count(), avg(input_tokens), min(cost)",
        )[0];
        assert_eq!(rows["count"], 5, "{rows}");
        assert_eq!(rows["unknown_cost"], 1, "{rows}");
        assert_eq!(rows["min_cost"], 0.000_003_25, "{rows}");
        // (4 + 1 + 8) over three responses.
        assert_eq!(rows["avg_input_tokens"], 13.0 / 3.0, "{rows}");
        // The copy whose ID comes first counts what both hold.
        let mut opts = options();
        opts.page_size = Some(20);
        opts.fields = ["id", "cost", "unpriced_responses", "cost_complete"]
            .map(str::to_owned)
            .to_vec();
        let sessions = r
            .query_page(
                &crate::query::compile("sessions | sort by id", &opts).unwrap(),
                None,
            )
            .unwrap()
            .rows;
        let shown = |n: usize| {
            opts.fields
                .iter()
                .map(|field| sessions[n][field].clone())
                .collect::<Value>()
        };
        assert_eq!(shown(0), serde_json::json!(["test:copy-a", 3_500, 1, 0]));
        assert_eq!(shown(1), serde_json::json!(["test:copy-b", 3_250, 0, 1]));
    }
}

#[test]
fn the_copy_that_connects_two_pages_need_not_hold_the_shared_response() {
    let shared = [
        ("answer", "claude-3-haiku-20240307", 4, 2),
        ("unpriced", "synthetic-unpriced", 1, 9),
    ];
    let mut bridge = copied_out("test:bridge", &[]);
    let mut other = copied_out("test:z", &shared);
    let next = serde_json::json!({"url":"https://claude.ai/code/session_01SyntheticTwoCopies02"});
    other.events[0].event.data = next.clone();
    let mut link = event(
        "test:bridge",
        polylogue_model::SESSION_URL_EVENT,
        1_500,
        None,
    );
    link.data = next;
    bridge.events.push(link.into());
    let mut f = WriterArchive::new();
    for (name, output) in [
        ("test:z", other),
        ("test:a", copied_out("test:a", &shared)),
        ("test:bridge", bridge),
    ] {
        f.write_output(name, "test", &format!("/{name}.jsonl"), output, 4);
    }
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    for unit in ["sessions", "messages"] {
        let total = &group_rows(&r, &format!("{unit} | agg sum(cost)"))[0];
        assert_eq!(total["sum_cost"], 0.000_003_5, "{unit}: {total}");
        assert_eq!(total["unpriced_cost"], 1, "{unit}: {total}");
    }
}

#[test]
fn a_one_turn_session_costs_what_its_turn_costs() {
    // The built-in price of this model: 250 nano-USD an input token, 1 250
    // an output token.
    const PRICED: &str = "claude-3-haiku-20240307";
    let session = || Session::new(SessionId::parse("codex:cost").unwrap(), SessionKind::Main);
    let mut f = WriterArchive::new();
    // One turn: a priced answer, an answer of a model no price is known for,
    // and a priced answer on a branch the active leaf does not reach.
    f.events.push(event(
        "codex:cost",
        "active_leaf",
        1_000,
        Some("codex:unpriced"),
    ));
    f.write_session(
        session(),
        vec![
            prompt("codex:cost", "codex:prompt", 1_000),
            response("codex:priced", "codex:prompt", PRICED, 3, 5),
            response("codex:other-branch", "codex:prompt", PRICED, 5, 1),
            response("codex:unpriced", "codex:priced", "synthetic-unpriced", 1, 9),
        ],
    );
    {
        let pool = f.reads().unwrap();
        let r = pool.reader().unwrap();
        let mut opts = options();
        opts.origins.push("codex".into());
        opts.fields = ["cost", "cost_complete", "input_tokens", "output_tokens"]
            .map(str::to_owned)
            .to_vec();
        let rows = |text| {
            r.query_page(&crate::query::compile(text, &opts).unwrap(), None)
                .unwrap()
                .rows
        };
        let session = rows("sessions");
        let turn = rows("turns");
        // 7 000 for the priced answer and 2 500 for the branch's.
        assert_eq!(turn[0]["cost"], 9_500);
        assert_eq!(turn[0]["cost_complete"], 0);
        assert_eq!(turn[0]["cost"], session[0]["cost"]);
        assert_eq!(turn[0]["cost_complete"], session[0]["cost_complete"]);
        let mut turn_options = opts.clone();
        turn_options.fields = vec!["answer".into()];
        let answers = r
            .query_page(
                &crate::query::compile("turns", &turn_options).unwrap(),
                None,
            )
            .unwrap();
        assert_eq!(answers.rows[0]["answer"], "codex:unpriced");
        // One answer has no price: a listing says so beside the cost, and
        // so does a total over any unit.
        assert_eq!(turn[0]["unpriced_responses"], 1);
        assert_eq!(session[0]["unpriced_responses"], 1);
        for unit in ["turns", "sessions", "messages where active:*"] {
            let total = &group_rows(&r, &format!("{unit} | agg sum(cost)"))[0];
            // A total is in dollars.
            assert_eq!(total["sum_cost"], 9_500.0 / 1e9, "{unit}");
            assert_eq!(total["unpriced_cost"], 1, "{unit}");
        }
        assert_eq!(
            group_rows(&r, "turns | agg sum(cost)")[0]["partial_cost"],
            1
        );

        for (column, expected) in [("input_tokens", 9), ("output_tokens", 15)] {
            assert_eq!(turn[0][column], expected);
            assert_eq!(turn[0][column], session[0][column]);
        }
    }
    // A second turn on the active path, answered at a known price.
    f.events.push(event(
        "codex:cost",
        "active_leaf",
        2_000,
        Some("codex:priced-two"),
    ));
    let mut prompt_two = prompt("codex:cost", "codex:prompt-two", 2_000);
    prompt_two.parent = Some(MessageId::parse("codex:unpriced").unwrap());
    let mut priced_two = response("codex:priced-two", "codex:prompt-two", PRICED, 4, 0);
    priced_two.at = polylogue_model::Timestamp::from_unix_ms(2_000);
    f.write_session(session(), vec![prompt_two, priced_two]);
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let mut opts = options();
    opts.origins.push("codex".into());
    opts.page_size = Some(20);
    opts.fields = vec!["cost".into(), "cost_complete".into()];
    let rows = r
        .query_page(
            &crate::query::compile("turns | sort by id", &opts).unwrap(),
            None,
        )
        .unwrap()
        .rows;
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["cost"], 9_500);
    assert_eq!(rows[0]["cost_complete"], 0);
    assert_eq!(rows[1]["cost"], 1_000);
    assert_eq!(rows[1]["cost_complete"], 1);
}

#[test]
fn a_resume_row_always_names_its_reason() {
    let mut command = prompt("test:slash", "test:command", 1_000);
    command.prompt_kind = Some(polylogue_model::PromptKind::Command);
    command.blocks = vec![Block::Text {
        text: "/clear".into(),
    }];
    let f = archive_of(vec![("test:slash", vec![command])]);
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    assert!(
        !r.open_items("test:slash")
            .unwrap()
            .unwrap()
            .unanswered_prompt
    );
    assert!(
        !r.session_summary(&polylogue_model::SessionId::parse("test:slash").unwrap())
            .unwrap()
            .unwrap()
            .unanswered_prompt
    );
    assert_eq!(
        group_rows(&r, "sessions where ends_open:true | count")[0]["count"],
        0
    );
}

#[test]
fn path_under_agrees_in_every_read() {
    use crate::fixture::writer::{WriterArchive, prose, sid};
    use polylogue_model::{Session, SessionKind};
    let mut w = WriterArchive::new();
    for (path, root) in [("/", "root"), ("/a/b/", "nested")] {
        w.directories
            .push(crate::fixture::writer::checkout(path, None, &[root]));
    }
    for (n, path) in ["/", "/a/b", "/a/b/", "/a/b/c", "/a/bc"].iter().enumerate() {
        let id = format!("path{n}");
        let mut session = Session::new(sid(&id), SessionKind::Main);
        session.offer_cwd(path);
        w.write_session(session, prose(&id, 1, 1000, "synthetic prompt"));
    }
    let pool = crate::ReadPool::open(&w.archive).unwrap();
    let r = pool.reader().unwrap();
    for (directory, expected) in [
        ("/", vec![0, 1, 2, 3, 4]),
        ("/a/b", vec![1, 2, 3]),
        ("/a/b/", vec![1, 2, 3]),
    ] {
        let mut opts = options();
        opts.fields = vec!["id".into()];
        opts.page_size = Some(20);
        let page = r
            .query_page(
                &crate::query::compile(
                    &format!("sessions where cwd:{directory} | sort by id"),
                    &opts,
                )
                .unwrap(),
                None,
            )
            .unwrap();
        let wanted: Vec<_> = expected
            .iter()
            .map(|n| sid(&format!("path{n}")).to_string())
            .collect();
        assert_eq!(
            page.rows
                .iter()
                .map(|row| row["id"].as_str().unwrap().to_owned())
                .collect::<Vec<_>>(),
            wanted
        );
        let mut scoped: Vec<_> = r
            .sessions_under(&[directory.into()], None, None)
            .unwrap()
            .iter()
            .map(|s| s.session.id.to_string())
            .collect();
        scoped.sort();
        assert_eq!(scoped, wanted);
        for n in 0..5 {
            let path = ["/", "/a/b", "/a/b/", "/a/b/c", "/a/bc"][n];
            let under: bool = r
                .conn()
                .unwrap()
                .query_row(
                    "SELECT pl_query_under(?1,?2)",
                    rusqlite::params![path, directory],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(under, expected.contains(&n));
        }
    }
    assert_eq!(
        w.rows(&format!(
            "SELECT {} AS repository FROM session s ORDER BY id",
            crate::places::attribution::session("s", "key")
        )),
        // `/` itself states no place, even as a starting directory.
        [
            None,
            Some("nested"),
            Some("nested"),
            Some("nested"),
            Some("root")
        ]
        .map(|root| serde_json::json!({"repository": root.map(|root| format!("root:{root}"))}))
    );
    use crate::measure::{Access, Grain, Page, Paging};
    let mut opts = options();
    opts.fields.clear();
    let program = crate::query::compile("sessions | measure facets:repositories", &opts).unwrap();
    let page = Page::default();
    let counts: Vec<(Option<String>, i64)> = r
        .with_measure(
            &program,
            Grain::Sessions,
            Access::Page(Paging::Facets),
            page,
            |scope| Paging::Facets.project(&r, scope, page, "repositories"),
        )
        .unwrap()
        .rows
        .into_iter()
        .map(|row| {
            (
                row["value"].as_str().map(str::to_owned),
                row["selected_count"].as_i64().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        counts,
        [
            (None, 1),
            (Some("b".into()), 3),
            (Some("root:root".into()), 1)
        ]
    );
}

#[test]
fn session_measurement_windows_round_as_the_session_conditions_do() {
    let mut opts = options();
    opts.fields.clear();
    let program = crate::query::compile(
        "sessions where since:2026-10-29T12:00:00.0002Z until:2026-10-29T12:00:00.0012Z | measure usage",
        &opts,
    )
    .unwrap();
    let measure = program.measure.unwrap();
    let start = "2026-10-29T12:00:00Z"
        .parse::<jiff::Timestamp>()
        .unwrap()
        .as_millisecond();
    // A stored millisecond `t` is at or after a bound exactly when `t` is at
    // or after the bound's ceiling, for both the condition and the window.
    assert_eq!(
        (measure.since, measure.until),
        (Some(start + 1), Some(start + 2))
    );
}

#[test]
fn measured_session_windows_read_keys_before_wide_rows() {
    use polylogue_model::{Precision, TimeQuality, Timestamp};

    // One session per minute from 00:00:30 through 19:59:30. Both
    // half-ranges at 10:00 include hundreds of unrelated sessions.
    let mut sessions = crate::fixture::writer::many_sessions("/project", 1200, 1, 1200, 72_000_000);
    for (session, messages) in &mut sessions {
        session.started = messages[0].at;
        session.started_quality = TimeQuality::Intrinsic;
        session.started_precision = Some(Precision::Instant);
    }
    // A period which reaches into the window and a later message in a
    // session spanning it. The exact instant just before the window fails.
    sessions[600].1[0].at_precision = Some(Precision::Second);
    sessions[600].1[0].at_until = Timestamp::from_unix_ms(36_031_000);
    sessions[601].0.started = Timestamp::from_unix_ms(36_029_000);
    let mut fixture = WriterArchive::new();
    fixture.write_many(sessions);
    fixture.writer.summarize().unwrap();

    let read = |sql: &str, params: &[SqlValue]| {
        let pool = crate::ReadPool::open(&fixture.archive).unwrap();
        let reader = pool.reader().unwrap();
        reader.take_page_reads().unwrap();
        let rows = reader.query(sql, params).unwrap();
        (rows, reader.take_page_reads().unwrap())
    };
    // Control: starting from one clock, fetch the other on every row.
    let (_, one_side) = read(
        "SELECT count(started_at) FROM session INDEXED BY session_last_active
         WHERE last_active_at >= 36030000",
        &[],
    );
    let mut opts = options();
    opts.fields.clear();
    for (since, until, expected) in [
        ("00:00:30", "00:00:31", vec![0]),
        ("10:00:30.500", "10:00:30.501", vec![600, 601]),
        ("10:00:31", "10:00:32", vec![601]),
        ("19:59:30", "19:59:31", vec![1199]),
    ] {
        let program = crate::query::compile(
            &format!("sessions where since:1970-01-01T{since}Z until:1970-01-01T{until}Z | measure daily:sessions"),
            &opts,
        ).unwrap();
        let sql = format!(
            "SELECT id FROM session WHERE pk IN (SELECT _pk FROM ({})) ORDER BY id",
            program.population_sql()
        );
        let (rows, pages) = read(&sql, &program.params);
        let ids: Vec<_> = rows.iter().map(|row| row["id"].as_str().unwrap()).collect();
        let expected: Vec<_> = expected
            .into_iter()
            .map(|n| format!("test:many-{n}"))
            .collect();
        assert_eq!(ids, expected, "{since}");
        eprintln!("{since}: {pages} pages versus {one_side} from one clock");
        assert!(pages < one_side, "{since}: {pages} pages versus {one_side}");
    }

    for other in [
        "sessions where since:1970-01-01 origin:test | measure outcomes",
        "sessions where physical:true since:1970-01-01 | measure daily:sessions",
        "sessions where since:1970-01-01 until:1970-01-02 | measure facets",
    ] {
        let program = crate::query::compile(other, &opts).unwrap();
        assert!(program.measure.unwrap().activity_roots.is_none(), "{other}");
    }

    // Facets also need the whole default population even for a narrow
    // selection. Compare with the ordinary logical session listing.
    let facets = crate::query::compile(
        "sessions where since:1970-01-01T19:59:30Z | measure facets",
        &opts,
    )
    .unwrap();
    let defaults = facets.measure.unwrap().population_sql.unwrap();
    let ordinary = crate::query::compile("sessions | measure outcomes", &opts).unwrap();
    // Sort after the read. An ORDER BY rowid would change the scan plan.
    let sorted = |sql: &str| {
        let (mut rows, pages) = read(&format!("SELECT _pk FROM ({sql})"), &[]);
        rows.sort_unstable_by_key(|row| row["_pk"].as_i64().unwrap());
        (rows, pages)
    };
    let (keys, fast) = sorted(&defaults);
    let (reference, slow) = sorted(&ordinary.population_sql());
    assert_eq!(keys.len(), 1200);
    assert_eq!(keys, reference);
    eprintln!("facet defaults: {fast} vs {slow} pages");
    assert!(fast < slow, "facet defaults: {fast} vs {slow}");

    // The same exact threshold applies when there is no upper bound.
    // Compare the selected keys and the daily series with ordinary
    // membership, including a partial second and its exclusive end.
    use crate::measure::{Access, Grain, Page};
    for (since, n) in [
        ("00:00:30", 1200),
        ("10:00:30.500", 600),
        ("10:00:31", 599),
        ("19:59:30", 1),
    ] {
        let mut program = crate::query::compile(
            &format!("sessions where since:1970-01-01T{since}Z | measure daily:sessions"),
            &opts,
        )
        .unwrap();
        let run = |program: &Program| {
            let pool = crate::ReadPool::open(&fixture.archive).unwrap();
            let reader = pool.reader().unwrap();
            reader.take_page_reads().unwrap();
            reader
                .with_measure(
                    program,
                    Grain::Messages,
                    Access::Repeated,
                    Page::default(),
                    |scope| -> crate::Result<_> {
                        let keys =
                            reader.query("SELECT pk FROM temp.measure_member ORDER BY pk", &[])?;
                        let pages = reader.take_page_reads()?;
                        let series = crate::measure::daily::daily(
                            &reader,
                            scope,
                            "sessions",
                            &program.clock.day,
                        )?;
                        Ok((keys, pages, series.days))
                    },
                )
                .unwrap()
        };
        let (keys, fast, days) = run(&program);
        assert!(
            program
                .measure
                .as_mut()
                .unwrap()
                .activity_roots
                .take()
                .is_some()
        );
        let (ordinary, slow, reference) = run(&program);
        assert_eq!(keys.len(), n);
        assert_eq!(keys, ordinary);
        assert_eq!(days, reference);
        eprintln!("since {since}: {fast} vs {slow} membership pages");
        if n == 1200 {
            assert!(fast < slow, "{fast} vs {slow}");
        }
    }
}

fn count(reader: &crate::Reader<'_>, query: &str) -> u64 {
    group_rows(reader, &format!("{query} | count"))[0]["count"]
        .as_u64()
        .unwrap()
}

/// `since:A until:B` asks for overlap with the window `[A, B)`. A session
/// tests its last activity against `since` and its start against `until`,
/// so a session spanning an empty window (A after B) met both tests alone.
#[test]
fn an_empty_window_holds_no_session() {
    let mut session = Session::new(SessionId::parse("test:span").unwrap(), SessionKind::Main);
    session.started = polylogue_model::Timestamp::from_unix_ms(1_000);
    session.started_quality = polylogue_model::TimeQuality::Intrinsic;
    session.started_precision = Some(polylogue_model::Precision::Instant);
    let mut f = WriterArchive::new();
    f.write_session(
        session,
        vec![
            prompt("test:span", "test:span-1", 1_000),
            prompt("test:span", "test:span-2", 9_000),
        ],
    );
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let window = |since: u32, until: u32| {
        format!("sessions where since:1970-01-01T00:00:0{since}Z until:1970-01-01T00:00:0{until}Z")
    };
    assert_eq!(count(&r, &window(3, 6)), 1);
    assert_eq!(count(&r, &window(6, 4)), 0);
    // `until:` a second includes that second: [5s, 6s) is not empty and
    // [6s, 6s) is.
    assert_eq!(count(&r, &window(5, 5)), 1);
    assert_eq!(count(&r, &window(6, 5)), 0);
    // The empty window is false, not unknown: its negation holds.
    assert_eq!(
        count(&r, &format!("sessions where NOT ({})", &window(6, 4)[15..])),
        1
    );
}

/// A call without a result has no known end. It overlaps `since:T` when it
/// began at or after T; one that began before T may or may not have, so
/// neither the condition nor its negation holds for it.
#[test]
fn since_leaves_an_unanswered_call_that_began_before_it_unknown() {
    use crate::fixture::query_archives::call_block;
    let session = "test:calls";
    let call = |id: &str, call: &str, at: i64| {
        message_in(
            session,
            id,
            Role::Assistant,
            at,
            vec![call_block(call, "Bash", Some("true"), None)],
        )
    };
    let f = archive_of(vec![(
        session,
        vec![
            prompt(session, "test:calls-prompt", 500),
            call("test:calls-open-early", "open-early", 1_000),
            call("test:calls-answered", "answered", 1_000),
            message_in(
                session,
                "test:calls-result",
                Role::User,
                2_000,
                vec![result_block("answered", ToolOutcome::Ok, "ok")],
            ),
            call("test:calls-open-late", "open-late", 7_000),
        ],
    )]);
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let since = "since:1970-01-01T00:00:05Z";
    assert_eq!(count(&r, "tool_calls"), 3);
    // Only the open call that began after the bound is known to overlap.
    assert_eq!(count(&r, &format!("tool_calls where {since}")), 1);
    // The answered call is known not to; the early open one is unknown.
    assert_eq!(count(&r, &format!("tool_calls where NOT {since}")), 1);
    assert_eq!(
        count(&r, &format!("tool_calls where {since} OR tool:Bash")),
        3
    );
}

/// A time known only to its day has no known end. The rows whose time is
/// unknown are the rows `at:unknown` names and every time condition skips;
/// a day the condition's start alone decides is decided, so a condition, its
/// negation and `unknown` partition the rows when the bound is clear of it.
#[test]
fn a_day_precision_time_is_decided_where_its_start_decides() {
    let session = "test:day";
    let day = jiff::Timestamp::from_second(86_400 * 10)
        .unwrap()
        .as_millisecond();
    let mut dated = prompt(session, "test:day-dated", day);
    dated.at_precision = Some(polylogue_model::Precision::Day);
    let mut undated = prompt(session, "test:day-undated", 0);
    undated.at = None;
    undated.at_precision = None;
    undated.at_quality = polylogue_model::TimeQuality::Unknown;
    let f = archive_of(vec![(
        session,
        vec![
            prompt(session, "test:day-instant", day + 3_600_000),
            dated,
            undated,
        ],
    )]);
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let total = count(&r, "messages");
    assert_eq!(total, 3);
    assert_eq!(count(&r, "messages where at:unknown"), 1);
    assert_eq!(count(&r, "messages where at:known"), 2);
    // Both known times begin after 1970-01-05: neither overlaps a window
    // ending then, and both are known to fall outside it.
    let before = "until:1970-01-05";
    assert_eq!(count(&r, &format!("messages where {before}")), 0);
    assert_eq!(count(&r, &format!("messages where NOT {before}")), 2);
    // Both begin on or after day 10: the start alone decides `>=`.
    assert_eq!(count(&r, "messages where at >= 1970-01-10"), 2);
    assert_eq!(count(&r, "messages where NOT at < 1970-01-10"), 2);
    // Whether the day's period reaches past noon of that day is unknown.
    assert_eq!(count(&r, "messages where since:1970-01-11T12:00:00Z"), 0);
    assert_eq!(
        count(&r, "messages where NOT since:1970-01-11T12:00:00Z"),
        1
    );
}

/// A day that begins inside a window overlaps it, whatever its unknown
/// end: `since:` holds for it where `at >=` does.
#[test]
fn since_holds_for_a_day_that_begins_inside_the_window() {
    let session = "test:day-since";
    let day = jiff::Timestamp::from_second(86_400 * 10)
        .unwrap()
        .as_millisecond();
    let mut dated = prompt(session, "test:day-since-dated", day);
    dated.at_precision = Some(polylogue_model::Precision::Day);
    let f = archive_of(vec![(
        session,
        vec![
            prompt(session, "test:day-since-instant", day + 3_600_000),
            dated,
        ],
    )]);
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let counts: Vec<u64> = [
        "messages where since:1970-01-09",
        "messages where NOT since:1970-01-09",
        "messages where at >= 1970-01-09",
        "messages where until:1970-01-12",
        "messages where since:1970-01-09 until:1970-01-12",
    ]
    .iter()
    .map(|text| count(&r, text))
    .collect();
    assert_eq!(counts, [2, 0, 2, 2, 2]);
}

/// On units that search their text without an index, a bare word is a
/// fragment, `word*` is a word beginning with it and a quoted phrase is its
/// words in order.
#[test]
fn substring_units_read_prefixes_and_phrases_by_words() {
    use polylogue_model::annotation::{AnnotationFact, AnnotationKind, AnnotationLink, LinkRole};
    let fixture = archive_of(vec![one_prompt("test:a")]);
    for (id, value) in [
        ("deployment", "the deployment finished"),
        ("redeploy", "we redeployed it"),
        ("zone", "a zone change today"),
        ("ozone", "ozone changes"),
    ] {
        fixture
            .writer
            .archive()
            .restore_annotation(
                AnnotationFact {
                    id: id.into(),
                    root: id.into(),
                    kind: AnnotationKind::from_name("note").unwrap(),
                    key: None,
                    value: Some(serde_json::json!(value)),
                    author: polylogue_model::Author::Operator,
                    via: polylogue_model::authorship::Channel::Cli,
                    machine: "another-machine".into(),
                    created_at: Some(polylogue_model::Timestamp::from_unix_ms(1_000).unwrap()),
                    valid_until: None,
                    links: vec![AnnotationLink {
                        role: LinkRole::About,
                        reference: polylogue_model::Reference::parse("session:test:a").unwrap(),
                        seen_hash: None,
                        quote: None,
                        reading_version: None,
                    }],
                },
                None,
            )
            .unwrap();
    }
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.page_size = None;
    options.fields = vec!["id".into()];
    let ids = |text: &str| -> Vec<String> {
        let program = crate::query::compile(text, &options).unwrap();
        let mut ids: Vec<String> = reader
            .query_page(&program, None)
            .unwrap()
            .rows
            .iter()
            .map(|row| row["id"].as_str().unwrap().to_owned())
            .collect();
        ids.sort();
        ids
    };
    assert_eq!(ids("annotations where deploy"), ["deployment", "redeploy"]);
    assert_eq!(ids("annotations where deploy*"), ["deployment"]);
    assert_eq!(ids(r#"annotations where "deploy*""#), ["deployment"]);
    assert_eq!(ids("annotations where zone"), ["ozone", "zone"]);
    assert_eq!(ids(r#"annotations where "zone change""#), ["zone"]);
}

#[test]
fn a_tool_window_uses_the_result_time_even_when_the_call_began_earlier() {
    use crate::fixture::query_archives::call_block;
    let id = "test:monthly";
    let call = |key: &str, name: &str, at| {
        message_in(
            id,
            &format!("test:{key}"),
            Role::Assistant,
            at,
            vec![call_block(key, name, None, None)],
        )
    };
    let f = archive_of(vec![(
        id,
        vec![
            call("before", "mcp__demo__list", 1000),
            call("overlap", "mcp__demo__list", 2000),
            message_in(
                id,
                "test:result",
                Role::User,
                6000,
                vec![result_block("overlap", ToolOutcome::Ok, "ok")],
            ),
            call("after", "mcp__demo__list", 7000),
            call("another", "mcp__other__list", 8000),
        ],
    )]);
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    for tool in [
        r#"glob(tool, "mcp__demo*") = true"#,
        "mcp_server:demo",
        "tool:mcp__demo__list",
    ] {
        let base = format!("tool_calls where {tool} since:1970-01-01T00:00:05Z");
        let grouped = |extra: &str| {
            group_rows(
                &reader,
                &format!("{base} {extra} | group by tool | count | limit 40"),
            )
        };
        assert_eq!(
            grouped(""),
            [serde_json::json!({"tool":"mcp__demo__list","count":2})]
        );
        assert_eq!(grouped(""), grouped("idx >= 0"));
    }
}

#[test]
fn a_tool_window_reuses_whole_sessions_only_when_every_call_clock_is_covered() {
    use crate::fixture::query_archives::call_block;
    let id = "test:many";
    let name = "mcp__demo__list";
    let messages = (0..256)
        .flat_map(|i| {
            let key = format!("call-{i}");
            [
                message_in(
                    id,
                    &format!("test:{key}"),
                    Role::Assistant,
                    5000 + i * 2,
                    vec![call_block(&key, name, None, None)],
                ),
                message_in(
                    id,
                    &format!("test:result-{i}"),
                    Role::User,
                    5001 + i * 2,
                    vec![result_block(&key, ToolOutcome::Ok, "ok")],
                ),
            ]
        })
        .collect();
    // Only the second open call in this session starts inside the lower bound.
    let other = "test:edge";
    let edge = [4999, 5000]
        .into_iter()
        .map(|at| {
            let key = format!("edge-{at}");
            message_in(
                other,
                &format!("test:{key}"),
                Role::Assistant,
                at,
                vec![call_block(&key, name, None, None)],
            )
        })
        .collect();
    let mut f = archive_of(vec![(id, messages), (other, edge)]);
    f.writer.summarize().unwrap();
    f.writer.stop();
    let pool = f.reads().unwrap();
    let run = |window: &str| {
        let r = pool.reader().unwrap();
        let query = format!("tool_calls where mcp_server:demo {window} | group by tool | count");
        crate::fixture::steps(r.conn().unwrap(), |_| group_rows(&r, &query))
    };
    let since = "since:1970-01-01T00:00:05Z";
    let (all, fast) = run(since);
    assert_eq!(all, [serde_json::json!({"tool":name,"count":257})]);
    assert_eq!(run("until:1970-01-01T00:00:05.002Z").0[0]["count"], 3);
    assert_eq!(run("since:1970-01-01T00:00:05.511Z").0[0]["count"], 1);
    assert_eq!(run(&format!("{since} until:1970-01-01T00:00:06Z")).0, all);
    // A result outside the active path is absent from own_span, but
    // still determines whether its call overlaps the lower boundary.
    let db = crate::archive::open_write(&f.archive.index_db(), 64).unwrap();
    db.execute_batch("UPDATE message SET on_active_path=0, at=4000 WHERE id='test:result-0'")
        .unwrap();
    assert_eq!(run(since).0[0]["count"], 256);
    db.execute_batch(
        "UPDATE message SET on_active_path=NULL, at=5001 WHERE id='test:result-0';
                      UPDATE summary_state SET version='old' WHERE name='values'",
    )
    .unwrap();
    let (direct, fallback) = run(since);
    assert_eq!(direct, all);
    eprintln!("tool window: current {fast} steps, stale {fallback}");
    assert!(fast * 4 < fallback, "{fast} vs {fallback}");
}

#[test]
fn a_tool_call_without_a_name_has_no_tool() {
    let calls = [None, Some("unknown")]
        .into_iter()
        .enumerate()
        .map(|(i, name)| {
            let mut call = crate::fixture::writer::shell_block(&format!("call-{i}"), "pwd");
            if let Block::ToolCall { tool, .. } = &mut call {
                *tool = name.map(Into::into);
            }
            message_in(
                "test:tools",
                &format!("test:m{i}"),
                Role::Assistant,
                i as i64,
                vec![call],
            )
        })
        .collect();
    let w = archive_of(vec![("test:tools", calls)]);
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    for (condition, expected) in [
        ("unknown", serde_json::Value::Null),
        ("\"unknown\"", serde_json::json!("unknown")),
    ] {
        let rows = group_rows(
            &reader,
            &format!("tool_calls where tool:{condition} | fields tool"),
        );
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].get("tool"), Some(&expected));
    }
}

#[test]
fn turn_thinking_ms_unknown_when_not_recorded_and_turn_chars_counts_text() {
    let id = "codex:cost";
    let mut response = response("codex:answer", "codex:prompt", "model", 1, 2);
    response.blocks.push(Block::Text {
        text: "é🦀".into()
    });
    response.at = polylogue_model::Timestamp::from_unix_ms(3000);
    let f = archive_of(vec![(id, vec![prompt(id, "codex:prompt", 1000), response])]);
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut opts = options();
    opts.origins.push("codex".into());
    opts.fields = vec!["chars".into(), "thinking_ms".into()];
    let rows = reader
        .query_page(&crate::query::compile("turns", &opts).unwrap(), None)
        .unwrap()
        .rows;
    assert_eq!(rows[0]["chars"], 11);
    assert!(rows[0]["thinking_ms"].is_null());
    opts.fields = vec![
        "message".into(),
        "start".into(),
        "end".into(),
        "coverage".into(),
    ];
    let rows = reader
        .query_page(
            &crate::query::compile("intervals where party:model", &opts).unwrap(),
            None,
        )
        .unwrap()
        .rows;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["coverage"], "observed");
}

#[test]
fn a_late_usage_limit_error_belongs_to_the_recorded_turn() {
    let mut f = WriterArchive::new();
    let id = "codex:cost";
    let mut first = prompt(id, "codex:first", 1000);
    first.attrs.insert("turn_id".into(), "one".into());
    let mut answer = response("codex:answer", "codex:first", "model", 1, 2);
    answer.at = polylogue_model::Timestamp::from_unix_ms(2000);
    let mut second = prompt(id, "codex:second", 3000);
    second.attrs.insert("turn_id".into(), "two".into());
    let mut late = event(id, "error", 4000, Some("codex:second"));
    late.data = serde_json::json!({"turn_id":"one","codex_error_info":"usage_limit_exceeded","message":"Quota reached"});
    f.write_sessions_with_events([(
        Session::new(SessionId::parse(id).unwrap(), SessionKind::Main),
        vec![first, answer, second],
        vec![late],
    )]);
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut opts = options();
    opts.page_size = Some(2);
    opts.origins.push("codex".into());
    opts.fields = vec!["id".into(), "source_errors".into(), "errors".into()];
    let program = crate::query::compile("turns", &opts).unwrap();
    let mut rows = reader.query_page(&program, None).unwrap().rows;
    for row in &mut rows {
        present(&program, row).unwrap();
    }
    assert_eq!(rows.len(), 2);
    let turn = |id: &str| {
        rows.iter()
            .find(|row| row["id"] == id)
            .unwrap_or_else(|| panic!("{rows:?}"))
    };
    assert_eq!(
        turn("codex:first")["source_errors"][0]["codex_error_info"],
        "usage_limit_exceeded",
        "{rows:?}"
    );
    assert_eq!(turn("codex:first")["errors"], 0);
    assert_eq!(turn("codex:second")["source_errors"], serde_json::json!([]));
}

/// `files` ignores accents in a path and `tool_calls` only case. One index
/// names the calls for both, and neither loses a row to the other's rule.
#[test]
fn a_path_is_found_by_the_rule_of_its_unit() {
    let mut f = WriterArchive::new();
    let blocks = [
        "/synthetic/Résumé.md",
        "/synthetic/resume.md",
        "/synthetic/İST.md",
    ]
    .into_iter()
    .enumerate()
    .map(|(n, path)| Block::ToolCall {
        written_text: None,
        run_by_script: false,
        call_id: Some(format!("call-{n}")),
        tool: Some("editor".into()),
        action: polylogue_model::ToolAction::FileEdit,
        input: serde_json::Value::Null,
        command: None,
        path: Some(path.into()),
    })
    .collect();
    f.write_session(
        Session::new(SessionId::parse("test:paths").unwrap(), SessionKind::Main),
        vec![message_in(
            "test:paths",
            "test:m",
            Role::Assistant,
            1_000,
            blocks,
        )],
    );
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let paths = |selection: &str| {
        let mut options = options();
        options.fields = vec!["path".into()];
        options.page_size = Some(10);
        let program = crate::query::compile(selection, &options).unwrap();
        let mut paths: Vec<String> = reader
            .query_page(&program, None)
            .unwrap()
            .rows
            .iter()
            .map(|row| row["path"].as_str().unwrap().to_owned())
            .collect();
        paths.sort();
        paths
    };
    let both = ["/synthetic/Résumé.md", "/synthetic/resume.md"];
    assert_eq!(paths("files where path:resume"), both);
    assert_eq!(paths("files where path:(resume|résumé)"), both);
    assert_eq!(paths("files where path:RÉSUMÉ"), both);
    assert_eq!(paths("tool_calls where path:RÉSUMÉ"), both[..1]);
    assert_eq!(paths("tool_calls where path:resume"), both[1..]);
    for unit in ["files", "tool_calls"] {
        assert_eq!(
            paths(&format!("{unit} where path:i\u{307}st")),
            ["/synthetic/İST.md"]
        );
        assert_eq!(paths(&format!("{unit} where path:\"md\"")).len(), 3);
        assert_eq!(paths(&format!("{unit} where NOT path:synthetic")).len(), 0);
    }
}

/// All the tools are named Bash. Filtering on the name reads the calls
/// themselves while keeping the default path and script rules.
#[test]
fn grouped_calls_match_the_rows_through_visibility_replacement_and_pending_work() {
    use crate::fixture::writer::{bash, message, shell_block};
    use polylogue_model::{Reference, user::UserWrite};
    use serde_json::json;

    fn compare(f: &WriterArchive, total: u64) {
        let pool = f.reads().unwrap();
        let reader = pool.reader().unwrap();
        let groups = |filter: &str, transform: &str| {
            let mut rows = group_rows(&reader, &format!("tool_calls {filter} | {transform}"));
            rows.sort_by_key(ToString::to_string);
            rows
        };
        assert_eq!(groups("", "count")[0]["count"], total);
        // A code cell counts until the commands it ran take its place.
        assert_eq!(
            groups("where command:run", "count"),
            groups("where command:run idx >= 0", "count")
        );
        for transform in [
            "group by tool, outcome",
            "group by origin, tool | count",
            "group by session.model as used, tool",
            "count",
        ] {
            for (fast, ordinary) in [
                ("", "where tool:Bash"),
                ("where outcome:error", "where tool:Bash outcome:error"),
                (
                    "where origin:claude-code",
                    "where tool:Bash origin:claude-code",
                ),
            ] {
                // A condition on the call block position always reads individual calls.
                let scan = format!("{ordinary} idx >= 0");
                assert_eq!(
                    groups(ordinary, transform),
                    groups(&scan, transform),
                    "{ordinary} | {transform}"
                );
                assert_eq!(
                    groups(fast, transform),
                    groups(&scan, transform),
                    "{fast} | {transform}"
                );
            }
        }
    }

    let mut f = WriterArchive::new();
    f.write_snapshot("a", bash("a", 1, 1000, "exit 1", false, "error"));
    let mut named = bash("b", 1, 2000, "true", true, "ok");
    named[0].model = Some("named".into());
    named[1].parent = Some(named[0].id.clone());
    let first_result = named[1].id.clone();
    f.write("b", named);
    compare(&f, 2);
    // A hook before the call changes the ordered walk, not its outcome.
    // The later message must survive both the hook and a rejected fold.
    let pk = f.session_pk("claude-code:b");
    let db = f.archive.open_index_read().unwrap();
    let current = |name| crate::summary::is_current(&db, name, pk).unwrap();
    let paused = f.writer.sender().pause_summary_for_test();
    f.events
        .push(hook("claude-code:b", "pre_tool_use", 500, json!({})));
    f.write_underived("b", vec![]);
    paused.wait().unwrap();
    for name in ["tool_counts", "values", "tokens", "triage", "work", "title"] {
        assert!(current(name), "{name}");
    }
    assert!(!current("live"));
    compare(&f, 2);
    f.write_underived(
        "b",
        crate::fixture::writer::prose("b", 30, 3000, "another turn"),
    );
    assert!(!current("tool_counts"));
    f.events
        .push(hook("claude-code:b", "stop", 3500, json!({})));
    f.write_underived("b", vec![]);
    assert!(!current("tool_counts"));
    compare(&f, 2);
    paused.release();
    f.writer.summarize().unwrap();
    assert!(current("tool_counts"));
    compare(&f, 2);
    let hidden = f.note("hidden", None, None, "session:claude-code:b");
    compare(&f, 1);
    f.user(UserWrite::WithdrawAnnotations {
        targets: vec![Reference::parse(&format!("annotation:{hidden}@{hidden}")).unwrap()],
        reason: None,
    })
    .unwrap();
    compare(&f, 2);
    f.write_snapshot("a", bash("a", 1, 1000, "true", true, "ok"));
    compare(&f, 2);
    // Interrupt after a code cell ran a command. Until its reply arrives
    // the cell still counts, and neither call has a known end.
    let mut cell = shell_block("cell", "run");
    let mut command = shell_block("child", "sleep");
    if let Block::ToolCall { action, .. } = &mut cell {
        *action = polylogue_model::ToolAction::Code;
    }
    if let Block::ToolCall { run_by_script, .. } = &mut command {
        *run_by_script = true;
    }
    let mut open = message("open", "b", Role::Assistant, 4000, vec![cell]);
    open.parent = Some(first_result);
    let mut ran = message("ran", "b", Role::Assistant, 4100, vec![command]);
    ran.parent = Some(open.id.clone());
    let branch = ran.id.clone();
    f.mid_parse = true;
    f.write_underived("b", vec![open, ran]);
    compare(&f, 4);
    let window = |f: &WriterArchive| {
        let pool = f.reads().unwrap();
        let reader = pool.reader().unwrap();
        group_rows(
            &reader,
            "tool_calls where since:1970-01-01T00:00:05Z | group by session.model as used",
        )
    };
    assert!(window(&f).is_empty());
    f.restart();
    f.writer.summarize().unwrap();
    compare(&f, 4);
    assert!(window(&f).is_empty());
    // The active reply now excludes both the cell and the sibling branch.
    let mut done = message(
        "done",
        "b",
        Role::User,
        6000,
        vec![
            result_block("child", ToolOutcome::Ok, "ok"),
            result_block("cell", ToolOutcome::Ok, "done"),
        ],
    );
    done.parent = Some(branch.clone());
    let mut other = message(
        "other",
        "b",
        Role::Assistant,
        7000,
        vec![shell_block("other", "pwd")],
    );
    other.parent = Some(branch);
    f.events.push(event(
        "claude-code:b",
        "active_leaf",
        8000,
        Some("claude-code:b-done"),
    ));
    f.write("b", vec![done, other]);
    compare(&f, 3);
    assert_eq!(window(&f), [json!({"used":"named", "count":1})]);
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        group_rows(&reader, "tool_calls | group by session.model as used"),
        [
            json!({"used":"named", "count":2}),
            json!({"used":null, "count":1}),
        ]
    );
}

/// Price and unpriced response count each consult the catalog once per
/// session, even when both aggregates and their evidence read these facts.
#[test]
fn session_aggregates_share_prices_and_preserve_missing_evidence() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut f = WriterArchive::new();
    for (id, models) in [
        (
            "codex:partial",
            &["claude-3-haiku-20240307", "test-unknown"][..],
        ),
        ("codex:unknown", &["test-unknown"][..]),
    ] {
        let start = format!("{id}-prompt");
        let mut messages = vec![prompt(id, &start, 1_000)];
        for (n, model) in models.iter().enumerate() {
            let mut answer = response(&format!("{id}-{n}"), &start, model, 4, 0);
            answer.session = SessionId::parse(id).unwrap();
            messages.push(answer);
        }
        f.write_session(
            Session::new(SessionId::parse(id).unwrap(), SessionKind::Main),
            messages,
        );
    }
    f.writer.summarize().unwrap();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    // Omit SQLITE_DETERMINISTIC to count each visit to the pricing branch.
    let visits = Arc::new(AtomicUsize::new(0));
    let calls = Arc::clone(&visits);
    reader
        .conn()
        .unwrap()
        .create_scalar_function(
            "pl_prices_fit",
            0,
            rusqlite::functions::FunctionFlags::SQLITE_UTF8,
            move |_| {
                calls.fetch_add(1, Ordering::Relaxed);
                Ok(true)
            },
        )
        .unwrap();
    let rows = group_rows(
        &reader,
        "sessions | group by kind | agg sum(cost), avg(cost), share(kind = main) as mains",
    );
    assert_eq!(rows.len(), 1);
    let row = &rows[0];
    assert_eq!(row["count"], 2, "{row}");
    assert_eq!(row["mains"], 1.0, "{row}");
    assert_eq!(row["sum_cost"], 0.000_001, "{row}");
    assert_eq!(row["avg_cost"], row["sum_cost"]);
    assert_eq!(row["unknown_cost"], 1);
    assert_eq!(row["partial_cost"], 1);
    assert_eq!(row["unpriced_cost"], 2);
    assert_eq!(visits.load(Ordering::Relaxed), 4);
}
