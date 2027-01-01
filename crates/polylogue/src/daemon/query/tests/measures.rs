use super::*;

#[test]
fn shell_stages_count_occurrences_calls_and_sessions_in_the_query_population() {
    let mut fx = WriterArchive::new();
    let west = [
        (
            ToolAction::Shell,
            Some("sh -c 'git status && git status; cargo test'"),
            1,
        ),
        (ToolAction::Shell, Some("git -C /work status"), 1),
        (ToolAction::Shell, None, 1),
        (
            ToolAction::Shell,
            Some("for file in *.txt; do cat file; done"),
            1,
        ),
        (ToolAction::FileRead, Some("git gc"), 1),
        (ToolAction::Shell, Some("rg word"), 2),
    ];
    for (id, calls) in [
        ("claude-code:west", west.as_slice()),
        (
            "claude-code:east",
            &[(ToolAction::Shell, Some("git status && cargo test"), 1)],
        ),
        (
            "codex:other",
            &[(ToolAction::Shell, Some("git status && nix build"), 1)],
        ),
    ] {
        // Each call is its response's one block and has no result: its
        // outcome is unknown.
        let messages = calls
            .iter()
            .enumerate()
            .map(|(i, (action, command, day))| {
                let message_id = scoped(id, &format!("{id}-stage-{i}"));
                let mut m = msg(id, &message_id, Role::Assistant, "", at(*day, 12));
                m.blocks = vec![Block::ToolCall {
                    written_text: None,
                    run_by_script: false,
                    call_id: Some(format!("{message_id}-c")),
                    tool: Some(
                        (if *action == ToolAction::Shell {
                            "Bash"
                        } else {
                            "Read"
                        })
                        .into(),
                    ),
                    action: *action,
                    input: Value::Null,
                    command: command.map(Into::into),
                    path: None,
                }];
                m
            })
            .collect();
        fx.write_session(
            session_with(id, SessionKind::Main, None, None, at(1, 12)),
            messages,
        );
    }
    let archive = fx;
    let all = q(&archive, "sessions | measure shell-stages");
    let all = &all["data"];
    assert_eq!(all["shell_calls"], 7);
    assert_eq!(all["calls_without_recognized_stages"], 2);
    assert_eq!(
        all["stages"]["git status"],
        serde_json::json!({"occurrences":5,"calls":4,"sessions":3})
    );
    assert_eq!(all["stages"]["nix build"]["occurrences"], 1);
    assert_eq!(all["stages"]["rg"]["occurrences"], 1);
    let selected = q(
        &archive,
        "sessions where origin:claude-code | measure shell-stages",
    );
    assert_eq!(selected["data"]["shell_calls"], 6);
    assert_eq!(selected["data"]["calls_without_recognized_stages"], 2);
    assert_eq!(
        selected["data"]["stages"],
        serde_json::json!({
            "git status":{"occurrences":4,"calls":3,"sessions":2},
            "cargo test":{"occurrences":2,"calls":2,"sessions":2},
            "rg":{"occurrences":1,"calls":1,"sessions":1}
        })
    );
    let day = q(
        &archive,
        "sessions where since:2026-10-02 until:2026-10-02 | measure shell-stages",
    );
    assert_eq!(day["data"]["shell_calls"], 1);
    assert_eq!(day["data"]["calls_without_recognized_stages"], 0);
    assert_eq!(
        day["data"]["stages"],
        serde_json::json!({"rg":{"occurrences":1,"calls":1,"sessions":1}})
    );
}

pub(super) fn catalog_measures_use_selected_sessions_and_typed_fields(archive: &WriterArchive) {
    // The reader benchmark's date cut precedes Morrow. On the second day
    // the subagent and parent are two physical sessions in one logical root.
    let daily = q(
        archive,
        "sessions where since:2026-06-01 | measure daily:sessions",
    );
    let physical = q(
        archive,
        "sessions where since:2026-06-01 | measure daily:physical_sessions",
    );
    assert_eq!(daily["data"]["days"][1], json!(["2026-10-02", 1]));
    assert_eq!(physical["data"]["days"][1], json!(["2026-10-02", 2]));
    let facets = q(archive, "sessions where since:2026-06-01 | measure facets");
    assert_eq!(facets["data"]["summary"]["selected_sessions"], 6);
    let all = q(archive, "sessions | measure facets:deep");
    let selected = q(
        archive,
        "sessions where origin:claude-code | measure facets:deep",
    );
    assert!(
        selected["data"]["summary"]["selected_sessions"]
            .as_u64()
            .unwrap()
            < all["data"]["summary"]["selected_sessions"]
                .as_u64()
                .unwrap()
    );
    assert!(
        selected["data"]["values"]
            .as_array()
            .unwrap()
            .iter()
            .all(|v| v["idf"].is_null() || v["idf"].is_number())
    );
    let time = q(archive, "sessions where origin:claude-code | measure time");
    assert!(
        time["data"]["sessions"]
            .as_array()
            .unwrap()
            .iter()
            .all(|s| s["session"].as_str().unwrap().starts_with("claude-code:"))
    );
    assert!(
        q(archive, "sessions | measure \"contrast:origin,words\"")["data"]["sessions"].is_array()
    );
    let time = run_q(archive, ask("sessions | measure time:unsupported")).unwrap_err();
    assert_eq!(time.code(), "bad_value");
    assert!(time.message.contains("unsupported"));
    let comparison = run_q(archive, ask("sessions | measure contrast:unsupported")).unwrap_err();
    assert_eq!(comparison.code(), "bad_value");
    let reason = comparison.reason().unwrap();
    assert_eq!(reason.name, "unknown_choice");
    assert_eq!(reason.fields["field"], "contrast");
    assert_eq!(reason.fields["value"], "unsupported");
}

#[test]
fn outlook_setting_method_and_integer_money_reach_the_public_query() {
    let archive = morrow();
    archive.setting("plan.example",r#"{"name":"max-20x","origin":"claude-code","cycle_anchor_day":1,"price_nusd":200000000000,"budget":{"population":"responses","unit":"input_tokens","amount":1000000,"overage_rate_nusd_per_unit":null}}"#);
    let answer = q(
        &archive,
        "sessions | measure outlook:example:trailing-7d-mean",
    );
    assert_eq!(answer["data"]["projection_method"], "trailing-7d-mean");
    assert_eq!(answer["data"]["trailing_observed_days"], 7);
    assert_eq!(answer["data"]["estimate"], true);
    assert_eq!(
        answer["data"]["segments"][0]["plan"]["price_nusd"],
        200_000_000_000_i64
    );
    assert_eq!(
        q(&archive, "sessions | measure outlook:missing")["data"]["reason"],
        "plan_not_configured"
    );
    assert_eq!(
        q(&archive, "sessions | measure outlook")["data"]["reason"],
        "provider_required"
    );
}

pub(super) fn time_comparison_and_facets_page_with_the_query_cursor(archive: &WriterArchive) {
    for (text, field) in [
        ("sessions | sort by id | measure time", "sessions"),
        ("sessions | sort by id | measure contrast", "sessions"),
        ("sessions | measure facets:deep", "values"),
    ] {
        let mut cursor = None::<String>;
        let mut ids = std::collections::BTreeSet::new();
        let count = loop {
            let mut request = ask(text);
            request.page_size = Some(1);
            request.cursor = cursor.as_deref();
            let page = run_q(archive, request).unwrap();
            let rows = page["data"][field].as_array().unwrap();
            assert!(rows.len() <= 1);
            for row in rows {
                let id = if field == "values" {
                    format!("{}:{}", row["family"], row["value"])
                } else {
                    row["session"].as_str().unwrap().to_owned()
                };
                assert!(ids.insert(id));
            }
            match page["next"].as_str() {
                Some(next) => {
                    cursor = Some(next.into());
                }
                None => break page["count"].as_u64().unwrap(),
            }
        };
        assert_eq!(ids.len() as u64, count);
        assert!(count > 1);
    }
}

pub(super) fn facets_use_the_selection_units_default_population(archive: &WriterArchive) {
    let ordinary = q(archive, "sessions");
    let facets = q(archive, "sessions | measure facets");
    assert_eq!(
        facets["data"]["summary"]["selected_sessions"],
        ordinary["count"]
    );
    assert_eq!(
        facets["data"]["summary"]["global_sessions"],
        ordinary["count"]
    );
    let subagents = q(archive, "sessions where kind:subagent | measure facets");
    assert!(
        subagents["data"]["summary"]["global_sessions"]
            .as_u64()
            .unwrap()
            > ordinary["count"].as_u64().unwrap()
    );
    let empty = q(archive, "sessions where id:absent | measure facets");
    assert_eq!(empty["data"]["summary"]["outcome"], "empty");
    assert!(
        empty["data"]["values"]
            .as_array()
            .unwrap()
            .iter()
            .all(|v| v["selected_count"] == 0)
    );
}

/// The archive's logical sessions are #1, #2 with its subagent #3 and
/// independent #4, #5 with its fork #6, #7 and #8 (examples/morrow/FACTS.md).
pub(super) fn facet_counts_count_logical_sessions(archive: &WriterArchive) {
    let count = |query: &str, family: &str, value: &str| {
        let facets = q(archive, query);
        let row = facets["data"]["values"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["family"] == family && row["value"] == value)
            .unwrap_or_else(|| panic!("no {family} {value} in {facets}"))
            .clone();
        (row["selected_count"].clone(), row["global_count"].clone())
    };
    // #1 and the work of #2, #3 and #4 are three claude-code logical sessions.
    assert_eq!(
        count(
            "sessions | measure facets:origins",
            "origins",
            "claude-code"
        ),
        (3.into(), 3.into())
    );
    assert_eq!(
        count("sessions | measure facets:origins", "origins", "codex"),
        (1.into(), 1.into())
    );
    // Subagent #3 alone answers with this model; its logical session is #2's.
    assert_eq!(
        count(
            "sessions | measure facets:models",
            "models",
            "claude-opus-5-5"
        ),
        (1.into(), 1.into())
    );
    // A physical listing counts each physical session itself.
    let physical = q(archive, "sessions where physical:true origin:claude-code");
    assert!(physical["count"].as_u64().unwrap() > 2);
    assert_eq!(
        count(
            "sessions where physical:true | measure facets:origins",
            "origins",
            "claude-code"
        )
        .0,
        physical["count"]
    );
}

pub(super) fn paged_measures_preserve_query_order_when_display_fields_omit_the_id(
    archive: &WriterArchive,
) {
    let mut request = ask("sessions | sort by id desc");
    request.page_size = Some(2);
    let ordinary = run_q(archive, request).unwrap();
    let expected: Vec<_> = ordinary["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_str().unwrap())
        .collect();
    let fields = vec!["title".into()];
    for name in ["time", "contrast"] {
        let text = format!("sessions | sort by id desc | measure {name}");
        let mut request = ask(&text);
        request.page_size = Some(2);
        request.fields = &fields;
        let measured = run_q(archive, request).unwrap();
        let ids: Vec<_> = measured["data"]["sessions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["session"].as_str().unwrap())
            .collect();
        assert_eq!(ids, expected, "{name}");
    }
}

pub(super) fn comparisons_keep_whole_selection_differences_on_every_page(archive: &WriterArchive) {
    let text = "sessions | sort by id | measure \"contrast:origin,words,wall_span\"";
    let mut request = ask(text);
    request.page_size = Some(1);
    let first = run_q(archive, request).unwrap();
    assert!(
        first["data"]["varies"]
            .as_array()
            .unwrap()
            .contains(&json!("origin"))
    );
    let mut request = ask(text);
    request.page_size = Some(1);
    request.cursor = first["next"].as_str();
    let next = run_q(archive, request).unwrap();
    assert_eq!(first["data"]["varies"], next["data"]["varies"]);
    assert_eq!(first["data"]["unknown"], next["data"]["unknown"]);
}

#[test]
fn measures_over_near_ranked_sessions_keep_page_counts() {
    let archive = morrow();
    archive.writer.summarize().unwrap();
    let vectors = vectors_for(&archive, |_| true);
    let near = |_: &str, _| Ok(std::sync::Arc::clone(&vectors));
    for (name, field) in [
        ("time", "sessions"),
        ("contrast", "sessions"),
        ("facets", "values"),
    ] {
        let text = format!("sessions where similar:\"synthetic ranking\" | measure {name}");
        let mut request = ask(&text);
        request.embeddings = true;
        request.near = Some(&near);
        request.page_size = Some(1);
        let answer = run_q(&archive, request).unwrap();
        assert!(answer["count"].as_u64().unwrap() > 1);
        assert_eq!(answer["data"][field].as_array().unwrap().len(), 1);
        let mut request = ask(&text);
        request.embeddings = true;
        request.near = Some(&near);
        request.page_size = Some(1);
        request.cursor = answer["next"].as_str();
        let next = run_q(&archive, request).unwrap();
        assert_eq!(next["count"], answer["count"]);
        assert_eq!(next["data"][field].as_array().unwrap().len(), 1);
    }
}

pub(super) fn stored_time_matches_morrow_after_the_real_loop(pool: &polylogue_store::ReadPool) {
    let reader = pool.reader().unwrap();
    let query =
        r#"sessions where id:"claude-code:7f3a2c10-0002-4000-8000-000000000002" | measure time"#;
    let answer = run(&reader, ask(query)).unwrap();
    let time = &answer["data"]["sessions"][0];
    assert_eq!(time["span"]["wall_ms"], 4_500_000);
    assert_eq!(time["span"]["clustered_ms"], 3_720_000);
    assert_eq!(time["span"]["tool_union_ms"], 1_704_000);
    assert_eq!(time["span"]["tool_sum_ms"], 3_434_000);
    let parties = time["parties"].as_array().unwrap();
    let party = |name: &str| {
        parties
            .iter()
            .filter(|l| l["party"] == name)
            .map(|l| l["ms"].as_i64().unwrap())
            .sum::<i64>()
    };
    assert_eq!(
        (
            party("tool"),
            party("model"),
            party("human"),
            party("unattributed")
        ),
        (1_704_000, 2_348_000, 448_000, 0)
    );
}

pub(super) fn clustered_fields_print_the_parameter_in_query_output(archive: &WriterArchive) {
    let result = q(archive, "sessions | agg p50(clustered_time)");
    assert!(
        result["notes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|n| n.as_str().is_some_and(|n| n.contains("5-minute gap")))
    );
    let printed = crate::print::query(
        &serde_json::from_value(super::document(
            archive,
            "sessions | agg p50(clustered_time)",
        ))
        .unwrap(),
        command_surface::TextStyle::Plain,
    );
    assert!(printed.contains("5-minute gap"));
}

#[test]
fn default_comparisons_report_unmeasured_calls() {
    use crate::test_daemon::archives::{WriterArchive, bash};
    let mut archive = WriterArchive::new();
    let mut measured = bash("tool-times", 1, 0, "cargo test", true, "ok");
    measured[1].at = polylogue_model::Timestamp::from_unix_ms(120);
    let mut unmeasured = bash("tool-times", 2, 180, "cargo build", true, "ok");
    unmeasured[1].at = polylogue_model::Timestamp::from_unix_ms(180);
    measured.extend(unmeasured);
    archive.write("tool-times", measured);
    let pool = polylogue_store::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let answer = run(&reader, ask("sessions | measure contrast")).unwrap();
    assert_eq!(answer["data"]["sessions"][0]["values"]["tool_untimed"], 1);
}

pub(super) fn sessions_day_includes_subagent_usage(archive: &WriterArchive) {
    // #2 on Oct 2 spawned subagent #3, the only session that used
    // claude-opus-5-5: the day's usage over main sessions includes it.
    let v = q(
        archive,
        "sessions where since:2026-10-02 until:2026-10-02 | measure usage",
    );
    let models: Vec<&str> = v["data"]["by_model"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["model"].as_str())
        .collect();
    assert!(models.contains(&"claude-opus-5-5"), "{v}");
    assert_eq!(
        ids(&q(archive, "since:2026-10-02 until:2026-10-02")),
        ["#2"]
    );
}

#[test]
fn usage_window_excludes_responses_outside() {
    let mut archive = morrow();
    let day = "sessions where since:2026-10-01 until:2026-10-01 | measure usage";
    let before = q(&archive, day);
    // A response in #1 on the next day: #1 is still selected (its recorded
    // activity is Oct 1), and the response stays out of Oct 1's figures.
    let one = "claude-code:7f3a2c10-0001-4000-8000-000000000001";
    archive.write_session(
        session_with(
            one,
            SessionKind::Main,
            Some("/home/op/morrow"),
            None,
            at(1, 9),
        ),
        vec![priced(
            msg(
                one,
                &scoped(one, "m1late"),
                Role::Assistant,
                "late",
                at(2, 10),
            ),
            HAIKU,
            990_000_000,
        )],
    );
    let after = q(&archive, day);
    assert_eq!(
        after["data"]["known_response_messages"],
        before["data"]["known_response_messages"]
    );
    assert_eq!(after["data"]["api_cost"], before["data"]["api_cost"]);
    // The whole archive does count it.
    let all = q(&archive, "sessions | measure usage");
    assert!(
        all["data"]["known_response_messages"].as_u64().unwrap()
            > after["data"]["known_response_messages"].as_u64().unwrap()
    );
}

#[test]
fn usage_equals_sum_across_surfaces() {
    let mut archive = morrow();
    // A priced response on an abandoned branch is still one of the
    // session's own responses: #1's active leaf is its last answer, which
    // no other message leads to. A fork that repeats that response shows a
    // copy of it, which is not the fork's own response and is counted once.
    let one = "claude-code:7f3a2c10-0001-4000-8000-000000000001";
    let branch = scoped(one, "m1branch");
    archive.events.push(event(
        one,
        "active_leaf",
        at(1, 14).unwrap(),
        Some(&scoped(one, "c1000000-0000-4000-8000-000000000012")),
    ));
    let response = priced(
        msg(one, &branch, Role::Assistant, "another answer", at(1, 13)),
        HAIKU,
        70_000_000,
    );
    archive.write_session(
        session_with(
            one,
            SessionKind::Main,
            Some("/home/op/morrow"),
            None,
            at(1, 9),
        ),
        vec![response.clone()],
    );
    let copy = "claude-code:7f3a2c10-0001-copy";
    archive.links.push(link(LinkKind::Fork, one, copy));
    archive.write_session(
        session_with(copy, SessionKind::Main, None, None, at(1, 13)),
        vec![response],
    );
    // Measures write money as `{"nusd": N, "usd": D}`, `contrast` as
    // nano-dollars and query columns as dollars; all compared in nano-dollars.
    // One day's sessions, #1 alone, which spawned no subagent: usage adds
    // spawned sessions' responses to the sessions that spawned them.
    let day = "sessions where since:2026-10-01 until:2026-10-01";
    let measured = q(&archive, &format!("{day} | measure usage"));
    let usage = measured["data"]["api_cost"]["known"]["nusd"]
        .as_i64()
        .unwrap_or_else(|| panic!("{measured}"));
    let summed = q(&archive, &format!("{day} | agg sum(cost)"));
    let field = summed["rows"][0]["sum_cost"]
        .as_f64()
        .map(|usd| (usd * 1e9).round() as i64)
        .unwrap_or_else(|| panic!("{summed}"));
    let compared: i64 =
        q(&archive, &format!("{day} | measure contrast:cost_nusd"))["data"]["sessions"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|s| s["values"]["cost_nusd"].as_i64())
            .sum();
    // #1 at catalog rates: 12 + 450 + 75 + 500 milli-dollars, plus 70.
    assert_eq!(field, 1_107_000_000, "{summed}");
    assert_eq!((field, compared), (usage, usage));
}

#[test]
fn measured_population_same_with_and_without_conditions() {
    let archive = morrow();
    archive.writer.summarize().unwrap();
    let conditioned = "sessions where origin:claude-code | measure usage";
    let before = q(&archive, conditioned);
    archive.note(
        "hidden",
        None,
        None,
        "session:claude-code:7f3a2c10-0002-4000-8000-000000000002",
    );
    // Hiding is a display preference: the measured population stays, with
    // or without conditions, and says how many hidden sessions it includes.
    let after = q(&archive, conditioned);
    let everything = q(&archive, "sessions | measure usage");
    assert_eq!(before["data"]["hidden_sessions"], 0);
    assert_eq!(after["data"]["hidden_sessions"], 1);
    assert_eq!(everything["data"]["hidden_sessions"], 1);
    for field in ["known_response_messages", "api_cost", "tokens"] {
        assert_eq!(after["data"][field], before["data"][field], "{field}");
    }
}

#[test]
fn usage_includes_continuation_once() {
    let w = logical_work();
    let usage = q(&w, "sessions where cwd:/w/c | measure usage");
    assert_eq!(usage["data"]["known_response_messages"], 5);
    // Explicitly selecting both a root and its child still counts own responses once.
    let explicit = q(
        &w,
        "sessions where physical:true (cwd:/w/a OR cwd:/w/c) | measure usage",
    );
    assert_eq!(explicit["data"]["known_response_messages"], 5);
    let day = q(
        &w,
        "sessions where cwd:/w/c since:2026-10-03 until:2026-10-03 | measure usage",
    );
    assert_eq!(day["data"]["known_response_messages"], 1);
}

#[test]
fn failing_measure_keeps_array_data_and_prints_in_the_resolved_day_zone() {
    let mut w = morrow();
    let session_id = "claude-code:unresolved";
    w.write_session(
        session_with(
            session_id,
            SessionKind::Main,
            Some("/home/op/morrow"),
            Some("https://github.com/op/morrow"),
            at(6, 16),
        ),
        call_turn(
            session_id,
            "claude-code:unresolved-call",
            at(6, 16),
            ("Bash", Some("cargo test -p unresolved"), None),
            Some(1),
            "FAILED",
        ),
    );
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut request = ask("sessions | measure failing");
    request.context = fixture_context(OCT1 + 7 * DAY, "Europe/Warsaw", 0);
    let answer = crate::daemon::query::run(&reader, request).unwrap();
    let crate::protocol::query::Answer::Measure(measure) = &answer.value else {
        panic!("expected a measurement");
    };
    assert!(measure.data.is_array());
    assert!(!measure.data.as_array().unwrap().is_empty());
    assert_eq!(measure.resolved.context.clock.day.zone, "Europe/Warsaw");
    let text = crate::print::query(&answer.value, command_surface::TextStyle::Plain);
    assert!(text.contains("+02:00"), "{text}");
}

/// The responses `| measure responses` lists are the ones `usage` sums:
/// the same count and known cost, in time order, inside the day's bounds.
pub(super) fn responses_are_the_rows_behind_usage(archive: &WriterArchive) {
    for selection in [
        "sessions",
        "sessions where since:2026-10-02 until:2026-10-02",
        "origin:claude-code",
    ] {
        let usage = q(archive, &format!("{selection} | measure usage"));
        let listed = q(archive, &format!("{selection} | measure responses"));
        assert!(listed["next"].is_null(), "{listed}");
        let rows = listed["data"]["responses"].as_array().unwrap();
        assert_eq!(
            rows.len() as u64,
            usage["data"]["known_response_messages"].as_u64().unwrap(),
            "{selection}: {listed}"
        );
        let known: i64 = rows.iter().filter_map(|r| r["cost"]["nusd"].as_i64()).sum();
        assert_eq!(
            Some(known),
            usage["data"]["api_cost"]["known"]["nusd"].as_i64(),
            "{selection}"
        );
        let times: Vec<i64> = rows.iter().map(|r| r["at"].as_i64().unwrap()).collect();
        assert!(
            times.windows(2).all(|w| w[0] <= w[1]),
            "{selection}: {times:?}"
        );
    }
    // Oct 2 is #2 and its subagent #3, the only session that used
    // claude-opus-5-5.
    let day = "sessions where since:2026-10-02 until:2026-10-02";
    let opus = q(
        archive,
        &format!("{day} | measure responses:claude-opus-5-5"),
    );
    let rows = opus["data"]["responses"].as_array().unwrap();
    assert!(!rows.is_empty());
    assert!(rows.iter().all(|r| r["model"] == "claude-opus-5-5"
        && r["session"].as_str().unwrap().contains("agent-a7f3")));
    // Oct 7 is #8, whose two responses record no model.
    let unknown = q(
        archive,
        "sessions where since:2026-10-07 until:2026-10-07 | measure responses:unknown",
    );
    let unknown = unknown["data"]["responses"].as_array().unwrap();
    assert_eq!(
        unknown
            .iter()
            .map(|r| (r["id"].as_str().unwrap(), r["model"].is_null()))
            .collect::<Vec<_>>(),
        [
            ("claude-ai:0b9d4e6c-0008-4000-8000-000000000002", true),
            ("claude-ai:0b9d4e6c-0008-4000-8000-000000000004", true)
        ]
    );
}

#[test]
fn pending_measures_use_distinct_selected_sessions_before_paging() {
    let mut archive = WriterArchive::new();
    for id in ["codex:a", "codex:b"] {
        archive.write_session(
            session(id),
            vec![msg(id, &format!("{id}-first"), Role::User, "one", Some(0))],
        );
    }
    let pause = archive.writer.sender().pause_summary_for_test();
    for id in ["codex:a", "codex:b"] {
        archive.write_from_underived(
            &format!("append-{}", &id[6..]),
            session(id),
            vec![msg(
                id,
                &format!("{id}-next"),
                Role::Assistant,
                "two three",
                Some(60_000),
            )],
        );
    }
    pause.wait().unwrap();
    for measure in [r#""contrast:words,wall_span""#, "time"] {
        let text = format!(
            "sessions | fields id as label,origin as id | sort by label desc | measure {measure}"
        );
        for size in [1, 2] {
            let mut cursor = None::<String>;
            let mut seen = vec![];
            loop {
                let mut request = ask(&text);
                request.page_size = Some(size);
                request.cursor = cursor.as_deref();
                let page = run_q(&archive, request).unwrap();
                assert_eq!(page["count"], 2);
                let data = &page["data"];
                assert_eq!(data["pending"], 2);
                for row in data["sessions"].as_array().unwrap() {
                    seen.push(row["session"].clone());
                    if measure == "time" {
                        assert!(row["span"].is_null());
                        assert_eq!(row["computed_at_read"], false);
                    } else {
                        assert_eq!(row["pending"], true);
                        assert_eq!(row["values"], json!({"words":null,"wall_span":null}));
                        assert_eq!(data["unknown"], json!({"words":2,"wall_span":2}));
                        assert_eq!(data["varies"], json!([]));
                    }
                }
                cursor = page["next"].as_str().map(str::to_owned);
                if cursor.is_none() {
                    break;
                }
            }
            assert_eq!(seen, [json!("codex:b"), json!("codex:a")]);
        }
        let one = q(
            &archive,
            &format!("sessions | sort by id | first 1 | measure {measure}"),
        );
        let data = &one["data"];
        assert_eq!(data["pending"], 0);
        let row = &data["sessions"][0];
        assert_eq!(row["session"], "codex:a");
        if measure == "time" {
            assert_eq!(row["span"]["wall_ms"], 60_000);
            assert_eq!(row["computed_at_read"], true);
        } else {
            assert_eq!(row["values"], json!({"words":3,"wall_span":60_000}));
            assert_eq!(data["unknown"], json!({"words":0,"wall_span":0}));
        }
    }
    pause.release();
}

#[test]
fn facet_pages_keep_the_window_and_default_population_on_one_cut() {
    let archive = logical_work();
    archive.writer.summarize().unwrap();
    let text = "sessions where physical:true | fields id as label | sort by label | first 1 | measure facets:deep";
    let all = q(&archive, text);
    let summary = &all["data"]["summary"];
    assert_eq!(summary["selected_sessions"], 1);
    assert_eq!(summary["global_sessions"], 6);
    let mut request = ask(text);
    request.page_size = Some(1);
    let first = run_q(&archive, request).unwrap();
    assert_eq!(&first["data"]["summary"], summary);
    assert_eq!(first["data"]["values"][0], all["data"]["values"][0]);
    assert_eq!(first["count"], all["count"]);
    let cursor = first["next"].as_str().unwrap();
    let mut request = ask(text);
    request.page_size = Some(1);
    request.cursor = Some(cursor);
    let second = run_q(&archive, request.clone()).unwrap();
    assert_eq!(&second["data"]["summary"], summary);
    assert_eq!(second["data"]["values"][0], all["data"]["values"][1]);
    archive.note("tag", Some("later"), None, "session:codex:work-root");
    assert_eq!(run_q(&archive, request).unwrap_err().code(), "stale_cursor");
}

#[test]
fn measured_windows_include_hidden_roots_and_expand_descendants_once() {
    let archive = logical_work();
    archive.note("hidden", None, None, "session:codex:work-root");
    let base = "sessions where cwd:/w/a | sort by id | first 1";
    assert_eq!(q(&archive, base)["count"], 0);
    let usage = q(&archive, &format!("{base} | measure usage"));
    assert_eq!(usage["data"]["known_response_messages"], 5);
    assert_eq!(usage["data"]["hidden_sessions"], 1);
    let replies = q(&archive, &format!("{base} | measure responses"));
    assert_eq!(replies["count"], 5);
    assert_eq!(replies["data"]["responses"].as_array().unwrap().len(), 5);
    assert!(run_q(&archive, ask("sessions | first 1 | measure quota")).is_err());
}

/// A root and its subagent are active over the same minutes: the logical
/// session's time counts each moment once and names the overlap, and a
/// session with one timed message is untimed, not zero.
#[test]
fn concurrent_members_count_their_shared_time_once() {
    use crate::test_daemon::archives::{at, msg, session_with};
    use polylogue_model::{LinkKind, Role, SessionKind};
    let mut w = crate::test_daemon::archives::WriterArchive::new();
    w.links.push(crate::test_daemon::archives::link(
        LinkKind::Spawn,
        "codex:busy-root",
        "codex:busy-child",
    ));
    let minute = 60_000;
    for (id, kind, offset) in [
        ("codex:busy-root", SessionKind::Main, 0),
        ("codex:busy-child", SessionKind::Subagent, minute),
    ] {
        let start = at(1, 10).unwrap() + offset;
        w.write_session(
            session_with(id, kind, Some("/w/busy"), None, Some(start)),
            [0, 2, 4]
                .into_iter()
                .map(|m| {
                    let role = if m == 2 { Role::Assistant } else { Role::User };
                    msg(
                        id,
                        &format!("{id}:{m}"),
                        role,
                        "busy",
                        Some(start + m * minute),
                    )
                })
                .collect(),
        );
    }
    w.write_session(
        session_with(
            "codex:once",
            SessionKind::Main,
            Some("/w/once"),
            None,
            at(1, 9),
        ),
        vec![msg(
            "codex:once",
            "codex:once:0",
            Role::User,
            "once",
            at(1, 9),
        )],
    );
    w.writer.summarize().unwrap();
    let time = q(&w, "sessions | measure time");
    let together = time["data"]["together"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["session"] == "codex:busy-root")
        .unwrap();
    // Root 10:00-10:04 and child 10:01-10:05: five minutes, not eight.
    assert_eq!(together["active_ms"], 5 * minute, "{together}");
    assert_eq!(together["summed_ms"], 8 * minute);
    assert_eq!(together["overlap_ms"], 3 * minute);
    assert_eq!(together["members_timed"], 2);
    let once = &time["data"]["together"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["session"] == "codex:once")
        .unwrap()
        .clone();
    assert_eq!(once["members_untimed"], 1);
    assert_eq!(once["active_ms"], 0);
}

#[test]
fn latest_keeps_the_measurement_window() {
    // The newest session has a response before the window and one inside.
    const S: &str = "claude-code:latest-window";
    let archive = written(vec![(
        session_with(S, SessionKind::Main, None, None, at(1, 9)),
        vec![
            priced(
                msg(S, "claude-code:early", Role::Assistant, "early", at(1, 9)),
                HAIKU,
                100 * 250,
            ),
            priced(
                msg(S, "claude-code:late", Role::Assistant, "late", at(1, 11)),
                HAIKU,
                10 * 250,
            ),
        ],
    )]);
    let window = "since:2026-10-01T10:00:00Z until:2026-10-01T23:00:00Z";
    let plain = q(
        &archive,
        &format!("sessions where {window} | measure usage"),
    );
    let latest = q(
        &archive,
        &format!("sessions where latest {window} | measure usage"),
    );
    assert_eq!(plain["data"]["known_response_messages"], 1, "{plain}");
    assert_eq!(
        latest["data"]["known_response_messages"], plain["data"]["known_response_messages"],
        "{latest}"
    );
    assert_eq!(latest["data"]["api_cost"], plain["data"]["api_cost"]);
}

#[test]
fn ranking_reads_only_the_selected_dimension_and_offers_both_choices() {
    use polylogue_model::{
        Reference,
        annotation::{AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink},
        user::UserWrite,
    };
    let archive = WriterArchive::new();
    for dimension in ["correctness", "length"] {
        archive
            .user(UserWrite::Assert {
                annotations: vec![NewAnnotation {
                    kind: AnnotationKind::Comparison,
                    key: Some(dimension.into()),
                    value: Some(serde_json::json!({"verdict":"tie"})),
                    valid_until: None,
                    links: ["session:codex:first", "session:codex:second"]
                        .into_iter()
                        .map(|name| NewAnnotationLink {
                            role: LinkRole::About,
                            reference: Reference::parse(name).unwrap(),
                        })
                        .collect(),
                }],
            })
            .unwrap();
    }
    let result = q(
        &archive,
        "annotations where kind:comparison on:correctness | measure ranking",
    );
    let dimensions = result["data"]["dimensions"].as_array().unwrap();
    assert_eq!(dimensions.len(), 1);
    let group = &dimensions[0]["groups"][0];
    assert_eq!(group["rows"][0]["win_rate"], 0.5);
    let lines = group["uncertain"][0]["judge"].as_array().unwrap();
    assert_eq!(lines.len(), 3);
    for line in lines {
        assert!(line.as_str().unwrap().contains("correctness"));
    }
}

#[test]
fn agreement_counts_denominator_and_exclusions() {
    use polylogue_model::{
        Reference,
        annotation::{AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink},
        user::UserWrite,
    };
    use serde_json::json;
    let archive = WriterArchive::new();
    let write = |kind, key: Option<&str>, value, links| {
        let id = archive
            .user(UserWrite::Assert {
                annotations: vec![NewAnnotation {
                    kind,
                    key: key.map(str::to_owned),
                    value,
                    valid_until: None,
                    links,
                }],
            })
            .unwrap();
        Reference::parse(&format!("annotation:{id}@{id}")).unwrap()
    };
    write(
        AnnotationKind::Field,
        Some("review/clear"),
        Some(json!({"type":"bool","on":["messages"],"instruction":"Is it clear?"})),
        vec![],
    );
    let about = |n: usize| {
        vec![NewAnnotationLink {
            role: LinkRole::About,
            reference: Reference::parse(&format!("message:codex:item{n}")).unwrap(),
        }]
    };
    for (n, verdict) in [
        Some("accepted"),
        Some("rejected"),
        Some("deferred"),
        None,
        None,
    ]
    .into_iter()
    .enumerate()
    {
        let value = if n == 4 {
            json!({"abstain":"no evidence"})
        } else {
            json!({"value":true})
        };
        let answer = write(
            AnnotationKind::Value,
            Some("review/clear"),
            Some(value),
            about(n),
        );
        if let Some(verdict) = verdict {
            write(
                AnnotationKind::Judgment,
                Some(verdict),
                None,
                vec![NewAnnotationLink {
                    role: LinkRole::About,
                    reference: answer,
                }],
            );
        }
    }
    let result = q(&archive, "annotations where kind:value | measure agreement");
    let overall = &result["data"]["overall"];
    assert_eq!(overall["compared"], 2);
    assert_eq!(overall["excluded"], 3);
    assert_eq!(overall["agreement"], 0.5);
    assert_eq!(result["data"]["fields"]["review/clear"]["excluded"], 3);
}

#[test]
fn survival_options_match_previous_measures() {
    let archive = morrow();
    archive.writer.summarize().unwrap();
    let turns = q(&archive, "sessions | measure survival:turns");
    let minutes = q(&archive, "sessions | measure survival");
    assert_eq!(turns["data"]["unit"], "human prompts");
    assert_eq!(minutes["data"]["unit"], "minutes");
    assert_eq!(turns["data"]["events"], minutes["data"]["events"]);
    assert_eq!(turns["data"]["censored"], minutes["data"]["censored"]);
    assert!(run_q(&archive, ask("sessions | measure survival:unknown")).is_err());
}

#[test]
fn window_summary_buckets_runs_and_dense_bands() {
    let archive = polylogue_testkit::Morrow::build(polylogue_testkit::MorrowSet::Main);
    let pool = archive.reads();
    let reader = pool.reader().unwrap();
    let answer=run(&reader,ask(r#"sessions where id:"claude-code:7f3a2c10-0002-4000-8000-000000000002" | measure time:hour"#)).unwrap();
    let window = &answer["data"]["window"];
    let buckets = window["buckets"].as_array().unwrap();
    assert!(buckets.len() >= 2);
    assert!(
        buckets
            .windows(2)
            .all(|pair| pair[0]["end"] == pair[1]["start"])
    );
    assert_eq!(
        buckets
            .iter()
            .flat_map(|b| b["milliseconds"].as_object().unwrap().values())
            .map(|v| v.as_i64().unwrap())
            .sum::<i64>(),
        4500000
    );
    assert!(!window["runs"].as_array().unwrap().is_empty());
    assert!(!window["densest"].as_array().unwrap().is_empty());
    let tools = window["lanes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|l| l["party"] == "tool")
        .unwrap();
    assert_eq!(tools["overlap_ms"], 1730000);
}
