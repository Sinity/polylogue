use super::*;

fn counters(input: u64, output: u64) -> Json {
    json!({"input_tokens": input, "cached_input_tokens": 0,
        "output_tokens": output, "reasoning_output_tokens": 0, "total_tokens": input+output})
}
fn count(o: u64, total: Json, last: Json) -> Json {
    env(
        o,
        "event_msg",
        json!({"type":"token_count", "info":{
        "total_token_usage":total, "last_token_usage":last}, "rate_limits":null}),
    )
}
fn item(o: u64, id: &str, ty: &str) -> Json {
    let p = match ty {
        "reasoning" => {
            json!({"id":id,"type":ty,"summary":[{"type":"summary_text","text":"synthetic thought"}]})
        }
        "function_call" => {
            json!({"id":id,"type":ty,"call_id":id,"name":"synthetic_tool","arguments":"{}"})
        }
        _ => {
            json!({"id":id,"type":"function_call_output","call_id":id,"output":"synthetic output"})
        }
    };
    env(o, "response_item", p)
}

#[test]
fn identical_rollouts_cannot_distinguish_one_response_from_a_retry() {
    // Producer OutputItemDone persists rA before a stream can fail. A retry
    // can persist rB+cB; the saved success trace is identical to one response.
    let trace = vec![
        meta(json!({})),
        item(2, "rA", "reasoning"),
        item(3, "rB", "reasoning"),
        item(4, "cB", "function_call"),
        item(5, "cB-result", "result"),
        count(6, counters(10, 2), counters(10, 2)),
    ];
    let step = run(&rollout(), &mut ParserState::default(), &jsonl(&trace), 0).unwrap();
    let reports = reports(&step);
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].measured_completion, Some(true));
    assert_eq!(reports[0].response, None);
    let messages = final_messages(&[step]);
    for id in ["rA", "rB", "cB"] {
        let m = messages
            .iter()
            .find(|m| m.id.native().as_str() == id)
            .unwrap();
        assert_eq!(m.production.response_boundary_unknown, Some(true));
        assert!(m.usage.is_empty());
    }
}

#[test]
fn tools_or_absent_items_do_not_drop_usage_or_poison_the_next_delta() {
    let trace = vec![
        meta(json!({})),
        count(2, counters(10, 2), counters(10, 2)),
        item(3, "call1", "function_call"),
        item(4, "call2", "function_call"),
        item(5, "call1-out", "result"),
        item(6, "call2-out", "result"),
        count(7, counters(30, 5), counters(20, 3)),
    ];
    let step = run(&rollout(), &mut ParserState::default(), &jsonl(&trace), 0).unwrap();
    let r = reports(&step);
    assert_eq!(r.len(), 2);
    assert!(
        r.iter()
            .all(|r| r.measured_completion == Some(true) && r.response.is_none())
    );
    assert_eq!(r[0].usage.input, Some(10));
    assert_eq!(r[1].usage.input, Some(20));
}

#[test]
fn repeated_rate_only_recomputed_and_full_context_reports_are_not_completions() {
    let mut trace = vec![
        meta(json!({})),
        count(2, counters(10, 2), counters(10, 2)),
        count(3, counters(10, 2), counters(10, 2)),
        env(
            4,
            "event_msg",
            json!({"type":"token_count","info":null,"rate_limits":{
            "primary":{"window_minutes":300,"used_percent":12.0,"resets_in_seconds":60}}}),
        ),
    ];
    let mut context = counters(0, 0);
    context["total_tokens"] = json!(500);
    trace.push(count(5, counters(10, 2), context.clone()));
    trace.push(count(6, counters(30, 5), counters(20, 3)));
    trace.push(count(7, context.clone(), context));
    trace.push(count(8, counters(0, 0), counters(0, 0)));
    let step = run(&rollout(), &mut ParserState::default(), &jsonl(&trace), 0).unwrap();
    let r = reports(&step);
    assert_eq!(
        r.iter()
            .filter(|r| r.measured_completion == Some(true))
            .count(),
        2
    );
    assert_eq!(r.iter().filter_map(|r| r.usage.input).sum::<u64>(), 30);
    assert_eq!(r.last().unwrap().usage.input, Some(0));
    assert_eq!(r.last().unwrap().measured_completion, None);
    let q: polylogue_model::QuotaReport = serde_json::from_value(
        step.output
            .events
            .iter()
            .find(|e| e.event.kind == "quota_report")
            .unwrap()
            .event
            .data
            .clone(),
    )
    .unwrap();
    assert_eq!(q.sample.windows[0].resets_at, None);
    assert_eq!(q.measured_at, None);
}

#[test]
fn malformed_and_partial_reports_keep_numeric_suppliedness_without_saturation() {
    let trace = vec![
        meta(json!({})),
        count(2, counters(10, 2), counters(10, 2)),
        count(
            3,
            json!({"input_tokens":true}),
            json!({"input_tokens":7,"cached_input_tokens":9,"output_tokens":"4"}),
        ),
        count(4, counters(30, 5), counters(20, 3)),
    ];
    let step = run(&rollout(), &mut ParserState::default(), &jsonl(&trace), 0).unwrap();
    let r = reports(&step);
    assert_eq!(r.len(), 3);
    assert_eq!(r[1].input_including_cache, Some(7));
    assert_eq!(r[1].usage.input, None);
    assert_eq!(r[1].usage.cached_input, None);
    assert_eq!(r[1].usage.output, None);
    assert_eq!(r[2].measured_completion, None);
}

#[test]
fn unreported_reasoning_keeps_output_and_leaves_reasoning_unknown() {
    let trace = vec![
        meta(json!({})),
        count(
            2,
            counters(10, 2),
            json!({"input_tokens":10,"cached_input_tokens":0,"output_tokens":6}),
        ),
        count(
            3,
            counters(20, 9),
            json!({"input_tokens":10,"cached_input_tokens":0,"output_tokens":4,
                   "reasoning_output_tokens":5}),
        ),
    ];
    let step = run(&rollout(), &mut ParserState::default(), &jsonl(&trace), 0).unwrap();
    let r = reports(&step);
    assert_eq!(r.len(), 2);
    assert_eq!(r[0].usage.output, Some(6));
    assert_eq!(r[0].usage.reasoning, None);
    assert_eq!(r[1].usage.output, None);
    assert_eq!(r[1].output_including_reasoning, Some(4));
}

#[test]
fn child_tools_are_harness_observations_without_model() {
    let trace = vec![
        meta(json!({})),
        env(2, "turn_context", json!({"model":"gpt-6.1-sol"})),
        env(
            3,
            "event_msg",
            json!({"type":"item_completed","item":{"type":"CommandExecution",
            "id":"native-child","command":["echo","synthetic"],"status":"completed",
            "exit_code":0,"aggregated_output":"synthetic output"}}),
        ),
    ];
    let step = run(&rollout(), &mut ParserState::default(), &jsonl(&trace), 0).unwrap();
    let m = &step.output.messages[0].message;
    assert_eq!(m.id.native().as_str(), "native-child");
    assert_eq!(m.prompt_kind, Some(PromptKind::Harness));
    assert_eq!(m.model, None);
    assert_eq!(m.role, Role::Assistant);
}

#[test]
fn observation_state_survives_every_eof_restart() {
    let trace = jsonl(&[
        meta(json!({})),
        item(2, "r1", "reasoning"),
        item(3, "c1", "function_call"),
        item(4, "out1", "result"),
        count(5, counters(10, 2), counters(10, 2)),
        count(6, counters(20, 4), counters(10, 2)),
    ]);
    let whole = run(&rollout(), &mut ParserState::default(), &trace, 0).unwrap();
    let expected = reports(&whole);
    for cut in 0..=trace.len() {
        let mut parser_state = ParserState::default();
        let first = run(&rollout(), &mut parser_state, &trace[..cut], 0).unwrap();
        let used = first.consumed;
        let mut parser_state: ParserState =
            serde_json::from_value(serde_json::to_value(parser_state).unwrap()).unwrap();
        let second = run(
            &rollout(),
            &mut parser_state,
            &trace[used as usize..],
            used as u64,
        )
        .unwrap();
        let mut got = reports(&first);
        got.extend(reports(&second));
        assert_eq!(got, expected, "split {cut}");
    }
}

#[test]
fn copied_token_records_keep_their_parent_scope_and_original_observation_identity() {
    let token = count(3, counters(10, 2), counters(10, 2));
    let parent = vec![
        env(1, "session_meta", json!({"id":PARENT})),
        item(2, "parent-item", "reasoning"),
        token.clone(),
    ];
    let child = vec![
        meta(json!({"parent_thread_id":PARENT,"forked_from_id":PARENT,
            "subagent_history_start_ordinal":4})),
        item(2, "parent-item", "reasoning"),
        token,
    ];
    let parent = run(
        &Rollout {
            thread: Some(PARENT.into()),
        },
        &mut ParserState::default(),
        &jsonl(&parent),
        0,
    )
    .unwrap();
    let child = run(&rollout(), &mut ParserState::default(), &jsonl(&child), 0).unwrap();
    assert_eq!(reports(&parent)[0].report_id, reports(&child)[0].report_id);
    assert_eq!(reports(&child)[0].response, None);
    for scope in [PARENT, THREAD] {
        assert!(
            child
                .output
                .events
                .iter()
                .any(|e| e.event.kind == "response_boundaries_unknown"
                    && e.event.session.as_ref().unwrap().native().as_str() == scope)
        );
    }
    assert!(
        child
            .output
            .events
            .iter()
            .filter(
                |e| e.event.kind != "response_boundaries_unknown" && e.event.kind != "session_meta"
            )
            .all(|e| e.event.session.as_ref().unwrap().native().as_str() == PARENT)
    );
    assert!(
        child
            .output
            .events
            .iter()
            .any(|row| row.event.kind == "session_meta"
                && row.event.session.as_ref().unwrap().native().as_str() == THREAD)
    );
}

#[test]
fn header_or_rate_only_rollouts_report_unknown_boundaries() {
    for rows in [
        vec![meta(json!({}))],
        vec![
            meta(json!({})),
            env(
                2,
                "event_msg",
                json!({"type":"token_count","info":null,
        "rate_limits":{"primary":{"window_minutes":300,"used_percent":1}}}),
            ),
        ],
    ] {
        let step = run(&rollout(), &mut ParserState::default(), &jsonl(&rows), 0).unwrap();
        assert!(step.output.messages.is_empty());
        let event = step
            .output
            .events
            .iter()
            .find(|e| e.event.kind == "response_boundaries_unknown")
            .unwrap();
        assert_eq!(event.event.data, json!({}));
        assert_eq!(event.event.at, None);
        assert_eq!(event.event.after, None);
        // The record that names the thread, however much is read at once.
        let header = jsonl(&rows[..1]).len() as u64 - 1;
        assert_eq!(event.event.range, Some((0, header)));
    }
}

#[test]
fn regressive_counter_reports_cannot_recharge_an_old_delta_or_prove_a_new_counter_epoch() {
    let trace = vec![
        meta(json!({})),
        count(2, counters(10, 2), counters(10, 2)),
        count(3, counters(30, 5), counters(20, 3)),
        count(4, counters(10, 2), counters(10, 2)),
        count(5, counters(30, 5), counters(20, 3)),
        count(6, counters(50, 8), counters(20, 3)),
    ];
    let step = run(&rollout(), &mut ParserState::default(), &jsonl(&trace), 0).unwrap();
    let r = reports(&step);
    assert_eq!(
        r.iter()
            .filter(|r| r.measured_completion == Some(true))
            .count(),
        2
    );
    assert_eq!(
        r.iter()
            .filter(|r| r.measured_completion == Some(true))
            .map(|r| r.usage.input)
            .collect::<Vec<_>>(),
        [Some(10), Some(20)]
    );
    assert_eq!(r.last().unwrap().usage.input, Some(20));
    assert_eq!(r.last().unwrap().measured_completion, None);
}

#[test]
fn observation_identity_ignores_json_object_key_order_but_preserves_values_and_array_order() {
    let a: Json = serde_json::from_str(r#"{"z":{"second":2,"first":1},"a":[1,2]}"#).unwrap();
    let b: Json = serde_json::from_str(r#"{"a":[1,2],"z":{"first":1,"second":2}}"#).unwrap();
    assert_eq!(
        crate::content_ids::untagged_hash(&a),
        crate::content_ids::untagged_hash(&b)
    );
    assert_ne!(
        crate::content_ids::untagged_hash(&a),
        crate::content_ids::untagged_hash(&json!({"a":[2,1],"z":{"first":1,"second":2}}))
    );
    assert_ne!(
        crate::content_ids::untagged_hash(&a),
        crate::content_ids::untagged_hash(&json!({"a":[1,2],"z":{"first":0,"second":2}}))
    );
}

fn response_record(o: u64, response: &str, input: u64, output: u64) -> Json {
    env(
        o,
        "token_usage_record",
        json!({"thread_id": THREAD, "turn_id": "t1", "response_id": response,
            "model": "gpt-synthetic", "usage": counters(input, output)}),
    )
}

#[test]
fn response_records_count_each_response_once_and_replace_running_totals() {
    // Codex records each response's usage, then the running total that
    // includes it. Counting both would charge every response twice.
    let trace = vec![
        meta(json!({})),
        response_record(2, "resp_a", 10, 2),
        count(3, counters(10, 2), counters(10, 2)),
        response_record(4, "resp_b", 20, 3),
        count(5, counters(30, 5), counters(20, 3)),
    ];
    let step = run(&rollout(), &mut ParserState::default(), &jsonl(&trace), 0).unwrap();
    let r = reports(&step);
    assert_eq!(
        r.iter().map(|r| r.report_id.as_str()).collect::<Vec<_>>(),
        ["response:resp_a", "response:resp_b"]
    );
    assert!(r.iter().all(|r| r.measured_completion == Some(true)));
    assert_eq!(r[1].usage.input, Some(20));
    assert_eq!(r[1].model.as_deref(), Some("gpt-synthetic"));
}

#[test]
fn a_response_copied_into_a_fork_keeps_its_identity() {
    let record = response_record(3, "resp_parent", 10, 2);
    let parent = vec![env(1, "session_meta", json!({"id":PARENT})), record.clone()];
    let child = vec![
        meta(json!({"parent_thread_id":PARENT,"forked_from_id":PARENT,
            "subagent_history_start_ordinal":4})),
        record,
        response_record(5, "resp_child", 7, 1),
    ];
    let parent = run(
        &Rollout {
            thread: Some(PARENT.into()),
        },
        &mut ParserState::default(),
        &jsonl(&parent),
        0,
    )
    .unwrap();
    let child = run(&rollout(), &mut ParserState::default(), &jsonl(&child), 0).unwrap();
    // The writer stores one report per origin and identity, so the inherited
    // response is the parent's one report, not a second charge.
    assert_eq!(reports(&parent)[0].report_id, reports(&child)[0].report_id);
    let owners: Vec<_> = child
        .output
        .events
        .iter()
        .filter(|e| e.event.kind == polylogue_model::reports::USAGE_REPORT)
        .map(|e| {
            e.event
                .session
                .as_ref()
                .unwrap()
                .native()
                .as_str()
                .to_owned()
        })
        .collect();
    assert_eq!(owners, [PARENT, THREAD]);
}

#[test]
fn untimed_usage_counts_once_across_input_cuts() {
    let mut trace = [
        meta(json!({})),
        count(2, counters(10, 2), counters(10, 2)),
        count(3, counters(10, 2), counters(10, 2)),
        count(4, counters(30, 5), counters(20, 3)),
    ];
    for record in &mut trace[1..] {
        record.as_object_mut().unwrap().remove("timestamp");
    }
    for records in [1, 2, 4] {
        let mut state = ParserState::default();
        let mut offset = 0;
        let mut input = 0;
        let mut output = 0;
        for chunk in trace.chunks(records) {
            let step = run(&rollout(), &mut state, &jsonl(chunk), offset).unwrap();
            offset += step.consumed;
            for report in reports(&step) {
                assert_eq!(report.measured_at, None);
                input += report.usage.input.unwrap_or_default();
                output += report.usage.output.unwrap_or_default();
            }
        }
        assert_eq!((input, output), (30, 5));
    }
}
