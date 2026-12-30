use super::*;
use crate::ParseStep;
fn parse(bytes: &[u8]) -> ParseStep {
    crate::export::fixture::parse(&mut open(Path::new("traces.json")).unwrap(), bytes).unwrap()
}
use serde_json::json;

/// The rule as a file found at a location meets it: its first bytes alone.
fn recognize(path: &std::path::Path, head: &[u8]) -> bool {
    super::recognize(path, &crate::document::Head::new(head))
}

fn attr(k: &str, v: Json) -> Json {
    let value = match v {
        Json::String(s) => json!({"stringValue": s}),
        Json::Number(n) => json!({"intValue": n.to_string()}),
        other => other,
    };
    json!({"key": k, "value": value})
}

fn chat_span(id: &str, start: u64, inputs: Json, outputs: Json, tokens: (u64, u64)) -> Json {
    json!({"traceId": "t1", "spanId": id, "name": "chat gpt-4o",
    "startTimeUnixNano": start.to_string(),
    "endTimeUnixNano": (start + 2_000_000_000).to_string(),
    "attributes": [
        attr("gen_ai.operation.name", json!("chat")),
        attr("gen_ai.conversation.id", json!("conv-1")),
        attr("gen_ai.request.model", json!("gpt-4o")),
        attr("gen_ai.input.messages", json!(inputs.to_string())),
        attr("gen_ai.output.messages", json!(outputs.to_string())),
        attr("gen_ai.usage.input_tokens", json!(tokens.0)),
        attr("gen_ai.usage.output_tokens", json!(tokens.1)),
    ]})
}

#[test]
fn repeated_history_is_written_once_in_order() {
    let user = json!({"role": "user", "parts": [{"type": "text", "content": "hi"}]});
    let reply = json!({"role": "assistant", "parts": [{"type": "text", "content": "hello"}],
                       "finish_reason": "stop"});
    let reply2 = json!({"role": "assistant", "parts": [
        {"type": "reasoning", "content": "think"},
        {"type": "tool_call", "id": "c1", "name": "search", "arguments": {"q": "x"}}]});
    let doc = json!({"resourceSpans": [{"resource": {"attributes": []}, "scopeSpans": [{
    "scope": {"name": "s"},
    "spans": [
        chat_span("b", 2_000_000_000_000, json!([user, reply, user]), json!([reply2]), (30, 9)),
        chat_span("a", 1_000_000_000_000, json!([user]), json!([reply]), (10, 4)),
        {"traceId": "t1", "spanId": "c", "name": "http GET", "attributes": []}
    ]}]}]});
    let step = parse(&serde_json::to_vec(&doc).unwrap());
    let msgs: Vec<&Message> = step.output.messages.iter().map(|r| &r.message).collect();
    let texts: Vec<String> = msgs.iter().map(|m| m.text()).collect();
    assert_eq!(texts, ["hi", "hello", "hi", "think"]);
    assert_eq!(msgs[1].usage.output, Some(4));
    assert_eq!(msgs[1].model.as_deref(), Some("gpt-4o"));
    assert_eq!(msgs[1].duration_ms, Some(2000));
    assert_eq!(msgs[3].usage.output, Some(9));
    assert!(matches!(&msgs[3].blocks[1], Block::ToolCall { tool: Some(t), .. } if t == "search"));
    let first = msgs[0].id.native().as_str().strip_suffix("-0").unwrap();
    assert_eq!(msgs[2].id.native().as_str(), format!("{first}-1"));
    for pair in msgs.windows(2) {
        assert_eq!(pair[1].parent.as_ref(), Some(&pair[0].id));
    }
    assert_eq!(step.output.sessions.len(), 1);
    assert_eq!(step.counts.records, 3);
}

#[test]
fn separate_calls_keep_their_outputs_when_they_repeat_the_same_input() {
    let user =
        json!({"id":"provider-prompt","role":"user","parts":[{"type":"text","content":"hi"}]});
    let reply = |text| json!({"role":"assistant","parts":[{"type":"text","content":text}]});
    let doc = wrapped(vec![
        chat_span(
            "a",
            1_000_000_000_000,
            json!([user]),
            json!([reply("first")]),
            (1, 1),
        ),
        chat_span(
            "b",
            2_000_000_000_000,
            json!([user]),
            json!([reply("another")]),
            (2, 2),
        ),
        chat_span(
            "c",
            3_000_000_000_000,
            json!([user]),
            json!([reply("another")]),
            (3, 3),
        ),
    ]);
    let step = parse(&serde_json::to_vec(&doc).unwrap());
    let rows = step.output.messages;
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[0].message.id.to_string(), "otel-genai:provider-prompt");
    assert_eq!(rows[0].id_kind, polylogue_model::IdKind::Native);
    for (row, text) in rows[1..].iter().zip(["first", "another", "another"]) {
        assert_eq!(row.message.text(), text);
        assert_eq!(row.message.parent.as_ref(), Some(&rows[0].message.id));
        assert_eq!(row.id_kind, polylogue_model::IdKind::Content);
    }
    assert_ne!(rows[1].message.id, rows[2].message.id);
    let first = rows[2]
        .message
        .id
        .native()
        .as_str()
        .strip_suffix("-0")
        .unwrap();
    assert_eq!(rows[3].message.id.native().as_str(), format!("{first}-1"));
}

#[test]
fn usage_goes_on_the_first_stored_output_when_an_earlier_output_is_empty() {
    let user = json!({"role": "user", "parts": [{"type": "text", "content": "hi"}]});
    let empty = json!({"role": "assistant", "parts": [{"content": "no type"}]});
    let reply = json!({"role": "assistant", "parts": [{"type": "text", "content": "hello"}]});
    let span = chat_span(
        "a",
        1_000_000_000_000,
        json!([user]),
        json!([empty, reply]),
        (10, 4),
    );
    let doc = json!({"resourceSpans": [{"resource": {"attributes": []},
        "scopeSpans": [{"scope": {"name": "s"}, "spans": [span]}]}]});
    let step = parse(&serde_json::to_vec(&doc).unwrap());
    let msgs: Vec<&Message> = step.output.messages.iter().map(|r| &r.message).collect();
    assert_eq!(msgs.len(), 2);
    assert_eq!(msgs[1].text(), "hello");
    assert_eq!(msgs[1].usage.output, Some(4));
}

#[test]
fn unreadable_messages_and_missing_roles_are_said_not_guessed() {
    let user = json!({"role": "user", "parts": [{"type": "text", "content": "hi"}]});
    let anonymous = json!({"parts": [{"type": "text", "content": "who wrote this"}]});
    let mut span = chat_span(
        "a",
        1_000_000_000_000,
        json!([user]),
        json!([anonymous]),
        (10, 4),
    );
    let attributes = span["attributes"].as_array_mut().unwrap();
    for attribute in attributes.iter_mut() {
        if attribute["key"] == "gen_ai.input.messages" {
            attribute["value"] = json!({"stringValue": "not json"});
        }
    }
    let doc = json!({"resourceSpans": [{"resource": {"attributes": []},
        "scopeSpans": [{"scope": {"name": "s"}, "spans": [span]}]}]});
    let step = parse(&serde_json::to_vec(&doc).unwrap());
    assert!(step.output.messages.is_empty());
    let diagnostics: Vec<&Json> = step
        .output
        .events
        .iter()
        .filter(|e| e.event.kind == "otel_span_diagnostic")
        .map(|e| &e.event.data)
        .collect();
    assert_eq!(diagnostics.len(), 2);
    assert_eq!(diagnostics[0]["attribute"], "gen_ai.input.messages");
    assert_eq!(diagnostics[1]["attribute"], "gen_ai.output.messages");
    assert_eq!(diagnostics[1]["position"], 0);
}

#[test]
fn cached_above_input_leaves_input_unknown() {
    let user = json!({"role": "user", "parts": [{"type": "text", "content": "hi"}]});
    let reply = json!({"role": "assistant", "parts": [{"type": "text", "content": "hello"}]});
    let mut span = chat_span(
        "a",
        1_000_000_000_000,
        json!([user]),
        json!([reply]),
        (10, 4),
    );
    span["attributes"]
        .as_array_mut()
        .unwrap()
        .push(attr("gen_ai.usage.cache_read.input_tokens", json!(12)));
    let doc = json!({"resourceSpans": [{"resource": {"attributes": []},
        "scopeSpans": [{"scope": {"name": "s"}, "spans": [span]}]}]});
    let step = parse(&serde_json::to_vec(&doc).unwrap());
    let reply = &step.output.messages[1].message.usage;
    assert_eq!(reply.input, None);
    assert_eq!(reply.cached_input, Some(12));
}

#[test]
fn line_per_document_exports_are_read() {
    let one = json!({"resourceSpans": [{"scopeSpans": [{"spans": [
        chat_span("a", 1_000_000_000_000,
                  json!([{"role": "user", "parts": [{"type": "text", "content": "q"}]}]),
                  json!([{"role": "assistant", "parts": [{"type": "text", "content": "a"}]}]),
                  (1, 1))]}]}]});
    let two = wrapped(vec![named("b", Some(2_000_000_000_000), "second")]);
    let bytes = format!("{one}\n{two}\n");
    let step = parse(bytes.as_bytes());
    assert_eq!(
        step.output
            .messages
            .iter()
            .map(|r| r.message.text())
            .collect::<Vec<_>>(),
        ["q", "a", "second"]
    );
    assert_eq!(step.output.events.len(), 2);
    assert_eq!(step.counts.records, 2);
    assert!(recognize(
        Path::new("/x/traces.jsonl"),
        br#"{"resourceSpans":"#
    ));
    assert!(!recognize(Path::new("/x/traces.jsonl"), br#"{"other":"#));
}

fn wrapped(spans: Vec<Json>) -> Json {
    json!({"resourceSpans":[{"scopeSpans":[{"spans":spans}]}]})
}
fn named(id: &str, time: Option<u64>, conversation: &str) -> Json {
    let mut span = json!({"traceId":"trace","spanId":id,"attributes":[
        attr("gen_ai.operation.name",json!("chat")),
        attr("gen_ai.conversation.id",json!(conversation)),
        attr("gen_ai.input.messages",json!(json!([{"role":"user","parts":[{"type":"text","content":conversation}]}]).to_string())),
    ]});
    if let Some(time) = time {
        span["startTimeUnixNano"] = json!(time.to_string());
    }
    span
}

#[test]
fn malformed_middle_lines_discard_their_prefix_and_preserve_later_spans() {
    let first = wrapped(vec![named("b", Some(2_000_000_000_000), "kept")]);
    let bad = wrapped(vec![named("a", Some(1_000_000_000_000), "refused")]);
    let last = wrapped(vec![named("c", Some(3_000_000_000_000), "later")]);
    let bytes = format!("{first}\n{bad}!\n{last}\n");
    let step = parse(bytes.as_bytes());
    assert_eq!(
        step.output
            .messages
            .iter()
            .map(|r| r.message.text())
            .collect::<Vec<_>>(),
        ["kept", "later"]
    );
    assert_eq!(step.counts.records, 3);
    assert_eq!(step.counts.unreadable.values().sum::<u64>(), 1);
    for event in &step.output.events {
        let (a, b) = event.event.range.unwrap();
        let raw: Json = serde_json::from_slice(&bytes.as_bytes()[a as usize..b as usize]).unwrap();
        assert_eq!(raw, event.event.data);
    }
    let span_ids = |ranges: Vec<(u64, u64)>| -> Vec<Json> {
        ranges
            .into_iter()
            .map(|(a, b)| {
                let raw: Json =
                    serde_json::from_slice(&bytes.as_bytes()[a as usize..b as usize]).unwrap();
                raw["spanId"].clone()
            })
            .collect()
    };
    assert_eq!(
        span_ids(
            step.output
                .events
                .iter()
                .map(|e| e.event.range.unwrap())
                .collect()
        ),
        [json!("b"), json!("c")]
    );
    assert_eq!(
        span_ids(
            step.output
                .messages
                .iter()
                .map(|row| (row.offset, row.end))
                .collect()
        ),
        [json!("b"), json!("c")]
    );
}

#[test]
fn span_order_keeps_nanoseconds_and_uses_stable_ids_for_ties() {
    let spans = vec![
        named("last", Some(u64::MAX), "max"),
        named("tie-b", Some(42), "tie second"),
        named("b", None, "unknown b"),
        named("big-b", Some(9_007_199_254_740_993), "big next"),
        named("big-a", Some(9_007_199_254_740_992), "big first"),
        named("tie-a", Some(42), "tie first"),
        named("a", None, "unknown a"),
        named("zero", Some(0), "zero"),
    ];
    let step = parse(wrapped(spans).to_string().as_bytes());
    assert_eq!(
        step.output
            .messages
            .iter()
            .map(|r| r.message.text())
            .collect::<Vec<_>>(),
        [
            "unknown a",
            "unknown b",
            "zero",
            "tie first",
            "tie second",
            "big first",
            "big next",
            "max"
        ]
    );
}

#[test]
fn duplicate_selected_containers_and_bad_suffixes_emit_no_prefix_spans() {
    let span = named("a", Some(1), "prefix");
    let duplicate = format!(
        r#"{{"resourceSpans":[{{"scopeSpans":[{{"spans":[{span}]}}]}}],"resourceSpans":[]}}"#
    );
    for bytes in [duplicate, format!("{} trailing", wrapped(vec![span]))] {
        let step = parse(bytes.as_bytes());
        assert!(step.output.messages.is_empty());
        assert!(step.output.events.is_empty());
        assert_eq!(step.counts.unreadable.values().sum::<u64>(), 1);
    }
}

#[test]
fn an_out_of_range_numeric_timestamp_stays_unknown_without_dropping_its_span() {
    let bad = wrapped(vec![named("a", Some(1), "large timestamp")])
        .to_string()
        .replace("\"startTimeUnixNano\":\"1\"", "\"startTimeUnixNano\":1e999");
    assert!(bad.contains("1e999"));
    let good = wrapped(vec![named("b", Some(2), "good")]);
    let step = parse(format!("{bad}\n{good}\n").as_bytes());
    assert_eq!(
        step.output
            .messages
            .iter()
            .map(|r| r.message.text())
            .collect::<Vec<_>>(),
        ["large timestamp", "good"]
    );
    assert_eq!(step.counts.unreadable.values().sum::<u64>(), 0);
    assert!(step.output.events[0].event.at.is_none());
}

#[test]
fn span_bounds_and_message_clock_basis_survive() {
    use polylogue_model::{Precision, TimeQuality};
    let doc = wrapped(vec![chat_span(
        "ns",
        1767323045123456789,
        json!([{"role":"user","parts":[{"type":"text","content":"q"}]}]),
        json!([{"role":"assistant","parts":[{"type":"text","content":"a"}]}]),
        (1, 1),
    )]);
    let step = parse(&serde_json::to_vec(&doc).unwrap());
    let event = &step.output.events[0];
    assert_eq!(event.event.at.unwrap().unix_ns(), 1767323045123456789);
    assert_eq!(event.event.at_until.unwrap().unix_ns(), 1767323047123456789);
    assert_eq!(event.event.at_quality, TimeQuality::Intrinsic);
    assert_eq!(event.event.at_precision, Some(Precision::Bounded));
    let input = &step.output.messages[0].message;
    assert!(input.at.is_none());
    assert_eq!(input.at_quality, TimeQuality::Unknown);
    let output = &step.output.messages[1].message;
    assert_eq!(output.at.unwrap().unix_ns(), 1767323045123456789);
    assert_eq!(output.at_precision, Some(Precision::Instant));
    assert_eq!(output.attrs["otel_span_clock"]["basis"], "call_start");
    assert_eq!(
        output.attrs["otel_span_clock"]["endTimeUnixNano"],
        "1767323047123456789"
    );
}

#[test]
fn span_without_a_clock_does_not_invent_time() {
    use polylogue_model::TimeQuality;
    let step = parse(&serde_json::to_vec(&wrapped(vec![named("none", None, "c")])).unwrap());
    assert!(step.output.sessions[0].started.is_none());
    assert_eq!(
        step.output.sessions[0].started_quality,
        TimeQuality::Unknown
    );
    assert_eq!(step.output.events.len(), 1);
    let event = &step.output.events[0];
    assert!(event.event.at.is_none() && event.event.at_until.is_none());
    assert_eq!(event.event.at_quality, TimeQuality::Unknown);
}

fn execute_tool_span(id: &str, start: u64, name: &str) -> Json {
    json!({
        "traceId": "trace", "spanId": id,
        "startTimeUnixNano": start.to_string(),
        "endTimeUnixNano": (start + 1_000_000).to_string(),
        "attributes": [
            attr("gen_ai.operation.name", json!("execute_tool")),
            attr("gen_ai.tool.name", json!(name)),
            attr("gen_ai.tool.call.id", json!("native-call")),
            attr("gen_ai.tool.call.arguments", json!("{\"query\":\"forecast\"}")),
            attr("gen_ai.tool.call.result", json!("Rain")),
        ],
        "status": { "code": "STATUS_CODE_ERROR" },
    })
}

#[test]
fn tool_span_uses_the_recorded_parents_conversation_in_either_export_order() {
    let mut child = execute_tool_span("child", 1_000_000_000_000, "search");
    child["parentSpanId"] = json!("intermediate");
    let intermediate = json!({
        "traceId":"trace", "spanId":"intermediate", "parentSpanId":"parent", "name":"HTTP",
    });
    let parent = named("parent", Some(2_000_000_000_000), "named");
    for spans in [
        vec![child.clone(), intermediate.clone(), parent.clone()],
        vec![parent, intermediate, child.clone()],
    ] {
        let step = parse(wrapped(spans).to_string().as_bytes());
        assert_eq!(step.output.sessions.len(), 1);
        assert_eq!(step.output.events.len(), 2);
        assert_eq!(step.output.events[0].event.data, child);
        let call = &step.output.messages[0].message;
        let result = &step.output.messages[1].message;
        assert_eq!(call.session.native().as_str(), "named");
        assert_eq!(result.session, call.session);
        assert_eq!(call.id.native().as_str(), "trace:child:tool-call");
        assert_eq!(result.parent.as_ref(), Some(&call.id));
        assert_eq!(call.at.unwrap().unix_ns(), 1_000_000_000_000);
        assert_eq!(result.at.unwrap().unix_ns(), 1_000_001_000_000);
        assert!(
            matches!(&call.blocks[..], [Block::ToolCall { call_id: Some(id), tool: Some(tool), input, .. }]
            if id == "native-call" && tool == "search" && input == &json!({"query":"forecast"}))
        );
        assert!(
            matches!(&result.blocks[..], [Block::ToolResult { call_id: Some(id), outcome: ToolOutcome::Error { reason: None }, output: Some(body), .. }]
            if id == "native-call" && body == "Rain")
        );
    }
}

#[test]
fn repeated_span_copy_projects_once_and_conflicting_copy_is_evidence() {
    let call = execute_tool_span("one", 1_000_000_000_000, "accepted");
    let different = execute_tool_span("one", 2_000_000_000_000, "conflicting");
    let before = wrapped(vec![different.clone(), call.clone()]);
    let after = wrapped(vec![call.clone(), different.clone()]);
    let step = parse(format!("{before}\n{after}\n").as_bytes());
    assert_eq!(step.counts.records, 4);
    assert_eq!(step.counts.used.values().sum::<u64>(), 1);
    assert_eq!(step.counts.skipped.values().sum::<u64>(), 2);
    assert_eq!(step.counts.unreadable.values().sum::<u64>(), 1);
    assert_eq!(step.output.messages.len(), 2);
    assert_eq!(step.output.events.len(), 2);
    assert_eq!(step.output.events[0].event.kind, "otel_span");
    assert_eq!(step.output.events[0].event.data, call);
    assert_eq!(step.output.events[1].event.kind, "otel_conflicting_span_id");
    assert_eq!(step.output.events[1].event.data["span"], different);
    assert_eq!(
        step.output.events[1].event.data["reason"],
        "different spans share the trace and span IDs"
    );
}

#[test]
fn explicit_tool_conversation_wins_and_missing_parent_uses_its_trace() {
    let mut explicit = execute_tool_span("tool", 1_000_000_000_000, "search");
    explicit["parentSpanId"] = json!("parent");
    explicit["attributes"]
        .as_array_mut()
        .unwrap()
        .push(attr("gen_ai.conversation.id", json!("tool-conversation")));
    let mut other_trace = execute_tool_span("tool", 2_000_000_000_000, "search");
    other_trace["traceId"] = json!("other-trace");
    other_trace["parentSpanId"] = json!("parent");
    let parent = named("parent", Some(3_000_000_000_000), "unrelated");
    let step = parse(
        wrapped(vec![parent, other_trace, explicit])
            .to_string()
            .as_bytes(),
    );
    let sessions: Vec<_> = step
        .output
        .messages
        .iter()
        .map(|row| row.message.session.native().as_str())
        .collect();
    assert_eq!(
        sessions,
        [
            "tool-conversation",
            "tool-conversation",
            "other-trace",
            "other-trace",
            "unrelated"
        ]
    );
    assert_eq!(step.output.events.len(), 3);
}

#[test]
fn rejected_lines_and_parent_cycles_cannot_assign_a_conversation() {
    let mut child = execute_tool_span("child", 1_000_000_000_000, "search");
    child["parentSpanId"] = json!("parent");
    let rejected = wrapped(vec![named("parent", Some(2_000_000_000_000), "rejected")]);
    let cyclic = json!({
        "traceId": "trace", "spanId": "parent", "parentSpanId": "child",
    });
    let accepted = wrapped(vec![child, cyclic]);
    let step = parse(format!("{rejected}!\n{accepted}\n").as_bytes());
    assert_eq!(step.output.sessions.len(), 1);
    assert_eq!(step.output.sessions[0].id.native().as_str(), "trace");
    assert_eq!(step.output.messages.len(), 2);
    assert_eq!(step.output.events.len(), 1);
    assert_eq!(step.counts.unreadable.values().sum::<u64>(), 1);
}

#[test]
fn a_missing_cache_count_leaves_uncached_input_unknown() {
    // The semantic conventions count cached tokens inside the input total,
    // so without the cache attribute the split is unknown, not all uncached.
    let user = json!({"role": "user", "parts": [{"type": "text", "content": "hi"}]});
    let reply = json!({"role": "assistant", "parts": [{"type": "text", "content": "hello"}]});
    let span = chat_span(
        "a",
        1_000_000_000_000,
        json!([user]),
        json!([reply]),
        (10, 4),
    );
    let doc = json!({"resourceSpans": [{"resource": {"attributes": []},
        "scopeSpans": [{"scope": {"name": "s"}, "spans": [span]}]}]});
    let step = parse(&serde_json::to_vec(&doc).unwrap());
    let reply = &step.output.messages[1].message.usage;
    assert_eq!(reply.input, None);
    assert_eq!(reply.cached_input, None);
    assert_eq!(reply.output, Some(4));
    // The context size stays known.
    assert_eq!(reply.total_input(), Some(10));
}

#[test]
fn a_trace_without_generative_ai_spans_makes_no_session() {
    let doc = json!({"resourceSpans": [{"scopeSpans": [{"spans": [
        {"traceId": "t1", "spanId": "a", "name": "GET /", "startTimeUnixNano": "1000000000000",
         "attributes": [attr("http.request.method", json!("GET"))]}
    ]}]}]});
    let step = parse(&serde_json::to_vec(&doc).unwrap());
    assert!(step.output.sessions.is_empty());
    assert!(step.output.messages.is_empty());
    assert_eq!(step.counts.skipped.values().sum::<u64>(), 1);
}
