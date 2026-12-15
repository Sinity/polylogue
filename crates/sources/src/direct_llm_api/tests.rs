use super::*;
use crate::parse::{ParseStep, run};
use polylogue_model::price::Catalog;
use serde_json::json;

const MESSAGES: &str = "https://api.anthropic.com/v1/messages";
const RESPONSES: &str = "https://api.openai.com/v1/responses";
const DECISIONS: &str = "https://api.openai.com/v1/decisions";
/// 2026-12-07, when every model below has a price.
const T0: f64 = 1_796_650_000.25;

fn record(phase: &str, call: &str, attempt: u64, url: &str, extra: Json) -> Json {
    let mut payload = json!({
        "call_id": call,
        "attempt": attempt,
        "phase": phase,
        "method": "POST",
        "url": url,
        "headers": {"content-type": "application/json"},
    });
    for (key, value) in extra.as_object().unwrap() {
        payload[key] = value.clone();
    }
    json!({
        "host": "workstation",
        "lane": "direct-llm-api",
        "payload": payload,
        "raw_ref": null,
        "schema": "sinnix-capture-v1",
        "schema_version": 1,
        "seq": 1,
        "ts": T0,
    })
}

fn at(mut value: Json, seconds: f64) -> Json {
    value["ts"] = json!(T0 + seconds);
    value
}

fn request(call: &str, url: &str, body: Json, extra: Json) -> Json {
    let mut fields = json!({
        "completeness": "response_pending",
        "body": {"encoding": "utf-8", "data": body.to_string()},
    });
    for (key, value) in extra.as_object().unwrap() {
        fields[key] = value.clone();
    }
    record("request", call, 1, url, fields)
}

fn result(call: &str, attempt: u64, url: &str, status: u64, body: Json, extra: Json) -> Json {
    let mut fields = json!({
        "completeness": "complete",
        "http_status": status,
        "headers": [["request-id", "req-synthetic"], ["anthropic-ratelimit-requests-remaining", "99"]],
        "body": {"encoding": "utf-8", "data": body.to_string()},
        "credentials_redacted": false,
        "transport_error": null,
    });
    for (key, value) in extra.as_object().unwrap() {
        fields[key] = value.clone();
    }
    record("result", call, attempt, url, fields)
}

fn lines(records: &[Json]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for record in records {
        bytes.extend(serde_json::to_vec(record).unwrap());
        bytes.push(b'\n');
    }
    bytes
}

/// Parses `bytes` in steps ending at each of `cuts`, then at the end.
fn steps(bytes: &[u8], cuts: &[usize]) -> Vec<ParseStep> {
    let mut state = ParserState::default();
    let mut steps = Vec::new();
    let mut start = 0;
    for end in cuts.iter().copied().chain([bytes.len()]) {
        let step = run(&DirectApi, &mut state, &bytes[start..end], start as u64).unwrap();
        assert_eq!(step.consumed as usize, end - start);
        start = end;
        steps.push(step);
    }
    steps
}

/// The messages a chain shows after its steps: each message as its
/// chain first states it, and no step states a message twice.
fn shown(steps: &[ParseStep]) -> Vec<Message> {
    let mut rows: Vec<MessageRow> = Vec::new();
    for step in steps {
        for row in &step.output.messages {
            assert!(
                !rows.iter().any(|r| r.message.id == row.message.id),
                "{} stated twice",
                row.message.id
            );
            rows.push(row.clone());
        }
    }
    rows.into_iter().map(|row| row.message).collect()
}

/// The events of the steps: kind and data.
fn events(steps: &[ParseStep]) -> Vec<(String, Json)> {
    steps
        .iter()
        .flat_map(|step| &step.output.events)
        .map(|event| (event.event.kind.clone(), event.event.data.clone()))
        .collect()
}

fn parse(records: &[Json]) -> (Vec<Message>, ParseStep) {
    let mut all = steps(&lines(records), &[]);
    let step = all.pop().unwrap();
    (shown(std::slice::from_ref(&step)), step)
}

/// The message's text blocks, thinking left out.
fn text(message: &Message) -> Vec<&str> {
    message
        .blocks
        .iter()
        .filter_map(|block| match block {
            Block::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect()
}

fn other<'a>(message: &'a Message, kind: &str) -> Option<&'a Json> {
    message.blocks.iter().find_map(|block| match block {
        Block::Other { type_name, data } if type_name == kind => Some(data),
        _ => None,
    })
}

fn id(native: &str) -> MessageId {
    message_id(ORIGIN, native).unwrap()
}

fn cost(message: &Message) -> Option<i64> {
    Catalog::builtin().cost_nusd(
        message.model.as_deref(),
        message.at.map(|at| at.unix_ms()),
        &message.usage,
    )
}

/// One Anthropic Messages call with a cached system prompt, an output
/// format, thinking and a one-hour cache write.
#[test]
fn an_anthropic_messages_call_is_a_prompt_and_its_priced_answer() {
    let schema = json!({"type": "json_schema", "schema": {"type": "object"}});
    let request_body = json!({
        "model": "claude-haiku-5-5",
        "max_tokens": 1024,
        "system": [{"type": "text", "text": "Judge each claim.", "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": "Claim: water is wet."}],
        "output_config": {"format": schema},
    });
    let answer_body = json!({
        "id": "msg_synthetic",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [
            {"type": "thinking", "thinking": "Water wets things.", "signature": "c2ln"},
            {"type": "text", "text": "{\"verdict\":\"true\"}"}
        ],
        "stop_reason": "end_turn",
        "stop_sequence": null,
        "usage": {
            "input_tokens": 1000,
            "cache_read_input_tokens": 20000,
            "cache_creation_input_tokens": 3000,
            "cache_creation": {"ephemeral_5m_input_tokens": 2000, "ephemeral_1h_input_tokens": 1000},
            "output_tokens": 500,
            "output_tokens_details": {"thinking_tokens": 200},
            "service_tier": "standard"
        }
    });
    let (messages, step) = parse(&[
        request("c1", MESSAGES, request_body, json!({"run": "verdicts"})),
        at(
            result(
                "c1",
                1,
                MESSAGES,
                200,
                answer_body,
                json!({"run": "verdicts"}),
            ),
            2.0,
        ),
    ]);
    assert_eq!(step.counts.used.get("request"), Some(&1));
    assert_eq!(step.counts.used.get("result"), Some(&1));
    let session = session_id(ORIGIN, "verdicts").unwrap();
    assert_eq!(step.output.sessions.len(), 1);
    assert_eq!(step.output.sessions[0].id, session);
    assert_eq!(
        messages.iter().map(|m| m.id.clone()).collect::<Vec<_>>(),
        [id("c1:system"), id("c1:request:1"), id("c1:answer")]
    );
    assert!(messages.iter().all(|m| m.session == session));
    let [system, prompt, answer] = &messages[..] else {
        unreachable!()
    };
    assert_eq!(system.role, Role::System);
    assert_eq!(text(system), ["Judge each claim."]);
    assert_eq!(
        other(system, "output_format"),
        Some(&json!({"format": schema}))
    );
    assert_eq!(prompt.role, Role::User);
    assert_eq!(prompt.prompt_kind, None);
    assert_eq!(text(prompt), ["Claim: water is wet."]);
    assert_eq!(answer.role, Role::Assistant);
    assert!(messages.iter().all(|m| m.parent.is_none()));
    assert_eq!(text(answer), ["{\"verdict\":\"true\"}"]);
    assert!(matches!(
        &answer.blocks[0],
        Block::Thinking { text: Some(t), .. } if t == "Water wets things."
    ));
    assert_eq!(answer.model.as_deref(), Some("claude-haiku-5-5"));
    assert_eq!(answer.stop_reason.as_deref(), Some("end_turn"));
    assert_eq!(answer.at.unwrap().unix_ms(), 1_796_650_002_250);
    assert_eq!(
        answer.usage,
        Usage {
            input_including_cache: None,
            input: Some(1000),
            cached_input: Some(20000),
            cache_write: Some(3000),
            cache_write_long: Some(1000),
            output: Some(300),
            reasoning: Some(200),
            service_tier: Some("standard".into()),
            speed: None,
        }
    );
    // Per million tokens: 1000 × $0.1 + 20000 × $0.01 + 2000 × $0.125
    // + 1000 × $0.2 + (300 + 200) × $0.5 = $1000 per million = $0.001.
    assert_eq!(cost(answer), Some(1_000_000));
    assert_eq!(answer.attrs["attempt"], json!(1));
    assert_eq!(
        events(std::slice::from_ref(&step)),
        [
            (
                "api_request".to_owned(),
                json!({"call_id": "c1", "attempt": 1, "endpoint": "messages", "model": "claude-haiku-5-5"})
            ),
            (
                "api_result".to_owned(),
                json!({"call_id": "c1", "attempt": 1, "http_status": 200, "completeness": "complete", "transport_error": null})
            ),
        ]
    );
}

/// An OpenAI Responses call with instructions, input items, a reasoning
/// summary and cached input.
#[test]
fn an_openai_responses_call_reads_its_items_and_usage() {
    let request_body = json!({
        "model": "gpt-6-luna",
        "instructions": "Answer in one word.",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "Sky colour?"}]}],
        "reasoning": {"effort": "low"},
        "store": false,
    });
    let answer_body = json!({
        "id": "resp_synthetic",
        "object": "response",
        "model": "gpt-6-luna",
        "status": "completed",
        "service_tier": "default",
        "output": [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Rayleigh scattering."}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Blue."}]}
        ],
        "usage": {
            "input_tokens": 5000,
            "input_tokens_details": {"cached_tokens": 4000},
            "output_tokens": 800,
            "output_tokens_details": {"reasoning_tokens": 300},
            "total_tokens": 5800
        }
    });
    let (messages, _) = parse(&[
        request("r1", RESPONSES, request_body, json!({})),
        at(result("r1", 1, RESPONSES, 200, answer_body, json!({})), 1.0),
    ]);
    let [system, prompt, answer] = &messages[..] else {
        panic!("{messages:#?}")
    };
    assert_eq!(system.session, session_id(ORIGIN, "r1").unwrap());
    assert_eq!(text(system), ["Answer in one word."]);
    assert_eq!(text(prompt), ["Sky colour?"]);
    assert_eq!(text(answer), ["Blue."]);
    // The summary is kept as a summary, not as the reasoning itself.
    assert!(matches!(
        &answer.blocks[0],
        Block::Thinking { text: None, summary: Some(s), .. } if s == "Rayleigh scattering."
    ));
    assert_eq!(answer.stop_reason.as_deref(), Some("completed"));
    assert_eq!(
        answer.usage,
        Usage {
            input_including_cache: Some(5000),
            input: Some(1000),
            cached_input: Some(4000),
            cache_write: None,
            cache_write_long: None,
            output: Some(500),
            reasoning: Some(300),
            service_tier: Some("default".into()),
            speed: None,
        }
    );
    // 1000 × $0.1 + 4000 × $0.01 + (500 + 300) × $0.5 per million.
    assert_eq!(cost(answer), Some(540_000));
}

/// An input total without its cached part does not say how much was
/// uncached: the split stays unknown rather than counting none as cached.
#[test]
fn an_openai_response_without_a_cached_count_leaves_uncached_input_unknown() {
    let request_body = json!({"model": "gpt-6-luna", "input": "Sky colour?"});
    let answer_body = json!({
        "id": "resp_uncached",
        "object": "response",
        "model": "gpt-6-luna",
        "status": "completed",
        "output": [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Blue."}]}
        ],
        "usage": {"input_tokens": 5000, "output_tokens": 800, "total_tokens": 5800}
    });
    let (messages, _) = parse(&[
        request("r1", RESPONSES, request_body, json!({})),
        at(result("r1", 1, RESPONSES, 200, answer_body, json!({})), 1.0),
    ]);
    let answer = messages.last().unwrap();
    assert_eq!(answer.usage.input, None);
    assert_eq!(answer.usage.cached_input, None);
    assert_eq!(answer.usage.total_input(), Some(5000));
    assert_eq!(answer.usage.output, Some(800));
}

/// An OpenAI Decisions call: the questions are the prompt, each answer a
/// block, a refusal a refusal.
#[test]
fn an_openai_decisions_call_keeps_each_answer() {
    let questions = json!([
        {"type": "predicate", "name": "blue", "instructions": "Is the bottle blue?"},
        {"type": "choice", "name": "material", "instructions": "What is it made of?",
         "options": [{"value": "glass"}, {"value": "plastic"}]}
    ]);
    let request_body = json!({
        "model": "gpt-6-luna",
        "input": "The label says: blue glass bottle.",
        "questions": questions,
    });
    let answers = json!([
        {"type": "predicate", "name": "blue", "probability": 0.92},
        {"type": "refusal", "name": "material"}
    ]);
    let answer_body = json!({
        "id": "dec_synthetic",
        "model": "gpt-6-luna",
        "answers": answers,
        "usage": {
            "input_tokens": 3000,
            "input_tokens_details": {"cached_tokens": 2000, "cache_write_tokens": 0},
            "output_tokens": 10
        }
    });
    let (messages, _) = parse(&[
        request("d1", DECISIONS, request_body, json!({})),
        at(result("d1", 1, DECISIONS, 200, answer_body, json!({})), 1.0),
    ]);
    let [prompt, answer] = &messages[..] else {
        panic!("{messages:#?}")
    };
    assert_eq!(prompt.id, id("d1:request:0"));
    assert_eq!(
        text(prompt),
        [
            "The label says: blue glass bottle.",
            "Is the bottle blue?",
            "What is it made of?"
        ]
    );
    assert_eq!(other(prompt, "questions"), Some(&questions));
    assert_eq!(other(answer, "decision"), Some(&answers[0]));
    assert_eq!(other(answer, "refusal"), Some(&answers[1]));
    assert_eq!(
        answer.usage,
        Usage {
            input: Some(1000),
            cached_input: Some(2000),
            cache_write: Some(0),
            output: Some(10),
            input_including_cache: Some(3000),
            ..Usage::default()
        }
    );
    // 1000 × $0.1 + 2000 × $0.01 + 10 × $0.5 per million.
    assert_eq!(cost(answer), Some(125_000));
}

/// OpenAI reports cache writes with their lifetimes; the 12-hour writes
/// are the longer-lived part, priced at their own rate.
#[test]
fn openai_cache_writes_keep_their_12_hour_part() {
    let request_body = json!({
        "model": "gpt-6-luna",
        "input": "Neutral question.",
        "questions": [{"type": "predicate", "name": "yes", "instructions": "Yes?"}],
    });
    let answer_body = json!({
        "id": "dec_writes",
        "model": "gpt-6-luna",
        "answers": [{"type": "predicate", "name": "yes", "probability": 0.5}],
        "usage": {
            "input_tokens": 4000,
            "input_tokens_details": {
                "cached_tokens": 0,
                "cache_write_tokens": 3000,
                "cache_write_tokens_details": {"ttl_30m_tokens": 2000, "ttl_12h_tokens": 1000}
            },
            "output_tokens": 100
        }
    });
    let (messages, _) = parse(&[
        request("w1", DECISIONS, request_body, json!({})),
        at(result("w1", 1, DECISIONS, 200, answer_body, json!({})), 1.0),
    ]);
    let answer = &messages[1];
    assert_eq!(
        answer.usage,
        Usage {
            input: Some(1000),
            cached_input: Some(0),
            cache_write: Some(3000),
            cache_write_long: Some(1000),
            output: Some(100),
            input_including_cache: Some(4000),
            ..Usage::default()
        }
    );
    // 1000 × $0.1 + 2000 × $0.125 + 1000 × $0.25 + 100 × $0.5 per million.
    assert_eq!(cost(answer), Some(650_000));
}

#[test]
fn http_and_transport_errors_are_turns_with_the_error_and_no_answer() {
    let body =
        json!({"model": "claude-haiku-5-5", "messages": [{"role": "user", "content": "Hi"}]});
    let error = json!({"type": "error", "error": {"type": "invalid_request_error", "message": "bad model"}});
    let mut cut = result("e2", 1, MESSAGES, 200, json!({}), json!({}));
    cut["payload"]["completeness"] = json!("partial");
    cut["payload"]["transport_error"] = json!("IncompleteRead");
    cut["payload"]["body"]["data"] = json!("{\"id\":\"msg_");
    let mut none = result("e3", 1, MESSAGES, 200, json!({}), json!({}));
    none["payload"]["completeness"] = json!("none");
    none["payload"]["http_status"] = json!(null);
    none["payload"]["transport_error"] = json!("TimeoutError");
    none["payload"]["body"]["data"] = json!("");
    let (messages, step) = parse(&[
        request("e1", MESSAGES, body.clone(), json!({})),
        result("e1", 1, MESSAGES, 400, error, json!({})),
        request("e2", MESSAGES, body.clone(), json!({})),
        cut,
        request("e3", MESSAGES, body, json!({})),
        none,
    ]);
    assert!(messages.iter().all(|m| m.role == Role::User));
    let results: Vec<Json> = events(std::slice::from_ref(&step))
        .into_iter()
        .filter(|(kind, _)| kind == "api_result")
        .map(|(_, data)| data)
        .collect();
    assert_eq!(
        results,
        [
            json!({"call_id": "e1", "attempt": 1, "http_status": 400, "completeness": "complete",
                   "transport_error": null,
                   "error": {"type": "invalid_request_error", "message": "bad model", "code": null}}),
            json!({"call_id": "e2", "attempt": 1, "http_status": 200, "completeness": "partial",
                   "transport_error": "IncompleteRead",
                   "body": "{\"id\":\"msg_", "body_encoding": "utf-8"}),
            json!({"call_id": "e3", "attempt": 1, "http_status": null, "completeness": "none",
                   "transport_error": "TimeoutError"}),
        ]
    );
    // Headers never become text, attributes or event data.
    let shown = serde_json::to_string(&step.output).unwrap();
    assert!(!shown.contains("req-synthetic") && !shown.contains("ratelimit"));
}

#[test]
fn a_request_without_a_result_is_a_turn_whose_outcome_is_unknown() {
    let body =
        json!({"model": "claude-haiku-5-5", "messages": [{"role": "user", "content": "Hi"}]});
    let (messages, step) = parse(&[request("u1", MESSAGES, body, json!({}))]);
    assert_eq!(
        messages.iter().map(|m| m.id.clone()).collect::<Vec<_>>(),
        [id("u1:request:0")]
    );
    assert_eq!(
        events(std::slice::from_ref(&step)),
        [(
            "api_request".to_owned(),
            json!({"call_id": "u1", "attempt": 1, "endpoint": "messages", "model": "claude-haiku-5-5"})
        )]
    );
}

#[test]
fn a_retried_call_is_one_turn_with_its_attempts() {
    let body =
        json!({"model": "claude-haiku-5-5", "messages": [{"role": "user", "content": "Hi"}]});
    let busy = json!({"type": "error", "error": {"type": "overloaded_error", "message": "busy"}});
    let answer_body = json!({
        "model": "claude-haiku-5-5", "content": [{"type": "text", "text": "Hello."}],
        "stop_reason": "end_turn", "usage": {"input_tokens": 3, "output_tokens": 2}
    });
    let mut again = request("t1", MESSAGES, body.clone(), json!({}));
    again["payload"]["attempt"] = json!(2);
    let (messages, step) = parse(&[
        request("t1", MESSAGES, body, json!({})),
        result("t1", 1, MESSAGES, 529, busy, json!({})),
        at(again, 3.0),
        at(result("t1", 2, MESSAGES, 200, answer_body, json!({})), 4.0),
    ]);
    assert_eq!(step.counts.used.get("request"), Some(&2));
    assert_eq!(
        messages.iter().map(|m| m.id.clone()).collect::<Vec<_>>(),
        [id("t1:request:0"), id("t1:answer")]
    );
    assert_eq!(text(&messages[1]), ["Hello."]);
    assert_eq!(messages[1].attrs["attempt"], json!(2));
    let attempts: Vec<(String, Json, Json)> = events(std::slice::from_ref(&step))
        .into_iter()
        .map(|(kind, data)| (kind, data["attempt"].clone(), data["http_status"].clone()))
        .collect();
    assert_eq!(
        attempts,
        [
            ("api_request".to_owned(), json!(1), Json::Null),
            ("api_result".to_owned(), json!(1), json!(529)),
            ("api_request".to_owned(), json!(2), Json::Null),
            ("api_result".to_owned(), json!(2), json!(200)),
        ]
    );
}

/// A result whose request is in another input (a call across midnight)
/// names the same answer, in the same session.
#[test]
fn a_result_without_its_request_names_the_same_answer() {
    let answer_body = json!({
        "model": "claude-haiku-5-5", "content": [{"type": "text", "text": "Hello."}],
        "stop_reason": "end_turn", "usage": {"input_tokens": 3, "output_tokens": 2}
    });
    let (messages, _) = parse(&[result(
        "n1",
        1,
        MESSAGES,
        200,
        answer_body,
        json!({"run": "night"}),
    )]);
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].id, id("n1:answer"));
    assert_eq!(messages[0].session, session_id(ORIGIN, "night").unwrap());
}

/// Where the bytes are cut between steps, and so in which step a call's
/// request and its result arrive, does not change what the chain shows.
#[test]
fn step_boundaries_do_not_change_what_is_shown() {
    let body = |n: u64| {
        json!({"model": "claude-haiku-5-5", "system": "Shared prefix.",
               "messages": [{"role": "user", "content": format!("Claim {n}")}]})
    };
    let answer = |n: u64| {
        json!({"model": "claude-haiku-5-5",
               "content": [{"type": "text", "text": format!("Verdict {n}")}],
               "stop_reason": "end_turn", "usage": {"input_tokens": n, "output_tokens": 1}})
    };
    let busy = json!({"type": "error", "error": {"type": "overloaded_error", "message": "busy"}});
    let mut retry = request("b", MESSAGES, body(2), json!({"run": "batch"}));
    retry["payload"]["attempt"] = json!(2);
    // Two calls in flight at once, one retried, one never answered.
    let records = [
        request("a", MESSAGES, body(1), json!({"run": "batch"})),
        at(
            request("b", MESSAGES, body(2), json!({"run": "batch"})),
            0.5,
        ),
        at(
            result("b", 1, MESSAGES, 529, busy, json!({"run": "batch"})),
            1.0,
        ),
        at(
            result("a", 1, MESSAGES, 200, answer(1), json!({"run": "batch"})),
            1.5,
        ),
        at(retry, 2.0),
        at(
            request("c", MESSAGES, body(3), json!({"run": "batch"})),
            2.5,
        ),
        at(
            result("b", 2, MESSAGES, 200, answer(2), json!({"run": "batch"})),
            3.0,
        ),
    ];
    let bytes = lines(&records);
    let ends: Vec<usize> = bytes
        .iter()
        .enumerate()
        .filter(|(_, b)| **b == b'\n')
        .map(|(i, _)| i + 1)
        .collect();
    let whole = shown(&steps(&bytes, &[]));
    let sorted = |mut messages: Vec<Message>| {
        messages.sort_by_key(|a| a.id.to_string());
        messages
    };
    let whole = sorted(whole);
    assert_eq!(whole.len(), 8);
    assert!(whole.iter().all(|m| m.id != id("c:answer")));
    for mask in 0..(1u32 << (ends.len() - 1)) {
        let cuts: Vec<usize> = ends[..ends.len() - 1]
            .iter()
            .enumerate()
            .filter(|(i, _)| mask & (1 << i) != 0)
            .map(|(_, end)| *end)
            .collect();
        let divided = steps(&bytes, &cuts);
        assert_eq!(sorted(shown(&divided)), whole, "cuts {cuts:?}");
        assert_eq!(
            events(&divided),
            events(&steps(&bytes, &[])),
            "cuts {cuts:?}"
        );
    }
}

#[test]
fn a_run_is_one_session_linked_to_the_agent_session_that_made_it() {
    let body =
        json!({"model": "claude-haiku-5-5", "messages": [{"role": "user", "content": "Hi"}]});
    let caller = json!({"run": "batch-7", "caller": {"harness": "claude-code", "session": "11111111-1111-4111-8111-111111111111"}});
    let (_, step) = parse(&[
        request("x1", MESSAGES, body.clone(), caller.clone()),
        request("x2", MESSAGES, body.clone(), caller),
        request("x3", MESSAGES, body, json!({})),
    ]);
    let sessions: Vec<String> = step
        .output
        .sessions
        .iter()
        .map(|s| s.id.to_string())
        .collect();
    assert_eq!(sessions, ["direct-llm-api:batch-7", "direct-llm-api:x3"]);
    assert_eq!(step.output.links.len(), 1);
    let link = &step.output.links[0];
    assert_eq!(link.kind, LinkKind::Spawn);
    assert_eq!(
        link.parent.to_string(),
        "claude-code:11111111-1111-4111-8111-111111111111"
    );
    assert_eq!(link.child.to_string(), "direct-llm-api:batch-7");
}

#[test]
fn records_that_are_not_calls_are_unreadable() {
    let mut other_schema = request("y", MESSAGES, json!({}), json!({}));
    other_schema["schema"] = json!("something-else");
    let elsewhere = request(
        "y",
        "https://api.example.com/v1/embeddings",
        json!({}),
        json!({}),
    );
    let (messages, step) = parse(&[other_schema, elsewhere]);
    assert!(messages.is_empty());
    assert_eq!(step.counts.unreadable.values().sum::<u64>(), 2);
}

#[test]
fn a_capture_file_is_recognized_by_its_first_key() {
    let bytes = lines(&[request("z", MESSAGES, json!({}), json!({}))]);
    let head = crate::document::Head::new(&bytes[..64]);
    assert!(recognize(Path::new("direct-llm-api-20261207.jsonl"), &head));
    let other = br#"{"type":"user","message":{}}"#;
    assert!(!recognize(
        Path::new("x.jsonl"),
        &crate::document::Head::new(other)
    ));
}

/// A request message with a role its API does not define, or with none,
/// makes the request unreadable; it is never given a guessed role
/// (docs/capture.md, "A bad record is not a bad file"). A Responses item of
/// another type takes the role its type gives.
#[test]
fn a_request_message_with_an_unknown_role_is_unreadable() {
    let messages = |call: &str, role: Json| {
        request(
            call,
            MESSAGES,
            json!({"model": "claude-test", "messages": [{"role": role, "content": "hello"}]}),
            json!({}),
        )
    };
    let responses = |call: &str, input: Json| {
        request(
            call,
            RESPONSES,
            json!({"model": "gpt-6-luna", "input": input}),
            json!({}),
        )
    };
    let (shown, step) = parse(&[
        messages("m1", json!("narrator")),
        messages("m2", Json::Null),
        responses("r1", json!([{"role": "critic", "content": "x"}])),
        responses("r2", json!([{"type": "message", "content": "x"}])),
        responses(
            "r3",
            json!([
                {"role": "developer", "content": "be brief"},
                {"type": "function_call", "name": "lookup", "arguments": "{}", "call_id": "c1"},
                {"type": "function_call_output", "call_id": "c1", "output": "found"}
            ]),
        ),
    ]);
    assert_eq!(
        step.counts.unreadable.values().sum::<u64>(),
        4,
        "{:?}",
        step.counts.unreadable
    );
    let keys: Vec<_> = step.counts.unreadable.keys().cloned().collect();
    assert!(
        keys.iter().any(|k| k.ends_with("unknown role narrator")),
        "{keys:?}"
    );
    assert!(
        keys.iter().any(|k| k.ends_with("unknown role critic")),
        "{keys:?}"
    );
    assert!(
        keys.iter().any(|k| k.ends_with("a message with no role")),
        "{keys:?}"
    );
    let roles: Vec<_> = shown
        .iter()
        .filter(|m| m.session == session_id(ORIGIN, "r3").unwrap())
        .map(|m| m.role)
        .collect();
    assert_eq!(roles, [Role::System, Role::Assistant, Role::User]);
}
