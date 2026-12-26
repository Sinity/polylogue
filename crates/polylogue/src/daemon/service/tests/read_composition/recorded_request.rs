//! Read native Claude records through the ordinary typed context reader.
use super::{captured, page, stream_records};
use crate::daemon::service::Daemon;
use crate::test_daemon::{Call, read_call};
use polylogue_model::{bundle::Record, read::*};
use polylogue_reading::ReadRequest;
use polylogue_store::{Reader, items::RecordTable};
use polylogue_testkit::ClaudeHome;
use serde_json::{Value, json};

const SESSION: &str = "request-evidence";
const FILE: &str = "request-evidence.jsonl";
const EARLY: &str = "2026-10-01T10:00:03Z";
const TIED: &str = "2026-10-01T10:00:06Z";
const LATE: &str = "2026-10-01T10:00:09Z";

fn response(
    part: &str,
    parent: &str,
    response: &str,
    request: Option<&str>,
    at: Option<&str>,
) -> Value {
    json!({
        "type": "assistant", "uuid": part, "parentUuid": parent, "sessionId": SESSION,
        "timestamp": at, "requestRef": request, "requestId": "server-request-id",
        "message": {"id": response, "role": "assistant", "model": "synthetic",
                    "content": [{"type": "text", "text": format!("Response part {part}")}]}
    })
}

fn prompt(part: &str, parent: &str, at: &str) -> Value {
    json!({
        "type": "user", "uuid": part, "parentUuid": parent, "sessionId": SESSION,
        "timestamp": at, "promptSource": "typed",
        "message": {"role": "user", "content": "Synthetic prompt"}
    })
}

fn shape(session: &str, hash: &str, system: &str, tool: &str) -> Value {
    json!({
        "type": "api-request-shape", "sessionId": session, "shapeHash": hash,
        "shape": {"system": [{"type": "text", "text": system}], "tools": [{"name": tool}]}
    })
}

fn request(session: &str, id: &str, hash: &str, model: &str, at: &str) -> Value {
    json!({
        "type": "api-request", "sessionId": session, "id": id, "shapeHash": hash,
        "timestamp": at, "version": "2.2.0", "params": {"model": model},
        "keep": 0, "tail": ["history"], "requestDigest": "source-declared-digest"
    })
}

fn append(home: &ClaudeHome, file: &str, rows: &[Value]) {
    for row in rows {
        home.append(file, &format!("{row}\n"));
    }
}

fn context_request(target: &str) -> ReadRequest {
    ReadRequest::new(
        target,
        ReadOptions {
            view: View::Context,
            ..ReadOptions::default()
        },
    )
}

fn at_capture(request: ReadRequest) -> Call {
    read_call(request)
        .at(polylogue_model::Timestamp::parse_rfc3339("2026-10-07T10:00:00Z").unwrap())
}

fn read(d: &Daemon, target: &str) -> Vec<ReadItem> {
    page(d, at_capture(context_request(target))).document.items
}

fn message(part: &str) -> String {
    format!("message:claude-code:{part}")
}

#[test]
fn recorded_request_native_alias_ranges_use_canonical_transcript_endpoints() {
    let home = ClaudeHome::new();
    let mut foreign = prompt("foreign", "", EARLY);
    foreign["sessionId"] = json!("foreign-session");
    append(&home, "foreign-session.jsonl", &[foreign]);
    append(
        &home,
        FILE,
        &[
            prompt("prompt-a", "", EARLY),
            response("head", "prompt-a", "response-a", Some("q1"), Some(TIED)),
            response("tail", "head", "response-a", Some("q2"), Some(TIED)),
            prompt("later", "tail", LATE),
            request(SESSION, "q1", "shape-a", "model-a", EARLY),
            request(SESSION, "q2", "shape-b", "model-b", EARLY),
        ],
    );
    let runtime = captured(&home, 1 << 16);
    let d = &runtime.daemon;
    let dialogue = |range: &str| {
        let mut request = context_request(range);
        request.options.view = View::Dialogue;
        at_capture(request).answer(d)
    };
    let items = |answer| crate::test_answers::read(answer).document.items;
    let refusal = crate::test_answers::refusal;
    let canonical = items(dialogue("message:claude-code:head..claude-code:later"));
    item_with_text(&canonical, "Response part head");
    item_with_text(&canonical, "Response part tail");
    item_with_text(&canonical, "Synthetic prompt");
    assert_eq!(
        items(dialogue("message:claude-code:tail..claude-code:later")),
        canonical
    );
    assert_eq!(
        items(dialogue("message:claude-code:prompt-a..claude-code:tail")),
        items(dialogue("message:claude-code:prompt-a..claude-code:head")),
    );
    assert_eq!(
        refusal(dialogue("message:claude-code:later..claude-code:tail"))
            .reason()
            .unwrap()
            .name,
        "range_ends_before_start"
    );
    assert_eq!(
        refusal(dialogue("message:claude-code:tail..claude-code:foreign"))
            .reason()
            .unwrap()
            .name,
        "range_across_sessions"
    );
    assert_eq!(
        refusal(dialogue("message:claude-code:tail..claude-code:missing"))
            .code
            .as_deref(),
        Some("not_found")
    );
    let context = read(d, "message:claude-code:head..claude-code:tail");
    item_with_text(
        &context,
        "Recorded request q2 by harness version 2.2.0: model model-b",
    );
    let difference = |from: &str| {
        let mut request = context_request(&message("later"));
        request.options.diff = Some(from.into());
        at_capture(request).answer(d)
    };
    let canonical = items(difference("claude-code:head"));
    item_with_text(&canonical, "Response part tail");
    assert_eq!(items(difference("claude-code:tail")), canonical);
    assert_eq!(
        refusal(difference("claude-code:foreign")).code.as_deref(),
        Some("not_found")
    );
}

fn item_with_text<'a>(items: &'a [ReadItem], expected: &str) -> &'a ReadItem {
    items
        .iter()
        .find(|item| matches!(&item.kind, ItemKind::Text { text } if text == expected))
        .unwrap_or_else(|| panic!("missing {expected:?} in {items:?}"))
}

fn omission(items: &[ReadItem]) -> (&Source, &ValueState<u64>, &str) {
    items
        .iter()
        .find_map(|item| match &item.kind {
            ItemKind::Omission {
                count, unit, why, ..
            } if unit == "system prompt, tool definitions" => {
                Some((&item.source, count, why.as_str()))
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing request omission in {items:?}"))
}

fn evidence(reader: &Reader<'_>, item: &ReadItem, expected: &Value) -> String {
    let reference = &item.source.reference;
    let id = reference.strip_prefix("event:").unwrap();
    let event = reader.event_record(id).unwrap().unwrap();
    assert_eq!(event.event.data, *expected);
    assert!(event.commit > 0);
    assert!(event.identity.sources.iter().any(|source| {
        source.source == "claude-code" && source.source_start < source.source_end
    }));
    let record = reader
        .stored_record(RecordTable::Event, id)
        .unwrap()
        .unwrap();
    assert_eq!(record.bytes, expected.to_string().as_bytes());
    reference.clone()
}

#[test]
fn recorded_request_follows_native_parts_through_ties_reversed_and_missing_clocks() {
    let home = ClaudeHome::new();
    let a = request(SESSION, "q1", "shape-a", "model-a", TIED);
    let b = request(SESSION, "q2", "shape-b", "model-b", TIED);
    let shape_a = shape(SESSION, "shape-a", "System A", "tool_a");
    let shape_b = shape(SESSION, "shape-b", "System B", "tool_b");
    append(
        &home,
        FILE,
        &[
            prompt("prompt-a", "", EARLY),
            response("part-a1", "prompt-a", "provider-a", Some("q1"), Some(EARLY)),
            response("part-a2", "part-a1", "provider-a", Some("q1"), Some(LATE)),
            response("part-b", "part-a2", "provider-b", Some("q2"), None),
            response(
                "part-x1",
                "part-b",
                "provider-conflict",
                Some("q1"),
                Some(LATE),
            ),
            response(
                "part-x2",
                "part-x1",
                "provider-conflict",
                Some("q2"),
                Some(LATE),
            ),
        ],
    );
    {
        let runtime = captured(&home, 1 << 16);
        let response = read(&runtime.daemon, &message("part-a2"));
        assert!(matches!(
            omission(&response).1,
            ValueState::Unavailable { .. }
        ));
    }
    append(
        &home,
        FILE,
        &[
            json!({"type": "api-request-blob", "sessionId": SESSION, "hash": "history",
               "message": {"role": "user", "content": "Synthetic prompt"}}),
            shape_a.clone(),
            a.clone(),
            shape_b.clone(),
            b.clone(),
        ],
    );
    let runtime = captured(&home, 1 << 16);
    let d = &runtime.daemon;

    let pool = home.reads();
    let reader = pool.reader().unwrap();
    let a_label = "Recorded request q1 by harness version 2.2.0: model model-a";
    let b_label = "Recorded request q2 by harness version 2.2.0: model model-b";
    for part in ["part-a1", "part-a2"] {
        let page = read(d, &message(part));
        evidence(&reader, item_with_text(&page, a_label), &a);
        let reference = evidence(
            &reader,
            item_with_text(&page, "System prompt:\n\nSystem A"),
            &shape_a,
        );
        assert!(page.iter().any(|item| item.source.reference == reference &&
            matches!(&item.kind, ItemKind::Text { text } if text.starts_with("Tool definitions (1): tool_a;"))));
    }

    let joined = read(d, &message("part-x1"));
    assert_eq!(
        omission(&joined).2,
        "response parts name different requests (message:claude-code:part-x1, message:claude-code:part-x2)"
    );
    let first = read(d, "block:claude-code:part-x1#0");
    evidence(&reader, item_with_text(&first, a_label), &a);
    let second = read(d, "block:claude-code:part-x1#1");
    evidence(&reader, item_with_text(&second, b_label), &b);
    let alias = read(d, &message("part-x2"));
    evidence(&reader, item_with_text(&alias, b_label), &b);
    let mut historical = context_request(&message("part-x2"));
    historical.options.at =
        polylogue_model::Timestamp::parse_rfc3339("2026-10-07T10:00:00Z").map(ReadAt::Time);
    let historical = super::page(d, at_capture(historical));
    evidence(
        &reader,
        item_with_text(&historical.document.items, b_label),
        &b,
    );

    let target = "block:claude-code:part-b#0";
    let page = read(d, target);
    let request_ref = evidence(&reader, item_with_text(&page, b_label), &b);
    let shape_ref = evidence(
        &reader,
        item_with_text(&page, "System prompt:\n\nSystem B"),
        &shape_b,
    );

    // A streamed context carries the cited originals even when they lie
    // beyond the selected response in the transcript.
    let mut request = context_request(target);
    request.delivery = ReadDelivery::Stream;
    let records = stream_records(d, at_capture(request));
    assert!(records.iter().any(|record| matches!(
        record.record(),
        Some(Record::Message(part))
            if part.reference == message("part-b")
                && part.message.production.request.as_deref() == Some("q2")
                && part.message.production.request_id.as_deref() == Some("server-request-id")
    )));
    for (reference, expected) in [(request_ref, b), (shape_ref, shape_b)] {
        let mut originals = records.iter().filter_map(|record| match record.record() {
            Some(Record::Event(event)) if event.reference == reference => Some(event),
            _ => None,
        });
        assert_eq!(originals.next().unwrap().event.data, expected);
        assert!(originals.next().is_none());
    }
}

#[test]
fn recorded_request_preserves_missing_and_conflicting_native_references() {
    let home = ClaudeHome::new();
    append(
        &home,
        "another-session.jsonl",
        &[
            request(
                "another-session",
                "missing",
                "elsewhere",
                "other-session",
                EARLY,
            ),
            shape(
                "another-session",
                "elsewhere",
                "Foreign system",
                "foreign_tool",
            ),
        ],
    );
    append(
        &home,
        FILE,
        &[
            prompt("prompt-b", "", EARLY),
            response(
                "part-missing",
                "prompt-b",
                "shared-response",
                Some("missing"),
                Some(LATE),
            ),
            response(
                "part-unlinked",
                "part-missing",
                "shared-response",
                None,
                Some(LATE),
            ),
            response(
                "part-conflict",
                "part-unlinked",
                "response-conflict",
                Some("conflict"),
                Some(LATE),
            ),
            response(
                "part-no-shape",
                "part-conflict",
                "response-no-shape",
                Some("q1"),
                Some(LATE),
            ),
            request(SESSION, "q1", "elsewhere", "model-a", EARLY),
            request(SESSION, "conflict", "also-missing", "model-first", EARLY),
            request(SESSION, "conflict", "also-missing", "model-second", TIED),
        ],
    );
    let runtime = captured(&home, 1 << 16);
    let d = &runtime.daemon;
    let pool = home.reads();
    let reader = pool.reader().unwrap();

    let missing = read(d, &message("part-missing"));
    let (source, state, why) = omission(&missing);
    assert_eq!(source.reference, message("part-missing"));
    assert!(matches!(state, ValueState::Unavailable { .. }));
    assert!(why.contains("names request missing, which is missing from this session"));

    let unlinked = read(d, &message("part-unlinked"));
    assert_eq!(omission(&unlinked).1, &ValueState::NotRecorded);

    let conflict = read(d, &message("part-conflict"));
    let (source, state, why) = omission(&conflict);
    assert_eq!(source.reference, message("part-conflict"));
    assert!(matches!(state, ValueState::Unknown { .. }));
    let mut models: Vec<_> = why
        .strip_prefix("conflicting records naming request conflict (")
        .unwrap()
        .strip_suffix(')')
        .unwrap()
        .split(", ")
        .map(|reference| {
            let event = reader
                .event_record(reference.strip_prefix("event:").unwrap())
                .unwrap()
                .unwrap();
            assert_eq!(event.event.data["id"], "conflict");
            event.event.data["params"]["model"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    models.sort();
    assert_eq!(models, ["model-first", "model-second"]);

    let no_shape = read(d, &message("part-no-shape"));
    item_with_text(
        &no_shape,
        "Recorded request q1 by harness version 2.2.0: model model-a",
    );
    assert_eq!(
        omission(&no_shape).2,
        "the request names shape elsewhere, which is missing from this session"
    );
}

#[test]
fn recorded_request_labels_historical_time_candidates_and_exposes_ties() {
    let home = ClaudeHome::new();
    append(
        &home,
        FILE,
        &[
            prompt("before-clock", "", "2026-10-01T10:00:00Z"),
            prompt("one-candidate", "before-clock", EARLY),
            prompt("tied-candidates", "one-candidate", LATE),
            request(SESSION, "early", "shape-a", "early-model", EARLY),
            shape(SESSION, "shape-a", "Earlier system", "Read"),
            request(SESSION, "q1", "shape-a", "model-a", TIED),
            request(SESSION, "q2", "shape-a", "model-b", TIED),
        ],
    );
    let runtime = captured(&home, 1 << 16);
    let d = &runtime.daemon;

    assert_eq!(
        omission(&read(d, &message("before-clock"))).1,
        &ValueState::NotRecorded
    );
    let inferred = read(d, &message("one-candidate"));
    item_with_text(
        &inferred,
        "Candidate request inferred from recorded time by harness version 2.2.0: model early-model",
    );
    let tied = read(d, &message("tied-candidates"));
    assert!(matches!(omission(&tied).1, ValueState::Unknown { .. }));
    assert!(
        omission(&tied)
            .2
            .starts_with("conflicting requests tied at the latest recorded time (event:")
    );
    let latest = read(d, &format!("session:claude-code:{SESSION}"));
    assert_eq!(omission(&latest), omission(&tied));
}

#[test]
fn recorded_request_keeps_only_the_named_prefix_when_clocks_tie() {
    let home = ClaudeHome::new();
    let blob = |hash: &str, text: &str| {
        json!({
            "type":"api-request-blob","sessionId":SESSION,"hash":hash,
            "message":{"role":"user","content":text}
        })
    };
    let first = blob(
        "526f8903db2144b3c6987a571a2595d44b6ea723d6137e9abc2feefa0042eab9",
        "Retained",
    );
    let last = blob(
        "ea7a31c5b2c7b8fa7c8838c5603d6fb360b407e7d867420e8cd30ef54d5417c2",
        "Replacement",
    );
    let shape_hash = "8a76dede2322cf82694e92cf9132071a294b547c8203f6e1d8c203fe2ff590b3";
    let mut a = request(SESSION, "q1", shape_hash, "model-a", TIED);
    a["tail"] = json!([
        "526f8903db2144b3c6987a571a2595d44b6ea723d6137e9abc2feefa0042eab9",
        "d34a9bfa98a4d6a4854b90d3e4cbb8936dd4899f0c4bd593fc8c5c2ff10b89d9"
    ]);
    a["requestDigest"] = json!("5f1aba0074df2ff10c4ac25b2e11876344a92b9cadb3ab5e98dce9537a86fe15");
    let mut b = request(SESSION, "q2", shape_hash, "model-a", TIED);
    b["base"] = json!("q1");
    b["keep"] = json!(1);
    b["tail"] = json!(["ea7a31c5b2c7b8fa7c8838c5603d6fb360b407e7d867420e8cd30ef54d5417c2"]);
    b["cacheControl"] = json!([{"path":["system",0],"value":{"type":"ephemeral"}}]);
    b["requestDigest"] = json!("0c8fb9198982f0a7ceea3d5e45c818fd6cc9c52568c462414924172c2724ec16");
    append(
        &home,
        FILE,
        &[
            prompt("prompt-a", "", EARLY),
            shape(SESSION, shape_hash, "System A", "tool_a"),
            first.clone(),
            blob(
                "d34a9bfa98a4d6a4854b90d3e4cbb8936dd4899f0c4bd593fc8c5c2ff10b89d9",
                "Discarded",
            ),
            a,
            response(
                "earlier",
                "prompt-a",
                "earlier-provider",
                Some("q1"),
                Some(TIED),
            ),
            request(SESSION, "unrelated", shape_hash, "model-a", TIED),
            last.clone(),
            b,
            response("answer", "earlier", "provider", Some("q2"), Some(LATE)),
        ],
    );
    let runtime = captured(&home, 1 << 16);
    let earlier = read(&runtime.daemon, &message("earlier"));
    item_with_text(
        &earlier,
        "Recorded request digest matches the reconstructed context.",
    );
    item_with_text(&earlier, "Request message 2 (user): Discarded");
    let page = read(&runtime.daemon, &message("answer"));
    let pool = home.reads();
    let reader = pool.reader().unwrap();
    item_with_text(
        &page,
        "Recorded request digest matches the reconstructed context.",
    );
    evidence(
        &reader,
        item_with_text(&page, "Request message 1 (user): Retained"),
        &first,
    );
    evidence(
        &reader,
        item_with_text(&page, "Request message 2 (user): Replacement"),
        &last,
    );
    assert!(
        !page
            .iter()
            .any(|item| matches!(&item.kind,ItemKind::Text{text} if text.contains("Discarded")))
    );
}

#[test]
fn recorded_request_restores_repeated_assistant_messages_by_block_index() {
    let home = ClaudeHome::new();
    let shape_hash = "8a76dede2322cf82694e92cf9132071a294b547c8203f6e1d8c203fe2ff590b3";
    let mut late = response("late-block", "prompt-a", "prior", None, Some(EARLY));
    late["apiBlockIndex"] = json!(1);
    let mut early = response("early-block", "late-block", "prior", None, Some(EARLY));
    early["apiBlockIndex"] = json!(0);
    let member = "e5e944a94c955d813d16959188a146e09a42fc042599d7cdf9bb94ad06670aee";
    let mut a = request(SESSION, "q1", shape_hash, "model-a", TIED);
    a["tail"] = json!([member, member]);
    a["requestDigest"] = json!("a8183be9a85cebc54db36416618ec07c6081a1aea03f16d77e5ba4f7dea724f3");
    let mut b = a.clone();
    b["id"] = json!("q2");
    b["params"]["model"] = json!("other");
    append(
        &home,
        FILE,
        &[
            prompt("prompt-a", "", EARLY),
            late,
            early,
            shape(SESSION, shape_hash, "System A", "tool_a"),
            a,
            response("answer", "early-block", "provider", Some("q1"), Some(LATE)),
            b,
            response("changed", "answer", "provider-b", Some("q2"), Some(LATE)),
        ],
    );
    let runtime = captured(&home, 1 << 16);
    let page = read(&runtime.daemon, &message("answer"));
    item_with_text(
        &page,
        "Recorded request digest matches the reconstructed context.",
    );
    let changed = read(&runtime.daemon, &message("changed"));
    item_with_text(
        &changed,
        "Recorded request digest differs from the reconstructed context.",
    );
}

#[test]
fn recorded_request_cites_the_included_file_after_an_edit_and_streams_its_blob_once() {
    use sha2::{Digest, Sha256};
    let home = ClaudeHome::new();
    let path = home.file("memory/file.md");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, "Original").unwrap();
    let reminder = format!(
        "<system-reminder>\nContext\n\nContents of {} (project):\n\nOriginal\n</system-reminder>",
        path.display()
    );
    let body = json!({"content":[{"text":reminder,"type":"text"}],"role":"user"});
    let hash = |mut value: Value| {
        value.sort_all_objects();
        format!("{:x}", Sha256::digest(serde_json::to_vec(&value).unwrap()))
    };
    let blob = json!({"type":"api-request-blob","sessionId":SESSION,"hash":hash(body.clone()),"message":body});
    let mut a = request(
        SESSION,
        "q1",
        "8a76dede2322cf82694e92cf9132071a294b547c8203f6e1d8c203fe2ff590b3",
        "model-a",
        TIED,
    );
    a["tail"] = json!([blob["hash"]]);
    a["requestDigest"] = json!(hash(
        json!({"messages":[body],"model":"model-a","system":[{"text":"System A","type":"text"}],"tools":[{"name":"tool_a"}]})
    ));
    append(
        &home,
        FILE,
        &[
            prompt("prompt-a", "", EARLY),
            shape(
                SESSION,
                a["shapeHash"].as_str().unwrap(),
                "System A",
                "tool_a",
            ),
            a,
            response("answer", "prompt-a", "provider", Some("q1"), Some(LATE)),
            blob.clone(),
        ],
    );
    let target = message("answer");
    let citation = |d: &Daemon| {
        read(d, &target)
            .into_iter()
            .find_map(|item| match item.kind {
                ItemKind::Text { text }
                    if text.contains("matches input ") && text.contains("(project)") =>
                {
                    Some(text)
                }
                _ => None,
            })
            .expect("matching revision")
    };
    let before = {
        let runtime = captured(&home, 1 << 16);
        citation(&runtime.daemon)
    };
    std::fs::write(&path, "Replaced").unwrap();
    let runtime = captured(&home, 1 << 16);
    let pool = home.reads();
    let reader = pool.reader().unwrap();
    let file = reader
        .known_watched_input_at("test-machine", path.as_os_str().as_encoded_bytes())
        .unwrap()
        .unwrap();
    let head = reader.latest_stored_chain(&file.input_id).unwrap().unwrap();
    assert_eq!(
        reader
            .stored_range(
                &file.input_id,
                head.chain,
                0,
                head.length,
                &reader.blob_reader().unwrap()
            )
            .unwrap(),
        b"Replaced"
    );
    assert_eq!(citation(&runtime.daemon), before);
    let mut request = context_request(&target);
    request.delivery = ReadDelivery::Stream;
    let records = stream_records(&runtime.daemon, at_capture(request));
    assert_eq!(
        records
            .iter()
            .filter(|r| matches!(r.record(),Some(Record::Event(e)) if e.event.data==blob))
            .count(),
        1
    );
}
