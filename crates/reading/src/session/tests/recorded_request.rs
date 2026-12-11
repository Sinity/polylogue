//! Read native Claude records through the ordinary typed context reader.
use super::long_answer::Services;
use super::*;
use crate::operation::{Context, Invocation};
use polylogue_model::user::RequestMetadata;
use polylogue_store::items::RecordTable;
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

fn catch_up(home: &ClaudeHome) {
    let (mut engine, _lock) = home.installed_engine(1 << 16);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
}

fn typed_request(target: &str) -> (Services, Arc<Context>, ReadRequest) {
    let clock = polylogue_model::WallClock::fixed("2026-10-07T10:00:00Z".parse().unwrap());
    let services = Services {
        requests: RequestMetadata::new("test-machine".into(), clock),
    };
    let invocation = Invocation::capture(&services.requests, &Context::worker_authorship("test"));
    let day = query_language::time::DaySetting::new(
        jiff::tz::TimeZone::UTC,
        jiff::civil::Time::constant(4, 0, 0, 0),
    )
    .unwrap();
    let operation = Arc::new(Context::standalone(invocation, day));
    let request = ReadRequest::new(
        target,
        ReadOptions {
            view: View::Context,
            ..ReadOptions::default()
        },
    );
    (services, operation, request)
}

fn read(reader: &Reader<'_>, target: &str) -> Vec<ReadItem> {
    let (services, operation, mut request) = typed_request(target);
    crate::resolve_start(reader, &operation, &mut request).unwrap();
    crate::page(reader, &services, &request, &operation, None)
        .unwrap()
        .0
        .document
        .items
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
    catch_up(&home);
    let pool = home.reads();
    let reader = pool.reader().unwrap();
    let dialogue = |range: &str| {
        let (services, operation, mut request) = typed_request(range);
        request.options.view = View::Dialogue;
        crate::page(&reader, &services, &request, &operation, None)
            .map(|(page, _)| page.document.items)
    };
    let canonical = dialogue("message:claude-code:head..claude-code:later").unwrap();
    item_with_text(&canonical, "Response part head");
    item_with_text(&canonical, "Response part tail");
    item_with_text(&canonical, "Synthetic prompt");
    assert_eq!(
        dialogue("message:claude-code:tail..claude-code:later").unwrap(),
        canonical
    );
    assert_eq!(
        dialogue("message:claude-code:prompt-a..claude-code:tail").unwrap(),
        dialogue("message:claude-code:prompt-a..claude-code:head").unwrap(),
    );
    assert!(matches!(
        dialogue("message:claude-code:later..claude-code:tail"),
        Err(Error::BadRequest(Reason::RangeEndsBeforeStart {}))
    ));
    assert!(matches!(
        dialogue("message:claude-code:tail..claude-code:foreign"),
        Err(Error::BadRequest(Reason::RangeAcrossSessions {}))
    ));
    assert!(matches!(
        dialogue("message:claude-code:tail..claude-code:missing"),
        Err(Error::NotFound(_))
    ));
    let context = read(&reader, "message:claude-code:head..claude-code:tail");
    item_with_text(
        &context,
        "Recorded request q2 by harness version 2.2.0: model model-b",
    );
    let difference = |from: &str| {
        let (services, operation, mut request) = typed_request(&message("later"));
        request.options.diff = Some(from.into());
        crate::page(&reader, &services, &request, &operation, None)
            .map(|(page, _)| page.document.items)
    };
    let canonical = difference("claude-code:head").unwrap();
    item_with_text(&canonical, "Response part tail");
    assert_eq!(difference("claude-code:tail").unwrap(), canonical);
    assert!(matches!(
        difference("claude-code:foreign"),
        Err(Error::NotFound(_))
    ));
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
    assert_eq!(
        serde_json::from_slice::<Value>(&record.bytes).unwrap(),
        *expected
    );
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
    catch_up(&home);
    {
        let pool = home.reads();
        let reader = pool.reader().unwrap();
        let response = read(&reader, &message("part-a2"));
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
    catch_up(&home);

    let pool = home.reads();
    let reader = pool.reader().unwrap();
    let a_label = "Recorded request q1 by harness version 2.2.0: model model-a";
    let b_label = "Recorded request q2 by harness version 2.2.0: model model-b";
    for part in ["part-a1", "part-a2"] {
        let page = read(&reader, &message(part));
        evidence(&reader, item_with_text(&page, a_label), &a);
        let reference = evidence(
            &reader,
            item_with_text(&page, "System prompt:\n\nSystem A"),
            &shape_a,
        );
        assert!(page.iter().any(|item| item.source.reference == reference &&
            matches!(&item.kind, ItemKind::Text { text } if text.starts_with("Tool definitions (1): tool_a;"))));
    }

    let joined = read(&reader, &message("part-x1"));
    assert_eq!(
        omission(&joined).2,
        "response parts name different requests (message:claude-code:part-x1, message:claude-code:part-x2)"
    );
    let first = read(&reader, "block:claude-code:part-x1#0");
    evidence(&reader, item_with_text(&first, a_label), &a);
    let second = read(&reader, "block:claude-code:part-x1#1");
    evidence(&reader, item_with_text(&second, b_label), &b);
    let alias = read(&reader, &message("part-x2"));
    evidence(&reader, item_with_text(&alias, b_label), &b);
    let (services, operation, mut historical) = typed_request(&message("part-x2"));
    historical.options.at =
        polylogue_model::Timestamp::parse_rfc3339("2026-10-07T10:00:00Z").map(ReadAt::Time);
    let (historical, _) = crate::page(&reader, &services, &historical, &operation, None).unwrap();
    evidence(
        &reader,
        item_with_text(&historical.document.items, b_label),
        &b,
    );

    let target = "block:claude-code:part-b#0";
    let page = read(&reader, target);
    let request_ref = evidence(&reader, item_with_text(&page, b_label), &b);
    let shape_ref = evidence(
        &reader,
        item_with_text(&page, "System prompt:\n\nSystem B"),
        &shape_b,
    );

    // A streamed context carries the cited originals even when they lie
    // beyond the selected response in the transcript.
    let (services, operation, mut request) = typed_request(target);
    request.delivery = ReadDelivery::Stream;
    let mut bytes = Vec::new();
    crate::stream(&reader, &services, &request, &operation, &mut bytes).unwrap();
    let records: Vec<ReadRecord> = std::str::from_utf8(&bytes)
        .unwrap()
        .split("\n\n")
        .filter_map(|event| event.strip_prefix("event: record\ndata: "))
        .map(|record| serde_json::from_str(record).unwrap())
        .collect();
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
    catch_up(&home);
    let pool = home.reads();
    let reader = pool.reader().unwrap();

    let missing = read(&reader, &message("part-missing"));
    let (source, state, why) = omission(&missing);
    assert_eq!(source.reference, message("part-missing"));
    assert!(matches!(state, ValueState::Unavailable { .. }));
    assert!(why.contains("names request missing, which is missing from this session"));

    let unlinked = read(&reader, &message("part-unlinked"));
    assert_eq!(omission(&unlinked).1, &ValueState::NotRecorded);

    let conflict = read(&reader, &message("part-conflict"));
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

    let no_shape = read(&reader, &message("part-no-shape"));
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
    catch_up(&home);
    let pool = home.reads();
    let reader = pool.reader().unwrap();

    assert_eq!(
        omission(&read(&reader, &message("before-clock"))).1,
        &ValueState::NotRecorded
    );
    let inferred = read(&reader, &message("one-candidate"));
    item_with_text(
        &inferred,
        "Candidate request inferred from recorded time by harness version 2.2.0: model early-model",
    );
    let tied = read(&reader, &message("tied-candidates"));
    assert!(matches!(omission(&tied).1, ValueState::Unknown { .. }));
    assert!(
        omission(&tied)
            .2
            .starts_with("conflicting requests tied at the latest recorded time (event:")
    );
    let latest = read(&reader, &format!("session:claude-code:{SESSION}"));
    assert_eq!(omission(&latest), omission(&tied));
}
