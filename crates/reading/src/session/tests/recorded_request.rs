//! The context view shows the request a harness recorded: the newest one at
//! or before the place, with the system prompt and tools of the shape it
//! names (docs/transcripts.md, The context view).
use super::*;
use polylogue_model::{Event, Output, Session, SessionKind, TimeQuality, Timestamp};
use polylogue_store::fixture::writer::{WriterArchive, sid};
use serde_json::json;

const T0: i64 = 1_790_000_000_000;

fn event(kind: &str, at: i64, data: serde_json::Value) -> Event {
    Event {
        at_quality: TimeQuality::Unknown,
        at_precision: None,
        at_until: None,
        session: Some(sid("requests")),
        kind: kind.into(),
        at: Timestamp::from_unix_ms(at),
        after: None,
        range: None,
        data,
    }
}

fn shape(hash: &str, system: &str, tools: &[&str]) -> serde_json::Value {
    json!({
        "type": "api-request-shape",
        "shapeHash": hash,
        "shape": {
            "system": [{"type": "text", "text": system}],
            "tools": tools.iter().map(|name| json!({"name": name, "description": "synthetic"})).collect::<Vec<_>>(),
        },
    })
}

fn request(hash: &str, model: &str) -> serde_json::Value {
    json!({
        "type": "api-request",
        "version": "2.1.300",
        "shapeHash": hash,
        "params": {"model": model, "max_tokens": 64000, "output_config": {"effort": "high"}},
    })
}

fn texts(items: &[ReadItem]) -> Vec<String> {
    items
        .iter()
        .map(|item| match &item.kind {
            ItemKind::Text { text } => text.clone(),
            ItemKind::Omission { unit, why, .. } => format!("omitted {unit}: {why}"),
            other => format!("{other:?}"),
        })
        .collect()
}

#[test]
fn the_context_shows_the_recorded_request_at_its_place_and_names_a_missing_shape() {
    let mut archive = WriterArchive::new();
    archive.write_output(
        "input",
        "claude-code",
        "/synthetic/session.jsonl",
        Output {
            sessions: vec![Session::new(sid("requests"), SessionKind::Main)],
            events: vec![
                event(
                    "api_request_shape",
                    T0,
                    shape("first", "You are a synthetic agent.", &["Read", "Bash"]),
                ),
                event("api_request", T0 + 1, request("first", "claude-opus-5-5")),
                event(
                    "api_request_shape",
                    T0 + 5,
                    shape("second", "Second prompt.", &[]),
                ),
                event("api_request", T0 + 6, request("second", "claude-haiku-5-5")),
                event(
                    "api_request",
                    T0 + 9,
                    request("unrecorded", "claude-haiku-5-5"),
                ),
            ]
            .into_iter()
            .map(Into::into)
            .collect(),
            ..Output::default()
        },
        5,
    );
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let at = |time: i64| reader.recorded_request(&sid("requests"), time).unwrap();

    assert!(at(T0).is_none(), "no request yet");

    let first = at(T0 + 3).unwrap();
    assert_eq!(
        texts(&lay_out::request_items(&first)),
        [
            "Request recorded by harness version 2.1.300: model claude-opus-5-5, max_tokens 64000, effort high"
                .to_owned(),
            "System prompt:\n\nYou are a synthetic agent.".to_owned(),
            format!(
                "Tool definitions (2): Read, Bash; {} holds each in full",
                first.shape.as_ref().unwrap().reference
            ),
        ]
    );

    let second = at(T0 + 7).unwrap();
    assert_eq!(
        texts(&lay_out::request_items(&second))[1..],
        [
            "System prompt:\n\nSecond prompt.".to_owned(),
            "Tool definitions: none in the recorded request".to_owned(),
        ]
    );

    let missing = at(T0 + 10).unwrap();
    assert!(missing.shape.is_none());
    assert_eq!(
        texts(&lay_out::request_items(&missing))[1],
        "omitted system prompt, tool definitions: the request names shape unrecorded, which the session did not record"
    );
}
