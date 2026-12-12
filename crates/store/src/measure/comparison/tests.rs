use super::*;
use crate::fixture::writer::{WriterArchive, message_in};
use polylogue_model::{Block, Message, Role, Session, SessionId, SessionKind, Usage};

/// One message of `session` (full ID) with `text`, `at` ms (None: untimed).
fn said(session: &str, role: Role, text: &str, at: Option<i64>) -> Message {
    let mut message = message_in(
        session,
        &format!("{session}-m"),
        role,
        at.unwrap_or(0),
        vec![Block::Text { text: text.into() }],
    );
    if at.is_none() {
        message.at = None;
        message.at_quality = polylogue_model::TimeQuality::Unknown;
        message.at_precision = None;
    }
    message
}

fn session(id: &str) -> Session {
    Session::new(SessionId::parse(id).unwrap(), SessionKind::Main)
}

#[test]
fn comparisons_use_recorded_fields_and_keep_missing_values() {
    let mut f = WriterArchive::new();
    for (id, role, text, at) in [
        ("codex:a", Role::Assistant, "one", Some(0)),
        ("codex:b", Role::Assistant, "one two", Some(60000)),
        ("chatgpt:c", Role::User, "one two three", None),
    ] {
        f.write_session(session(id), vec![said(id, role, text, at)]);
    }
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let compared = compare(&reader, &Selection::default(), "origin,words,wall_span").unwrap();
    assert_eq!(compared.sessions.len(), 3);
    assert!(compared.varies.contains(&"origin".into()));
    assert!(compared.varies.contains(&"words".into()));
    assert_eq!(compared.unknown["wall_span"], 1);
    assert_eq!(compared.pending, 0);
    assert!(compared.varies.contains(&"wall_span".into()));
    assert!(compare(&reader, &Selection::default(), "unsupported").is_err());
}

#[test]
fn structural_comparison_does_not_read_bodies_usage_or_parents() {
    use rusqlite::hooks::{AuthAction, AuthContext, Authorization};
    let mut f = WriterArchive::new();
    for id in ["codex:a", "codex:b"] {
        f.write_session(session(id), vec![said(id, Role::Assistant, id, Some(0))]);
    }
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    reader
        .conn()
        .unwrap()
        .authorizer(Some(|context: AuthContext<'_>| match context.action {
            AuthAction::Read {
                table_name: "message" | "block" | "tool_call" | "session_link" | "text",
                ..
            } => Authorization::Deny,
            _ => Authorization::Allow,
        }))
        .unwrap();
    let compared = compare(&reader, &Selection::default(), "").unwrap();
    assert_eq!(compared.pending, 0);
    assert_eq!(compared.sessions.len(), 2);
}

#[test]
fn pending_populations_do_not_serve_stale_values_and_single_reads_compute() {
    let mut f = WriterArchive::new();
    for id in ["codex:a", "codex:b"] {
        f.write_session(session(id), vec![said(id, Role::User, "one", Some(0))]);
    }
    // Answers appended while the summary worker is held: both sessions are
    // pending until it folds them.
    let pause = f.writer.sender().pause_summary_for_test();
    for (i, id) in ["codex:a", "codex:b"].into_iter().enumerate() {
        let mut answer = message_in(
            id,
            &format!("{id}-new-{i}"),
            Role::Assistant,
            60000,
            vec![Block::Text {
                text: "one two".into(),
            }],
        );
        answer.model = None;
        f.write_from_underived(&format!("input-{}", &id[6..]), session(id), vec![answer]);
    }
    pause.wait().unwrap();
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let population = compare(&reader, &Selection::default(), "words,wall_span").unwrap();
    assert_eq!(population.pending, 2);
    assert!(
        population
            .sessions
            .iter()
            .all(|s| s.values.values().all(Value::is_null))
    );
    let one = compare(
        &reader,
        &Selection::one(f.session_pk("codex:a")),
        "words,wall_span",
    )
    .unwrap();
    assert_eq!(one.pending, 0);
    assert_eq!(one.sessions[0].values["words"], 3);
    assert_eq!(one.sessions[0].values["wall_span"], 60000);
    drop(reader);
    drop(pool);
    pause.release();
}

#[test]
fn cost_comparison_keeps_integer_nano_usd_and_unknown_totals() {
    // 250 nano-USD an input token; an odd count gives a cost above 2^54
    // that is not a multiple of four, which a 64-bit float cannot hold.
    const TOKENS: u64 = 72_057_594_037_929;
    let dir = tempfile::tempdir().unwrap();
    let prices =
        serde_json::from_value(serde_json::json!({"synthetic": {"input":0.001,"output":0}}))
            .unwrap();
    let mut f = WriterArchive::priced_at(
        dir.path(),
        std::sync::Arc::new(polylogue_model::Catalog::builtin().with_overrides(prices)),
    );
    for (id, model, tokens) in [
        (
            "claude-code:known",
            Some("claude-3-haiku-20240307"),
            Some(TOKENS),
        ),
        ("claude-code:zero", Some("claude-3-haiku-20240307"), Some(0)),
        (
            "codex:exact",
            Some("synthetic"),
            Some(9_007_199_254_740_993),
        ),
        ("chatgpt:unknown", None, None),
    ] {
        let mut response = said(id, Role::Assistant, "priced", Some(1_000));
        response.model = model.map(str::to_owned);
        response.usage = Usage {
            input: tokens,
            output: tokens.map(|_| 0),
            ..Usage::default()
        };
        f.write_session(session(id), vec![response]);
    }
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let c = compare(&reader, &Selection::default(), "cost_nusd").unwrap();
    assert_eq!(c.unknown["cost_nusd"], 1);
    let cost = |id: &str| {
        c.sessions
            .iter()
            .find(|s| s.session == id)
            .unwrap_or_else(|| panic!("{id} is compared"))
            .values["cost_nusd"]
            .clone()
    };
    let known = i64::try_from(TOKENS * 250).unwrap();
    assert!(known > 1 << 54 && known % 4 != 0);
    assert_eq!(cost("claude-code:known"), known);
    assert_eq!(cost("claude-code:zero"), 0);
    assert!(cost("chatgpt:unknown").is_null());
    assert_eq!(cost("codex:exact"), 9_007_199_254_740_993_i64);
    assert_eq!(c.varies, ["cost_nusd"]);
}
