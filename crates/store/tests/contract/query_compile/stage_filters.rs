//! A `| where` stage straight after the source joins its selection, except
//! where the conjunction would mean something else (docs/query.md, Stages).
use super::*;
use polylogue_model::{Block, Role, Session, SessionId, SessionKind};
use polylogue_store::fixture::writer::{WriterArchive, message_in};
use serde_json::Value;

/// Two sessions: `older` in east with a user prompt answered 2 s later, and
/// `newer` in west with a user prompt answered 20 s later.
fn fixture() -> WriterArchive {
    let mut fixture = WriterArchive::new();
    for (id, repo, start, answer) in [
        ("older", "east", 1_000, 3_000),
        ("newer", "west", 50_000, 70_000),
    ] {
        let session = format!("claude-code:{id}");
        let said = |suffix: &str, role, at| {
            message_in(
                &session,
                &format!("claude-code:{id}-{suffix}"),
                role,
                at,
                vec![Block::Text {
                    text: suffix.into(),
                }],
            )
        };
        fixture.write_session(
            Session {
                cwd: vec![format!("/checkouts/{repo}")],
                repo: Some(repo.into()),
                ..Session::new(SessionId::parse(&session).unwrap(), SessionKind::Main)
            },
            vec![
                said("prompt", Role::User, start),
                said("answer", Role::Assistant, answer),
            ],
        );
    }
    fixture
}

fn ids(fixture: &WriterArchive, text: &str) -> Vec<String> {
    let program = compile(text, &opts()).unwrap_or_else(|error| panic!("{text}: {error}"));
    let reads = fixture.reads().unwrap();
    let reader = reads.reader().unwrap();
    reader
        .query_rows(&program)
        .unwrap_or_else(|error| panic!("{text}: {error}"))
        .into_iter()
        .map(|mut row| {
            polylogue_store::query::execute::present(&program, &mut row).unwrap();
            row
        })
        .map(|row| match &row["id"] {
            Value::String(id) => id.clone(),
            other => panic!("{text}: id {other}"),
        })
        .collect()
}

/// `latest` is the newest session meeting the conditions beside it, so a later
/// stage narrows the newest session instead of choosing among its own rows.
#[test]
fn a_stage_after_last_narrows_the_newest_session() {
    let fixture = fixture();
    assert_eq!(
        ids(&fixture, "sessions where latest repo:east"),
        ["claude-code:older"]
    );
    assert!(ids(&fixture, "sessions where latest | where repo:east").is_empty());
    assert_eq!(
        ids(&fixture, "sessions where latest | where repo:west"),
        ["claude-code:newer"]
    );
}

/// An order condition in a stage still filters: only the prompt answered
/// within 5 s is kept, never every user message.
#[test]
fn an_order_condition_in_a_stage_still_selects() {
    let fixture = fixture();
    assert_eq!(
        ids(
            &fixture,
            "messages where role:user | where before(messages where role:assistant) within 5s | fields id"
        ),
        ["claude-code:older-prompt"]
    );
}

/// `| matches` reads its pattern from the stage that names it.
#[test]
fn matches_read_the_pattern_of_a_where_stage() {
    let fixture = fixture();
    let program = compile(
        "sessions where repo:east | where exists messages(role:assistant) | matches",
        &opts(),
    )
    .unwrap();
    let reads = fixture.reads().unwrap();
    let reader = reads.reader().unwrap();
    let rows = reader.query_rows(&program).unwrap();
    assert_eq!(rows.len(), 1, "{rows:?}");
}
