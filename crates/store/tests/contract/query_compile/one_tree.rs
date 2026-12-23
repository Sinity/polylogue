//! A query runs as one tree whichever way it is prepared: its live run, the
//! re-run of the object stored for it and a splice of it as a saved query
//! answer with the same identity and the same rows.
use super::*;
use polylogue_model::{Block, Role, Session, SessionId, SessionKind, Title, TitleSource};
use polylogue_store::fixture::writer::{WriterArchive, message_in};

/// A session titled with the word "Unknown", one with no title, messages
/// of a model whose name holds "unknown" and of none, a thinking block
/// with the word, and notes whose values are "1" and "Unknown".
fn fixture() -> WriterArchive {
    let mut fixture = WriterArchive::new();
    for (id, title, model) in [
        (
            "titled",
            Some("Unknown error in build"),
            Some("unknown-model"),
        ),
        ("untitled", None, None),
    ] {
        let session = format!("claude-code:{id}");
        let mut blocks = vec![Block::Text {
            text: "a reply".into(),
        }];
        if title.is_some() {
            blocks.push(Block::Thinking {
                summary: None,
                text: Some("Unknown cause of the failure".into()),
                signature: None,
                redacted: false,
            });
        }
        let mut message = message_in(
            &session,
            &format!("{session}-reply"),
            Role::Assistant,
            1_000,
            blocks,
        );
        message.model = model.map(str::to_owned);
        fixture.write_session(
            Session {
                title: title.map(|text| Title {
                    text: text.into(),
                    source: TitleSource::Generated,
                }),
                ..Session::new(SessionId::parse(&session).unwrap(), SessionKind::Main)
            },
            vec![message],
        );
    }
    for value in ["1", "Unknown"] {
        fixture.note("note", None, Some(value), "session:claude-code:titled");
    }
    fixture
}

fn answer(fixture: &WriterArchive, program: &Program) -> Vec<serde_json::Value> {
    let reads = fixture.reads().unwrap();
    let reader = reads.reader().unwrap();
    let mut rows = reader.query_rows(program).unwrap();
    for row in &mut rows {
        polylogue_store::query::execute::present(program, row).unwrap();
    }
    rows
}

/// What a program answers: its rows, or, for a similarity read (which
/// needs vectors the fixture does not hold), the text it embeds.
fn outcome(fixture: &WriterArchive, program: &Program) -> serde_json::Value {
    match &program.near {
        Some(near) => serde_json::to_value(near).unwrap(),
        None => serde_json::Value::Array(answer(fixture, program)),
    }
}

/// Spellings whose meaning turns on a value's quoted flag, one for each
/// place execution reads it: the match test (`unknown` as a missing value),
/// the words indexes (`output:`, `thinking:`), similarity text, saved-query
/// parameters, and an expression's literal (a bare number against a text,
/// a JSON and a money column).
const QUOTING: &[&str] = &[
    "sessions where title:Unknown",
    "sessions where title:unknown",
    "sessions where title:\"Unknown\"",
    "sessions where title:UNKNOWN",
    "messages where model:Unknown",
    "messages where model:UNKNOWN",
    "messages where model ~ Unknown",
    "sessions where title = Unknown",
    "messages where thinking:Unknown",
    "messages where thinking:\"Unknown cause\"",
    "messages where output:Unknown",
    "messages where similar:Unknown",
    "messages where similar:\"Unknown error\"",
    "annotations where value:Unknown",
    "annotations where value = Unknown",
    "annotations where value = 1",
    "annotations where value = \"1\"",
    "annotations where len(value) > 0",
    "sessions where cost > 1",
    "sessions where cost * 2 > 0.5",
];

/// The live run of `text` under `options`, after checking that the re-run
/// of its stored object and a splice of that object answer the same.
fn alike(
    fixture: &WriterArchive,
    text: &str,
    plan: &polylogue_query::plan::Plan,
    program: &Program,
    options: &Options,
) -> serde_json::Value {
    let live = outcome(fixture, program);
    let object = plan.query_object().unwrap();
    let rerun = polylogue_query::plan::rerun(&object).unwrap();
    assert_eq!(rerun.query_id(), plan.query_id(), "{text}");
    assert_eq!(
        outcome(fixture, &lower(&rerun, options).unwrap()),
        live,
        "{text}: re-run"
    );
    let mut saved = opts().bindings();
    saved.saved = polylogue_query::plan::CheckedQuery::check(object.clone())
        .and_then(|checked| checked.saved_queries())
        .unwrap();
    let spliced = polylogue_query::plan::prepare(&format!("query:{}", object.id), &saved).unwrap();
    assert_eq!(
        outcome(fixture, &lower(&spliced, &opts()).unwrap()),
        live,
        "{text}: splice"
    );
    live
}

/// The sessions a live answer holds, by ID.
fn sessions(text: &str, answer: &serde_json::Value) -> Vec<&'static str> {
    let serde_json::Value::Array(rows) = answer else {
        panic!("{text}: no rows");
    };
    rows.iter()
        .map(|row| {
            ["claude-code:titled", "claude-code:untitled"]
                .into_iter()
                .find(|id| row.to_string().contains(&format!("\"{id}\"")))
                .unwrap_or_else(|| panic!("{text}: {row}"))
        })
        .collect()
}

#[test]
fn a_live_run_its_rerun_and_its_splice_answer_alike() {
    let fixture = fixture();
    let options = opts();
    let shipped = polylogue_model::saved_queries::SHIPPED_QUERIES
        .iter()
        .map(|shipped| shipped.text);
    let mut live = std::collections::BTreeMap::new();
    for (text, required) in QUOTING
        .iter()
        .map(|text| (*text, true))
        .chain(shipped.map(|text| (text, false)))
    {
        let prepared = polylogue_query::compile(text, &options)
            .and_then(|plan| lower(&plan, &options).map(|program| (plan, program)));
        let (plan, program) = match prepared {
            Ok(prepared) => prepared,
            // A shipped query that needs a caller (`here`) runs only for one.
            Err(_) if !required => continue,
            Err(error) => panic!("{text}: {error:?}"),
        };
        live.insert(text, alike(&fixture, text, &plan, &program, &options));
    }
    // Every quoting spelling and every shipped query but those that need a
    // caller; at least one shipped query does.
    let shipped = polylogue_model::saved_queries::SHIPPED_QUERIES.len();
    assert!(
        live.len() > QUOTING.len() && live.len() < QUOTING.len() + shipped,
        "{} queries compared",
        live.len()
    );
    // A written value is a value; only the bare keyword asks for a missing one.
    for text in [
        "sessions where title:Unknown",
        "sessions where title:\"Unknown\"",
        "sessions where title:UNKNOWN",
    ] {
        assert_eq!(
            sessions(text, &live[text]),
            ["claude-code:titled"],
            "{text}"
        );
    }
    let text = "sessions where title:unknown";
    assert_eq!(sessions(text, &live[text]), ["claude-code:untitled"]);
}

/// A saved query's parameter takes the value the caller wrote: a value
/// stays a value in the body, and the bare keyword stays a missing value.
#[test]
fn a_saved_parameter_answers_alike_live_and_rerun() {
    let fixture = fixture();
    let definitions = named(&[("by-title", "sessions where title:$title")]);
    for (text, expected) in [
        ("query:by-title(title=Unknown)", "claude-code:titled"),
        (
            "sessions where query:by-title(title=Unknown)",
            "claude-code:titled",
        ),
        ("query:by-title(title=\"Unknown\")", "claude-code:titled"),
        ("query:by-title(title=unknown)", "claude-code:untitled"),
        (
            "sessions where query:by-title(title=unknown)",
            "claude-code:untitled",
        ),
    ] {
        let plan = polylogue_query::plan::prepare(text, &definitions)
            .unwrap_or_else(|error| panic!("{text}: {error:?}"));
        let program = lower(&plan, &opts()).unwrap();
        let live = alike(&fixture, text, &plan, &program, &opts());
        assert_eq!(sessions(text, &live), [expected], "{text}");
    }
}

#[test]
fn a_spliced_prose_term_keeps_the_callers_same_position_filter() {
    let mut fixture = WriterArchive::new();
    let session = "claude-code:shared";
    fixture.write_session(
        Session::new(SessionId::parse(session).unwrap(), SessionKind::Main),
        [("user", Role::User), ("assistant", Role::Assistant)]
            .into_iter()
            .map(|(id, role)| {
                message_in(
                    session,
                    &format!("claude-code:{id}"),
                    role,
                    1_000,
                    vec![Block::Text {
                        text: "a reply".into(),
                    }],
                )
            })
            .collect(),
    );
    // The saved phrase and the caller's role filter are both bytes 15..24
    // of their own source. Only the ranked term leaves the scope.
    let definitions = named(&[("by-reply", r#"messages where "a reply""#)]);
    let plan = polylogue_query::plan::prepare("query:by-reply role:user", &definitions).unwrap();
    let object = plan.query_object().unwrap();
    let frozen = polylogue_query::plan::rerun(&object).unwrap();
    for plan in [plan, frozen] {
        let mut program = lower(&plan, &opts()).unwrap();
        let rows = &program.statements;
        assert!(rows.hydration.is_some(), "ranked search should page by key");
        // The whole ranking, and the plan that reads the best hits first.
        let plans = answer(&fixture, &program);
        program.statements.search = None;
        let rows = answer(&fixture, &program);
        assert_eq!(rows, plans);
        let ids: Vec<_> = rows.iter().map(|row| &row["id"]).collect();
        assert_eq!(ids, [&serde_json::json!("claude-code:user")]);
    }
}

#[test]
fn a_spliced_body_error_keeps_its_own_unicode_source() {
    let definitions = named(&[("by-repo", r#"sessions where repo:"é" "-""#)]);
    let text = r#"query:by-repo title:"猫""#;
    let error = compile_named(text, &definitions).unwrap_err();
    let QueryError::Invalid { message, position } = error else {
        panic!("{error:?}");
    };
    assert_eq!(position, 0);
    assert!(message.contains("in query:by-repo"), "{message}");
    assert!(message.contains("é"), "{message}");
    assert!(message.contains("no letter or digit"), "{message}");
}
