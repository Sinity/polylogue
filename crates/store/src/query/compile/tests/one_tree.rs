//! A query runs as one tree whichever way it is prepared: its live run, the
//! re-run of the object stored for it and a splice of it as a saved query
//! answer with the same identity and the same rows. A splice still formats
//! the expanded tree, parses that text and binds it again, which is how
//! every query was prepared before an ordinary one stopped being re-read,
//! so live against splice is the new preparation against the old one.
use super::*;
use crate::fixture::writer::{WriterArchive, message_in};
use polylogue_model::{Block, Role, Session, SessionId, SessionKind, Title, TitleSource};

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
        crate::query::execute::present(program, row).unwrap();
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
    let mut saved = opts(&[]);
    saved.saved = polylogue_query::plan::saved_query_bindings(&object).unwrap();
    let spliced = polylogue_query::compile(&format!("query:{}", object.id), &saved).unwrap();
    assert_eq!(
        outcome(fixture, &lower(&spliced, &saved).unwrap()),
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
    let options = opts(&[]);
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
    let options = opts(&[("by-title", "sessions where title:$title")]);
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
        let plan = polylogue_query::compile(text, &options)
            .unwrap_or_else(|error| panic!("{text}: {error:?}"));
        let program = lower(&plan, &options).unwrap();
        let live = alike(&fixture, text, &plan, &program, &options);
        assert_eq!(sessions(text, &live), [expected], "{text}");
    }
}
