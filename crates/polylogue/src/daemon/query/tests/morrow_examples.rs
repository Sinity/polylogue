//! The query examples over the Morrow archive built by the real
//! loop and import (`examples/morrow/expected/main/expected.json`).
//!
//! Each example is compared by the shape of its expected value. Examples
//! that need a feature not built yet are listed in [`GAPS`] with the reason;
//! a listed example that starts to match fails the test, so the list is
//! removed from as features land.

use super::fixture_context;
use super::run;
use crate::daemon::query::*;
use polylogue_testkit::{Morrow, MorrowSet, morrow_dir, short};
use std::collections::BTreeMap;

/// 2026-10-08 12:00 Europe/Warsaw (`FACTS.md`, the examples' clock).
const NOW: i64 = 1_791_453_600_000;

/// Examples that do not match yet, by number, with what they wait for.
const GAPS: &[(&str, &str)] = &[
    (
        "3",
        "cost: the example prices from its own table (FACTS.md), not the real price catalog",
    ),
    ("21", "seq() does not yet take search words over tool calls"),
    (
        "34",
        "an empty repo: result does not yet list the known repositories",
    ),
    ("38", "tree cost differs from the historical example prices"),
];

fn archive_with_notes() -> Morrow {
    use polylogue_model::annotation::{AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink};
    use polylogue_model::{Block, Reference};
    use polylogue_testkit::session;

    let archive = Morrow::build(MorrowSet::Main);
    let decision = {
        let pool = archive.reads();
        let reader = pool.reader().unwrap();
        reader
            .messages(&session(2), false)
            .unwrap()
            .into_iter()
            .find(|message| {
                message.blocks.iter().any(|block| {
                    matches!(block,
                Block::Text { text } if text.contains("let's use chrono, not time"))
                })
            })
            .unwrap()
            .id
    };
    let mut runtime = crate::test_daemon::start_runtime(&archive.root, archive.config()).unwrap();
    for (id, kind, key, value, targets) in [
        (
            "morrow-project",
            AnnotationKind::Tag,
            Some("project:morrow"),
            None,
            [1, 2, 4, 5, 6]
                .into_iter()
                .map(|n| Reference::Session(session(n)))
                .collect(),
        ),
        (
            "morrow-research",
            AnnotationKind::Tag,
            Some("research"),
            None,
            vec![Reference::Session(session(7))],
        ),
        (
            "morrow-decision",
            AnnotationKind::Decision,
            None,
            Some("decided: chrono, not time"),
            vec![Reference::Message(decision)],
        ),
    ] {
        let invocation = runtime
            .daemon
            .invocation(&polylogue_model::authorship::Authorship {
                author: polylogue_model::Author::Operator,
                via: polylogue_model::authorship::Channel::Cli,
            });
        crate::test_answers::ok(crate::daemon::service::write(
            &runtime.daemon,
            &invocation,
            id.into(),
            polylogue_model::user::UserWrite::Assert {
                annotations: vec![NewAnnotation {
                    kind,
                    key: key.map(Into::into),
                    value: value.map(|value| serde_json::json!(value)),
                    links: targets
                        .into_iter()
                        .map(|reference| NewAnnotationLink {
                            role: LinkRole::About,
                            reference,
                        })
                        .collect(),
                    valid_until: None,
                }],
            },
        ));
    }
    runtime.shutdown().unwrap();
    archive
}

fn ask(text: &str) -> QueryRequest<'_> {
    QueryRequest {
        text,
        cursor: None,
        page_size: Some(1000),
        why: false,
        session: None,
        context: fixture_context(NOW, "Europe/Warsaw", 240),
        embeddings: false,
        ranking_identity: None,
        near: None,
        fields: &[],
    }
}

fn rows(v: &Value) -> &[Value] {
    v["rows"].as_array().map_or(&[], Vec::as_slice)
}

fn s(v: &Value) -> String {
    short(v.as_str().unwrap_or(""))
}

/// The session a row names: a session row's `id`, any other row's `session`.
fn row_session(r: &Value) -> String {
    if r["session"].is_string() {
        s(&r["session"])
    } else {
        s(&r["id"])
    }
}

/// The group key of a grouped row: its one non-count field.
fn group_key(r: &Value) -> String {
    r.as_object()
        .and_then(|o| o.iter().find(|(k, _)| k.as_str() != "count"))
        .map(|(_, v)| s(v))
        .unwrap_or_default()
}

/// Compares one example's result with its expected value; `Err` says how
/// they differ.
fn compare(
    reader: &Reader<'_>,
    number: &str,
    got: &Result<Value, Failure>,
    want: &Value,
) -> Result<(), String> {
    let v = match (got, want) {
        (Err(f), _) if want.get("outcome") == Some(&json!("error")) => {
            if number == "33" {
                assert_eq!(f.code(), want["code"].as_str().unwrap());
                assert_eq!(f.message, want["message"].as_str().unwrap());
            }
            if number == "35" {
                let detail =
                    super::query_failure_detail(f, query_language::ErrorKind::UnknownField, 0);
                super::assert_same_query(detail["suggestion"].as_str().unwrap(), "repo:morrow");
            }
            return Ok(());
        }
        (Err(f), _) => return Err(format!("error {} {}", f.code(), f.message)),
        (Ok(v), _) => v,
    };
    let differ = |got: String, want: String| {
        if got == want {
            Ok(())
        } else {
            Err(format!("got {got}, want {want}"))
        }
    };
    match want {
        Value::Number(n) => differ(
            rows(v)
                .first()
                .map_or(json!(null), |r| r["count"].clone())
                .to_string(),
            n.to_string(),
        ),
        Value::Array(items) if number == "31" => {
            use polylogue_model::{Block, Reference};
            let mut got: Vec<_> = rows(v)
                .iter()
                .map(|note| json!([note["value"], note["about"]]).to_string())
                .collect();
            let mut wanted = Vec::new();
            for item in items {
                let number = item[1]
                    .as_str()
                    .unwrap()
                    .strip_prefix('#')
                    .unwrap()
                    .parse::<u8>()
                    .unwrap();
                let prompt = item[2].as_str().unwrap();
                let message = reader
                    .messages(&polylogue_testkit::session(number), false)
                    .map_err(|error| error.to_string())?
                    .into_iter()
                    .find(|message| {
                        message.blocks.iter().any(|block| {
                            matches!(block,
                            Block::Text { text } if text == prompt)
                        })
                    })
                    .ok_or_else(|| format!("decision target prompt missing in #{number}"))?;
                wanted
                    .push(json!([item[0], Reference::Message(message.id).to_string()]).to_string());
            }
            got.sort();
            wanted.sort();
            differ(format!("{got:?}"), format!("{wanted:?}"))
        }
        Value::Array(items) if items.iter().all(Value::is_string) => {
            let got: Vec<String> = rows(v).iter().map(row_session).collect();
            let want: Vec<String> = items.iter().map(s).collect();
            differ(format!("{got:?}"), format!("{want:?}"))
        }
        Value::Array(items) => {
            // Messages, tool calls and links: compared by the session (or
            // the link's parent and child) and, where given, the command
            // and exit code or kind; sorted, since a text search ranks.
            let mut got: Vec<String> = rows(v)
                .iter()
                .map(|r| match number {
                    "15" => format!(
                        "{} {} {}",
                        row_session(r),
                        r["command"].as_str().unwrap_or(""),
                        r["exit_code"]
                    ),
                    "36" => format!(
                        "{} {} {}",
                        s(&r["parent"]),
                        s(&r["child"]),
                        r["kind"].as_str().unwrap_or("")
                    ),
                    _ => row_session(r),
                })
                .collect();
            let mut want: Vec<String> = items
                .iter()
                .map(|i| {
                    let i = i.as_array().unwrap();
                    match number {
                        "15" => format!("{} {} {}", s(&i[0]), i[1].as_str().unwrap(), i[2]),
                        "36" => format!("{} {} {}", s(&i[0]), s(&i[1]), i[2].as_str().unwrap()),
                        _ => s(&i[0]),
                    }
                })
                .collect();
            if number != "32" && number != "24" {
                got.sort();
                want.sort();
            }
            differ(format!("{got:?}"), format!("{want:?}"))
        }
        Value::Object(o) if o.contains_key("count") => {
            let r = rows(v).first().cloned().unwrap_or(json!({}));
            let mut diffs = Vec::new();
            for (k, w) in o {
                let g = &r[k.as_str()];
                let same = match (g.as_f64(), w.as_f64()) {
                    (Some(a), Some(b)) => (a - b).abs() < 1e-9,
                    _ => g == w,
                };
                if !same {
                    diffs.push(format!("{k}: got {g}, want {w}"));
                }
            }
            if diffs.is_empty() {
                Ok(())
            } else {
                Err(diffs.join("; "))
            }
        }
        Value::Object(o) if o.contains_key("outcome") => {
            let mut diffs = Vec::new();
            if v["outcome"] != o["outcome"] {
                diffs.push(format!("outcome {} want {}", v["outcome"], o["outcome"]));
            }
            if let Some(Value::Array(ids)) = o.get("rows") {
                let got: Vec<String> = rows(v).iter().map(row_session).collect();
                let want: Vec<String> = ids.iter().map(s).collect();
                if got != want {
                    diffs.push(format!("rows {got:?} want {want:?}"));
                }
            }
            if let Some(want) = o.get("known repos")
                && v.get("known_repos") != Some(want)
            {
                diffs.push(format!(
                    "known repositories {} want {want}",
                    v.get("known_repos").unwrap_or(&Value::Null)
                ));
            }
            if diffs.is_empty() {
                Ok(())
            } else {
                Err(diffs.join("; "))
            }
        }
        Value::Object(o) => {
            // A grouped count: key → count.
            let got: BTreeMap<String, u64> = rows(v)
                .iter()
                .map(|r| (group_key(r), r["count"].as_u64().unwrap_or(0)))
                .collect();
            let Some(want) = o
                .iter()
                .map(|(k, c)| Some((k.clone(), c.as_u64()?)))
                .collect::<Option<BTreeMap<String, u64>>>()
            else {
                return Err(format!("not compared: {want}"));
            };
            differ(format!("{got:?}"), format!("{want:?}"))
        }
        _ => Err(format!("unexpected expected value {want}")),
    }
}

pub(in crate::daemon::query::tests) fn codex_message_counts_include_script_commands(
    pool: &polylogue_store::ReadPool,
) {
    let reader = pool.reader().unwrap();
    let result = run(
        &reader,
        ask("messages where origin:codex | group by session | count"),
    )
    .unwrap();
    let counts: BTreeMap<_, _> = rows(&result)
        .iter()
        .map(|row| (group_key(row), row["count"].as_u64().unwrap()))
        .collect();
    assert_eq!(
        counts,
        BTreeMap::from([("#5".into(), 13), ("#6".into(), 10)])
    );
}

fn example_cases(number: &str, text: &str, want: &Value) -> Vec<(String, Value)> {
    match (number, want) {
        // The published model example also specifies two alternate scopes.
        ("29", Value::Object(outcomes)) => vec![
            (text.to_owned(), outcomes["default"].clone()),
            (format!("{text} kind:*"), outcomes["kind:*"].clone()),
            (
                "model:unknown".to_owned(),
                outcomes["model:unknown"].clone(),
            ),
        ],
        _ => vec![(text.to_owned(), want.clone())],
    }
}

fn the_query_examples_match_on_the_real_archive(pool: &polylogue_store::ReadPool) {
    let r = pool.reader().unwrap();
    let expected: Value = serde_json::from_str(
        &std::fs::read_to_string(morrow_dir().join("expected/main/expected.json")).unwrap(),
    )
    .unwrap();
    let mut wrong = Vec::new();
    for (key, want) in expected["queries"].as_object().unwrap() {
        let (number, text) = key.split_once(' ').unwrap();
        let cases = example_cases(number, text, want);
        let mut failures = Vec::new();
        for (q, want) in &cases {
            if let Err(why) = compare(&r, number, &run(&r, ask(q)), want) {
                failures.push(format!("{q}: {why}"));
            }
        }
        let gap = GAPS.iter().find(|(n, _)| *n == number);
        match (gap, failures.is_empty()) {
            (None, false) => wrong.push(format!("example {number}: {}", failures.join(" | "))),
            (Some((_, why)), true) => wrong.push(format!(
                "example {number} now matches; remove it from GAPS ({why})"
            )),
            _ => {}
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Every example query, paged by cursor at every page size from 1 to one
/// more than its rows, concatenates to its unpaged rows, and every page
/// carries the unpaged count.
fn pages_of_every_size_concatenate_to_the_whole_answer(pool: &polylogue_store::ReadPool) {
    let r = pool.reader().unwrap();
    let expected: Value = serde_json::from_str(
        &std::fs::read_to_string(morrow_dir().join("expected/main/expected.json")).unwrap(),
    )
    .unwrap();
    let mut wrong = Vec::new();
    for (key, expected) in expected["queries"].as_object().unwrap() {
        let (number, text) = key.split_once(' ').unwrap();
        for (text, expected) in example_cases(number, text, expected) {
            let whole = match run(&r, ask(&text)) {
                Err(failure) if expected.get("outcome") == Some(&json!("error")) => {
                    compare(&r, number, &Err(failure), &expected)
                        .unwrap_or_else(|why| panic!("{key}: {why}"));
                    continue;
                }
                // GAPS documents example 21's unsupported sequence search words.
                // Its syntax has no executable answer to page yet.
                Err(failure) if number == "21" && GAPS.iter().any(|(gap, _)| *gap == number) => {
                    assert_eq!(failure.code(), "invalid_query", "{key}: {failure:?}");
                    assert!(
                        failure.message.contains("for tool calls use"),
                        "{key}: {failure:?}"
                    );
                    continue;
                }
                Err(failure) => panic!("{key}: {} {}", failure.code(), failure.message),
                Ok(whole) => {
                    assert_ne!(
                        expected.get("outcome"),
                        Some(&json!("error")),
                        "{key}: the published refusal unexpectedly succeeded"
                    );
                    whole
                }
            };
            let want = rows(&whole);
            for size in 1..=want.len() as u64 + 1 {
                let mut got = Vec::new();
                let mut cursor: Option<String> = None;
                loop {
                    let page = run(
                        &r,
                        QueryRequest {
                            page_size: Some(size),
                            cursor: cursor.as_deref(),
                            ..ask(&text)
                        },
                    )
                    .unwrap_or_else(|f| panic!("{key} by {size}: {} {}", f.code(), f.message));
                    if page["count"] != whole["count"] {
                        wrong.push(format!(
                            "{key} by {size}: count {} of {}",
                            page["count"], whole["count"]
                        ));
                    }
                    got.extend(rows(&page).iter().cloned());
                    cursor = page["next"].as_str().map(str::to_owned);
                    if cursor.is_none() {
                        break;
                    }
                }
                if got != want {
                    wrong.push(format!("{key} by {size}: the pages differ from the rows"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A query whose ID condition names no session answers `empty` (exit 1),
/// as `--json` prints it and over MCP, and its negation holds for every
/// session (docs/query.md, References).
#[test]
fn a_query_on_an_absent_id_answers_empty() {
    let archive = Morrow::build(MorrowSet::Main);
    let mut config = archive.config();
    // This fixture supplies a complete durable record. Watching its home
    // would introduce a separate discovery phase with unknown coverage.
    config.captures = false;
    let mut runtime = crate::test_daemon::start_runtime(&archive.root, config).unwrap();
    let mut server =
        crate::daemon::server::Server::start(std::sync::Arc::clone(&runtime.daemon)).unwrap();
    // Caught up, search filled included: a query answered while texts wait
    // for the search index is degraded, not empty.
    let mut wait = crate::test_daemon::Call::new("status", serde_json::json!({"wait": "60s"}));
    wait.request.deadline = command_surface::Deadline::None;
    let status = crate::protocol::into_value(wait.answer(&runtime.daemon)).unwrap();
    assert_eq!(status["caught_up"], true, "{status}");
    let absent = "sessions where id:claude-code:7f3a2c10-0009-4000-8000-000000000009";
    let answer = crate::test_daemon::Call::new("rows", serde_json::json!({ "selection": absent }))
        .answer(&runtime.daemon);
    assert_eq!(answer.exit_code(), 1, "{answer:?}");
    let printed = serde_json::to_value(&answer).unwrap();
    assert_eq!(printed["outcome"], "empty", "{printed}");
    assert_eq!(
        printed["value"]["reply"]["rows"],
        serde_json::json!([]),
        "{printed}"
    );
    let over_mcp = crate::mcp::tests::structured_call_as(
        &polylogue_store::paths::HomePaths::of(&archive.root),
        "rows",
        serde_json::json!({ "selection": absent })
            .as_object()
            .unwrap()
            .clone(),
        "absent-id",
    );
    assert_eq!(over_mcp.exit_code(), 1, "{over_mcp:?}");
    assert_eq!(serde_json::to_value(&over_mcp).unwrap()["outcome"], "empty");
    // Its negation is false for no session: it keeps every session that
    // excluding a present one keeps, and that one.
    let count = |selection: &str| {
        crate::test_answers::ok(
            crate::test_daemon::Call::new("rows", serde_json::json!({ "selection": selection }))
                .answer(&runtime.daemon),
        )["reply"]["count"]
            .as_u64()
            .unwrap()
    };
    let without_absent =
        count("sessions where NOT id:claude-code:7f3a2c10-0009-4000-8000-000000000009");
    let without_first =
        count("sessions where NOT id:claude-code:7f3a2c10-0001-4000-8000-000000000001");
    assert!(without_first > 0);
    assert_eq!(without_absent, without_first + 1);
    server.shutdown().unwrap();
    runtime.shutdown().unwrap();
}

fn morrow_completion_offers_the_project_and_counts_mcp_calls(pool: &polylogue_store::ReadPool) {
    let reader = pool.reader().unwrap();
    // The sessions of the day set that recorded /home/op/morrow or a
    // directory in it.
    let projects = reader.completion_values("project", "mor").unwrap();
    assert_eq!(projects.len(), 1, "{projects:?}");
    assert_eq!(projects[0].value, "morrow");
    // One annotation links five sessions. The ordinary listing folds #6 into #5.
    let selected = run(&reader, ask("tag:project:morrow")).unwrap();
    assert_eq!(rows(&selected).len(), 4);

    // The annotation input has five calls, toolu_3001 through toolu_3005.
    let annotated = Morrow::build(MorrowSet::Annotation);
    let pool = annotated.reads();
    let reader = pool.reader().unwrap();
    let servers = reader.completion_values("mcp_server", "poly").unwrap();
    assert_eq!(servers.len(), 1);
    assert_eq!(servers[0].value, "polylogue");
    assert_eq!(servers[0].count, 5);
}

#[test]
fn morrow_examples_with_authored_notes() {
    let archive = archive_with_notes();
    let pool = archive.reads();
    the_query_examples_match_on_the_real_archive(&pool);
    pages_of_every_size_concatenate_to_the_whole_answer(&pool);
    morrow_completion_offers_the_project_and_counts_mcp_calls(&pool);
}
