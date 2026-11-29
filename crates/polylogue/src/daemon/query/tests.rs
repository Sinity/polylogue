//! The query language end to end over small archives written row by row,
//! so the queries are tested apart from any parser. `morrow()` borrows the
//! Morrow example's session numbering but not its figures; the examples
//! themselves run on the real archive in `morrow_examples`.

use super::*;
use polylogue_store::SqlValue;
use polylogue_store::fixture::{CallFacts, Fixture, MessageFacts, SessionFacts};
use query_language::time::Clock;

/// Exercise the same resolution and Keep producer used by a Save step.
fn save_rows(reader: &Reader<'_>, ask: QueryRequest<'_>) -> Result<Value, Failure> {
    let (retained, references) = capture_selection(reader, &ask, None)?;
    save_selected(reader, ask, &retained, references.as_deref())
}

const DAY: i64 = 86_400_000;
/// 2026-10-01T12:00Z.
const OCT1: i64 = 1_790_856_000_000;

fn at(day: i64, hour: i64) -> Option<i64> {
    Some(OCT1 + (day - 1) * DAY + (hour - 12) * 3_600_000)
}

struct TestArchive {
    _dir: tempfile::TempDir,
    fx: Fixture,
}

fn msg<'a>(
    id: &'a str,
    role: &'a str,
    by: &'a str,
    text: &'a str,
    at: Option<i64>,
) -> MessageFacts<'a> {
    MessageFacts {
        id,
        role,
        written_by: by,
        prompt_kind: (by == "human").then_some("prose"),
        at,
        text: Some(text),
        ..MessageFacts::default()
    }
}

/// A message ID in its session's origin, as every stored message has.
fn scoped(session: &str, native_id: &str) -> String {
    use polylogue_model::{MessageId, NativeId, SessionId};
    MessageId::new(
        SessionId::parse(session).unwrap().origin().clone(),
        NativeId::new(native_id).unwrap(),
    )
    .to_string()
}

/// Sessions #1–#8 numbered as in the example's FACTS table, with hand-chosen
/// figures that differ from it.
fn morrow() -> TestArchive {
    let dir = tempfile::tempdir().unwrap();
    let mut fx = Fixture::new(&dir.path().join("archive")).unwrap();
    let cc = |n: u8| format!("claude-code:7f3a2c10-000{n}-4000-8000-00000000000{n}");
    let ids: Vec<String> = (1..=4).map(cc).collect();

    // #1 claude-code, Oct 1, cost 1.26, 3 prompts, 6 calls.
    let s1 = fx
        .session(SessionFacts {
            id: &ids[0],
            started: at(1, 9),
            last: at(1, 17),
            cwd: Some("/home/op/morrow"),
            ..SessionFacts::default()
        })
        .unwrap();
    for i in 0..3 {
        let p = fx
            .message(
                s1,
                msg(
                    &scoped(&ids[0], &format!("m1p{i}")),
                    "user",
                    "human",
                    "please fix the parser",
                    at(1, 9 + i),
                ),
            )
            .unwrap();
        let a = fx
            .message(
                s1,
                MessageFacts {
                    cost_nusd: Some(420_000_000),
                    ..msg(
                        &scoped(&ids[0], &format!("m1a{i}")),
                        "assistant",
                        "model",
                        "done",
                        at(1, 9 + i),
                    )
                },
            )
            .unwrap();
        let _ = p;
        for j in 0..2 {
            fx.tool_call(
                s1,
                a,
                CallFacts {
                    tool: "Bash",
                    action: "shell",
                    command: Some("cargo build"),
                    outcome: "ok",
                    exit_code: Some(0),
                    at: at(1, 9 + i),
                    output: Some("ok"),
                    ..CallFacts::default()
                },
            )
            .unwrap();
            let _ = j;
        }
    }
    // #2 claude-code, Oct 2, cost 2.85, chrono decision, a failing cargo test.
    let s2 = fx
        .session(SessionFacts {
            id: &ids[1],
            started: at(2, 9),
            last: at(2, 18),
            cwd: Some("/home/op/morrow"),
            ..SessionFacts::default()
        })
        .unwrap();
    fx.message(
        s2,
        msg(
            &scoped(&ids[1], "m2p0"),
            "user",
            "human",
            "let's use chrono, not time",
            at(2, 9),
        ),
    )
    .unwrap();
    fx.message(
        s2,
        msg(
            &scoped(&ids[1], "m2p1"),
            "user",
            "human",
            "now run the tests",
            at(2, 10),
        ),
    )
    .unwrap();
    fx.message(
        s2,
        msg(
            &scoped(&ids[1], "m2p2"),
            "user",
            "human",
            "ship it",
            at(2, 11),
        ),
    )
    .unwrap();
    let a2 = fx
        .message(
            s2,
            MessageFacts {
                cost_nusd: Some(2_850_000_000),
                ..msg(
                    &scoped(&ids[1], "m2a0"),
                    "assistant",
                    "model",
                    "Switching to chrono.",
                    at(2, 10),
                )
            },
        )
        .unwrap();
    fx.tool_call(
        s2,
        a2,
        CallFacts {
            tool: "Bash",
            action: "shell",
            command: Some("cargo test"),
            outcome: "error",
            exit_code: Some(101),
            at: at(2, 10),
            output: Some("test failed: weekday_offset"),
            ..CallFacts::default()
        },
    )
    .unwrap();
    fx.tool_call(
        s2,
        a2,
        CallFacts {
            tool: "Edit",
            action: "file_edit",
            path: Some("src/date.rs"),
            outcome: "ok",
            at: at(2, 11),
            ..CallFacts::default()
        },
    )
    .unwrap();
    fx.tool_call(
        s2,
        a2,
        CallFacts {
            tool: "Bash",
            action: "shell",
            command: Some("cargo test"),
            outcome: "ok",
            exit_code: Some(0),
            at: at(2, 12),
            output: Some("ok"),
            ..CallFacts::default()
        },
    )
    .unwrap();
    // #3 subagent of #2, Oct 2, uses claude-opus-5-5, cost 0.16.
    let s3 = fx
        .session(SessionFacts {
            id: &ids[2],
            kind: "subagent",
            started: at(2, 13),
            last: at(2, 14),
            ..SessionFacts::default()
        })
        .unwrap();
    fx.message(
        s3,
        MessageFacts {
            model: Some("claude-opus-5-5"),
            cost_nusd: Some(160_000_000),
            ..msg(
                &scoped(&ids[2], "m3a0"),
                "assistant",
                "model",
                "searched the docs for chrono",
                at(2, 13),
            )
        },
    )
    .unwrap();
    fx.link(&ids[1], &ids[2], "spawn", None).unwrap();
    // #4 claude-code, Oct 3, continues #2, cost 1.59.
    let s4 = fx
        .session(SessionFacts {
            id: &ids[3],
            started: at(3, 9),
            last: at(3, 12),
            cwd: Some("/home/op/morrow"),
            ..SessionFacts::default()
        })
        .unwrap();
    for i in 0..3 {
        fx.message(
            s4,
            msg(
                &scoped(&ids[3], &format!("m4p{i}")),
                "user",
                "human",
                "continue",
                at(3, 9 + i),
            ),
        )
        .unwrap();
    }
    let a4 = fx
        .message(
            s4,
            MessageFacts {
                cost_nusd: Some(1_590_000_000),
                ..msg(
                    &scoped(&ids[3], "m4a0"),
                    "assistant",
                    "model",
                    "continuing",
                    at(3, 10),
                )
            },
        )
        .unwrap();
    fx.tool_call(
        s4,
        a4,
        CallFacts {
            tool: "Bash",
            action: "shell",
            command: Some("cargo clippy"),
            outcome: "error",
            exit_code: Some(1),
            at: at(3, 10),
            output: Some("warning"),
            ..CallFacts::default()
        },
    )
    .unwrap();
    fx.link(&ids[1], &ids[3], "resume", None).unwrap();
    fx.event(s4, "compaction", at(3, 11)).unwrap();
    // #5, #6 codex in morrow; #6 forks #5.
    let s5 = fx
        .session(SessionFacts {
            id: "codex:01a20000-0005-7000-8000-000000000005",
            started: at(5, 9),
            last: at(5, 10),
            repo: Some("https://github.com/op/morrow"),
            ..SessionFacts::default()
        })
        .unwrap();
    fx.message(
        s5,
        MessageFacts {
            cost_nusd: None,
            ..msg(
                &scoped("codex:01a20000-0005-7000-8000-000000000005", "m5a0"),
                "assistant",
                "model",
                "codex answer five",
                at(5, 9),
            )
        },
    )
    .unwrap();
    let s6 = fx
        .session(SessionFacts {
            id: "codex:01a20000-0006-7000-8000-000000000006",
            started: at(6, 9),
            last: at(6, 10),
            repo: Some("op/morrow"),
            ..SessionFacts::default()
        })
        .unwrap();
    fx.message(
        s6,
        msg(
            &scoped("codex:01a20000-0006-7000-8000-000000000006", "m6a0"),
            "assistant",
            "model",
            "codex answer six",
            at(6, 9),
        ),
    )
    .unwrap();
    fx.link(
        "codex:01a20000-0005-7000-8000-000000000005",
        "codex:01a20000-0006-7000-8000-000000000006",
        "fork",
        None,
    )
    .unwrap();
    // #7 chatgpt with an abandoned branch; #8 claude-ai, no model.
    let s7 = fx
        .session(SessionFacts {
            id: "chatgpt:abc-7",
            started: at(4, 9),
            last: at(4, 10),
            ..SessionFacts::default()
        })
        .unwrap();
    fx.message(
        s7,
        msg(
            &scoped("chatgpt:abc-7", "m7p0"),
            "user",
            "human",
            "dates",
            at(4, 9),
        ),
    )
    .unwrap();
    fx.message(
        s7,
        MessageFacts {
            on_active_path: Some(false),
            ..msg(
                &scoped("chatgpt:abc-7", "m7p1"),
                "user",
                "human",
                "edited dates",
                at(4, 9),
            )
        },
    )
    .unwrap();
    fx.message(
        s7,
        MessageFacts {
            on_active_path: Some(false),
            ..msg(
                &scoped("chatgpt:abc-7", "m7a1"),
                "assistant",
                "model",
                "abandoned",
                at(4, 9),
            )
        },
    )
    .unwrap();
    let s8 = fx
        .session(SessionFacts {
            id: "claude-ai:abc-8",
            started: at(7, 9),
            last: at(7, 10),
            ..SessionFacts::default()
        })
        .unwrap();
    fx.message(
        s8,
        msg(
            &scoped("claude-ai:abc-8", "m8p0"),
            "user",
            "human",
            "Shorter, and mention chrono.",
            at(7, 9),
        ),
    )
    .unwrap();

    fx.note(
        "tag",
        Some("project:morrow"),
        None,
        &format!("session:{}", ids[1]),
    )
    .unwrap();
    fx.note("tag", Some("research"), None, "session:chatgpt:abc-7")
        .unwrap();
    fx.note(
        "decision",
        None,
        Some("decided: chrono, not time"),
        &format!("message:{}", scoped(&ids[1], "m2p0")),
    )
    .unwrap();
    TestArchive { _dir: dir, fx }
}

fn ask(text: &str) -> QueryRequest<'_> {
    QueryRequest {
        text,
        cursor: None,
        page_size: None,
        why: false,
        session: None,
        context: fixture_context(OCT1 + 7 * DAY, "UTC", 0),
        embeddings: false,
        ranking_identity: None,
        near: None,
        fields: &[],
    }
}

fn save_definition(w: &mut TestArchive, name: &str, text: &str) {
    let pool = w.fx.reads().unwrap();
    let reader = pool.reader().unwrap();
    let opts = options(&reader, &ask(text), 7).unwrap();
    let plan = reader.prepare_query_plan(text, &opts).unwrap();
    drop(reader);
    w.fx.saved_query(name, &plan).unwrap();
}

fn run_q(w: &TestArchive, a: QueryRequest<'_>) -> Result<Value, Failure> {
    let pool = w.fx.reads().unwrap();
    let r = pool.reader().unwrap();
    run(&r, a)
}

/// The answer document of a query, with the answer's typed outcome beside
/// it under `outcome` so one value carries both for comparison. The product
/// never puts the outcome in the document; [`document`] is the document alone.
fn run(r: &Reader<'_>, a: QueryRequest<'_>) -> Result<Value, Failure> {
    super::run(r, a).map(|answer| {
        let mut value = serde_json::to_value(&answer.value).unwrap();
        value["outcome"] = json!(match answer.outcome {
            Outcome::Rows => "rows",
            Outcome::Empty => "empty",
            Outcome::Incomplete => "incomplete",
            Outcome::Measure => "measure",
        });
        value
    })
}

/// The answer document of a query exactly as surfaces receive it.
fn document(w: &TestArchive, text: &str) -> Value {
    let pool = w.fx.reads().unwrap();
    let r = pool.reader().unwrap();
    let answer = super::run(&r, ask(text)).unwrap_or_else(|f| panic!("{text}: {}", f.message));
    serde_json::to_value(&answer.value).unwrap()
}

fn q(w: &TestArchive, text: &str) -> Value {
    run_q(w, ask(text)).unwrap_or_else(|f| panic!("{text}: {} {}", f.code(), f.message))
}

/// The `id` column of each row, shortened to the session's number.
fn ids(v: &Value) -> Vec<String> {
    v["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let id = r["session"].as_str().or(r["id"].as_str()).unwrap_or("");
            short(id)
        })
        .collect()
}

fn short(id: &str) -> String {
    let n = match id {
        s if s.contains("0001-4000") => "#1",
        s if s.contains("0002-4000") => "#2",
        s if s.contains("0003-4000") => "#3",
        s if s.contains("0004-4000") => "#4",
        s if s.contains("0005-7000") => "#5",
        s if s.contains("0006-7000") => "#6",
        "chatgpt:abc-7" => "#7",
        "claude-ai:abc-8" => "#8",
        other => other,
    };
    n.to_owned()
}

#[test]
fn matches_return_the_rows_that_matched() {
    let w = morrow();
    // A sequence exposes each selected step with its parent and match.
    let v = q(
        &w,
        "sessions where seq(command:\"cargo test\" AND outcome:error -> command:\"cargo test\" AND outcome:ok) | matches",
    );
    assert_eq!(v["unit"], "matches");
    assert_eq!(v["shape"], "matches");
    let rows = v["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    assert!(
        rows.iter()
            .all(|r| short(r["parent"].as_str().unwrap()) == "#2")
    );
    assert_eq!(rows[0]["match"], 1);
    assert_eq!(rows[1]["match"], 1);
    assert_eq!(rows[0]["position"], 1);
    assert_eq!(rows[1]["position"], 2);
    assert_eq!(rows[0]["step.outcome"], "error");
    assert_eq!(rows[1]["step.outcome"], "ok");
    let time = |row: &Value| {
        row["step.at"]
            .as_str()
            .unwrap()
            .parse::<jiff::Timestamp>()
            .unwrap()
            .as_millisecond()
    };
    assert_eq!(time(&rows[1]) - time(&rows[0]), 3_600_000 * 2);
    // Aggregation after Matches counts the selected steps.
    let v = q(
        &w,
        "sessions where seq(command:\"cargo test\" AND outcome:error -> command:\"cargo test\" AND outcome:ok) | matches | agg count()",
    );
    assert_eq!(v["shape"], "summary");
    assert_eq!(v["rows"][0]["count"], 2);
    // exists: one row per parent row and matching child.
    let v = q(
        &w,
        "sessions where exists tool_calls(action:shell AND outcome:error) | matches",
    );
    assert_eq!(v["unit"], "matches");
    let rows = v["rows"].as_array().unwrap();
    assert!(!rows.is_empty());
    assert!(
        rows.iter()
            .all(|r| r["step.outcome"] == "error" && r["match"].as_u64() >= Some(1))
    );
    // Without one exists or seq, there is nothing to return as matches.
    let err = run_q(&w, ask("sessions where repo:morrow | matches")).unwrap_err();
    assert_eq!(err.code(), "invalid_query");
}

#[test]
fn seq_matches_are_earliest_first_and_never_overlap() {
    let w = worked();
    // Five shell calls: (1, 2), then (3, 4); the fifth starts no match.
    let v = q(
        &w,
        "sessions where seq(action:shell -> action:shell) | matches",
    );
    let rows = v["rows"].as_array().unwrap();
    let steps: Vec<(u64, u64, &str)> = rows
        .iter()
        .map(|r| {
            (
                r["match"].as_u64().unwrap(),
                r["position"].as_u64().unwrap(),
                r["step.command"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        steps,
        [
            (1, 1, "bd update demo-7 --claim"),
            (1, 2, "cargo test -p store"),
            (2, 1, "cargo test -p store"),
            (2, 2, "git commit -m fix"),
        ]
    );
    let identities: std::collections::BTreeSet<_> =
        rows.iter().map(|r| r["step"].as_str().unwrap()).collect();
    assert_eq!(identities.len(), 4, "matches never reuse a step");
    // `[next]` with a condition that no later call meets: no match.
    let v = q(
        &w,
        "sessions where seq(command:\"git commit -m fix\" -> [next] outcome:error) | matches",
    );
    assert_eq!(v["outcome"], "empty");
}

#[test]
fn turns_list_their_prompts_and_whether_their_answer_was_corrected() {
    let mut w = morrow();
    let v = q(&w, "turns | limit 100");
    let turns = v["rows"].as_array().unwrap().clone();
    assert!(!turns.is_empty());
    for t in &turns {
        let prompts: Vec<String> =
            serde_json::from_str(t["prompts"].as_str().unwrap_or("[]")).unwrap();
        assert_eq!(
            prompts.len() as u64,
            t["burst"].as_u64().unwrap_or(0),
            "{t}"
        );
    }
    let answered = turns
        .iter()
        .find(|t| t["answer"].as_str().is_some_and(|a| !a.is_empty()))
        .expect("a turn with an answer");
    let answer = answered["answer"].as_str().unwrap().to_owned();
    assert_eq!(q(&w, "turns where corrected:true")["outcome"], "empty");
    w.fx.note(
        "correction",
        None,
        Some("that is wrong"),
        &format!("message:{answer}"),
    )
    .unwrap();
    let v = q(&w, "turns where corrected:true");
    let rows = v["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 1, "{v}");
    assert_eq!(rows[0]["answer"], answer.as_str());
    let first = serde_json::from_str::<Vec<String>>(answered["prompts"].as_str().unwrap())
        .unwrap()
        .into_iter()
        .next();
    if let Some(p) = first {
        let v = q(&w, &format!("turns where prompts:{p}"));
        assert!(!v["rows"].as_array().unwrap().is_empty(), "{v}");
    }
}

/// A query that names no saved result reads none of their bodies: its SQLite
/// work is the same with 500 saved results stored as with none.
#[test]
fn unrelated_query_steps_flat_with_500_kept() {
    let mut w = morrow();
    let steps = |w: &TestArchive, text: &str| {
        let limit = polylogue_store::read::limit::ReadLimit::without_deadline(Default::default());
        limit.scope(|| {
            let pool = w.fx.reads().unwrap();
            let r = pool.reader().unwrap();
            run(&r, ask(text)).unwrap_or_else(|f| panic!("{text}: {}", f.message));
        });
        limit.sqlite_steps()
    };
    let saved_result = {
        let pool = w.fx.reads().unwrap();
        let r = pool.reader().unwrap();
        save_rows(&r, ask("messages")).unwrap()
    };
    w.fx.saved_result("0199-named", "messages", &saved_result.to_string())
        .unwrap();
    let unrelated = "sessions where repo:morrow | count";
    let named = "result:0199-named | count";
    let (unrelated_before, named_before) = (steps(&w, unrelated), steps(&w, named));
    assert!(unrelated_before > 0);
    for index in 0..500 {
        w.fx.saved_result(
            &format!("0199-other-{index:03}"),
            "messages",
            &saved_result.to_string(),
        )
        .unwrap();
    }
    assert_eq!(steps(&w, unrelated), unrelated_before);
    // A query naming one saved result reads that one alone.
    assert_eq!(steps(&w, named), named_before);
}

#[test]
fn kept_results_read_back_as_they_were_kept() {
    let mut w = morrow();
    let saved_result_of = |w: &TestArchive, text: &str| {
        let pool = w.fx.reads().unwrap();
        let r = pool.reader().unwrap();
        save_rows(&r, ask(text)).unwrap()
    };
    let saved_result = saved_result_of(
        &w,
        "sessions where exists tool_calls(action:shell AND outcome:error)",
    );
    assert_eq!(ids(&saved_result), ["#2"]);
    assert!(
        saved_result["match_columns"].is_array(),
        "match rows kept too"
    );
    w.fx.saved_result(
        "0199-kept",
        "sessions where exists tool_calls(action:shell AND outcome:error)",
        &saved_result.to_string(),
    )
    .unwrap();
    let v = q(&w, "result:0199-kept");
    assert_eq!(v["unit"], "sessions");
    assert_eq!(ids(&v), ["#2"]);
    let v = q(&w, "result:0199-kept | count");
    assert_eq!(v["rows"][0]["count"], 1);
    let v = q(&w, "result:0199-kept.matches | agg count");
    assert_eq!(
        v["rows"][0]["count"].as_u64(),
        Some(saved_result["matches"].as_array().unwrap().len() as u64)
    );
    // Conditions do not narrow a saved result; stages do.
    let err = run_q(&w, ask("result:0199-kept repo:morrow")).unwrap_err();
    assert_eq!(err.code(), "invalid_query");
    let err = run_q(&w, ask("result:nope")).unwrap_err();
    assert_eq!(err.code(), "not_found");
    assert_eq!(err.message, "no saved result named nope");
}

#[test]
fn text_search_ranks_and_cuts_snippets() {
    let w = morrow();
    let v = q(&w, "chrono");
    assert_eq!(v["ranked"], true);
    // #3's hit makes its root #2 match; subagents are not their own rows.
    let mut got = ids(&v);
    got.sort();
    assert_eq!(got, ["#2", "#8"]);
    let snippet = &v["rows"][0]["snippet"];
    let text = snippet["text"].as_str().unwrap();
    let (s, e) = (
        snippet["marks"][0][0].as_u64().unwrap() as usize,
        snippet["marks"][0][1].as_u64().unwrap() as usize,
    );
    let shown: String = text.chars().skip(s).take(e - s).collect();
    assert_eq!(shown.to_lowercase(), "chrono");
    // Punctuation after a word is dropped, not searched literally: the
    // three prompts "please fix the parser" match.
    assert_eq!(q(&w, "messages where parser()")["count"], 3);
    let v = q(&w, "tool_calls where output:weekday_offset");
    assert_eq!(v["count"], 1);
    // Trigram substring on commands.
    assert_eq!(q(&w, "tool_calls where command:\"go te\"")["count"], 2);
}

/// The shared failure as every surface reports it, checked for its code and
/// byte position.
#[track_caller]
fn query_failure_detail(
    failure: &Failure,
    kind: query_language::ErrorKind,
    position: usize,
) -> Value {
    assert_eq!(failure.code(), kind.code());
    assert_eq!(
        failure.kind,
        crate::protocol::kind(
            polylogue_model::Code::from_name(kind.code()).expect("shared language failure code")
        )
    );
    assert_eq!(failure.position.as_ref().unwrap().offset, position);
    let mut detail = serde_json::to_value(&failure.error).unwrap();
    // The message carries the source line and caret below its first line.
    detail["message"] = failure.message.lines().next().unwrap_or_default().into();
    if let Some(suggestion) = crate::protocol::suggestion_text(failure) {
        detail["suggestion"] = suggestion.as_ref().into();
    }
    detail
}

#[track_caller]
fn assert_same_query(actual: &str, expected: &str) {
    let catalog = polylogue_query::catalog::catalog(
        &polylogue_sources::origin::ORIGINS
            .iter()
            .map(|origin| origin.name.to_owned())
            .collect::<Vec<_>>(),
    );
    let identity = |text: &str| {
        let query = query_language::parse::parse(text, &catalog).unwrap();
        query_language::identity::question_id(&query, &catalog, &Default::default()).unwrap()
    };
    assert_eq!(identity(actual), identity(expected));
}

#[test]
fn errors_point_at_the_problem_and_offer_a_fix() {
    let w = morrow();
    // 35. A correction preserves the intended query and runs as given.
    let f = run_q(&w, ask("reop:morrow")).unwrap_err();
    let detail = query_failure_detail(&f, query_language::ErrorKind::UnknownField, 0);
    assert!(
        detail["message"]
            .as_str()
            .unwrap()
            .starts_with("unknown field `reop` on `sessions`")
    );
    // The known names nearest the unknown one travel as typed candidates.
    assert!(f.candidates().contains(&"repo".to_owned()), "{f:?}");
    let suggestion = detail["suggestion"].as_str().unwrap();
    assert_same_query(suggestion, "repo:morrow");
    assert_eq!(ids(&q(&w, suggestion)), ids(&q(&w, "repo:morrow")));
    // A closed set names the complete declaration and every qualifying field.
    let f = run_q(&w, ask("sessions where outcome:error")).unwrap_err();
    let detail = query_failure_detail(
        &f,
        query_language::ErrorKind::BadValue,
        "sessions where outcome:".len(),
    );
    let catalog = polylogue_query::catalog::catalog(&[]);
    let values = &catalog.field("sessions", "outcome").unwrap().values;
    assert_eq!(values, &["solved", "partial", "abandoned", "none"]);
    assert_eq!(
        detail["message"],
        format!(
            "`outcome` on `sessions` is one of: {}; `error` is a value of {}",
            values.join(", "),
            catalog.units_accepting("error").join(", ")
        )
    );
    assert!(
        catalog
            .units_accepting("error")
            .contains(&"tool_calls.outcome".into())
    );
    // Unit typos carry runnable corrections; quoted words remain literal searches.
    for text in ["messges where cargo", "messges cargo"] {
        let f = run_q(&w, ask(text)).unwrap_err();
        let detail = query_failure_detail(&f, query_language::ErrorKind::NotAQuery, 0);
        let correction = detail["suggestion"].as_str().unwrap();
        assert_same_query(correction, "messages where cargo");
        assert_eq!(q(&w, correction)["unit"], "messages");
    }
    // A quoted word is searched as written, never corrected to "messages".
    assert_eq!(q(&w, "\"messges\" cargo")["outcome"], "empty");
    for words in ["brief yesterday", "bug fix", "date parsing"] {
        assert_eq!(q(&w, words)["unit"], "sessions", "{words}");
    }
}

#[test]
fn why_names_default_kind() {
    let w = morrow();
    // `--why` on an answer with rows still names each default it applied.
    let mut a = ask("origin:claude-code");
    a.why = true;
    let v = run_q(&w, a).unwrap();
    assert_eq!(ids(&v), ["#2", "#1"]);
    let logical = v["why"]
        .as_array()
        .unwrap()
        .iter()
        .find(|w| w["clause"].as_str().unwrap().contains("kind:"))
        .expect("the logical-session default is named");
    assert!(
        logical["clause"].as_str().unwrap().contains("id:"),
        "{logical}"
    );
    assert_eq!(logical["matches"], 5);
    assert_eq!(logical["of"], 8);
}

#[test]
fn id_condition_finds_subagent_or_names_filter() {
    let w = morrow();
    // An exact id names its physical row: the logical default does not fold
    // subagent #3.
    let v = q(
        &w,
        "sessions where id:claude-code:7f3a2c10-0003-4000-8000-000000000003",
    );
    assert_eq!(ids(&v), ["#3"]);
    assert_eq!(v["rows"][0]["kind"], "subagent");
}

#[test]
fn an_empty_result_explains_itself() {
    let w = morrow();
    // 34.
    let mut a = ask("repo:other");
    a.why = true;
    let v = run_q(&w, a).unwrap();
    assert_eq!(v["outcome"], "empty");
    let why = v["why"].as_array().unwrap();
    let (defaults, clauses): (Vec<_>, Vec<_>) = why
        .iter()
        .partition(|w| w["clause"].as_str().unwrap().starts_with("default"));
    assert_same_query(clauses[0]["clause"].as_str().unwrap(), "repo:other");
    assert_eq!(clauses[0]["matches"], 0);
    assert_eq!(clauses[0]["of"], 8);
    // The defaults name the five logical roots of eight physical sessions:
    // #3 and resume #4 fold into #2, and fork #6 folds into #5.
    assert!(why[0]["clause"].as_str().unwrap().starts_with("default"));
    let logical = defaults
        .iter()
        .find(|w| w["clause"].as_str().unwrap().contains("kind:"))
        .expect("the logical-session default is named");
    assert_eq!(logical["matches"], 5);
    assert_eq!(logical["of"], 8);
    let failure = run_q(&w, ask("similar:\"ambiguous date formats\"")).unwrap_err();
    assert_eq!(failure.code(), "embeddings_off");
    assert_eq!(
        failure.message,
        "semantic search is off; enable it with `polylogue set embed.provider local`"
    );
}

/// Similarities for `similar:` computed from stored vectors: the texts of the
/// sessions whose ID is `LIKE like` lie along the query, every other text
/// across it.
fn similarity(w: &TestArchive, like: &str) -> std::sync::Arc<polylogue_store::vectors::Similarity> {
    let pool = w.fx.reads().unwrap();
    let reader = pool.reader().unwrap();
    let rows = reader
        .query(
            "SELECT hex(t.hash) AS h, EXISTS (SELECT 1 FROM block b JOIN session s ON s.pk = b.session_pk
                 WHERE b.text_id = t.id AND s.id LIKE ?1) AS near FROM text t",
            &[SqlValue::Text(like.into())],
        )
        .unwrap();
    let vectors: Vec<polylogue_store::vectors::Vector> = rows
        .iter()
        .map(|r| {
            let hex = r["h"].as_str().unwrap();
            let text_hash = (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect();
            let near = r["near"].as_i64() == Some(1);
            polylogue_store::vectors::Vector {
                text_hash,
                chunk: 0,
                values: if near { vec![1.0, 0.0] } else { vec![0.0, 1.0] },
            }
        })
        .collect();
    let key = "local/test/2/document/unit";
    reader
        .vectors_writer()
        .unwrap()
        .put(
            key,
            &vectors,
            &polylogue_model::WallClock::new(jiff::Timestamp::now),
        )
        .unwrap();
    let loaded = std::sync::Arc::new(reader.vectors().unwrap().load(key).unwrap());
    std::sync::Arc::new(loaded.similarity(&[1.0, 0.0]).unwrap())
}

#[test]
fn near_ranks_every_row_by_similarity() {
    let w = morrow();
    let s = similarity(&w, "%0002-4000%");
    let near = |q: &str| {
        assert_eq!(q, "ambiguous date formats");
        Ok(std::sync::Arc::clone(&s))
    };
    let mut a = ask("similar:\"ambiguous date formats\"");
    a.embeddings = true;
    a.near = Some(&near);
    let v = run_q(&w, a).unwrap();
    assert_eq!(v["outcome"], "rows", "{v}");
    assert_eq!(v["ranked"], true);
    // Ranking keeps every row; the nearest comes first.
    assert_eq!(v["count"], 5);
    assert_eq!(ids(&v)[0], "#2");
}

#[test]
fn near_applies_its_conditions_before_ranking() {
    let w = morrow();
    // Every text of #2 is nearer than any other, yet a condition that
    // excludes #2 still ranks what it keeps instead of finding nothing.
    let s = similarity(&w, "%0002-4000%");
    let near = |_: &str| Ok(std::sync::Arc::clone(&s));
    let mut a = ask("physical:true similar:x -id:claude-code:7f3a2c10-0002");
    a.embeddings = true;
    a.near = Some(&near);
    let v = run_q(&w, a).unwrap();
    assert_eq!(v["count"], 7, "{v}");
    assert!(!ids(&v).contains(&"#2".to_owned()));
    assert!(
        v["rows"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r["rank"].is_number()),
        "the rows kept have similarities: {v}"
    );
}

#[test]
fn text_and_similarity_rank_together() {
    let w = morrow();
    let s = similarity(&w, "%0002-4000%");
    let near = |_: &str| Ok(std::sync::Arc::clone(&s));
    let mut text_only = ask("messages where parser");
    text_only.page_size = Some(100);
    let lexical = run_q(&w, text_only).unwrap();
    let mut both = ask("messages where parser similar:x");
    both.page_size = Some(100);
    both.embeddings = true;
    both.near = Some(&near);
    let fused = run_q(&w, both).unwrap();
    // The same rows: words filter, similarity only reorders.
    assert_eq!(fused["count"], lexical["count"], "{fused}");
    assert_eq!(fused["ranked"], true);
    let ranks: Vec<f64> = fused["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["rank"].as_f64().unwrap())
        .collect();
    assert!(ranks.windows(2).all(|p| p[0] <= p[1]), "{ranks:?}");
}

#[test]
fn prose_words_rank_a_query_that_also_searches_output() {
    let w = morrow();
    // Session #1 has the prose word and the output term; its relevance is
    // the prose word's, whatever else the conditions search.
    let ranks = |text: &str| -> std::collections::BTreeMap<String, f64> {
        let v = q(&w, text);
        assert_eq!(v["ranked"], true, "{v}");
        v["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                (
                    r["id"].as_str().unwrap().to_owned(),
                    r["rank"].as_f64().unwrap(),
                )
            })
            .collect()
    };
    let mixed = ranks("sessions where output:ok parser");
    let prose = ranks("sessions where parser");
    assert!(!mixed.is_empty());
    for (id, rank) in &mixed {
        assert_eq!(Some(rank), prose.get(id), "{id}");
    }
    let output = ranks("sessions where output:ok");
    assert!(mixed.iter().any(|(id, rank)| output.get(id) != Some(rank)));
}

#[test]
fn pages_continue_with_a_cursor_and_keep_their_now() {
    let w = morrow();
    let mut a = ask("kind:*");
    a.page_size = Some(3);
    let first = run_q(&w, a).unwrap();
    assert_eq!(first["count"], 8);
    assert_eq!(first["rows"].as_array().unwrap().len(), 3);
    assert!(first["resolved"]["context"]["clock"].is_object());
    assert!(first["resolved"]["times"].is_array());
    let mut seen = ids(&first);
    let mut cursor = first["next"].as_str().map(str::to_owned);
    while let Some(c) = cursor {
        let mut a = ask("kind:*");
        a.page_size = Some(3);
        a.cursor = Some(&c);
        // A later request still answers the first one's query.
        std::sync::Arc::make_mut(&mut a.context).clock.now = a
            .context
            .clock
            .now
            .checked_add(jiff::SignedDuration::from_millis(DAY))
            .unwrap();
        let page = run_q(&w, a).unwrap();
        assert_eq!(
            page["resolved"]["context"]["clock"],
            first["resolved"]["context"]["clock"]
        );
        assert_eq!(page["resolved"]["times"], first["resolved"]["times"]);
        seen.extend(ids(&page));
        cursor = page["next"].as_str().map(str::to_owned);
    }
    assert_eq!(seen.len(), 8);
    let unique: std::collections::HashSet<_> = seen.iter().collect();
    assert_eq!(unique.len(), 8);
    // A cursor continues only its own query.
    let mut a = ask("origin:codex");
    let c = first["next"].as_str().unwrap().to_owned();
    a.cursor = Some(&c);
    let failure = run_q(&w, a).unwrap_err();
    let detail = query_failure_detail(&failure, query_language::ErrorKind::InvalidQuery, 0);
    assert_eq!(
        detail["message"],
        "the cursor belongs to a different question"
    );
}

#[test]
fn attached_rows_follow_each_session() {
    let w = morrow();
    // 32.
    let v = q(
        &w,
        "origin:claude-code with messages(id, role)[role:assistant, last:1]",
    );
    for row in v["rows"].as_array().unwrap() {
        let m = row["messages"].as_array().unwrap();
        assert_eq!(m.len(), 1, "{row}");
        assert_eq!(m[0]["role"], "assistant");
    }
    assert_eq!(v["rows"][0]["messages"][0]["id"], "claude-code:m2a0");
}

/// A join that repeats a parent row gives each repeated row the same
/// children, in the same order, as the parent has without the join.
#[test]
fn attached_rows_repeat_with_a_repeated_parent() {
    let w = morrow();
    let alone = q(&w, "origin:claude-code with messages(id)[last:2]");
    let mut want = std::collections::BTreeMap::new();
    for row in alone["rows"].as_array().unwrap() {
        want.insert(row["id"].to_string(), row["messages"].clone());
    }
    let joined = q(
        &w,
        // Every claude-code session joins every other on its origin, so
        // each parent repeats (Morrow's sessions name no repository).
        "origin:claude-code with messages(id)[last:2] | join (origin:claude-code | fields origin) on origin = origin",
    );
    let rows = joined["rows"].as_array().unwrap();
    let mut repeated = std::collections::BTreeMap::<String, usize>::new();
    for row in rows {
        *repeated.entry(row["id"].to_string()).or_default() += 1;
        assert_eq!(&row["messages"], &want[&row["id"].to_string()], "{row}");
    }
    assert!(
        repeated.values().any(|n| *n > 1),
        "no parent repeats: {joined}"
    );
}

/// A projected column named like an attached list is refused, rather than
/// one of the two disappearing from the output.
#[test]
fn a_column_named_like_an_attached_list_is_refused() {
    let w = morrow();
    let error = run_q(
        &w,
        ask("origin:claude-code with messages(id) | fields id, title as messages"),
    )
    .unwrap_err();
    let detail = query_failure_detail(&error, query_language::ErrorKind::InvalidQuery, 0);
    assert!(
        detail["message"].as_str().unwrap().contains("attached"),
        "{detail}"
    );
}

/// `[first:n, last:k]` keeps the last k of each parent's first n children,
/// for every parent on the page at once; no field list attaches the child
/// unit's own columns. The expectation reads each session's messages through
/// a plain messages query (docs/query.md: Attached rows).
#[test]
fn attachment_windows_apply_per_parent_across_the_page() {
    let w = morrow();
    let v = q(&w, "origin:claude-code with messages(id)[first:2, last:1]");
    let rows = v["rows"].as_array().unwrap();
    assert!(rows.len() > 1, "{v}");
    let mut windowed = 0;
    for row in rows {
        let session = row["id"].as_str().unwrap();
        let own = q(&w, &format!("messages where session:{session}"));
        let ids: Vec<&Value> = own["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|message| &message["id"])
            .collect();
        let want: Vec<Value> = ids[..ids.len().min(2)]
            .iter()
            .rev()
            .take(1)
            .map(|id| json!({ "id": id }))
            .collect();
        windowed += usize::from(ids.len() > 1);
        assert_eq!(row["messages"].as_array().unwrap(), &want, "{session}");
    }
    assert!(windowed > 0, "no session has two messages: {v}");
    let plain = q(&w, "messages | limit 1");
    let columns: Vec<&str> = plain["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|column| column["name"].as_str().unwrap())
        .collect();
    let v = q(&w, "origin:claude-code with messages()[last:1]");
    let child = &v["rows"][0]["messages"][0];
    let mut keys: Vec<&str> = child
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    let mut want = columns.clone();
    keys.sort_unstable();
    want.sort_unstable();
    assert_eq!(keys, want, "{child}");
}

/// A session that claims a Bead, fails then passes its tests, commits and
/// closes the Bead; derived into its task and commit links.
fn worked() -> TestArchive {
    let dir = tempfile::tempdir().unwrap();
    let mut fx = Fixture::new(&dir.path().join("archive")).unwrap();
    let s = fx
        .session(SessionFacts {
            id: "claude-code:w1",
            last: at(2, 13),
            ..SessionFacts::default()
        })
        .unwrap();
    let m = fx
        .message(
            s,
            msg("claude-code:w1a", "assistant", "model", "", at(2, 12)),
        )
        .unwrap();
    let calls: [(&str, &str, &str, i64); 5] = [
        ("bd update demo-7 --claim", "ok", "", 0),
        ("cargo test -p store", "error", "FAILED", 1),
        ("cargo test -p store", "ok", "ok", 2),
        ("git commit -m fix", "ok", "[main 0123abcd] fix", 3),
        ("bd close demo-7", "ok", "", 4),
    ];
    for (command, outcome, output, minute) in calls {
        fx.tool_call(
            s,
            m,
            CallFacts {
                tool: "Bash",
                action: "shell",
                command: Some(command),
                outcome,
                at: at(2, 12).map(|t| t + minute * 60_000),
                output: Some(output),
                ..CallFacts::default()
            },
        )
        .unwrap();
    }
    fx.derive().unwrap();
    TestArchive { _dir: dir, fx }
}

#[test]
fn a_short_commit_hash_the_command_printed_answers_a_full_hash_query() {
    let w = worked();
    // The short hash the commit command printed answers a full-hash query.
    assert_eq!(
        ids(&q(&w, "commit:0123abcd00112233445566778899aabbccddeeff")),
        ["claude-code:w1"]
    );
}

mod agent_input;
mod combine;
mod day;
mod generated;
mod live;
mod modes;
mod morrow_examples;
mod references;
mod seen_by;
mod sequences;
mod unknowns;
mod upstream;

#[test]
fn empty_catalogs_remain_valid_and_unknown_result_names_are_not_found() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(&dir.path().join("archive")).unwrap();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let saved = reader.selection_definitions("query:none", &[]).unwrap();
    assert!(saved.saved.is_empty());
    let saved_result = reader.selection_definitions("sessions", &[]).unwrap();
    assert!(saved_result.saved_results.is_empty());
    let missing = reader
        .selection_definitions("result:none", &[])
        .unwrap_err();
    assert!(
        matches!(missing, polylogue_store::selection::SelectionError::Store(
        polylogue_store::StoreError::Selection {code: polylogue_model::Code::NotFound, ref message}) if message == "no saved result named none")
    );
    assert_eq!(run(&reader, ask("sessions")).unwrap()["count"], 0);
}

#[test]
fn kept_results_without_match_rows_do_not_need_match_columns() {
    let dir = tempfile::tempdir().unwrap();
    let mut fixture = Fixture::new(&dir.path().join("archive")).unwrap();
    let body = {
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        save_rows(&reader, ask("sessions")).unwrap()
    };
    assert!(body.get("match_columns").is_none());
    fixture
        .saved_result("empty", "sessions", &body.to_string())
        .unwrap();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let saved_result = reader
        .selection_definitions("result:empty", &[])
        .unwrap()
        .saved_results;
    assert!(saved_result["empty"].match_columns.is_empty());
    assert_eq!(run(&reader, ask("result:empty")).unwrap()["count"], 0);
}

mod titles;

mod pages;

mod input_events;

mod composition;

mod language;
mod measures;

mod shared_cases;

mod reported_timing;

fn fixture_clock(now: i64, zone: &str, start_minutes: u16) -> Clock {
    Clock::new(
        jiff::Timestamp::from_millisecond(now).unwrap(),
        DaySetting::new(
            jiff::tz::TimeZone::get(zone).unwrap(),
            jiff::civil::Time::constant(
                (start_minutes / 60) as i8,
                (start_minutes % 60) as i8,
                0,
                0,
            ),
        )
        .unwrap(),
    )
}

fn fixture_context(
    now: i64,
    zone: &str,
    start_minutes: u16,
) -> std::sync::Arc<polylogue_reading::operation::Context> {
    let clock = fixture_clock(now, zone, start_minutes);
    std::sync::Arc::new(polylogue_reading::operation::Context::standalone(
        polylogue_reading::operation::Invocation::new(
            clock.now.into(),
            "synthetic-query-machine".into(),
            polylogue_reading::operation::Context::worker_authorship("query-fixture"),
        ),
        clock.day,
    ))
}

#[test]
fn shared_query_diagnostics_keep_correction_and_byte_position_at_the_operation_boundary() {
    let error = polylogue_query::parse(r#"repo:"morrow"#).unwrap_err();
    let failure = Failure::from(error);
    assert_eq!(failure.code(), "invalid_query");
    let shared = failure.error;
    assert_eq!(shared.position.unwrap().offset, 5);
    assert_eq!(
        shared.suggestion(),
        Some(&command_surface::Suggestion::Query(
            r#"repo:"morrow""#.into()
        ))
    );
    let query = polylogue_query::parse(r#"repo:"morrow""#).unwrap();
    let polylogue_query::ast::Source::Unit { unit, .. } = query.source else {
        panic!("expected a unit selection");
    };
    assert_eq!(unit, "sessions");
}

mod metadata;

#[test]
fn a_query_document_carries_its_kind_in_its_fields() {
    let mut w = morrow();
    w.fx.derive().unwrap();
    let empty = document(&w, "id:absent");
    let typed: crate::protocol::query::Answer = serde_json::from_value(empty).unwrap();
    assert_eq!(typed.rows().unwrap().len(), 0);
    let measured = document(&w, "sessions | measure time");
    assert!(matches!(
        serde_json::from_value(measured).unwrap(),
        crate::protocol::query::Answer::Measure(_)
            | crate::protocol::query::Answer::PagedMeasure(_)
    ));
}

#[test]
fn keep_holds_bound_declarations_of_same_name_text_casts() {
    use polylogue_model::saved_result::OutputMetadata;
    use query_language::catalog::FieldKind;
    let archive = morrow();
    let pool = archive.fx.reads().unwrap();
    let reader = pool.reader().unwrap();
    for (text, kinds) in [
        (
            "sessions | fields id, cwd",
            [FieldKind::Reference, FieldKind::Subtree],
        ),
        (
            "sessions | fields text(id) as id, text(cwd) as cwd",
            [FieldKind::Text, FieldKind::Text],
        ),
    ] {
        let body = save_rows(&reader, ask(text)).unwrap();
        let metadata: OutputMetadata =
            serde_json::from_value(body["output_metadata"].clone()).unwrap();
        let schema = metadata.rows.as_ref().expect("producer declaration");
        assert_eq!(
            schema
                .fields
                .iter()
                .map(|field| field.kind.clone())
                .collect::<Vec<_>>(),
            kinds
        );
        assert_eq!(
            schema
                .fields
                .iter()
                .map(|field| field.name.as_str())
                .collect::<Vec<_>>(),
            ["id", "cwd"]
        );
    }
}

#[test]
fn optional_count_timeout_preserves_a_completed_query_answer() {
    use polylogue_store::{cancellation::Cancellation, read::limit::ReadLimit};
    let dir = tempfile::tempdir().unwrap();
    let mut fixture = Fixture::new(dir.path()).unwrap();
    fixture
        .session(SessionFacts {
            id: "claude-code:only",
            ..Default::default()
        })
        .unwrap();
    let pool = fixture.reads().unwrap();
    let limit = ReadLimit::new(std::time::Duration::from_secs(1), Cancellation::default());
    let response = crate::daemon::handler::within_limit(
        &limit,
        true,
        false,
        "query",
        &|| Some("sessions".into()),
        || {
            let reader = pool.reader().unwrap();
            let mut prepared = super::prepare(&reader, ask("sessions")).unwrap();
            let program = prepared.count_program.as_mut().unwrap();
            match &mut program.statements {
            polylogue_store::query::Statements::Keyed(rows) => rows.count = "WITH RECURSIVE slow(n) AS (SELECT 0 UNION ALL SELECT n+1 FROM slow WHERE n<1000000000) SELECT count(*), 0 FROM slow".into(),
            _ => panic!("keyed session selection"),
        }
            crate::daemon::handler::hand_over("optional query count").unwrap();
            let answer = prepared.complete_within(&limit).unwrap();
            command_surface::Answer {
                outcome: command_surface::Outcome::Ok(serde_json::to_value(answer.value).unwrap()),
                envelope: Default::default(),
            }
        },
    );
    match response.outcome {
        command_surface::Outcome::Ok(value) => {
            assert!(value["count"].is_null(), "{value}");
            assert_eq!(value["rows"].as_array().unwrap().len(), 1);
            assert!(
                value["notes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|note| note.as_str().unwrap().contains("count deferred"))
            );
        }
        other => panic!("completed rows lost to optional count: {other:?}"),
    }
}

/// Related sessions have different directories and dates. Logical listings must
/// find the work where it occurred, not just where the root began.
fn logical_work() -> TestArchive {
    let dir = tempfile::tempdir().unwrap();
    let mut fx = Fixture::new(&dir.path().join("archive")).unwrap();
    for (id, kind, cwd, day) in [
        ("codex:work-root", "main", "/w/a", 1),
        ("codex:work-child", "subagent", "/w/b", 2),
        ("codex:work-continuation", "main", "/w/c", 3),
        ("codex:work-resume", "main", "/w/d", 4),
        ("codex:work-fork", "subagent", "/w/e", 5),
        ("codex:work-reference", "main", "/w/f", 6),
    ] {
        let pk = fx
            .session(SessionFacts {
                id,
                kind,
                cwd: Some(cwd),
                started: at(day, 9),
                last: at(day, 10),
                ..Default::default()
            })
            .unwrap();
        fx.message(
            pk,
            MessageFacts {
                cost_nusd: Some(100),
                ..msg(
                    &scoped(id, &format!("response-{day}")),
                    "assistant",
                    "model",
                    if day == 5 {
                        "forkneedle completed"
                    } else {
                        "work completed"
                    },
                    at(day, 10),
                )
            },
        )
        .unwrap();
    }
    for (parent, child, kind) in [
        ("codex:work-root", "codex:work-child", "spawn"),
        (
            "codex:work-child",
            "codex:work-continuation",
            "continuation",
        ),
        ("codex:work-continuation", "codex:work-resume", "resume"),
        ("codex:work-resume", "codex:work-fork", "fork"),
        ("codex:work-root", "codex:work-reference", "reference"),
    ] {
        fx.link(parent, child, kind, None).unwrap();
    }
    TestArchive { _dir: dir, fx }
}

#[test]
fn subagent_in_other_directory_folds_into_its_session() {
    let w = logical_work();
    let v = q(
        &w,
        "sessions where cwd:/w/b since:2026-10-02 until:2026-10-02",
    );
    assert_eq!(ids(&v), ["codex:work-root"]);
    assert_eq!(v["count"], 1);
}

#[test]
fn continuation_folds_into_its_root() {
    let mut w = logical_work();
    for derived in [false, true] {
        if derived {
            w.fx.derive().unwrap();
        }
        for cwd in ["/w/c", "/w/d", "/w/e"] {
            assert_eq!(
                ids(&q(&w, &format!("sessions where cwd:{cwd}"))),
                ["codex:work-root"]
            );
        }
        // A reference is evidence of a relation, not structural ownership.
        assert_eq!(
            ids(&q(&w, "sessions where cwd:/w/f")),
            ["codex:work-reference"]
        );
    }
}

#[test]
fn physical_true_lists_each_session() {
    let w = logical_work();
    assert_eq!(q(&w, "sessions where physical:true")["count"], 6);
    assert_eq!(q(&w, "sessions")["count"], 2);
    assert_eq!(
        ids(&q(&w, "sessions where physical:true cwd:/w/c")),
        ["codex:work-continuation"]
    );
    assert_eq!(
        ids(&q(&w, "sessions where id:codex:work-continuation")),
        ["codex:work-continuation"]
    );
    assert_eq!(q(&w, "sessions where kind:main")["count"], 4);
    // Naming kind under OR does not lift the source's logical default.
    assert_eq!(
        q(&w, "sessions where (kind:main OR kind:subagent)")["count"],
        2
    );
}

#[test]
fn physical_false_refused() {
    let w = logical_work();
    let failure = run_q(&w, ask("sessions where physical:false")).unwrap_err();
    assert!(
        failure
            .message
            .contains("physical:false is the default listing"),
        "{failure:?}"
    );
}

#[test]
fn physical_complements_can_share_a_logical_root() {
    let w = logical_work();
    for condition in ["cwd:/w/a", "NOT cwd:/w/a"] {
        assert!(
            ids(&q(&w, &format!("sessions where {condition}")))
                .contains(&"codex:work-root".to_owned()),
            "{condition}"
        );
    }
}

#[test]
fn matching_fork_work_keeps_its_root_rank_and_source_snippet() {
    let w = logical_work();
    let answer = q(&w, "sessions where cwd:/w/e forkneedle");
    assert_eq!(ids(&answer), ["codex:work-root"]);
    assert!(answer["rows"][0]["rank"].is_number());
    assert!(
        answer["rows"][0]["snippet"]["text"]
            .as_str()
            .unwrap()
            .contains("forkneedle")
    );
    assert_eq!(
        ids(&q(&w, "sessions where physical:true cwd:/w/e forkneedle")),
        ["codex:work-fork"]
    );
}

#[test]
fn unresolved_ancestry_stays_separate_and_does_not_use_a_stale_root() {
    let mut w = logical_work();
    w.fx.derive().unwrap();
    // A second recorded parent makes the old, previously derived root invalid.
    w.fx.link(
        "codex:work-reference",
        "codex:work-continuation",
        "spawn",
        None,
    )
    .unwrap();
    assert_eq!(
        ids(&q(&w, "sessions where cwd:/w/c")),
        ["codex:work-continuation"]
    );
    assert_eq!(
        ids(&q(&w, "sessions where cwd:/w/d")),
        ["codex:work-resume"]
    );
    // A cycle likewise never chooses an arbitrary logical root.
    w.fx.link("codex:work-child", "codex:work-root", "resume", None)
        .unwrap();
    assert_eq!(ids(&q(&w, "sessions where cwd:/w/b")), ["codex:work-child"]);
}

#[test]
fn why_counts_folded_sessions() {
    let w = logical_work();
    let mut request = ask("sessions where cwd:/w/b");
    request.why = true;
    let answer = run_q(&w, request).unwrap();
    let clauses = answer["why"].as_array().unwrap();
    let logical = clauses
        .iter()
        .find(|row| row["clause"].as_str().unwrap().contains("fold into"))
        .unwrap();
    assert_eq!(logical["matches"], 2);
    assert_eq!(logical["of"], 6);
    let cwd = clauses
        .iter()
        .find(|row| row["clause"].as_str().unwrap().starts_with("cwd:"))
        .unwrap();
    assert_eq!(cwd["matches"], 1);
    assert_eq!(cwd["of"], 6);
}

#[test]
fn saved_sessions_fold_their_own_matches() {
    let mut w = logical_work();
    save_definition(&mut w, "other_directory", "sessions where cwd:/w/c");
    assert_eq!(
        ids(&q(&w, "sessions where query:other_directory")),
        ["codex:work-root"]
    );
    save_definition(
        &mut w,
        "physical_directory",
        "sessions where physical:true cwd:/w/c",
    );
    assert_eq!(
        ids(&q(&w, "sessions where query:physical_directory")),
        ["codex:work-continuation"]
    );
}

#[test]
fn hidden_logical_root_hides_listing_but_not_measurement() {
    let mut w = logical_work();
    w.fx.note(
        "hidden",
        None,
        Some("hidden work"),
        "session:codex:work-root",
    )
    .unwrap();
    let bare = ids(&q(&w, "sessions"));
    let matched = ids(&q(&w, "sessions where (kind:main OR kind:subagent)"));
    assert_eq!(bare, ["codex:work-reference"]);
    assert_eq!(
        matched, bare,
        "outer root visibility applies to both access paths"
    );
    assert!(ids(&q(&w, "sessions where cwd:/w/c")).is_empty());
    let usage = q(&w, "sessions where cwd:/w/c | measure usage");
    assert_eq!(usage["data"]["known_response_messages"], 5);
}
