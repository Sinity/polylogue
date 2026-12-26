//! What `ends_open` and `triage_score` read, over Morrow: every session's
//! values equal those worked out here, in Rust, from the message, call and
//! annotation rows by the rules in docs/measures.md (Open and triage facts),
//! before and after annotations are written and a session grows.

use super::{rows, submit};
use polylogue_model::annotation::{AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink};
use polylogue_model::command::NO_MATCH_PROGRAMS;
use polylogue_model::user::UserWrite;
use polylogue_model::{Json, Reference};
use polylogue_store::{Reader, index_rows};
use polylogue_testkit::{Morrow, MorrowSet, session};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;

const FIELDS: &[&str] = &[
    "id",
    "ends_open",
    "unrecovered_failures",
    "failure_streak",
    "outlier",
    "corrections",
    "open_items",
    "triage_score",
];
const THIRTY_DAYS_MS: i64 = 2_592_000_000;

fn sql(reader: &Reader<'_>, text: &str) -> Vec<Value> {
    reader.query(text, &[]).unwrap()
}

fn text(value: &Value) -> Option<&str> {
    value.as_str()
}

/// A shell run that decided something: a search that found nothing exits
/// with 1 and is neither.
fn decided(call: &Value) -> bool {
    let Some(command) = text(&call["command_norm"]) else {
        return false;
    };
    let program = command.split(' ').next().unwrap();
    let found_nothing =
        call["exit_code"] == 1 && (NO_MATCH_PROGRAMS.contains(&program) || command == "git grep");
    matches!(text(&call["outcome"]), Some("ok" | "error")) && !found_nothing
}

fn median(mut values: Vec<i64>) -> Option<f64> {
    values.sort_unstable();
    let upper = *values.get(values.len() / 2)?;
    let lower = values[(values.len() - 1) / 2];
    Some((lower as f64 + upper as f64) / 2.0)
}

/// Each session's stored facts and its field values, by session ID.
fn expected(reader: &Reader<'_>) -> (Vec<Value>, BTreeMap<String, Value>) {
    let sessions = sql(
        reader,
        "SELECT s.pk, s.id, s.last_active_at AS at, t.wall_ms,
                json_extract(s.live_facts, '$.todo') AS todo
         FROM session s LEFT JOIN session_timing t ON t.session_pk = s.pk ORDER BY s.id",
    );
    let repository_of: BTreeMap<String, Value> =
        rows(reader, "sessions where physical:true", &["id", "repo"])
            .iter()
            .map(|row| (text(&row["id"]).unwrap().to_owned(), row["repo"].clone()))
            .collect();
    let repositories: Vec<Value> = sessions
        .iter()
        .map(|s| {
            let known = repository_of.get(text(&s["id"]).unwrap());
            known.cloned().unwrap_or_default()
        })
        .collect();
    let mut messages = sql(
        reader,
        "SELECT pk, id, session_pk, hex(session_order) AS place, role, written_by, prompt_kind,
                duplicate_of, on_active_path,
                json_extract(attrs_json, '$.production.response_boundary_unknown') AS unbounded,
                pl_cost(model, at, input_tokens, output_tokens, cache_read_tokens,
                        cache_write_tokens, reasoning_tokens, cache_write_long_tokens,
                        service_tier, speed) AS cost
         FROM message",
    );
    messages.sort_by_key(|m| (m["place"].to_string(), m["id"].to_string()));
    let calls = sql(
        reader,
        "SELECT t.session_pk, b.message_pk, b.position, t.command_norm, t.outcome, t.exit_code,
                t.result_message_id
         FROM tool_call t JOIN block b ON b.pk = t.call_block_pk ORDER BY b.position",
    );
    let notes = sql(
        reader,
        "SELECT a.id, a.root, a.kind, a.key, a.value, a.author, a.created_at, l.role, l.ref
         FROM authored.annotation a
         JOIN authored.revision_standing r
           ON r.kind = 'annotation' AND r.id = a.id AND r.state = 'current'
         JOIN authored.annotation_link l ON l.annotation = a.id",
    );
    let session_of_message: BTreeMap<&str, &Value> = messages
        .iter()
        .map(|m| (text(&m["id"]).unwrap(), &m["session_pk"]))
        .collect();
    let replied: BTreeSet<&str> = notes
        .iter()
        .filter(|n| n["role"] == "replies_to")
        .map(|n| text(&n["ref"]).unwrap())
        .map(|r| r.split(['@']).next().unwrap())
        .collect();
    let answered = |note: &Value| {
        replied.contains(format!("annotation:{}", text(&note["root"]).unwrap()).as_str())
    };

    struct Own {
        prompt: bool,
        call: bool,
        unrecovered: i64,
        streak: i64,
        cost: Option<i64>,
    }
    let own: Vec<Own> = sessions
        .iter()
        .map(|s| {
            let mine: Vec<&Value> = messages
                .iter()
                .filter(|m| m["session_pk"] == s["pk"])
                .collect();
            let shown = |m: &&&Value| m["duplicate_of"].is_null() && m["on_active_path"] != 0;
            let mut latest: BTreeMap<&str, (bool, i64)> = BTreeMap::new();
            let mut streak = 0;
            let mut open_call = false;
            for m in &mine {
                for call in calls.iter().filter(|c| c["message_pk"] == m["pk"]) {
                    open_call |= shown(&m) && call["result_message_id"].is_null();
                    if decided(call) {
                        let run = latest
                            .entry(text(&call["command_norm"]).unwrap())
                            .or_default();
                        let failed = call["outcome"] == "error";
                        *run = (failed, if failed { run.1 + 1 } else { 0 });
                        streak = streak.max(run.1);
                    }
                }
            }
            Own {
                prompt: mine
                    .iter()
                    .rfind(shown)
                    .is_some_and(|m| m["written_by"] == "human" && m["prompt_kind"] != "command"),
                call: open_call,
                unrecovered: latest.values().filter(|(failed, _)| *failed).count() as i64,
                streak,
                cost: mine
                    .iter()
                    .filter(|m| {
                        m["duplicate_of"].is_null()
                            && m["role"] == "assistant"
                            && m["written_by"] == "model"
                            && (m["unbounded"].is_null() || m["unbounded"] == 0)
                    })
                    .filter_map(|m| m["cost"].as_i64())
                    .reduce(|a, b| a + b),
            }
        })
        .collect();

    let stored = sessions
        .iter()
        .zip(&own)
        .map(|(s, own)| {
            json!({
                "id": s["id"],
                "unanswered_prompt": i64::from(own.prompt),
                "unfinished_tool_call": i64::from(own.call),
                "unrecovered_failures": own.unrecovered,
                "failure_streak": own.streak,
            })
        })
        .collect();

    let fields = sessions
        .iter()
        .zip(&own)
        .map(|(s, mine)| {
            // The note is about the session, or a message or block of it.
            let about = |n: &&Value| {
                let (kind, name) = text(&n["ref"]).unwrap().split_once(':').unwrap();
                let name = name.split(['#', '@']).next().unwrap();
                n["role"] == "about"
                    && match kind {
                        "session" => s["id"] == name,
                        "message" | "block" => session_of_message.get(name) == Some(&&s["pk"]),
                        _ => false,
                    }
            };
            let count = |test: &dyn Fn(&Value) -> bool| {
                notes
                    .iter()
                    .filter(about)
                    .filter(|n| test(n))
                    .map(|n| text(&n["id"]).unwrap())
                    .collect::<BTreeSet<_>>()
                    .len() as i64
            };
            let on_session = format!("session:{}", text(&s["id"]).unwrap());
            let left_open = notes.iter().any(|n| {
                n["role"] == "about"
                    && n["ref"] == on_session.as_str()
                    && (n["kind"] == "handoff" && !answered(n)
                        || n["kind"] == "outcome" && n["value"] == "\"partial\"")
            });
            let at = s["at"].as_i64();
            let before: Vec<usize> = (0..sessions.len())
                .filter(|&i| {
                    let other = &sessions[i];
                    // Each session here worked in one repository at most.
                    let same = !repositories[i].is_null()
                        && Some(&repositories[i]) == repository_of.get(text(&s["id"]).unwrap());
                    same && at
                        .zip(other["at"].as_i64())
                        .is_some_and(|(at, other)| (at - THIRTY_DAYS_MS..at).contains(&other))
                })
                .collect();
            let beyond = |value: Option<i64>, usual: Vec<i64>| {
                value
                    .zip(median(usual))
                    .is_some_and(|(value, usual)| usual > 0.0 && value as f64 >= 3.0 * usual)
            };
            let outlier = beyond(
                mine.cost,
                before.iter().filter_map(|&i| own[i].cost).collect(),
            ) || beyond(
                s["wall_ms"].as_i64(),
                before
                    .iter()
                    .filter_map(|&i| sessions[i]["wall_ms"].as_i64())
                    .collect(),
            );
            let corrections = count(&|n| n["kind"] == "correction" && n["author"] == "operator");
            let open_items =
                count(&|n| n["kind"] == "question" && !answered(n) || n["kind"] == "problem");
            let triaged = notes.iter().any(|n| {
                n["kind"] == "tag"
                    && n["key"] == "triaged"
                    && n["ref"] == on_session.as_str()
                    && n["created_at"].as_i64() > at
            });
            let score = if triaged {
                0
            } else {
                mine.unrecovered
                    + i64::from(mine.streak >= 3)
                    + i64::from(outlier)
                    + i64::from(corrections >= 3)
                    + open_items
            };
            let id = text(&s["id"]).unwrap().to_owned();
            let row = json!({
                "id": id,
                "ends_open": mine.prompt || mine.call || !s["todo"].is_null() || left_open,
                "unrecovered_failures": mine.unrecovered,
                "failure_streak": mine.streak,
                "outlier": outlier,
                "corrections": corrections,
                "open_items": open_items,
                "triage_score": score,
            });
            (id, row)
        })
        .collect();
    (stored, fields)
}

/// Compares every session's stored facts and fields with [`expected`];
/// returns the fields by session ID.
fn check(morrow: &Morrow, when: &str) -> BTreeMap<String, Value> {
    let pool = morrow.reads();
    let reader = pool.reader().unwrap();
    let (stored, fields) = expected(&reader);
    assert_eq!(
        sql(
            &reader,
            "SELECT s.id, t.unanswered_prompt, t.unfinished_tool_call, t.unrecovered_failures,
                    t.failure_streak
             FROM session s LEFT JOIN session_triage t ON t.session_pk = s.pk ORDER BY s.id",
        ),
        stored,
        "{when}"
    );
    let read: BTreeMap<String, Value> = rows(&reader, "sessions where physical:true", FIELDS)
        .into_iter()
        .map(|mut row| {
            let object = row.as_object_mut().unwrap();
            object.retain(|name, _| FIELDS.contains(&name.as_str()));
            (row["id"].as_str().unwrap().to_owned(), row)
        })
        .collect();
    assert_eq!(read, fields, "{when}");
    read
}

fn note(kind: AnnotationKind, key: Option<&str>, value: Option<Json>, target: &str) -> UserWrite {
    UserWrite::Assert {
        annotations: vec![NewAnnotation {
            kind,
            key: key.map(Into::into),
            value,
            valid_until: None,
            links: vec![NewAnnotationLink {
                role: LinkRole::About,
                reference: Reference::parse(target).unwrap(),
            }],
        }],
    }
}

/// Session #4 goes on: the same check fails three times, and a fourth run
/// has no result yet.
fn failing_runs() -> String {
    let base = |n: u32, parent: u32, kind: &str| {
        json!({
            "isSidechain": false, "userType": "external", "entrypoint": "cli",
            "cwd": "/home/op/morrow", "sessionId": "7f3a2c10-0004-4000-8000-000000000004",
            "version": "2.1.220", "gitBranch": "main",
            "parentUuid": format!("c4000000-0000-4000-8000-{parent:012}"),
            "uuid": format!("c4000000-0000-4000-8000-{n:012}"),
            "timestamp": format!("2026-10-03T14:{n:02}:00.000Z"), "type": kind,
        })
    };
    let mut lines = String::new();
    for run in 0..4 {
        let at = 11 + run * 2;
        let call = format!("toolu_05{run:02}");
        let mut asked = base(at, at - 1, "assistant");
        asked["message"] = json!({
            "model": "claude-fable-5-1", "id": format!("msg_c4{at:010}"), "type": "message",
            "role": "assistant", "stop_reason": "tool_use", "stop_sequence": null,
            "content": [{"type": "tool_use", "id": call, "name": "Bash",
                         "input": {"command": "cargo bench"}}],
            "usage": {"input_tokens": 1000, "cache_creation_input_tokens": 0,
                      "cache_read_input_tokens": 0, "output_tokens": 100,
                      "service_tier": "standard"},
        });
        lines += &format!("{asked}\n");
        if run < 3 {
            let mut answer = base(at + 1, at, "user");
            answer["message"] = json!({"role": "user", "content": [{
                "type": "tool_result", "tool_use_id": call, "is_error": true,
                "content": "Exit code 101\nerror: no bench target",
            }]});
            lines += &format!("{answer}\n");
        }
    }
    lines
}

#[test]
fn stored_facts_equal_the_rules_over_morrow_after_notes_and_an_append() {
    let morrow = Morrow::lay_out(MorrowSet::Main);
    let (mut engine, lock) = morrow.engine();
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    morrow.import_exports(&mut engine);
    engine.writer().flush().unwrap();
    let first = check(&morrow, "after the first pass");
    let of = |read: &BTreeMap<String, Value>, n: u8, field: &str| {
        read[&session(n).to_string()][field].clone()
    };
    // FACTS.md: #4 ends with a person's thanks nobody answered.
    assert_eq!(of(&first, 4, "ends_open"), true);

    // Notes about sessions, and about a message inside one.
    let message = {
        let pool = morrow.reads();
        let reader = pool.reader().unwrap();
        sql(
            &reader,
            &format!(
                "SELECT m.id FROM message m JOIN session s ON s.pk = m.session_pk
                 WHERE s.id = '{}' ORDER BY m.id LIMIT 1",
                session(1)
            ),
        )[0]["id"]
            .as_str()
            .unwrap()
            .to_owned()
    };
    let on_message = format!("message:{message}");
    let on = |n: u8| format!("session:{}", session(n));
    let words = |text: &str| Some(json!(text));
    let before = of(&first, 1, "triage_score").as_i64().unwrap();
    for (id, write) in [
        (
            "n1",
            note(AnnotationKind::Correction, None, words("one"), &on(1)),
        ),
        (
            "n2",
            note(AnnotationKind::Correction, None, words("two"), &on_message),
        ),
        (
            "n3",
            note(
                AnnotationKind::Correction,
                None,
                words("three"),
                &on_message,
            ),
        ),
        (
            "n4",
            note(AnnotationKind::Question, None, words("why?"), &on_message),
        ),
        (
            "n5",
            note(AnnotationKind::Outcome, None, words("partial"), &on(5)),
        ),
        (
            "n6",
            note(AnnotationKind::Handoff, None, words("go on"), &on(6)),
        ),
        (
            "n7",
            note(AnnotationKind::Tag, Some("triaged"), None, &on(4)),
        ),
    ] {
        submit(&engine.writer(), id, write);
    }
    let noted = check(&morrow, "after the notes");
    assert_eq!(of(&noted, 1, "corrections"), 3);
    assert_eq!(of(&noted, 1, "open_items"), 1);
    assert_eq!(of(&noted, 1, "triage_score"), before + 2);
    assert_eq!(of(&noted, 5, "ends_open"), true);
    assert_eq!(of(&noted, 6, "ends_open"), true);
    assert_eq!(of(&noted, 4, "triage_score"), 0);

    let file = ".claude/projects/-home-op-morrow/7f3a2c10-0004-4000-8000-000000000004.jsonl";
    std::fs::OpenOptions::new()
        .append(true)
        .open(morrow.file(file))
        .unwrap()
        .write_all(failing_runs().as_bytes())
        .unwrap();
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    engine.writer().flush().unwrap();
    let grown = check(&morrow, "after the append");
    assert_eq!(of(&grown, 4, "failure_streak"), 3);
    assert_eq!(of(&grown, 4, "ends_open"), true);
    drop(engine);
    drop(lock);

    // An archive that reads the grown files once stores the same facts.
    let whole = Morrow {
        dir: tempfile::tempdir().unwrap(),
        home: morrow.home.clone(),
        root: morrow.dir.path().join("whole"),
        set: MorrowSet::Main,
    };
    let (pass, _) = whole.run_until_idle();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    check(&whole, "from empty");
    let index = |of: &Morrow| of.root.join("index/index.db");
    let compared = index_rows::compare(&index(&morrow), &index(&whole), 5).unwrap();
    let triage: Vec<String> = compared
        .differences
        .iter()
        .map(ToString::to_string)
        .filter(|difference| difference.contains("session_triage"))
        .collect();
    assert_eq!(triage, Vec::<String>::new());
    assert!(
        compared
            .tables
            .iter()
            .any(|(name, rows)| name == "session_triage" && *rows >= 8)
    );
}
