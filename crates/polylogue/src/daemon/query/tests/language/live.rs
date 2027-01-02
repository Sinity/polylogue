//! The live view, the change feed and the signal notices as queries:
//! `sessions` with live fields, the `feed` unit and `deliveries`.

use super::{QueryRequest, fixture_context, run};
use crate::test_daemon::archives::WriterArchive;
use polylogue_model::{Event, Json, Output, Session, SessionId, SessionKind, Timestamp};
use polylogue_store::ReadPool;
use polylogue_store::query::fields::{live_state, live_until};
use serde_json::{Value, json};

fn ask(text: &str, now: i64) -> QueryRequest<'_> {
    QueryRequest {
        page_size: Some(100),
        context: fixture_context(now, "UTC", 0),
        ..super::ask(text)
    }
}

const MIN: i64 = 60_000;
/// 2026-10-18 14:00 UTC.
const T0: i64 = 1_792_332_000_000;

fn sid(n: &str) -> SessionId {
    SessionId::parse(&format!("claude-code:{n}")).unwrap()
}

/// Stores hook lines `(session, kind, minutes after T0, payload)` as one
/// step of the hook spool.
fn hooks(w: &mut WriterArchive, lines: &[(&str, &str, i64, Json)]) {
    let lines: Vec<(&str, String, i64, Json)> = lines
        .iter()
        .map(|(s, kind, min, data)| (*s, format!("hook_{kind}"), *min, data.clone()))
        .collect();
    append_live_lines(w, &lines);
}

/// Stores live event lines `(session, full kind, minutes after T0,
/// data)` as one step of the hook spool.
fn append_live_lines<K: AsRef<str>>(w: &mut WriterArchive, lines: &[(&str, K, i64, Json)]) {
    w.append_output(
        "spool",
        "hook-spool",
        "/spool",
        lines.len() as u64,
        |start| {
            let events: Vec<Event> = lines
                .iter()
                .enumerate()
                .map(|(i, (s, kind, min, data))| Event {
                    session: Some(sid(s)),
                    kind: kind.as_ref().to_owned(),
                    at: Timestamp::from_unix_ms(T0 + min * MIN),
                    at_quality: polylogue_model::TimeQuality::Intrinsic,
                    at_precision: Some(polylogue_model::Precision::Instant),
                    at_until: None,
                    after: None,
                    range: Some((start + i as u64, start + i as u64 + 1)),
                    data: data.clone(),
                })
                .collect();
            let mut sessions: Vec<Session> = vec![];
            for (s, ..) in lines {
                if !sessions.iter().any(|x| x.id == sid(s)) {
                    sessions.push(Session::new(sid(s), SessionKind::Main));
                }
            }
            Output {
                sessions,
                events: events.into_iter().map(Into::into).collect(),
                ..Output::default()
            }
        },
    );
}

/// A person's prompt in session `n` at `at` ms.
fn prompt(n: &str, at: i64) -> polylogue_model::Message {
    crate::test_daemon::archives::message_in(
        &sid(n).to_string(),
        &format!("claude-code:{n}-prompt"),
        polylogue_model::Role::User,
        at,
        vec![polylogue_model::Block::Text {
            text: "a prompt".into(),
        }],
    )
}

/// As [`hooks`], with each line's minutes counted from `at` ms instead of
/// [`T0`].
fn append_hooks_at(w: &mut WriterArchive, lines: &[(&str, &str, i64, Json)], at: i64) {
    let shifted: Vec<(&str, String, i64, Json)> = lines
        .iter()
        .map(|(s, kind, min, data)| (*s, format!("hook_{kind}"), *min, data.clone()))
        .collect();
    let events: Vec<Event> = shifted
        .iter()
        .map(|(s, kind, min, data)| Event {
            session: Some(sid(s)),
            kind: kind.clone(),
            at: Timestamp::from_unix_ms(at + min * MIN),
            at_quality: polylogue_model::TimeQuality::Intrinsic,
            at_precision: Some(polylogue_model::Precision::Instant),
            at_until: None,
            after: None,
            range: None,
            data: data.clone(),
        })
        .collect();
    let output = Output {
        events: events.into_iter().map(Into::into).collect(),
        ..Output::default()
    };
    w.write_output("spool", "hook-spool", "/spool", output, lines.len() as u64);
}

/// `(session, state, until in minutes after T0)` at `min` minutes.
fn states(w: &WriterArchive, min: i64) -> Vec<(String, String, Option<i64>)> {
    let pool = ReadPool::open(&w.archive).unwrap();
    let r = pool.reader().unwrap();
    let now = T0 + min * MIN;
    let rows = r
        .query(
            &format!(
                "SELECT s.id, {} AS live, {} AS until FROM session s ORDER BY s.id",
                live_state("s", now),
                live_until("s", now)
            ),
            &[],
        )
        .unwrap();
    rows.iter()
        .map(|r| {
            (
                r["id"]
                    .as_str()
                    .unwrap()
                    .trim_start_matches("claude-code:")
                    .to_owned(),
                r["live"].as_str().unwrap().to_owned(),
                r["until"].as_i64().map(|u| (u - T0) / MIN),
            )
        })
        .collect()
}

fn st(s: &str, state: &str, until: Option<i64>) -> (String, String, Option<i64>) {
    (s.to_owned(), state.to_owned(), until)
}

#[test]
fn recent_orders_untitled_conversations_by_message_time_even_with_later_hooks() {
    use crate::test_daemon::archives::ids;
    let mut w = WriterArchive::new();
    for (name, minute) in [
        ("a", 3),
        ("z", 3),
        ("backfill", 1),
        ("working", 0),
        ("waiting", 0),
    ] {
        w.write(name, vec![prompt(name, T0 + minute * MIN)]);
    }
    for name in ["undated-a", "undated-z"] {
        let mut undated = prompt(name, T0);
        undated.at = None;
        undated.at_quality = polylogue_model::TimeQuality::Unknown;
        undated.at_precision = None;
        w.write(name, vec![undated]);
    }
    hooks(
        &mut w,
        &[
            ("hooks-only", "user_prompt_submit", 9, json!({})),
            ("backfill", "user_prompt_submit", 10, json!({})),
            ("backfill", "stop", 11, json!({})),
            ("working", "user_prompt_submit", 12, json!({})),
            ("waiting", "user_prompt_submit", 13, json!({})),
            (
                "waiting",
                "permission_request",
                14,
                json!({"tool_name":"Bash"}),
            ),
        ],
    );
    w.writer.summarize().unwrap();
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let request = |text| ask(text, T0 + 15 * MIN);
    let list = |text| run(&reader, request(text)).unwrap();
    let ordinary = list("sessions");
    let recent = list("query:recent");
    assert_eq!(recent["rows"], ordinary["rows"]);
    let order = ids(&recent);
    assert_eq!(
        &order[..5],
        [
            "claude-code:z",
            "claude-code:a",
            "claude-code:backfill",
            "claude-code:working",
            "claude-code:waiting"
        ]
    );
    assert_eq!(
        &order[5..7],
        ["claude-code:undated-z", "claude-code:undated-a"]
    );
    assert!(
        recent["rows"].as_array().unwrap()[5..]
            .iter()
            .all(|row| row["last_active"].is_null())
    );
    assert!(
        states(&w, 15)
            .iter()
            .any(|(id, state, _)| id == "hooks-only" && state == "working")
    );
    let mut paged = request("query:recent");
    paged.page_size = Some(1);
    let (pages, _) = super::every_page(&reader, paged);
    assert_eq!(pages, ordinary["rows"].as_array().unwrap().as_slice());
    assert!(
        ids(&list("query:running"))
            .iter()
            .any(|id| id == "claude-code:working")
    );
    assert_eq!(ids(&list("query:waiting")), ["claude-code:waiting"]);
    assert_eq!(
        ids(&list("sessions | sort by last_event_at desc"))[0],
        "claude-code:waiting"
    );
}

#[test]
fn live_state_follows_stored_lines_and_the_time() {
    // Live state on hook events alone (no process lines). Without
    // process lines, hook events hold for the live window and the
    // session is stale afterwards, until a day after its latest event
    // (live-sessions design §3.3: the live table holds "sessions with a
    // live root or activity in the last 24 h").
    let mut w = WriterArchive::new();
    hooks(
        &mut w,
        &[
            ("v1", "session_start", 0, json!({})),
            ("v1", "user_prompt_submit", 1, json!({})),
            (
                "v1",
                "notification",
                41,
                json!({"notification_type": "permission_prompt"}),
            ),
            ("v2", "user_prompt_submit", 50, json!({})),
            (
                "v2",
                "pre_tool_use",
                55,
                json!({"tool_name": "Bash", "tool_use_id": "t1"}),
            ),
            ("v3", "user_prompt_submit", 10, json!({})),
            ("v3", "stop", 20, json!({})),
        ],
    );
    assert_eq!(
        states(&w, 56),
        vec![
            st("v1", "waiting", Some(56)),
            st("v2", "working", Some(70)),
            st("v3", "stale", Some(20 + 24 * 60)),
        ]
    );
    // Asking twice at different times with no write between gives the
    // states for each time.
    assert_eq!(
        states(&w, 60),
        vec![
            st("v1", "stale", Some(41 + 24 * 60)),
            st("v2", "working", Some(70)),
            st("v3", "stale", Some(20 + 24 * 60)),
        ]
    );
    // A Stop makes it idle; a SessionEnd ends it for good.
    hooks(&mut w, &[("v2", "stop", 61, json!({}))]);
    assert_eq!(states(&w, 62)[1], st("v2", "idle", Some(76)));
    hooks(&mut w, &[("v2", "session_end", 63, json!({}))]);
    assert_eq!(states(&w, 64)[1], st("v2", "ended", None));
    // A line applied late (older than the stored one) changes nothing.
    hooks(&mut w, &[("v2", "pre_tool_use", 58, json!({}))]);
    assert_eq!(states(&w, 64)[1], st("v2", "ended", None));
    // A day after their latest event, stale sessions have ended.
    assert_eq!(
        states(&w, 26 * 60),
        vec![
            st("v1", "ended", None),
            st("v2", "ended", None),
            st("v3", "ended", None),
        ]
    );
}

#[test]
fn a_wait_ends_with_the_next_event_and_an_idle_notice_is_not_a_wait() {
    let mut w = WriterArchive::new();
    hooks(
        &mut w,
        &[
            (
                "s",
                "notification",
                0,
                json!({"notification_type": "permission_prompt"}),
            ),
            ("s", "post_tool_use", 1, json!({})),
        ],
    );
    assert_eq!(states(&w, 2), vec![st("s", "working", Some(16))]);
    hooks(
        &mut w,
        &[(
            "s",
            "notification",
            3,
            json!({"notification_type": "idle_prompt"}),
        )],
    );
    assert_eq!(states(&w, 4), vec![st("s", "idle", Some(18))]);
}

#[test]
fn live_state_is_total_for_sessions_without_hooks() {
    // Historical sessions with no hook or process lines have
    // ended; one whose transcript grew within the window is `unknown`, and
    // ended once the window has passed (live-sessions design §8: "Time-only
    // inference survives only as the `unknown` row").
    let mut f = WriterArchive::new();
    for (id, last) in [("old", T0 - 24 * 60 * MIN), ("new", T0)] {
        f.write_session(
            Session::new(sid(id), SessionKind::Main),
            vec![prompt(id, last)],
        );
    }
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let at = |min: i64| -> Vec<Value> {
        let now = T0 + min * MIN;
        r.query(
            &format!(
                "SELECT s.native_id AS id, {} AS live FROM session s ORDER BY s.id",
                live_state("s", now)
            ),
            &[],
        )
        .unwrap()
    };
    assert_eq!(
        at(60),
        vec![
            json!({"id": "new", "live": "ended"}),
            json!({"id": "old", "live": "ended"})
        ]
    );
    assert_eq!(
        at(10),
        vec![
            json!({"id": "new", "live": "unknown"}),
            json!({"id": "old", "live": "ended"})
        ]
    );
}

#[test]
fn peers_are_symmetric() {
    // Peers are symmetric, through the live query.
    let mut f = WriterArchive::new();
    let now = T0 + MIN;
    // d, e and f work in checkouts of one repository, whose root commit
    // the repository lookups of their directories read.
    let root = "1111111111111111111111111111111111111111";
    f.directories = ["/x", "/y"]
        .map(|path| crate::test_daemon::archives::checkout(path, None, &[root]))
        .into();
    // (id, latest event, waiting on, cwd)
    let rows = [
        ("a", "pre_tool_use", None, "/src/tide"),
        ("b", "notification", Some("permission_request"), "/src/tide"),
        ("c", "stop", None, "/src/tide/web"),
        ("d", "pre_tool_use", None, "/x"),
        ("e", "stop", None, "/y"),
        ("f", "stop", None, "/y"),
    ];
    for (id, event, waiting, cwd) in rows {
        // f's latest line is two days old: it has ended.
        let at = if id == "f" { T0 - 48 * 60 * MIN } else { T0 };
        let mut session = Session::new(sid(id), SessionKind::Main);
        session.cwd = vec![cwd.into()];
        f.write_session(session, vec![prompt(id, at)]);
        let mut lines = vec![(id, event, 0, Json::Null)];
        lines.extend(waiting.map(|kind| (id, kind, 0, Json::Null)));
        append_hooks_at(&mut f, &lines, at);
    }
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let fields = ["id".to_owned(), "live".to_owned(), "peers".to_owned()];
    let out = run(
        &r,
        QueryRequest {
            fields: &fields,
            ..ask("sessions | sort by id", now)
        },
    )
    .unwrap();
    let peers: std::collections::BTreeMap<String, Vec<String>> = out["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let id = row["id"]
                .as_str()
                .unwrap()
                .trim_start_matches("claude-code:")
                .to_owned();
            let p = row["peers"]
                .as_str()
                .unwrap_or("")
                .split_whitespace()
                .map(|p| p.trim_start_matches("claude-code:").to_owned())
                .collect();
            (id, p)
        })
        .collect();
    assert_eq!(peers["a"], ["b"]);
    assert_eq!(peers["b"], ["a"]);
    assert!(
        peers["c"].is_empty(),
        "a directory below another with no repository identity is not the same worktree"
    );
    assert_eq!(peers["d"], ["e"]);
    assert!(peers["f"].is_empty(), "an ended session has no peers");
    for (a, pa) in &peers {
        for (b, pb) in &peers {
            assert_eq!(pa.contains(b), pb.contains(a), "{a} {b}");
        }
    }
    // The live view lists waiting before working before idle, and leaves
    // ended sessions out.
    let live = run(&r, ask("query:running", now)).unwrap();
    let order: Vec<&str> = live["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row["id"]
                .as_str()
                .unwrap()
                .trim_start_matches("claude-code:")
        })
        .collect();
    assert_eq!(order.len(), 5, "{order:?}");
    // b waits; a and d work; c and e are idle; f has ended.
    assert_eq!(order[0], "b");
    let mut working = order[1..3].to_vec();
    working.sort_unstable();
    assert_eq!(working, ["a", "d"], "{order:?}");
    let mut idle = order[3..].to_vec();
    idle.sort_unstable();
    assert_eq!(idle, ["c", "e"], "{order:?}");
}

#[test]
fn the_change_feed_continues_from_its_cursor() {
    let mut w = WriterArchive::new();
    hooks(
        &mut w,
        &[
            ("a", "user_prompt_submit", 0, json!({})),
            ("b", "user_prompt_submit", 0, json!({})),
        ],
    );
    let refs = |v: &Value| -> Vec<String> {
        v["rows"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| r["kind"] == "session")
            .map(|r| r["ref"].as_str().unwrap().to_owned())
            .collect()
    };
    let pool = ReadPool::open(&w.archive).unwrap();
    let r = pool.reader().unwrap();
    let all = run(&r, ask("feed", T0)).unwrap();
    assert_eq!(refs(&all), ["claude-code:a", "claude-code:b"]);
    let cursor = all["read_position"]["cursor"].as_str().unwrap().to_owned();
    let after = format!("feed where after:{cursor}");
    assert!(refs(&run(&r, ask(&after, T0)).unwrap()).is_empty());
    drop(r);
    drop(pool);
    hooks(&mut w, &[("b", "stop", 1, json!({}))]);
    let pool = ReadPool::open(&w.archive).unwrap();
    let r = pool.reader().unwrap();
    let later = run(&r, ask(&after, T0)).unwrap();
    assert_eq!(refs(&later), ["claude-code:b"]);
    assert!(later["rows"][0]["live_changed"].is_i64());
    // A malformed cursor is refused, not read as "from the start".
    assert_eq!(
        run(&r, ask("feed where after:12", T0)).unwrap_err().code(),
        "invalid_query"
    );
}

#[test]
fn stored_facts_equal_applying_the_stored_lines() {
    let lines = [
        ("f", "user_prompt_submit", 1, json!({})),
        ("f", "permission_request", 2, json!({})),
        ("f", "post_tool_use", 2, json!({})),
        ("f", "stop", 4, json!({})),
        // Arrives after the stop but happened before it.
        (
            "f",
            "pre_tool_use",
            3,
            json!({"tool_name": "Bash", "tool_use_id": "t"}),
        ),
    ];
    let mut w = WriterArchive::new();
    // One line per step, so equal and late instants arrive separately.
    for line in &lines {
        hooks(&mut w, std::slice::from_ref(line));
    }
    w.writer.summarize().unwrap();
    // The expected rows: the lines applied in (time, offset) order.
    let mut ordered: Vec<_> = lines.iter().enumerate().collect();
    ordered.sort_by_key(|(i, (_, _, min, _))| (*min, *i));
    let mut facts = polylogue_model::live::LiveFacts::default();
    let mut closed = Vec::new();
    for (_, (_, kind, min, data)) in ordered {
        closed.extend(polylogue_model::live::apply_live_event(
            &mut facts,
            &format!("hook_{kind}"),
            T0 + min * MIN,
            data,
        ));
    }
    let stored = w.rows("SELECT live_facts FROM session WHERE id = 'claude-code:f'");
    let stored_facts: polylogue_model::live::LiveFacts =
        serde_json::from_str(stored[0]["live_facts"].as_str().unwrap()).unwrap();
    assert_eq!(stored_facts, facts);
    let intervals = w.rows(
        "SELECT aspect, value, started_at, ended_at FROM live_interval ORDER BY started_at, aspect",
    );
    closed.sort_by(|a, b| (a.start, a.aspect.as_str()).cmp(&(b.start, b.aspect.as_str())));
    let expected: Vec<Value> = closed
        .iter()
        .map(|i| json!({"aspect": i.aspect.as_str(), "value": i.value, "started_at": i.start, "ended_at": i.end}))
        .collect();
    assert_eq!(intervals, expected);
}

/// A session's end closes the rows of its processes, children and harness
/// alike: the watcher stops watching an ended session.
#[test]
fn a_session_end_closes_its_process_rows() {
    let identity = |pid: u32, role: &str| json!({"pid": pid, "start": 7, "boot_id": "boot-a", "role": role, "comm": "x"});
    let mut w = WriterArchive::new();
    append_live_lines(
        &mut w,
        &[
            (
                "p",
                "hook_user_prompt_submit",
                0,
                json!({"harness_pid": 10, "harness_start": 7, "boot_id": "boot-a"}),
            ),
            ("p", "process_started", 1, identity(10, "harness")),
            ("p", "process_started", 2, identity(11, "child")),
            ("p", "process_ended", 3, identity(11, "child")),
            ("p", "process_started", 4, identity(12, "child")),
            ("p", "hook_session_end", 5, json!({})),
        ],
    );
    let rows = w.rows("SELECT pid, ended_at FROM live_process ORDER BY pid");
    let ended: Vec<(i64, i64)> = rows
        .iter()
        .map(|r| {
            (
                r["pid"].as_i64().unwrap(),
                (r["ended_at"].as_i64().unwrap() - T0) / MIN,
            )
        })
        .collect();
    assert_eq!(ended, vec![(10, 5), (11, 3), (12, 5)]);
}

/// `rows` of `text` with `fields`, by the field that names each row.
fn fields_of(w: &WriterArchive, text: &str, fields: &[&str]) -> Vec<Value> {
    let pool = ReadPool::open(&w.archive).unwrap();
    let fields: Vec<String> = fields.iter().map(|f| (*f).to_owned()).collect();
    let answer = run(
        &pool.reader().unwrap(),
        QueryRequest {
            fields: &fields,
            ..ask(text, T0 + 60 * MIN)
        },
    )
    .unwrap();
    answer["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| fields.iter().map(|f| row[f.as_str()].clone()).collect())
        .collect()
}

/// A session's processes and calls answer what they read and wrote, with
/// storage apart from calls, and state what else the figures can hold and
/// why some are absent.
#[test]
fn processes_and_tool_calls_answer_what_they_used() {
    let usage = |read: u64, stored: u64| {
        json!({"logical_read_bytes": read, "logical_write_bytes": 0,
               "storage_read_bytes": stored, "storage_write_bytes": 0, "cpu_ms": read})
    };
    let harness = |pid: u32, read: u64, stored: u64, call: &str| {
        let mut data = json!({"harness_pid": pid, "harness_start": 7, "boot_id": "boot-a",
                              "harness_usage": usage(read, stored)});
        if !call.is_empty() {
            data["tool_use_id"] = json!(call);
        }
        data
    };
    let process = |pid: u32, role: &str, used: Json| {
        json!({"pid": pid, "start": 7, "boot_id": "boot-a", "role": role, "comm": "x",
               "usage": used})
    };
    let calls = |n: &str, ids: &[&str]| {
        vec![crate::test_daemon::archives::message_in(
            &sid(n).to_string(),
            &format!("claude-code:{n}-calls"),
            polylogue_model::Role::Assistant,
            T0,
            ids.iter()
                .map(|id| polylogue_model::Block::ToolCall {
                    written_text: None,
                    run_by_script: false,
                    call_id: Some((*id).to_owned()),
                    tool: Some("Bash".into()),
                    action: polylogue_model::ToolAction::Shell,
                    input: Json::Null,
                    command: None,
                    path: None,
                })
                .collect(),
        )]
    };
    let mut w = WriterArchive::new();
    w.write("own", calls("own", &["quick", "unhooked"]));
    w.write("one", calls("one", &["both"]));
    append_live_lines(
        &mut w,
        &[
            ("own", "hook_session_start", 0, harness(10, 1000, 100, "")),
            (
                "own",
                "process_started",
                0,
                process(10, "harness", usage(1000, 100)),
            ),
            // The command came and went between two samples of the watcher.
            (
                "own",
                "hook_pre_tool_use",
                1,
                harness(10, 2000, 100, "quick"),
            ),
            (
                "own",
                "hook_post_tool_use",
                2,
                harness(10, 9000, 100, "quick"),
            ),
            (
                "own",
                "process_started",
                3,
                process(11, "child", usage(5, 4096)),
            ),
            (
                "own",
                "process_started",
                3,
                process(12, "child", json!({"unavailable": "the kernel refused"})),
            ),
            (
                "own",
                "process_unwatched",
                4,
                process(11, "child", usage(50, 8192)),
            ),
            ("own", "hook_stop", 5, harness(10, 9500, 300, "")),
            // One app server runs two sessions.
            (
                "one",
                "process_started",
                1,
                process(20, "harness", usage(1, 1)),
            ),
            (
                "two",
                "process_started",
                1,
                process(20, "harness", usage(1, 1)),
            ),
            ("one", "hook_pre_tool_use", 2, harness(20, 10, 1, "both")),
            ("one", "hook_post_tool_use", 3, harness(20, 30, 1, "both")),
            ("one", "hook_stop", 4, harness(20, 31, 1, "")),
        ],
    );
    let figures = [
        "logical_read_bytes",
        "storage_read_bytes",
        "cpu_time",
        "io_attribution",
    ];
    assert_eq!(
        fields_of(
            &w,
            "tool_calls where session:claude-code:own | sort by idx",
            &[
                "io_unavailable",
                figures[0],
                figures[1],
                figures[2],
                figures[3]
            ]
        ),
        [
            json!([null, 7000, 0, 7000, "exclusive"]),
            json!([
                "no hook recorded counters at its end",
                null,
                null,
                null,
                "unmeasured"
            ]),
        ]
    );
    assert_eq!(
        fields_of(&w, "tool_calls where io_attribution:shared", &figures),
        [json!([20, 0, 20, "shared"])]
    );
    assert_eq!(
        fields_of(
            &w,
            "processes where session:claude-code:own | sort by pid",
            &[
                "pid",
                figures[0],
                figures[1],
                figures[3],
                "ended_by",
                "io_unavailable"
            ]
        ),
        [
            // From the session's first reading, not from the harness's start.
            json!([10, 8500, 200, "exclusive", null, null]),
            json!([11, 50, 8192, "exclusive", "harness_exited", null]),
            json!([12, null, null, "unmeasured", null, "the kernel refused"]),
        ]
    );
    assert_eq!(
        fields_of(&w, "processes where storage_read_bytes > 1000", &["pid"]),
        [json!([11])]
    );
    assert_eq!(
        fields_of(
            &w,
            "processes where session:claude-code:two",
            &["io_attribution"]
        ),
        // One reading says nothing about what the session used.
        [json!(["unmeasured"])]
    );
}

const LOG: &str = "/synthetic/tree/.git/logs/HEAD";

/// A commit ID of one repeated digit.
fn commit(digit: char) -> String {
    digit.to_string().repeat(40)
}

/// The hook lines of `(session, call, start minute, end minute)`, whose window
/// on [`LOG`] holds the commits `made`, each at the byte its digit gives.
fn head_window(
    session: &'static str,
    call: &str,
    minutes: (i64, i64),
    made: &[char],
) -> [(&'static str, &'static str, i64, Json); 2] {
    let entries: Vec<Json> = made
        .iter()
        .map(|digit| {
            json!({"position": 100 + i64::from(u32::from(*digit)), "before": commit('0'),
                   "after": commit(*digit), "at": 1, "action": "commit"})
        })
        .collect();
    let line = |log: Json| json!({"tool_use_id": call, "head_log": {"logs": [log]}});
    let start = json!({"log": LOG, "directory": "/synthetic/tree", "size": 100});
    let end = json!({"log": LOG, "directory": "/synthetic/tree", "size": 900, "from": 0,
                     "entries": entries});
    [
        (session, "hook_pre_tool_use", minutes.0, line(start)),
        (session, "hook_post_tool_use", minutes.1, line(end)),
    ]
}

/// A session whose one message makes the shell calls `ids`.
fn shell_calls(n: &str, ids: &[&str]) -> Vec<polylogue_model::Message> {
    vec![crate::test_daemon::archives::message_in(
        &sid(n).to_string(),
        &format!("claude-code:{n}-calls"),
        polylogue_model::Role::Assistant,
        T0,
        ids.iter()
            .map(|id| polylogue_model::Block::ToolCall {
                written_text: None,
                run_by_script: false,
                call_id: Some((*id).to_owned()),
                tool: Some("Bash".into()),
                action: polylogue_model::ToolAction::Shell,
                input: Json::Null,
                command: Some("git commit -q".into()),
                path: None,
            })
            .collect(),
    )]
}

const HEAD: [&str; 4] = ["id", "head_attribution", "head_commits", "head_unavailable"];

/// What a call is shown with is what appeared while it ran. Another recorded
/// call that had the same entry, or may have, leaves neither as its maker.
#[test]
fn a_commit_is_one_calls_only_while_no_other_call_can_have_made_it() {
    let lines = [
        // Alone: a quiet commit, and nothing.
        head_window("a", "alone", (1, 2), &['1']),
        head_window("a", "still", (3, 4), &[]),
        // A second session only read the log while the first committed.
        head_window("a", "commits", (10, 11), &['2']),
        head_window("b", "reads", (9, 12), &['2']),
        // A third ran Git in a directory it did not name.
        head_window("a", "beside", (20, 21), &['3']),
        // A fourth failed and has no end line, only its turn has.
        head_window("a", "meanwhile", (31, 32), &['6']),
    ];
    let unnamed = |call: &str| json!({"tool_use_id": call, "head_log": {"unresolved": true}});
    let others = [
        ("c", "hook_pre_tool_use", 19, unnamed("unnamed")),
        ("c", "hook_post_tool_use", 22, unnamed("unnamed")),
        head_window("c", "failed", (30, 0), &[])[0].clone(),
        ("c", "hook_stop", 33, json!({})),
        // Its start was never seen, and its end carries an old entry.
        (
            "c",
            "hook_post_tool_use",
            40,
            head_window("c", "half", (39, 40), &['1'])[1].3.clone(),
        ),
    ];
    let mut in_order: Vec<_> = lines.into_iter().flatten().chain(others).collect();
    let expected = [
        json!(["tool:claude-code:a#alone", "during", commit('1'), null]),
        json!(["tool:claude-code:a#still", "none", null, null]),
        json!([
            "tool:claude-code:a#commits",
            "overlapped",
            commit('2'),
            null
        ]),
        json!(["tool:claude-code:a#beside", "overlapped", commit('3'), null]),
        json!([
            "tool:claude-code:a#meanwhile",
            "overlapped",
            commit('6'),
            null
        ]),
        json!([
            "tool:claude-code:a#unhooked",
            "unmeasured",
            null,
            "no hook read a HEAD log around it"
        ]),
        json!(["tool:claude-code:b#reads", "overlapped", commit('2'), null]),
        json!([
            "tool:claude-code:c#unnamed",
            "unmeasured",
            null,
            "the command runs Git in a directory it does not name outright"
        ]),
        json!([
            "tool:claude-code:c#failed",
            "unmeasured",
            null,
            "no hook line reported the call's end"
        ]),
        json!([
            "tool:claude-code:c#half",
            "unmeasured",
            null,
            "the HEAD log was not read at the call's start"
        ]),
    ];
    for _ in 0..2 {
        let mut w = WriterArchive::new();
        w.write(
            "a",
            shell_calls(
                "a",
                &[
                    "alone",
                    "still",
                    "commits",
                    "beside",
                    "meanwhile",
                    "unhooked",
                ],
            ),
        );
        w.write("b", shell_calls("b", &["reads"]));
        w.write("c", shell_calls("c", &["unnamed", "failed", "half"]));
        for line in &in_order {
            append_live_lines(&mut w, std::slice::from_ref(line));
        }
        assert_eq!(
            fields_of(&w, "tool_calls | sort by session, idx", &HEAD),
            expected
        );
        assert_eq!(
            fields_of(
                &w,
                "tool_calls where head_commit:2222222 | sort by session",
                &["id"]
            ),
            [
                json!(["tool:claude-code:a#commits"]),
                json!(["tool:claude-code:b#reads"])
            ]
        );
        // Lines can arrive in any order.
        in_order.reverse();
    }
}

/// A call whose output reported the ID is the one that made the commit,
/// whatever else ran.
#[test]
fn a_reported_commit_is_the_reporting_calls() {
    let mut w = WriterArchive::new();
    let mut messages = shell_calls("a", &["says"]);
    messages.push(crate::test_daemon::archives::message_in(
        &sid("a").to_string(),
        "claude-code:a-result",
        polylogue_model::Role::User,
        T0 + MIN,
        vec![polylogue_model::Block::ToolResult {
            call_id: Some("says".into()),
            output: Some("[topic 4444444] synthetic".into()),
            outcome: polylogue_model::ToolOutcome::Ok,
            reported_duration_ms: None,
            data: None,
            attachments: Vec::new(),
            output_file: None,
        }],
    ));
    w.write("a", messages);
    w.write("b", shell_calls("b", &["reads"]));
    append_live_lines(
        &mut w,
        &[
            head_window("a", "says", (1, 2), &['4']),
            head_window("b", "reads", (1, 2), &['4']),
        ]
        .concat(),
    );
    assert_eq!(
        fields_of(&w, "tool_calls | sort by session", &HEAD[..2]),
        [
            json!(["tool:claude-code:a#says", "reported"]),
            json!(["tool:claude-code:b#reads", "overlapped"])
        ]
    );
}

/// A subagent's hook lines name the session that spawned it. The commit is
/// shown with the call that ran, in the subagent.
#[test]
fn a_subagents_commit_is_shown_with_its_own_call() {
    let mut w = WriterArchive::new();
    w.write("main", shell_calls("main", &["other"]));
    w.write("sub", shell_calls("sub", &["inner"]));
    w.append_output("links", "claude-code", "links.jsonl", 1, |_| Output {
        links: vec![polylogue_store::fixture::writer::link(
            polylogue_model::LinkKind::Spawn,
            "claude-code:main",
            "claude-code:sub",
        )],
        ..Output::default()
    });
    append_live_lines(&mut w, &head_window("main", "inner", (1, 2), &['5']));
    assert_eq!(
        fields_of(
            &w,
            "tool_calls where head_commit:5555555",
            &["session", "head_attribution"]
        ),
        [json!(["claude-code:sub", "during"])]
    );
}

/// A hook can name an ancestor, but its call ID alone is not unique. Neither
/// an unrelated session nor a different call of a descendant is a match.
#[test]
fn head_commit_follows_only_the_recorded_spawn_chain_and_call_id() {
    let mut w = WriterArchive::new();
    w.write("main", shell_calls("main", &["other"]));
    w.write("child", shell_calls("child", &["other"]));
    w.write("grandchild", shell_calls("grandchild", &["inner", "other"]));
    w.write("unrelated", shell_calls("unrelated", &["inner"]));
    w.append_output("links", "claude-code", "links.jsonl", 1, |_| Output {
        links: [("main", "child"), ("child", "grandchild")]
            .into_iter()
            .map(|(p, c)| {
                polylogue_store::fixture::writer::link(
                    polylogue_model::LinkKind::Spawn,
                    &format!("claude-code:{p}"),
                    &format!("claude-code:{c}"),
                )
            })
            .collect(),
        ..Output::default()
    });
    append_live_lines(&mut w, &head_window("main", "inner", (1, 2), &['a']));
    let query = format!("tool_calls where head_commit:{}", commit('a'));
    assert_eq!(
        fields_of(
            &w,
            &query,
            &["id", "session", "head_commits", "head_attribution"]
        ),
        [json!([
            "tool:claude-code:grandchild#inner",
            "claude-code:grandchild",
            commit('a'),
            "during"
        ])]
    );
    let other = format!("tool_calls where head_commit:{}b", "a".repeat(39));
    assert!(fields_of(&w, &other, &["id"]).is_empty());
}

/// The link a commit message carries opens the session whose transcript says
/// the page is its own.
#[test]
fn a_session_page_names_the_one_session_that_states_it() {
    const URL: &str = "https://claude.ai/code/session_0synthetic";
    let mut w = WriterArchive::new();
    w.write("a", shell_calls("a", &["x"]));
    w.write("b", shell_calls("b", &["y"]));
    let states = |w: &mut WriterArchive, n: &str| {
        let event = Event::new(
            Some(sid(n)),
            polylogue_model::SESSION_URL_EVENT,
            None,
            json!({"url": URL}),
        );
        w.append_output(n, "claude-code", &format!("{n}.jsonl"), 1, |start| {
            let mut output = Output::default();
            output.push_event(Event {
                range: Some((start, start + 1)),
                ..event
            });
            output
        });
    };
    let failure = |w: &WriterArchive| {
        run(
            &ReadPool::open(&w.archive).unwrap().reader().unwrap(),
            ask(URL, T0),
        )
        .unwrap_err()
    };
    let none = failure(&w);
    assert_eq!(none.code(), "not_found");
    assert_eq!(
        none.message,
        format!("no recorded session says that {URL} is its page")
    );
    states(&mut w, "a");
    for text in [
        URL.to_owned(),
        format!("{URL}/"),
        format!("{URL}?from=commit#top"),
        // A cloud session's environment spells the page's ID this way.
        "https://claude.ai/code/cse_0synthetic".to_owned(),
    ] {
        assert_eq!(
            fields_of(&w, &text, &["id"]),
            [json!(["claude-code:a"])],
            "{text}"
        );
    }
    assert_eq!(
        fields_of(&w, &format!("tool_calls where {URL}"), &["id"]),
        [json!(["tool:claude-code:a#x"])]
    );
    // An agent's transcript repeats the page of the session that started it.
    w.write_session(
        Session::new(sid("agent"), SessionKind::Subagent),
        shell_calls("agent", &["z"]),
    );
    states(&mut w, "agent");
    assert_eq!(fields_of(&w, URL, &["id"]), [json!(["claude-code:a"])]);
    // A resumed copy can state the same page.
    states(&mut w, "b");
    assert_eq!(failure(&w).code(), "ambiguous");
}
