use super::*;
use crate::fixture::writer::{WriterArchive, bash, message, prose};
use polylogue_model::Json;
use polylogue_model::{Block, Role, Timestamp};
use serde_json::json;

const MINUTE: i64 = 60_000;
fn m(id: &str, at: Option<i64>, author: &str, kind: &str, end: bool) -> Message {
    Message {
        id: id.into(),
        at,
        author: author.into(),
        prompt: (author == "human").then(|| "prose".into()),
        stop: end.then(|| "end_turn".into()),
        last_block: Some(kind.into()),
        open_call: kind == "tool_call",
    }
}
fn party(parties: &[PartyTime], name: &str) -> i64 {
    parties
        .iter()
        .filter(|l| l.party.as_str() == name)
        .map(|l| l.ms)
        .sum()
}

#[test]
fn span_and_parties_match_a_hand_computed_session() {
    // Morrow #2's 18 own message times, including harness tool results.
    let seconds = [
        0, 390, 780, 1170, 1590, 1814, 2038, 2262, 2485, 2709, 2933, 3157, 3381, 3605, 3828, 4052,
        4276, 4500,
    ];
    let messages: Vec<_> = seconds
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let author = if [0, 12, 16].contains(&i) {
                "human"
            } else if [2, 4, 6, 8, 10, 14].contains(&i) {
                "harness"
            } else {
                "model"
            };
            let kind = if author == "harness" {
                "tool_result"
            } else if [1, 3, 5, 7, 9, 13].contains(&i) {
                "tool_call"
            } else {
                "text"
            };
            m(
                &format!("m{i}"),
                Some(s * 1000),
                author,
                kind,
                [11, 15, 17].contains(&i),
            )
        })
        .collect();
    let mut tools = vec![];
    for (start, end, n, key) in [
        (390, 780, 2, "file_read"),
        (1170, 1590, 1, "subagent"),
        (1814, 2038, 2, "file_edit"),
        (2262, 2485, 1, "cargo test"),
        (2709, 2933, 2, "edit and test"),
        (3605, 3828, 5, "recorded calls"),
    ] {
        for _ in 0..n {
            tools.push(Tool {
                message_index: messages
                    .iter()
                    .position(|m| m.at == Some(start * 1000))
                    .unwrap(),
                key: key.into(),
                start: Some(start * 1000),
                end: Some(end * 1000),
                paired: true,
                failed: start == 2262,
            });
        }
    }
    let (span, parties) = calculate(&messages, &tools, CLUSTER_GAP_MS);
    assert_eq!(span.wall_ms, Some(75 * MINUTE));
    assert_eq!(span.clustered_ms, Some(62 * MINUTE));
    assert_eq!(span.tool_sum_ms, Some(3_434_000));
    assert_eq!(span.tool_union_ms, Some(1_704_000));
    assert_eq!(span.tool_overlap_ms, Some(1_730_000));
    assert_eq!(
        (
            party(&parties, "tool"),
            party(&parties, "model"),
            party(&parties, "human"),
            party(&parties, "unattributed")
        ),
        (1_704_000, 2_348_000, 448_000, 0)
    );
    assert_eq!(
        parties.iter().map(|l| l.ms).sum::<i64>(),
        span.wall_ms.unwrap()
    );
    assert_eq!(
        (
            <crate::summary::span::SessionSpan as crate::summary::ordered::OrderedSummary>::VERSION,
            serde_json::to_value(&span).unwrap()
        ),
        (
            // A change to the stored span moves the fold's version with it
            // (versions restarted at 1 with the stored layout; 2 counts code
            // cells by the commands each ran, 3 keeps a background call's
            // end unsettled, 4 both, 5 refreshes copied call timing,
            // 6 stores intervals and edit successors, 7 restores intervals
            // that earlier folds lost or left behind).
            7,
            serde_json::json!({
                "first_at":0,"last_at":4500000,"time_source":"messages","wall_ms":4500000,"clustered_ms":3720000,"tool_sum_ms":3434000,"tool_union_ms":1704000,"tool_overlap_ms":1730000,
                "tool_untimed":0,"tool_no_result":0,"tool_same_timestamp":0,"tool_reversed":0,"timed_messages":18,"untimed_messages":0,"unordered_gaps":0,"first_failure_at":2262000,"prompts_to_failure":1,"prompted":true,"ends_with":"model_text","ends_with_message":"m17","last_stop_reason":"end_turn"
            })
        )
    );
    assert_eq!(span.first_failure_at, Some(2_262_000));
    assert_eq!(span.prompts_to_failure, 1);
    assert_eq!(span.ends_with, "model_text");
    assert_eq!(span.last_stop_reason.as_deref(), Some("end_turn"));
    let alternate = calculate(&messages, &tools, 600_000).0;
    assert_eq!(alternate.clustered_ms, Some(75 * MINUTE));
}

#[test]
fn clustering_sensitivity_matches_the_morrow_shaped_sample() {
    let messages: Vec<_> = [0, 2, 4, 12, 15, 27, 29]
        .iter()
        .map(|n| m(&format!("{n}"), Some(n * MINUTE), "model", "text", false))
        .collect();
    let tool = Tool {
        message_index: 0,
        key: "cargo test".into(),
        start: Some(15 * MINUTE),
        end: Some(27 * MINUTE),
        paired: true,
        failed: false,
    };
    for (gap, without, with) in [(5, 9, 21), (10, 17, 29)] {
        assert_eq!(
            calculate(&messages, &[], gap * MINUTE).0.clustered_ms,
            Some(without * MINUTE)
        );
        assert_eq!(
            calculate(&messages, std::slice::from_ref(&tool), gap * MINUTE)
                .0
                .clustered_ms,
            Some(with * MINUTE)
        );
    }
}

#[test]
fn tool_intervals_extend_clusters_and_share_overlap() {
    let messages = vec![
        m("a", Some(0), "model", "tool_call", false),
        m("b", Some(15 * MINUTE), "harness", "tool_result", false),
    ];
    let tools = vec![
        Tool {
            message_index: 0,
            key: "a".into(),
            start: Some(0),
            end: Some(10 * MINUTE),
            paired: true,
            failed: false,
        },
        Tool {
            message_index: 0,
            key: "b".into(),
            start: Some(5 * MINUTE),
            end: Some(15 * MINUTE),
            paired: true,
            failed: false,
        },
    ];
    let (span, parties) = calculate(&messages, &tools, CLUSTER_GAP_MS);
    assert_eq!(
        (span.tool_sum_ms, span.tool_union_ms, span.tool_overlap_ms),
        (Some(20 * MINUTE), Some(15 * MINUTE), Some(5 * MINUTE))
    );
    assert_eq!(span.clustered_ms, Some(15 * MINUTE));
    let tool: Vec<_> = parties.iter().filter(|l| l.party == Party::Tool).collect();
    assert_eq!((tool[0].ms, tool[1].ms), (450_000, 450_000));
    assert_eq!(party(&parties, "human"), 0);
}

#[test]
fn active_runs_merge_nested_adjacent_and_bridged_intervals() {
    let mut runs = vec![
        (9, 12),
        (1, 6),
        (2, 4),
        (5, 9),
        (12, 12),
        (15, 13),
        (13, 14),
    ];
    coalesce(&mut runs);
    assert_eq!(runs, [(1, 12), (13, 14)]);
    runs.push((8, 13));
    coalesce(&mut runs);
    assert_eq!(runs, [(1, 14)]);
}

#[test]
fn tied_boundaries_split_remainders_in_call_order_and_clip_waits() {
    // At 3 both tools end and two begin. The odd millisecond goes
    // to the first call in each pair, independent of boundary order.
    let tools = [
        (-1, 3, "z".into()),
        (0, 3, "a".into()),
        (3, 6, "a".into()),
        (3, 6, "b".into()),
        (6, 6, "ignored".into()),
    ];
    let waiting = [
        (2, 6, Party::Human),
        (6, 9, Party::Human),
        (7, 8, Party::Human),
        (9, 15, Party::Model),
    ];
    let rows = split(0, 10, &tools, &waiting);
    assert_eq!(party(&rows, "human"), 2);
    assert_eq!(party(&rows, "unattributed"), 1);
    assert_eq!(party(&rows, "model"), 1);
    let per_tool: Vec<_> = rows
        .iter()
        .filter(|row| row.party == Party::Tool)
        .map(|row| (row.key.as_str(), row.ms))
        .collect();
    assert_eq!(per_tool, [("a", 3), ("b", 1), ("z", 2)]);
    assert!(split(7, 7, &tools, &waiting).iter().all(|row| row.ms == 0));
}

#[test]
fn party_times_sum_to_wall_for_overlapping_intervals() {
    for start in 0..8 {
        for end in start..9 {
            for offset in 0..8 {
                let tools = vec![
                    (start, end, "first".into()),
                    (offset, offset + 5, "second".into()),
                ];
                let parties = split(
                    0,
                    12,
                    &tools,
                    &[(0, 6, Party::Model), (4, 12, Party::Human)],
                );
                assert_eq!(parties.iter().map(|l| l.ms).sum::<i64>(), 12);
                assert!(parties.iter().all(|l| l.ms >= 0));
                assert_eq!(
                    party(&parties, "tool"),
                    union_ms(tools.iter().map(|(a, b, _)| (*a, *b)).collect())
                );
            }
        }
    }
}

#[test]
fn invalid_tool_times_and_missing_message_clocks_stay_unknown() {
    let messages = vec![m("last", None, "model", "text", true)];
    let tools = vec![
        Tool {
            message_index: 0,
            key: "none".into(),
            start: Some(0),
            end: None,
            paired: false,
            failed: false,
        },
        Tool {
            message_index: 0,
            key: "missing".into(),
            start: None,
            end: Some(1),
            paired: true,
            failed: false,
        },
        Tool {
            message_index: 0,
            key: "equal".into(),
            start: Some(0),
            end: Some(0),
            paired: true,
            failed: false,
        },
        Tool {
            message_index: 0,
            key: "reversed".into(),
            start: Some(2),
            end: Some(1),
            paired: true,
            failed: false,
        },
    ];
    let (span, parties) = calculate(&messages, &tools, CLUSTER_GAP_MS);
    assert_eq!(
        (
            span.tool_untimed,
            span.tool_no_result,
            span.tool_same_timestamp,
            span.tool_reversed
        ),
        (4, 1, 1, 1)
    );
    assert_eq!(span.tool_sum_ms, None);
    assert_eq!(span.clustered_ms, None);
    assert_eq!(span.wall_ms, None);
    assert_eq!(span.ends_with, "unknown");
    assert!(parties.is_empty());
}

#[test]
fn writer_pairs_tools_and_behind_reads_equal_the_next_derivation() {
    let mut f = WriterArchive::new();
    let mut messages = prose("clock", 1, 0, "Please run a test");
    let mut calls = bash("clock", 1, MINUTE, "cargo test", true, "ok");
    calls[1].at = Timestamp::from_unix_ms(13 * MINUTE);
    messages.extend(calls);
    let mut reply = message(
        "done",
        "clock",
        Role::Assistant,
        14 * MINUTE,
        vec![Block::Text {
            text: "Done".into(),
        }],
    );
    reply.stop_reason = Some("end_turn".into());
    messages.push(reply);
    f.write("clock", messages);
    let pool = crate::ReadPool::open(&f.archive).unwrap();
    let reader = pool.reader().unwrap();
    let row = &times(&reader, &Selection::default()).unwrap()[0];
    assert_eq!(row.span.as_ref().unwrap().tool_sum_ms, Some(12 * MINUTE));
    assert_eq!(row.span.as_ref().unwrap().clustered_ms, Some(14 * MINUTE));
    assert_eq!(party(&row.parties, "human"), 0);
    drop(reader);
    drop(pool);
    // The summary worker runs after every commit; it is held at its first
    // step so the session stays behind while it is read.
    let pause = f.writer.sender().pause_summary_for_test();
    f.write_underived("clock", prose("clock", 2, 15 * MINUTE, "Thanks"));
    pause.wait().unwrap();
    let pool = crate::ReadPool::open(&f.archive).unwrap();
    let reader = pool.reader().unwrap();
    let computed = times(&reader, &Selection::default())
        .unwrap()
        .pop()
        .unwrap();
    assert!(computed.computed_at_read);
    drop(reader);
    drop(pool);
    pause.release();
    f.writer.summarize().unwrap();
    let pool = crate::ReadPool::open(&f.archive).unwrap();
    let reader = pool.reader().unwrap();
    let stored = times(&reader, &Selection::default())
        .unwrap()
        .pop()
        .unwrap();
    assert!(!stored.computed_at_read);
    assert_eq!(computed.span, stored.span);
    assert_eq!(computed.parties, stored.parties);
}

#[test]
fn annotations_settings_and_read_clocks_do_not_change_stored_time_products() {
    let mut f = WriterArchive::new();
    let h = message(
        "h",
        "independent",
        Role::User,
        0,
        vec![Block::Text { text: "a".into() }],
    );
    let a = message(
        "m",
        "independent",
        Role::Assistant,
        60000,
        vec![Block::Text { text: "b".into() }],
    );
    f.write("independent", vec![h, a]);
    let s = f.session_pk("claude-code:independent");
    let before = {
        let pool = f.reads().unwrap();
        let r = pool.reader().unwrap();
        compute(r.conn().unwrap(), s, CLUSTER_GAP_MS).unwrap()
    };
    f.note("tag", Some("new"), None, "session:claude-code:independent");
    for (key, value) in [
        ("browser.actions", "on"),
        ("reading.alternates", r#"["summary"]"#),
    ] {
        f.user(polylogue_model::user::UserWrite::SetSetting {
            key: key.into(),
            value: value.into(),
            machine: None,
        })
        .unwrap();
    }
    let after = {
        let pool = f.reads().unwrap();
        let r = pool.reader().unwrap();
        compute(r.conn().unwrap(), s, CLUSTER_GAP_MS).unwrap()
    };
    assert_eq!(before, after);
}

#[test]
fn last_recorded_item_and_stop_reason_do_not_claim_task_outcomes() {
    for (author, kind, stop, expected) in [
        ("human", "text", false, "human_prompt"),
        ("model", "text", true, "model_text"),
        ("harness", "tool_result", false, "tool_result"),
        ("model", "tool_call", false, "tool_call_open"),
        ("harness", "text", false, "harness"),
    ] {
        let message = m("last", Some(0), author, kind, stop);
        let (span, _) = calculate(&[message], &[], CLUSTER_GAP_MS);
        assert_eq!(span.ends_with, expected);
        assert_eq!(
            span.last_stop_reason.as_deref(),
            stop.then_some("end_turn"),
            "{expected}"
        );
    }
    let mut command = m("command", Some(0), "human", "text", false);
    command.prompt = Some("command".into());
    assert_eq!(command.ends_with(), "human_command");
}

#[test]
fn waiting_human_is_unknown_without_a_provider_turn_end() {
    let prompt = |id, at| m(id, Some(at), "human", "text", false);
    let answer = |id, at, end| m(id, Some(at), "model", "text", end);
    // A provider that marks turn ends: the human party is measured.
    let (_, parties) = calculate(
        &[
            prompt("p1", 0),
            answer("a1", MINUTE, true),
            prompt("p2", 3 * MINUTE),
        ],
        &[],
        CLUSTER_GAP_MS,
    );
    assert_eq!(party(&parties, "human"), 2 * MINUTE);
    // One that reports none: the same gap is unattributed and the human
    // party has no value, rather than 0.
    let (_, parties) = calculate(
        &[
            prompt("p1", 0),
            answer("a1", MINUTE, false),
            prompt("p2", 3 * MINUTE),
        ],
        &[],
        CLUSTER_GAP_MS,
    );
    assert!(
        parties.iter().all(|l| l.party != Party::Human),
        "{parties:?}"
    );
    assert_eq!(party(&parties, "unattributed"), 2 * MINUTE);
    assert_eq!(party(&parties, "model"), MINUTE);
}

/// The stored span and parties of the session, and the full calculation over
/// its rows.
fn stored_and_computed(conn: &rusqlite::Connection, session: &str) -> (Json, Json) {
    let pk: i64 = conn
        .query_row(
            "SELECT pk FROM session WHERE id = ?1",
            [format!("claude-code:{session}")],
            |r| r.get(0),
        )
        .unwrap();
    let parties: Vec<PartyTime> = conn
        .prepare(
            "SELECT party,key,ms FROM session_party_time WHERE session_pk=?1 ORDER BY party,key",
        )
        .unwrap()
        .query_map([pk], |r| {
            Ok(PartyTime {
                party: r.name(0)?,
                key: r.get(1)?,
                ms: r.get(2)?,
            })
        })
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    let stored = json!([stored(conn, pk).unwrap(), parties]);
    let (span, parties) = compute(conn, pk, CLUSTER_GAP_MS).unwrap();
    (stored, json!([Some(span), parties]))
}

fn index(w: &WriterArchive) -> rusqlite::Connection {
    rusqlite::Connection::open(w.archive.index_db()).unwrap()
}

#[test]
fn a_failed_compound_shell_call_keeps_its_whole_duration() {
    let mut archive = WriterArchive::new();
    let command = "cargo build && cargo test";
    let mut compound = bash("s", 1, 1_000, command, false, "build failed");
    compound[1].at = Timestamp::from_unix_ms(5_000);
    archive.write("s", compound);
    let mut standalone = bash("s", 2, 6_000, "cargo test --lib", true, "ok");
    standalone[1].at = Timestamp::from_unix_ms(8_000);
    archive.write("s", standalone);

    let (stored, computed) = stored_and_computed(&index(&archive), "s");
    assert_eq!(stored, computed);
    let tool_times: Vec<_> = stored[1]
        .as_array()
        .unwrap()
        .iter()
        .filter(|row| row["party"] == "tool")
        .cloned()
        .collect();
    assert_eq!(
        tool_times,
        [
            json!({"party": "tool", "key": command, "ms": 4_000}),
            json!({"party": "tool", "key": "cargo test", "ms": 2_000}),
        ]
    );
}

fn answer(n: u32, at: i64) -> polylogue_model::Message {
    let mut answer = message(
        &format!("a{n}"),
        "s",
        Role::Assistant,
        at,
        vec![Block::Text {
            text: "an answer".into(),
        }],
    );
    answer.stop_reason = Some("end_turn".into());
    answer
}

#[test]
fn span_after_append_equals_full_recompute() {
    use crate::fixture::writer::sid;
    use polylogue_model::{
        BackgroundUpdate, Event, Output, Session, SessionKind, TimeQuality, ToolAction, ToolOutcome,
    };
    let mut w = WriterArchive::new();
    let mut seen = Vec::new();
    let mut check = |w: &WriterArchive, stage: &str| {
        let (stored, computed) = stored_and_computed(&index(w), "s");
        assert_eq!(stored, computed, "{stage}");
        seen.push(stored);
    };
    let late = |mut message: polylogue_model::Message, at: i64| {
        message.at = Timestamp::from_unix_ms(at);
        vec![message]
    };
    w.write("s", prose("s", 1, 1_000, "please look"));
    check(&w, "first prompt");
    w.write("s", vec![answer(1, 2_000)]);
    check(&w, "answer");
    let mut first = bash("s", 1, 3_000, "cargo build", true, "built");
    let result = first.pop().unwrap();
    w.write("s", first);
    check(&w, "call without its result");
    w.write("s", late(result, 4_000));
    check(&w, "late result");
    // Two calls in separate appends, each answered later: the first call's
    // interval crosses the second call's message.
    let mut second = bash("s", 2, 5_000, "cargo test", true, "ok");
    let second_result = second.pop().unwrap();
    let mut third = bash("s", 3, 5_500, "cargo clippy", true, "ok");
    let third_result = third.pop().unwrap();
    w.write("s", second);
    check(&w, "second call");
    w.write("s", third);
    check(&w, "third call while the second runs");
    w.write("s", late(second_result, 6_000));
    check(&w, "second result");
    w.write("s", late(third_result, 6_500));
    check(&w, "third result");
    w.write("s", bash("s", 4, 7_000, "cargo test", false, "exit 101"));
    check(&w, "a failed call");
    w.write("s", prose("s", 2, 7_500, "and now"));
    check(&w, "a plain append");
    // A call left waiting once a model message follows it, answered later.
    let mut fifth = bash("s", 5, 7_600, "cargo bench", true, "done");
    let fifth_result = fifth.pop().unwrap();
    w.write("s", fifth);
    check(&w, "a call waiting for its result");
    w.write("s", vec![answer(3, 7_700)]);
    check(&w, "a model message after the waiting call");
    w.write("s", late(fifth_result, 7_800));
    check(&w, "the waiting call's late result");
    // A code call, then the session's first command a script ran: code
    // calls stop counting as actions.
    let code = |n: u32, at: i64, run_by_script: bool, action: ToolAction| {
        message(
            &format!("k{n}"),
            "s",
            Role::Assistant,
            at,
            vec![Block::ToolCall {
                written_text: None,
                run_by_script,
                call_id: Some(format!("k{n}")),
                tool: Some("python".into()),
                action,
                input: Json::Null,
                command: Some("run".into()),
                path: None,
            }],
        )
    };
    let output = message(
        "k1-output",
        "s",
        Role::User,
        7_850,
        vec![Block::ToolResult {
            reported_duration_ms: None,
            call_id: Some("k1".into()),
            outcome: ToolOutcome::Ok,
            output: Some("ran".into()),
            data: None,
            attachments: vec![],
            output_file: None,
        }],
    );
    w.write(
        "s",
        vec![
            code(1, 7_820, false, ToolAction::Code),
            output,
            answer(4, 7_870),
        ],
    );
    check(&w, "a code call");
    w.write("s", vec![code(2, 7_900, true, ToolAction::Shell)]);
    check(&w, "a command a script ran");
    // A message timed before the latest one arrives after it, between two
    // later ones in one append: no message before it may settle, since the
    // gap after it reaches back before them.
    let mut notes = vec![answer(5, 7_960)];
    notes.extend(prose("s", 3, 2_500, "an earlier note"));
    notes.push(answer(6, 8_100));
    w.write("s", notes);
    check(&w, "a message out of time order");
    w.write("s", vec![answer(2, 8_000)]);
    check(&w, "append after the out-of-order message");
    // The failed call's outcome is reported again outside its messages.
    let start = w.next_byte("input-s");
    w.write_output(
        "input-s",
        "claude-code",
        "/p/s",
        Output {
            sessions: vec![Session::new(sid("s"), SessionKind::Main)],
            background: vec![BackgroundUpdate {
                turn_id: None,
                result_at: None,
                result_at_evidence: Default::default(),
                reported_duration_ms: None,
                session: sid("s"),
                task_id: "task".into(),
                call_id: Some("t4".into()),
                outcome: ToolOutcome::Ok,
                output_file: None,
                of_item: false,
            }],
            ..Output::default()
        },
        1,
    );
    assert_eq!(w.next_byte("input-s"), start + 2);
    w.writer.summarize().unwrap();
    check(&w, "an outcome reported outside the call's messages");
    // A rewrite: a snapshot states the first answer again, later.
    w.write_snapshot("s", vec![answer(1, 2_200)]);
    check(&w, "rewrite");
    w.write_from(
        "input-copy",
        Session::new(sid("s"), SessionKind::Main),
        prose("s", 9, 1_500, "a prompt only the copy has"),
    );
    check(&w, "new input");
    // A call left waiting at the end, then a compaction and a marker naming
    // it: every earlier message leaves the path in the derive step, while
    // the writer changed only messages after the settled one.
    w.write("s", {
        let mut call = bash("s", 6, 9_500, "cargo doc", true, "built");
        call.pop();
        call
    });
    check(&w, "a call left waiting at the end");
    let event = |kind: &str, after: Option<&str>| Event {
        session: Some(sid("s")),
        kind: kind.into(),
        at: None,
        at_quality: TimeQuality::Unknown,
        at_precision: None,
        at_until: None,
        after: after.map(|id| polylogue_model::MessageId::parse(id).unwrap()),
        range: None,
        data: if kind == "compaction" {
            serde_json::to_value(polylogue_model::CompactionBoundary::default()).unwrap()
        } else {
            Json::Null
        },
    };
    w.write_output(
        "input-s",
        "claude-code",
        "/p/s",
        Output {
            sessions: vec![Session::new(sid("s"), SessionKind::Main)],
            events: vec![
                event("compaction", None),
                event("active_leaf", Some("claude-code:s-c6")),
            ]
            .into_iter()
            .map(Into::into)
            .collect(),
            ..Output::default()
        },
        2,
    );
    w.writer.summarize().unwrap();
    check(&w, "compaction and new marker");
    seen.dedup();
    assert_eq!(seen.len(), 22, "every stage changes the span");
}

#[test]
fn a_stored_prefix_changes_shape_only_with_a_new_rule_version() {
    // A stored prefix is read back by the version that wrote it; a prefix of
    // another shape would not decode. Bumping the span fold's version folds
    // every session from its start, so a change here needs a new version.
    let prefix = Prefix {
        end: Some(((b"1order".to_vec(), "m".into()), 3)),
        first: Some(4),
        last: Some(5),
        timed: 6,
        untimed: 7,
        unordered_gaps: 8,
        previous: Some((Some(9), Party::Model)),
        tools: 10,
        intervals: 11,
        tool_untimed: 12,
        tool_no_result: 13,
        tool_same_timestamp: 14,
        tool_reversed: 15,
        tool_sum_ms: 16,
        tool_union_ms: 17,
        clustered_ms: 18,
        prompts: 19,
        failure: Some((20, 21)),
        stop_reported: true,
        last_model_stop: Some(Some("end_turn".into())),
        ends: Some(("model_text".into(), "m".into())),
        parties: vec![PartyTime {
            party: Party::Tool,
            key: "bash".into(),
            ms: 22,
        }],
        active: vec![(23, 24)],
    };
    assert_eq!(
        (
            <crate::summary::span::SessionSpan as crate::summary::ordered::OrderedSummary>::VERSION,
            serde_json::to_value(&prefix).unwrap()
        ),
        (
            7,
            json!({
                "end":[[[49,111,114,100,101,114],"m"],3],"first":4,"last":5,"timed":6,"untimed":7,
                "unordered_gaps":8,"previous":[9,"model"],"tools":10,"intervals":11,"tool_untimed":12,
                "tool_no_result":13,"tool_same_timestamp":14,"tool_reversed":15,"tool_sum_ms":16,
                "tool_union_ms":17,"clustered_ms":18,"prompts":19,"failure":[20,21],"stop_reported":true,
                "last_model_stop":"end_turn","ends":["model_text","m"],
                "parties":[{"party":"tool","key":"bash","ms":22}],"active":[[23,24]]
            })
        )
    );
}

#[test]
fn compound_shell_calls_are_keyed_by_their_stages_command_names() {
    let key = |command: &str| {
        tool_time_key(
            Some("shell"),
            Some("Bash"),
            Some(&command.to_owned().into()),
            polylogue_model::command::normalize(command).as_deref(),
        )
    };
    // Two calls that differ only in their arguments share a key.
    assert_eq!(
        key("cd /work/a && cargo test -p store --lib"),
        key("cd /work/b && cargo test -p model")
    );
    assert_eq!(key("cd /work/a && cargo test -p store"), "cd && cargo test");
    // A single stage keeps its normalized command.
    assert_eq!(key("cargo test --lib"), "cargo test");
    // Timing follows the outer pipeline. The check inside a runner
    // remains visible to check attribution without gaining an interval.
    assert_eq!(
        key("cd /work && nix develop -c cargo test"),
        "cd && nix develop"
    );
    assert_eq!(key("bash -c 'cargo test && git status'"), "bash");
    // Two thousand distinct pipelines over a few programs give a few keys.
    let keys: std::collections::BTreeSet<String> = (0..2_000)
        .map(|n| {
            key(&format!(
                "cd /work/{n} && git add file{n}.rs && git commit -m 'change {n}' && {}",
                ["cargo test", "cargo build --release", "rg pattern{n}"][n % 3]
            ))
        })
        .collect();
    assert_eq!(
        keys.into_iter().collect::<Vec<_>>(),
        [
            "cd && git add && git commit && cargo build",
            "cd && git add && git commit && cargo test",
            "cd && git add && git commit && rg",
        ]
    );
}

#[test]
fn command_times_keep_a_compound_call_whole_and_an_unfinished_call_apart() {
    let mut archive = WriterArchive::new();
    // The build fails before the test stage: one interval, never split.
    let mut compound = bash("s", 1, 1_000, "cargo build && cargo test", false, "failed");
    compound[1].at = Timestamp::from_unix_ms(5_000);
    archive.write("s", compound);
    for (n, at, end) in [(2, 6_000, 8_000), (3, 9_000, 15_000)] {
        let mut run = bash("s", n, at, "cargo test --lib", true, "ok");
        run[1].at = Timestamp::from_unix_ms(end);
        archive.write("s", run);
    }
    // Started, never answered: unfinished, not a duration.
    let mut open = bash("s", 4, 16_000, "cargo test -p store", true, "ok");
    open.truncate(1);
    archive.write("s", open);

    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let ids: Vec<String> = times(&reader, &Selection::default())
        .unwrap()
        .into_iter()
        .map(|t| t.session)
        .collect();
    let commands = command_times(&reader, &ids, None).unwrap();
    assert_eq!(
        serde_json::to_value(&commands).unwrap(),
        json!([
            {"key": "cargo test","command_class":"check", "timed": 2, "total_ms": 8_000, "longest_ms": 6_000,
             "no_result": 1, "untimed": 0},
            {"key": "cargo build && cargo test","command_class":null, "timed": 1, "total_ms": 4_000,
             "longest_ms": 4_000, "no_result": 0, "untimed": 0},
        ])
    );
    // The latest two calls are the unfinished one and the last that ended.
    assert_eq!(
        serde_json::to_value(command_times(&reader, &ids, Some(2)).unwrap()).unwrap(),
        json!([
            {"key": "cargo test","command_class":"check", "timed": 1, "total_ms": 6_000, "longest_ms": 6_000,
             "no_result": 1, "untimed": 0},
        ])
    );
    // The same calls are what the session's tool time attributes.
    let span = times(&reader, &Selection::default())
        .unwrap()
        .remove(0)
        .span
        .unwrap();
    assert_eq!(span.tool_sum_ms, Some(12_000));
    assert_eq!(span.tool_no_result, 1);
}

#[test]
fn a_background_call_ends_at_its_recorded_outcome() {
    use crate::fixture::writer::sid;
    use polylogue_model::{BackgroundUpdate, Output, Session, SessionKind, ToolOutcome};
    let mut w = WriterArchive::new();
    // The launch reply comes at once; the work finishes later.
    let mut launch = bash("s", 1, 1_000, "cargo test", true, "started in background");
    launch[1].at = Timestamp::from_unix_ms(1_500);
    w.write("s", launch);
    for (n, at) in [(1, 2_000), (2, 3_000), (3, 4_000)] {
        w.write("s", vec![answer(n, at)]);
    }
    let (stored, computed) = stored_and_computed(&index(&w), "s");
    assert_eq!(stored, computed);
    assert_eq!(stored[0]["tool_sum_ms"], 500);
    w.write_output(
        "input-s",
        "claude-code",
        "/p/s",
        Output {
            sessions: vec![Session::new(sid("s"), SessionKind::Main)],
            background: vec![BackgroundUpdate {
                turn_id: None,
                result_at: Timestamp::from_unix_ms(3_500),
                result_at_evidence: Default::default(),
                reported_duration_ms: None,
                session: sid("s"),
                task_id: "task".into(),
                call_id: Some("t1".into()),
                outcome: ToolOutcome::Ok,
                output_file: None,
                of_item: false,
            }],
            ..Output::default()
        },
        1,
    );
    w.writer.summarize().unwrap();
    // The stored fold equals a whole recomputation: no message the call's
    // interval crosses was kept settled at the launch reply's end.
    let (stored, computed) = stored_and_computed(&index(&w), "s");
    assert_eq!(stored, computed);
    assert_eq!(stored[0]["tool_sum_ms"], 2_500);
    w.write("s", vec![answer(4, 5_000)]);
    let (stored, computed) = stored_and_computed(&index(&w), "s");
    assert_eq!(stored, computed);
    assert_eq!(stored[0]["tool_sum_ms"], 2_500);
}

#[test]
fn command_class_overrides_are_read_with_observed_durations() {
    let mut archive = WriterArchive::new();
    for (n, key) in [(1, "cargo test"), (2, "mystery")] {
        let mut run = bash("s", n, i64::from(n) * 10000, key, true, "ok");
        run[1].at = Timestamp::from_unix_ms(i64::from(n) * 10000 + 750);
        archive.write("s", run);
    }
    archive.setting("command.classes", r#"{"cargo test":"review"}"#);
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let commands = command_times(&reader, &["claude-code:s".into()], None).unwrap();
    assert_eq!(commands.len(), 2);
    assert_eq!(commands[0].command_class.as_deref(), Some("review"));
    assert_eq!(commands[1].command_class, None);
    assert!(commands.iter().all(|c| c.timed == 1 && c.total_ms == 750));
}

#[test]
fn intervals_use_completed_turns_and_never_fill_missing_item_endpoints() {
    use crate::fixture::writer::{event, sid};
    use polylogue_model::{Session, SessionKind};
    let mut archive = WriterArchive::new();
    let mut messages = prose("s", 1, 1000, "begin");
    messages.extend(bash("s", 1, 2000, "cargo test", true, "ok"));
    messages.push(message(
        "a",
        "s",
        Role::Assistant,
        4000,
        vec![Block::Text {
            text: "done".into(),
        }],
    ));
    messages.extend(prose("s", 2, 9000, "again"));
    let mut done = event(
        "claude-code:s",
        "task_complete",
        5800,
        Some("claude-code:s-a"),
    );
    done.data = json!({"completed_at":5,"turn_id":"turn"});
    let mut clock = event("claude-code:s", "item_time", 3700, None);
    clock.data = json!({"item_id":"t1","started_at_ms":2200,"completed_at_ms":3600});
    archive.write_sessions_with_events([(
        Session::new(sid("s"), SessionKind::Main),
        messages,
        vec![done, clock],
    )]);
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let facts = session_intervals(&reader, "claude-code:s").unwrap();
    let call = facts.iter().find(|f| f.party == Party::Tool).unwrap();
    assert_eq!(call.duration_ms(), Some(1400));
    let wait = facts.iter().find(|f| f.party == Party::Human).unwrap();
    assert_eq!(wait.duration_ms(), Some(4000));
    let time = times(&reader, &Selection::default()).unwrap().remove(0);
    assert_eq!(party(&time.parties, "human"), 4000);
    assert_eq!(time.parties.iter().map(|p| p.ms).sum::<i64>(), 8000);
}

#[test]
fn intervals_retain_the_first_check_after_the_edit_across_appends() {
    use crate::fixture::writer::call;
    let mut archive = WriterArchive::new();
    let mut edit = call("s", 1, 1000, "Edit", None, Json::Null, Ok("ok"));
    let Block::ToolCall { action, .. } = &mut edit[0].blocks[0] else {
        unreachable!()
    };
    *action = polylogue_model::ToolAction::FileEdit;
    archive.write("s", edit);
    archive.write("s", bash("s", 2, 2000, "cargo build", true, "ok"));
    archive.write("s", bash("s", 3, 3000, "cargo test", true, "ok"));
    archive.write("s", bash("s", 4, 4000, "cargo check", true, "ok"));
    archive.writer.summarize().unwrap();
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let stored = session_intervals(&reader, "claude-code:s").unwrap();
    let edit = stored
        .iter()
        .find(|f| f.call.as_deref() == Some("t1"))
        .unwrap();
    assert_eq!(edit.next_check.as_deref(), Some("claude-code:s-c3#0"));
    let conn = reader.conn().unwrap();
    let pk = conn
        .query_row("SELECT pk FROM session WHERE id='claude-code:s'", [], |r| {
            r.get(0)
        })
        .unwrap();
    assert_eq!(stored, read_rows(conn, pk).unwrap().facts);
}

#[test]
fn intervals_distinguish_launch_reply_poll_and_terminal_outcome() {
    use crate::fixture::writer::call;
    use polylogue_model::{ToolOutcome, UnknownReason};
    let mut archive = WriterArchive::new();
    let mut launch = bash("s", 1, 1000, "cargo test", true, "started");
    let Block::ToolResult { outcome, .. } = &mut launch[1].blocks[0] else {
        unreachable!()
    };
    *outcome = ToolOutcome::Unknown {
        reason: UnknownReason::RunningInBackground,
    };
    archive.write("s", launch);
    archive.write(
        "s",
        call(
            "s",
            2,
            2000,
            "write_stdin",
            None,
            json!({"session_id":1,"chars":""}),
            Ok("waiting"),
        ),
    );
    archive.writer.summarize().unwrap();
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let facts = session_intervals(&reader, "claude-code:s").unwrap();
    let launch = facts
        .iter()
        .find(|f| f.call.as_deref() == Some("t1"))
        .unwrap();
    assert_eq!(launch.coverage(), "censored");
    assert_eq!(launch.end, None);
    assert_eq!(launch.mode.as_deref(), Some("background"));
    assert!(facts.iter().any(|f| f.mode.as_deref() == Some("poll")));
}

#[test]
fn coarse_clocks_do_not_create_precise_waits_or_tool_durations() {
    let mut archive = WriterArchive::new();
    let mut messages = bash("s", 1, 0, "cargo test", true, "ok");
    messages[0].at_precision = Some(polylogue_model::Precision::Minute);
    archive.write("s", messages);
    archive.writer.summarize().unwrap();
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let facts = session_intervals(&reader, "claude-code:s").unwrap();
    assert_eq!(facts.len(), 2);
    assert!(
        facts
            .iter()
            .all(|f| f.coverage() == "coarse_clock" && f.duration_ms().is_none())
    );
    let time = times(&reader, &Selection::default()).unwrap().remove(0);
    assert_eq!(time.span.unwrap().tool_untimed, 1);
}

#[test]
fn interval_pages_compare_final_links_and_never_trust_rejected_outputs() {
    let mut w = WriterArchive::new();
    w.write(
        "s",
        (0..1025)
            .flat_map(|i| prose("s", i, 1000 + i64::from(i) * 100, "question"))
            .collect(),
    );
    w.writer.summarize().unwrap();
    w.writer.flush().unwrap();
    let pk = w.session_pk("claude-code:s");
    let db = Connection::open(w.archive.index_db()).unwrap();
    let facts = read_rows(&db, pk).unwrap().facts;
    assert_eq!(facts.len(), 1024);
    let mut saved = intervals::ReplayData::default();
    let measure = |rows, data: &mut intervals::ReplayData| {
        crate::fixture::steps(&db, |_| {
            intervals::changed_suffix(&db, pk, rows, Some(data)).unwrap()
        })
    };
    let ((first, _), full) = measure(facts.clone(), &mut saved);
    assert_eq!(first, 1024);
    let ((same, _), fast) = measure(facts.clone(), &mut saved);
    assert_eq!(same, 1024);
    assert_eq!(fast, 0);
    // A previous binary saved JSON page digests. Even when that hint
    // misses, the exact stored comparison must find the same boundary.
    let mut prior = serde_json::to_value(&saved).unwrap();
    let first_page = serde_json::to_vec(&facts[..256]).unwrap();
    prior["intervals"][0] = json!(blake3::hash(&first_page).as_bytes());
    let mut old = serde_json::from_value(prior).unwrap();
    let ((same, _), checked) = measure(facts.clone(), &mut old);
    assert_eq!(same, 1024);
    assert!(checked > 0);
    // Compare null, empty, zero and embedded separators independently.
    let edits: [fn(&mut Interval); 5] = [
        |fact| fact.mode = Some(String::new()),
        |fact| fact.call = Some("a\0b".into()),
        |fact| fact.position = Some(0),
        |fact| fact.tokens = Some(i64::MIN),
        |fact| fact.censored = !fact.censored,
    ];
    for edit in edits {
        let mut changed = facts.clone();
        edit(&mut changed[17]);
        let ((at, _), _) = measure(changed, &mut old);
        assert_eq!(at, 17);
        old.keep_verified(at);
        measure(facts.clone(), &mut old);
    }
    let mut edit = facts.clone();
    edit[900].next_check = Some("later".into());
    let ((at, suffix), partial) = measure(edit.clone(), &mut saved);
    assert_eq!(at, 900);
    assert_eq!(suffix, edit[900..]);
    assert!(partial < full / 3);
    // The failed edit is still absent. Retry can skip three complete
    // pages checked against the database, never the page containing 900.
    saved.keep_verified(at);
    let ((retry, _), steps) = measure(edit.clone(), &mut saved);
    assert_eq!(retry, 900);
    assert_eq!(steps, partial);
    saved.keep_verified(0);
    let ((retry, _), fresh) = measure(edit, &mut saved);
    assert_eq!(retry, 900);
    assert!(fresh > steps * 3);
    eprintln!("interval comparison steps {full} -> {fast}, late edit {partial}");
}

#[test]
fn replayed_intervals_skip_equal_rows_and_still_apply_links_and_edits() {
    let mut w = WriterArchive::new();
    w.write(
        "s",
        (0..128)
            .flat_map(|i| prose("s", i, 1000 + i64::from(i) * 100, "question"))
            .collect(),
    );
    w.writer.summarize().unwrap();
    w.writer.flush().unwrap();
    let pk = w.session_pk("claude-code:s");
    let conn = Connection::open(w.archive.index_db()).unwrap();
    let facts = read_rows(&conn, pk).unwrap().facts;
    assert_eq!(facts.len(), 127);
    let (_, individual) =
        crate::fixture::steps(&conn, |db| put_intervals(db, pk, 0, &facts, &[]).unwrap());
    let (_, compared) =
        crate::fixture::steps(&conn, |db| write_intervals(db, pk, 0, &facts, &[]).unwrap());
    assert!(compared * 2 < individual, "{compared} vs {individual}");
    let (first, suffix) = intervals::changed_suffix(&conn, pk, facts.clone(), None).unwrap();
    assert_eq!((first, suffix.len()), (facts.len(), 0));
    let (_, unchanged_writer) = crate::fixture::steps(&conn, |db| {
        write_intervals(db, pk, first, &suffix, &[]).unwrap()
    });
    assert!(unchanged_writer * 10 < compared);
    let mut extended = facts.clone();
    extended.push(facts.last().unwrap().clone());
    let (first, suffix) = intervals::changed_suffix(&conn, pk, extended, None).unwrap();
    assert_eq!((first, suffix.len()), (facts.len(), 1));
    let (_, append_writer) = crate::fixture::steps(&conn, |db| {
        write_intervals(db, pk, first, &suffix, &[]).unwrap()
    });
    assert!(append_writer * 10 < compared);
    eprintln!("interval writer steps {compared} -> {unchanged_writer}, one append {append_writer}");
    let mut expected = facts[..115].to_vec();
    expected[105].tokens = Some(42);
    expected[106].mode = Some("background".into());
    conn.execute(
        "DELETE FROM session_interval WHERE session_pk=? AND ordinal=103",
        [pk],
    )
    .unwrap();
    let (first, suffix) = intervals::changed_suffix(&conn, pk, expected.clone(), None).unwrap();
    assert_eq!(first, 103);
    assert_eq!(suffix, expected[103..]);
    write_intervals(&conn, pk, 5, &expected[5..], &[(7, Some("check".into()))]).unwrap();
    expected[7].next_check = Some("check".into());
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        session_intervals(&reader, "claude-code:s").unwrap(),
        expected
    );
}

fn published_clock(conn: &rusqlite::Connection, id: i64) -> intervals::Clock {
    conn.query_row(
        "SELECT e.session_order,e.id,e.kind,p.content_group,p.content_start+p.content_length,p.data_length,e.pk
         FROM event e JOIN event_parse p ON p.pk=e.statement_pk WHERE e.pk=?",
        [id], intervals::Clock::from_row,
    ).unwrap()
}

fn ordered_clocks(conn: &rusqlite::Connection) -> Vec<intervals::Clock> {
    conn.prepare(
        "SELECT e.session_order,e.id,e.kind,p.content_group,p.content_start+p.content_length,p.data_length,e.pk
         FROM event e JOIN event_parse p ON p.pk=e.statement_pk
         WHERE e.kind IN ('item_time','task_complete') ORDER BY e.session_order,e.id",
    ).unwrap().query_map([], intervals::Clock::from_row).unwrap()
        .collect::<rusqlite::Result<_>>().unwrap()
}

#[test]
fn timing_membership_tracks_an_append_then_a_replacement_after_skipping_replay() {
    use crate::fixture::writer::{event, sid};
    use polylogue_model::{Session, SessionKind};
    let mut w = WriterArchive::new();
    w.write("s", prose("s", 1, 1000, "begin"));
    let pk = w.session_pk("claude-code:s");
    let conn = w.archive.open_index_read().unwrap();
    let mut saved = intervals::ReplayData::default();
    let read = |cache: &mut intervals::ReplayData| {
        intervals::Events::read(&conn, pk, Some(cache))
            .unwrap()
            .completed
    };
    assert!(read(&mut saved).is_empty());
    let mut publish = |at| {
        w.events.push(event(
            "claude-code:s",
            "task_complete",
            at,
            Some("claude-code:s-p1"),
        ));
        w.write_from("clock", Session::new(sid("s"), SessionKind::Main), vec![]);
    };
    publish(2000);
    let id = conn
        .query_row("SELECT pk FROM event WHERE kind='task_complete'", [], |r| {
            r.get(0)
        })
        .unwrap();
    saved.resume(
        &crate::summary::Key::past_every_row(),
        vec![published_clock(&conn, id)],
    );
    assert_eq!(read(&mut saved)["claude-code:s-p1"], 2000);
    saved.resume(&crate::summary::Key::past_every_row(), Vec::new());
    publish(3000);
    // The writer can retain both statements at different positions.
    // Replace the entire suffix, including every current completion.
    saved.resume(&crate::summary::Key::start(), ordered_clocks(&conn));
    let replaced = read(&mut saved);
    assert_eq!(replaced["claude-code:s-p1"], 3000);
    assert_eq!(
        replaced,
        intervals::Events::read(&conn, pk, None).unwrap().completed
    );
}

#[test]
fn timing_replay_reuses_only_unchanged_event_ranges() {
    use crate::fixture::writer::{event, sid};
    use polylogue_model::{Session, SessionKind};
    let mut archive = WriterArchive::new();
    let mut events = Vec::new();
    for i in 1..=512 {
        let mut clock = event("claude-code:s", "item_time", 3000 + i, None);
        clock.data = json!({"item_id":format!("t{i}"),"started_at_ms":2200,"completed_at_ms":3600});
        events.push(clock);
        // Replay needs a small clock from a group holding unrelated data.
        let mut detail = event("claude-code:s", "note", 5000 + i, None);
        detail.data = json!({"body":"z".repeat(4096),"n":i});
        events.push(detail);
    }
    archive.write_sessions_with_events([(
        Session::new(sid("s"), SessionKind::Main),
        bash("s", 1, 2000, "cargo test", true, "ok"),
        events,
    )]);
    let conn = archive.archive.open_index_read().unwrap();
    let pk = conn
        .query_row("SELECT pk FROM session WHERE id='claude-code:s'", [], |r| {
            r.get(0)
        })
        .unwrap();
    let mut saved = intervals::ReplayData::default();
    let start = std::time::Instant::now();
    let (first, cold) = crate::fixture::steps(&conn, |_| {
        derive(&conn, pk, CLUSTER_GAP_MS, Some(&mut saved)).unwrap()
    });
    let initial = start.elapsed();
    assert!(first.1.iter().any(|f| f.evidence == "item_time"));
    assert!(saved.size() < 128 << 10, "retained {}", saved.size());
    // A repeat should need no compressed group, even after the reader that
    // decoded it was dropped.
    conn.remove_function("pl_group_body", 3).unwrap();
    let start = std::time::Instant::now();
    let (again, warm) = crate::fixture::steps(&conn, |_| {
        derive(&conn, pk, CLUSTER_GAP_MS, Some(&mut saved)).unwrap()
    });
    eprintln!(
        "timing replay {} bytes, cold {cold} steps {initial:?}, warm {warm} steps {:?}",
        saved.size(),
        start.elapsed()
    );
    assert_eq!(again, first);

    saved.resume(&crate::summary::Key::past_every_row(), Vec::new());
    let (indexed, steps) = crate::fixture::steps(&conn, |_| {
        derive(&conn, pk, CLUSTER_GAP_MS, Some(&mut saved)).unwrap()
    });
    eprintln!("published timing membership {steps} steps vs {warm}");
    assert_eq!(indexed, first);
    assert!(steps < warm / 5);
    // Keep the event and its ordinal, but replace its timing statement.
    let change = index(&archive);
    change
        .execute_batch(
            "UPDATE event_parse SET (content_group,content_start,content_length,data_length)=(
             SELECT content_group,content_start,content_length,data_length FROM event_parse
             WHERE kind='item_time' ORDER BY at DESC LIMIT 1)
         WHERE kind='item_time' AND at=3001",
        )
        .unwrap();
    let conn = archive.archive.open_index_read().unwrap();
    let changed = derive(&conn, pk, CLUSTER_GAP_MS, Some(&mut saved)).unwrap();
    assert_ne!(changed, first);
    assert_eq!(changed, derive(&conn, pk, CLUSTER_GAP_MS, None).unwrap());
}

#[test]
fn timing_replay_applies_late_clocks_to_published_messages_and_reads_the_new_tail() {
    use crate::fixture::writer::{event, sid};
    use polylogue_model::{Session, SessionKind};
    let mut w = WriterArchive::new();
    let mut first = event("claude-code:s", "item_time", 20000, None);
    first.data = json!({"item_id":"t1","started_at_ms":2001,"completed_at_ms":2005});
    w.events.push(first);
    w.write(
        "s",
        (1..=512)
            .flat_map(|i| bash("s", i, 1000 + i64::from(i) * 20, "cargo test", true, "ok"))
            .collect(),
    );
    let pk = w.session_pk("claude-code:s");
    let db = w.archive.open_index_read().unwrap();
    let mut saved = intervals::ReplayData::default();

    let initial = derive(&db, pk, CLUSTER_GAP_MS, Some(&mut saved)).unwrap();
    // The ordered reader can replace the full clock suffix while the
    // messages before the first clock remain intact.
    let mut messages_only = intervals::ReplayData::default();
    derive(&db, pk, CLUSTER_GAP_MS, Some(&mut messages_only)).unwrap();
    let mut late = event("claude-code:s", "item_time", 30000, None);
    late.data = json!({"item_id":"t2","started_at_ms":2100,"completed_at_ms":2222});
    w.events.push(late);
    w.write_from(
        "side",
        Session::new(sid("s"), SessionKind::Main),
        prose("s", 900, 40000, "next"),
    );
    let id = db
        .query_row("SELECT pk FROM event WHERE at=30000", [], |r| r.get(0))
        .unwrap();
    saved.resume(
        &crate::summary::Key::past_every_row(),
        vec![published_clock(&db, id)],
    );
    let start = std::time::Instant::now();
    let (actual, fast) = crate::fixture::steps(&db, |_| {
        derive(&db, pk, CLUSTER_GAP_MS, Some(&mut saved)).unwrap()
    });
    let resumed = start.elapsed();
    let start = std::time::Instant::now();
    let (expected, full) =
        crate::fixture::steps(&db, |_| derive(&db, pk, CLUSTER_GAP_MS, None).unwrap());
    let replayed = start.elapsed();
    messages_only.resume(&crate::summary::Key::start(), ordered_clocks(&db));
    let (rediscovered, steps) = crate::fixture::steps(&db, |_| {
        derive(&db, pk, CLUSTER_GAP_MS, Some(&mut messages_only)).unwrap()
    });
    assert_eq!(rediscovered, expected);
    eprintln!("rediscover clocks {steps} vs full {full}");
    assert!(steps < full / 3);
    assert_ne!(initial, expected);
    assert_eq!(actual, expected);
    assert!(
        actual
            .1
            .iter()
            .any(|f| f.call.as_deref() == Some("t2") && f.end == Some(2222))
    );
    eprintln!(
        "timing messages {} bytes {full} full {replayed:?} vs {fast} resumed {resumed:?}",
        saved.size()
    );
    assert!(fast < full / 3);
    // Change the selected row itself. Another statement for this ID
    // need not win the source merge.
    assert_eq!(
        index(&w)
            .execute("UPDATE message SET at=40001 WHERE at=40000", [])
            .unwrap(),
        1
    );
    let changed = derive(&db, pk, CLUSTER_GAP_MS, Some(&mut saved)).unwrap();
    assert_ne!(changed, actual);
    assert_eq!(changed, derive(&db, pk, CLUSTER_GAP_MS, None).unwrap());
}

#[test]
fn the_first_item_clock_needs_the_calls_original_turn() {
    use crate::fixture::writer::{event, sid};
    use polylogue_model::{Session, SessionKind};
    let mut w = WriterArchive::new();
    let mut messages = bash("s", 1, 1000, "cargo test", true, "ok");
    messages[0].attrs.insert("turn_id".into(), json!("one"));
    w.write("s", messages);
    let pk = w.session_pk("claude-code:s");
    let db = w.archive.open_index_read().unwrap();
    let mut saved = intervals::ReplayData::default();
    let _before = derive(&db, pk, CLUSTER_GAP_MS, Some(&mut saved)).unwrap();
    let mut clock = event("claude-code:s", "item_time", 6000, None);
    clock.data =
        json!({"turn_id":"one","item_id":"t1","started_at_ms":2001,"completed_at_ms":2917});
    w.events.push(clock);
    w.write_from("side", Session::new(sid("s"), SessionKind::Main), vec![]);
    let id = db
        .query_row("SELECT pk FROM event WHERE kind='item_time'", [], |r| {
            r.get(0)
        })
        .unwrap();
    saved.resume(
        &crate::summary::Key::past_every_row(),
        vec![published_clock(&db, id)],
    );
    let actual = derive(&db, pk, CLUSTER_GAP_MS, Some(&mut saved)).unwrap();
    assert_eq!(actual, derive(&db, pk, CLUSTER_GAP_MS, None).unwrap());
    assert!(actual.1.iter().any(|f| f.end == Some(2917)));
}

#[test]
fn a_published_timing_changes_only_its_edited_keys() {
    let mut w = WriterArchive::new();
    w.write("s", prose("s", 0, 1000, "question"));
    w.writer.summarize().unwrap();
    let pk = w.session_pk("claude-code:s");
    w.writer.stop();
    let db = Connection::open(w.archive.index_db()).unwrap();
    crate::sql_functions::register(&db).unwrap();
    db.execute_batch("PRAGMA journal_mode=WAL; PRAGMA wal_autocheckpoint=0")
        .unwrap();
    let apply = |next: &Timing, prior: Option<&Timing>| {
        let busy: i64 = db
            .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |r| r.get(0))
            .unwrap();
        assert_eq!(busy, 0);
        let before = db.total_changes();
        let start = std::time::Instant::now();
        let ((), steps) = crate::fixture::steps(&db, |_| {
            let tx = db.unchecked_transaction().unwrap();
            write(&tx, pk, next, prior).unwrap();
            tx.commit().unwrap();
        });
        let elapsed = start.elapsed();
        let changed = db.total_changes() - before;
        let frames: i64 = db
            .query_row("PRAGMA wal_checkpoint(PASSIVE)", [], |r| r.get(1))
            .unwrap();
        let (span, parties, _) = read(&db, pk, false).unwrap();
        assert_eq!(span.as_ref(), Some(&next.0));
        assert_eq!(parties, next.1);
        (changed, frames, steps, elapsed)
    };
    for n in [8, 11883] {
        let mut old = Prefix::of_events(100, 800).finish();
        old.0.active = vec![(100, 110), (120, 130), (300, 400), (500, 600)];
        old.1 = (0..n)
            .map(|i| PartyTime {
                party: Party::Tool,
                key: format!("command {i:05}"),
                ms: i,
            })
            .collect();
        let mut next = old.clone();
        next.0.active = vec![(100, 130), (200, 230), (300, 400)];
        next.1[1].ms = 88;
        next.1.remove(3);
        next.1.push(PartyTime {
            party: Party::Tool,
            key: "new".into(),
            ms: 1,
        });
        apply(&old, None);
        let full = apply(&next, None);
        apply(&old, None);
        let delta = apply(&next, Some(&old));
        let unchanged = apply(&next, Some(&next));
        eprintln!(
            "{n} keys, (changes, WAL frames, VM steps, time) full {full:?}, delta {delta:?}, identical {unchanged:?}"
        );
        assert_eq!(delta.0, 7);
        assert_eq!((unchanged.0, unchanged.1), (0, 0));
        if n > 1000 {
            assert!(delta.1 * 4 < full.1 && delta.2 * 100 < full.2);
        }
        let removed = Prefix::default().finish();
        apply(&removed, Some(&next));
    }
}
