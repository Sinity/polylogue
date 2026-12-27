//! A harness's native event stream beside the transcript of its session.
use super::*;

const STREAM: &str =
    include_str!("../../../../../examples/sources/harness-stream/claude-print-run/input.jsonl");
const SESSION: &str = "5d1c0c7e-0000-4000-8000-000000000001";

/// The transcript Claude Code writes of the same run: its prompt, which the
/// stream does not carry, and each message finished, with its usage.
fn transcript() -> String {
    let mut out = serde_json::json!({"type": "user", "uuid": "p1", "parentUuid": null,
        "sessionId": SESSION, "timestamp": "2026-02-01T07:59:59.000Z",
        "message": {"role": "user", "content": "which files?"}})
    .to_string();
    out.push('\n');
    let mut parent = "p1".to_owned();
    for line in STREAM.lines() {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        let ty = v["type"].as_str().unwrap();
        if !matches!(ty, "assistant" | "user") || !v["parent_tool_use_id"].is_null() {
            continue;
        }
        let mut message = v["message"].clone();
        if ty == "assistant" {
            message["stop_reason"] = "end_turn".into();
            message["usage"]["output_tokens"] = 40.into();
        }
        let record = serde_json::json!({"type": ty, "uuid": v["uuid"], "parentUuid": parent,
            "sessionId": SESSION, "timestamp": v["timestamp"], "message": message});
        parent = v["uuid"].as_str().unwrap().to_owned();
        out.push_str(&record.to_string());
        out.push('\n');
    }
    out
}

fn caught_up(engine: &mut crate::Engine) {
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
}

/// Each message's name, finished state, output tokens and parent.
fn messages(w: &polylogue_testkit::ClaudeHome) -> Vec<String> {
    let db = rusqlite::Connection::open(w.index_db()).unwrap();
    db.prepare(
        "SELECT m.id || ' ' || coalesce(m.stop_reason,'-') || ' ' || coalesce(m.output_tokens,'-')
             || ' ' || coalesce(m.parent_id,'-') FROM message m ORDER BY m.id",
    )
    .unwrap()
    .query_map([], |row| row.get(0))
    .unwrap()
    .collect::<rusqlite::Result<_>>()
    .unwrap()
}

#[test]
fn a_stream_and_its_transcript_are_one_session_in_either_order() {
    let mut shown = Vec::new();
    for stream_first in [true, false] {
        let w = polylogue_testkit::ClaudeHome::new();
        let saved = w.dir.path().join("run.jsonl");
        std::fs::write(&saved, STREAM).unwrap();
        let (mut engine, _lock) = engine(&w, 64);
        if stream_first {
            let report = engine.import(std::slice::from_ref(&saved)).unwrap();
            assert_eq!(report.imported.len(), 1, "{report:?}");
            assert_eq!(messages(&w).len(), 3, "the stream alone is readable");
        }
        w.append(&format!("{SESSION}.jsonl"), &transcript());
        caught_up(&mut engine);
        if !stream_first {
            engine.import(std::slice::from_ref(&saved)).unwrap();
        }
        // The host's own record of one of the same native messages.
        let spool = w
            .config(64 << 20)
            .spool_dir(polylogue_sources::hook_spool::ORIGIN)
            .join("stream");
        std::fs::create_dir_all(&spool).unwrap();
        let hosted = serde_json::json!({"event_id": "e0000000-0000-4000-8000-000000000003",
            "at_ns": "1790000000000000000", "event": "result", "route": "stream",
            "provider": "claude-code", "session_id": SESSION, "payload": {"pid": 7}});
        std::fs::write(spool.join("host.ndjson"), format!("{hosted}\n")).unwrap();
        caught_up(&mut engine);

        assert_eq!(w.count("SELECT count(*) AS n FROM session"), 1);
        let results = "SELECT count(*) AS n FROM event WHERE kind = 'stream_result'";
        assert_eq!(w.count(results), 1, "one native message is one event");
        let events = "SELECT count(*) AS n FROM event WHERE kind GLOB 'stream_*'";
        assert_eq!(w.count(events), 3);
        let again = engine.import(&[saved]).unwrap();
        assert_eq!(again.already_stored.len(), 1, "{again:?}");
        assert_eq!(w.count(events), 3, "a replay added events");
        shown.push(messages(&w));
    }
    assert_eq!(shown[0].len(), 4, "each message once: {:?}", shown[0]);
    let finished = |line: &&String| line.contains(" end_turn 40 claude-code:");
    assert_eq!(
        shown[0].iter().filter(finished).count(),
        2,
        "{:?}",
        shown[0]
    );
    assert_eq!(shown[0], shown[1]);
}

/// A hosted session is readable from its stream while no transcript exists,
/// and the transcript that arrives later adds what only it holds.
#[test]
fn a_hosted_stream_alone_is_a_session_and_a_late_rollout_repeats_nothing() {
    const THREAD: &str = "0199a1b2-0000-7000-8000-000000000001";
    let w = polylogue_testkit::ClaudeHome::new();
    let spool = w
        .config(64 << 20)
        .spool_dir(polylogue_sources::hook_spool::ORIGIN)
        .join("stream");
    std::fs::create_dir_all(&spool).unwrap();
    let line = |provider: &str, session: &str, id: &str, message: serde_json::Value| {
        let line = serde_json::json!({"event_id": id, "at_ns": "1790000000000000000",
            "event": "message", "route": "stream", "provider": provider, "session_id": session,
            "payload": {"message": message}});
        format!("{line}\n")
    };
    let item = |item: serde_json::Value| {
        let id = item["id"].as_str().unwrap().to_owned();
        line(
            "codex",
            THREAD,
            &id,
            serde_json::json!({"threadId": THREAD, "turnId": "u1",
            "completedAtMs": 1_790_000_000_000_u64, "item": item}),
        )
    };
    let mut lines = item(serde_json::json!({"type": "agentMessage", "id": "msg_1",
        "text": "One file.", "phase": "final_answer"}));
    lines += &item(
        serde_json::json!({"type": "commandExecution", "id": "exec-1",
        "command": "ls", "cwd": "/work", "status": "completed", "exitCode": 0,
        "aggregatedOutput": "kettle.toml", "durationMs": 5}),
    );
    for native in STREAM.lines() {
        let v: serde_json::Value = serde_json::from_str(native).unwrap();
        if matches!(v["type"].as_str(), Some("assistant" | "user"))
            && v["parent_tool_use_id"].is_null()
        {
            lines += &line(
                "claude-code",
                SESSION,
                v["uuid"].as_str().unwrap(),
                v.clone(),
            );
        }
    }
    std::fs::write(spool.join("host.ndjson"), &lines).unwrap();
    let (mut engine, _lock) = engine(&w, 64);
    caught_up(&mut engine);
    assert_eq!(
        w.count("SELECT count(*) AS n FROM session WHERE has_transcript = 1"),
        2
    );
    let alone = messages(&w);
    assert_eq!(alone.len(), 5, "{alone:?}");

    w.append(&format!("{SESSION}.jsonl"), &transcript());
    let record = |ty: &str, payload: serde_json::Value| {
        let record = serde_json::json!({"timestamp": "2026-09-21T14:13:21.000Z", "type": ty,
            "payload": payload});
        format!("{record}\n")
    };
    let rollout = record(
        "session_meta",
        serde_json::json!({"id": THREAD, "cwd": "/work"}),
    ) + &record(
        "response_item",
        serde_json::json!({"type": "message", "role": "assistant",
            "id": "msg_1", "content": [{"type": "output_text", "text": "One file."}]}),
    ) + &record(
        "event_msg",
        serde_json::json!({"type": "item_completed", "turn_id": "u1",
            "item": {"type": "CommandExecution", "id": "exec-1", "command": ["ls"],
                "cwd": "/work", "status": "completed", "exit_code": 0,
                "aggregated_output": "kettle.toml"}}),
    );
    let sessions = w.dir.path().join(".codex/sessions/2026/09/21");
    std::fs::create_dir_all(&sessions).unwrap();
    let saved = sessions.join(format!("rollout-2026-09-21T14-13-20-{THREAD}.jsonl"));
    std::fs::write(&saved, rollout).unwrap();
    caught_up(&mut engine);
    let report = engine.import(&[saved]).unwrap();
    assert!(report.work.errors.is_empty(), "{report:?}");
    let origins = "SELECT count(*) AS n FROM inputs.input WHERE origin = 'codex'";
    assert_eq!(w.count(origins), 1, "the rollout was not read: {report:?}");
    let both = messages(&w);
    assert_eq!(both.len(), 6, "only the Claude prompt is new: {both:?}");
    assert_eq!(w.count("SELECT count(*) AS n FROM session"), 2);
}
