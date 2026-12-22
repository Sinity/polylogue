//! A tool output too long for its transcript is read whole from the file the
//! tool keeps beside the session (docs/sessions.md, sidecars).
use super::*;
use polylogue_model::read::{CallItem, ItemKind, OutputFileRead, ReadPage};
use serde_json::{Value, json};

const WHOLE: &str = "first line\nthe middle the transcript leaves out\nlast line\n";

/// The one call of `session`, read with full tools after the daemon took in
/// `files` (paths below the home directory).
fn call_read_from(files: &[(&str, String)], session: &str) -> CallItem {
    let directory = tempfile::tempdir().unwrap();
    let home = directory.path().join("home");
    for (path, text) in files {
        let path = home.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    let fixture = crate::Fixture::new(
        &directory.path().join("archive"),
        &home,
        &directory.path().join("config"),
    );
    let _daemon: crate::cli::Daemon = start_daemon(&fixture);
    wait_caught_up(&fixture);
    let output = cli(
        &fixture,
        &[
            "--deadline",
            "none",
            "--json",
            &format!("session:{session}"),
            "read",
            "--show",
            "tools:full",
        ],
    );
    assert!(output.status.success(), "{output:?}");
    let page: ReadPage = read_page(json(&output));
    let mut calls = page
        .document
        .items
        .into_iter()
        .filter_map(|item| match item.kind {
            ItemKind::Call { call } => Some(*call),
            _ => None,
        });
    let call = calls.next().expect("the session holds a call");
    assert!(calls.next().is_none());
    call
}

fn lines(records: &[Value]) -> String {
    records.iter().map(|record| format!("{record}\n")).collect()
}

fn assert_whole(call: &CallItem, name: &str) {
    assert_eq!(call.output.as_deref(), Some(WHOLE));
    assert_eq!(
        call.output_file,
        Some(OutputFileRead {
            name: name.into(),
            size: WHOLE.len() as u64
        })
    );
}

fn gemini(path: &str) -> String {
    json!({"sessionId": "s1", "projectHash": "ab", "messages": [
        {"id": "m1", "timestamp": "2026-03-01T10:00:00Z", "type": "gemini", "content": "",
         "toolCalls": [{"id": "run_1", "name": "run_shell_command", "args": {"command": "make"},
            "status": "success", "result": [{"functionResponse": {"response": {
                "output": format!("<tool_output_masked>\nfirst line\nFull output available at: {path}\n</tool_output_masked>")}}}]}]}]})
    .to_string()
}

#[test]
fn gemini_masked_result_reads_its_sidecar_whole() {
    let name = "run_shell_command_run_1_0.txt";
    let sidecar = format!(".gemini/tmp/ab/tool-outputs/session-s1/{name}");
    let call = call_read_from(
        &[
            (
                ".gemini/tmp/ab/chats/session-1.json",
                gemini(&format!("/home/op/{sidecar}")),
            ),
            (&sidecar, WHOLE.into()),
        ],
        "gemini-cli:s1",
    );
    assert_whole(&call, name);
}

#[test]
fn gemini_masked_path_outside_session_binds_nothing() {
    let other = ".gemini/tmp/ab/tool-outputs/session-s2/out.txt";
    for named in [
        format!("/home/op/{other}"),
        "/home/op/.gemini/tmp/ab/tool-outputs/session-s1/../session-s2/out.txt".into(),
    ] {
        let call = call_read_from(
            &[
                (".gemini/tmp/ab/chats/session-1.json", gemini(&named)),
                (other, WHOLE.into()),
            ],
            "gemini-cli:s1",
        );
        assert_eq!(call.output_file, None);
        assert!(call.output.unwrap().starts_with("<tool_output_masked>"));
    }
}

/// The metadata names the file; without it (a record of several results)
/// the note in the result does.
#[test]
fn claude_persisted_output_reads_whole() {
    for metadata in [true, false] {
        let path = "/home/op/.claude/projects/-w/s1/tool-results/b6pq.txt";
        let mut result = json!({"type": "user", "uuid": "u2", "parentUuid": "a1", "sessionId": "s1",
            "timestamp": "2026-03-01T10:00:02Z", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": format!(
                    "<persisted-output>\nOutput too large (38KB). Full output saved to: {path}\n\nPreview (first 2KB):\nfirst line\n</persisted-output>")}]}});
        if metadata {
            result["toolUseResult"] = json!({"stdout": "first line", "stderr": "",
                "interrupted": false, "persistedOutputPath": path, "persistedOutputSize": WHOLE.len()});
        }
        let records = [
            json!({"type": "user", "uuid": "u1", "sessionId": "s1", "timestamp": "2026-03-01T10:00:00Z",
                "message": {"role": "user", "content": "build it"}}),
            json!({"type": "assistant", "uuid": "a1", "parentUuid": "u1", "sessionId": "s1",
                "timestamp": "2026-03-01T10:00:01Z", "message": {"id": "msg_1", "role": "assistant",
                "model": "claude-opus-5-6", "content": [{"type": "tool_use", "id": "toolu_1",
                    "name": "Bash", "input": {"command": "make"}}]}}),
            result,
        ];
        let call = call_read_from(
            &[
                (".claude/projects/-w/s1.jsonl", lines(&records)),
                (".claude/projects/-w/s1/tool-results/b6pq.txt", WHOLE.into()),
            ],
            "claude-code:s1",
        );
        assert_whole(&call, "b6pq.txt");
    }
}

#[test]
fn grok_terminal_log_is_its_calls_output() {
    let records = [
        json!({"type": "user", "content": "build it"}),
        json!({"type": "assistant", "content": "", "tool_calls": [
            {"id": "call_7", "name": "run_terminal_command", "arguments": "{\"command\":\"make\"}"}]}),
        json!({"type": "tool_result", "tool_call_id": "call_7", "content": "first line\n[truncated]"}),
    ];
    let call = call_read_from(
        &[
            (".grok/sessions/%2Fw/s1/chat_history.jsonl", lines(&records)),
            (".grok/sessions/%2Fw/s1/terminal/call_7.log", WHOLE.into()),
        ],
        "grok-cli:s1",
    );
    assert_whole(&call, "call_7.log");
}
