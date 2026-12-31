//! Watched files and imports as cases: what a reader is shown of each,
//! however it was cut, saved again or read, and after a rebuild.

use super::{capture_file, chatgpt_conversation};
use polylogue_model::{Block, Message, SessionId};
use polylogue_testkit::schedule::{EXPORTS, Schedule};
use polylogue_testkit::{
    ClaudeHome, File, FileCase, Schedules, check, claude_assistant as assistant, claude_file,
    claude_user as user,
};
use serde_json::{Value, json};
use std::path::Path;

fn shown(home: &ClaudeHome, session: &str) -> Vec<String> {
    let id = SessionId::parse(session).unwrap();
    let messages = home.read(|reader| reader.messages(&id, false));
    messages.iter().map(Message::text).collect()
}

/// One input at a time, in parts of `chunk` bytes, beside the usual ways.
fn check_in_parts(files: &[File], chunk: u64, shows: &dyn Fn(&ClaudeHome)) {
    check(FileCase {
        files,
        schedules: Schedules::Also(&[Schedule::one_by_one(files, chunk)]),
        shows,
    });
}

/// Lines wait until they are whole. A file saved with other contents shows
/// them, one that grows stays one chain whose records are read once, and a
/// record longer than a part is read.
#[test]
fn sessions_show_the_whole_lines_of_their_files_latest_contents() {
    let two = user("e1", "ended", "first") + &assistant("e2", "ended", "last");
    let unended = user("w1", "waits", "first") + &assistant("w2", "waits", "last");
    let long = "x".repeat(2000);
    let mut texts: Vec<String> = (0..24)
        .map(|n| format!("turn {n} {}", "growing session text ".repeat(n % 5 + 4)))
        .collect();
    texts.push(long);
    let records: Vec<String> = texts
        .iter()
        .enumerate()
        .map(|(n, text)| match n % 2 {
            0 => user(&format!("g{n}"), "grows", text),
            _ => assistant(&format!("g{n}"), "grows", text),
        })
        .collect();
    let grown: String = records.concat();
    let capture = |texts: &[&str]| File {
        path: Path::new(".local/state/polylogue/browser-capture/grok/g1.json").into(),
        bytes: capture_file(texts),
    };
    let mut files = vec![
        claude_file(
            "retried.jsonl",
            &(user("r1", "retried", "before") + "{\"type\":"),
        ),
        claude_file("retried.jsonl", &user("r1", "retried", "rewritten")),
        claude_file("waits.jsonl", unended.trim_end()),
        claude_file("ended.jsonl", two.trim_end()),
        claude_file("ended.jsonl", &two),
        claude_file("draft.jsonl", &user("d1", "draft", "draft")),
        claude_file("draft.jsonl", &user("d1", "draft", "final text, longer")),
        capture(&["one"]),
        capture(&["one", "two"]),
        // One export whose conversations are longer than a part.
        File {
            path: Path::new(EXPORTS).join("conversations.json"),
            bytes: serde_json::to_vec_pretty(&json!([
                chatgpt_conversation("c1", "one"),
                chatgpt_conversation("c2", "two")
            ]))
            .unwrap(),
        },
        claude_file(
            "a.jsonl",
            &(user("first", "equal", "First question")
                + &user("shared", "equal", "Shared question")),
        ),
        claude_file(
            "z.jsonl",
            &(user("shared", "equal", "Shared question") + &user("last", "equal", "Last question")),
        ),
    ];
    // Each growth ends inside a record.
    for whole_records in [6, 13, 24] {
        let end = records[..whole_records].concat().len() + 20;
        files.push(claude_file("grows.jsonl", &grown[..end]));
    }
    files.push(claude_file("grows.jsonl", &grown));

    check_in_parts(&files, 300, &|home| {
        assert_eq!(home.texts("retried"), ["rewritten"]);
        assert_eq!(home.texts("waits"), ["first"]);
        assert_eq!(home.texts("ended"), ["first", "last"]);
        assert_eq!(home.texts("draft"), ["final text, longer"]);
        assert_eq!(home.texts("grows"), texts);
        assert_eq!(shown(home, "grok:g1"), ["one", "two"]);
        assert_eq!(shown(home, "chatgpt:c1"), ["one"]);
        assert_eq!(shown(home, "chatgpt:c2"), ["two"]);
        let chains = |message: &str| {
            home.count(&format!(
                "SELECT count(DISTINCT chain) AS n FROM message_parse
                 WHERE message_id='claude-code:{message}'"
            ))
        };
        assert_eq!(chains("d1"), 2, "other contents start a chain");
        assert_eq!(chains("g0"), 1, "growth goes on in the same one");
        assert_eq!(
            home.count(
                "SELECT count(*) AS n FROM message_parse p JOIN session s ON s.id=p.session_id
                 WHERE s.id='claude-code:grows'"
            ),
            records.len() as i64,
            "each record is read once"
        );
        assert_eq!(
            home.count(
                "SELECT sum(length) AS n FROM inputs.extent WHERE input=(
                   SELECT i.id FROM message_parse p JOIN input_key i ON i.pk=p.input_pk
                   WHERE p.message_id='claude-code:g0')"
            ),
            grown.len() as i64,
            "each byte is stored once"
        );
        assert_equal_times_are_ordered_by_input(home);
    });
}

/// The three messages have one time, so docs/sessions.md orders them by a
/// digest of the input's ID, then by position in the input; the shared
/// message has the earlier of its two places.
fn assert_equal_times_are_ordered_by_input(home: &ClaudeHome) {
    let digest_of = |message: &str| -> Vec<u8> {
        let sql = format!(
            "SELECT i.id FROM message_parse p JOIN input_key i ON i.pk=p.input_pk
             WHERE p.message_id='claude-code:{message}'"
        );
        let rows = home.read(|reader| reader.query(&sql, &[]));
        blake3::hash(rows[0]["id"].as_str().unwrap().as_bytes()).as_bytes()[..16].to_vec()
    };
    let (in_a, in_z) = (digest_of("first"), digest_of("last"));
    let mut placed = [
        ((in_a.clone(), 0), "First question"),
        (((in_a, 1).min((in_z.clone(), 0))), "Shared question"),
        ((in_z, 1), "Last question"),
    ];
    placed.sort();
    assert_eq!(home.texts("equal"), placed.map(|(_, text)| text));
}

const LONG: &str = "019a0000-0000-7000-8000-000000000002";
const SHORT: &str = "019a0000-0000-7000-8000-000000000001";

fn rollout(thread: &str, lines: &[(&str, Value)]) -> File {
    let lines: String = lines
        .iter()
        .zip(0..)
        .map(|((kind, payload), n)| {
            let line = json!({"timestamp": format!("2026-03-01T10:{:02}:{:02}Z", n / 60, n % 60),
                              "ordinal": n, "type": kind, "payload": payload});
            format!("{line}\n")
        })
        .collect();
    File {
        path: Path::new(".codex/sessions/2026/03/01")
            .join(format!("rollout-2026-03-01T10-00-00-{thread}.jsonl")),
        bytes: lines.into_bytes(),
    }
}

fn said(id: &str, role: &str, text: &str) -> (&'static str, Value) {
    let kind = if role == "user" {
        "input_text"
    } else {
        "output_text"
    };
    (
        "response_item",
        json!({"type": "message", "id": id, "role": role,
               "content": [{"type": kind, "text": text}]}),
    )
}

fn called(id: &str, tool: &str, arguments: Value) -> (&'static str, Value) {
    (
        "response_item",
        json!({"type": "function_call", "id": format!("call-{id}"), "call_id": id,
               "name": tool, "arguments": arguments.to_string()}),
    )
}

fn answered(id: &str, output: &str) -> (&'static str, Value) {
    (
        "response_item",
        json!({"type": "function_call_output", "id": format!("result-{id}"), "call_id": id,
               "output": output}),
    )
}

/// A rollout with a record nothing reads and, in a later part, an item of
/// an unknown type is read to its end (docs/archive.md, the wire-shape
/// tables). Gemini's and Codex's shell and file calls have their action,
/// command and path, and their failures are counted by repository.
#[test]
fn tool_calls_of_codex_and_gemini_are_read_to_the_end_of_their_files() {
    let meta = |thread: &str| {
        let at = "2026-03-01T10:00:00.000Z";
        (
            "session_meta",
            json!({"id": thread, "timestamp": at, "cwd": "/work/c"}),
        )
    };
    let prompts: Vec<String> = (0..118)
        .map(|n| format!("prompt {n} of a long session"))
        .collect();
    let mut long = vec![meta(LONG), ("state", json!({"turn": 1}))];
    long.extend(
        prompts
            .iter()
            .zip(0..)
            .map(|(text, n)| said(&format!("p{n}"), "user", text)),
    );
    let unknown = json!({"type": "ghost_snapshot", "ghost_commit": {"id": "c1"}});
    long.push(("response_item", unknown));
    let long = rollout(LONG, &long);
    let length = long.bytes.len();
    assert!(length > 3 * 4096);
    let short = rollout(
        SHORT,
        &[
            meta(SHORT),
            said("p", "user", "test it"),
            called("k1", "shell_command", json!({"command": "cargo test"})),
            answered("k1", "Exit code: 1\nWall time: 1 seconds\nOutput:\nfailed"),
        ],
    );
    let call = |id: &str, name: &str, args: Value, status: &str| {
        json!({"id": id, "name": name, "args": args, "status": status,
               "result": [{"functionResponse": {"id": id, "name": name,
                                                "response": {"output": "out"}}}]})
    };
    let gemini = json!({
        "startTime": "2026-03-14T18:01:43Z", "directories": ["/work/g"],
        "messages": [
            {"id": "u1", "timestamp": "2026-03-14T18:01:43Z", "type": "user",
             "content": [{"text": "build it"}]},
            {"id": "m1", "timestamp": "2026-03-14T18:01:50Z", "type": "gemini", "content": "ok",
             "toolCalls": [
                call("c1", "run_shell_command", json!({"command": "cargo build"}), "error"),
                call("c2", "read_file", json!({"absolute_path": "/work/g/src/main.rs"}), "success"),
            ]},
        ]
    });
    // The file is recognized by its first key.
    let gemini = gemini.to_string().replacen('{', r#"{"sessionId":"g1","#, 1);
    let gemini = File {
        path: Path::new(".gemini/tmp/proj/chats/session-g1.json").into(),
        bytes: gemini.into_bytes(),
    };

    check_in_parts(&[long, short, gemini], 4 << 10, &|home| {
        let id = SessionId::parse(&format!("codex:{LONG}")).unwrap();
        let mut messages = home.read(|reader| reader.messages(&id, false));
        // The unknown item is a message that says what it is.
        let unread = messages.pop().unwrap();
        assert!(
            matches!(&unread.blocks[..], [Block::Other { type_name, data }]
                if type_name == "ghost_snapshot" && data["ghost_commit"]["id"] == "c1"),
            "{unread:?}"
        );
        let texts: Vec<String> = messages.iter().map(Message::text).collect();
        assert_eq!(texts, prompts);
        let unread = "SELECT count(*) AS n FROM parse_state WHERE state<>'parsed' OR waiting>0";
        assert_eq!(home.count(unread), 0);
        let furthest = "SELECT max(parsed_length) AS n FROM parse_state";
        assert_eq!(home.count(furthest), length as i64);
        let calls = home.read(|reader| {
            reader.query(
                "SELECT tool, action, command_norm, path FROM tool_call ORDER BY tool",
                &[],
            )
        });
        let calls: Vec<_> = calls
            .iter()
            .map(|c| ["tool", "action", "command_norm", "path"].map(|cell| c[cell].as_str()))
            .collect();
        assert_eq!(
            calls,
            [
                [
                    Some("read_file"),
                    Some("file_read"),
                    None,
                    Some("/work/g/src/main.rs")
                ],
                [
                    Some("run_shell_command"),
                    Some("shell"),
                    Some("cargo build"),
                    None
                ],
                [
                    Some("shell_command"),
                    Some("shell"),
                    Some("cargo test"),
                    None
                ],
            ]
        );
        let failing = home.read(|reader| {
            polylogue_store::measure::tool_calls::failing_commands(reader, &Default::default())
        });
        let mut repositories: Vec<_> = failing.iter().map(|f| f.repository.as_str()).collect();
        repositories.sort_unstable();
        assert_eq!(repositories, ["cwd:/work/c", "cwd:/work/g"]);
    });
}

/// Two subagents' rollouts copy the parent's history, which fills what the
/// parent's own file lacks; each message, call and text is there once.
#[test]
fn history_copied_into_subagents_is_shown_once() {
    const FIRST: &str = LONG;
    const SECOND: &str = "019a0000-0000-7000-8000-000000000003";
    let parent = || {
        (
            "session_meta",
            json!({"id": SHORT, "session_id": SHORT, "source": "exec",
                   "timestamp": "2026-03-01T10:00:00Z", "cwd": "/work/synthetic"}),
        )
    };
    let shell = |id: &str| called(id, "exec_command", json!({"cmd": "printf synthetic"}));
    let child = |thread: &str, suffix: &str| {
        let tool = format!("tool-{suffix}");
        rollout(
            thread,
            &[
                (
                    "session_meta",
                    json!({"id": thread, "session_id": SHORT, "parent_thread_id": SHORT,
                        "forked_from_id": SHORT, "thread_source": "subagent",
                        "subagent_history_start_ordinal": 6,
                        "source": {"subagent": {"thread_spawn": {
                            "parent_thread_id": SHORT, "depth": 1}}}}),
                ),
                parent(),
                said("parent-user", "user", "parent prompt"),
                said("parent-answer", "assistant", "parent answer"),
                shell("parent-tool"),
                answered("parent-tool", "parent synthetic result"),
                said(
                    &format!("user-{suffix}"),
                    "user",
                    &format!("child {suffix} prompt"),
                ),
                shell(&tool),
                answered(&tool, "synthetic result"),
                said(
                    &format!("answer-{suffix}"),
                    "assistant",
                    &format!("child {suffix} answer"),
                ),
            ],
        )
    };
    // The parent's file has neither the answer nor the result.
    let own = rollout(
        SHORT,
        &[
            parent(),
            said("parent-user", "user", "parent prompt"),
            shell("parent-tool"),
        ],
    );
    let files = [own, child(FIRST, "first"), child(SECOND, "second")];
    check_in_parts(&files, 4 << 20, &|home| {
        let unread = "SELECT count(*) AS n FROM parse_state WHERE state<>'parsed' OR waiting>0";
        assert_eq!(home.count(unread), 0);
        assert_eq!(home.count("SELECT count(*) AS n FROM message"), 12);
        assert_eq!(home.count("SELECT count(*) AS n FROM tool_call"), 3);
        assert_eq!(
            home.count("SELECT count(*) AS n FROM transcript_line WHERE message_pk IS NOT NULL"),
            12
        );
        let sessions = [SHORT, FIRST, SECOND].map(|id| format!("codex:{id}"));
        let mut texts = home.read(|reader| {
            let (prose, _) = reader.prose_after(&Default::default(), 100, Some(&sessions))?;
            prose
                .iter()
                .map(|text| reader.prose_text(text.id))
                .collect()
        });
        let texts: &mut Vec<String> = &mut texts;
        texts.sort();
        assert_eq!(
            *texts,
            [
                "child first answer",
                "child first prompt",
                "child second answer",
                "child second prompt",
                "parent answer",
                "parent prompt"
            ]
        );
    });
}

#[test]
fn identical_side_files_keep_their_own_calls_as_the_transcript_grows() {
    let first = user("u", "shared", "Read both.");
    let grown = first.clone() + &assistant("a", "shared", "Done.");
    let files = [
        claude_file("shared.jsonl", &first),
        claude_file(
            "shared/subagents/agent-x.jsonl",
            concat!(
                r#"{"type":"assistant","agentId":"x","isSidechain":true,"sessionId":"shared","uuid":"c","message":{"role":"assistant","content":[{"type":"tool_use","id":"toolu_a","name":"Read","input":{}}]}}"#,
                "\n"
            ),
        ),
        claude_file("shared/tool-results/toolu_a.txt", "same output"),
        claude_file("shared/tool-results/toolu_b.txt", "same output"),
        claude_file("shared.jsonl", &grown),
    ];
    check_in_parts(&files, 128, &|home| {
        assert_eq!(home.texts("shared"), ["Read both.", "Done."]);
        assert_eq!(
            home.count(
                "SELECT count(*) AS n FROM parser_checkpoint c
                 JOIN input_key i ON i.pk=c.input_pk WHERE i.origin='claude-code-side'"
            ),
            0
        );
        let carrier = SessionId::parse("claude-code:shared").unwrap();
        let child = SessionId::parse("claude-code:agent-x").unwrap();
        let calls = home.read(|reader| reader.messages(&child, false));
        assert_eq!(calls.len(), 1);
        assert!(matches!(calls[0].blocks.as_slice(),
            [Block::ToolCall { call_id: Some(id), .. }] if id == "toolu_a"));
        let events = home.read(|reader| reader.events(&carrier));
        let mut files: Vec<_> = events
            .iter()
            .filter(|e| e.kind == "tool_output_file")
            .map(|e| {
                (
                    e.data["call_id"].as_str().unwrap(),
                    e.data["file"].as_str().unwrap(),
                )
            })
            .collect();
        files.sort_unstable();
        assert_eq!(
            files,
            [("toolu_a", "toolu_a.txt"), ("toolu_b", "toolu_b.txt")]
        );
    });
}

/// The parent saw only the tool part of a response. A later call with
/// the same ID and input belongs to a different response and still counts.
#[test]
fn copied_agent_progress_counts_the_call_once_in_either_order() {
    let call =
        json!({"type":"tool_use","id":"again","name":"Bash","input":{"command":"cargo test"}});
    let reply = |uuid: &str, response: &str, block: Value| {
        json!({
            "type":"assistant", "uuid":uuid, "agentId":"worker", "sessionId":"root",
            "timestamp":"2026-03-01T10:00:01Z",
            "message":{"role":"assistant","id":response,"content":[block]}
        })
    };
    let first = reply("first", "one", json!({"type":"text","text":"Checking."}));
    let second = reply("second", "one", call.clone());
    let independent = reply("third", "two", call);
    let progress = json!({
        "type":"progress","uuid":"event","sessionId":"root","parentToolUseID":"spawn",
        "timestamp":"2026-03-01T10:00:01Z",
        "data":{"type":"agent_progress","agentId":"worker","message":second}
    });
    let files = [
        claude_file("root.jsonl", &format!("{progress}\n")),
        claude_file(
            "root/subagents/agent-worker.jsonl",
            &format!("{first}\n{second}\n{independent}\n"),
        ),
    ];
    check_in_parts(&files, 128, &|home| {
        assert_eq!(
            home.count(
                "SELECT tool_call_count AS n FROM session WHERE id='claude-code:agent-worker'"
            ),
            2
        );
        // Keep both source ranges and the independently repeated call.
        assert_eq!(
            home.count("SELECT count(*) AS n FROM tool_call WHERE call_id='again'"),
            3
        );
        assert_eq!(
            home.count(
                "SELECT count(*) AS n FROM message m JOIN message_parse p ON p.pk=m.statement_pk
             JOIN message_alias a ON a.name=m.id AND a.target=m.duplicate_of
             WHERE m.id='claude-code:second' AND m.duplicate_of='claude-code:first'
             AND p.input_pk<>a.input_pk AND p.source_length>0 AND a.source_length>0"
            ),
            1
        );
        assert_eq!(home.count(
            "SELECT count(*) AS n FROM message WHERE id='claude-code:third' AND duplicate_of IS NULL"
        ), 1);
    });
}
