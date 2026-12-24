use super::*;
use polylogue_model::delivery::message_header;
use serde_json::json;

fn shown<'a>(lines: &str, ids: &'a [String]) -> Vec<&'a str> {
    let mut found = std::collections::BTreeSet::new();
    for line in lines
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
    {
        if let Some((_, items)) = headers(&line) {
            found.extend(items.into_iter().map(str::to_owned));
        }
    }
    ids.iter()
        .filter(|id| found.contains(*id))
        .map(String::as_str)
        .collect()
}

fn line(value: Value) -> String {
    format!("{value}\n")
}

fn hook_context(text: &str) -> String {
    line(json!({"type": "attachment", "isSidechain": false,
        "attachment": {"type": "hook_additional_context", "content": [text], "hookEvent": "PostToolUse"}}))
}

/// Only an item the harness inserted into the session's own conversation
/// shows a delivery: its hook context or the user turn it made of a message
/// its inbox took (origin `peer`). The same reference in a tool result, a
/// queued prompt, a hook's printed output, a typed prompt or a side
/// conversation shows nothing.
#[test]
fn only_harness_inserted_items_show_a_delivery() {
    let ids = vec!["d1".to_owned()];
    let message = "Message from operator (delivery:d1, annotation:a1):\nrebase";
    assert_eq!(shown(&hook_context(message), &ids), ["d1"]);
    let peer = json!({"kind": "peer", "from": "unknown", "verifiedPeerPid": 4242});
    let user_turn = line(json!({"type": "user", "isMeta": true, "origin": peer,
        "message": {"role": "user", "content": format!("Another Claude session sent a message:\n{message}")}}));
    assert_eq!(shown(&user_turn, &ids), ["d1"]);
    let user_blocks = line(
        json!({"type": "user", "origin": peer, "message": {"role": "user",
        "content": [{"type": "text", "text": format!("Another Claude session sent a message:\n{message}")}]}}),
    );
    assert_eq!(shown(&user_blocks, &ids), ["d1"]);
    let not_shown = [
        line(json!({"type": "user", "message": {"role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": message}]}})),
        line(json!({"type": "user", "message": {"role": "user", "content": message}})),
        line(json!({"type": "queue-operation", "operation": "enqueue", "content": message})),
        line(
            json!({"type": "attachment", "attachment": {"type": "hook_success", "stdout": message}}),
        ),
        line(
            json!({"type": "user", "isSidechain": true, "message": {"role": "user", "content": message}}),
        ),
        line(
            json!({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": message}]}}),
        ),
    ];
    for item in not_shown {
        assert!(shown(&item, &ids).is_empty(), "{item}");
    }
}

/// A message is shown by its own header only: the header of `delivery:r-1`
/// is not that of `r-10`, `r` or `r.1`.
#[test]
fn a_header_names_one_delivery() {
    let header = |id: &str| message_header("operator", id, "annotation:a1");
    let context = |id: &str| hook_context(&format!("{}\nrebase", header(id)));
    let ids = |list: &[&str]| list.iter().map(|id| (*id).to_owned()).collect::<Vec<_>>();
    assert_eq!(
        shown(&context("r-1"), &ids(&["r-1", "r-10", "r", "r.1"])),
        ["r-1"]
    );
    assert_eq!(
        shown(&context("r.1:2"), &ids(&["r", "r.1", "r.1:2"])),
        ["r.1:2"]
    );
}

/// A later item that only quotes a delivery's reference shows nothing,
/// though the harness inserted it: a subagent's report or another
/// session's message (peer turns without Polylogue's header at the start
/// of their message), a peer turn with no socket peer verified, or a hook
/// context (a brief, another message) that mentions the reference inside a
/// block. A hook context whose later block is the message shows it.
#[test]
fn a_later_item_quoting_a_reference_shows_nothing() {
    let ids = vec!["d1".to_owned()];
    let message = format!(
        "{}\nrebase",
        message_header("operator", "d1", "annotation:a1")
    );
    let quoting = [
        line(json!({"type": "user", "isMeta": true,
            "origin": {"kind": "peer", "from": "general-purpose", "senderTaskId": "t1",
                "body": "done; see delivery:d1"},
            "message": {"role": "user", "content": "Another Claude session sent a message:\n<agent-message from=\"general-purpose\">\ndone; see delivery:d1"}})),
        line(json!({"type": "user", "isMeta": true,
            "origin": {"kind": "peer", "from": "uds:/run/user/1000/cc-socks/9.sock",
                "verifiedPeerPid": 9, "body": format!("about this one:\n{message}")},
            "message": {"role": "user", "content": "Another Claude session sent a message:\n<cross-session-message>"}})),
        line(json!({"type": "user", "isMeta": true,
            "origin": {"kind": "peer", "from": "unknown"},
            "message": {"role": "user", "content": format!("Another Claude session sent a message:\n{message}")}})),
        hook_context("[polylogue brief delivery:b1]\nOpen deliveries: delivery:d1 (unknown)"),
        hook_context(&format!(
            "{}\nwhat became of\n{message}",
            message_header("operator", "d2", "annotation:a2")
        )),
    ];
    for item in quoting {
        assert!(shown(&item, &ids).is_empty(), "{item}");
    }
    let joined = hook_context(&format!(
        "{}\nfirst\n\n{message}",
        message_header("operator", "d2", "annotation:a2")
    ));
    assert_eq!(shown(&joined, &ids), ["d1"]);
}

fn s1() -> SessionId {
    SessionId::parse("claude-code:s1").unwrap()
}

fn watches(path: &Path) -> std::collections::BTreeMap<String, Watch> {
    let anchor = TranscriptOffset::before(&s1(), path).unwrap();
    std::collections::BTreeMap::from([(
        "d1".into(),
        Watch {
            anchor,
            channel: Channel::Hook,
            stopped_since: None,
        },
    )])
}

fn append(path: &Path, bytes: &[u8]) {
    use std::io::Write as _;
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .unwrap()
        .write_all(bytes)
        .unwrap();
}

#[test]
fn a_rotated_rewritten_or_partial_record_is_not_a_witness() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("s1.jsonl");
    let item = hook_context(&message_header("operator", "d1", "annotation:a1"));
    append(&path, item.as_bytes());
    append(&path, &item.as_bytes()[..5]);
    let mut open = watches(&path);
    let mut scans = Transcripts::default();
    append(&path, &item.as_bytes()[5..]);
    let never = |_: &str, _: u64| -> bool { panic!("pre-existing or substituted evidence") };
    scans.observe(&s1(), &mut open, |_, _, _| false, never);
    std::fs::write(&path, format!("{}\n{item}", "x".repeat(item.len() + 4))).unwrap();
    scans.observe(&s1(), &mut open, |_, _, _| false, never);
    std::fs::rename(&path, dir.path().join("rotated")).unwrap();
    std::fs::write(&path, item.repeat(3)).unwrap();
    Transcripts::default().observe(&s1(), &mut open, |_, _, _| false, never);
}

#[test]
fn a_partial_record_cannot_be_completed_by_a_rewritten_tail() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("s1.jsonl");
    append(&path, b"{}\n");
    let mut open = watches(&path);
    let mut scans = Transcripts::default();
    let item = hook_context(&message_header("operator", "d1", "annotation:a1"));
    append(&path, &item.as_bytes()[..12]);
    let never = |_: &str, _: u64| -> bool { panic!("substituted evidence") };
    scans.observe(&s1(), &mut open, |_, _, _| false, never);
    std::fs::write(&path, format!("{{}}\nxxxxxxxxxxxx{}", &item[12..])).unwrap();
    scans.observe(&s1(), &mut open, |_, _, _| false, never);
}

#[test]
fn a_failed_commit_and_a_restart_replay_only_complete_addressed_records() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("s1.jsonl");
    let mut open = watches(&path);
    let mut scans = Transcripts::default();
    let message = message_header("operator", "d1", "annotation:a1");
    let mut record = json!({"type":"attachment","sessionId":"other",
        "attachment":{"type":"hook_additional_context","content":[message]}});
    append(&path, line(record.clone()).as_bytes());
    append(
        &path,
        line(json!({"type":"user","sessionId":"s1","origin":{
        "kind":"peer","verifiedPeerPid":9,"body":message}}))
        .as_bytes(),
    );
    append(&path, b"{bad json}\n");
    let start = std::fs::metadata(&path).unwrap().len();
    record["sessionId"] = json!("s1");
    let item = line(record);
    append(&path, item.trim_end().as_bytes());
    let mut pinned = None;
    scans.observe(
        &s1(),
        &mut open,
        |_, _, anchor| {
            pinned = Some(anchor.encode().unwrap());
            true
        },
        |_, _| panic!("wrong kind, identity or incomplete"),
    );
    append(&path, b"\n");
    let mut hits = Vec::new();
    scans.observe(
        &s1(),
        &mut open,
        |_, _, _| false,
        |id, offset| {
            hits.push((id.to_owned(), offset));
            false
        },
    );
    assert_eq!(hits, [("d1".to_owned(), start)]);
    open.get_mut("d1").unwrap().anchor = serde_json::from_str(&pinned.unwrap()).unwrap();
    let after = Transcripts::default().observe(
        &s1(),
        &mut open,
        |_, _, _| false,
        |id, offset| id == "d1" && offset == start,
    );
    assert!(after["d1"] == Progress::Seen);
}

#[test]
fn a_subagent_transcript_is_found_only_under_its_native_identity() {
    let dir = tempfile::tempdir().unwrap();
    let recorded = dir.path().join("s1/subagents/agent-a1.jsonl");
    let session = SessionId::parse("claude-code:agent-a1").unwrap();
    let run = dir.path().join("s1/subagents/workflows/wf1");
    std::fs::create_dir_all(&run).unwrap();
    let path = run.join("agent-a1.jsonl");
    std::fs::write(&path, line(json!({"sessionId":"s1","agentId":"a2"}))).unwrap();
    assert_eq!(located(&recorded, &session), recorded);
    std::fs::write(&path, line(json!({"sessionId":"s1","agentId":"a1"}))).unwrap();
    assert_eq!(located(&recorded, &session), path);
}

/// A user item the harness wrote for the transcript only (a compaction
/// summary, a transcript-only record) shows nothing, even from a peer.
#[test]
fn transcript_only_user_records_show_nothing() {
    let ids = vec!["d1".to_owned()];
    for flag in ["isCompactSummary", "isVisibleInTranscriptOnly"] {
        let mut item = serde_json::json!({"type": "user",
            "origin": {"kind": "peer", "verifiedPeerPid": 9},
            "message": {"role": "user", "content": format!("Another Claude session sent a message:\n{}", message_header("operator", "d1", "annotation:a1"))}});
        item[flag] = serde_json::json!(true);
        assert!(shown(&line(item), &ids).is_empty(), "{flag}");
    }
}

/// A person's own prompt that quotes a reference is no insertion by the
/// harness: it has no peer origin.
#[test]
fn a_typed_prompt_quoting_a_reference_shows_nothing() {
    let typed = line(serde_json::json!({"type": "user", "userType": "external",
        "message": {"role": "user", "content": "Message from operator (delivery:d1, annotation:a1):\nwhat happened?"}}));
    assert!(shown(&typed, &["d1".to_owned()]).is_empty());
}

#[test]
fn a_large_record_continues_across_reads_and_respects_each_floor() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("s1.jsonl");
    append(&path, b"{}\n");
    let mut open = watches(&path);
    let message = format!(
        "{}\n{}\n\n{}",
        message_header("operator", "d1", "annotation:a1"),
        "x".repeat(300_000),
        message_header("operator", "d2", "annotation:a2")
    );
    append(&path, hook_context(&message).as_bytes());
    open.insert(
        "d2".into(),
        Watch {
            anchor: TranscriptOffset::before(&s1(), &path).unwrap(),
            channel: Channel::Hook,
            stopped_since: None,
        },
    );
    let mut scans = Transcripts::default();
    let mut hits = Vec::new();
    for _ in 0..2 {
        scans.observe(
            &s1(),
            &mut open,
            |_, _, _| false,
            |id, _| {
                hits.push(id.to_owned());
                true
            },
        );
    }
    assert_eq!(hits, ["d1"]);
}

/// A peer message that reached a running Claude Code turn is the
/// queued-command attachment the harness adds at the turn's next tool
/// result, from a verified peer; one from an unverified origin shows
/// nothing.
#[test]
fn a_running_turn_shows_an_inbox_message_as_its_attachment() {
    let ids = vec!["d1".to_owned()];
    let message = "Message from operator (delivery:d1, annotation:a1):\nrebase";
    let attachment = |origin: Value| {
        line(
            json!({"type": "attachment", "isSidechain": false, "sessionId": "s1",
            "attachment": {"type": "queued_command", "prompt": message,
                "commandMode": "prompt", "origin": origin}}),
        )
    };
    let verified = attachment(json!({"kind": "peer", "verifiedPeerPid": 4242, "body": message}));
    assert_eq!(shown(&verified, &ids), ["d1"]);
    let typed = attachment(json!({"kind": "human"}));
    assert!(shown(&typed, &ids).is_empty());
    let unverified = attachment(json!({"kind": "peer", "body": message}));
    assert!(shown(&unverified, &ids).is_empty());
}

/// A Codex thread took a queued submission when its rollout records the
/// completed user message item carrying the delivery as its client ID, on
/// that thread. The message text in a response item, or an item of another
/// thread, is no such evidence.
#[test]
fn a_codex_rollout_shows_the_queued_submission_a_turn_took() {
    let dir = tempfile::tempdir().unwrap();
    let thread = "01a00000-0000-7000-8000-000000000001";
    let session = SessionId::parse(&format!("codex:{thread}")).unwrap();
    let path = dir
        .path()
        .join(format!("rollout-2026-01-01T00-00-00-{thread}.jsonl"));
    append(
        &path,
        line(json!({"type": "session_meta", "payload": {"id": thread}})).as_bytes(),
    );
    let anchor = TranscriptOffset::before(&session, &path).unwrap();
    assert!(
        TranscriptOffset::before(&session, &dir.path().join("rollout-elsewhere.jsonl")).is_err()
    );
    let mut open = std::collections::BTreeMap::from([(
        "d1".to_owned(),
        Watch {
            anchor,
            channel: Channel::Inbox,
            stopped_since: None,
        },
    )]);
    let message = message_header("operator", "d1", "annotation:a1");
    let completed = |thread_id: &str| {
        line(
            json!({"type": "event_msg", "payload": {"type": "item_completed",
            "thread_id": thread_id, "turn_id": "t1",
            "item": {"type": "UserMessage", "id": "i1", "client_id": "d1",
                "content": [{"type": "text", "text": message}]}}}),
        )
    };
    append(
        &path,
        line(
            json!({"type": "response_item", "payload": {"type": "message", "role": "user",
            "content": [{"type": "input_text", "text": message}]}}),
        )
        .as_bytes(),
    );
    append(
        &path,
        completed("01a00000-0000-7000-8000-000000000002").as_bytes(),
    );
    let mut scans = Transcripts::default();
    let mut seen = Vec::new();
    scans.observe(
        &session,
        &mut open,
        |_, _, _| true,
        |id, offset| {
            seen.push((id.to_owned(), offset));
            true
        },
    );
    assert!(seen.is_empty(), "{seen:?}");
    let at = std::fs::metadata(&path).unwrap().len();
    append(&path, completed(thread).as_bytes());
    let progress = scans.observe(
        &session,
        &mut open,
        |_, _, _| true,
        |id, offset| {
            seen.push((id.to_owned(), offset));
            true
        },
    );
    assert_eq!(seen, [("d1".to_owned(), at)]);
    assert!(progress["d1"] == Progress::Seen);
}
