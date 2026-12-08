use super::*;
use serde_json::json;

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
        "content": [{"type": "text", "text": message}]}}),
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

/// A reference names one delivery: `delivery:r-1` is not shown by a text
/// naming `delivery:r-10`, nor by a longer word ending in `delivery`.
#[test]
fn a_reference_is_matched_as_a_whole_token() {
    assert!(names_delivery("see delivery:r-1, then", "r-1"));
    assert!(names_delivery("delivery:r-1\nnext", "r-1"));
    assert!(names_delivery("(delivery:r-1)", "r-1"));
    assert!(!names_delivery("see delivery:r-10, then", "r-1"));
    assert!(!names_delivery("redelivery:r-1", "r-1"));
    assert!(names_delivery("delivery:r-10 and delivery:r-1.", "r-1"));
}

fn note(transcript: &Path, offset: u64, ids: &[&str]) -> HandedOver {
    HandedOver {
        transcript: transcript.to_owned(),
        offset,
        deliveries: ids.iter().map(|id| (*id).to_owned()).collect(),
    }
}

/// A reference written before the hand-over is no evidence: the note reads
/// from where the transcript ended then.
#[test]
fn a_reference_before_the_hand_over_shows_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("s1.jsonl");
    let before = hook_context("an older note naming delivery:d1");
    std::fs::write(&path, &before).unwrap();
    let offset = before.len() as u64;
    let mut recorded = Vec::new();
    let kept = settle(vec![note(&path, offset, &["d1"])], transcript_after, |id| {
        recorded.push(id.to_owned());
        true
    });
    assert!(recorded.is_empty());
    assert_eq!(kept, [note(&path, offset, &["d1"])]);
}

/// A confirmation the daemon did not take is looked for again from the same
/// place, and recorded once it takes it; a transcript that cannot be read
/// now (not written yet) keeps the note as it is.
#[test]
fn an_unrecorded_confirmation_and_a_missing_transcript_keep_the_note() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("s1.jsonl");
    let missing = settle(vec![note(&path, 0, &["d1"])], transcript_after, |_| true);
    assert_eq!(missing, [note(&path, 0, &["d1"])]);
    let shown_line = hook_context("Message (delivery:d1, annotation:a1)");
    std::fs::write(&path, &shown_line).unwrap();
    let failed = settle(missing, transcript_after, |_| false);
    assert_eq!(
        failed,
        [note(&path, 0, &["d1"])],
        "the position stays before the line"
    );
    let mut recorded = Vec::new();
    let settled = settle(failed, transcript_after, |id| {
        recorded.push(id.to_owned());
        true
    });
    assert_eq!(recorded, ["d1"]);
    assert!(settled.is_empty());
}

/// A subagent whose file was not there at the hand-over is found under one
/// of its session's workflow directories once it appears.
#[test]
fn a_subagent_transcript_is_found_where_it_appears() {
    let dir = tempfile::tempdir().unwrap();
    let recorded = dir.path().join("s1/subagents/agent-a1.jsonl");
    assert_eq!(located(&recorded), recorded);
    let run = dir.path().join("s1/subagents/workflows/wf1");
    std::fs::create_dir_all(&run).unwrap();
    std::fs::write(run.join("agent-a1.jsonl"), "").unwrap();
    assert_eq!(located(&recorded), run.join("agent-a1.jsonl"));
}

/// A user item the harness wrote for the transcript only (a compaction
/// summary, a transcript-only record) shows nothing, even from a peer.
#[test]
fn transcript_only_user_records_show_nothing() {
    let ids = vec!["d1".to_owned()];
    for flag in ["isCompactSummary", "isVisibleInTranscriptOnly"] {
        let mut item = serde_json::json!({"type": "user", "origin": {"kind": "peer"},
            "message": {"role": "user", "content": "notes naming delivery:d1"}});
        item[flag] = serde_json::json!(true);
        assert!(shown(&line(item), &ids).is_empty(), "{flag}");
    }
}

/// A person's own prompt that quotes a reference is no insertion by the
/// harness: it has no peer origin.
#[test]
fn a_typed_prompt_quoting_a_reference_shows_nothing() {
    let typed = line(serde_json::json!({"type": "user", "userType": "external",
        "message": {"role": "user", "content": "what happened to delivery:d1?"}}));
    assert!(shown(&typed, &["d1".to_owned()]).is_empty());
}

/// An ID followed by `.` or `:` and more of a longer ID does not name the
/// shorter one.
#[test]
fn a_longer_dotted_or_colon_id_does_not_name_a_shorter_one() {
    assert!(!names_delivery("see delivery:r.1 now", "r"));
    assert!(!names_delivery("see delivery:r:1 now", "r"));
}
