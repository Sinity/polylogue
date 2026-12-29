use super::*;
use polylogue_model::live::{self, LiveFacts};
use serde_json::json;

const MIN: i64 = 60_000;

fn process(
    pid: i64,
    role: &str,
    argv: &[&str],
    ended: Option<i64>,
    call: Option<&str>,
) -> ProcessRow {
    ProcessRow {
        pid,
        parent_pid: Some(1),
        comm: Some("x".into()),
        argv: Some(argv.iter().map(|a| (*a).to_owned()).collect()),
        cwd: Some("/work/tide".into()),
        started_at: Some(MIN),
        ended_at: ended,
        role: role.into(),
        tool_call: call.map(str::to_owned),
        ended_by: ended.map(|_| "exit".into()),
        used: Err("not read here".into()),
    }
}

fn at(ms: i64) -> Timestamp {
    Timestamp::from_unix_ms(ms).unwrap()
}

fn outputs(card: LiveCard) -> (serde_json::Value, String) {
    use polylogue_model::read::{
        Format, HeaderKind, ItemKind, ReadDocument, ReadHeader, ReadItem, Source, View,
    };
    let target = "session:test:live";
    let document = ReadDocument {
        header: ReadHeader {
            target: target.into(),
            view: View::Live,
            title: ValueState::NotRecorded,
            kind: HeaderKind::Record {
                record_type: "session".into(),
            },
            figures: vec![],
            zone: None,
            snapshot: None,
            options: None,
        },
        items: vec![ReadItem {
            source: Source::record(target),
            kind: ItemKind::Card {
                card: Box::new(Card::Live(Box::new(card))),
            },
        }],
        footer: Default::default(),
    };
    let encode = |format| {
        let mut bytes = vec![];
        polylogue_render::encode_document(&document, format, Default::default(), &mut bytes)
            .unwrap();
        bytes
    };
    let mut json: serde_json::Value = serde_json::from_slice(&encode(Format::Json)).unwrap();
    (
        json["items"][0]["kind"]["card"].take(),
        String::from_utf8(encode(Format::Terminal)).unwrap(),
    )
}

/// The card carries the state, the wait, the open call and each process
/// with the instants they began, not with words for them.
#[test]
fn the_live_card_carries_states_and_instants() {
    let mut facts = LiveFacts::default();
    let hook = |extra: serde_json::Value| {
        let mut data = json!({"harness_pid": 10, "harness_start": 7, "boot_id": "b"});
        for (k, v) in extra.as_object().unwrap() {
            data[k] = v.clone();
        }
        data
    };
    for (event, minute, extra) in [
        ("hook_user_prompt_submit", 0, json!({})),
        (
            "hook_pre_tool_use",
            2,
            json!({"tool_name": "Bash", "tool_use_id": "t1"}),
        ),
        ("hook_permission_request", 3, json!({})),
        ("hook_task_claimed", 3, json!({"task": "tide-12"})),
    ] {
        live::apply_live_event(&mut facts, event, minute * MIN, &hook(extra));
    }
    let now = 10 * MIN;
    let card = observed(
        &LiveDetail {
            view: live::view(Some(&facts), None, now),
            facts,
            peers: vec!["codex:7c1e".into()],
            processes: vec![
                process(10, "harness", &["claude"], None, None),
                process(11, "child", &["cargo", "test"], None, Some("t1")),
                process(12, "child", &[], Some(4 * MIN), None),
            ],
        },
        at(now),
    );
    let used = json!({"state": "unavailable", "reason": "not read here"});
    let known = |value: &str| json!({"state": "value", "value": value});
    let (structured, terminal) = outputs(card);
    assert!(
        terminal.contains(
            "state waiting for 7m · waits on permission · call Bash for 8m · task tide-12"
        )
    );
    assert!(terminal.contains("cargo test · running for 9m · tool call t1 · in /work/tide · use unavailable (not read here)"));
    assert_eq!(
        structured,
        json!({
            "kind": "live",
            "at": at(now),
            "state": "waiting",
            "since": at(3 * MIN),
            "process_alive": true,
            "waiting_on": "permission",
            "call": {"tool": "Bash", "since": at(2 * MIN)},
            "task": known("tide-12"),
            "peers": ["codex:7c1e"],
            "processes": [
                {
                    "role": "harness", "pid": 10, "parent": 1, "command": known("claude"),
                    "started_at": at(MIN), "exit_seen": false, "cwd": "/work/tide", "used": used,
                },
                {
                    "role": "child", "pid": 11, "parent": 1, "command": known("cargo test"),
                    "started_at": at(MIN), "exit_seen": false, "tool_call": "t1",
                    "cwd": "/work/tide", "used": used,
                },
                {
                    "role": "child", "pid": 12, "parent": 1, "command": known("x"),
                    "started_at": at(MIN), "ended_at": at(4 * MIN), "exit_seen": true,
                    "cwd": "/work/tide", "used": used,
                },
            ],
        })
    );
}

/// Absent facts are left out or stated as unknown with their reason, and a
/// process the watcher stopped following is not said to have ended.
#[test]
fn the_live_card_states_what_is_absent() {
    let now = 10 * MIN;
    let mut detail = LiveDetail {
        view: live::view(None, None, now),
        facts: LiveFacts::default(),
        peers: vec![],
        processes: vec![ProcessRow {
            comm: None,
            ended_by: Some("harness_exited".into()),
            ..process(20, "child", &[], Some(4 * MIN), None)
        }],
    };
    detail.facts.harness_status = Some(live::HarnessStatus {
        word: "busy".into(),
        at: 0,
    });
    let card = observed(&detail, at(now));
    assert_eq!(card.state, LiveState::Unknown);
    assert_eq!(
        (card.since, card.process_alive, card.call.as_ref()),
        (None, None, None)
    );
    assert_eq!(card.harness_says.as_deref(), Some("busy"));
    let unknown = |reason: &str| ValueState::Unknown {
        reason: Some(reason.into()),
    };
    assert_eq!(card.task, unknown("no stated task"));
    assert_eq!(card.processes[0].command, unknown("no command recorded"));
    assert_eq!(card.processes[0].ended_at, Some(at(4 * MIN)));
    assert!(!card.processes[0].exit_seen);
    let (structured, terminal) = outputs(card);
    assert_eq!(structured["processes"][0]["exit_seen"], false);
    assert!(terminal.contains("unknown (no command recorded) · last watched 6m ago"));

    detail.facts = LiveFacts::default();
    detail.processes.clear();
    let (structured, terminal) = outputs(observed(&detail, at(now)));
    assert_eq!(structured["state"], "unknown");
    assert!(structured.get("call").is_none());
    assert!(terminal.contains("state unknown · waits on n/a · call unknown (no tool call open) · task unknown (no stated task)"));
}

/// A stale card carries when the process went.
#[test]
fn a_stale_card_carries_when_the_process_went() {
    let mut facts = LiveFacts::default();
    let data = json!({"harness_pid": 10, "harness_start": 7, "boot_id": "b"});
    live::apply_live_event(&mut facts, "hook_user_prompt_submit", 0, &data);
    live::apply_live_event(
        &mut facts,
        "process_root_gone",
        40 * MIN,
        &json!({"pid": 10, "start": 7, "boot_id": "b"}),
    );
    let now = 60 * MIN;
    let card = observed(
        &LiveDetail {
            view: live::view(Some(&facts), None, now),
            facts,
            peers: vec![],
            processes: vec![],
        },
        at(now),
    );
    assert_eq!(card.state, LiveState::Stale);
    assert_eq!(card.process_gone_at, Some(at(40 * MIN)));
}
