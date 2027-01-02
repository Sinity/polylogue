//! Readings through the real request path: logical sessions, fork and
//! spawn cards, context differences, the links tree and following.
use super::*;
use polylogue_model::read::{Card, HeaderKind, ItemKind, ReadOptions, ReadPage, View};
use serde_json::json;

fn line(value: serde_json::Value) -> String {
    format!("{value}\n")
}
fn user(uuid: &str, session: &str, at: &str, text: &str) -> String {
    line(json!({
        "type": "user", "uuid": uuid, "sessionId": session, "timestamp": at,
        "message": {"role": "user", "content": text}
    }))
}

/// A root with a spawned agent call and a continuation, the spawned agent
/// with a nested spawn of its own, a fork of the root, the continuation
/// itself, a session with a compaction, and one with a microcompaction.
pub(super) fn family(d: &test_daemon::TestDaemon) {
    let dir = d.home.join(".claude/projects/-p");
    let root = [
        user("r1", "root", "2026-03-01T10:00:00Z", "root question"),
        line(json!({
            "type": "assistant", "uuid": "r2", "parentUuid": "r1", "sessionId": "root",
            "timestamp": "2026-03-01T10:00:01Z",
            "message": {"id": "msg_r2", "role": "assistant", "stop_reason": "tool_use",
                "content": [{"type": "tool_use", "id": "call-1", "name": "Task",
                             "input": {"description": "check the parser", "prompt": "check it"}},
                            {"type": "tool_use", "id": "call-1b", "name": "Bash",
                             "input": {"command": "ls after the spawn"}}]}
        })),
        line(json!({
            "type": "user", "uuid": "r3", "parentUuid": "r2", "sessionId": "root",
            "timestamp": "2026-03-01T10:00:02Z",
            "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call-1", "content": "checked"}]},
            "toolUseResult": {"agentId": "x1"}
        })),
        line(json!({"type": "continued-in", "sessionId": "root", "continuedInSessionId": "cont"})),
    ]
    .concat();
    std::fs::write(dir.join("root.jsonl"), root).unwrap();
    let agents = dir.join("root/subagents");
    std::fs::create_dir_all(&agents).unwrap();
    let agent = [
        line(json!({
            "type": "user", "uuid": "a1", "sessionId": "root", "agentId": "x1", "isSidechain": true,
            "timestamp": "2026-03-01T10:00:01Z",
            "message": {"role": "user", "content": "do the subtask"}
        })),
        line(json!({
            "type": "assistant", "uuid": "a2", "parentUuid": "a1", "sessionId": "root",
            "agentId": "x1", "isSidechain": true, "timestamp": "2026-03-01T10:00:01Z",
            "message": {"id": "msg_a2", "role": "assistant", "stop_reason": "tool_use",
                "content": [{"type": "tool_use", "id": "call-2", "name": "Task",
                             "input": {"description": "nested check", "prompt": "nested"}}]}
        })),
        line(json!({
            "type": "user", "uuid": "a3", "parentUuid": "a2", "sessionId": "root",
            "agentId": "x1", "isSidechain": true, "timestamp": "2026-03-01T10:00:01Z",
            "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call-2", "content": "nested done"}]},
            "toolUseResult": {"agentId": "x2"}
        })),
    ]
    .concat();
    std::fs::write(agents.join("agent-x1.jsonl"), agent).unwrap();
    std::fs::write(
        agents.join("agent-x2.jsonl"),
        line(json!({
            "type": "user", "uuid": "n1", "sessionId": "root", "agentId": "x2", "isSidechain": true,
            "timestamp": "2026-03-01T10:00:01Z",
            "message": {"role": "user", "content": "the nested subtask"}
        })),
    )
    .unwrap();
    std::fs::write(
        dir.join("cont.jsonl"),
        user(
            "c1",
            "cont",
            "2026-03-01T11:00:00Z",
            "continuation question",
        ),
    )
    .unwrap();
    std::fs::write(
        dir.join("fork.jsonl"),
        [
            line(json!({
                "type": "user", "uuid": "fork-copy", "sessionId": "fork", "timestamp": "2026-03-01T10:00:00Z",
                "message": {"role": "user", "content": "root question"},
                "forkedFrom": {"sessionId": "root", "messageUuid": "r1"}
            })),
            user("f1", "fork", "2026-03-01T12:00:00Z", "forked question"),
        ]
        .concat(),
    )
    .unwrap();
    let compacted = [
        user("m1", "cmp", "2026-03-01T13:00:00Z", "before compaction"),
        line(json!({
            "type": "system", "subtype": "compact_boundary", "uuid": "b1", "sessionId": "cmp",
            "logicalParentUuid": "m1", "timestamp": "2026-03-01T13:00:01Z",
            "compactMetadata": {"trigger": "auto", "preTokens": 182000}
        })),
        line(json!({
            "type": "user", "uuid": "s1", "sessionId": "cmp", "isCompactSummary": true,
            "timestamp": "2026-03-01T13:00:02Z",
            "message": {"role": "user", "content": "summary of the earlier work"}
        })),
        user("m2", "cmp", "2026-03-01T13:00:03Z", "after compaction"),
    ]
    .concat();
    std::fs::write(dir.join("cmp.jsonl"), compacted).unwrap();
    let micro = [
        user(
            "u1",
            "micro",
            "2026-03-01T14:00:00Z",
            "before microcompaction",
        ),
        line(json!({
            "type": "assistant", "uuid": "u2", "parentUuid": "u1", "sessionId": "micro",
            "timestamp": "2026-03-01T14:00:01Z",
            "message": {"id": "msg_u2", "role": "assistant", "stop_reason": "tool_use",
                "content": [{"type": "tool_use", "id": "call-m", "name": "Bash",
                             "input": {"command": "ls"}}]}
        })),
        line(json!({
            "type": "user", "uuid": "u3", "parentUuid": "u2", "sessionId": "micro",
            "timestamp": "2026-03-01T14:00:02Z",
            "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call-m", "content": "cleared listing"}]}
        })),
        line(json!({
            "type": "system", "subtype": "microcompact_boundary", "uuid": "u4", "parentUuid": "u3",
            "sessionId": "micro", "timestamp": "2026-03-01T14:00:03Z",
            "content": "Context microcompacted",
            "microcompactMetadata": {"trigger": "auto", "preTokens": 100, "tokensSaved": 50,
                "compactedToolIds": ["call-m"], "clearedAttachmentUUIDs": []}
        })),
        user(
            "u5",
            "micro",
            "2026-03-01T14:00:04Z",
            "after microcompaction",
        ),
    ]
    .concat();
    std::fs::write(dir.join("micro.jsonl"), micro).unwrap();
    d.wait_for(|status| {
        status["store"]["sessions_physical"] == 8 && status["store"]["search_pending"] == 0
    });
}

fn read(d: &test_daemon::TestDaemon, target: &str, options: ReadOptions) -> ReadPage {
    let response = (crate::test_daemon::read_call(polylogue_reading::ReadRequest {
        start: Default::default(),
        references: None,
        accepted_question: None,
        fixed_run: None,
        target: target.into(),
        options,
        delivery: polylogue_model::read::ReadDelivery::Page,
        format: polylogue_model::read::Format::Json,
        budget: polylogue_model::read::ReadBudget::Tokens(100_000),
        alternates: Vec::new(),
        cursor: None,
    }))
    .answer(&d.daemon);
    crate::test_answers::read(response)
}

fn texts(page: &ReadPage) -> Vec<String> {
    page.document
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            ItemKind::Text { text } => Some(text.clone()),
            ItemKind::Indicator { text, .. } => Some(text.clone()),
            ItemKind::Omission { why, .. } => Some(why.clone()),
            _ => None,
        })
        .collect()
}

fn cards(page: &ReadPage) -> Vec<&Card> {
    page.document
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            ItemKind::Card { card } => Some(card.as_ref()),
            _ => None,
        })
        .collect()
}

#[test]
fn a_logical_read_follows_the_root_with_its_continuation() {
    let d = test_daemon::start("placeholder");
    family(&d);
    let logical = texts(&read(&d, "root:claude-code:root", ReadOptions::default()));
    let root = logical
        .iter()
        .position(|text| text == "root question")
        .unwrap();
    let continues = logical
        .iter()
        .position(|text| text.starts_with("continues claude-code:root"))
        .expect("a continues line");
    let continued = logical
        .iter()
        .position(|text| text == "continuation question")
        .expect("the continuation's message");
    assert!(root < continues && continues < continued, "{logical:?}");
}

#[test]
fn forks_and_spawns_are_cards_at_their_branch_point_and_call() {
    let d = test_daemon::start("placeholder");
    family(&d);
    let page = read(&d, "session:claude-code:root", ReadOptions::default());
    let shown = cards(&page);
    assert!(shown.iter().any(|card| matches!(card,
        Card::Delegation { card } if card.child == "session:claude-code:agent-x1"
            && card.objective.value().map(String::as_str) == Some("check the parser"))));
    assert!(shown.iter().any(|card| matches!(card,
        Card::Session { session, .. } if session.id.to_string() == "claude-code:fork")));
    let hidden = read(
        &d,
        "session:claude-code:root",
        ReadOptions {
            hide: vec!["spawns".into()],
            ..ReadOptions::default()
        },
    );
    assert!(
        !cards(&hidden)
            .iter()
            .any(|card| matches!(card, Card::Delegation { .. }))
    );
}

#[test]
fn the_context_view_and_its_difference_across_a_compaction() {
    let d = test_daemon::start("placeholder");
    family(&d);
    let context = texts(&read(
        &d,
        "session:claude-code:cmp",
        ReadOptions {
            view: View::Context,
            ..ReadOptions::default()
        },
    ));
    assert!(
        context.iter().any(|text| text == "after compaction"),
        "{context:?}"
    );
    assert!(
        !context.iter().any(|text| text == "before compaction"),
        "{context:?}"
    );
    assert!(
        context.iter().any(|text| text == "removed from context"),
        "{context:?}"
    );
    let diff_page = read(
        &d,
        "session:claude-code:cmp",
        ReadOptions {
            view: View::Context,
            diff: Some("compaction".into()),
            ..ReadOptions::default()
        },
    );
    let difference = texts(&diff_page);
    let mut bytes = Vec::new();
    polylogue_render::encode_document(
        &diff_page.document,
        polylogue_model::read::Format::Terminal,
        Default::default(),
        &mut bytes,
    )
    .unwrap();
    let rendered = String::from_utf8(bytes).unwrap();
    let removed: Vec<_> = rendered
        .lines()
        .filter(|line| {
            line.contains("left the context between the two places")
                && line.contains("message:claude-code:m1")
        })
        .collect();
    assert_eq!(removed.len(), 1, "{rendered}");
    for evidence in ["human", "2026-03-01T13:00:00Z", "before compaction"] {
        assert!(removed[0].contains(evidence), "{rendered}");
    }
    assert!(
        difference.iter().any(|text| text == "after compaction"),
        "{difference:?}"
    );
    assert!(
        !difference.iter().any(|text| text == "before compaction"),
        "{difference:?}"
    );
}

#[test]
fn the_links_view_is_a_tree_from_the_root_with_the_seed_marked() {
    let d = test_daemon::start("placeholder");
    family(&d);
    let page = read(
        &d,
        "session:claude-code:cont",
        ReadOptions {
            view: View::Tree,
            ..ReadOptions::default()
        },
    );
    let nodes: Vec<(String, bool)> = cards(&page)
        .into_iter()
        .filter_map(|card| match card {
            Card::LinkNode {
                reference, asked, ..
            } => Some((reference.clone(), *asked)),
            _ => None,
        })
        .collect();
    assert_eq!(
        nodes.first().map(|(node, _)| node.as_str()),
        Some("session:claude-code:root")
    );
    for expected in [
        "session:claude-code:cont",
        "session:claude-code:fork",
        "session:claude-code:agent-x1",
    ] {
        assert_eq!(
            nodes.iter().filter(|(node, _)| node == expected).count(),
            1,
            "{expected} once in {nodes:?}"
        );
    }
    assert_eq!(
        nodes
            .iter()
            .filter(|(_, asked)| *asked)
            .map(|(node, _)| node.as_str())
            .collect::<Vec<_>>(),
        ["session:claude-code:cont"]
    );
}

#[test]
fn the_last_page_follows_what_the_session_appends() {
    use crate::protocol::status::{Answer as Status, Arguments as StatusArguments};
    use crate::test_daemon::Call;
    use std::io::Write;

    let d = test_daemon::start("placeholder");
    family(&d);
    // One page holds the whole session, so it is the last.
    let last = read(&d, "session:claude-code:cont", ReadOptions::default());
    assert!(
        texts(&last)
            .iter()
            .any(|text| text == "continuation question")
    );
    let follow = last.document.footer.follow.expect("a follow call");
    let status = |arguments: StatusArguments| -> Status {
        let mut call = Call::new("status", serde_json::to_value(arguments).unwrap());
        call.request.deadline = command_surface::Deadline::None;
        let value = crate::protocol::into_value(call.answer(&d.daemon)).unwrap();
        serde_json::from_value(value).unwrap()
    };
    let mut changes = status(StatusArguments::default()).changes;
    let path = d.home.join(".claude/projects/-p/cont.jsonl");
    std::fs::OpenOptions::new()
        .append(true)
        .open(path)
        .unwrap()
        .write_all(user("c2", "cont", "2026-03-01T11:00:05Z", "appended question").as_bytes())
        .unwrap();

    // Another input's commit can advance status before this message is
    // indexed, and a wait that began before the line was stored does not
    // wait for it.
    let session = polylogue_model::SessionId::parse("claude-code:cont").unwrap();
    let message = polylogue_model::MessageId::parse("claude-code:c2").unwrap();
    loop {
        let current = status(StatusArguments {
            wait: Some("1m".into()),
            after_changes: Some(changes),
            ..StatusArguments::default()
        });
        assert!(current.changes > changes, "{current:?}");
        changes = current.changes;

        let reader = d.daemon.reads.reader().unwrap();
        if reader.message_session(&message).unwrap().as_ref() == Some(&session) {
            break;
        }
    }
    let call = Call::from_request(&follow.request);
    let response = call.answer(&d.daemon);
    let page = crate::test_answers::read(response);
    assert_eq!(texts(&page), ["appended question"]);
}

#[test]
fn a_logical_read_has_the_logical_header_and_physical_reads_the_root_alone() {
    let d = test_daemon::start("placeholder");
    family(&d);
    let logical = read(&d, "root:claude-code:root", ReadOptions::default());
    let HeaderKind::Logical {
        root,
        physical_sessions,
        own_messages,
        inherited_messages,
    } = &logical.document.header.kind
    else {
        panic!("{:?}", logical.document.header.kind)
    };
    assert_eq!(root.to_string(), "claude-code:root");
    assert_eq!(
        physical_sessions
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        ["claude-code:root", "claude-code:cont"]
    );
    assert_eq!(own_messages.value(), Some(&4));
    assert_eq!(inherited_messages.value(), Some(&0));
    let physical = read(
        &d,
        "root:claude-code:root",
        ReadOptions {
            physical: true,
            ..ReadOptions::default()
        },
    );
    assert!(matches!(
        physical.document.header.kind,
        HeaderKind::Session { .. }
    ));
    let texts = texts(&physical);
    assert!(texts.iter().any(|text| text == "root question"));
    assert!(!texts.iter().any(|text| text == "continuation question"));
}

/// Spawned sessions inline at their call, each after its card, to the
/// asked depth; below it they stay cards.
#[test]
fn spawns_read_inline_at_their_call_to_the_asked_depth() {
    let d = test_daemon::start("placeholder");
    family(&d);
    let carded = texts(&read(
        &d,
        "session:claude-code:root",
        ReadOptions::default(),
    ));
    assert!(!carded.iter().any(|text| text == "do the subtask"));
    let one = read(
        &d,
        "session:claude-code:root",
        ReadOptions {
            show: vec!["spawns:1".into()],
            ..ReadOptions::default()
        },
    );
    let one_texts = texts(&one);
    let prompt = one_texts
        .iter()
        .position(|text| text == "root question")
        .expect("the root's question");
    let subtask = one_texts
        .iter()
        .position(|text| text == "do the subtask")
        .expect("the spawned session inline");
    assert!(prompt < subtask, "{one_texts:?}");
    assert!(!one_texts.iter().any(|text| text == "the nested subtask"));
    let card_at = one
        .document
        .items
        .iter()
        .position(|item| matches!(&item.kind, ItemKind::Card { card }
            if matches!(card.as_ref(), Card::Delegation { card } if card.child == "session:claude-code:agent-x1")))
        .expect("the delegation card");
    let subtask_at = one
        .document
        .items
        .iter()
        .position(|item| matches!(&item.kind, ItemKind::Text { text } if text == "do the subtask"))
        .unwrap();
    assert!(card_at < subtask_at, "the card heads the inline reading");
    // The child sits at its call, inside the spawning message: before the
    // message's next call and before the result message.
    let position = |needle: &str| {
        one.document
            .items
            .iter()
            .position(|item| serde_json::to_string(item).unwrap().contains(needle))
            .unwrap_or_else(|| panic!("{needle} in the reading"))
    };
    assert!(subtask_at < position("ls after the spawn"));
    assert!(subtask_at < position("message:claude-code:r3"));
    // The split message is laid out once.
    let headers: Vec<&str> = one
        .document
        .items
        .iter()
        .filter(|item| matches!(item.kind, ItemKind::MessageHeader { .. }))
        .map(|item| item.source.reference.as_str())
        .collect();
    let mut distinct = headers.clone();
    distinct.sort_unstable();
    distinct.dedup();
    assert_eq!(headers.len(), distinct.len(), "{headers:?}");
    let calls = one
        .document
        .items
        .iter()
        .filter(|item| {
            serde_json::to_string(item)
                .unwrap()
                .contains("ls after the spawn")
        })
        .count();
    assert_eq!(calls, 1);
    assert!(
        cards(&one).iter().any(|card| matches!(card,
            Card::Delegation { card } if card.child == "session:claude-code:agent-x2")),
        "a spawn below the depth stays a card"
    );
    let full = texts(&read(
        &d,
        "session:claude-code:root",
        ReadOptions {
            show: vec!["spawns:full".into()],
            ..ReadOptions::default()
        },
    ));
    let nested = full
        .iter()
        .position(|text| text == "the nested subtask")
        .expect("every level inline");
    let subtask = full
        .iter()
        .position(|text| text == "do the subtask")
        .unwrap();
    assert!(subtask < nested, "{full:?}");
}

/// The dialogue view hides the spawning call, so a cut after it leaves its
/// message header with no shown block before the child; the header stays.
#[test]
fn a_spawn_cut_keeps_its_header() {
    let d = test_daemon::start("placeholder");
    let dir = d.home.join(".claude/projects/-p");
    let root = [
        user("s1", "spawner", "2026-03-01T10:00:00Z", "spawner question"),
        line(json!({
            "type": "assistant", "uuid": "s2", "parentUuid": "s1", "sessionId": "spawner",
            "timestamp": "2026-03-01T10:00:01Z",
            "message": {"id": "msg_s2", "role": "assistant", "stop_reason": "tool_use",
                "content": [{"type": "tool_use", "id": "call-s", "name": "Task",
                             "input": {"description": "check", "prompt": "check it"}},
                            {"type": "text", "text": "spawned a checker"}]}
        })),
        line(json!({
            "type": "user", "uuid": "s3", "parentUuid": "s2", "sessionId": "spawner",
            "timestamp": "2026-03-01T10:00:02Z",
            "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call-s", "content": "checked"}]},
            "toolUseResult": {"agentId": "y1"}
        })),
        line(json!({
            "type": "assistant", "uuid": "s4", "parentUuid": "s3", "sessionId": "spawner",
            "timestamp": "2026-03-01T10:00:03Z",
            "message": {"id": "msg_s4", "role": "assistant", "content": "check completed"}
        })),
        line(json!({
            "type": "user", "uuid": "s5", "parentUuid": "s4", "sessionId": "spawner",
            "timestamp": "2026-03-01T10:00:04Z",
            "message": {"role": "user", "content": "what next?"}
        })),
    ]
    .concat();
    std::fs::write(dir.join("spawner.jsonl"), root).unwrap();
    let agents = dir.join("spawner/subagents");
    std::fs::create_dir_all(&agents).unwrap();
    std::fs::write(
        agents.join("agent-y1.jsonl"),
        line(json!({
            "type": "user", "uuid": "b1", "sessionId": "spawner", "agentId": "y1", "isSidechain": true,
            "timestamp": "2026-03-01T10:00:01Z",
            "message": {"role": "user", "content": "do the subtask"}
        })),
    )
    .unwrap();
    let spawner = polylogue_model::SessionId::parse("claude-code:spawner").unwrap();
    let inline = || ReadOptions {
        view: View::Dialogue,
        show: vec!["spawns:1".into()],
        ..ReadOptions::default()
    };
    d.wait_for(|status| {
        status["caught_up"] == true
            && d.daemon
                .reads
                .reader()
                .unwrap()
                .session(&spawner)
                .unwrap()
                .is_some()
            && texts(&read(&d, "session:claude-code:spawner", inline()))
                .iter()
                .any(|text| text == "do the subtask")
    });
    check_spawn_windows(&d);
    let page = read(&d, "session:claude-code:spawner", inline());
    let place = |wanted: &dyn Fn(&ItemKind) -> bool| {
        page.document
            .items
            .iter()
            .position(|item| wanted(&item.kind))
            .expect("item in the reading")
    };
    let spawner = page
        .document
        .items
        .iter()
        .position(|item| {
            matches!(item.kind, ItemKind::MessageHeader { .. })
                && item.source.reference == "message:claude-code:s2"
        })
        .expect("the spawning message keeps its header");
    let child = place(&|kind| matches!(kind, ItemKind::Text { text } if text == "do the subtask"));
    let after =
        place(&|kind| matches!(kind, ItemKind::Text { text } if text == "spawned a checker"));
    let delegation = place(&|kind| {
        matches!(kind, ItemKind::Card { card }
        if matches!(card.as_ref(), Card::Delegation { card } if card.child == "session:claude-code:agent-y1"))
    });
    assert!(spawner < delegation && delegation < child && child < after);
    assert_eq!(
        cards(&page)
            .iter()
            .filter(|card| matches!(card, Card::Delegation { .. }))
            .count(),
        1
    );
}

/// The hidden call belongs to the second message. It can move before
/// the text of that message, but never out of an omitted prefix or gap.
fn check_spawn_windows(d: &test_daemon::TestDaemon) {
    use crate::test_daemon::Call;
    use polylogue_model::read::ReadBudget;
    use polylogue_testkit::read::Items;
    let target = "session:claude-code:spawner";
    let dialogue = read(
        d,
        target,
        ReadOptions {
            view: View::Dialogue,
            ..ReadOptions::default()
        },
    );
    assert!(
        !cards(&dialogue)
            .iter()
            .any(|card| matches!(card, Card::Delegation { .. }))
    );
    assert!(texts(&dialogue).iter().any(|text| text == "what next?"));
    for (first, last, expected) in [(None, 2, 0), (Some(1), 2, 0), (Some(2), 1, 1)] {
        let options = ReadOptions {
            view: View::Dialogue,
            show: vec!["spawns:card".into()],
            first,
            last: Some(last),
            ..ReadOptions::default()
        };
        let whole = read(d, target, options.clone());
        assert_eq!(
            cards(&whole)
                .iter()
                .filter(|card| matches!(card, Card::Delegation { .. }))
                .count(),
            expected,
            "{first:?} + {last}"
        );
        assert!(texts(&whole).iter().any(|text| text == "what next?"));
        let mut request = polylogue_reading::ReadRequest::new(target, options);
        request.budget = ReadBudget::Tokens(32);
        let page = |call: Call| crate::test_answers::read(call.answer(&d.daemon));
        let mut current = page(crate::test_daemon::read_call(request));
        let mut forward = Items::default();
        loop {
            forward.extend(&current.document.items);
            let Some(next) = current.document.footer.next.as_ref() else {
                break;
            };
            current = page(Call::from_request(&next.request));
        }
        assert_eq!(forward.finish(), whole.document.items);
        let mut pages = vec![current];
        while let Some(previous) = &pages.last().unwrap().document.footer.previous {
            pages.push(page(Call::from_request(&previous.request)));
        }
        assert!(pages.len() > 1);
        let mut reverse = Items::default();
        for page in pages.iter().rev() {
            reverse.extend(&page.document.items);
        }
        assert_eq!(reverse.finish(), whole.document.items);
    }
}

#[test]
fn a_microcompaction_removes_its_results_from_the_context_view() {
    let d = test_daemon::start("placeholder");
    family(&d);
    let shown = |view| {
        let page = read(
            &d,
            "session:claude-code:micro",
            ReadOptions {
                view,
                show: vec!["tools:100".into()],
                ..ReadOptions::default()
            },
        );
        serde_json::to_string(&page.document.items).unwrap()
    };
    let transcript = shown(View::Transcript);
    assert!(transcript.contains("cleared listing"), "{transcript}");
    let context = shown(View::Context);
    assert!(!context.contains("cleared listing"), "{context}");
    assert!(context.contains("after microcompaction"), "{context}");
    assert!(context.contains("before microcompaction"), "{context}");
}

/// Model replies without reported usage before and after a microcompaction
/// and a compaction: each one's context meter estimate must equal the sum
/// over what `context_at` finds in context there, computed from the whole
/// index.
#[test]
fn the_context_meter_estimates_from_stored_sums_what_context_at_computes() {
    let d = test_daemon::start("placeholder");
    let reply = |uuid: &str, parent: &str, at: &str, content: serde_json::Value| {
        line(json!({
            "type": "assistant", "uuid": uuid, "parentUuid": parent, "sessionId": "meter",
            "timestamp": at,
            "message": {"id": format!("msg_{uuid}"), "role": "assistant", "content": content}
        }))
    };
    let session = [
        user("p1", "meter", "2026-03-02T10:00:00Z", "first prompt"),
        reply(
            "a1",
            "p1",
            "2026-03-02T10:00:01Z",
            json!([{"type": "tool_use", "id": "call-x", "name": "Bash", "input": {"command": "ls"}}]),
        ),
        line(json!({
            "type": "user", "uuid": "r1", "parentUuid": "a1", "sessionId": "meter",
            "timestamp": "2026-03-02T10:00:02Z",
            "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call-x", "content": "a long listing ".repeat(40)}]}
        })),
        reply("a2", "r1", "2026-03-02T10:00:03Z", json!([{"type": "text", "text": "seen the listing"}])),
        line(json!({
            "type": "system", "subtype": "microcompact_boundary", "uuid": "c1", "parentUuid": "a2",
            "sessionId": "meter", "timestamp": "2026-03-02T10:00:04Z",
            "content": "Context microcompacted",
            "microcompactMetadata": {"trigger": "auto", "preTokens": 100, "tokensSaved": 50,
                "compactedToolIds": ["call-x"], "clearedAttachmentUUIDs": []}
        })),
        reply("a3", "c1", "2026-03-02T10:00:05Z", json!([{"type": "text", "text": "after the clearing"}])),
        line(json!({
            "type": "system", "subtype": "compact_boundary", "uuid": "b1", "sessionId": "meter",
            "logicalParentUuid": "a3", "timestamp": "2026-03-02T10:00:06Z",
            "compactMetadata": {"trigger": "auto", "preTokens": 9000}
        })),
        line(json!({
            "type": "user", "uuid": "s1", "sessionId": "meter", "isCompactSummary": true,
            "timestamp": "2026-03-02T10:00:07Z",
            "message": {"role": "user", "content": "summary of the work so far"}
        })),
        reply("a4", "s1", "2026-03-02T10:00:08Z", json!([{"type": "text", "text": "after compaction"}])),
    ]
    .concat();
    std::fs::write(d.home.join(".claude/projects/-p/meter.jsonl"), session).unwrap();
    d.wait_for(|status| {
        status["store"]["sessions_physical"] == 2 && status["store"]["search_pending"] == 0
    });
    let page = read(
        &d,
        "session:claude-code:meter",
        ReadOptions {
            show: vec!["context".into()],
            ..ReadOptions::default()
        },
    );
    // The oracle: the whole index and the model's context function.
    let reader = d.daemon.reads.reader().unwrap();
    let session = polylogue_model::SessionId::parse("claude-code:meter").unwrap();
    let index = reader.item_index(&session).unwrap().unwrap();
    let parts = [polylogue_model::read::CompositionPart {
        session,
        start: 0,
        end: index.entries.len(),
        inherited: false,
        inherited_branch: None,
        joined_by: None,
    }];
    let mut meters = Vec::new();
    for item in &page.document.items {
        let ItemKind::MessageHeader { header } = &item.kind else {
            continue;
        };
        let Some(context) = &header.context else {
            continue;
        };
        let message = polylogue_model::MessageId::parse(
            item.source.reference.strip_prefix("message:").unwrap(),
        )
        .unwrap();
        let at = index
            .entries
            .iter()
            .position(|entry| entry.key == polylogue_model::read::EntryKey::header(&message))
            .unwrap();
        let members = polylogue_model::read::context_at(
            &parts,
            |_| &index.entries,
            polylogue_model::read::CompositionPlace { part: 0, entry: at },
        )
        .members;
        let expected: u64 = members
            .iter()
            .map(|place| index.entries[place.entry].tokens_full)
            .sum();
        assert_eq!(
            context,
            &polylogue_model::read::ValueState::Inferred { value: expected },
            "{message}"
        );
        meters.push(expected);
    }
    // Four replies; the clearing and the compaction each lower the estimate.
    assert_eq!(meters.len(), 4, "{meters:?}");
    assert!(meters[2] < meters[1] && meters[3] < meters[2], "{meters:?}");
}

/// The model was told that the command runs. That it failed came in a notice
/// of its own.
#[test]
fn the_context_view_shows_a_background_call_as_the_model_was_answered() {
    let d = test_daemon::start("placeholder");
    let at = |second| format!("2026-03-01T10:00:{second:02}Z");
    let session = [
        user("b1", "back", &at(0), "build it"),
        line(json!({
            "type": "assistant", "uuid": "b2", "parentUuid": "b1", "sessionId": "back", "timestamp": at(1),
            "message": {"id": "msg_b2", "role": "assistant", "stop_reason": "tool_use",
                "content": [{"type": "tool_use", "id": "call-b", "name": "Bash",
                             "input": {"command": "make all", "run_in_background": true}}]}
        })),
        line(json!({
            "type": "user", "uuid": "b3", "parentUuid": "b2", "sessionId": "back", "timestamp": at(2),
            "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call-b",
                 "content": "Command running in background with ID: bg7"}]},
            "toolUseResult": {"backgroundTaskId": "bg7"}
        })),
        line(json!({
            "type": "queue-operation", "operation": "enqueue", "sessionId": "back", "timestamp": at(40),
            "content": "<task-notification>\n<task-id>bg7</task-id>\n<tool-use-id>call-b</tool-use-id>\n\
                        <status>failed</status>\n\
                        <summary>Background command \"make all\" failed with exit code 7</summary>\n\
                        </task-notification>"
        })),
    ]
    .concat();
    std::fs::write(d.home.join(".claude/projects/-p/back.jsonl"), session).unwrap();
    d.wait_for(|status| status["store"]["sessions_physical"] == 2);
    let call = |view| {
        let options = ReadOptions {
            view,
            ..ReadOptions::default()
        };
        let page = read(&d, "session:claude-code:back", options);
        page.document
            .items
            .into_iter()
            .find_map(|item| match item.kind {
                ItemKind::Call { call } => Some(call),
                _ => None,
            })
            .expect("the call is shown")
    };
    assert_eq!(call(View::Transcript).exit, Some(7));
    let answered = call(View::Context);
    assert_eq!(answered.exit, None);
    assert_ne!(answered.outcome, call(View::Transcript).outcome);
}

#[test]
fn selected_message_context_keeps_its_prefix_and_existing_parent_branch_cut() {
    let d = test_daemon::start("placeholder");
    family(&d);
    let position = d.daemon.reads.reader().unwrap().read_position().unwrap();
    let options = ReadOptions {
        view: View::Context,
        at: Some(polylogue_model::read::ReadAt::try_from(position.to_string()).unwrap()),
        ..ReadOptions::default()
    };
    let headers = |page: &ReadPage| {
        page.document
            .items
            .iter()
            .filter_map(|item| match &item.kind {
                ItemKind::MessageHeader { .. } => Some(item.source.reference.clone()),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    let context = read(&d, "message:claude-code:r2", options.clone());
    assert_eq!(
        headers(&context),
        ["message:claude-code:r1", "message:claude-code:r2"]
    );
    assert!(texts(&context).iter().any(|text| text == "root question"));
    for excluded in [
        "continuation question",
        "forked question",
        "do the subtask",
        "the nested subtask",
    ] {
        assert!(!texts(&context).iter().any(|text| text == excluded));
    }
    let fork = read(&d, "message:claude-code:f1", options);
    assert_eq!(
        headers(&fork),
        ["message:claude-code:r1", "message:claude-code:f1"]
    );
    let around = read(
        &d,
        "message:claude-code:r2",
        ReadOptions {
            view: View::Context,
            around: Some(1),
            ..ReadOptions::default()
        },
    );
    assert_eq!(
        headers(&around),
        [
            "message:claude-code:r1",
            "message:claude-code:r2",
            "message:claude-code:r3"
        ]
    );
    // Transcript message ranges keep their original one-message meaning.
    let transcript = read(&d, "message:claude-code:r2", ReadOptions::default());
    assert_eq!(headers(&transcript), ["message:claude-code:r2"]);
    assert!(
        !texts(&transcript)
            .iter()
            .any(|text| text == "root question")
    );
}

#[test]
fn finite_context_streams_use_the_same_lineage_compaction_and_tool_projection_as_pages() {
    let d = test_daemon::start("placeholder");
    family(&d);
    for (target, diff, around) in [
        ("root:claude-code:root", None, None),
        ("message:claude-code:r2", None, None),
        ("message:claude-code:f1", None, None),
        ("message:claude-code:r2", None, Some(1)),
        ("session:claude-code:cmp", None, None),
        ("session:claude-code:cmp", Some("compaction"), None),
        ("session:claude-code:micro", None, None),
    ] {
        let options = ReadOptions {
            view: View::Context,
            show: vec!["tools:100".into()],
            diff: diff.map(str::to_owned),
            around,
            ..Default::default()
        };
        let expected = read(&d, target, options.clone());
        let (items, originals, _) =
            super::read_annotations::context_stream(&d.daemon, target, options);
        assert_eq!(
            items, expected.document.items,
            "{target}, {diff:?}, {around:?}"
        );
        for original in &originals {
            if let polylogue_model::bundle::Record::Message(message) = original {
                message.validate().unwrap();
            }
        }
        let encoded = serde_json::to_string(&originals).unwrap();
        if target == "session:claude-code:micro" {
            assert!(
                !encoded.contains("cleared listing"),
                "evicted blocks must also be absent from original frames: {encoded}"
            );
        }
        if target == "session:claude-code:cmp" && diff.is_none() {
            assert!(!encoded.contains("before compaction"), "{encoded}");
        }
    }
}

#[test]
fn a_context_stream_crosses_entry_windows_without_duplicating_its_source_message() {
    let d = test_daemon::start_with_sources_and_workers(
        "placeholder",
        &|home| {
            let blocks: Vec<_> = (0..40)
                .map(|i| json!({"type":"text","text":format!("neutral block {i}")}))
                .collect();
            std::fs::write(home.join(".claude/projects/-p/wide.jsonl"), line(json!({
            "type":"assistant", "uuid":"wide", "sessionId":"wide", "timestamp":"2026-03-01T10:00:00Z",
            "message":{"id":"msg_wide", "role":"assistant", "stop_reason":"end_turn", "content":blocks}
        }))).unwrap();
        },
        1,
        1,
    );
    let options = ReadOptions {
        view: View::Context,
        ..Default::default()
    };
    let expected = read(&d, "session:claude-code:wide", options.clone());
    assert!(
        expected.document.items.len() > 32,
        "the fixture crosses two entry windows"
    );
    let before = polylogue_store::items::entries_decoded();
    let (items, originals, complete) =
        super::read_annotations::context_stream(&d.daemon, "session:claude-code:wide", options);
    let decoded = polylogue_store::items::entries_decoded() - before;
    assert!(decoded < 10 * 40, "decoded {decoded} entries for 40 blocks");
    assert_eq!(items, expected.document.items);
    assert_eq!(complete.counts.messages, 1);
    let messages: Vec<_> = originals
        .iter()
        .filter_map(|record| match record {
            polylogue_model::bundle::Record::Message(message) => Some(message),
            _ => None,
        })
        .collect();
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].block_count, 40);
    assert_eq!(messages[0].block_ordinals, (0..40).collect::<Vec<u64>>());
    messages[0].validate().unwrap();
}

#[test]
fn context_result_data_and_attachments_survive_entry_windows_and_page_boundaries_once() {
    use polylogue_model::read::Expansion;
    let d = test_daemon::start_with_sources_and_workers(
        "placeholder",
        &|home| {
            let mut blocks =
                vec![json!({"type":"tool_use","id":"capture-1","name":"capture","input":{}})];
            blocks.extend(
                (0..20).map(
                    |i| json!({"type":"text","text":format!("neutral intervening block {i}")}),
                ),
            );
            let call = line(json!({
                "type":"assistant","uuid":"capture-call","sessionId":"capture","timestamp":"2026-03-01T10:00:00Z",
                "message":{"id":"msg_capture","role":"assistant","stop_reason":"tool_use","content":blocks}
            }));
            let result = line(json!({
                "type":"user","uuid":"capture-result","parentUuid":"capture-call","sessionId":"capture","timestamp":"2026-03-01T10:00:01Z",
                "message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"capture-1","content":[
                    {"type":"text","text":"neutral paired output"},
                    {"type":"document","source":{"type":"base64","media_type":"application/octet-stream","data":"YWJj"}}
                ]}]}, "toolUseResult":{"status":"complete"}
            }));
            std::fs::write(
                home.join(".claude/projects/-p/capture.jsonl"),
                call + &result,
            )
            .unwrap();
        },
        2,
        1,
    );
    for tools in [Expansion::Full, Expansion::Collapsed, Expansion::None] {
        let (show, hide) = match tools {
            Expansion::Full => (vec!["tools:100".into()], vec![]),
            Expansion::Collapsed => (vec!["tools:line".into()], vec![]),
            Expansion::None => (vec![], vec!["tools".into()]),
        };
        let options = ReadOptions {
            view: View::Context,
            show,
            hide,
            ..Default::default()
        };
        let target = "session:claude-code:capture";
        let expected = read(&d, target, options.clone());
        let (items, _, _) =
            super::read_annotations::context_stream(&d.daemon, target, options.clone());
        assert_eq!(items, expected.document.items);
        assert_eq!(
            items
                .iter()
                .filter(|item| matches!(&item.kind, ItemKind::Call { .. }))
                .count(),
            usize::from(tools != Expansion::None)
        );
        let data: Vec<_> = items.iter().filter(|item| matches!(&item.kind, ItemKind::Other { type_name, .. } if type_name == "tool result data")).collect();
        let attachments: Vec<_> = items
            .iter()
            .filter(|item| matches!(&item.kind, ItemKind::Attachment { .. }))
            .collect();
        assert_eq!(data.len(), usize::from(tools == Expansion::Full));
        assert_eq!(attachments.len(), usize::from(tools == Expansion::Full));
        for item in data.into_iter().chain(attachments) {
            assert_eq!(item.source.reference, "block:claude-code:capture-result#0");
        }
        if tools == Expansion::Full {
            assert!(items.iter().any(|item| matches!(&item.kind, ItemKind::Call { call } if call.output.as_deref() == Some("neutral paired output"))));
            let request = polylogue_reading::ReadRequest {
                start: Default::default(),
                references: None,
                accepted_question: None,
                fixed_run: None,
                target: target.into(),
                options,
                delivery: polylogue_model::read::ReadDelivery::Page,
                format: polylogue_model::read::Format::Json,
                budget: polylogue_model::read::ReadBudget::Tokens(64),
                alternates: Vec::new(),
                cursor: None,
            };
            let mut page = crate::test_answers::read(
                crate::test_daemon::read_call(request.clone()).answer(&d.daemon),
            );
            let mut all = page.document.items;
            let mut seen = std::collections::BTreeSet::new();
            while let Some(next) = page.document.footer.next {
                assert!(
                    seen.insert(serde_json::to_string(&next.request).unwrap()),
                    "pages advance"
                );
                page = crate::test_answers::read(
                    crate::test_daemon::Call::from_request(&next.request).answer(&d.daemon),
                );
                all.extend(page.document.items);
            }
            assert!(!seen.is_empty(), "the fixture must cross page boundaries");
            assert_eq!(all, items);
        }
    }
}

#[test]
fn composed_context_streams_keep_distinct_physical_session_headers_once() {
    use polylogue_model::bundle::Record;
    let d = test_daemon::start("placeholder");
    family(&d);
    let cases: &[(&str, &[&str], &[&str])] = &[
        (
            "message:claude-code:f1",
            &["claude-code:fork", "claude-code:root"],
            &["root question", "forked question"],
        ),
        // A bare continued-in marker has no branch point or copied-prefix
        // claim. A physical read must not invent its parent's context.
        (
            "session:claude-code:cont",
            &["claude-code:cont"],
            &["continuation question"],
        ),
        // The logical root deliberately follows that recorded continuation.
        (
            "root:claude-code:root",
            &["claude-code:root", "claude-code:cont"],
            &["root question", "continuation question"],
        ),
    ];
    for &(target, expected, expected_text) in cases {
        let options = ReadOptions {
            view: View::Context,
            ..Default::default()
        };
        let page = read(&d, target, options.clone());
        let (items, originals, complete) =
            super::read_annotations::context_stream(&d.daemon, target, options);
        assert_eq!(items, page.document.items);
        let body_text: Vec<_> = items
            .iter()
            .filter_map(|item| match &item.kind {
                ItemKind::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        for text in expected_text {
            assert!(
                body_text.contains(text),
                "{target} must retain {text}: {body_text:?}"
            );
        }
        if target == "session:claude-code:cont" {
            assert!(
                !body_text.contains(&"root question"),
                "a missing branch point is not a copied prefix"
            );
        }
        let headers: Vec<_> = originals
            .iter()
            .filter_map(|record| match record {
                Record::Session(row) => Some(row),
                _ => None,
            })
            .collect();
        assert_eq!(
            headers
                .iter()
                .map(|row| row.session.id.to_string())
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(complete.counts.sessions, expected.len() as u64);
        let reader = d.daemon.reads.reader().unwrap();
        for header in &headers {
            assert_eq!(header.reference, format!("session:{}", header.session.id));
            assert_eq!(
                header.session,
                reader.session(&header.session.id).unwrap().unwrap()
            );
            assert_eq!(
                Some(header.commit),
                reader.session_commit(&header.session.id).unwrap()
            );
            assert_eq!(
                header.copy_sources,
                reader.copy_sources(&header.session.id).unwrap()
            );
        }
        for record in &originals {
            if let Record::Message(row) = record {
                assert!(
                    headers
                        .iter()
                        .any(|header| header.session.id == row.message.session),
                    "the source of {} needs its own physical header",
                    row.reference
                );
            }
        }
    }
}

#[test]
fn context_removals_are_one_line_per_unit_and_the_budget_bounds_the_page() {
    let d = test_daemon::start("placeholder");
    let dir = d.home.join(".claude/projects/-p");
    let mut lines: Vec<String> = (0..300)
        .map(|i| {
            line(json!({
                "type": "user", "uuid": format!("old{i}"),
                "parentUuid": (i > 0).then(|| format!("old{}", i - 1)),
                "sessionId": "many", "timestamp": "2026-03-01T13:00:00Z",
                "message": {"role": "user", "content": format!("neutral earlier message {i}")}
            }))
        })
        .collect();
    lines.push(line(json!({
        "type": "system", "subtype": "compact_boundary", "uuid": "mb", "sessionId": "many",
        "logicalParentUuid": "old299", "timestamp": "2026-03-01T13:00:01Z",
        "compactMetadata": {"trigger": "auto", "preTokens": 182000}
    })));
    lines.push(user(
        "new",
        "many",
        "2026-03-01T13:00:03Z",
        "after compaction",
    ));
    std::fs::write(dir.join("many.jsonl"), lines.concat()).unwrap();
    d.wait_for(|status| {
        status["store"]["sessions_physical"] == 2 && status["store"]["search_pending"] == 0
    });
    let response = (crate::test_daemon::read_call(polylogue_reading::ReadRequest {
        start: Default::default(),
        references: None,
        accepted_question: None,
        fixed_run: None,
        target: "session:claude-code:many".into(),
        options: ReadOptions {
            view: View::Context,
            ..ReadOptions::default()
        },
        delivery: polylogue_model::read::ReadDelivery::Page,
        format: polylogue_model::read::Format::Json,
        budget: polylogue_model::read::ReadBudget::Tokens(300),
        alternates: Vec::new(),
        cursor: None,
    }))
    .answer(&d.daemon);
    let page = crate::test_answers::read(response);
    let removed: Vec<_> = page
        .document
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            ItemKind::Omission {
                count, unit, why, ..
            } if why == "removed from context" => Some((count.clone(), unit.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(
        removed,
        [(
            polylogue_model::read::ValueState::known(300),
            "messages".to_owned()
        )]
    );
    let bytes = serde_json::to_vec(&page.document.items).unwrap().len();
    assert!(bytes < 8_000, "a 300-token page holds {bytes} bytes");
}

fn measured_read() -> polylogue_store::read::limit::ReadLimit {
    polylogue_store::read::limit::ReadLimit::new(
        std::time::Duration::from_secs(60),
        Default::default(),
    )
    .with_statement_costs()
}

/// A session `id` of one prompt and `calls` tool calls, each with its result.
fn session_with_calls(dir: &std::path::Path, id: &str, calls: usize) {
    let mut lines = user(&format!("{id}-u"), id, "2026-03-01T10:00:00Z", "run them");
    for n in 0..calls {
        lines.push_str(&line(json!({
            "type": "assistant", "uuid": format!("{id}-a{n}"), "sessionId": id,
            "timestamp": "2026-03-01T10:00:01Z",
            "message": {"id": format!("msg_{id}_{n}"), "role": "assistant", "stop_reason": "tool_use",
                "content": [{"type": "tool_use", "id": format!("{id}-call-{n}"), "name": "Bash",
                             "input": {"command": format!("step {n}")}}]}
        })));
        lines.push_str(&line(json!({
            "type": "user", "uuid": format!("{id}-r{n}"), "sessionId": id,
            "timestamp": "2026-03-01T10:00:02Z",
            "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": format!("{id}-call-{n}"), "content": "done"}]}
        })));
    }
    std::fs::write(dir.join(format!("{id}.jsonl")), lines).unwrap();
}

/// A fork adds a single card. Even after crossing several entry windows
/// it should not make each later line decode its preceding neighbours.
#[test]
fn a_fork_card_does_not_reread_the_page_behind_each_entry() {
    let d = test_daemon::start("first prompt");
    let dir = d.home.join(".claude/projects/-p");
    session_with_calls(&dir, "simple", 40);
    session_with_calls(&dir, "linked", 40);
    std::fs::write(
        dir.join("fork.jsonl"),
        [
            line(json!({
                "type":"user", "uuid":"fork-copy", "sessionId":"fork",
                "timestamp":"2026-03-01T10:00:00Z",
                "message":{"role":"user","content":"run them"},
                "forkedFrom":{"sessionId":"linked","messageUuid":"linked-u"}
            })),
            user("f1", "fork", "2026-03-01T12:00:00Z", "forked question"),
        ]
        .concat(),
    )
    .unwrap();
    d.wait_for(|status| status["store"]["sessions_physical"] == 4 && status["caught_up"] == true);
    let measure = |target| {
        let before = polylogue_store::items::entries_decoded();
        let mut page = read(&d, target, ReadOptions::default());
        let mut calls = 0;
        let mut forks = 0;
        let mut pages = 0;
        loop {
            pages += 1;
            calls += page
                .document
                .items
                .iter()
                .filter(|item| matches!(item.kind, ItemKind::Call { .. }))
                .count();
            forks += cards(&page).iter().filter(|card| matches!(card, Card::Session { session, .. } if session.id.to_string() == "claude-code:fork")).count();
            let Some(next) = page.document.footer.next else {
                break;
            };
            page = crate::test_answers::read(
                crate::test_daemon::Call::from_request(&next.request).answer(&d.daemon),
            );
        }
        assert_eq!(calls, 40);
        (
            polylogue_store::items::entries_decoded() - before,
            forks,
            pages,
        )
    };
    let (plain, no_forks, _) = measure("session:claude-code:simple");
    let (linked, forks, pages) = measure("session:claude-code:linked");
    assert_eq!((no_forks, forks), (0, 1));
    assert!(
        linked <= plain + 40 * pages,
        "decoded {linked} entries with one fork over {pages} pages, {plain} without"
    );
}

/// A session read through a query (here a bare ID prefix) reads the
/// messages its page shows: it numbers them as it reads them instead of
/// ranking the whole session first, and asks whether a call's message is in
/// the selection by its key, not by its place. The first page of a session
/// of 8,001 messages costs about what the first page of one of 81 costs.
#[test]
fn a_page_of_a_queried_session_costs_the_same_at_any_depth() {
    const SHORT: &str = "0a1b2c3d-0000-4000-8000-000000000001";
    const LONG: &str = "0e5f6a7b-0000-4000-8000-000000000008";
    let d = test_daemon::start_with_sources_and_workers(
        "first prompt",
        &|home| {
            let dir = home.join(".claude/projects/-p");
            session_with_calls(&dir, SHORT, 40);
            session_with_calls(&dir, LONG, 4_000);
        },
        8_082,
        2,
    );
    let steps = |prefix: &str| {
        let limit = measured_read();
        let page = crate::test_answers::read(
            crate::test_daemon::Call::new(
                "rows",
                json!({"selection":prefix,"steps":[{"verb":"read","budget":2000}]}),
            )
            .within(&limit)
            .answer(&d.daemon),
        );
        let calls = page
            .document
            .items
            .iter()
            .filter(|item| matches!(item.kind, ItemKind::Call { .. }))
            .count();
        (limit.statement_steps(), calls)
    };
    let (short, short_calls) = steps(&SHORT[..8]);
    let (long, long_calls) = steps(&LONG[..8]);
    // The same window of each: as many calls asked about.
    assert!(short_calls >= 2, "{short_calls} calls");
    assert_eq!(short_calls, long_calls);
    assert!(
        long < short * 2,
        "the first page of 8,001 messages took {long} SQLite steps, of 81 took {short}"
    );
}

/// [`session_with_calls`] with every response priced: its cost and whether
/// that cost is complete read every response of the session.
fn priced_session_with_calls(dir: &std::path::Path, id: &str, calls: usize) {
    let path = dir.join(format!("{id}.jsonl"));
    session_with_calls(dir, id, calls);
    let lines: String = std::fs::read_to_string(&path)
        .unwrap()
        .lines()
        .map(|text| {
            let mut record: serde_json::Value = serde_json::from_str(text).unwrap();
            if record["type"] == "assistant" {
                record["message"]["model"] = "claude-opus-4-1".into();
                record["message"]["usage"] = json!({
                    "input_tokens": 1000, "output_tokens": 10,
                    "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0,
                });
            }
            line(record)
        })
        .collect();
    std::fs::write(path, lines).unwrap();
}

/// The first page of a session reading costs what the page holds, header
/// included: figures that read every response of the session (its model,
/// its cost, whether the cost is complete, the cost below it) are computed within the header's step
/// allowance or deferred with the command that computes them, as a listing
/// defers its count (docs/transcripts.md, the header). The first page of a
/// session of 8,001 priced messages costs what the first page of one of 81
/// costs and one deferred figure's allowance; with the deadline
/// lifted every figure is computed.
#[test]
fn a_session_page_header_costs_the_same_at_any_length() {
    const SHORT: &str = "1a1b2c3d-0000-4000-8000-000000000001";
    const LONG: &str = "1e5f6a7b-0000-4000-8000-000000000008";
    let d = test_daemon::start_with_sources_and_workers(
        "first prompt",
        &|home| {
            let dir = home.join(".claude/projects/-p");
            priced_session_with_calls(&dir, SHORT, 40);
            priced_session_with_calls(&dir, LONG, 4_000);
        },
        8_082,
        2,
    );
    let read = |id: &str, limit: &polylogue_store::read::limit::ReadLimit| {
        crate::test_answers::read(
            crate::test_daemon::Call::new(
                "rows",
                json!({"selection":format!("session:claude-code:{id}"),
                       "steps":[{"verb":"read","budget":2000}]}),
            )
            .within(limit)
            .answer(&d.daemon),
        )
    };
    let figure = |page: &ReadPage, name: &str| {
        page.document
            .header
            .figures
            .iter()
            .find(|figure| figure.name == name)
            .cloned()
            .unwrap()
    };
    let deferred = |page: &ReadPage| -> Vec<String> {
        page.document
            .header
            .figures
            .iter()
            .filter(|figure| figure.is_deferred())
            .map(|figure| figure.name.clone())
            .collect()
    };
    let short_limit = measured_read();
    let short = read(SHORT, &short_limit);
    let long_limit = measured_read();
    let long = read(LONG, &long_limit);
    assert_eq!(deferred(&short), Vec::<String>::new());
    assert_eq!(
        figure(&short, "cost_complete").value.value(),
        Some(&json!(true))
    );
    // Only `model` reads every message; costs come from the token sums.
    assert_eq!(deferred(&long), ["model"].map(str::to_owned));
    // The summary's figures are never deferred.
    assert_eq!(figure(&long, "messages").value.value(), Some(&json!(8001)));
    assert_eq!(
        figure(&long, "model").value,
        polylogue_model::read::ValueState::deferred(format!(
            "polylogue session:claude-code:{LONG} --fields model --deadline none"
        ))
    );
    // The terminal says what was deferred, as a listing says `count
    // deferred`, and gives the command that computes it.
    let mut bytes = Vec::new();
    polylogue_render::encode_document(
        &long.document,
        polylogue_render::Format::Terminal,
        polylogue_render::EncodeOptions {
            commands: Some(crate::commands::declarations().as_ref()),
            ..Default::default()
        },
        &mut bytes,
    )
    .unwrap();
    let text = String::from_utf8(bytes).unwrap();
    let lines: Vec<&str> = text.lines().skip(3).take(2).collect();
    let totals = "8001 messages · 1 prompt · 4000 tool calls · $";
    assert!(lines[0].starts_with(totals), "{text}");
    assert_eq!(
        lines[1],
        format!("deferred: polylogue session:claude-code:{LONG} --fields model --deadline none"),
        "{text}"
    );
    // The deferred figure spends its allowance, whatever the session's
    // length.
    let (short_steps, long_steps) = (short_limit.statement_steps(), long_limit.statement_steps());
    assert!(
        long_steps < 2 * short_steps + polylogue_reading::FIGURE_STEPS,
        "the first page of 8,001 messages took {long_steps} SQLite steps, of 81 took {short_steps}"
    );

    let lifted = polylogue_store::read::limit::ReadLimit::without_deadline(Default::default())
        .with_statement_costs();
    let whole = read(LONG, &lifted);
    assert_eq!(figure(&long, "cost"), figure(&whole, "cost"));
    assert_eq!(deferred(&whole), Vec::<String>::new());
    assert!(
        lifted.statement_steps() > long_steps,
        "computing every figure took {} SQLite steps, the bounded page {long_steps}",
        lifted.statement_steps()
    );
    assert_eq!(
        figure(&whole, "cost_complete").value.value(),
        Some(&json!(true))
    );
}

/// An overview and a live reading show a session's card, so they cost the
/// same for a session of 8,001 messages as for one of 81, whether the
/// session is named or a query finds it.
#[test]
fn a_card_view_costs_the_same_at_any_length() {
    const SHORT: &str = "2a1b2c3d-0000-4000-8000-000000000001";
    const LONG: &str = "2e5f6a7b-0000-4000-8000-000000000008";
    let d = test_daemon::start_with_sources_and_workers(
        "first prompt",
        &|home| {
            let dir = home.join(".claude/projects/-p");
            session_with_calls(&dir, SHORT, 40);
            session_with_calls(&dir, LONG, 4_000);
        },
        8_082,
        2,
    );
    for view in ["overview", "live"] {
        // A query's reading has no session header, whose figures have their
        // own allowance.
        let steps = |id: &str| {
            let limit = measured_read();
            let page = crate::test_answers::read(
                crate::test_daemon::Call::new(
                    "rows",
                    json!({"selection":&id[..8],"steps":[{"verb":"read","view":view,"budget":2000}]}),
                )
                .within(&limit)
                .answer(&d.daemon),
            );
            let cards = page
                .document
                .items
                .iter()
                .filter(|item| matches!(item.kind, ItemKind::Card { .. }))
                .count();
            assert_eq!((page.document.items.len(), cards), (1, 1), "{view} of {id}");
            limit.statement_steps()
        };
        // Also compare the reused statements in the opposite order.
        for (first, second) in [(SHORT, LONG), (LONG, SHORT)] {
            let (a, b) = (steps(first), steps(second));
            let (short, long) = if first == SHORT { (a, b) } else { (b, a) };
            assert!(
                long < short * 2,
                "the {view} of 8,001 messages took {long} SQLite steps, of 81 took {short}"
            );
        }
    }
}

/// Reading three tool calls costs what the three show: finding them once,
/// however many the query could have matched and however long their session.
#[test]
fn a_few_rows_cost_what_they_show() {
    const SHORT: &str = "3a1b2c3d-0000-4000-8000-000000000001";
    const LONG: &str = "3e5f6a7b-0000-4000-8000-000000000008";
    let d = test_daemon::start_with_sources_and_workers(
        "first prompt",
        &|home| {
            let dir = home.join(".claude/projects/-p");
            session_with_calls(&dir, SHORT, 40);
            session_with_calls(&dir, LONG, 4_000);
        },
        8_082,
        2,
    );
    let steps = |arguments: serde_json::Value| {
        let limit = measured_read();
        let answer = crate::test_daemon::Call::new("rows", arguments)
            .within(&limit)
            .answer(&d.daemon);
        (limit.statement_steps(), crate::test_answers::ok(answer))
    };
    let mut costs = Vec::new();
    for id in [SHORT, LONG] {
        let selection = format!("tool_calls where session:claude-code:{id} | limit 3");
        let (listed, listing) = steps(json!({"selection": selection}));
        let references = listing["reply"]["resolved"]["first"].clone();
        let read = json!([{"verb":"read","budget":2000}]);
        let (queried, _) = steps(json!({"selection": selection, "steps": read}));
        let (named, _) = if references.is_array() {
            steps(json!({"references": references, "steps": read}))
        } else {
            (0, listing)
        };
        costs.push((listed, queried, named));
    }
    let [(short_listed, short, _), (long_listed, long, _)] = costs[..] else {
        unreachable!()
    };
    assert!(
        long.saturating_sub(long_listed) < 2 * short.max(short_listed),
        "(listing, reading by query, reading by name) in SQLite steps: {costs:?}"
    );
}

/// A context is one session's or one message's. Rows of a query have none
/// and say so.
#[test]
fn a_context_of_several_rows_is_refused_by_name() {
    let d = test_daemon::start("the parser prompt");
    let failure = crate::test_answers::refusal(
        crate::test_daemon::Call::new(
            "rows",
            json!({"selection":"messages where parser","steps":[{"verb":"read","view":"context"}]}),
        )
        .answer(&d.daemon),
    );
    assert_eq!(failure.code.as_deref(), Some("invalid_query"));
    assert!(
        failure.message.contains("--view context reads one session"),
        "{failure:?}"
    );
}

/// A query's reading heads itself with the question: the query's text in
/// the header, and how many rows it has once a listing has counted them.
/// Opened by the query's reference alone, the header still holds the text.
#[test]
fn a_query_reading_names_its_question_and_its_counted_rows() {
    let d = test_daemon::start("the parser prompt");
    let question = "messages where parser";
    let read = |selection: &str| {
        crate::test_answers::read(
            crate::test_daemon::Call::new(
                "rows",
                json!({"selection":selection,"steps":[{"verb":"read","budget":2000}]}),
            )
            .answer(&d.daemon),
        )
    };
    let rows = |page: &ReadPage| {
        page.document
            .header
            .figures
            .iter()
            .find(|figure| figure.name == "rows")
            .map(|figure| figure.value.clone())
    };
    let page = read(question);
    assert_eq!(
        page.document.header.kind,
        HeaderKind::Query {
            query: question.into()
        }
    );
    assert_eq!(
        rows(&page),
        Some(polylogue_model::read::ValueState::Unknown {
            reason: Some("not counted".into())
        })
    );
    // The listing counts the rows; the reading then states that count.
    let listing = crate::test_answers::ok(
        crate::test_daemon::Call::new("rows", json!({"selection":question})).answer(&d.daemon),
    );
    assert_eq!(listing["reply"]["count"], 1);
    assert_eq!(
        rows(&read(question)),
        Some(polylogue_model::read::ValueState::known(json!(1)))
    );
    // By the query's own reference, with nothing else to say what it asks.
    let reference = listing["reply"]["resolved"]["query"].as_str().unwrap();
    assert!(reference.starts_with("query:"), "{reference}");
    let HeaderKind::Query { query } = read(reference).document.header.kind else {
        panic!("a query header");
    };
    assert!(query.contains("parser"), "{query}");
    assert!(query.contains("messages"), "{query}");
    // The terminal's reading says the question under its reference.
    let mut text = Vec::new();
    polylogue_render::encode_document(
        &page.document,
        polylogue_render::Format::Terminal,
        polylogue_render::EncodeOptions {
            commands: Some(crate::commands::declarations().as_ref()),
            ..Default::default()
        },
        &mut text,
    )
    .unwrap();
    let text = String::from_utf8(text).unwrap();
    assert!(
        text.contains("\nquery: messages where parser\nrows: unknown (not counted)\n"),
        "{text}"
    );
}

/// A single word is a sessions search whose unit the caller does not name.
/// Asked with `fields` that add to the unit's own, the socket and an MCP
/// tool call return the same columns: the sessions' own, then the message
/// count and cost, then the search's rank.
#[test]
fn a_word_search_takes_added_columns_on_every_surface() {
    let d = test_daemon::start("the parser prompt");
    let arguments = json!({"selection":"parser","fields":["+messages","+cost"]});
    let socket = crate::test_answers::ok(
        crate::test_daemon::Call::new("rows", arguments.clone()).answer(&d.daemon),
    );
    let columns = |reply: &serde_json::Value| -> Vec<String> {
        reply["columns"]
            .as_array()
            .unwrap()
            .iter()
            .map(|column| column["name"].as_str().unwrap().to_owned())
            .collect()
    };
    let expected = [
        "id",
        "origin",
        "kind",
        "title",
        "started",
        "last_active",
        "cwd",
        "repo",
        "messages",
        "cost",
        // A plain word's own last columns: the fused rank, and the orders
        // that hold the row.
        "rank",
        "found_in",
    ];
    assert_eq!(columns(&socket["reply"]), expected);
    assert_eq!(socket["reply"]["rows"][0]["messages"], 1);
    // One prompt and no model response: nothing is priced, so no cost.
    assert!(socket["reply"]["rows"][0]["cost"].is_null(), "{socket}");
    let archive = polylogue_store::paths::HomePaths::of(&d.daemon.archive.root);
    let mcp = crate::mcp::tests::structured_call_as(
        &archive,
        "rows",
        arguments.as_object().unwrap().clone(),
        "added-columns",
    );
    assert_eq!(columns(&mcp.value().unwrap()["reply"]), expected);
}

/// Every further row of one session costs what it shows: finding its
/// session's index, links and children is not repeated for it.
#[test]
fn a_further_row_of_a_session_costs_the_same_in_any_session() {
    let sessions = [("small", 40, 2), ("large", 5_000, 1_000)];
    let d = test_daemon::start_with_sources_and_workers(
        "first prompt",
        &|home| {
            let dir = home.join(".claude/projects/-p");
            for (id, prompts, children) in sessions {
                // Two hundred, or every prompt, hold the word.
                let every = (prompts / 200).max(1);
                let text: String = (0..prompts)
                    .map(|n| {
                        let word = if n % every == 0 { "needle" } else { "prose" };
                        let at = format!(
                            "2026-03-01T{:02}:{:02}:{:02}Z",
                            10 + n / 3600,
                            n / 60 % 60,
                            n % 60
                        );
                        user(&format!("{id}-{n}"), id, &at, &format!("{word} {n}"))
                    })
                    .collect();
                std::fs::write(dir.join(format!("{id}.jsonl")), text).unwrap();
                let agents = dir.join(id).join("subagents");
                std::fs::create_dir_all(&agents).unwrap();
                for n in 0..children {
                    std::fs::write(
                        agents.join(format!("agent-{id}{n}.jsonl")),
                        line(json!({
                            "type": "user", "uuid": format!("{id}-child-{n}"), "sessionId": id,
                            "agentId": format!("{id}{n}"), "isSidechain": true,
                            "timestamp": "2026-03-01T10:00:01Z",
                            "message": {"role": "user", "content": "do the subtask"}
                        })),
                    )
                    .unwrap();
                }
            }
        },
        40 + 2 + 5_000 + 1_000,
        2,
    );
    let read = |id: &str, budget: u64| {
        let limit = measured_read();
        let page = crate::test_answers::read(
            crate::test_daemon::Call::new(
                "rows",
                json!({"selection": format!("messages where session:claude-code:{id} needle"),
                    "steps": [{"verb": "read", "budget": budget}]}),
            )
            .within(&limit)
            .answer(&d.daemon),
        );
        let rows = page
            .document
            .items
            .iter()
            .filter(|item| matches!(item.kind, ItemKind::MessageHeader { .. }))
            .count() as u64;
        (rows, limit.statement_steps())
    };
    let further = sessions.map(|(id, ..)| {
        let ((few, before), (many, after)) = (read(id, 100), read(id, 6_000));
        assert!(many >= few + 10, "{id}: {few} and {many} rows");
        (after - before) / (many - few)
    });
    assert!(
        further[1] < 2 * further[0] + 100,
        "SQLite steps for a further row, in the small session and in the large: {further:?}"
    );
}

#[test]
fn an_unavailable_parent_is_visible_without_inherited_text() {
    let d = test_daemon::start("placeholder");
    let mut record: serde_json::Value = serde_json::from_str(&polylogue_testkit::claude_user(
        "owned",
        "child",
        "child question",
    ))
    .unwrap();
    record["resumeSessionId"] = json!("absent");
    std::fs::write(d.home.join(".claude/projects/-p/child.jsonl"), line(record)).unwrap();
    d.wait_for(|status| {
        status["store"]["messages"] == 2
            && status["store"]["search_pending"] == 0
            && status["caught_up"] == true
    });
    for target in ["session:claude-code:child", "message:claude-code:owned"] {
        let page = read(&d, target, ReadOptions::default());
        let mut bytes = Vec::new();
        polylogue_render::encode_document(
            &page.document,
            polylogue_model::read::Format::Terminal,
            Default::default(),
            &mut bytes,
        )
        .unwrap();
        let text = String::from_utf8(bytes).unwrap();
        assert!(
            text.contains("claude-code:absent") && text.contains("child question"),
            "{text}"
        );
        assert!(
            page.document
                .items
                .iter()
                .any(|item| matches!(item.kind, ItemKind::LinkIssue { .. }))
        );
    }
}

/// An original and two copies state the same three messages, and no file
/// says where it has them from. Each message is shown in one of the three. The
/// others say how many of theirs are shown where, in their reading and in
/// their brief. A recorded copy says what it continues instead.
#[test]
fn a_session_says_how_many_of_its_messages_another_session_shows() {
    let d = test_daemon::start("placeholder");
    let dir = d.home.join(".claude/projects/-p");
    let same = ["lantern one", "lantern two", "lantern three"];
    let write = |session: &str, set: &str, from: Option<&str>| {
        let mut lines = String::new();
        for (n, text) in same.iter().enumerate() {
            let uuid = format!("{set}{n}");
            let at = format!("2026-03-01T10:00:0{n}Z");
            let mut record: serde_json::Value =
                serde_json::from_str(&user(&uuid, session, &at, text)).unwrap();
            if let Some(from) = from {
                record["forkedFrom"] = json!({"sessionId": from, "messageUuid": uuid});
            }
            lines += &line(record);
        }
        let own = format!("{session}-own");
        lines += &user(&own, session, "2026-03-01T11:00:00Z", "own words");
        std::fs::write(dir.join(format!("{session}.jsonl")), lines).unwrap();
    };
    let copies = ["original", "copy-a", "copy-b"];
    for session in copies {
        write(session, "s", None);
    }
    write("parent", "k", None);
    write("fork", "k", Some("parent"));
    // The placeholder's message, five own ones and each shared one once.
    d.wait_for(|status| status["store"]["messages"] == 12);

    let shown = |session: &str| {
        let target = format!("session:claude-code:{session}");
        let texts = texts(&read(&d, &target, ReadOptions::default()));
        let has = same
            .iter()
            .filter(|said| texts.iter().any(|text| text == *said))
            .count();
        let brief = json!({"selection": target, "steps": [{"verb": "brief"}]});
        let brief = test_daemon::Call::new("rows", brief).answer(&d.daemon);
        (has, texts.join("\n"), format!("{brief:?}"))
    };
    let found = copies.map(|session| (session, shown(session)));
    assert_eq!(found.iter().map(|(_, (has, ..))| has).sum::<usize>(), 3);
    for (session, (has, reading, brief)) in &found {
        let others: Vec<_> = found
            .iter()
            .filter(|(other, (shows, ..))| other != session && *shows > 0)
            .collect();
        let missing = 3 - has;
        for text in [reading, brief] {
            if missing == 0 {
                assert!(!text.contains("of its messages"), "{session}: {text}");
                continue;
            }
            assert!(
                text.contains(&format!("{missing} of its messages ")),
                "{session}: {text}"
            );
            for (other, (shows, ..)) in &others {
                let named = if others.len() == 1 {
                    format!("shown in session claude-code:{other}")
                } else {
                    format!("claude-code:{other} ({shows})")
                };
                assert!(text.contains(&named), "{session}: {named}: {text}");
            }
        }
    }
    for session in ["parent", "fork"] {
        let (_, reading, brief) = shown(session);
        for text in [reading, brief] {
            assert!(!text.contains("of its messages"), "{session}: {text}");
        }
    }
    let inherited = read(
        &d,
        "session:claude-code:fork",
        ReadOptions {
            show: vec!["inherited".into()],
            ..Default::default()
        },
    );
    assert!(
        !inherited
            .document
            .items
            .iter()
            .any(|item| matches!(item.kind, ItemKind::LinkIssue { .. })),
        "{:?}",
        inherited.document.items
    );
    let inherited = texts(&inherited);
    for said in same {
        assert_eq!(
            inherited
                .iter()
                .filter(|text| text.as_str() == said)
                .count(),
            1,
            "{inherited:?}"
        );
    }
    let (_, reading, _) = shown("fork");
    assert!(
        reading.contains("continues claude-code:parent (3 earlier messages"),
        "{reading}"
    );
}
