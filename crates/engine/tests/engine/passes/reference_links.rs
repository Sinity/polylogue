//! Links between sessions read from what one session's text says of another.
use super::*;
use polylogue_model::{Link, LinkKind, ReferenceReason, delivery};
use serde_json::{Value, json};

const SOURCE: &str = "0b9d4e6c-0000-4000-8000-000000000001";

fn session(native: &str) -> SessionId {
    SessionId::parse(&format!("claude-code:{native}")).unwrap()
}

fn hook_context(uuid: &str, native: &str, text: &str) -> String {
    let record = json!({"type":"attachment", "uuid":uuid, "sessionId":native,
        "timestamp":"2026-03-01T10:00:00Z",
        "attachment":{"type":"hook_additional_context", "content":[text]}});
    format!("{record}\n")
}

/// The links of `about` after the files arrive one by one in this order.
fn arrived(files: &[(&str, String)], about: &str) -> Vec<Link> {
    let home = ClaudeHome::new();
    let (mut engine, _lock) = home.engine(64 << 20);
    for (native, text) in files {
        home.append(&format!("{native}.jsonl"), text);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
    }
    home.read(|reader| reader.links(&session(about)))
}

#[test]
fn reference_link_from_delivery_send_and_mention() {
    let source = session(SOURCE);
    let brief = format!(
        "{}\n{} (delivery d1)\n┃ see session:claude-code:quoted\n",
        delivery::brief_first_line("takeover", Some("d1")),
        delivery::takeover_title(&source),
    );
    let author = polylogue_model::Author::Agent(Some(source.clone()));
    let message = format!(
        "{}\nPlease rebase; compare session:claude-code:quoted.",
        delivery::message_header(&author.to_string(), "d2", "annotation:a1"),
    );
    let peer = json!({"type":"user", "uuid":"peer", "sessionId":"peer-sent", "isMeta":true,
        "timestamp":"2026-03-01T10:00:00Z", "origin":{"kind":"peer"},
        "message":{"role":"user",
            "content":format!("Another Claude session sent a message:\n{message}")}});
    let queued = json!({"type":"attachment", "uuid":"queued", "sessionId":"sent-during-a-turn",
        "timestamp":"2026-03-01T10:00:00Z",
        "attachment":{"type":"queued_command", "commandMode":"prompt", "prompt":message,
            "origin":{"kind":"peer", "body":message}}});
    use ReferenceReason::{Briefing, Mention, Send};
    for (name, text, reason, evidence) in [
        (
            "briefed",
            user("hello", "briefed", "Go on.") + &hook_context("ctx", "briefed", &brief),
            Briefing,
            "the session in the delivered brief's title",
        ),
        (
            "handed-off",
            user(
                "turn",
                "handed-off",
                &delivery::first_turn(
                    "d3",
                    &format!("{}\nIts brief.", delivery::hand_off_header(&source, None)),
                ),
            ),
            Briefing,
            "the session in the delivered brief's title",
        ),
        (
            "sent",
            user("hello", "sent", "Go on.") + &hook_context("ctx", "sent", &message),
            Send,
            "the author in the delivered message's header",
        ),
        (
            "peer-sent",
            format!("{peer}\n"),
            Send,
            "the author in the delivered message's header",
        ),
        (
            "sent-during-a-turn",
            format!("{queued}\n"),
            Send,
            "the author in the delivered message's header",
        ),
        (
            "mentions",
            user(
                "says",
                "mentions",
                &format!("As in claude-code:{SOURCE}, and again session:claude-code:{SOURCE}."),
            ),
            Mention,
            "a session named in the message's text",
        ),
    ] {
        let said = (name, text);
        let named = (SOURCE, user("first", SOURCE, "The earlier work."));
        let before = arrived(&[named.clone(), said.clone()], name);
        let [link] = before.as_slice() else {
            panic!("{name}: {before:?}");
        };
        // A mention runs from the session that names the other; a delivery
        // from the session it came from to its recipient.
        let (parent, child, at) = if reason == Mention {
            (session(name), source.clone(), Some("says"))
        } else {
            (source.clone(), session(name), None)
        };
        assert_eq!(link.kind, LinkKind::Reference, "{name}");
        assert_eq!(link.reason, Some(reason), "{name}");
        assert_eq!((&link.parent, &link.child), (&parent, &child), "{name}");
        assert_eq!(
            link.branch_point.as_ref().map(|at| at.native().as_str()),
            at,
            "{name}"
        );
        assert_eq!(link.evidence, evidence, "{name}");
        assert_eq!(arrived(&[said.clone(), named], name), before, "{name}");
        assert_eq!(arrived(&[said], name), before, "{name}: never arrives");
    }
}

#[test]
fn text_shown_to_a_session_mentions_nothing() {
    let named = format!("session:claude-code:{SOURCE}");
    let record = |uuid: &str, kind: &str, more: Value| {
        let mut record = json!({"type":kind, "uuid":uuid, "sessionId":"reader",
            "timestamp":"2026-03-01T10:00:00Z"});
        record
            .as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        format!("{record}\n")
    };
    let text = [
        user("quote", "reader", &format!("What was this?\n┃ {named}\n")),
        user(
            "prefix",
            "reader",
            "See codex:latest and session:claude-code:0b9d4e6c…",
        ),
        record(
            "call",
            "assistant",
            json!({"message":{"role":"assistant", "content":[
            {"type":"tool_use", "id":"t1", "name":"Bash",
             "input":{"command":format!("polylogue {named} read")}}]}}),
        ),
        record(
            "result",
            "user",
            json!({"message":{"role":"user", "content":[
            {"type":"tool_result", "tool_use_id":"t1", "content":named}]}}),
        ),
        record(
            "reminder",
            "user",
            json!({"isMeta":true, "message":{"role":"user",
            "content":format!("<system-reminder>{named}</system-reminder>")}}),
        ),
        record(
            "summary",
            "user",
            json!({"isCompactSummary":true, "message":{"role":"user",
            "content":format!("Worked from {named}.")}}),
        ),
        hook_context(
            "index",
            "reader",
            &format!(
                "{}\nPolylogue index of 3 sessions named together\n- {named}\n",
                delivery::brief_first_line("session index", Some("d1"))
            ),
        ),
        user("self", "reader", "This is session:claude-code:reader."),
    ]
    .concat();
    assert_eq!(arrived(&[("reader", text)], "reader"), []);
}

#[test]
fn a_mention_of_the_parent_leaves_the_provider_link_as_it_was() {
    let links = |prompt: &str| {
        let home = ClaudeHome::new();
        let dir = home.home.join(".codex/sessions/2026/11/21");
        fs::create_dir_all(&dir).unwrap();
        let records = [
            json!({"type":"session_meta", "timestamp":"2026-11-21T10:00:00Z", "payload":{
                "id":"child", "forked_from_id":"parent", "timestamp":"2026-11-21T10:00:00Z"}}),
            json!({"type":"compacted", "timestamp":"2026-11-21T10:00:01Z", "payload":{
                "replacement_history":[{"type":"message", "id":"last", "role":"assistant"}]}}),
            json!({"type":"response_item", "timestamp":"2026-11-21T10:00:02Z", "payload":{
                "type":"message", "id":"ask", "role":"user",
                "content":[{"type":"input_text", "text":prompt}]}}),
        ]
        .map(|record| format!("{record}\n"));
        fs::write(
            dir.join("rollout-2026-11-21T10-00-00-child.jsonl"),
            records.concat(),
        )
        .unwrap();
        let (mut engine, _lock) = home.engine(64 << 20);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
        home.read(|reader| reader.links(&SessionId::parse("codex:child").unwrap()))
    };
    let plain = links("Go on from the parent.");
    assert_eq!(plain.len(), 1);
    assert_eq!(plain[0].kind, LinkKind::Fork);
    let (reference, provider): (Vec<_>, Vec<_>) = links("Go on from session:codex:parent.")
        .into_iter()
        .partition(|link| link.kind == LinkKind::Reference);
    assert_eq!(provider, plain);
    assert_eq!(reference.len(), 1);
    assert_eq!(reference[0].reason, Some(ReferenceReason::Mention));
}
