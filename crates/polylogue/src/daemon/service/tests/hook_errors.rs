use super::*;
use polylogue_model::read::{ItemKind, ReadDelivery, ReadItem, ReadOptions, ReadPage, View};
use polylogue_testkit::read::Items;
use serde_json::json;

fn message_id(item: &ReadItem) -> polylogue_model::MessageId {
    let polylogue_model::Reference::Message(id) =
        polylogue_model::Reference::parse(&item.source.reference).unwrap()
    else {
        panic!("message header must name its stored message")
    };
    // A header's reference is its message; only block sources name a containing message.
    assert_eq!(item.source.message, None, "{item:?}");
    id
}
fn mcp_page(archive: &polylogue_store::paths::HomePaths, arguments: serde_json::Value) -> ReadPage {
    let answer = crate::mcp::tests::structured_call_as(
        archive,
        "rows",
        arguments.as_object().unwrap().clone(),
        &uuid::Uuid::now_v7().to_string(),
    );
    crate::test_answers::read(answer)
}

#[test]
fn hook_failures_reach_mcp_reads_and_budgeted_pages() {
    let daemon = test_daemon::start("human prompt");
    let source = daemon.home.join(".claude/projects/-p/s1.jsonl");
    let summary = json!({"type":"system", "subtype":"stop_hook_summary", "uuid":"hook1",
        "sessionId":"s1", "parentUuid":"u1", "hookErrors":["  synthetic hook failed λ\n"],
        "hookAdditionalContext":[], "preventedContinuation":true, "stopReason":"check blocked"});
    let mut original = std::fs::read(&source).unwrap();
    original.extend(serde_json::to_vec(&summary).unwrap());
    original.push(b'\n');
    std::fs::write(&source, &original).unwrap();
    let id = polylogue_model::SessionId::parse("claude-code:s1").unwrap();
    daemon.wait_for(|_| {
        daemon
            .daemon
            .reads
            .reader()
            .unwrap()
            .events(&id)
            .unwrap()
            .iter()
            .any(|event| event.data == summary)
    });
    let stored_messages = daemon
        .daemon
        .reads
        .reader()
        .unwrap()
        .messages(&id, false)
        .unwrap();
    assert_eq!(stored_messages.len(), 2);
    assert_eq!(
        stored_messages[1].prompt_kind,
        Some(polylogue_model::PromptKind::Harness)
    );
    let ordinary = (crate::test_daemon::read_call(polylogue_reading::ReadRequest {
        start: Default::default(),
        references: None,
        accepted_question: None,
        fixed_run: None,
        target: "session:claude-code:s1".into(),
        options: ReadOptions {
            view: View::Transcript,
            show: vec!["harness:full".into()],
            ..Default::default()
        },
        delivery: ReadDelivery::Page,
        format: polylogue_model::read::Format::Json,
        budget: polylogue_model::read::ReadBudget::Default,
        alternates: Vec::new(),
        cursor: None,
    }))
    .answer(&daemon.daemon);
    let typed = typed(ordinary);
    let headers: Vec<_> = typed
        .document
        .items
        .iter()
        .filter(|item| matches!(item.kind, ItemKind::MessageHeader { .. }))
        .collect();
    assert_eq!(headers.len(), 2);
    assert_eq!(message_id(headers[1]), stored_messages[1].id);
    let archive = polylogue_store::paths::HomePaths::of(&daemon.daemon.archive.root);
    let full = mcp_page(
        &archive,
        json!({"selection":"session:claude-code:s1", "steps":[{"verb":"read", "show":["harness:full"], "budget":10000}]}),
    );
    assert!(full.document.footer.next.is_none());
    let mut expected = Items::default();
    expected.extend(&full.document.items);
    let expected_text = read_text(&expected.finish());
    assert!(
        expected_text.contains("synthetic hook failed λ"),
        "{expected_text}"
    );
    assert!(expected_text.contains("Stop hook prevented continuation."));
    assert!(expected_text.contains("check blocked"));
    let mut page = mcp_page(
        &archive,
        json!({"selection":"session:claude-code:s1", "steps":[{"verb":"read", "show":["harness:full"], "budget":1}]}),
    );
    assert_eq!(page.snapshot.selection, full.snapshot.selection);
    let selection = page.snapshot.selection;
    let mut items = Items::default();
    let mut seen = std::collections::BTreeSet::new();
    let mut root = None;
    loop {
        assert_eq!(page.snapshot.selection, selection);
        assert!(serde_json::to_vec(&page).unwrap().len() <= 25_000);
        items.extend(&page.document.items);
        let Some(next) = page.document.footer.next else {
            break;
        };
        let envelope: command_surface::RunnableRequest = next.request.clone();
        assert_eq!(envelope.operation, "rows");
        let arguments: crate::protocol::line::Rows =
            serde_json::from_value(envelope.arguments.clone()).unwrap();
        let target = (arguments.selection.clone(), arguments.references.clone());
        if let Some(root) = &root {
            assert_eq!(&target, root);
        } else {
            root = Some(target);
        }
        let [crate::protocol::verbs::Step::Read(step)] = arguments.steps.as_slice() else {
            panic!("one read")
        };
        assert!(
            seen.insert(
                step.cursor
                    .clone()
                    .expect("a continuation has a read cursor")
            ),
            "continuation must advance"
        );
        page = crate::mcp::tests::read_pages::execute_ready(&archive, &next).unwrap();
    }
    let items = items.finish();
    let joined = read_text(&items);
    let messages: Vec<_> = items
        .iter()
        .filter(|item| matches!(item.kind, ItemKind::MessageHeader { .. }))
        .map(message_id)
        .collect();
    assert_eq!(
        messages,
        stored_messages
            .iter()
            .map(|message| message.id.clone())
            .collect::<Vec<_>>()
    );
    assert_eq!(joined, expected_text);
    assert!(joined.contains("synthetic hook failed λ"));
    assert_eq!(std::fs::read(source).unwrap(), original);
    assert!(
        daemon
            .daemon
            .reads
            .reader()
            .unwrap()
            .events(&id)
            .unwrap()
            .iter()
            .any(|event| event.data == summary)
    );
}
