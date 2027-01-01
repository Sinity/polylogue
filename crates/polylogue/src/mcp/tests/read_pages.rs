use super::*;
use command_surface::RunnableRequest;
use polylogue_model::BlobHash;
use polylogue_model::read::{ItemKind, ReadItem, ReadPage, ReadyCall};
use polylogue_testkit::read::Items;
use std::collections::BTreeSet;

pub(super) fn collect(
    peer: &mut Peer,
    (mut page, mut wire_bytes): (ReadPage, usize),
    budget: Option<u64>,
    bounded: bool,
) -> (Vec<ReadItem>, usize) {
    let selection = page.snapshot.selection;
    let format = page.format;
    let view = page.document.header.view;
    let mut cursors = BTreeSet::new();
    let mut requests = BTreeSet::new();
    let mut items = Items::default();
    let mut pages = 0;
    loop {
        pages += 1;
        assert_eq!(page.snapshot.selection, selection);
        assert_eq!(page.format, format);
        assert_eq!(page.document.header.view, view);
        assert!(
            !page.document.items.is_empty(),
            "page {pages} made no progress"
        );
        if bounded {
            // A JSON frame carries the answer as data and as its text.
            assert!(
                wire_bytes < 44_000,
                "page {pages} took {wire_bytes} wire bytes"
            );
            assert!(serde_json::to_vec(&page).unwrap().len() < 22_000);
        }
        let footer = &page.document.footer;
        let footer_wire = serde_json::to_string(footer).unwrap();
        for ready in [&footer.next, &footer.previous].into_iter().flatten() {
            let cursor = ready.request.arguments["steps"][0]["cursor"]
                .as_str()
                .expect("paged step has its cursor");
            assert_eq!(
                footer_wire.matches(cursor).count(),
                1,
                "one cursor per direction"
            );
        }
        for item in &page.document.items {
            if matches!(item.kind, ItemKind::Fragment { .. }) {
                assert_eq!(item.source.reference, page.document.header.target);
            }
            items.push(item);
            if let ItemKind::TextPiece {
                position,
                until,
                total,
                ..
            } = &item.kind
                && until == total
            {
                let complete = items.items().last().unwrap();
                let encoded = polylogue_render::json_bytes(complete).unwrap();
                assert_eq!(BlobHash::of(&encoded), position.item_hash);
            }
        }
        let Some(mut next) = footer.next.clone() else {
            return (items.finish(), pages);
        };
        assert_eq!(next.request.deadline, command_surface::Deadline::None);
        assert!(
            requests.insert(next.request.request_id.clone()),
            "repeated invocation"
        );
        let step = &mut next.request.arguments["steps"][0];
        let cursor = step["cursor"].as_str().expect("opaque continuation");
        assert!(cursors.insert(cursor.to_owned()), "repeated cursor");
        if let Some(budget) = budget {
            step["budget"] = json!(budget);
        }
        (page, wire_bytes) = read_on_peer(peer, &next.request).unwrap();
    }
}

pub(super) fn structured_read_without_deadline(
    peer: &mut Peer,
    arguments: Value,
) -> Result<(ReadPage, usize), String> {
    let mut request = RunnableRequest::new("rows", arguments, uuid::Uuid::now_v7().to_string());
    request.deadline = command_surface::Deadline::None;
    request.format = command_surface::Format::Json;
    read_on_peer(peer, &request)
}

fn read_on_peer(peer: &mut Peer, request: &RunnableRequest) -> Result<(ReadPage, usize), String> {
    // Follow the returned request without supplying a missing format.
    assert_eq!(request.format, command_surface::Format::Json);
    let projected = crate::commands::declarations().mcp_call(request).unwrap();
    assert_eq!(projected["arguments"].get("deadline"), Some(&Value::Null));
    let (reply, wire_bytes) = peer.request_with_wire_bytes(json!({
        "jsonrpc":"2.0", "id":uuid::Uuid::now_v7().to_string(), "method":"tools/call", "params":projected
    }));
    assert!(reply["error"].is_null(), "{reply}");
    let result = &reply["result"];
    let failed = result["isError"].as_bool().unwrap_or(false);
    let text = result["content"][0]["text"].as_str().unwrap_or_default();
    // A client that consumes text alone must see the same page and
    // runnable requests as a structured client, including on retries.
    assert_eq!(
        serde_json::from_str::<Value>(text).unwrap(),
        result["structuredContent"]
    );
    let page = decode_page(text, result["structuredContent"].clone(), failed)
        .map_err(|error| error.message)?;
    Ok((page, wire_bytes))
}

fn text_items(items: &[ReadItem]) -> Vec<&str> {
    items
        .iter()
        .filter_map(|item| match &item.kind {
            ItemKind::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect()
}

fn decode_page(
    text: &str,
    structured: Value,
    failed: bool,
) -> Result<ReadPage, command_surface::Failure> {
    let answer: command_surface::Answer<Value> = serde_json::from_value(structured).unwrap();
    assert_eq!(failed, answer.is_error(), "{text}");
    if failed {
        let error = crate::test_answers::refusal(answer);
        assert!(text.contains(&error.message), "{text}");
        Err(error)
    } else {
        Ok(crate::test_answers::read(answer))
    }
}

pub(crate) fn execute_ready(
    archive: &HomePaths,
    ready: &ReadyCall,
) -> Result<ReadPage, command_surface::Failure> {
    let request = RunnableRequest {
        format: command_surface::Format::Json,
        ..ready.request.clone()
    };
    let projected = crate::commands::declarations().mcp_call(&request).unwrap();
    let name = projected["name"].as_str().expect("generated MCP tool name");
    let arguments = projected["arguments"]
        .as_object()
        .expect("generated complete envelope")
        .clone();
    let (text, structured, failed) = call_with_limit(
        archive,
        name,
        arguments,
        None,
        &CancellationToken::new(),
        None,
    )
    .expect("execute the ready MCP request");
    decode_page(&text, structured, failed)
}

#[test]
fn mcp_read_pages_execute_the_generated_continuation_without_losing_unicode() {
    let source = "synthetic MCP prompt λ🙂 boundary ".repeat(1000);
    let daemon = test_daemon::start(&source);
    let archive = polylogue_store::paths::HomePaths::of(&daemon.daemon.archive.root);
    let mut peer = Peer::initialized(&archive);
    let first = structured_read_without_deadline(
        &mut peer,
        json!({"selection":"session:claude-code:s1", "steps":[{"verb":"read", "budget":256}]}),
    )
    .unwrap();
    let first_next = first
        .0
        .document
        .footer
        .next
        .clone()
        .expect("bounded first page has continuation");
    let (continued, _) = read_on_peer(&mut peer, &first_next.request).unwrap();
    let (retried, _) = read_on_peer(&mut peer, &first_next.request).unwrap();
    assert!(!continued.document.items.is_empty());
    assert_eq!(retried.document.items, continued.document.items);
    assert_eq!(retried.snapshot.selection, continued.snapshot.selection);
    let mut invalid = first_next.clone();
    invalid.request.arguments["steps"][0]["view"] = json!("dialogue");
    let error = execute_ready(&archive, &invalid).unwrap_err();
    // docs/query.md: "a cursor from another question is `invalid_query`";
    // a read continuation with other arguments is refused the same way.
    assert_eq!(error.code.as_deref(), Some("invalid_query"));
    assert_eq!(
        error.message,
        "the read cursor belongs to another reading: its options or format differ; repeat those of its first page, or read again without the cursor"
    );
    let (items, pages) = collect(&mut peer, first, Some(512), false);
    assert!(pages > 1);
    assert_eq!(text_items(&items), [source.as_str()]);
    assert_eq!(
        items
            .iter()
            .filter(|item| matches!(item.kind, ItemKind::MessageHeader { .. }))
            .count(),
        1,
        "the source message header is delivered once"
    );
}

#[test]
fn budgeted_mcp_output_contains_one_bounded_layout_and_no_duplicate_source_records() {
    let source = "synthetic word ".repeat(10000);
    let daemon = test_daemon::start(&source);
    let archive = polylogue_store::paths::HomePaths::of(&daemon.daemon.archive.root);
    let mut peer = Peer::initialized(&archive);
    let first = structured_read_without_deadline(
        &mut peer,
        json!({"selection":"session:claude-code:s1", "steps":[{"verb":"read", "budget":2048}]}),
    )
    .unwrap();
    assert!(first.0.document.footer.next.is_some());
    let (items, pages) = collect(&mut peer, first, None, true);
    assert!(pages > 1);
    assert_eq!(text_items(&items), [source.as_str()]);
    assert_eq!(
        items
            .iter()
            .filter(|item| matches!(item.kind, ItemKind::MessageHeader { .. }))
            .count(),
        1,
        "the source message header is delivered once"
    );
    let error = call(
        &archive,
        "rows",
        args(
            json!({"selection":"session:claude-code:s1", "steps":[{"verb":"read", "slices":true}]}),
        ),
    )
    .unwrap_err();
    assert!(error.contains("bad_request"), "{error}");
}

#[test]
fn an_omitted_read_deadline_stays_default_in_the_next_call() {
    let daemon = test_daemon::start(&"small default read fragment ".repeat(100));
    let archive = polylogue_store::paths::HomePaths::of(&daemon.daemon.archive.root);
    let answer = structured_call_as(
        &archive,
        "rows",
        args(
            json!({"selection":"session:claude-code:s1", "steps":[{"verb":"read", "budget":256}]}),
        ),
        &uuid::Uuid::now_v7().to_string(),
    );
    let page = crate::test_answers::read(answer);
    let next = page
        .document
        .footer
        .next
        .expect("small bounded root has a next call");
    let call = crate::commands::declarations()
        .mcp_call(&next.request)
        .unwrap();
    let envelope = &call["arguments"];
    assert!(
        envelope.get("deadline").is_none(),
        "default is represented by omission"
    );
    let child = crate::commands::declarations()
        .parse_mcp_call(call["name"].as_str().unwrap(), envelope.clone())
        .unwrap();
    assert_eq!(child.deadline, command_surface::Deadline::Default);
    assert!(
        child.cursor.is_none(),
        "the read step owns its continuation"
    );
    let rows: crate::protocol::line::Rows = serde_json::from_value(child.arguments).unwrap();
    let [crate::protocol::verbs::Step::Read(read)] = rows.steps.as_slice() else {
        panic!("one continued read")
    };
    assert!(read.cursor.is_some());
    let continued = execute_ready(&archive, &next).unwrap();
    assert_eq!(continued.snapshot.selection, page.snapshot.selection);
}

/// In text mode a model reads the page and, after it, the call that reads
/// the next one, which runs unchanged.
#[test]
fn a_text_page_ends_with_its_runnable_continuation() {
    let source = "synthetic continued prompt ".repeat(1000);
    let daemon = test_daemon::start(&source);
    let archive = polylogue_store::paths::HomePaths::of(&daemon.daemon.archive.root);
    let mut peer = Peer::initialized(&archive);
    let request = RunnableRequest {
        deadline: command_surface::Deadline::None,
        ..RunnableRequest::new(
            "rows",
            json!({"selection":"session:claude-code:s1", "steps":[{"verb":"read", "budget":256}]}),
            "text-continuation",
        )
    };
    let projected = crate::commands::declarations().mcp_call(&request).unwrap();
    let reply = peer.request(json!({
        "jsonrpc":"2.0", "id":1, "method":"tools/call", "params":projected
    }));
    let result = &reply["result"];
    assert_eq!(result["isError"], false, "{reply}");
    assert!(result["structuredContent"].is_null(), "{reply}");
    let text = result["content"][0]["text"].as_str().unwrap();
    let call = text
        .lines()
        .find_map(|line| line.strip_prefix("next: next page: polylogue_read "))
        .unwrap_or_else(|| panic!("no continuation: {text}"));
    let arguments: Value = serde_json::from_str(call).unwrap();
    let reply = peer.request(json!({
        "jsonrpc":"2.0", "id":2, "method":"tools/call",
        "params": {"name": "polylogue_read", "arguments": arguments}
    }));
    assert_eq!(reply["result"]["isError"], false, "{reply}");
    let second = reply["result"]["content"][0]["text"].as_str().unwrap();
    assert_ne!(second, text);
    assert!(second.contains("synthetic continued prompt"), "{second}");
}

/// A model reads a long note on a page in full, across its text pages.
#[test]
fn a_long_page_slot_is_read_whole_in_text() {
    let daemon = test_daemon::start("seed");
    let note: String = (0..1_500)
        .map(|n| format!("row {n:05} of a synthetic note.\n"))
        .collect();
    for step in [
        json!({"verb": "note", "text": "Triage", "as": "page"}),
        json!({"verb": "note", "text": note, "section": "Evidence"}),
    ] {
        let write =
            test_daemon::Call::new("rows", json!({"selection":"page:triage", "steps":[step]}));
        crate::test_answers::step(write.answer(&daemon.daemon));
    }
    let archive = polylogue_store::paths::HomePaths::of(&daemon.daemon.archive.root);
    let mut peer = Peer::initialized(&archive);
    let mut arguments = json!({"operation":"rows", "arguments":{"selection":"page:triage", "steps":[{"verb":"read"}]}, "deadline":null});
    let mut read = String::new();
    for id in 1.. {
        assert!(id < 50, "the page ends");
        let reply = peer.request(json!({
            "jsonrpc":"2.0", "id":id, "method":"tools/call",
            "params": {"name": "polylogue_read", "arguments": arguments}
        }));
        assert_eq!(reply["result"]["isError"], false, "{reply}");
        let text = reply["result"]["content"][0]["text"].as_str().unwrap();
        read.push_str(text);
        let Some(next) = text
            .lines()
            .find_map(|line| line.strip_prefix("next: next page: polylogue_read "))
        else {
            break;
        };
        arguments = serde_json::from_str(next).unwrap();
    }
    for line in note.lines() {
        assert_eq!(read.matches(line).count(), 1, "{line}");
    }
}
