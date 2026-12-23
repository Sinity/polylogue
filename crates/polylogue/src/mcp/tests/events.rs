use super::*;
use polylogue_model::read::{ItemKind, ReadItem};

#[test]
fn mcp_reads_input_events_through_the_same_typed_reader_and_budget_cursor() {
    let daemon = test_daemon::start("independent conversation");
    let source = daemon.home.join("synthetic.atof.jsonl");
    let text = " exact MCP λ🙂 evidence ".repeat(500);
    let credential = "--secret=\"unfinished --token=\"synthetic-later-value\" tail";
    std::fs::write(&source,format!("{}\n",json!({"atof_version":"0.1","kind":"mark","uuid":"synthetic","name":"neutral","data":{"text":text,"credential":credential}}))).unwrap();
    let imported = crate::test_daemon::Call::new("import", serde_json::json!({"paths": [source]}))
        .id("mcp-event-fixture")
        .answer(&daemon.daemon);
    crate::test_answers::ok(imported);
    let archive = polylogue_store::paths::HomePaths::of(&daemon.daemon.archive.root);
    let answer = structured_call_as(
        &archive,
        "rows",
        args(json!({"selection":"events where source:hermes"})),
        "event-listing",
    );
    let listed = answer.value().expect("event listing");
    assert_eq!(listed["reply"]["count"], 1);
    let reference = format!(
        "event:{}",
        listed["reply"]["rows"][0]["id"].as_str().unwrap()
    );
    let mut peer = Peer::initialized(&archive);
    let ordinary = super::read_pages::structured_read_without_deadline(
        &mut peer,
        json!({"selection":reference,"steps":[{"verb":"read","format":"json"}]}),
    )
    .unwrap();
    let (ordinary, _) = super::read_pages::collect(&mut peer, ordinary, None, false);
    let events = |items: Vec<ReadItem>| {
        items
            .into_iter()
            .filter(|item| matches!(item.kind, ItemKind::Other { .. }))
            .collect::<Vec<_>>()
    };
    let ordinary = events(ordinary);
    let [item] = ordinary.as_slice() else {
        panic!("expected exactly one structured event: {ordinary:?}");
    };
    let ItemKind::Other { data, .. } = &item.kind else {
        unreachable!()
    };
    assert_eq!(data["event"]["data"]["data"]["text"], text);
    assert_eq!(data["event"]["data"]["data"]["credential"], credential);
    let first = super::read_pages::structured_read_without_deadline(
        &mut peer,
        json!({"selection":reference,"steps":[{"verb":"read","budget":128}]}),
    )
    .unwrap();
    let next = first
        .0
        .document
        .footer
        .next
        .clone()
        .expect("structured event is paged");
    let rows: crate::protocol::line::Rows =
        serde_json::from_value(next.request.arguments.clone()).unwrap();
    let [crate::protocol::verbs::Step::Read(read)] = rows.steps.as_slice() else {
        panic!("one continued event read")
    };
    let token = read.cursor.as_deref().unwrap();
    let encoded = hex::decode(token).expect("the shared cursor encoding is hex");
    let secret = b"synthetic-later-value";
    assert!(!encoded.windows(secret.len()).any(|bytes| bytes == secret));
    let mut wrong = next.clone();
    wrong.request.arguments["steps"][0]["view"] = json!("dialogue");
    let error = super::read_pages::execute_ready(&archive, &wrong).unwrap_err();
    // docs/query.md: "a cursor from another question is `invalid_query`";
    // a read continuation with other arguments is refused the same way.
    assert_eq!(error.code.as_deref(), Some("invalid_query"), "{error:?}");
    let (reconstructed, pages) = super::read_pages::collect(&mut peer, first, None, false);
    assert_eq!(events(reconstructed), ordinary);
    assert!(pages > 1);
}
