use super::*;

#[test]
fn completion_route_uses_full_query_cursor_and_preserves_the_suffix() {
    let daemon = crate::test_daemon::start("MCP query completion");
    let archive = daemon.daemon.archive.paths();
    let reply = super::super::tests::Peer::initialized(archive).request(json!({
        "jsonrpc":"2.0","id":1,"method":"completion/complete",
        "params":{"ref":{"type":"ref/prompt","name":"query"},"argument":{"name":"query","value":"live: | measure count"},
            "_meta":{"polylogue/position":5}}
    }));
    assert!(reply.get("error").is_none(), "{reply}");
    let rich: crate::protocol::complete::Answer =
        serde_json::from_value(reply["result"]["_meta"]["polylogue/completions"].clone()).unwrap();
    assert!(!rich.is_empty());
    let values = reply["result"]["completion"]["values"].as_array().unwrap();
    assert_eq!(values.len(), rich.len());
    // Each value is the query text with the span before the cursor
    // replaced by the completion, so the text after the cursor is kept.
    let text = "live: | measure count";
    let completions = reply["result"]["_meta"]["polylogue/completions"]
        .as_array()
        .unwrap();
    for (value, completion) in values.iter().zip(completions) {
        let start = completion["replace"]["start"].as_u64().unwrap() as usize;
        let end = completion["replace"]["end"].as_u64().unwrap() as usize;
        assert!(end <= 5, "{completion}");
        assert_eq!(
            value.as_str().unwrap(),
            format!(
                "{}{}{}",
                &text[..start],
                completion["value"].as_str().unwrap(),
                &text[end..]
            )
        );
    }
    let (_, direct) = runtime()
        .unwrap()
        .block_on(run(
            &Target::Daemon(crate::client::Address::for_test(archive)),
            command_surface::RunnableRequest::new(
                "internal complete",
                json!({"text":"live: | measure count","position":5}),
                "complete-parity",
            ),
            None,
            None,
            &CancellationToken::new(),
            None,
            &Default::default(),
        ))
        .unwrap();
    assert!(!direct.is_error(), "{direct:?}");
    assert_eq!(
        reply["result"]["_meta"]["polylogue/completions"],
        *direct.value().unwrap()
    );
}

#[test]
fn completion_route_rejects_a_cursor_inside_a_utf8_character() {
    let daemon = crate::test_daemon::start("MCP completion boundary");
    let reply = super::super::tests::Peer::initialized(daemon.daemon.archive.paths()).request(json!({
        "jsonrpc":"2.0","id":2,"method":"completion/complete",
        "params":{"ref":{"type":"ref/prompt","name":"query"},"argument":{"name":"query","value":"é"},"_meta":{"polylogue/position":1}}
    }));
    assert_eq!(reply["error"]["data"]["outcome"], "error");
    assert_eq!(reply["error"]["data"]["error"]["kind"], "bad_request");
}

#[test]
fn completion_without_a_position_completes_at_the_end_of_the_text() {
    let daemon = crate::test_daemon::start("MCP default completion position");
    let archive = daemon.daemon.archive.paths();
    let mut session = super::super::tests::Peer::initialized(archive);
    let text = "live:";
    let mut complete = |meta: Value| {
        let reply = session.request(json!({
            "jsonrpc":"2.0","id":1,"method":"completion/complete",
            "params":{"ref":{"type":"ref/prompt","name":"query"},"argument":{"name":"query","value":text}, "_meta":meta}
        }));
        assert!(reply.get("error").is_none(), "{reply}");
        reply["result"].clone()
    };
    let default = complete(json!({}));
    let values = default["completion"]["values"]
        .as_array()
        .expect("completion values are an array");
    assert!(!values.is_empty());
    // Completing at the end of the text replaces a span that ends there, so
    // each value is the text before the span, then the completion.
    let completions = default["_meta"]["polylogue/completions"]
        .as_array()
        .unwrap();
    for (value, completion) in values.iter().zip(completions) {
        let start = completion["replace"]["start"].as_u64().unwrap() as usize;
        assert_eq!(completion["replace"]["end"], text.len(), "{completion}");
        assert_eq!(
            value.as_str().unwrap(),
            format!(
                "{}{}",
                &text[..start],
                completion["value"].as_str().unwrap()
            )
        );
    }
    let explicit = complete(json!({"polylogue/position": text.len()}));
    assert_eq!(default["completion"], explicit["completion"]);
}
