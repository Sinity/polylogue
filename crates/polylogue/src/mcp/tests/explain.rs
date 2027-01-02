use super::*;

#[test]
fn help_pages_declarations_and_lines_explain_queries() {
    let w = test_daemon::start("grammar discovery");
    let archive = polylogue_store::paths::HomePaths::of(&w.daemon.archive.root);
    assert!(operations(ToolAccess::Read).any(|command| command.name == "help"));
    let page: serde_json::Value = serde_json::from_str(
        &call(
            &archive,
            "help",
            args(json!({"topic": "fields", "page_size": 1})),
        )
        .unwrap(),
    )
    .unwrap();
    let next = page["next"].as_str().unwrap();
    let second: serde_json::Value = serde_json::from_str(
        &call_page(
            &archive,
            "help",
            json!({"topic":"fields","page_size":1}),
            Some(next),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(second["subject"], "fields");
    assert_ne!(page["entries"], second["entries"]);
    let query = call(
        &archive,
        "rows",
        args(json!({"selection": "tool_calls where outcome:error", "explain":true})),
    )
    .unwrap();
    assert!(
        query.contains("tool_calls") && query.contains("order:") && query.contains("format"),
        "{query}"
    );
    assert!(!query.contains("SELECT ") && query.len() < 1500, "{query}");
    let answer = structured_call_as(
        &archive,
        "rows",
        args(json!({"selection":"tool_calls where outcome:error","explain":true})),
        "explain-structured",
    );
    let program = &answer.value().unwrap()["reply"]["plan"]["explanation"]["program"];
    assert_eq!(program["unit"], "tool_calls");
    assert!(program["statements"].is_object());
    let rows = call(&archive, "help", args(json!({"topic":"rows"}))).unwrap();
    assert!(
        rows.contains("polylogue_read") && rows.contains("title:unknown"),
        "{rows}"
    );
    let error = call(
        &archive,
        "rows",
        args(json!({"selection":"messages where invalid:x", "explain":true})),
    )
    .unwrap_err();
    // docs/interfaces.md, exit codes: an unknown field has its own code.
    assert!(error.starts_with("error (unknown_field):"), "{error}");
}

#[test]
fn explain_preserves_query_error_kinds_and_correction_hints() {
    let w = test_daemon::start("grammar correction");
    let archive = polylogue_store::paths::HomePaths::of(&w.daemon.archive.root);
    let error = call(
        &archive,
        "rows",
        args(json!({"selection": "\"unclosed phrase", "explain":true})),
    )
    .unwrap_err();
    assert!(error.starts_with("error (invalid_query):"), "{error}");
    assert!(
        error.contains("did you mean: \"unclosed phrase\""),
        "{error}"
    );
}

#[test]
fn published_mcp_calls_parse_with_the_serving_declarations() {
    let check = |text: &str| {
        for line in text.lines() {
            for tool in ToolAccess::ALL {
                for (i, name) in line.match_indices(tool.name()) {
                    let tail = &line[i + name.len()..];
                    let body = tail.trim_start();
                    if !body.starts_with('{') {
                        continue;
                    }
                    let mut stream = serde_json::Deserializer::from_str(body).into_iter::<Value>();
                    let args = stream
                        .next()
                        .unwrap()
                        .unwrap_or_else(|e| panic!("{line}: {e}"));
                    crate::commands::declarations()
                        .parse_mcp_call(tool.name(), args)
                        .unwrap_or_else(|e| panic!("{line}: {e:?}"));
                }
            }
        }
    };
    check(crate::explain::text());
    let docs = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs");
    for entry in std::fs::read_dir(docs).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|ext| ext == "md") && !path.ends_with("unbuilt.md") {
            check(&std::fs::read_to_string(path).unwrap());
        }
    }
    let tools = tools();
    let bytes = serde_json::to_vec(&tools).unwrap().len();
    assert!(bytes <= 10000, "compact tool list: {bytes} bytes");
    for tool in tools {
        check(tool["description"].as_str().unwrap());
    }
    for tool in ToolAccess::ALL {
        let example = tool.text().example;
        let args = serde_json::from_str(&example).unwrap();
        crate::commands::declarations()
            .parse_mcp_call(tool.name(), args)
            .unwrap_or_else(|e| panic!("{example}: {e:?}"));
    }
    let card = crate::explain::card();
    for (i, _) in card.match_indices(r#"{"arguments":"#) {
        let args = serde_json::Deserializer::from_str(&card[i..])
            .into_iter::<Value>()
            .next()
            .unwrap()
            .unwrap();
        crate::commands::declarations()
            .parse_mcp_call("polylogue_read", args)
            .unwrap();
    }
}
