//! Search operations use the same answers on the socket, HTTP and MCP.
//! Blocking surfaces run outside the runtime used for HTTP exchanges.
use super::*;
use serde_json::{Value, json};
use web_shell::encode_url_component as enc;

/// The rows of a query that matches something.
fn data(r: &Reader, text: &str, cursor: Option<String>) -> Value {
    crate::test_answers::ok(
        crate::test_daemon::Call::new(
            "rows",
            serde_json::json!({"selection": text, "page_size": Some(50), "why": true}),
        )
        .cursor(cursor.as_deref())
        .answer(&r.web.daemon),
    )["reply"]
        .clone()
}

#[test]
fn facet_counts_cover_the_population_beyond_the_visible_page() {
    let r = reader();
    for n in 0..120 {
        std::fs::write(
            r.w.home
                .join(format!(".claude/projects/-p/extra-{n}.jsonl")),
            polylogue_testkit::claude_user(
                &format!("u-{n}"),
                &format!("extra-{n}"),
                "synthetic parser prompt",
            ),
        )
        .unwrap();
    }
    r.w.wait_for(|s| s["store"]["sessions_physical"] == 121 && s["store"]["search_pending"] == 0);
    let text = "sessions where (parser OR missing) origin:claude-code";
    let counts = data(&r, &format!("{text} | group by origin | count"), None);
    assert_eq!(counts["rows"][0]["count"], 121, "{counts}");
    let mut cursor = None;
    let mut ids = std::collections::HashSet::new();
    loop {
        let answer = data(&r, text, cursor);
        assert!(answer["rows"].as_array().unwrap().len() <= 50);
        for row in answer["rows"].as_array().unwrap() {
            assert!(ids.insert(row["id"].as_str().unwrap().to_owned()));
        }
        cursor = answer["next"].as_str().map(str::to_owned);
        if cursor.is_none() {
            break;
        }
    }
    assert_eq!(ids.len(), 121);
}

#[test]
fn the_rows_api_pages_back_with_the_previous_cursor_of_its_reply() {
    let r = reader();
    for n in 2..=3 {
        std::fs::write(
            r.w.home.join(format!(".claude/projects/-p/s{n}.jsonl")),
            polylogue_testkit::claude_user(&format!("u{n}"), &format!("s{n}"), "another prompt"),
        )
        .unwrap();
    }
    r.w.wait_for(|s| s["store"]["sessions_physical"] == 3);
    let page = |cursor: Option<String>| {
        let mut path = format!(
            "/api/v1/rows?selection={}&fields=id&page_size=2",
            enc("sessions | sort by id")
        );
        if let Some(cursor) = cursor {
            path.push_str(&format!("&cursor={}", enc(&cursor)));
        }
        let (status, _, raw) =
            rt().block_on(send(&r, authed(get(&path)).body(Body::empty()).unwrap()));
        assert_eq!(status, StatusCode::OK, "{raw}");
        serde_json::from_str::<Value>(&raw).unwrap()
    };
    let cursor = |page: &Value, name: &str| page[name].as_str().map(str::to_owned);
    let first = page(None);
    assert_eq!(first["offset"], 0);
    assert!(first["previous"].is_null(), "{first}");
    let second = page(cursor(&first, "next"));
    assert_eq!(second["rows"], json!([{"id":"claude-code:s3"}]));
    assert_eq!(second["offset"], 2);
    let back = page(cursor(&second, "previous"));
    assert_eq!(back["rows"], first["rows"]);
    assert_eq!(back["offset"], 0);
    assert!(back["previous"].is_null(), "{back}");
}

fn write_without_id(r: &Reader, body: Value) {
    let request = own_origin(authed(post("/api/v1/rows")))
        .body(Body::from(body.to_string()))
        .unwrap();
    let (status, _, raw) = rt().block_on(send(r, request));
    assert_eq!(status, StatusCode::OK, "{raw}");
    let result: Value = serde_json::from_str(&raw).unwrap();
    assert!(result.get("error").is_none(), "{result}");
}

fn references(r: &Reader, selection: &str) -> Vec<Value> {
    let path = format!("/api/v1/rows?selection={}", enc(selection));
    let request = authed(get(&path)).body(Body::empty()).unwrap();
    let (status, _, raw) = rt().block_on(send(r, request));
    assert_eq!(status, StatusCode::OK, "{raw}");
    serde_json::from_str::<Value>(&raw).unwrap()["references"]
        .as_array()
        .unwrap()
        .clone()
}

#[test]
fn http_reapplies_a_withdrawn_tag_but_retries_a_mixed_write_once() {
    let r = reader();
    test_daemon::check_state_retries(
        |selection, steps| write_without_id(&r, json!({"selection":selection,"steps":steps})),
        |selection| references(&r, selection),
    );
}

#[test]
fn http_reapplies_field_answers_and_verdicts_without_a_request_id() {
    let r = reader();
    let session = "session:claude-code:s1";
    write_without_id(
        &r,
        json!({"steps":[{"verb":"field","name":"work/done","instruction":"Is the work finished?","type":"enum","values":["yes","no"],"on":["sessions"]}]}),
    );
    let yes = json!({"selection":session,"steps":[{"verb":"set","answer":"work/done=yes"}]});
    let line = json!({"target":session,"field":"work/done","value":"no"}).to_string();
    let no = json!({"steps":[{"verb":"fill","lines":line}]});
    for _ in 0..2 {
        for (request, answer) in [(&yes, "yes"), (&no, "no")] {
            for _ in 0..2 {
                write_without_id(&r, request.clone());
                assert_eq!(
                    references(&r, &format!("sessions where work/done:{answer}")).len(),
                    1
                );
            }
        }
    }

    use polylogue_model::{
        Author, Origin,
        authorship::{Authorship, Channel},
    };
    let proposal = test_daemon::Call::new(
        "rows",
        json!({"selection":session,"steps":[{"verb":"note","text":"proposal"}]}),
    )
    .id("proposal")
    .authorship(Authorship {
        author: Author::AgentOrigin(Origin::new("codex").unwrap()),
        via: Channel::Mcp,
    })
    .answer(&r.web.daemon);
    crate::test_answers::step(proposal);
    let note = &references(&r, "annotations where kind:note")[0];
    // Only the operator's judgment counts. An in-process request has no peer.
    let mut server = start_on(Arc::clone(&r.web.daemon), 0).unwrap();
    for (verdict, state) in [
        ("accept", "accepted"),
        ("reject", "rejected"),
        ("accept", "accepted"),
    ] {
        for _ in 0..2 {
            super::authorship::post_from(
                &server,
                json!({"selection":note,"steps":[{"verb":"judge","verdict":verdict}]}),
                &[],
            );
            assert_eq!(
                references(&r, &format!("annotations where kind:note judged:{state}")).len(),
                1
            );
        }
    }
    server.shutdown().unwrap();
}

#[test]
fn search_writes_are_available_through_the_command_table() {
    let r = reader();
    rt().block_on(async {
        for (id, name) in [("saved-search", Some("parser")), ("kept-search", None)] {
            let body = json!({"request_id":id,"selection":"sessions where parser","steps":[{"verb":"save","name":name}]});
            for repeat in [false, true] {
                let (status, _, raw) = send(&r, own_origin(authed(post("/api/v1/rows"))).body(Body::from(body.to_string())).unwrap()).await;
                assert_eq!(status, StatusCode::OK, "{raw}");
                let value: Value = serde_json::from_str(&raw).unwrap();
                assert_eq!(value["repeat"], repeat);
                if name.is_some() { assert_eq!(value["saved"]["new_revision"], true); }
            }
        }
    });
    for selection in ["query:parser", "result:kept-search-1"] {
        let rows = data(&r, selection, None)["rows"].clone();
        assert_eq!(rows.as_array().unwrap().len(), 1, "{selection}");
        assert_eq!(rows[0]["id"], "claude-code:s1", "{selection}");
    }
    let kept = crate::mcp::tests::structured_call_as(
        &polylogue_store::paths::HomePaths::of(&r.web.daemon.archive.root),
        "rows",
        json!({"selection":"sessions where parser","steps":[{"verb":"save"}]})
            .as_object()
            .unwrap()
            .clone(),
        "mcp-kept",
    );
    let crate::protocol::line::StepAnswer::Saved(kept) = crate::test_answers::step(kept) else {
        panic!("expected saved selection")
    };
    assert_eq!(kept.saved_rows.result.as_str(), "result:mcp-kept-1");
}

#[test]
fn filtered_semantic_and_mixed_results_keep_lower_ranked_matches() {
    let r = reader();
    std::fs::write(
        r.w.home.join(".claude/projects/-p/other.jsonl"),
        polylogue_testkit::claude_user("other-u", "other", "synthetic parser match"),
    )
    .unwrap();
    r.w.wait_for(|s| s["store"]["messages"] == 2 && s["store"]["search_pending"] == 0);
    let provider = r.w.local_embeddings();
    let http = rt();
    for source in [
        "sessions where -id:claude-code:s1 similar:\"parser\"",
        "sessions where -id:claude-code:s1 parser similar:\"parser\"",
    ] {
        let text = format!("{source} origin:claude-code");
        let answer = data(&r, &text, None);
        assert_eq!(answer["rows"].as_array().unwrap().len(), 1, "{answer}");
        assert_eq!(answer["rows"][0]["id"], "claude-code:other");
        let (_, _, raw) = http.block_on(send(
            &r,
            authed(get(&format!(
                "/api/v1/rows?selection={}&page_size=50&why=true",
                enc(&text)
            )))
            .body(Body::empty())
            .unwrap(),
        ));
        let api: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(api["rows"], answer["rows"]);
        let args = json!({"selection":text,"page_size":50,"why":true})
            .as_object()
            .unwrap()
            .clone();
        let mcp = crate::mcp::tests::structured_call_as(
            &polylogue_store::paths::HomePaths::of(&r.web.daemon.archive.root),
            "rows",
            args,
            "web-semantic-parity",
        );
        assert_eq!(api["rows"], mcp.value().unwrap()["reply"]["rows"]);
        let (status, _, raw) = http.block_on(send(
            &r,
            own_origin(authed(post("/api/v1/rows")))
                .body(Body::from(
                    json!({"request_id":format!("save-{source}"),"selection":text,"steps":[{"verb":"save"}]}).to_string(),
                ))
                .unwrap(),
        ));
        assert_eq!(status, StatusCode::OK, "{raw}");
        let outcome: Value = serde_json::from_str(&raw).unwrap();
        let kept = data(
            &r,
            &format!(
                "result:{}",
                serde_json::to_string(
                    outcome["saved_rows"]["result"]
                        .as_str()
                        .unwrap()
                        .strip_prefix("result:")
                        .unwrap()
                )
                .unwrap()
            ),
            None,
        );
        assert_eq!(kept["rows"].as_array().unwrap().len(), 1, "{kept}");
        assert_eq!(kept["rows"][0]["id"], "claude-code:other");
    }
    provider.join().unwrap();
}

#[test]
fn filtered_search_has_the_same_rows_on_every_surface() {
    let r = reader();
    let http = rt();
    for text in [
        "messages where (parser OR absent) -role:assistant",
        "sessions where origin:claude-code parser",
        "messages where origin:claude-code similar:\"parser\"",
        "messages where origin:claude-code parser similar:\"parser\"",
    ] {
        let request = command_surface::RunnableRequest::new(
            "rows",
            serde_json::json!({"selection": text, "page_size": 50, "why": true}),
            "socket-query",
        );
        let socket = crate::client::call(&r.web.daemon.address().socket, &request).unwrap();
        let response = http
            .block_on(
                router(Arc::clone(&r.web)).oneshot(
                    authed(get(&format!(
                        "/api/v1/rows?selection={}&page_size=50&why=true",
                        enc(text)
                    )))
                    .body(Body::empty())
                    .unwrap(),
                ),
            )
            .unwrap();
        let status = response.status();
        let raw = String::from_utf8(
            http.block_on(to_bytes(response.into_body(), usize::MAX))
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        let api: command_surface::Answer<Value> = serde_json::from_str(&raw).unwrap();
        match crate::protocol::into_value(socket) {
            Ok(answer) => {
                assert_eq!(status, StatusCode::OK, "{raw}");
                assert_eq!(
                    api.value().unwrap()["reply"]["rows"],
                    answer["reply"]["rows"],
                    "{text}"
                );
                let args = json!({"selection":text,"page_size":50,"why":true})
                    .as_object()
                    .unwrap()
                    .clone();
                let mcp = crate::mcp::tests::structured_call_as(
                    &polylogue_store::paths::HomePaths::of(&r.web.daemon.archive.root),
                    "rows",
                    args,
                    "web-search-parity",
                );
                assert_eq!(
                    api.value().unwrap()["reply"]["rows"],
                    mcp.value().unwrap()["reply"]["rows"]
                );
            }
            Err(failure) => {
                assert_ne!(status, StatusCode::OK, "{raw}");
                let command_surface::Outcome::Error(error) = api.outcome else {
                    panic!("{text}: {raw}")
                };
                assert_eq!(error.code, failure.code);
            }
        }
    }
}

#[test]
fn the_query_field_and_the_api_read_a_saved_name_as_its_saved_query() {
    let r = reader();
    rt().block_on(async {
        // As a search, `recent` matches no word of the one session's prompt.
        let (status, _, page) = send(
            &r,
            authed(get("/search?q=recent")).body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{page}");
        assert_eq!(session_hrefs(&page), ["/s/claude-code%3As1"]);
        let (status, _, raw) = send(
            &r,
            authed(get("/api/v1/rows?selection=recent"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{raw}");
        let listing: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(listing["rows"][0]["id"], "claude-code:s1", "{raw}");
        assert_eq!(listing["ranked"], false);
        // `waiting` is also a field, which the query language refuses bare.
        let (status, _, page) = send(
            &r,
            authed(get("/search?q=waiting"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{page}");
        assert_eq!(page.matches("role=\"alert\"").count(), 0, "{page}");
    });
}

#[test]
fn discovery_in_the_reader_opens_the_visible_revision_without_changing_the_api() {
    let r = reader();
    let answer = test_daemon::Call::new(
        "rows",
        json!({
            "selection":"session:claude-code:s1",
            "steps":[{"verb":"note","as":"decision","text":"quincearrival use <Tuesday>"}]
        }),
    )
    .id("fruit")
    .answer(&r.web.daemon);
    crate::test_answers::step(answer);
    let note = references(&r, "annotations where kind:decision")[0]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(note.contains('@'));
    let href = format!("/a/{}", enc(&note));
    rt().block_on(async {
        let (status, _, page) = send(
            &r,
            authed(get("/search?q=quincearrival"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{page}");
        assert!(
            page.contains(&href)
                && page.contains("&lt;Tuesday&gt;")
                && page.contains("/s/claude-code%3As1"),
            "{page}"
        );
        let (status, _, opened) = send(&r, authed(get(&href)).body(Body::empty()).unwrap()).await;
        assert_eq!(status, StatusCode::OK, "{opened}");
        assert!(opened.contains("quincearrival"));
    });
    assert!(references(&r, "quincearrival").is_empty());
}
