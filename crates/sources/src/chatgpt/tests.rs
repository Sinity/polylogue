use super::*;

use serde_json::json;

/// The rule as a file found at a location meets it: its first bytes alone.
fn recognize(path: &std::path::Path, head: &[u8]) -> bool {
    super::recognize(path, &crate::document::Head::new(head))
}

fn node(id: &str, parent: Option<&str>, message: Json) -> (String, Json) {
    (
        id.to_owned(),
        json!({"id": id, "parent": parent, "children": [], "message": message}),
    )
}

fn msg(id: &str, role: &str, time: f64, content: Json) -> Json {
    json!({"id": id, "author": {"role": role, "name": null}, "create_time": time,
           "content": content, "status": "finished_successfully", "recipient": "all",
           "metadata": {}})
}

fn text(parts: &[&str]) -> Json {
    json!({"content_type": "text", "parts": parts})
}

fn export(convs: &[Json]) -> crate::parse::ParseStep {
    let bytes = serde_json::to_vec(&Json::Array(convs.to_vec())).unwrap();
    crate::export::fixture::parse(&mut Parse::Export(Box::new(Export)), &bytes).unwrap()
}

fn conv(id: &str, current: &str, nodes: Vec<(String, Json)>) -> Json {
    let mapping: serde_json::Map<String, Json> = nodes.into_iter().collect();
    json!({"id": id, "conversation_id": id, "title": "T", "create_time": 1700000000.0,
           "update_time": 1700000009.0, "current_node": current, "mapping": mapping})
}

fn ids(step: &crate::parse::ParseStep) -> Vec<String> {
    step.output
        .messages
        .iter()
        .map(|r| r.message.id.native().to_string())
        .collect()
}

#[test]
fn every_branch_is_kept_and_the_active_leaf_is_marked() {
    let c = conv(
        "c1",
        "n-edit-answer",
        vec![
            node("root", None, Json::Null),
            node("n-q", Some("root"), msg("q", "user", 1.0, text(&["first"]))),
            node(
                "n-a",
                Some("n-q"),
                msg("a", "assistant", 2.0, text(&["one"])),
            ),
            node(
                "n-edit",
                Some("root"),
                msg("q2", "user", 3.0, text(&["edited"])),
            ),
            node(
                "n-edit-answer",
                Some("n-edit"),
                msg("a2", "assistant", 4.0, text(&["two"])),
            ),
        ],
    );
    let step = export(&[c]);
    assert_eq!(ids(&step), ["q", "a", "q2", "a2"]);
    let edited = &step.output.messages[2].message;
    assert_eq!(edited.parent, None, "the root holds no message");
    let answer = &step.output.messages[3].message;
    assert_eq!(answer.parent.as_ref().unwrap().native().as_str(), "q2");
    let leaf = step
        .output
        .events
        .iter()
        .find(|e| e.event.kind == "active_leaf")
        .unwrap();
    assert_eq!(leaf.event.after.as_ref().unwrap().native().as_str(), "a2");
    assert_eq!(step.counts.records, 5, "one conversation, four messages");
    assert_eq!(step.counts.used["text"], 4);
}

#[test]
fn tool_results_and_active_leaf_use_the_names_of_repeated_id_nodes() {
    let mut call = msg("shared", "assistant", 1.0, text(&["call"]));
    call["recipient"] = json!("python");
    let step = export(&[conv(
        "repeated",
        "result",
        vec![
            node("call", None, call),
            node(
                "result",
                Some("call"),
                msg("shared", "tool", 2.0, text(&["result"])),
            ),
        ],
    )]);
    let [call, result] = step.output.messages.as_slice() else {
        panic!("expected both nodes");
    };
    assert_eq!(call.message.id.native().as_str(), "node:6:shared:call");
    assert_eq!(result.message.id.native().as_str(), "node:6:shared:result");
    assert_eq!(result.message.parent.as_ref(), Some(&call.message.id));
    let [Block::ToolCall { call_id: name, .. }] = call.message.blocks.as_slice() else {
        panic!("expected a tool call");
    };
    let [
        Block::ToolResult {
            call_id: answered, ..
        },
    ] = result.message.blocks.as_slice()
    else {
        panic!("expected a tool result");
    };
    assert_eq!(name.as_deref(), Some("node:6:shared:call"));
    assert_eq!(answered, name);
    let leaf = step
        .output
        .events
        .iter()
        .find(|e| e.event.kind == "active_leaf")
        .unwrap();
    assert_eq!(leaf.event.after.as_ref(), Some(&result.message.id));
}

#[test]
fn every_result_of_a_tool_call_points_at_the_call() {
    let mut call = msg(
        "call",
        "assistant",
        2.0,
        json!({"content_type": "code", "language": "python", "text": "print(1)"}),
    );
    call["recipient"] = json!("python");
    let mut r1 = msg(
        "r1",
        "tool",
        3.0,
        json!({"content_type": "execution_output", "text": "1"}),
    );
    r1["author"]["name"] = json!("python");
    r1["metadata"] = json!({"aggregate_result": {"status": "failed_with_in_kernel_exception"}});
    let mut r2 = msg("r2", "tool", 4.0, text(&["more"]));
    r2["author"]["name"] = json!("python");
    let c = conv(
        "c2",
        "n-r2",
        vec![
            node("n-q", None, msg("q", "user", 1.0, text(&["run it"]))),
            node("n-call", Some("n-q"), call),
            node("n-r1", Some("n-call"), r1),
            node("n-r2", Some("n-r1"), r2),
        ],
    );
    let step = export(&[c]);
    let blocks: Vec<&Block> = step
        .output
        .messages
        .iter()
        .flat_map(|r| &r.message.blocks)
        .collect();
    match blocks[1] {
        Block::ToolCall {
            run_by_script: false,
            call_id,
            tool,
            command,
            ..
        } => {
            assert_eq!(call_id.as_deref(), Some("call"));
            assert_eq!(tool.as_deref(), Some("python"));
            assert_eq!(command.as_deref(), Some("print(1)"));
        }
        other => panic!("{other:?}"),
    }
    for (block, ok) in [(blocks[2], false), (blocks[3], true)] {
        match block {
            Block::ToolResult {
                call_id, outcome, ..
            } => {
                assert_eq!(call_id.as_deref(), Some("call"));
                assert_eq!(*outcome == ToolOutcome::Ok, ok);
            }
            other => panic!("{other:?}"),
        }
    }
    let r = &step.output.messages[2].message;
    assert_eq!(r.role, Role::User);
    assert_eq!(r.prompt_kind, Some(PromptKind::Harness));
}

#[test]
fn messages_sort_by_time_and_untimed_ones_keep_their_place() {
    let mut untimed = msg("b", "assistant", 0.0, text(&["b"]));
    untimed["create_time"] = Json::Null;
    let c = conv(
        "c3",
        "n-c",
        vec![
            node("n-c", Some("n-b"), msg("c", "user", 5.0, text(&["c"]))),
            node("n-a", None, msg("a", "user", 1.0, text(&["a"]))),
            node("n-b", Some("n-a"), untimed),
        ],
    );
    assert_eq!(ids(&export(&[c])), ["a", "b", "c"]);
}

#[test]
fn messages_with_rfc3339_times_sort_by_those_times() {
    let mut late = msg("late", "user", 0.0, text(&["late"]));
    late["create_time"] = Json::String("2024-03-01T10:00:05Z".into());
    let mut early = msg("early", "user", 0.0, text(&["early"]));
    early["create_time"] = Json::String("2024-03-01T10:00:01Z".into());
    let c = conv(
        "c4",
        "n-late",
        vec![
            node("n-late", Some("n-early"), late),
            node("n-early", None, early),
        ],
    );
    assert_eq!(ids(&export(&[c])), ["early", "late"]);
}

#[test]
fn empty_objects_and_broken_items_are_accounted_for() {
    let mut no_role = msg("x", "user", 1.0, text(&["x"]));
    no_role["author"] = json!({});
    let critic = msg("y", "critic", 2.0, text(&["y"]));
    let c = conv(
        "c4",
        "n-y",
        vec![node("n-x", None, no_role), node("n-y", Some("n-x"), critic)],
    );
    let step = export(&[json!({}), json!({"id": "c5"}), c]);
    assert_eq!(step.counts.records, 5);
    // docs/capture.md: a role the reader does not know is an unreadable record.
    assert_eq!(step.counts.unreadable["text: unknown role critic"], 1);
    assert_eq!(
        step.counts.skipped["conversation: empty object in the export"],
        1
    );
    assert_eq!(step.counts.unreadable["conversation: no mapping"], 1);
    assert_eq!(step.counts.unreadable["text: no author role"], 1);
    assert_eq!(step.counts.used["conversation"], 1);
}

#[test]
fn images_and_uploads_keep_their_file_ids() {
    let mut user = msg(
        "u",
        "user",
        1.0,
        json!({"content_type": "multimodal_text", "parts": [
            {"content_type": "image_asset_pointer", "asset_pointer": "file-service://file-AbC",
             "size_bytes": 1234, "width": 10, "height": 10},
            "what is this?"
        ]}),
    );
    user["metadata"] = json!({"attachments": [
        {"id": "file-Doc", "name": "notes.pdf", "size": 99, "mime_type": "application/pdf"}
    ]});
    let c = conv("c6", "n-u", vec![node("n-u", None, user)]);
    let step = export(&[c]);
    let blocks = &step.output.messages[0].message.blocks;
    match &blocks[0] {
        Block::Image(a) => {
            assert_eq!(a.source_id.as_deref(), Some("file-AbC"));
            assert_eq!(a.size, Some(1234));
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(
        blocks[1],
        Block::Text {
            text: "what is this?".into()
        }
    );
    match &blocks[2] {
        Block::File(a) => {
            assert_eq!(a.name.as_deref(), Some("notes.pdf"));
            assert_eq!(a.source_id.as_deref(), Some("file-Doc"));
            assert_eq!(a.size, Some(99));
            assert_eq!(a.media_type.as_deref(), Some("application/pdf"));
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_chat_branched_into_a_new_conversation_states_its_copied_messages() {
    let shared = || {
        vec![
            node("n-q", None, msg("q", "user", 1.0, text(&["question"]))),
            node(
                "n-a",
                Some("n-q"),
                msg("a", "assistant", 2.0, text(&["answer"])),
            ),
        ]
    };
    let mut original = conv("orig", "n-a", shared());
    original["create_time"] = json!(1.0);
    let mut nodes = shared();
    nodes.push(node(
        "n-b",
        Some("n-a"),
        msg("b", "user", 3.0, text(&["branch"])),
    ));
    let mut branch = conv("fork", "n-b", nodes);
    branch["create_time"] = json!(2.0);
    // The export lists newest first.
    let step = export(&[branch, original]);
    let by_session: Vec<(String, String)> = step
        .output
        .messages
        .iter()
        .map(|r| {
            (
                r.message.session.native().to_string(),
                r.message.id.native().to_string(),
            )
        })
        .collect();
    assert_eq!(
        by_session,
        [
            ("orig".into(), "q".into()),
            ("orig".into(), "a".into()),
            ("fork".into(), "q".into()),
            ("fork".into(), "a".into()),
            ("fork".into(), "b".into())
        ]
    );
    let link = &step.output.links[0];
    assert_eq!(link.kind, LinkKind::Fork);
    assert_eq!(link.parent.native().as_str(), "orig");
    assert_eq!(link.child.native().as_str(), "fork");
    assert_eq!(link.branch_point.as_ref().unwrap().native().as_str(), "a");
    let tail = &step.output.messages[4].message;
    assert_eq!(tail.parent.as_ref().unwrap().native().as_str(), "a");
    let run = CopyRun {
        parent: session_id(ORIGIN, "orig").unwrap(),
        child: session_id(ORIGIN, "fork").unwrap(),
        mode: CopyMode::Listed,
        source: None,
    };
    assert_eq!(
        step.output.copies,
        [("q", [1, 0]), ("a", [1, 1])].map(|(name, position)| CopyObservation::Member {
            run: run.clone(),
            message: message_id(ORIGIN, name).unwrap(),
            position,
            agreeing_blocks: None,
        })
    );
}

#[test]
fn recognizes_the_export_and_its_shards_only() {
    assert!(recognize(Path::new("/x/conversations.json"), b" [{"));
    assert!(recognize(
        Path::new("/x.zip!/conversations-012.json"),
        b"[]"
    ));
    assert!(!recognize(Path::new("/x/conversations.json"), b"{"));
    assert!(!recognize(Path::new("/x/shared_conversations.json"), b"["));
    assert!(recognize(
        Path::new("/x/conversations.json"),
        b"[\n  {\n    \"conversation_id\": \"0012\""
    ));
    // claude.ai's export has the same file name.
    assert!(!recognize(
        Path::new("/x/conversations.json"),
        b"[{\"uuid\": \"3b33\", \"name\": \"x\"}]"
    ));
}

#[test]
fn project_gpt_and_template_facts_keep_their_conversation_urls() {
    let mut project = conv("project-chat", "", vec![]);
    project["gizmo_id"] = json!("g-p-project");
    project["conversation_template_id"] = json!("template-opaque");
    let mut gpt = conv("gpt-chat", "", vec![]);
    gpt["gizmo_id"] = json!("g-custom");
    let mut plain = conv("plain-chat", "", vec![]);
    plain["gizmo_id"] = Json::Null;
    plain["conversation_template_id"] = json!("");
    plain.as_object_mut().unwrap().remove("update_time");
    let step = export(&[project, gpt, plain]);
    let facts: Vec<_> = step
        .output
        .events
        .iter()
        .filter(|row| row.event.kind == "conversation_facts")
        .collect();
    assert_eq!(facts.len(), 3);
    assert_eq!(
        facts
            .iter()
            .map(|event| &event.event.data)
            .collect::<Vec<_>>(),
        [
            &json!({"project":"g-p-project", "template":"template-opaque",
                    "web_url":"https://chatgpt.com/g/g-p-project/c/project-chat"}),
            &json!({"gpt":"g-custom", "web_url":"https://chatgpt.com/g/g-custom/c/gpt-chat"}),
            &json!({"web_url":"https://chatgpt.com/c/plain-chat"}),
        ],
    );
    for fact in &facts {
        let settings = step
            .output
            .events
            .iter()
            .find(|event| {
                event.event.kind == "conversation_settings"
                    && event.event.session == fact.event.session
            })
            .unwrap();
        assert_eq!(fact.event.at, settings.event.at);
        assert_eq!(fact.event.at_quality, settings.event.at_quality);
        assert_eq!(fact.event.at_precision, settings.event.at_precision);
        assert_eq!(fact.event.at_until, settings.event.at_until);
    }
    assert_eq!(facts[2].event.at, None);
    let original = step
        .output
        .events
        .iter()
        .find(|event| {
            event.event.kind == "conversation_settings"
                && event.event.session.as_ref().unwrap().native().as_str() == "project-chat"
        })
        .unwrap();
    assert_eq!(original.event.data["gizmo_id"], "g-p-project");
    assert_eq!(
        original.event.data["conversation_template_id"],
        "template-opaque"
    );
}

#[test]
fn async_task_fields_are_message_facts_and_keep_the_original_metadata() {
    let request = msg("request", "user", 0.5, text(&["Compare the records"]));
    let mut research = msg("research", "assistant", 1.0, text(&["Research started"]));
    research["metadata"] = json!({"async_task_id":"task-opaque",
        "async_task_title":"Compare the records", "async_task_type":"deep_research",
        "async_task_original_message_id":"request",
        "future_task_field":{"value":7}});
    let mut partial = msg("partial", "assistant", 2.0, text(&["Still running"]));
    partial["metadata"] = json!({"async_task_id":"", "async_task_title":"Known title"});
    // A result whose request is in another export keeps the request's ID and
    // gains no kind the source does not state.
    let mut report = msg("report", "assistant", 3.0, text(&["The report"]));
    report["metadata"] = json!({"is_async_task_result_message":true,
        "async_task_id":"task-two", "async_task_original_message_id":"elsewhere",
        "async_task_conversation_id":"other-chat",
        "async_task_created_at":"2026-01-01T00:00:00Z"});
    let mut plain = msg("plain", "assistant", 4.0, text(&["Ordinary"]));
    plain["metadata"] = json!({"is_async_task_result_message":false});
    let step = export(&[conv(
        "research-chat",
        "n4",
        vec![
            node("n0", None, request),
            node("n1", Some("n0"), research),
            node("n2", Some("n1"), partial),
            node("n3", Some("n2"), report),
            node("n4", Some("n3"), plain),
        ],
    )]);
    let rows = &step.output.messages;
    let tasks: Vec<_> = rows
        .iter()
        .flat_map(|row| row.message.blocks.iter())
        .filter_map(|block| match block {
            Block::Other { type_name, data } if type_name == "async_task" => Some(data),
            Block::Other { type_name, .. } if type_name == "research_task" => {
                panic!("an asynchronous task is not research unless its source says so")
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        tasks,
        [
            &json!({"id":"task-opaque", "title":"Compare the records", "kind":"deep_research",
                "request":"chatgpt:request"}),
            &json!({"title":"Known title"}),
            &json!({"id":"task-two", "request":"chatgpt:elsewhere",
                "conversation":"other-chat", "created_at":"2026-01-01T00:00:00Z",
                "result":true}),
        ]
    );
    assert_eq!(
        rows[1].message.attrs["metadata"]["future_task_field"],
        json!({"value":7})
    );
    assert!(
        matches!(&rows[1].message.blocks[0], Block::Text { text } if text == "Research started")
    );
}

#[test]
fn browsing_content_uses_the_same_fields_in_messages_and_tool_results() {
    // Exports write `tether_id` as a number. Every nonempty field is kept:
    // the first of each group under the shared name, the rest under their own.
    let cases = [
        (
            json!({"content_type":"tether_quote", "url":"https://example.test/one",
                "title":"Named result", "domain":"one.example", "text":"Main text",
                "snippet":"Short snippet", "result":"Rendered result", "tether_id":2840173,
                "ref_id":"turn0search1"}),
            json!({"content_type":"tether_quote", "url":"https://example.test/one",
                "title":"Named result", "domain":"one.example", "text":"Main text",
                "snippet":"Short snippet", "result":"Rendered result", "source_id":"2840173",
                "ref_id":"turn0search1"}),
        ),
        (
            json!({"content_type":"tether_browsing_display", "url":"https://example.test/two",
                "title":"", "domain":"fallback.example", "text":"", "snippet":"Snippet text",
                "result":"Rendered result", "tether_id":null, "ref_id":"ref-2"}),
            json!({"content_type":"tether_browsing_display", "url":"https://example.test/two",
                "title":"fallback.example", "text":"Snippet text", "result":"Rendered result",
                "source_id":"ref-2"}),
        ),
        (
            json!({"content_type":"sonic_webpage", "domain":"sonic.example", "result":"Result text"}),
            json!({"content_type":"sonic_webpage", "title":"sonic.example", "text":"Result text"}),
        ),
    ];
    for (content, expected) in cases {
        let mut call = msg("call", "assistant", 2.0, text(&["{}"]));
        call["recipient"] = json!("web.run");
        let step = export(&[conv(
            "browsing",
            "result-node",
            vec![
                node(
                    "visible-node",
                    None,
                    msg("visible", "assistant", 1.0, content.clone()),
                ),
                node("call-node", Some("visible-node"), call),
                node(
                    "result-node",
                    Some("call-node"),
                    msg("result", "tool", 3.0, content),
                ),
            ],
        )]);
        let rows = &step.output.messages;
        assert_eq!(rows.len(), 3);
        assert_eq!(
            rows[0].message.blocks,
            [Block::Other {
                type_name: "web_result".into(),
                data: expected.clone(),
            }]
        );
        let Block::ToolResult {
            call_id,
            outcome,
            output,
            data,
            ..
        } = &rows[2].message.blocks[0]
        else {
            panic!("browsing tool output must remain a tool result")
        };
        assert_eq!(call_id.as_deref(), Some("call"));
        assert_eq!(*outcome, ToolOutcome::Ok);
        assert_eq!(output.as_deref(), expected.str("text"));
        assert_eq!(data.as_ref(), Some(&expected));
        assert_eq!(rows[2].message.role, Role::User);
        assert_eq!(rows[2].message.prompt_kind, Some(PromptKind::Harness));
        assert_eq!(
            rows[2].message.parent.as_ref().unwrap().native().as_str(),
            "call"
        );
    }
}

#[test]
fn partial_browsing_content_does_not_invent_fields_or_change_unknown_content() {
    let missing = json!({"content_type":"tether_quote", "title":"", "text":"", "ref_id":""});
    let future = json!({"content_type":"future_browsing", "text":"still retained", "new":7});
    let step = export(&[conv(
        "partial-browsing",
        "n2",
        vec![
            node("n1", None, msg("partial", "assistant", 1.0, missing)),
            node(
                "n2",
                Some("n1"),
                msg("future", "assistant", 2.0, future.clone()),
            ),
        ],
    )]);
    assert_eq!(
        step.output.messages[0].message.blocks,
        [Block::Other {
            type_name: "web_result".into(),
            data: json!({"content_type":"tether_quote"}),
        }]
    );
    assert_eq!(
        step.output.messages[1].message.blocks,
        [Block::Other {
            type_name: "future_browsing".into(),
            data: future,
        }]
    );
}

#[test]
fn conversation_headers_can_start_with_project_or_template_fields() {
    for bytes in [
        br#"[{"gizmo_id":"g-p-project","conversation_id":"c","mapping":{}}]"#.as_slice(),
        br#"[{"conversation_template_id":"template","conversation_id":"c","mapping":{}}]"#
            .as_slice(),
    ] {
        assert!(recognize(Path::new("conversations.json"), bytes));
    }
}

#[test]
fn browsing_and_project_facts_match_between_export_and_browser_capture() {
    let mut message = msg(
        "shared-message",
        "assistant",
        1.0,
        json!({"content_type":"tether_quote", "text":"Recorded result", "ref_id":"shared-ref"}),
    );
    message["metadata"] = json!({"async_task_id":"shared-task", "async_task_type":"deep_research"});
    let mut conversation = conv("shared-chat", "n1", vec![node("n1", None, message)]);
    conversation["gizmo_id"] = json!("g-p-shared");
    conversation["conversation_template_id"] = json!("shared-template");
    let exported = export(&[conversation.clone()]);
    let bytes = serde_json::to_vec(&json!({
        "polylogue_capture_kind":"conversation", "schema_version":1, "source":"browser-extension",
        "provenance":{"source_url":"https://chatgpt.com/g/g-p-shared/c/shared-chat",
                      "captured_at":"2026-02-01T00:00:00Z", "capture_mode":"auto"},
        "provider_meta":{}, "raw_provider_payload":conversation,
        "session":{"provider":"chatgpt", "provider_session_id":"shared-chat", "turns":[]}
    }))
    .unwrap();
    let captured = crate::parse::run_document(&crate::browser_capture::Capture, &bytes).unwrap();
    assert_eq!(captured.output.messages.len(), 1);
    assert_eq!(
        captured.output.messages[0].message.id,
        exported.output.messages[0].message.id
    );
    assert_eq!(
        captured.output.messages[0].message.blocks,
        exported.output.messages[0].message.blocks
    );
    let facts = |step: &crate::parse::ParseStep| {
        step.output
            .events
            .iter()
            .filter(|row| row.event.kind == "conversation_facts")
            .map(|event| (event.event.session.clone(), event.event.data.clone()))
            .collect::<Vec<_>>()
    };
    let exported_facts = facts(&exported);
    assert_eq!(exported_facts.len(), 1);
    assert_eq!(facts(&captured), exported_facts);
}

#[test]
fn files_an_answer_links_in_its_sandbox_are_file_blocks_to_fetch() {
    let answer = msg(
        "a",
        "assistant",
        2.0,
        text(&[concat!(
            "Kit delivered.\n\n",
            "**[Download the ZIP](sandbox:/mnt/data/compiler-kit.zip)**\n",
            "[Checksum](sandbox:/mnt/data/compiler-kit.zip.sha256): `abc`\n",
            "See [the prompts dir](sandbox:/mnt/data/compiler-kit/prompts/), ",
            "again [the ZIP](sandbox:/mnt/data/compiler-kit.zip), ",
            "and the report at sandbox:/mnt/data/out/report.md."
        )]),
    );
    let question = msg(
        "u",
        "user",
        1.0,
        text(&["please regenerate sandbox:/mnt/data/old.zip"]),
    );
    let c = conv(
        "c9",
        "n-a",
        vec![
            node("n-u", None, question),
            node("n-a", Some("n-u"), answer),
        ],
    );
    let step = export(std::slice::from_ref(&c));
    let files = |index: usize| -> Vec<(Option<String>, Option<String>, Option<String>)> {
        step.output.messages[index]
            .message
            .blocks
            .iter()
            .filter_map(|block| match block {
                Block::File(a) => {
                    assert_eq!(a.direction, AttachmentDirection::Output);
                    assert_eq!(a.blob, None);
                    Some((a.name.clone(), a.url.clone(), a.source_id.clone()))
                }
                _ => None,
            })
            .collect()
    };
    let file = |name: &str, path: &str| {
        (
            Some(name.to_owned()),
            Some(format!("sandbox:{path}")),
            Some(format!("a:sandbox:{path}")),
        )
    };
    assert_eq!(files(0), []);
    assert_eq!(
        files(1),
        [
            file("compiler-kit.zip", "/mnt/data/compiler-kit.zip"),
            file(
                "compiler-kit.zip.sha256",
                "/mnt/data/compiler-kit.zip.sha256"
            ),
            file("report.md", "/mnt/data/out/report.md"),
        ]
    );
    // Capture lists them, by message, for the extension to fetch.
    let capture = serde_json::to_vec(&json!({
        "polylogue_capture_kind":"conversation", "schema_version":1, "source":"browser-extension",
        "provenance":{"source_url":"https://chatgpt.com/c/c9",
                      "captured_at":"2026-02-01T00:00:00Z", "capture_mode":"auto"},
        "provider_meta":{}, "raw_provider_payload":c,
        "session":{"provider":"chatgpt", "provider_session_id":"c9", "turns":[]}
    }))
    .unwrap();
    let listed = crate::browser_capture::files(&capture).unwrap();
    let urls: Vec<&str> = listed["files"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|file| file["message"] == "a")
        .map(|file| file["url"].as_str().unwrap())
        .collect();
    assert_eq!(
        urls,
        [
            "sandbox:/mnt/data/compiler-kit.zip",
            "sandbox:/mnt/data/compiler-kit.zip.sha256",
            "sandbox:/mnt/data/out/report.md"
        ]
    );
}

#[test]
fn capture_recomputes_order_names_and_aliases_after_a_broken_frame() {
    use polylogue_model::capture_log::{Header, MAGIC};

    let mut answer = msg("answer", "assistant", 1.0, text(&["before tail"]));
    answer["channel"] = json!("final");
    answer["metadata"] = json!({"turn_exchange_id":"exchange"});
    let mut copy = answer.clone();
    copy["id"] = json!("copy");
    copy["metadata"]["is_visually_hidden_from_conversation"] = json!(true);
    copy["content"] = text(&["tail"]);
    let mut raw = conv(
        "example",
        "c",
        vec![
            node(
                "b",
                Some("root"),
                msg("sibling", "user", 1.0, text(&["other"])),
            ),
            node("c", Some("a"), copy),
            node("root", None, Json::Null),
            node("a", Some("root"), answer),
        ],
    );
    raw["mapping"]["root"]["children"] = json!(["a", "b", "a", "missing"]);
    raw["mapping"]["a"]["children"] = json!(["c"]);
    raw["default_model_slug"] = json!("first");

    let capture = |raw: &Json, rev: usize| {
        serde_json::to_vec(&json!({
            "provenance":{"revision":rev}, "session":{"provider":"chatgpt"},
            "raw_provider_payload":raw
        }))
        .unwrap()
    };
    let first = capture(&raw, 1);
    raw["mapping"]["root"]["children"] = json!(["b", "a"]);
    raw["mapping"]["b"]["message"]["id"] = json!("answer");
    raw["mapping"]["a"]["message"]["content"] = text(&["changed"]);
    raw["default_model_slug"] = json!("second");
    let second = capture(&raw, 2);

    let mut log = MAGIC.to_vec();
    let mut ranges = Vec::new();
    for bytes in [first.as_slice(), b"{", second.as_slice()] {
        log.extend(Header::of(bytes).encode());
        let start = log.len() as u64;
        log.extend(bytes);
        ranges.push((start, log.len() as u64));
    }
    let open = || crate::browser_capture::open(Path::new("example.json")).unwrap();
    let (steps, _) = open().steps(None, &log, 0, true).unwrap();
    assert_eq!(steps.len(), 3);
    assert_eq!(ids(&steps[0]), ["answer", "sibling"]);
    let alias = &steps[0].output.aliases[0];
    assert_eq!((alias.offset, alias.end), ranges[0]);
    assert_eq!(alias.target.as_ref().unwrap().native().as_str(), "answer");
    assert_eq!(
        steps[0].output.messages[0].message.model.as_deref(),
        Some("first")
    );
    assert!(
        steps[1]
            .counts
            .unreadable
            .keys()
            .any(|k| k.starts_with("capture: malformed JSON:"))
    );
    assert_eq!(
        ids(&steps[2]),
        ["node:6:answer:b", "node:6:answer:a", "copy"]
    );
    let output = &steps[2].output;
    assert!(output.aliases.is_empty());
    let tail = &output.messages[2].message;
    assert_eq!(
        tail.parent.as_ref().unwrap().native().as_str(),
        "node:6:answer:a"
    );
    assert_eq!(tail.model.as_deref(), Some("second"));
    assert!(
        output
            .messages
            .iter()
            .all(|m| (m.offset, m.end) == ranges[2])
    );
    let event = |kind| {
        &output
            .events
            .iter()
            .find(|e| e.event.kind == kind)
            .unwrap()
            .event
    };
    assert_eq!(event("browser_capture").data["provenance"]["revision"], 2);
    assert_eq!(
        event("active_leaf")
            .after
            .as_ref()
            .unwrap()
            .native()
            .as_str(),
        "copy"
    );
    assert!(
        output
            .events
            .iter()
            .all(|e| e.event.range == Some(ranges[2]))
    );

    // Reopening at the last complete frame needs no preceding decoder state.
    let base = ranges[1].1;
    let (reopened, _) = open()
        .steps(None, &log[base as usize..], base, true)
        .unwrap();
    assert_eq!(reopened[0].output, *output);
    assert_eq!(reopened[0].counts, steps[2].counts);
}

#[test]
fn read_browsing_and_screenshot_fields_are_accounted_with_their_types() {
    let mut call = msg("call", "assistant", 1.0, text(&["{}"]));
    call["recipient"] = json!("browser.open");
    let page = json!({"content_type":"tether_browsing_display", "result":"Page text",
        "tether_id":2840173, "screenshot":{"asset_pointer":"file-service://file-shot",
        "mime_type":"image/png", "size_bytes":2048}});
    let error = json!({"content_type":"system_error", "name":"tool_error",
        "content":"The page could not be opened"});
    let step = export(&[conv(
        "accounting",
        "n3",
        vec![
            node("n1", None, call),
            node("n2", Some("n1"), msg("page", "tool", 2.0, page)),
            node("n3", Some("n2"), msg("error", "tool", 3.0, error)),
        ],
    )]);
    let unread: Vec<&String> = step.counts.unread_fields.keys().collect();
    assert!(
        !unread
            .iter()
            .any(|path| path.contains("screenshot") || path.ends_with("content.content")),
        "{unread:?}"
    );
    // The number is one of the types the declaration names.
    let tether = |field: &polylogue_model::UnexpectedField| field.path == "/content/tether_id";
    assert!(!step.counts.unexpected_fields.iter().any(tether));
    let Block::ToolResult { attachments, .. } = &step.output.messages[1].message.blocks[0] else {
        panic!("a browsing tool message is a result")
    };
    assert_eq!(
        attachments[0].url.as_deref(),
        Some("file-service://file-shot")
    );
}

#[test]
fn a_refused_message_is_not_a_parent() {
    // The critic message is refused, so its child's parent is the nearest
    // message that is stored, never a message that does not exist.
    let c = conv(
        "c-refused",
        "n-a",
        vec![
            node("n-q", None, msg("q", "user", 1.0, text(&["question"]))),
            node(
                "n-critic",
                Some("n-q"),
                msg("critic", "critic", 2.0, text(&["review"])),
            ),
            node(
                "n-a",
                Some("n-critic"),
                msg("a", "assistant", 3.0, text(&["answer"])),
            ),
        ],
    );
    let step = export(&[c]);
    assert_eq!(step.counts.unreadable["text: unknown role critic"], 1);
    assert_eq!(ids(&step), ["q", "a"]);
    let answer = &step.output.messages[1].message;
    assert_eq!(answer.parent.as_ref().unwrap().native().as_str(), "q");
}

#[test]
fn a_thought_keeps_its_summary_apart_from_its_content() {
    let thoughts = json!({"content_type":"thoughts", "thoughts":[
        {"summary":"Checking the dates", "content":"The second date is later."},
        {"summary":"Answering", "content":""}
    ]});
    let step = export(&[conv(
        "thinking",
        "n1",
        vec![node("n1", None, msg("t", "assistant", 1.0, thoughts))],
    )]);
    assert_eq!(
        step.output.messages[0].message.blocks,
        [
            Block::Thinking {
                text: Some("The second date is later.".into()),
                summary: Some("Checking the dates".into()),
                signature: None,
                redacted: false,
            },
            Block::Thinking {
                text: None,
                summary: Some("Answering".into()),
                signature: None,
                redacted: false,
            },
        ]
    );
}

fn result_blocks(step: &crate::parse::ParseStep) -> Vec<&Block> {
    step.output
        .messages
        .iter()
        .flat_map(|r| &r.message.blocks)
        .filter(|b| matches!(b, Block::ToolResult { .. }))
        .collect()
}

#[test]
fn a_result_whose_call_is_missing_answers_no_message_that_made_no_call() {
    // A user question, then an ordinary assistant notice: neither is a call.
    let mut result = msg("r", "tool", 3.0, text(&["output"]));
    result["author"]["name"] = json!("python");
    for parent in ["n-q", "n-notice"] {
        let c = conv(
            "c-missing",
            "n-r",
            vec![
                node("n-q", None, msg("q", "user", 1.0, text(&["question"]))),
                node(
                    "n-notice",
                    Some("n-q"),
                    msg("notice", "assistant", 2.0, text(&["working"])),
                ),
                node("n-r", Some(parent), result.clone()),
            ],
        );
        let step = export(&[c]);
        let [Block::ToolResult { call_id, .. }] = result_blocks(&step).as_slice() else {
            panic!("one result")
        };
        assert_eq!(call_id.as_deref(), None, "result under {parent}");
    }
}

#[test]
fn a_tool_results_transcripts_and_unfamiliar_parts_are_kept() {
    let mut call = msg("call", "assistant", 2.0, text(&["speak"]));
    call["recipient"] = json!("voice");
    let mut result = msg(
        "r",
        "tool",
        3.0,
        json!({"content_type": "multimodal_text", "parts": [
            {"content_type": "audio_transcription", "text": "answer"},
            {"content_type": "future_part", "value": 1}]}),
    );
    result["author"]["name"] = json!("voice");
    let c = conv(
        "c-parts",
        "n-r",
        vec![
            node("n-call", None, call),
            node("n-r", Some("n-call"), result),
        ],
    );
    let step = export(&[c]);
    let [
        Block::ToolResult {
            call_id,
            output,
            data,
            ..
        },
    ] = result_blocks(&step).as_slice()
    else {
        panic!("one result")
    };
    assert_eq!(call_id.as_deref(), Some("call"));
    assert_eq!(output.as_deref(), Some("answer"));
    assert_eq!(
        data.as_ref()
            .and_then(|d| d.pointer("/parts/1/content_type")),
        Some(&json!("future_part"))
    );
}

#[test]
fn a_screen_result_shows_its_page_and_screenshot() {
    let mut call = msg("call", "assistant", 1.0, text(&[""]));
    call["recipient"] = json!("browser.open");
    let screen = msg(
        "screen",
        "tool",
        2.0,
        json!({"content_type": "computer_output", "computer_id": "0",
               "screenshot": {"content_type": "image_asset_pointer",
                              "asset_pointer": "sediment://file_shot", "size_bytes": 9},
               "state": {"type": "browser_state", "title": "Docs", "url": "https://docs.example"}}),
    );
    let step = export(&[conv(
        "c1",
        "n2",
        vec![node("n1", None, call), node("n2", Some("n1"), screen)],
    )]);
    let [
        Block::ToolResult {
            call_id,
            output,
            attachments,
            ..
        },
    ] = result_blocks(&step)[..]
    else {
        panic!("one result");
    };
    // The call has no arguments and is still the one its result answers.
    assert_eq!(call_id.as_deref(), Some("call"));
    assert_eq!(output.as_deref(), Some("Docs\nhttps://docs.example"));
    assert_eq!(attachments[0].source_id.as_deref(), Some("file_shot"));
}

#[test]
fn what_an_image_was_made_from_and_the_models_context_are_kept() {
    let made = json!({"gen_id": "g1", "prompt": "a red kite"});
    let image = json!({"content_type": "multimodal_text", "parts": [
        {"content_type": "image_asset_pointer", "asset_pointer": "sediment://file_kite",
         "metadata": {"dalle": made, "generation": null, "sanitized": false}}]});
    let context = json!({"content_type": "model_editable_context",
                         "model_set_context": "Prefers metric units.", "repository": null});
    let step = export(&[conv(
        "c1",
        "n2",
        vec![
            node("n1", None, msg("ctx", "system", 1.0, context)),
            node(
                "n2",
                Some("n1"),
                msg("img", "assistant", 2.0, image.clone()),
            ),
        ],
    )]);
    let blocks = |at: usize| step.output.messages[at].message.blocks.as_slice();
    assert!(matches!(blocks(0), [Block::Text { text }] if text == "Prefers metric units."));
    let [Block::Image(_), Block::Other { type_name, data }] = blocks(1) else {
        panic!("an image and how it was made: {:?}", blocks(1));
    };
    assert_eq!(type_name, "image_generation");
    assert_eq!(*data, json!([{"source_id": "file_kite", "dalle": made}]));
    let step = export(&[conv(
        "c2",
        "n1",
        vec![node("n1", None, msg("r", "tool", 1.0, image))],
    )]);
    let [
        Block::ToolResult {
            data: Some(data), ..
        },
    ] = result_blocks(&step)[..]
    else {
        panic!("a result with data");
    };
    assert_eq!(data["image_generation"][0]["dalle"], made);
}

/// A widget is read with whatever its reference supplies, unknown kinds
/// too, and has a place only where the text agrees.
#[test]
fn an_embedded_widget_is_placed_only_where_the_text_matches() {
    let widget = |name: &str, data: Json, matched: &str, start: u64, end: u64| {
        json!({"type": "client_defined_widget", "name": name, "data": data, "alt": null,
               "matched_text": matched, "start_idx": start, "end_idx": end})
    };
    let mut answer = msg("a", "assistant", 1.0, text(&["Zażółć: [chart] end"]));
    answer["metadata"] = json!({"content_references": [
        widget("chart", json!({"labels": ["a"], "values": [1]}), "[chart]", 8, 15),
        widget("diagram", json!("graph TD; a-->b"), "[diagram]", 8, 15),
        widget("writing", json!("Dear all"), "", 0, 0),
        widget("app", json!("<script>run()</script>"), "[app]", 90, 95),
        widget("novel", json!({"x": 1}), "[chart]", 9, 16),
        {"type": "client_defined_widget", "prefix": "genui"},
    ]});
    let step = export(&[conv("c1", "n1", vec![node("n1", None, answer)])]);
    let widgets: Vec<_> = step.output.messages[0]
        .message
        .blocks
        .iter()
        .filter_map(|block| match block {
            Block::Other { type_name, data } if type_name == "widget" => Some(data),
            _ => None,
        })
        .collect();
    assert_eq!(widgets.len(), 6);
    assert_eq!(widgets[0]["characters"], json!([8, 15]));
    assert_eq!(widgets[0]["data"]["values"], json!([1]));
    assert_eq!(widgets[3]["data"], "<script>run()</script>");
    assert!(
        widgets[1..]
            .iter()
            .all(|widget| widget.get("characters").is_none())
    );
    assert_eq!(*widgets[5], json!({"prefix": "genui"}));
}

#[test]
fn a_cited_conversation_is_a_link_from_the_message_citing_it() {
    let mut answer = msg("a", "assistant", 1.0, text(&["See the earlier chat."]));
    answer["metadata"] = json!({"content_references": [
        {"type": "webpage", "url": "https://chatgpt.com/g/g-p-1/c/c0?x=1", "title": "Earlier",
         "snippet": "what we chose"},
        {"type": "grouped_webpages", "items": [
            {"url": "https://chatgpt.com/c/c0"}, {"url": "https://example.com/c/c9"}]},
    ]});
    let step = export(&[conv("c1", "n1", vec![node("n1", None, answer)])]);
    let [link] = step.output.links.as_slice() else {
        panic!("one link: {:?}", step.output.links);
    };
    assert_eq!(link.parent.to_string(), "chatgpt:c1");
    assert_eq!(link.child.to_string(), "chatgpt:c0");
    assert_eq!(link.reason, Some(polylogue_model::ReferenceReason::Mention));
}

/// An answer ChatGPT worked on in the background arrives as an assistant
/// message whose `real_author` is the web tool. It is still the answer the
/// person reads, not output of a tool.
#[test]
fn an_answer_delivered_through_a_tool_stays_the_assistants_answer() {
    let mut answer = msg("a", "assistant", 2.0, text(&["The full report."]));
    answer["author"]["metadata"] = json!({"real_author": "tool:web"});
    answer["channel"] = json!("final");
    let step = export(&[conv(
        "background",
        "n-a",
        vec![
            node("n-q", None, msg("q", "user", 1.0, text(&["Look into it"]))),
            node("n-a", Some("n-q"), answer),
        ],
    )]);
    let answer = &step.output.messages[1].message;
    assert_eq!(answer.role, Role::Assistant);
    assert_eq!(
        answer.blocks,
        [Block::Text {
            text: "The full report.".into()
        }]
    );
}

#[test]
fn hazard_unrecognized_result_status_is_unknown() {
    assert!(matches!(
        outcome(
            "text",
            &json!({"status":"finished_with_warning"}),
            &Json::Null
        ),
        ToolOutcome::Unknown { .. }
    ));
}

#[test]
fn native_export_reads_all_branches_once_and_rejects_conflicting_projections() {
    let mut snapshot = json!({
        "schema":"sinnix-chatgpt-conversation-v2","fidelity":"native",
        "provenance":{"source":"chatgpt_backend_api","complete":true},
        "conversation_id":"c1","title":"T","current_node":"b",
        "messages":[{"text":"lossy preview"}], "mapping_node_count":4,"all_message_count":3,
        "all_mapping_nodes":[{"node_id":"root","has_message":false}],
        "all_messages":[]
    });
    for (n, provider, parent, role, time) in [
        ("q", "question", "root", "user", 1.0),
        ("a", "first", "q", "assistant", 2.0),
        ("b", "second", "q", "assistant", 3.0),
    ] {
        let mut m = msg(provider, role, time, text(&["complete"]));
        m.as_object_mut().unwrap().remove("id");
        m["node_id"] = json!(n);
        m["provider_id"] = json!(provider);
        m["parent_node_id"] = json!(parent);
        m["children_node_ids"] = if n == "q" {
            json!(["a", "b"])
        } else {
            json!([])
        };
        if n == "q" {
            m["metadata"]["attachments"] = json!([{"id":"file-Doc","name":"notes.pdf"}]);
        }
        snapshot["all_messages"].as_array_mut().unwrap().push(m);
        snapshot["all_mapping_nodes"]
            .as_array_mut()
            .unwrap()
            .push(json!({
                "node_id":n,"provider_id":provider,"parent_node_id":parent,"has_message":true
            }));
    }
    let step = export(std::slice::from_ref(&snapshot));
    assert_eq!(ids(&step), ["question", "first", "second"]);
    assert!(
        matches!(step.output.messages[0].message.blocks.last(),Some(Block::File(file)) if file.source_id.as_deref()==Some("file-Doc"))
    );
    assert_eq!(
        step.output.messages[2]
            .message
            .parent
            .as_ref()
            .unwrap()
            .native()
            .as_str(),
        "question"
    );
    let leaf = step
        .output
        .events
        .iter()
        .find(|e| e.event.kind == "active_leaf")
        .unwrap();
    assert_eq!(
        leaf.event.after.as_ref().unwrap().native().as_str(),
        "second"
    );
    assert_eq!(
        activity_at(&serde_json::to_vec(&snapshot).unwrap()),
        Some(3000)
    );
    for (path, replacement) in [
        ("/provenance/complete", json!(false)),
        ("/all_message_count", json!(4)),
        ("/all_messages/0/children_node_ids/1", json!("unknown")),
        ("/all_messages/1/node_id", json!("q")),
        ("/all_messages/1/provider_id", json!("other")),
        ("/all_mapping_nodes/1/parent_node_id", json!("other")),
        ("/current_node", json!("other")),
    ] {
        let mut broken = snapshot.clone();
        *broken.pointer_mut(path).unwrap() = replacement;
        let step = export(&[broken]);
        assert!(step.output.sessions.is_empty(), "{path}");
        assert_eq!(
            step.counts.unreadable["conversation: incomplete or inconsistent native export"],
            1
        );
    }
}
