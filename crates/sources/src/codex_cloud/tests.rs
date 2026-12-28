use super::*;
#[test]
fn cloud_tasks_keep_turns_metadata_and_unknown_times() {
    let bytes=br#"[{"id":"task_e_sample","title":"Repair example","archived":false,"turns":[{"id":"task_e_sample~usertrn_e_one","role":"user","custom_instructions":null,"input_items":[{"type":"message","role":"user","content":[{"content_type":"text","text":"Repair it."}]}]},{"id":"task_e_sample~assttrn_e_two","role":"assistant","previous_turn_id":"task_e_sample~usertrn_e_one","branch":"feature/example","external_pull_request_id":"None","turn_status":"completed","output_items":[{"content":[{"content_type":"text","text":"Repaired."},{"content_type":"repo_file_citation","path":"src/example.rs","line_range_start":4,"line_range_end":9}]}]}]}]"#;
    let step =
        crate::export::fixture::parse(&mut open(Path::new("codex.json")).unwrap(), bytes).unwrap();
    assert_eq!(step.output.sessions.len(), 1);
    let session = &step.output.sessions[0];
    assert_eq!(session.id.to_string(), "codex-cloud:task_e_sample");
    assert_eq!(session.git_branch.as_deref(), Some("feature/example"));
    assert!(session.started.is_none());
    let messages: &Vec<_> = &step.output.messages;
    assert_eq!(
        messages
            .iter()
            .map(|row| row.message.text())
            .collect::<Vec<_>>(),
        ["Repair it.", "Repaired."]
    );
    assert_eq!(
        messages[1].message.parent.as_ref(),
        Some(&messages[0].message.id)
    );
    assert!(messages.iter().all(|row| row.message.at.is_none()));
    assert_eq!(messages[0].message.prompt_kind, Some(PromptKind::Prose));
    assert!(
        !messages[1]
            .message
            .attrs
            .contains_key("external_pull_request_id")
    );
    assert!(
        matches!(&messages[1].message.blocks[1],Block::Other{type_name,data} if type_name=="repo_file_citation" && data["path"]=="src/example.rs" && data["line_range_end"]==9)
    );
    assert!(
        step.counts.unread_fields.is_empty(),
        "{:?}",
        step.counts.unread_fields
    );
}
#[test]
fn cloud_shape_rejects_local_rollouts_and_chatgpt_conversations() {
    assert!(!task_shape(
        &serde_json::json!({"id":"local","turns":[{"id":"m","role":"user"}]})
    ));
    assert!(!task_shape(
        &serde_json::json!({"id":"task_e_x","mapping":{},"turns":[{"id":"m","role":"user"}]})
    ));
    assert!(!task_shape(
        &serde_json::json!({"id":"task_e_x","turns":[]})
    ));
    assert!(!task_shape(
        &serde_json::json!({"id":"task_e_x","turns":[{"id":"m","role":"system"}]})
    ));
}

#[test]
fn a_cloud_browser_capture_and_codex_export_share_provider_task_and_turn_ids() {
    let task = serde_json::json!({"id":"task_e_shared","turns":[{"id":"task_e_shared~usertrn_e_one","role":"user","input_items":[{"content":[{"content_type":"text","text":"same request"}]}]}]});
    let exported = crate::export::fixture::parse(
        &mut open(Path::new("codex.json")).unwrap(),
        &serde_json::to_vec(&vec![&task]).unwrap(),
    )
    .unwrap();
    let capture = serde_json::json!({"polylogue_capture_kind":"browser_llm_session","schema_version":1,"session":{"provider":"codex-cloud","provider_session_id":"task_e_shared"},"raw_provider_payload":task});
    let captured = crate::export::fixture::parse(
        &mut crate::browser_capture::open(Path::new("capture.json")).unwrap(),
        &serde_json::to_vec(&capture).unwrap(),
    )
    .unwrap();
    assert_eq!(
        captured.output.sessions[0].id,
        exported.output.sessions[0].id
    );
    assert_eq!(
        captured.output.messages[0].message.id,
        exported.output.messages[0].message.id
    );
    assert_eq!(captured.output.messages[0].message.text(), "same request");
}

#[test]
fn capture_counts_payload_once_and_shows_dom_turns() {
    let capture = serde_json::json!({"polylogue_capture_kind":"browser_llm_session","schema_version":1,"provenance":{"captured_at":"2026-01-01T00:00:00Z","transport":"native"},"provider_meta":{"adapter":"cloud"},"session":{"provider":"codex-cloud","provider_session_id":"task_e_accounting","turns":[{"role":"user","text":"ignored DOM copy"}]},"raw_provider_payload":{"id":"task_e_accounting","turns":[{"id":"task_e_accounting~usertrn_e_one","role":"user","input_items":[{"content":[{"content_type":"text","text":"native request"}]}]}]}});
    let step = crate::export::fixture::parse(
        &mut crate::browser_capture::open(Path::new("capture.json")).unwrap(),
        &serde_json::to_vec(&capture).unwrap(),
    )
    .unwrap();
    assert_eq!(step.output.sessions.len(), 1);
    assert_eq!(
        step.output
            .messages
            .iter()
            .map(|row| row.message.text())
            .collect::<Vec<_>>(),
        ["native request"]
    );
    // The payload is read once, by the task parser; the capture's own turns
    // are shown as unread session fields. The session ID is read: it names
    // the session when the payload states none.
    assert_eq!(
        step.counts
            .unread_fields
            .iter()
            .map(|(key, count)| (key.as_str(), *count))
            .collect::<Vec<_>>(),
        [("session.turns[].role", 1), ("session.turns[].text", 1),]
    );
    assert_eq!(
        step.output.events.last().unwrap().event.data["provider_meta"]["adapter"],
        "cloud"
    );
}

#[test]
fn a_literal_branch_named_none_is_a_branch_not_a_missing_value() {
    let bytes=br#"[{"id":"task_e_branch","turns":[{"id":"task_e_branch~assttrn_e_one","role":"assistant","branch":"None","external_pull_request_id":"None","output_items":[]}]}]"#;
    let step =
        crate::export::fixture::parse(&mut open(Path::new("codex.json")).unwrap(), bytes).unwrap();
    assert_eq!(step.output.sessions[0].git_branch.as_deref(), Some("None"));
}

#[test]
fn custom_instructions_become_session_instructions() {
    let bytes=br#"[{"id":"task_e_instr","turns":[{"id":"task_e_instr~usertrn_e_one","role":"user","custom_instructions":"Answer briefly.","input_items":[]}]}]"#;
    let step =
        crate::export::fixture::parse(&mut open(Path::new("codex.json")).unwrap(), bytes).unwrap();
    assert_eq!(
        step.output.sessions[0].instructions.as_deref(),
        Some("Answer briefly.")
    );
}

#[test]
fn an_empty_branch_falls_through_to_branch_name() {
    let bytes=br#"[{"id":"task_e_alt","turns":[{"id":"task_e_alt~assttrn_e_one","role":"assistant","branch":"","branch_name":"feature/alt","output_items":[]}]}]"#;
    let step =
        crate::export::fixture::parse(&mut open(Path::new("codex.json")).unwrap(), bytes).unwrap();
    assert_eq!(
        step.output.sessions[0].git_branch.as_deref(),
        Some("feature/alt")
    );
}

fn parse_task(turns: serde_json::Value, extra: serde_json::Value) -> crate::parse::ParseStep {
    let mut task = serde_json::json!({"id":"task_e_meta","turns":turns});
    for (key, value) in extra.as_object().unwrap() {
        task[key] = value.clone();
    }
    crate::export::fixture::parse(
        &mut open(Path::new("codex.json")).unwrap(),
        &serde_json::to_vec(&vec![task]).unwrap(),
    )
    .unwrap()
}

#[test]
fn task_and_turn_metadata_are_kept_as_events_and_attributes() {
    let step = parse_task(
        serde_json::json!([
            {"id":"t1","role":"user","input_items":[{"content":[{"content_type":"text","text":"Go."}]}]},
            {"id":"t2","role":"assistant","previous_turn_id":"t1","external_pull_request_id":"pr_42","turn_status":"completed","pull_request_status":"open","output_items":[{"content":[{"content_type":"text","text":"Done."}]}]}
        ]),
        serde_json::json!({"archived":false}),
    );
    let messages = &step.output.messages;
    assert_eq!(
        messages[1].message.attrs["external_pull_request_id"],
        "pr_42"
    );
    assert_eq!(messages[1].message.attrs["turn_status"], "completed");
    assert_eq!(messages[1].message.attrs["pull_request_status"], "open");
    let task: Vec<_> = step
        .output
        .events
        .iter()
        .filter(|e| e.event.kind == "codex_cloud_task")
        .collect();
    assert_eq!(task.len(), 1);
    assert_eq!(task[0].event.data["archived"], false);
    // A turn's metadata is kept once, on its message.
    assert_eq!(step.output.events.len(), 1);
}

#[test]
fn only_the_none_null_and_empty_pull_request_spellings_mean_no_reference() {
    for spelling in ["None", "null", "", " NULL "] {
        let step = parse_task(
            serde_json::json!([{"id":"t1","role":"user","external_pull_request_id":spelling,"input_items":[{"content":[{"content_type":"text","text":"Go."}]}]}]),
            serde_json::json!({}),
        );
        assert!(
            !step.output.messages[0]
                .message
                .attrs
                .contains_key("external_pull_request_id"),
            "{spelling:?}"
        );
    }
    for spelling in ["pr_7", "nullable", "none-yet", "nil"] {
        let step = parse_task(
            serde_json::json!([{"id":"t1","role":"user","external_pull_request_id":spelling,"input_items":[{"content":[{"content_type":"text","text":"Go."}]}]}]),
            serde_json::json!({}),
        );
        assert_eq!(
            step.output.messages[0].message.attrs["external_pull_request_id"],
            spelling
        );
    }
}

#[test]
fn cloud_shape_needs_nonempty_task_and_turn_ids() {
    assert!(!task_shape(
        &serde_json::json!({"id":"","turns":[{"id":"m","role":"user"}]})
    ));
    assert!(!task_shape(
        &serde_json::json!({"id":"task_e_x","turns":[{"id":"","role":"user"}]})
    ));
    assert!(!task_shape(
        &serde_json::json!({"id":"task_e_x","turns":[{"id":"m","role":""}]})
    ));
    assert!(task_shape(
        &serde_json::json!({"id":"task_e_x","turns":[{"id":"m","role":"assistant"}]})
    ));
}

fn others(message: &Message) -> Vec<(&str, &Json)> {
    message
        .blocks
        .iter()
        .filter_map(|block| match block {
            Block::Other { type_name, data } => Some((type_name.as_str(), data)),
            _ => None,
        })
        .collect()
}

#[test]
fn input_items_without_content_are_facts_in_order_and_not_the_prompt() {
    let step = parse_task(
        serde_json::json!([{"id":"t1","role":"user","input_items":[
            {"title":"Add a retry","body":"Description by its author.","base_ref":"main","head_ref":"retry"},
            {"type":"message","role":"user","content":[{"content_type":"text","text":"Address the comment."}]},
            {"path":"src/retry.rs","side":"RIGHT","line":12,"body":"This never stops."}
        ]}]),
        serde_json::json!({}),
    );
    let message = &step.output.messages[0].message;
    assert_eq!(
        message.blocks,
        [
            Block::Other {
                type_name: "cloud_input_item".into(),
                data: serde_json::json!({"title":"Add a retry","body":"Description by its author.","base_ref":"main","head_ref":"retry"}),
            },
            Block::Text {
                text: "Address the comment.".into()
            },
            Block::Other {
                type_name: "cloud_input_item".into(),
                data: serde_json::json!({"path":"src/retry.rs","side":"RIGHT","line":12,"body":"This never stops."}),
            },
        ]
    );
    assert_eq!(message.text(), "Address the comment.");
    assert!(!message.attrs.contains_key("input_items"));
    assert!(step.counts.unread_fields.is_empty());
}

#[test]
fn output_items_keep_the_pull_request_and_state_the_size_of_file_bodies() {
    let step = parse_task(
        serde_json::json!([{"id":"t2","role":"assistant","turn_status":"completed","output_items":[
            {"content":[{"content_type":"text","text":"Done."}]},
            {"type":"pr","pr_title":"Stop retrying","pr_message":"Bounds the loop.",
             "output_diff":"+żółw\n","pre_apply_patch":{"src/a.rs":"SECRET-BODY"},
             "files":[{"path":"src/a.rs","contents":"SECRET-BODY"},{"path":"src/b.rs","contents":""}]},
            {"content":[{"content_type":"text","text":"Tests pass."}],"output_diff":"x"}
        ]}]),
        serde_json::json!({}),
    );
    let message = &step.output.messages[0].message;
    assert_eq!(
        message.blocks.iter().map(Block::text).collect::<Vec<_>>(),
        [Some("Done."), None, Some("Tests pass."), None]
    );
    assert_eq!(
        others(message),
        [
            (
                "pr",
                &serde_json::json!({"pr_title":"Stop retrying","pr_message":"Bounds the loop.",
                    "output_diff":{"characters":6},"pre_apply_patch":{"fields":1},"files":{"items":2}})
            ),
            (
                "cloud_output_item",
                &serde_json::json!({"output_diff":{"characters":1}})
            ),
        ]
    );
    assert_eq!(message.attrs["turn_status"], "completed");
    // Neither a row nor the field accounting repeats a file body.
    assert!(
        !serde_json::to_string(&step)
            .unwrap()
            .contains("SECRET-BODY")
    );
    assert!(step.counts.unread_fields.is_empty());
}

#[test]
fn an_item_this_reader_does_not_know_leaves_a_block_and_unread_fields() {
    let step = parse_task(
        serde_json::json!([{"id":"t2","role":"assistant","output_items":[
            {"type":"later_kind","payload":"p"}, {"type":"message","content":[]}, {"output_diff":null}
        ]}]),
        serde_json::json!({}),
    );
    assert_eq!(
        others(&step.output.messages[0].message),
        [
            ("later_kind", &serde_json::json!({})),
            ("cloud_output_item", &serde_json::json!({})),
        ]
    );
    assert_eq!(
        step.counts
            .unread_fields
            .iter()
            .map(|(path, count)| (path.as_str(), *count))
            .collect::<Vec<_>>(),
        [("task.turns[].output_items[].payload", 1)]
    );
}

#[test]
fn text_of_another_speaker_or_direction_is_not_the_turns_own() {
    let step = parse_task(
        serde_json::json!([{"id":"t1","role":"user","input_items":[
            {"type":"message","role":"assistant","content":[{"content_type":"text","text":"Earlier answer."}]},
            {"type":"message","role":"user","content":[{"content_type":"text","text":"Go on."}]}
        ],"output_items":[{"content":[{"content_type":"text","text":"Not said here."}]}]}]),
        serde_json::json!({}),
    );
    let message = &step.output.messages[0].message;
    assert_eq!(message.text(), "Go on.");
    assert_eq!(
        others(message),
        [(
            "text",
            &serde_json::json!({"content_type":"text","text":"Earlier answer.","role":"assistant"})
        )]
    );
    assert_eq!(
        message.attrs["output_items"],
        serde_json::json!({"items":1})
    );
}

#[test]
fn a_task_reads_the_same_each_time_and_stays_undated() {
    let read = || {
        parse_task(
            serde_json::json!([
                {"id":"t1","role":"user","input_items":[{"title":"A change","body":"Why."}]},
                {"id":"t2","role":"assistant","previous_turn_id":"t1","output_items":[{"pr_title":"P","output_diff":"d"}]}
            ]),
            serde_json::json!({"archived":true}),
        )
    };
    let step = read();
    assert_eq!(
        serde_json::to_value(&step).unwrap(),
        serde_json::to_value(read()).unwrap()
    );
    // The provider states no time, and none is taken from an ID or a file.
    assert_eq!(step.output.sessions[0].source_time(), None);
    assert_eq!(
        step.output
            .messages
            .iter()
            .map(|row| (row.message.id.to_string(), row.message.source_time()))
            .collect::<Vec<_>>(),
        [
            ("codex-cloud:t1".to_owned(), None),
            ("codex-cloud:t2".to_owned(), None),
        ]
    );
}
