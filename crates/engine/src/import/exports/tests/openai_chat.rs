use super::*;

#[test]
fn openai_message_arrays_and_wrappers_rebuild_the_same_tool_dialogue_from_stored_bytes() {
    let messages = r#"[{"role":"user","content":"weather?"},{"role":"assistant","content":null,"reasoning_content":"need a tool","tool_calls":[{"id":"call-1","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Oslo\"}"}}]},{"role":"tool","tool_call_id":"call-1","content":"rain"},{"role":"assistant","content":"Rain."}]"#;
    for wrapped in [false, true] {
        let w = ClaudeHome::new();
        let path = w.dir.path().join("chat.json");
        let bytes = if wrapped {
            format!(
                "{{\"messages\":{messages},\"id\":\"chosen\",\"model\":\"example\",\"title\":\"Weather\"}}"
            )
        } else {
            messages.to_owned()
        };
        fs::write(&path, &bytes).unwrap();
        let sid = polylogue_model::SessionId::parse(&if wrapped {
            "openai-chat:chosen".to_owned()
        } else {
            format!(
                "openai-chat:~{}",
                polylogue_model::BlobHash::of(bytes.as_bytes())
            )
        })
        .unwrap();
        let mut previous = None;
        for rebuild in [false, true] {
            if rebuild {
                fs::remove_file(&path).unwrap();
                polylogue_testkit::delete_index(&w.root);
            }
            let (mut e, _lock) = engine(&w, 8);
            if rebuild {
                assert!(e.run_until_idle().unwrap().errors.is_empty());
            } else {
                let report = e
                    .import_with_options(
                        std::slice::from_ref(&path),
                        &ImportOptions {
                            origin: Some("openai-chat".into()),
                            ..Default::default()
                        },
                    )
                    .unwrap();
                assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
                assert_eq!(report.imported.as_slice(), std::slice::from_ref(&path));
            }
            let r = e.reads.reader().unwrap();
            let shown = r.messages(&sid, false).unwrap();
            assert_eq!(shown.len(), 4);
            assert_eq!(shown[3].parent.as_ref(), Some(&shown[2].id));
            assert_eq!(shown[3].text(), "Rain.");
            assert!(
                shown[3]
                    .id
                    .native()
                    .as_str()
                    .starts_with(&format!("{}~assistant-", sid.native().as_str()))
            );
            assert_eq!(shown[3].model.as_deref(), wrapped.then_some("example"));
            assert_eq!(
                shown[2].prompt_kind,
                Some(polylogue_model::PromptKind::Harness)
            );
            assert!(
                matches!(&shown[1].blocks[1],polylogue_model::Block::ToolCall{input,..} if input["city"]=="Oslo")
            );
            assert!(
                matches!(&shown[2].blocks[0],polylogue_model::Block::ToolResult{output:Some(s),..} if s=="rain")
            );
            let ranges = r
                .query(
                    "SELECT source_start,source_start+source_length AS source_end FROM message_parse ORDER BY source_start",
                    &[],
                )
                .unwrap();
            assert_eq!(ranges.len(), 4);
            for (row, role) in ranges
                .iter()
                .zip(["user", "assistant", "tool", "assistant"])
            {
                let start = row["source_start"].as_u64().unwrap() as usize;
                let end = row["source_end"].as_u64().unwrap() as usize;
                let raw: serde_json::Value =
                    serde_json::from_slice(&bytes.as_bytes()[start..end]).unwrap();
                assert_eq!(raw["role"], role);
            }
            assert_eq!(
                w.count("SELECT SUM(used+skipped+unreadable) AS n FROM parse_state"),
                5
            );
            assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.extent"), 1);
            let view = serde_json::to_value(&shown).unwrap();
            if let Some(old) = previous {
                assert_eq!(view, old);
            }
            previous = Some(view);
        }
    }
}

#[test]
fn different_chats_with_the_same_basename_stay_separate_in_both_import_orders() {
    let cases = [
        (r#"[{"role":"user","content":"first chat"}]"#, "first chat"),
        (
            r#"{"messages":[{"role":"user","content":"second chat"}]}"#,
            "second chat",
        ),
    ];
    let options = ImportOptions {
        origin: Some("openai-chat".into()),
        ..Default::default()
    };
    for order in [[0, 1], [1, 0]] {
        let w = ClaudeHome::new();
        let prepare = |directory| {
            let directory = w.dir.path().join(directory);
            fs::create_dir(&directory).unwrap();
            directory.join("chat.json")
        };
        let paths = [prepare("a"), prepare("b")];
        let copied = w.dir.path().join("renamed.json");
        for (path, (bytes, _)) in paths.iter().zip(cases) {
            fs::write(path, bytes).unwrap();
        }
        fs::copy(&paths[0], &copied).unwrap();
        let read = || {
            assert_eq!(
                w.count("SELECT count(*) AS n FROM session WHERE origin='openai-chat'"),
                2
            );
            cases.map(|(bytes, expected)| {
                let id = format!(
                    "openai-chat:~{}",
                    polylogue_model::BlobHash::of(bytes.as_bytes())
                );
                let reader_pool = w.reads();
                let reader = reader_pool.reader().unwrap();
                let session = polylogue_model::SessionId::parse(&id).unwrap();
                let messages = reader.messages(&session, false).unwrap();
                assert_eq!(messages.len(), 1, "{session}");
                assert_eq!(messages[0].text(), expected, "{session}");
                messages[0].id.clone()
            })
        };
        let imported = {
            let (mut e, _lock) = engine(&w, 8);
            for path in order.iter().map(|&i| &paths[i]).chain([&copied]) {
                let report = e
                    .import_with_options(std::slice::from_ref(path), &options)
                    .unwrap();
                assert!(report.refused.is_empty(), "{report:?}");
                assert!(report.work.errors.is_empty(), "{report:?}");
            }
            read()
        };
        for path in paths.into_iter().chain([copied]) {
            fs::remove_file(path).unwrap();
        }
        polylogue_testkit::delete_index(&w.root);
        let (mut e, _lock) = engine(&w, 8);
        assert!(e.run_until_idle().unwrap().errors.is_empty());
        assert_eq!(read(), imported);
    }
}

#[test]
fn malformed_openai_wrapper_suffix_commits_no_prefix_messages() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("chat.json");
    fs::write(
        &path,
        r#"{"messages":[{"role":"user","content":"never committed"}],"model":"example"} false"#,
    )
    .unwrap();
    let (mut e, _lock) = engine(&w, 8);
    let report = e
        .import_with_options(
            &[path],
            &ImportOptions {
                origin: Some("openai-chat".into()),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(report.work.errors.is_empty());
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM message"), 0);
    assert_eq!(
        w.count("SELECT SUM(used+skipped+unreadable) AS n FROM parse_state"),
        1
    );
    assert_eq!(
        w.count(
            "SELECT count(*) AS n FROM parse_state WHERE failure_kind='refused' AND failure_detail IS NOT NULL"
        ),
        1
    );
    assert_eq!(w.count("SELECT sum(unreadable) AS n FROM parse_state"), 1);
}
