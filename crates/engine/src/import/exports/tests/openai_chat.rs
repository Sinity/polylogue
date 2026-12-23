use super::*;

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
