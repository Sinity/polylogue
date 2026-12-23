use super::*;
use std::io::Write as _;

#[test]
fn gemini_cli_jsonl_append_replaces_an_older_turn_across_reopen_and_rebuild() {
    let w = ClaudeHome::new();
    let dir = w.home.join(".gemini/tmp/project/chats/parent");
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("child.jsonl");
    let first = concat!(
        r#"{"sessionId":"recording","projectHash":"example","kind":"subagent"}"#,
        "\n",
        r#"{"id":"u1","type":"user","content":"question"}"#,
        "\n",
        r#"{"id":"a1","type":"gemini","content":"draft"}"#,
        "\n",
        r#"{"id":"u2","type":"user","content":"follow-up"}"#,
        "\n",
        r#"{"id":"a1","type":"gemini","content":"corrected"#,
    );
    fs::write(&path, first).unwrap();
    let sid = polylogue_model::SessionId::parse("gemini-cli:recording/u1").unwrap();
    let input = |w: &ClaudeHome| {
        w.reads()
            .reader()
            .unwrap()
            .query("SELECT id FROM inputs.input WHERE origin='gemini-cli'", &[])
            .unwrap()
    };
    let first_input = {
        let (mut e, _lock) = engine(&w, 8);
        let report = e.run_until_idle().unwrap();
        assert!(report.errors.is_empty(), "{report:?}");
        assert_eq!(
            texts(&w, &sid.to_string()),
            ["question", "draft", "follow-up"]
        );
        let input = input(&w);
        assert_eq!(input.len(), 1);
        input
    };
    let suffix = concat!(
        r#""}"#,
        "\n",
        "{bad}\n",
        r#"{"id":"a2","type":"gemini","content":"after bad line"}"#,
        "\n"
    );
    fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(suffix.as_bytes())
        .unwrap();
    let accepted = {
        let (mut e, _lock) = engine(&w, 8);
        let report = e.run_until_idle().unwrap();
        assert!(report.errors.is_empty(), "{report:?}");
        assert_eq!(input(&w), first_input);
        let r = e.reads.reader().unwrap();
        let turns = r.messages(&sid, false).unwrap();
        assert_eq!(
            turns.iter().map(|m| m.text()).collect::<Vec<_>>(),
            ["question", "corrected", "follow-up", "after bad line"]
        );
        assert_eq!(turns[1].id.native().as_str(), "a1");
        assert_eq!(turns[2].parent.as_ref(), Some(&turns[1].id));
        assert_eq!(
            r.session(&sid).unwrap().unwrap().kind,
            polylogue_model::SessionKind::Subagent
        );
        assert_eq!(w.count("SELECT COUNT(*) AS n FROM parse_state"), 1);
        assert_eq!(w.count("SELECT SUM(unreadable) AS n FROM parse_state"), 1);
        let span = r.query("SELECT source_start, source_length FROM message_parse WHERE message_id = 'gemini-cli:a1'", &[]).unwrap();
        assert_eq!(span.len(), 1);
        let start = span[0]["source_start"].as_u64().unwrap() as usize;
        let length = span[0]["source_length"].as_u64().unwrap() as usize;
        let bytes = fs::read(&path).unwrap();
        let raw: serde_json::Value = serde_json::from_slice(&bytes[start..start + length]).unwrap();
        assert_eq!(raw["content"], "corrected");
        polylogue_testkit::session_bundle(&r, &sid).unwrap()
    };
    fs::remove_file(&path).unwrap();
    polylogue_testkit::delete_index(&w.root);
    let (mut e, _lock) = engine(&w, 8);
    let report = e.run_until_idle().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    let rebuilt = polylogue_testkit::session_bundle(&e.reads.reader().unwrap(), &sid).unwrap();
    assert_eq!(
        serde_json::to_value(rebuilt).unwrap(),
        serde_json::to_value(accepted).unwrap()
    );
}

#[test]
fn nested_and_reordered_gemini_transcripts_are_captured_and_imported() {
    for live in [true, false] {
        let w = ClaudeHome::new();
        let base = if live { &w.home } else { w.dir.path() };
        let chats = base.join(".gemini/tmp/project/chats");
        let nested = chats.join("parent/child.json");
        let flat = chats.join("session-flat.json");
        fs::create_dir_all(nested.parent().unwrap()).unwrap();
        fs::write(
            &nested,
            r#"{"sessionId":"child","kind":"subagent","messages":[{"id":"u1","type":"user","content":"nested question"}]}"#,
        )
        .unwrap();
        // Put the session ID beyond the recognition prefix. Each session
        // records its own message, with a distinct provider message ID.
        fs::write(
            &flat,
            format!(
                r#"{{"kind":"main","summary":"{}","messages":[{{"id":"u2","type":"user","content":"flat question"}}],"sessionId":"flat"}}"#,
                "a".repeat(16 * 1024)
            ),
        )
        .unwrap();
        let (mut e, _lock) = engine(&w, 8);
        if live {
            let pass = e.run_until_idle().unwrap();
            assert!(pass.errors.is_empty(), "{:?}", pass.errors);
        } else {
            let report = e.import(&[nested, flat]).unwrap();
            assert!(report.refused.is_empty(), "{:?}", report.refused);
            assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
        }
        let reader = e.reads.reader().unwrap();
        for (id, kind, message, text) in [
            // A subagent chat is named by its parent's sessionId and its
            // first message.
            (
                "child/u1",
                polylogue_model::SessionKind::Subagent,
                "u1",
                "nested question",
            ),
            (
                "flat",
                polylogue_model::SessionKind::Main,
                "u2",
                "flat question",
            ),
        ] {
            let sid = polylogue_model::SessionId::parse(&format!("gemini-cli:{id}")).unwrap();
            assert_eq!(reader.session(&sid).unwrap().unwrap().kind, kind);
            let rows = reader.messages(&sid, false).unwrap();
            assert_eq!(rows.len(), 1, "{sid}, live={live}");
            assert_eq!(rows[0].id.native().as_str(), message);
            assert_eq!(rows[0].text(), text);
        }
    }
}
