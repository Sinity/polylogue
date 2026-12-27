use super::*;
use crate::import::tests::engine;
use polylogue_testkit::ClaudeHome;
use serde_json::json;
use std::fs;

impl Engine {
    /// Delivers a stored export through the parse driver and the real
    /// writer, with a test parser in place of the origin's.
    pub(crate) fn execute_export(
        &self,
        chain: crate::parse::Pending,
        parser: &mut dyn ExportParser,
        pass: &mut Report,
    ) -> crate::parse::Parsed {
        let parsed = self.parse_now(chain, Some(parser));
        pass.bytes_read += parsed.bytes_read;
        parsed
    }
}

fn conversation(id: &str, time: u64, messages: &[(&str, &str)]) -> serde_json::Value {
    let mapping: serde_json::Map<String,serde_json::Value> = messages.iter().enumerate().map(|(i,(id,text))| {
        (id.to_string(),json!({"id":id,"parent":if i==0 {None}else{Some(messages[i-1].0)},"children":[],
            "message":{"id":id,"author":{"role":"user"},"content":{"content_type":"text","parts":[text]},"create_time":i+1}}))
    }).collect();
    json!({"id":id,"create_time":time,"current_node":messages.last().map(|(id,_)| *id),"mapping":mapping})
}

fn texts(w: &ClaudeHome, id: &str) -> Vec<String> {
    w.reads()
        .reader()
        .unwrap()
        .messages(&polylogue_model::SessionId::parse(id).unwrap(), false)
        .unwrap()
        .iter()
        .map(|m| m.text())
        .collect()
}

#[test]
fn array_order_and_parent_sessions_survive_rebuild() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("conversations.json");
    let parent = conversation("parent", 1, &[("z-first", "First"), ("a-second", "Second")]);
    let child = conversation(
        "child",
        2,
        &[
            ("z-first", "First"),
            ("a-second", "Second"),
            ("third", "Third"),
        ],
    );
    let bytes = serde_json::to_vec_pretty(&vec![child, parent]).unwrap();
    fs::write(&path, &bytes).unwrap();
    {
        let (mut e, _lock) = engine(&w, 16);
        let report = e.import(std::slice::from_ref(&path)).unwrap();
        assert!(report.refused.is_empty(), "{report:?}");
        assert!(report.work.errors.is_empty(), "{report:?}");
        assert_eq!(texts(&w, "chatgpt:parent"), ["First", "Second"]);
        assert_eq!(texts(&w, "chatgpt:child"), ["Third"]);
        assert_eq!(
            w.count("SELECT COUNT(*) AS n FROM session_link WHERE kind='fork'"),
            1
        );
        let reads = w.reads();
        let r = reads.reader().unwrap();
        // Five source statements are stored for three canonical messages.
        let sources = r
            .query(
                "SELECT s.id AS session, m.source_start, m.source_start + m.source_length AS source_end \
                 FROM message_parse m JOIN session_name x ON x.stated_id=m.session_id JOIN session s ON s.pk=x.session_pk",
                &[],
            )
            .unwrap();
        assert_eq!(sources.len(), 5);
        for row in sources {
            let range = row["source_start"].as_u64().unwrap() as usize
                ..row["source_end"].as_u64().unwrap() as usize;
            let raw: serde_json::Value = serde_json::from_slice(&bytes[range]).unwrap();
            assert!(raw.get("mapping").is_some());
            assert_eq!(
                format!("chatgpt:{}", raw["id"].as_str().unwrap()),
                row["session"].as_str().unwrap()
            );
        }
        assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.extent"), 1);
        assert_eq!(
            w.count("SELECT SUM(used+skipped+unreadable) AS n FROM parse_state"),
            7
        );
    }
    fs::remove_file(&path).unwrap();
    polylogue_testkit::delete_index(&w.root);
    let (mut e, _lock) = engine(&w, 16);
    assert!(e.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(texts(&w, "chatgpt:parent"), ["First", "Second"]);
    assert_eq!(texts(&w, "chatgpt:child"), ["Third"]);
    assert_eq!(
        w.count("SELECT SUM(used+skipped+unreadable) AS n FROM parse_state"),
        7
    );
}

#[test]
fn chatgpt_shared_messages_keep_owner_copy_membership_and_source_across_exports() {
    use polylogue_model::{MessageId, Reference, SessionId};
    use std::ops::ControlFlow;

    for order in [&[0, 1][..], &[1, 0], &[2]] {
        let w = ClaudeHome::new();
        let mut original = conversation(
            "original",
            1,
            &[
                ("question", "Question"),
                ("answer", "Original answer"),
                ("original-leaf", "Original leaf"),
            ],
        );
        original["mapping"]["original-leaf"]["parent"] = json!("question");
        original["update_time"] = json!(150);
        let mut branch = conversation(
            "branch",
            100,
            &[
                ("question", "Question"),
                ("answer", "Current answer"),
                ("branch-leaf", "Branch leaf"),
            ],
        );
        branch["mapping"]["branch-leaf"]["message"]["create_time"] = json!(120);
        branch["update_time"] = json!(250);
        let mut child = conversation(
            "child",
            200,
            &[
                ("question", "Question"),
                ("answer", "Current answer"),
                ("child-leaf", "Child leaf"),
            ],
        );
        child["mapping"]["child-leaf"]["message"]["create_time"] = json!(220);
        child["update_time"] = json!(300);
        for value in [&mut original, &mut branch, &mut child] {
            value["mapping"]["lookup"] = json!({
                "id": "lookup", "parent": "answer", "children": [],
                "message": {
                    "id": "lookup", "author": {"role": "assistant"}, "recipient": "file_search",
                    "create_time": 3, "content": {"content_type": "text", "parts": ["Look up Morrow."]}
                }
            });
        }
        branch["mapping"]["branch-leaf"]["parent"] = json!("lookup");
        child["mapping"]["child-leaf"]["parent"] = json!("lookup");

        let packages = [
            vec![original.clone()],
            vec![child.clone(), branch.clone()],
            vec![child, branch, original],
        ];
        let check = |w: &ClaudeHome| {
            let reads = w.reads();
            let reader = reads.reader().unwrap();
            let answer = MessageId::parse("chatgpt:answer").unwrap();
            let original = SessionId::parse("chatgpt:original").unwrap();
            assert_eq!(reader.message_session(&answer).unwrap(), Some(original));
            let statements = reader
                .query(
                    "SELECT session_id,source_start,source_start+source_length AS source_end,
                        (SELECT id FROM input_key WHERE pk=input_pk) AS input
                 FROM message_parse WHERE message_id='chatgpt:answer' ORDER BY session_id",
                    &[],
                )
                .unwrap();
            assert_eq!(statements.len(), 3);
            for (row, session) in statements.iter().zip(["branch", "child", "original"]) {
                assert_eq!(row["session_id"], format!("chatgpt:{session}"));
                let package = if order[0] == 2 {
                    2
                } else {
                    usize::from(session != "original")
                };
                let bytes = serde_json::to_vec(&packages[package]).unwrap();
                let start = row["source_start"].as_u64().unwrap() as usize;
                let end = row["source_end"].as_u64().unwrap() as usize;
                let raw: serde_json::Value = serde_json::from_slice(&bytes[start..end]).unwrap();
                assert_eq!(raw["id"], session);
                assert!(row["input"].as_str().is_some());
            }
            for (name, leaf) in [("branch", "branch-leaf"), ("child", "child-leaf")] {
                let session = SessionId::parse(&format!("chatgpt:{name}")).unwrap();
                let selection = reader.select_messages(&session, true).unwrap();
                selection.require_complete().unwrap();
                let mut seen = Vec::new();
                selection
                    .visit_with_sources(Default::default(), |message, source| {
                        seen.push((message.id.native().to_string(), source.on_active_path));
                        ControlFlow::Continue(())
                    })
                    .unwrap();
                assert_eq!(
                    seen,
                    ["question", "answer", "lookup", leaf].map(|id| (id.to_owned(), Some(true)))
                );
                let call = Reference::ToolCall(session.clone(), "lookup".to_owned());
                let source = reader.reading_item(&call).unwrap().unwrap();
                assert_eq!(
                    source.message,
                    Some(MessageId::parse("chatgpt:lookup").unwrap())
                );
                let (parts, parents, _) = reader.parent_parts(&session).unwrap();
                assert!(parents.issues.is_empty());
                assert!(
                    parts
                        .iter()
                        .all(|part| part.session.native().as_str() == "original")
                );
                assert!(parts.iter().all(|part| matches!(
                    part.inherited_branch,
                    Some(polylogue_model::read::BranchState::Active)
                )));
            }
            if order[0] != 2 {
                assert_eq!(
                    w.count(
                        "SELECT count(*) AS n FROM session_link WHERE child_id='chatgpt:branch'"
                    ),
                    0
                );
                assert_eq!(
                    w.count(
                        "SELECT count(*) AS n FROM shared_prefix p
                         JOIN shared_prefix_message m ON m.prefix_pk=p.pk
                         WHERE p.child_id='chatgpt:child' AND p.parent_id='chatgpt:branch'
                           AND p.mode='listed'"
                    ),
                    3
                );
                let shown = reader.query(
                    "SELECT s.session_id AS stated_session,m.on_active_path
                     FROM message m JOIN message_parse s ON s.pk=m.statement_pk WHERE m.id='chatgpt:answer'", &[],
                ).unwrap();
                assert!(matches!(
                    shown[0]["stated_session"].as_str(),
                    Some("chatgpt:branch" | "chatgpt:child")
                ));
                assert_eq!(shown[0]["on_active_path"].as_i64(), Some(0));
                assert!(texts(w, "chatgpt:original").contains(&"Current answer".to_owned()));
            }
        };
        for &package in order {
            let path = w
                .dir
                .path()
                .join(format!("conversations-{package:03}.json"));
            fs::write(&path, serde_json::to_vec(&packages[package]).unwrap()).unwrap();
            let (mut e, _lock) = engine(&w, 16);
            let report = e.import(&[path]).unwrap();
            assert!(report.refused.is_empty(), "{report:?}");
            assert!(report.work.errors.is_empty(), "{report:?}");
        }
        check(&w);
        {
            let (mut e, _lock) = engine(&w, 16);
            assert!(e.run_until_idle().unwrap().errors.is_empty());
        }
        check(&w);
        polylogue_testkit::delete_index(&w.root);
        {
            let (mut e, _lock) = engine(&w, 16);
            assert!(e.run_until_idle().unwrap().errors.is_empty());
        }
        check(&w);
    }
}

#[test]
fn chatgpt_shared_messages_recompose_after_an_equal_replacement() {
    use polylogue_model::{MessageId, SessionId};

    let w = ClaudeHome::new();
    let mut original = conversation(
        "original",
        1,
        &[("shared", "Old"), ("original-leaf", "Original")],
    );
    original["update_time"] = json!(50);
    let mut branch = conversation(
        "branch",
        100,
        &[("shared", "New"), ("branch-leaf", "Branch")],
    );
    branch["mapping"]["branch-leaf"]["message"]["create_time"] = json!(150);
    branch["update_time"] = json!(200);
    {
        let (mut e, _lock) = engine(&w, 16);
        for (number, value) in [original, branch].into_iter().enumerate() {
            let path = w.dir.path().join(format!("conversations-{number:03}.json"));
            fs::write(&path, serde_json::to_vec(&[value]).unwrap()).unwrap();
            assert!(e.import(&[path]).unwrap().work.errors.is_empty());
        }
    }
    let id = MessageId::parse("chatgpt:shared").unwrap();
    let owner = || w.read(|reader| reader.message_session(&id)).unwrap();
    let selected = || {
        w.read(|reader| {
            reader.query(
                "SELECT i.id AS input,p.chain,p.message_id,p.session_id
                 FROM message m JOIN message_parse p ON p.pk=m.statement_pk
                 JOIN input_key i ON i.pk=p.input_pk WHERE m.id='chatgpt:shared'",
                &[],
            )
        })
    };
    assert_eq!(owner(), SessionId::parse("chatgpt:original").unwrap());
    let before = selected();
    assert_eq!(before.len(), 1);
    assert_eq!(before[0]["session_id"], "chatgpt:branch");
    // Force the displayed row into the content winner's conversation,
    // leaving its membership and selected source statements intact.
    {
        let db = rusqlite::Connection::open(w.index_db()).unwrap();
        assert_eq!(
            db.execute(
                "UPDATE message SET session_pk=s.pk
                 FROM message_parse p JOIN session s ON s.id=p.session_id
                 WHERE message.id='chatgpt:shared' AND p.pk=message.statement_pk
                   AND p.session_id='chatgpt:branch'",
                [],
            )
            .unwrap(),
            1,
        );
    }
    assert_eq!(owner(), SessionId::parse("chatgpt:branch").unwrap());
    assert_eq!(selected(), before);
    {
        let (mut e, _lock) = engine(&w, 16);
        assert_eq!(
            polylogue_store::fixture::older_parse(&e.archive, "chatgpt")
                .unwrap()
                .0,
            2
        );
        assert!(e.run_until_idle().unwrap().errors.is_empty());
    }
    assert_eq!(owner(), SessionId::parse("chatgpt:original").unwrap());
    assert_eq!(selected(), before);
    assert_eq!(texts(&w, "chatgpt:original"), ["New", "Original"]);
}

#[test]
fn malformed_array_suffix_commits_one_refusal_and_no_prefix_conversations() {
    for suffix in [",]", "] false", ""] {
        let w = ClaudeHome::new();
        let path = w.dir.path().join("conversations.json");
        let bytes = format!(
            "[{}{}",
            conversation("never-committed", 1, &[("u1", "prefix")]),
            suffix
        );
        fs::write(&path, bytes).unwrap();
        let (mut e, _lock) = engine(&w, 16);
        let report = e.import(&[path]).unwrap();
        assert!(report.refused.is_empty(), "{report:?}");
        assert!(report.work.errors.is_empty(), "{report:?}");
        assert_eq!(w.count("SELECT COUNT(*) AS n FROM message"), 0);
        assert_eq!(
            w.count("SELECT SUM(used+skipped+unreadable) AS n FROM parse_state"),
            1
        );
        assert_eq!(w.count("SELECT SUM(unreadable) AS n FROM parse_state"), 1);
    }
}

#[test]
fn claude_array_keeps_message_order_separate_from_one_conversation_span() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("conversations.json");
    let messages = json!([
        {"uuid":"z","sender":"human","text":"First","created_at":"2026-01-01T00:02:00Z"},
        {"sender":"human","text":"Second","created_at":"2026-01-01T00:00:00Z"},
        {"sender":"human","text":"Second","created_at":"2026-01-01T00:01:00Z"}]);
    let bytes = format!(" [ {{\"uuid\":\"c1\",\"chat_messages\":{messages}}} ] ");
    fs::write(&path, &bytes).unwrap();
    let sid = polylogue_model::SessionId::parse("claude-ai:c1").unwrap();
    let ids = || {
        let reads = w.reads();
        let r = reads.reader().unwrap();
        let messages = r.messages(&sid, false).unwrap();
        assert_eq!(
            messages.iter().map(|m| m.text()).collect::<Vec<_>>(),
            ["First", "Second", "Second"]
        );
        messages
            .into_iter()
            .map(|m| m.id.to_string())
            .collect::<Vec<_>>()
    };
    let before = {
        let (mut e, _lock) = engine(&w, 8);
        let report = e.import(std::slice::from_ref(&path)).unwrap();
        assert!(report.refused.is_empty(), "{report:?}");
        assert!(report.work.errors.is_empty(), "{report:?}");
        let reads = w.reads();
        let r = reads.reader().unwrap();
        let locations = r
            .query(
                "SELECT s.source_start,s.source_start+s.source_length AS source_end,s.position AS source_order
                 FROM message m JOIN message_parse s ON s.pk=m.statement_pk ORDER BY s.position",
                &[],
            )
            .unwrap();
        assert_eq!(locations.len(), 3);
        for (i, row) in locations.iter().enumerate() {
            assert_eq!(row["source_start"], locations[0]["source_start"]);
            assert_eq!(row["source_end"], locations[0]["source_end"]);
            assert_eq!(row["source_order"], i as u64);
        }
        let from = locations[0]["source_start"].as_u64().unwrap() as usize;
        let to = locations[0]["source_end"].as_u64().unwrap() as usize;
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&bytes[from..to]).unwrap()["uuid"],
            "c1"
        );
        ids()
    };
    assert_eq!(before[0], "claude-ai:z");
    let first = before[1].strip_suffix("-0").unwrap();
    assert_eq!(before[2], format!("{first}-1"));
    fs::remove_file(path).unwrap();
    polylogue_testkit::delete_index(&w.root);
    let (mut e, _lock) = engine(&w, 8);
    assert!(e.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(ids(), before);
}

#[cfg(feature = "faults")]
#[test]
fn stopped_array_delivery_parses_stored_bytes_again_when_the_parser_version_changes() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("conversations.json");
    let bytes = serde_json::to_vec(&vec![
        conversation("new", 2, &[("n", "new")]),
        conversation("old", 1, &[("o", "old")]),
    ])
    .unwrap();
    fs::write(&path, bytes).unwrap();
    {
        let (mut e, _lock) = engine(&w, 8);
        polylogue_store::fault::arm(
            "parse",
            &path.to_string_lossy(),
            polylogue_store::fault::Action::Panic,
            1,
            1,
        );
        let report = e.import(std::slice::from_ref(&path)).unwrap();
        assert!(report.refused.is_empty(), "{report:?}");
        assert_eq!(report.work.errors.len(), 1, "{report:?}");
        assert_eq!(w.count("SELECT parsed_length AS n FROM parse_state"), 0);
        assert_eq!(w.count("SELECT COUNT(*) AS n FROM message"), 1);
        assert_eq!(
            w.count("SELECT SUM(used+skipped+unreadable) AS n FROM parse_state"),
            2
        );
    }
    fs::remove_file(&path).unwrap();
    let (mut e, _lock) = engine(&w, 8);
    let unchanged = e.run_until_idle().unwrap();
    assert!(unchanged.errors.is_empty(), "{unchanged:?}");
    assert_eq!(unchanged.bytes_read, 0, "{unchanged:?}");
    assert_eq!(
        w.count("SELECT SUM(used+skipped+unreadable) AS n FROM parse_state"),
        2
    );
    assert!(texts(&w, "chatgpt:new").is_empty());
    polylogue_store::fixture::older_parse(&e.archive, "chatgpt").unwrap();
    let retry = e.run_until_idle().unwrap();
    assert!(retry.errors.is_empty(), "{:?}", retry.errors);
    assert_eq!(retry.bytes_stored, 0, "{retry:?}");
    assert_eq!(texts(&w, "chatgpt:old"), ["old"]);
    assert_eq!(texts(&w, "chatgpt:new"), ["new"]);
    assert_eq!(
        w.count("SELECT SUM(used+skipped+unreadable) AS n FROM parse_state"),
        4
    );
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.extent"), 1);
}

#[test]
/// One batch commits while the next is parsed; the parse goes no further
/// until that commit ends (docs/architecture.md, pipeline). With a one-byte
/// chunk each conversation is its own batch.
fn array_delivery_waits_for_the_previous_batchs_commit() {
    struct Probe(std::sync::mpsc::Sender<()>);
    impl ExportParser for Probe {
        fn scan(
            &mut self,
            _: &str,
            reader: &mut dyn export::Input,
            sink: &mut dyn export::ItemSink,
        ) -> Result<export::ScanStats, export::ScanError> {
            export::scan(reader, |range, raw| {
                sink.push(range, Default::default(), raw.get().as_bytes())
            })
        }
        fn item(
            &mut self,
            _: &[u8],
            _: &mut polylogue_sources::document::Sink<'_>,
            _: &mut dyn ExportState,
        ) -> Result<(), String> {
            self.0.send(()).unwrap();
            Ok(())
        }
    }
    let w = ClaudeHome::new();
    let path = w.dir.path().join("conversations.json");
    fs::write(&path, "[{},{},{}]").unwrap();
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let (go_tx, go_rx) = std::sync::mpsc::channel();
    let (item_tx, item_rx) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let w = &w;
        let path = path.clone();
        scope.spawn(move || {
            let (mut e, _lock) = engine(w, 1);
            let captured = e
                .archive
                .prepare_bytes(&mut fs::File::open(&path).unwrap())
                .unwrap();
            let origin = polylogue_sources::origin::by_name("chatgpt").unwrap();
            let mut report = ImportReport::default();
            let due = e
                .import_pending(&path, origin, captured, &mut report)
                .unwrap()
                .unwrap();
            ready_tx.send(()).unwrap();
            go_rx.recv().unwrap();
            let parsed = e.execute_export(due, &mut Probe(item_tx), &mut Report::default());
            assert!(
                matches!(parsed.end, crate::parse::End::Done),
                "{:?}",
                parsed.end
            );
        });
        ready_rx.recv().unwrap();
        let db = rusqlite::Connection::open(w.index_db()).unwrap();
        db.execute_batch("BEGIN IMMEDIATE").unwrap();
        go_tx.send(()).unwrap();
        item_rx.recv().unwrap();
        item_rx.recv().unwrap();
        assert!(matches!(
            item_rx.recv_timeout(std::time::Duration::from_millis(100)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
        ));
        db.execute_batch("COMMIT").unwrap();
        item_rx.recv().unwrap();
    });
}

#[test]
fn repeated_conversation_markers_follow_logical_order_and_repeated_facts_keep_the_latest_order() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("conversations.json");
    let marker = |time, leaf| {
        let mut value = conversation("same", time, &[("a", "A"), ("b", "B")]);
        value["mapping"]["b"]["parent"] = serde_json::Value::Null;
        value["current_node"] = json!(leaf);
        if time != 1 {
            // Later markers still name known IDs, but contain no usable message bodies.
            for node in value["mapping"].as_object_mut().unwrap().values_mut() {
                node["message"]["content"] = serde_json::Value::Null;
            }
        }
        value
    };
    // Physical order ends in B, while chronological order is A -> B -> A.
    fs::write(
        &path,
        serde_json::to_vec(&vec![marker(1, "a"), marker(3, "a"), marker(2, "b")]).unwrap(),
    )
    .unwrap();
    {
        let (mut e, _lock) = engine(&w, 8);
        assert!(
            e.import(std::slice::from_ref(&path))
                .unwrap()
                .work
                .errors
                .is_empty()
        );
        assert_eq!(texts(&w, "chatgpt:same"), ["A", "B"]);
        assert_eq!(
            w.count("SELECT COUNT(*) AS n FROM message WHERE id='chatgpt:a' AND on_active_path=1"),
            1
        );
        assert_eq!(
            w.count("SELECT COUNT(*) AS n FROM message WHERE id='chatgpt:b' AND on_active_path=0"),
            1
        );
        let reads = w.reads();
        let r = reads.reader().unwrap();
        let orders = r.query("SELECT m.id,e.position AS source_order FROM event e JOIN message m ON m.id=e.after_message_id WHERE e.kind='active_leaf' ORDER BY m.id", &[]).unwrap();
        assert_eq!(orders.len(), 2);
        assert_eq!(orders[0]["id"], "chatgpt:a");
        assert_eq!(orders[0]["source_order"], 3);
        assert_eq!(orders[1]["source_order"], 2);
    }
    fs::remove_file(path).unwrap();
    polylogue_testkit::delete_index(&w.root);
    let (mut e, _lock) = engine(&w, 8);
    assert!(e.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(texts(&w, "chatgpt:same"), ["A", "B"]);
    assert_eq!(
        w.count("SELECT COUNT(*) AS n FROM message WHERE id='chatgpt:a' AND on_active_path=1"),
        1
    );
    assert_eq!(
        w.count("SELECT COUNT(*) AS n FROM message WHERE id='chatgpt:b' AND on_active_path=0"),
        1
    );
}

#[test]
fn active_chatgpt_branch_follows_the_newest_export_update() {
    let w = ClaudeHome::new();
    let active = || {
        let reads = w.reads();
        let reader = reads.reader().unwrap();
        let rows = reader
            .query(
                "SELECT id FROM message WHERE id IN ('chatgpt:red','chatgpt:blue')
                 AND on_active_path=1",
                &[],
            )
            .unwrap();
        assert_eq!(rows.len(), 1);
        rows[0]["id"].as_str().unwrap().to_owned()
    };
    {
        let (mut e, _lock) = engine(&w, 8);
        for (number, time, leaf, expected) in [
            (1, 1_785_578_410, "red", "chatgpt:red"),
            (2, 1_785_578_420, "blue", "chatgpt:blue"),
            (3, 1_785_578_430, "red", "chatgpt:red"),
            (4, 1_785_578_415, "blue", "chatgpt:red"),
        ] {
            let path = w.dir.path().join(format!("conversations-{number:03}.json"));
            let mut value = conversation(
                "branch",
                1,
                &[("u", "Prompt"), ("red", "Red"), ("blue", "Blue")],
            );
            value["mapping"]["blue"]["parent"] = json!("u");
            value["current_node"] = json!(leaf);
            value["update_time"] = json!(time);
            fs::write(&path, serde_json::to_vec(&[value]).unwrap()).unwrap();
            let report = e.import(&[path]).unwrap();
            assert!(report.refused.is_empty(), "{report:?}");
            assert!(report.work.errors.is_empty(), "{report:?}");
            assert_eq!(active(), expected);
        }
        assert_eq!(texts(&w, "chatgpt:branch"), ["Prompt", "Red", "Blue"]);
    }
    polylogue_testkit::delete_index(&w.root);
    let (mut e, _lock) = engine(&w, 8);
    assert!(e.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(active(), "chatgpt:red");
}

#[test]
fn pending_live_input_commits_before_bulk_array_delivery() {
    let w = ClaudeHome::new();
    let (mut e, _lock) = crate::import::tests::engine_with_workers(&w, 1 << 20, 1);
    // The walk will see both inputs. Give the export the later activity
    // (the fixture clock), so only the new commit can put the append first.
    e.capture_line(&w, "live", "before", 1);
    let path = w.dir.path().join("conversations.json");
    let bytes = serde_json::to_vec(&[conversation("bulk", 1, &[("b", "bulk")])]).unwrap();
    let captured = e.archive.prepare_bytes(bytes.as_slice()).unwrap();
    let origin = polylogue_sources::origin::by_name("chatgpt").unwrap();
    let mut report = ImportReport::default();
    e.import_pending(&path, origin, captured, &mut report)
        .unwrap()
        .unwrap();
    e.catch_up.walk_again();
    e.capture_line(&w, "live", "after", 2);

    // Both parses are eligible together and fit in one part each. Compare
    // the commits readers see, independent of when the worker wakes up.
    e.finish_catch_up(&mut report.work).unwrap();
    assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
    assert_eq!(w.texts("live"), ["before", "after"]);
    assert_eq!(texts(&w, "chatgpt:bulk"), ["bulk"]);
    let live = w.count("SELECT commit_number AS n FROM session WHERE id='claude-code:live'");
    let bulk = w.count("SELECT commit_number AS n FROM session WHERE id='chatgpt:bulk'");
    assert!(live < bulk, "live commit {live}, export commit {bulk}");
}

#[test]
fn a_live_append_during_bulk_array_processing_is_served_by_the_next_pass() {
    struct Paused {
        parser: Box<dyn ExportParser>,
        entered: std::sync::mpsc::Sender<()>,
        resume: std::sync::mpsc::Receiver<()>,
    }
    impl ExportParser for Paused {
        fn scan(
            &mut self,
            input: &str,
            reader: &mut dyn export::Input,
            sink: &mut dyn export::ItemSink,
        ) -> Result<export::ScanStats, export::ScanError> {
            self.parser.scan(input, reader, sink)
        }
        fn item(
            &mut self,
            value: &[u8],
            sink: &mut polylogue_sources::document::Sink<'_>,
            first_sessions: &mut dyn ExportState,
        ) -> Result<(), String> {
            if self.entered.send(()).is_ok() {
                self.resume.recv().unwrap();
            }
            self.parser.item(value, sink, first_sessions)
        }
    }
    let w = ClaudeHome::new();
    w.append(
        "live.jsonl",
        &polylogue_testkit::claude_user("u1", "live", "before"),
    );
    let bulk = w.dir.path().join("conversations.json");
    fs::write(
        &bulk,
        serde_json::to_vec(&vec![conversation("bulk", 1, &[("b", "bulk")])]).unwrap(),
    )
    .unwrap();
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (resume_tx, resume_rx) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let w = &w;
        scope.spawn(move || {
            let (mut e, _lock) = engine(w, 8);
            e.run_until_idle().unwrap();
            let captured = e
                .archive
                .prepare_bytes(fs::File::open(&bulk).unwrap())
                .unwrap();
            let origin = polylogue_sources::origin::by_name("chatgpt").unwrap();
            let due = e
                .import_pending(&bulk, origin, captured, &mut ImportReport::default())
                .unwrap()
                .unwrap();
            let Some(polylogue_sources::Parse::Export(parser)) = (origin.open)(&bulk) else {
                panic!("array");
            };
            let parsed = e.execute_export(
                due,
                &mut Paused {
                    parser,
                    entered: entered_tx,
                    resume: resume_rx,
                },
                &mut Report::default(),
            );
            assert!(
                matches!(parsed.end, crate::parse::End::Done),
                "{:?}",
                parsed.end
            );
            assert_eq!(w.texts("live"), ["before"]);
            let pass = e.run_until_idle().unwrap();
            assert!(pass.errors.is_empty(), "{:?}", pass.errors);
            assert_eq!(w.texts("live"), ["before", "during bulk"]);
        });
        entered_rx.recv().unwrap();
        w.append(
            "live.jsonl",
            &polylogue_testkit::claude_user("u2", "live", "during bulk"),
        );
        assert_eq!(w.texts("live"), ["before"]);
        resume_tx.send(()).unwrap();
    });
}

mod ai_studio;
mod gemini_cli;
mod grok_cli;
mod openai_chat;

mod polylogue_bundle;

mod input_events;

mod delivery;

mod batches;

/// Between two exports of one conversation the newer export supplies the
/// message, by the newest time its whole scan found; the message that makes
/// it newer sits last in each file, after the shared ones, so a time learnt
/// only as deliveries arrive would rank the exports by parse timing.
/// Whichever export is imported first, the later export is shown: for
/// claude.ai, whose records state their time in a header, and for
/// OpenRouter, whose newest time is found by reading its messages.
#[test]
fn the_newer_export_supplies_a_shared_message_in_either_import_order() {
    let claude = |newest: &str| {
        serde_json::to_vec_pretty(&json!([
            {"uuid": "shared", "name": "Shared", "updated_at": "2026-06-01T00:00:00Z",
             "chat_messages": [
                {"uuid": "question", "sender": "human", "text": "A question", "created_at": "2026-06-01T00:00:00Z"},
                {"uuid": "answer", "sender": "assistant", "text": "An answer", "created_at": "2026-06-01T00:01:00Z"}]},
            {"uuid": format!("later-{newest}"), "name": "Later", "updated_at": newest,
             "chat_messages": [
                {"uuid": format!("late-{newest}"), "sender": "human", "text": "Later", "created_at": newest}]}
        ]))
        .unwrap()
    };
    let room = |newest: &str| {
        serde_json::to_vec_pretty(&json!({"version": "example", "title": "Room",
            "characters": {"char": {"model": "example-model"}},
            "messages": {
                "q": {"id": "room-question", "type": "user", "content": "A question",
                      "createdAt": "2026-06-01T00:00:00Z"},
                "a": {"id": "room-answer", "type": "assistant", "characterId": "char",
                      "parentMessageId": "room-question", "content": "An answer",
                      "createdAt": "2026-06-01T00:01:00Z"},
                "l": {"id": format!("late-{newest}"), "type": "user", "parentMessageId": "room-answer",
                      "content": "Later", "createdAt": newest}}}))
        .unwrap()
    };
    type Export = fn(&str) -> Vec<u8>;
    let cases: [(Export, &str, &str); 2] = [
        (claude, "conversations.json", "claude-ai:answer"),
        (room, "OpenRouter Chat room.json", "openrouter:room-answer"),
    ];
    for (export, file, answer) in cases {
        newer_export_case(export, file, answer);
    }
}

/// A later ChatGPT export can leave out the tool, system and hidden nodes of
/// a conversation and link what it keeps across the gap: the final answer's
/// parent is the question there, while the fuller, older export puts the
/// call and its result between them. The shown path keeps every message the
/// fuller export states and the call is counted, whichever export is
/// imported first and after the index is built again from the archive: the
/// date of an export never decides a parent. The answer's content still
/// comes from the newer export, which no longer carries its citations.
#[test]
fn a_cut_down_newer_chatgpt_export_keeps_the_fuller_exports_path() {
    let node = |id: &str, parent: Option<&str>, message: serde_json::Value| {
        (
            id.to_owned(),
            json!({"id": id, "parent": parent, "children": [], "message": message}),
        )
    };
    let message = |id: &str, role: &str, time: u64, content: serde_json::Value| {
        json!({"id": id, "author": {"role": role, "name": null}, "create_time": time,
               "content": content, "status": "finished_successfully", "recipient": "all",
               "metadata": {}})
    };
    let text = |words: &str| json!({"content_type": "text", "parts": [words]});
    let question = message("question", "user", 1, text("Run it"));
    let mut call = message(
        "call",
        "assistant",
        2,
        json!({"content_type": "code", "language": "python", "text": "print(1)"}),
    );
    call["recipient"] = json!("python");
    let mut result = message(
        "result",
        "tool",
        3,
        json!({"content_type": "execution_output", "text": "1"}),
    );
    result["author"]["name"] = json!("python");
    let answer = message("answer", "assistant", 4, text("It printed 1"));
    let mut cited = answer.clone();
    cited["metadata"] = json!({"citations": [{"start_ix": 0, "end_ix": 2}]});
    let conversation = |nodes: Vec<(String, serde_json::Value)>| {
        json!({"id": "run", "title": "Run", "create_time": 1, "update_time": 10,
               "current_node": "answer",
               "mapping": nodes.into_iter().collect::<serde_json::Map<_, _>>()})
    };
    let fuller = serde_json::to_vec(&json!([conversation(vec![
        node("root", None, serde_json::Value::Null),
        node("question", Some("root"), question.clone()),
        node("call", Some("question"), call),
        node("result", Some("call"), result),
        node("answer", Some("result"), cited),
    ])]))
    .unwrap();
    // The later export is newer through another conversation it holds.
    let cut = serde_json::to_vec(&json!([
        conversation(vec![
            node("root", None, serde_json::Value::Null),
            node("question", Some("root"), question),
            node("answer", Some("question"), answer),
        ]),
        {"id": "later", "title": "Later", "create_time": 20, "update_time": 20,
         "current_node": "late",
         "mapping": {"late": {"id": "late", "parent": null, "children": [],
                              "message": message("late", "user", 20, text("Later"))}}}
    ]))
    .unwrap();
    let fuller_input = polylogue_model::BlobHash::of(&fuller).to_string();
    let cut_input = polylogue_model::BlobHash::of(&cut).to_string();
    let check = |w: &ClaudeHome, case: &str| {
        let reads = w.reads();
        let reader = reads.reader().unwrap();
        let path = reader
            .query(
                "SELECT m.id, m.parent_id AS parent FROM message m JOIN session s ON s.pk = m.session_pk
                 WHERE s.id = 'chatgpt:run' AND m.duplicate_of IS NULL
                   AND COALESCE(m.on_active_path, 1) = 1
                 ORDER BY m.session_order",
                &[],
            )
            .unwrap();
        assert_eq!(
            path,
            [
                json!({"id": "chatgpt:question", "parent": null}),
                json!({"id": "chatgpt:call", "parent": "chatgpt:question"}),
                json!({"id": "chatgpt:result", "parent": "chatgpt:call"}),
                json!({"id": "chatgpt:answer", "parent": "chatgpt:result"}),
            ],
            "{case}"
        );
        assert_eq!(
            w.count("SELECT tool_call_count AS n FROM session WHERE id = 'chatgpt:run'"),
            1,
            "{case}"
        );
        let shown = reader
            .query(
                "SELECT i.id AS input,p.chain=c.number AS its_chain,p.message_id,p.session_id
                 FROM message m JOIN message_parse p ON p.pk=m.statement_pk
                 JOIN input_key i ON i.pk=p.input_pk
                 JOIN inputs.chain c ON c.input=i.id WHERE m.id='chatgpt:answer'",
                &[],
            )
            .unwrap();
        assert_eq!(
            shown,
            [
                json!({"input": cut_input, "its_chain": 1, "message_id": "chatgpt:answer",
                    "session_id": "chatgpt:run"})
            ],
            "{case}"
        );
        let donors = reader
            .query(
                "SELECT r.field_group,i.id AS input,p.chain=c.number AS its_chain,p.message_id,p.session_id
                 FROM message m JOIN message_route r ON r.message_pk=m.pk
                 JOIN message_parse p ON p.pk=r.statement_pk
                 JOIN input_key i ON i.pk=p.input_pk JOIN inputs.chain c ON c.input=i.id
                 WHERE m.id='chatgpt:answer' ORDER BY r.field_group",
                &[],
            )
            .unwrap();
        assert_eq!(
            donors,
            [
                json!({"field_group": "parent", "input": fuller_input, "its_chain": 1,
                    "message_id": "chatgpt:answer", "session_id": "chatgpt:run"})
            ],
            "{case}"
        );
    };
    for cut_first in [false, true] {
        let w = ClaudeHome::new();
        let mut paths = Vec::new();
        for (name, bytes) in [("fuller", &fuller), ("cut", &cut)] {
            let dir = w.dir.path().join(name);
            fs::create_dir_all(&dir).unwrap();
            let path = dir.join("conversations.json");
            fs::write(&path, bytes).unwrap();
            paths.push(path);
        }
        if cut_first {
            paths.reverse();
        }
        {
            let (mut e, _lock) = engine(&w, 8);
            for path in &paths {
                let report = e.import(std::slice::from_ref(path)).unwrap();
                assert!(report.refused.is_empty(), "{report:?}");
            }
            assert!(e.run_until_idle().unwrap().errors.is_empty());
        }
        check(&w, &format!("cut export first: {cut_first}"));
        polylogue_testkit::delete_index(&w.root);
        {
            let (mut e, _lock) = engine(&w, 8);
            assert!(e.run_until_idle().unwrap().errors.is_empty());
        }
        check(&w, &format!("rebuilt, cut export first: {cut_first}"));
    }
}

fn newer_export_case(export: fn(&str) -> Vec<u8>, file: &str, answer: &str) {
    let june = export("2026-06-30T00:00:00Z");
    let july = export("2026-07-31T00:00:00Z");
    let july_input = polylogue_model::BlobHash::of(&july).to_string();
    for first_july in [false, true] {
        let w = ClaudeHome::new();
        let mut paths = Vec::new();
        for (name, bytes) in [("june", &june), ("july", &july)] {
            let dir = w.dir.path().join(name);
            fs::create_dir_all(&dir).unwrap();
            let path = dir.join(file);
            fs::write(&path, bytes).unwrap();
            paths.push(path);
        }
        if first_july {
            paths.reverse();
        }
        let (mut e, _lock) = engine(&w, 8);
        for path in &paths {
            let report = e.import(std::slice::from_ref(path)).unwrap();
            assert!(report.refused.is_empty(), "{report:?}");
        }
        assert!(e.run_until_idle().unwrap().errors.is_empty());
        let shown = w
            .reads()
            .reader()
            .unwrap()
            .query(
                "SELECT i.id AS input FROM message m
                 JOIN message_parse p ON p.pk=m.statement_pk
                 JOIN input_key i ON i.pk=p.input_pk
                 WHERE m.id = ?1",
                &[polylogue_store::SqlValue::Text(answer.into())],
            )
            .unwrap();
        assert_eq!(
            shown,
            [json!({"input": july_input})],
            "{answer}, July first: {first_july}"
        );
    }
}
