mod appends;

use polylogue_testkit::{ClaudeHome, claude_user};

fn fragment(uuid: &str, text: &str) -> String {
    format!(
        "{}\n",
        serde_json::json!({"type":"assistant","uuid":uuid,"sessionId":"continuation","requestId":"same-request","timestamp":"2026-03-01T10:00:01Z","message":{"id":"same-response","role":"assistant","model":"fixture-model","content":[{"type":"text","text":text}]}})
    )
}

#[test]
fn restart_resumes_response_assembly_after_checking_the_stored_prefix() {
    let home = ClaudeHome::new();
    home.append(
        "continuation.jsonl",
        &claude_user("prompt", "continuation", &"prefix ".repeat(32768)),
    );
    home.append("continuation.jsonl", &fragment("first", "First fragment."));
    let prefix = std::fs::metadata(home.file("continuation.jsonl"))
        .unwrap()
        .len();
    {
        let (mut engine, _lock) = crate::import::tests::engine(&home, 4096);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
        let state = engine
            .capture
            .locations
            .get(&home.file("continuation.jsonl"))
            .unwrap();
        let reader = engine.reads.reader().unwrap();
        let progress = reader.latest_chain(&state.input_id).unwrap().unwrap();
        let stored = reader.chain_state(&state.input_id, progress.chain).unwrap();
        assert_eq!(stored.parsed_to(), prefix);
        assert_eq!(
            stored.version(),
            Some(state.origin.parse_version().as_str())
        );
        assert!(stored.resume().is_some());
    }
    let suffix = fragment("last", "Final fragment.");
    home.append("continuation.jsonl", &suffix);
    let (mut engine, _lock) = crate::import::tests::engine(&home, 4096);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(
        pass.bytes_read,
        prefix + 2 * suffix.len() as u64,
        "{pass:?}"
    );
    assert_eq!(pass.bytes_stored, suffix.len() as u64, "{pass:?}");
    let session = polylogue_model::SessionId::parse("claude-code:continuation").unwrap();
    let reader = engine.reads.reader().unwrap();
    let messages = reader.messages(&session, false).unwrap();
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[1].blocks.len(), 2);
    assert_eq!(messages[1].blocks[0].text(), Some("First fragment."));
    assert_eq!(messages[1].blocks[1].text(), Some("Final fragment."));
}

#[test]
fn stopping_a_replacement_keeps_the_old_response_until_retry() {
    use super::{ChainParse, Cut, End, Hand};
    use polylogue_store::writer::Again;

    let home = ClaudeHome::new();
    let first = fragment("first", "First");
    let last = fragment("final", "Final");
    let chunk = first.len() as u64;
    home.append("continuation.jsonl", &first);
    let session = polylogue_model::SessionId::parse("claude-code:continuation").unwrap();
    let input;
    {
        let (mut engine, _lock) = crate::import::tests::engine_with_workers(&home, chunk, 1);
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
        assert_eq!(home.texts("continuation"), ["First"]);
        home.append("continuation.jsonl", &last);
        engine.capture_line(&home, "continuation", "tail", 1);
        input = engine.capture.locations[&home.file("continuation.jsonl")]
            .input_id
            .clone();
        assert_eq!(
            engine
                .writer
                .again(Again::Origin("claude-code".into()))
                .unwrap(),
            1
        );
        let mut pending = engine.pending(&input).unwrap().unwrap();
        assert!(pending.reparse);
        assert!(pending.go_on_from(&engine.reads).unwrap());
        let mut parse = ChainParse::new(pending, engine.writer.sender(), None);
        let hand = Hand::new(engine.pool.shared(), 0);
        let context = engine.worker_context();
        // Both fragments have reached the replacement, but the tail has not.
        assert!(parse.part(&context, &hand));
        assert!(parse.part(&context, &hand));
        assert_eq!(parse.reached.at, chunk + last.len() as u64);
        let mut stopped = parse.finish(Some(Cut::Stopped));
        stopped.answered();
        assert!(matches!(stopped.end, End::Stopped));
        assert!(engine.writer.flush_rows().unwrap().errors.is_empty());
        assert_eq!(home.texts("continuation"), ["First"]);
        assert!(
            stopped
                .chain
                .checkpoint()
                .current(&engine.reads.reader().unwrap())
                .unwrap()
        );
    }

    let (mut engine, _lock) = crate::import::tests::engine(&home, chunk);
    let retry = engine.pending(&input).unwrap().unwrap();
    assert!(retry.reparse);
    assert_eq!(retry.from, 0);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    assert!(engine.pending(&input).unwrap().is_none());
    let messages = engine
        .reads
        .reader()
        .unwrap()
        .messages(&session, false)
        .unwrap();
    assert_eq!(messages.len(), 2);
    let response = messages
        .iter()
        .find(|m| m.id.to_string() == "claude-code:first")
        .unwrap();
    assert_eq!(response.blocks.len(), 2);
    assert_eq!(response.blocks[0].text(), Some("First"));
    assert_eq!(response.blocks[1].text(), Some("Final"));
    assert!(messages.iter().any(|m| m.text() == "tail"));
}

/// docs/archive.md, Parser versions: a chain whose parse cannot go on
/// (its carried state is gone) is read from its start, which gives the
/// same parse.
#[test]
fn missing_parser_state_reads_the_chain_again_from_its_start() {
    let home = ClaudeHome::new();
    home.append(
        "missing.jsonl",
        &claude_user("first", "missing", &"prefix ".repeat(4096)),
    );
    let path = home.file("missing.jsonl");
    let prefix = std::fs::metadata(&path).unwrap().len();
    {
        let (mut engine, _lock) = crate::import::tests::engine(&home, 1024);
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
        let index = rusqlite::Connection::open(engine.archive.index_db()).unwrap();
        index
            .execute_batch("UPDATE parse_state SET resumes=0; DELETE FROM parser_checkpoint")
            .unwrap();
    }
    let mut suffix = String::new();
    for index in 0..20 {
        suffix.push_str(&claude_user(
            &format!("later-{index}"),
            "missing",
            &"suffix ".repeat(80),
        ));
    }
    home.append("missing.jsonl", &suffix);
    let (mut engine, _lock) = crate::import::tests::engine(&home, 1024);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(pass.bytes_stored, suffix.len() as u64);
    let input = engine.capture.location_id(&path);
    let reader = engine.reads.reader().unwrap();
    let progress = reader.latest_chain(&input).unwrap().unwrap();
    assert_eq!(progress.stored, prefix + suffix.len() as u64);
    assert_eq!(progress.state.parsed_to(), prefix + suffix.len() as u64);
    assert_eq!(home.texts("missing").len(), 21);
}

#[test]
fn native_memory_edits_keep_both_citable_versions_after_reopen() {
    let home = ClaudeHome::new();
    let paths = [
        home.file("memory/MEMORY.md"),
        home.home.join(".codex/memories/MEMORY.md"),
    ];
    for text in ["Orchard", "Orchard path", "Meadow"] {
        for path in &paths {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        let (mut engine, _lock) = crate::import::tests::engine(&home, 1024);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
    }
    let (mut engine, _lock) = crate::import::tests::engine(&home, 1024);
    assert_eq!(engine.run_until_idle().unwrap().bytes_stored, 0);
    let reader = engine.reads.reader().unwrap();
    for path in paths {
        let input = engine.capture.location_id(&path);
        let rows=reader.query("SELECT d.id FROM document d JOIN input_key i ON i.pk=d.input_pk WHERE i.id=?1 ORDER BY d.source_chain",&[polylogue_store::read::SqlValue::Text(input)]).unwrap();
        assert_eq!(rows.len(), 3, "{rows:?}");
        for (row, text) in rows.iter().zip(["Orchard", "Orchard path", "Meadow"]) {
            let doc = reader
                .document(&polylogue_model::DocumentId::parse(row["id"].as_str().unwrap()).unwrap())
                .unwrap()
                .unwrap();
            assert_eq!(doc.purpose, polylogue_model::DocumentPurpose::Memory);
            assert_eq!(doc.authorship, polylogue_model::DocumentAuthorship::Unknown);
            assert_eq!(
                doc.blocks,
                vec![polylogue_model::Block::Text { text: text.into() }]
            );
        }
    }
}

#[test]
fn raw_only_capture_keeps_bytes_without_inventing_a_parser_checkpoint_or_parsing_them_again() {
    let home = ClaudeHome::new();
    let dir = home.home.join(".codex/shell_snapshots");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("snapshot.sh");
    let bytes = b"{\"id\":\"synthetic-native\",\"content\":\"captured raw\"}\n";
    std::fs::write(&path, bytes).unwrap();
    for attempt in 0..3 {
        let (mut engine, _lock) = crate::import::tests::engine(&home, 1024);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
        if attempt > 0 {
            assert_eq!(pass.bytes_read, 0, "{pass:?}");
            assert_eq!(pass.bytes_stored, 0, "{pass:?}");
        }
        let input = engine.capture.location_id(&path);
        let reader = engine.reads.reader().unwrap();
        let progress = reader.latest_chain(&input).unwrap().unwrap();
        assert_eq!(progress.stored, bytes.len() as u64);
        assert_eq!(progress.state.parsed_to(), 0);
        assert!((progress.state == polylogue_model::chain::ChainState::Unparsed));
        let rows = reader.query("SELECT count(*) AS n FROM parse_state p JOIN input_key i ON i.pk=p.input_pk WHERE i.id=?1", &[polylogue_store::read::SqlValue::Text(input)]).unwrap();
        assert_eq!(rows[0]["n"], 0);
        let contracts = crate::parser_contracts();
        let missing = reader.missing(&contracts, None).unwrap();
        assert!(
            missing.iter().all(|item| item.origin.is_none()),
            "{missing:?}"
        );
        let files = reader.file_counts(&contracts).unwrap();
        assert_eq!(files.total(polylogue_store::read::FileState::Side), 1);
    }
}

#[test]
fn declared_registry_keeps_absent_raw_only_origins_valid_and_real_row_dump_versions() {
    use polylogue_store::ParserContract;
    let home = ClaudeHome::new();
    let (engine, _lock) = crate::import::tests::engine(&home, 1024);
    let contracts = crate::parser_contracts();
    let report = engine
        .reads
        .reader()
        .unwrap()
        .file_counts(&contracts)
        .unwrap();
    assert!(
        report.counts.iter().all(|count| count.count == 0),
        "{report:?}"
    );
    assert!(matches!(
        contracts
            .iter()
            .find(|contract| contract.origin() == "tool-context"),
        Some(ParserContract::Expected { .. })
    ));
    assert!(matches!(
        contracts.iter().find(|contract| contract.origin() == "pi"),
        Some(ParserContract::Expected { .. })
    ));
    let shared = format!(
        "record-readers={},commands={},row-dump={}",
        polylogue_sources::parse::PART.version,
        polylogue_model::command::VERSION,
        polylogue_sources::row_dump::PART.version
    );
    let llm = polylogue_sources::origin::by_name("llm")
        .unwrap()
        .parse_version();
    assert!(llm.contains(",datasette-llm="));
    for (name, expected) in [("tool-database", shared.as_str()), ("llm", llm.as_str())] {
        assert!(matches!(
            contracts.iter().find(|contract| contract.origin() == name),
            Some(ParserContract::Expected { version, .. }) if version == expected
        ));
    }
    assert!(matches!(
        contracts
            .iter()
            .find(|contract| contract.origin() == "export-file"),
        Some(ParserContract::Expected { .. })
    ));
}

fn keyed_fragment(uuid: &str, key: &str, text: &str) -> String {
    format!(
        "{}\n",
        serde_json::json!({"type":"assistant","uuid":uuid,"sessionId":"keyed","message":{"id":key,"role":"assistant","content":[{"type":"text","text":text}]}})
    )
}

#[test]
fn a_response_without_uuids_keeps_its_id_across_commits_and_rewrite() {
    use polylogue_model::{BlobHash, Block, SessionId};
    use serde_json::json;

    let fragment = |key, blocks| {
        format!(
            "{}\n",
            json!({"type":"assistant","sessionId":"keyed","message":{
                "id":key,"role":"assistant","content":blocks
            }})
        )
    };
    let text = || json!([{"type":"text","text":"Equal text."}]);
    let records = [
        fragment("a", text()),
        fragment("a", text()),
        fragment(
            "a",
            json!([{"type":"image","source":{
                "type":"base64","media_type":"image/png","data":"eA=="
            }}]),
        ),
        fragment("b", text()),
    ];
    let first = "claude-code:keyed~assistant-07812b9989ad7367-0";
    let second = "claude-code:keyed~assistant-07812b9989ad7367-1";
    let session = SessionId::parse("claude-code:keyed").unwrap();
    let prefix = records[..3].iter().map(String::len).sum::<usize>();
    let mut whole = None;
    for (chunk, cuts) in [
        (4096, &[4][..]),
        (196, &[4][..]),
        (4096, &[1, 4][..]),
        (4096, &[2, 4][..]),
        (4096, &[1, 2, 3, 4][..]),
    ] {
        let home = ClaudeHome::new();
        let mut start = 0;
        for &end in cuts {
            home.append("keyed.jsonl", &records[start..end].concat());
            let (mut engine, _lock) = crate::import::tests::engine(&home, chunk);
            let pass = engine.run_until_idle().unwrap();
            assert!(pass.errors.is_empty(), "{cuts:?}: {pass:?}");
            start = end;
        }

        let (mut engine, _lock) = crate::import::tests::engine(&home, chunk);
        {
            let reader = engine.reads.reader().unwrap();
            let messages = reader.messages(&session, false).unwrap();
            assert_eq!(
                messages
                    .iter()
                    .map(|m| m.id.to_string())
                    .collect::<Vec<_>>(),
                [first, second],
                "{cuts:?}"
            );
            assert!(matches!(
                messages[0].blocks.as_slice(),
                [Block::Text { text: a }, Block::Text { text: b }, Block::Image(image)]
                if a == "Equal text." && b == a && image.blob == Some(BlobHash::of(b"x"))
            ));
            assert_eq!(messages[1].text(), "Equal text.");
            let rows = reader
                .query(
                    "SELECT message_id, response_key, id_kind, source_start, source_length
                 FROM message_parse WHERE session_id = 'claude-code:keyed' ORDER BY source_start",
                    &[],
                )
                .unwrap();
            assert_eq!(
                rows,
                [
                    json!({"message_id":first,"response_key":"a","id_kind":"content",
                           "source_start":0,"source_length":prefix-1}),
                    json!({"message_id":second,"response_key":"b","id_kind":"content",
                           "source_start":prefix,"source_length":records[3].len()-1}),
                ]
            );
            let aliases = reader
                .query(
                    "SELECT name, target, source_start, source_length
                 FROM message_alias ORDER BY source_start",
                    &[],
                )
                .unwrap();
            assert_eq!(aliases.len(), 2, "{cuts:?}");
            assert_eq!(aliases[0]["target"], first);
            assert_eq!(aliases[1]["target"], first);
            assert_eq!(aliases[0]["source_start"], records[0].len());
            assert_eq!(
                aliases[1]["source_start"],
                records[0].len() + records[1].len()
            );
            let observed = (messages, aliases);
            match &whole {
                Some(expected) => assert_eq!(&observed, expected, "{cuts:?}"),
                None => whole = Some(observed),
            }
        }
        if cuts.len() == 4 {
            std::fs::write(
                home.file("keyed.jsonl"),
                keyed_fragment("replacement", "replacement", "Different text."),
            )
            .unwrap();
            let pass = engine.run_until_idle().unwrap();
            assert!(pass.errors.is_empty(), "{pass:?}");
            let reader = engine.reads.reader().unwrap();
            let messages = reader.messages(&session, false).unwrap();
            assert_eq!(messages.len(), 1);
            assert_eq!(messages[0].id.to_string(), "claude-code:replacement");
        }
    }
}

#[test]
fn a_response_growing_across_appends_is_joined_from_the_chains_rows() {
    let home = ClaudeHome::new();
    let mut length = 0;
    for (uuid, text) in [("first", "one"), ("second", "two"), ("third", "three")] {
        let suffix = keyed_fragment(uuid, "response-a", text);
        home.append("keyed.jsonl", &suffix);
        let (mut engine, _lock) = crate::import::tests::engine(&home, 4096);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
        if length > 0 {
            assert_eq!(
                pass.bytes_read,
                length + 2 * suffix.len() as u64,
                "{pass:?}"
            );
            assert_eq!(pass.bytes_stored, suffix.len() as u64, "{pass:?}");
        }
        length += suffix.len() as u64;
    }
    let (engine, _lock) = crate::import::tests::engine(&home, 4096);
    let reader = engine.reads.reader().unwrap();
    let messages = reader
        .messages(
            &polylogue_model::SessionId::parse("claude-code:keyed").unwrap(),
            false,
        )
        .unwrap();
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].text(), "one\n\ntwo\n\nthree");
    drop(reader);
    let index = rusqlite::Connection::open(engine.archive.index_db()).unwrap();
    let column = |sql: &str| -> Vec<(String, String)> {
        index
            .prepare(sql)
            .unwrap()
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap()
    };
    // The chain's rows keep the response key as written and an alias row
    // for each later record (docs/sessions.md, Names and references).
    assert_eq!(
        column(
            "SELECT s.response_key,s.message_id FROM message_parse s WHERE s.response_key IS NOT NULL"
        ),
        [("response-a".to_owned(), "claude-code:first".to_owned())]
    );
    assert_eq!(
        column("SELECT name,target FROM message_alias ORDER BY name"),
        [
            (
                "claude-code:second".to_owned(),
                "claude-code:first".to_owned()
            ),
            (
                "claude-code:third".to_owned(),
                "claude-code:first".to_owned()
            ),
        ]
    );
    // The texts of the earlier parses of the growing response leave:
    // every text is named by a block row or held by a statement.
    assert_eq!(
        index
            .query_row(
                "SELECT count(*) FROM text t WHERE t.parse_holds=0
                 AND NOT EXISTS(SELECT 1 FROM block b WHERE b.text_id=t.id)",
                [],
                |r| r.get::<_, i64>(0)
            )
            .unwrap(),
        0
    );
}

#[test]
fn an_append_continues_an_earlier_response_and_resolves_its_alias() {
    // An append stored in one range is read once by its parse. One stored
    // in two ranges is read once when its parse begins after both are
    // committed, and its first range once more when the parse begins
    // between the two commits: catch-up parses what is committed and does
    // not wait for a capture to end. The second case is forced here.
    an_append_is_read(256, false);
    #[cfg(feature = "faults")]
    an_append_is_read(128, true);
}

fn an_append_is_read(chunk: u64, between: bool) {
    let home = ClaudeHome::new();
    home.append(
        "keyed.jsonl",
        &keyed_fragment("first", "response-a", "first"),
    );
    for key in ["b", "c", "d", "e", "f"] {
        home.append("keyed.jsonl", &keyed_fragment(key, key, key));
    }
    let prefix = std::fs::metadata(home.file("keyed.jsonl")).unwrap().len();
    {
        let (mut engine, _lock) = crate::import::tests::engine(&home, 4096);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
    }
    let suffix = keyed_fragment("late", "response-a", "last");
    home.append("keyed.jsonl", &suffix);
    // The append joins a response stated before it from the chain's rows.
    assert_eq!(
        suffix.len() as u64 > chunk,
        between,
        "{} bytes appended",
        suffix.len()
    );
    assert!(suffix.len() as u64 <= 2 * chunk);
    let (mut engine, _lock) = crate::import::tests::engine(&home, chunk);
    let pass = if between {
        parsed_between_two_commits(&mut engine)
    } else {
        engine.run_until_idle().unwrap()
    };
    assert!(pass.errors.is_empty(), "{pass:?}");
    // One prefix comparison, one capture read and one read of the stored
    // append by its parse; its first range once more when the parse began
    // between the append's two commits.
    let read = prefix + 2 * suffix.len() as u64;
    assert_eq!(
        pass.bytes_read,
        read + if between { chunk } else { 0 },
        "{pass:?}"
    );
    assert_eq!(pass.bytes_stored, suffix.len() as u64, "{pass:?}");
    let reader = engine.reads.reader().unwrap();
    let messages = reader
        .messages(
            &polylogue_model::SessionId::parse("claude-code:keyed").unwrap(),
            false,
        )
        .unwrap();
    assert_eq!(messages.len(), 6);
    assert_eq!(
        messages
            .iter()
            .find(|m| m.id.native().as_str() == "first")
            .unwrap()
            .text(),
        "first\n\nlast"
    );
    let message_reference = polylogue_model::Reference::Message(
        polylogue_model::MessageId::parse("claude-code:late").unwrap(),
    );
    let polylogue_model::Reference::Message(id) = &message_reference else {
        unreachable!()
    };
    let resolved = reader.message_with_block_selection(id).unwrap().unwrap().0;
    assert_eq!(resolved.id.native().as_str(), "first");
    assert_eq!(message_reference.to_string(), "message:claude-code:late");
    let options = polylogue_store::query::Options {
        clock: query_language::time::Clock::new(
            "2026-11-08T12:00:00Z".parse().unwrap(),
            query_language::time::DaySetting::new(
                jiff::tz::TimeZone::UTC,
                jiff::civil::Time::midnight(),
            )
            .unwrap(),
        ),
        origins: vec!["claude-code".into()],
        page_size: None,
        random_seed: Some(1),
        embeddings: false,
        self_session: None,
        here: None,
        seen_marks_of: None,
        fields: vec!["id".into()],
        conversation_session: None,
    };
    // Select the message grain so the row's id names the resolved message.
    let program =
        polylogue_store::query::compile(&format!("messages where {message_reference}"), &options)
            .unwrap();
    let rows = reader.query_rows(&program).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["id"], "claude-code:first");
    drop(reader);
    engine
        .writer
        .archive()
        .user(polylogue_model::user::UserRequest {
            id: "0199d8a0-0000-7000-8000-000000000991".into(),
            machine: "synthetic-machine".into(),
            at: polylogue_model::Timestamp::from_unix_ms(1000).unwrap(),
            authorship: polylogue_model::authorship::Authorship {
                author: polylogue_model::Author::Operator,
                via: polylogue_model::authorship::Channel::Cli,
            },
            write: polylogue_model::user::UserWrite::Assert {
                annotations: vec![polylogue_model::annotation::NewAnnotation {
                    kind: polylogue_model::annotation::AnnotationKind::Note,
                    key: None,
                    value: Some(serde_json::json!("native-record note")),
                    valid_until: None,
                    links: vec![polylogue_model::annotation::NewAnnotationLink {
                        role: polylogue_model::annotation::LinkRole::About,
                        reference: message_reference.clone(),
                    }],
                }],
            },
        })
        .unwrap();
    let mut before = Vec::new();
    engine
        .reads
        .reader()
        .unwrap()
        .visit_authored(&mut |request| {
            before.push(request.clone());
            Ok(())
        })
        .unwrap();
    polylogue_store::fixture::older_parse(&engine.archive, "claude-code").unwrap();
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    let reader = engine.reads.reader().unwrap();
    let mut after = Vec::new();
    reader
        .visit_authored(&mut |request| {
            after.push(request.clone());
            Ok(())
        })
        .unwrap();
    assert_eq!(
        before, after,
        "reparse changed an authored request or its message reference"
    );
    let rows = reader.query_rows(&program).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["id"], "claude-code:first");
    assert_eq!(
        reader
            .message_with_block_selection(id)
            .unwrap()
            .unwrap()
            .0
            .id
            .native()
            .as_str(),
        "first"
    );
}

#[test]
fn lost_parser_state_reads_again_keeping_message_sessions() {
    let home = ClaudeHome::new();
    home.append(
        "keyed.jsonl",
        &keyed_fragment("first", "response-a", "first"),
    );
    for key in ["b", "c", "d", "e", "f"] {
        home.append("keyed.jsonl", &keyed_fragment(key, key, key));
    }
    {
        let (mut engine, _lock) = crate::import::tests::engine(&home, 512);
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
        let index = rusqlite::Connection::open(engine.archive.index_db()).unwrap();
        index
            .execute_batch("UPDATE parse_state SET resumes=0; DELETE FROM parser_checkpoint")
            .unwrap();
    }
    home.append("keyed.jsonl", &keyed_fragment("late", "response-a", "last"));
    let (mut engine, _lock) = crate::import::tests::engine(&home, 512);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    let reader = engine.reads.reader().unwrap();
    let messages = reader
        .messages(
            &polylogue_model::SessionId::parse("claude-code:keyed").unwrap(),
            false,
        )
        .unwrap();
    assert_eq!(messages.len(), 6);
    assert_eq!(
        messages
            .iter()
            .find(|m| m.id.native().as_str() == "first")
            .unwrap()
            .text(),
        "first\n\nlast"
    );
}

/// docs/archive.md, Parses: equal content-named messages are numbered in
/// chain order, and an append numbers its messages after the committed ones.
#[test]
fn an_append_numbers_equal_content_named_messages_after_the_committed_ones() {
    let home = ClaudeHome::new();
    let unnamed = |text: &str| {
        format!(
            "{}\n",
            serde_json::json!({"type":"user","sessionId":"unnamed","timestamp":"2026-03-01T10:00:00Z",
                "message":{"role":"user","content":text}})
        )
    };
    home.append("unnamed.jsonl", &unnamed("same words"));
    {
        let (mut engine, _lock) = crate::import::tests::engine(&home, 4096);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
    }
    home.append(
        "unnamed.jsonl",
        &(unnamed("other words") + &unnamed("same words")),
    );
    let (mut engine, _lock) = crate::import::tests::engine(&home, 4096);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    let reader = engine.reads.reader().unwrap();
    let ids: Vec<String> = reader
        .messages(
            &polylogue_model::SessionId::parse("claude-code:unnamed").unwrap(),
            false,
        )
        .unwrap()
        .into_iter()
        .map(|m| m.id.native().as_str().to_owned())
        .collect();
    assert_eq!(ids.len(), 3);
    let (first, number) = ids[0].rsplit_once('-').unwrap();
    assert_eq!(number, "0");
    assert_eq!(ids[2], format!("{first}-1"));
    assert!(ids[1].ends_with("-0") && !ids[1].starts_with(first));
}

/// A file history snapshot appended after a later record of a resumed
/// session's response follows the latest message that session opened before
/// it, found from the chain's committed rows: the snapshot names no session
/// and is stated for the file's own.
#[test]
fn an_appended_sessionless_event_follows_the_resumed_sessions_response() {
    let home = ClaudeHome::new();
    home.append("own.jsonl", &claude_user("u1", "own", "start"));
    let resumed = |uuid: &str, key: &str, text: &str| {
        format!(
            "{}\n",
            serde_json::json!({"type":"assistant","uuid":uuid,"sessionId":"resumed","message":{"id":key,"role":"assistant","content":[{"type":"text","text":text}]}})
        )
    };
    home.append("own.jsonl", &resumed("r1", "response-r", "first"));
    home.append("own.jsonl", &resumed("q1", "response-q", "other"));
    home.append("own.jsonl", &resumed("r2", "response-r", "second"));
    {
        let (mut engine, _lock) = crate::import::tests::engine(&home, 4096);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
    }
    home.append(
        "own.jsonl",
        &format!(
            "{}\n",
            serde_json::json!({"type":"file-history-snapshot","messageId":"r2","snapshot":{}})
        ),
    );
    let (mut engine, _lock) = crate::import::tests::engine(&home, 4096);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    let reader = engine.reads.reader().unwrap();
    let placed = reader
        .query(
            "SELECT m.id FROM event e JOIN message m ON m.id=e.after_message_id WHERE e.kind='file_history'",
            &[],
        )
        .unwrap();
    assert_eq!(placed.len(), 1, "{placed:?}");
    assert_eq!(placed[0]["id"], "claude-code:q1");
}

/// Runs `engine` until idle with the capture of `keyed.jsonl` held before
/// its second range until a parse of the first has begun.
#[cfg(feature = "faults")]
fn parsed_between_two_commits(engine: &mut crate::Engine) -> crate::Report {
    use polylogue_store::fault::{self, Action};
    use std::time::{Duration, Instant};
    fault::clear();
    fault::arm("read.source_range", "keyed.jsonl", Action::Hold, 1, 1);
    fault::arm("parse", "keyed.jsonl", Action::Record, 0, u32::MAX);
    let pass = std::thread::scope(|scope| {
        let pass = scope.spawn(|| engine.run_until_idle().unwrap());
        assert!(
            fault::wait_held_within(Duration::from_secs(60)),
            "the append's second range was never read"
        );
        let deadline = Instant::now() + Duration::from_secs(60);
        while fault::recorded("parse").is_empty() {
            assert!(
                Instant::now() < deadline,
                "no parse began between the append's two commits"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        fault::release();
        pass.join().unwrap()
    });
    fault::clear();
    pass
}

#[cfg(not(feature = "faults"))]
fn parsed_between_two_commits(_: &mut crate::Engine) -> crate::Report {
    unreachable!("the forced case needs fault injection")
}

/// What a pending chain is to the workers. A document longer than a part
/// is a long file with a part that cannot be interrupted, also when the
/// walk found it; a shorter one is an ordinary chain or a walked one. A
/// parse that keeps what it made counts its whole stored length.
#[test]
fn a_document_longer_than_a_part_is_a_long_task_also_when_the_walk_found_it() {
    use crate::pool::{Found, Kind, Turn};
    use polylogue_model::chain::ChainState;
    let home = ClaudeHome::new();
    let (engine, _lock) = crate::import::tests::engine(&home, 64);
    let (results, _kept) = crossbeam_channel::unbounded();
    let task_of = |format: &str, walked: bool, stored: u64, state: ChainState<()>| {
        let pending = polylogue_store::read::PendingChain {
            input: format!("{format}:input"),
            current: true,
            format: format.into(),
            path: Some(
                if format == "antigravity" {
                    "/home/op/document.json"
                } else if format == "aider" {
                    "/home/op/.aider.llm.history"
                } else {
                    "/home/op/session.jsonl"
                }
                .into(),
            ),
            chain: 1,
            imported: false,
            stored,
            state,
            parse_from: 0,
            observed_at: Some(1),
            sidecar: None,
        };
        let found = if walked {
            Found::Listed(Turn {
                at: 0,
                early: false,
            })
        } else {
            Found::Committed(std::cmp::Reverse(Some(1)))
        };
        let task = super::Pending::of(pending, found, 64)
            .expect("a pending chain")
            .task(engine.writer(), results.clone());
        (task.kind, task.long, task.keeps, task.work.bytes())
    };
    let task =
        |walked: bool, stored: u64| task_of("antigravity", walked, stored, ChainState::Unparsed);
    assert_eq!(task(false, 1_000), (Kind::Long, true, false, 1_000));
    assert_eq!(task(true, 1_000), (Kind::Long, true, false, 1_000));
    assert_eq!(task(false, 10), (Kind::Other, false, false, 10));
    assert_eq!(task(true, 10), (Kind::Walk, false, false, 10));
    // A chain of records counts one part of it. Parsed under another
    // parser version it is parsed again: it keeps what it stages, is not
    // set aside, and counts whole.
    assert_eq!(
        task_of("claude-code", true, 1_000, ChainState::Unparsed),
        (Kind::Walk, false, false, 64)
    );
    let another = ChainState::Parsed {
        version: "another".into(),
        parsed_to: 1_000,
        seen_to: 1_000,
        resume: None,
        counts: Default::default(),
    };
    assert_eq!(
        task_of("claude-code", true, 1_000, another.clone()),
        (Kind::Walk, true, true, 1_000)
    );
    // An export's parse keeps its scan and is not set aside: it counts
    // whole, as a re-parse does, whether it is parsed first or again.
    assert_eq!(
        task_of("aider", true, 1_000, ChainState::Unparsed),
        (Kind::Export, true, true, 1_000)
    );
    assert_eq!(
        task_of("aider", true, 1_000, another),
        (Kind::Export, true, true, 1_000)
    );
}

/// docs/archive.md, Parses: an append read in several parts numbers its
/// equal content-named messages after the committed ones without gaps,
/// although its own earlier parts commit while it reads on.
#[test]
fn an_append_in_several_parts_numbers_equal_content_named_messages_without_gaps() {
    let home = ClaudeHome::new();
    let unnamed = |text: &str| {
        format!(
            "{}\n",
            serde_json::json!({"type":"user","sessionId":"unnamed","timestamp":"2026-03-01T10:00:00Z",
                "message":{"role":"user","content":text}})
        )
    };
    home.append("unnamed.jsonl", &unnamed("same words"));
    {
        let (mut engine, _lock) = crate::import::tests::engine(&home, 4096);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
    }
    let mut appended = String::new();
    for n in 0..8 {
        appended += &unnamed(&format!("other words {n} {}", "x".repeat(400)));
        appended += &unnamed("same words");
    }
    home.append("unnamed.jsonl", &appended);
    let (mut engine, _lock) = crate::import::tests::engine(&home, 512);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    let reader = engine.reads.reader().unwrap();
    let ids: Vec<String> = reader
        .messages(
            &polylogue_model::SessionId::parse("claude-code:unnamed").unwrap(),
            false,
        )
        .unwrap()
        .into_iter()
        .filter(|m| m.text() == "same words")
        .map(|m| m.id.native().as_str().to_owned())
        .collect();
    let (name, _) = ids[0].rsplit_once('-').unwrap();
    let expected: Vec<String> = (0..9).map(|n| format!("{name}-{n}")).collect();
    assert_eq!(ids, expected);
}

#[cfg(feature = "faults")]
#[test]
fn publication_evicted_names_yield_before_commit_and_resume_from_visible_rows() {
    for force in [false, true] {
        evicted_names(force);
    }
}

#[cfg(feature = "faults")]
fn evicted_names(force: bool) {
    use super::{ChainParse, End, Hand};
    use polylogue_store::fault::{self, Action};
    use polylogue_store::writer::PublicationOutcome;
    use std::time::Duration;

    let home = ClaudeHome::new();
    let prefix = claude_user("first", "evicted", "first");
    home.append("evicted.jsonl", &prefix);
    let (mut engine, _lock) =
        crate::import::tests::engine_with_workers(&home, prefix.len() as u64, 1);
    engine.capture_line(&home, "evicted", "second", 1);
    let input = engine.capture.locations[&home.file("evicted.jsonl")]
        .input_id
        .clone();
    let mut pending = engine.pending(&input).unwrap().unwrap();
    assert!(pending.go_on_from(&engine.reads).unwrap());
    let mut parse = ChainParse::new(pending, engine.writer.sender(), None);
    let mut context = engine.worker_context();
    if !force {
        // Exhaust the worker's allowance on the first completed row.
        context.name_bytes = 1;
    }
    let hand = Hand::new(engine.pool.shared(), 0);
    fault::arm("write.batch_commit", "", Action::Hold, 0, 1);
    let release = fault::ReleaseOnDrop;
    assert_eq!(parse.part(&context, &hand), force);
    if force {
        parse.set_aside(false);
    }
    assert_eq!(parse.kept_aside(), 0);
    assert!(!parse.part(&context, &hand));
    let mut result = parse.finish(None);
    assert!(fault::wait_held_within(Duration::from_secs(30)));
    result.answered();
    assert!(matches!(result.end, End::Yielded), "{:?}", result.end);
    assert_eq!(result.chain.checkpoint().parsed_to(), prefix.len() as u64);
    let receipt = result.chain.receipt().unwrap();
    assert!(receipt.outcome().is_none());
    assert_eq!(
        engine
            .reads
            .reader()
            .unwrap()
            .chain_state(&input, result.chain.chain)
            .unwrap()
            .parsed_to(),
        0
    );
    drop(release);
    assert!(engine.writer.flush_rows().unwrap().errors.is_empty());
    fault::clear();
    assert!(matches!(
        receipt.outcome(),
        Some(PublicationOutcome::Visible)
    ));
    let due = engine.pending(&input).unwrap().unwrap();
    assert_eq!(due.from, prefix.len() as u64);
    if force {
        let changed = engine
            .writer
            .again(polylogue_store::writer::Again::Origin("claude-code".into()))
            .unwrap();
        assert_eq!(changed, 1);
        assert!(
            !result
                .chain
                .checkpoint()
                .current(&engine.reads.reader().unwrap())
                .unwrap()
        );
        let fresh = engine.pending(&input).unwrap().unwrap();
        assert_eq!(fresh.from, 0);
        assert!(fresh.reparse);
    }
    engine
        .finish_catch_up(&mut crate::Report::default())
        .unwrap();
    assert_eq!(home.texts("evicted"), ["first", "second"]);
}

#[test]
fn publication_refused_callback_group_keeps_only_the_accepted_prefix() {
    use super::{ChainParse, End, Ended, Hand, ParsePart, Rows};
    use polylogue_model::chain::ChainState;

    let home = ClaudeHome::new();
    let first = claude_user("first", "group", "valid prefix");
    let prefix = first.len() as u64;
    home.append("group.jsonl", &first);
    let (mut engine, _lock) = crate::import::tests::engine_with_workers(&home, prefix, 1);
    engine.capture_line(&home, "group", "tail", 1);
    let input = engine.capture.locations[&home.file("group.jsonl")]
        .input_id
        .clone();
    let mut pending = engine.pending(&input).unwrap().unwrap();
    assert!(pending.go_on_from(&engine.reads).unwrap());
    let stored = pending.stored;
    let mut parse = ChainParse::new(pending, engine.writer.sender(), None);
    let hand = Hand::new(engine.pool.shared(), 0);
    assert!(parse.part(&engine.worker_context(), &hand));

    // The writer takes both callbacks together. The second one's counts
    // cannot describe its output, so neither callback may advance the cursor.
    let callback = |range| {
        let mut part = ParsePart::new(Default::default(), Default::default(), range, false);
        part.parse_version = parse.chain.version.clone();
        part
    };
    let mut bad = callback(prefix + 1..stored);
    bad.counts.records = 1;
    let rows = Rows {
        parts: vec![callback(prefix..prefix + 1), bad],
        ..Rows::default()
    };
    let Err(Ended(end)) =
        parse
            .write
            .as_mut()
            .unwrap()
            .hand(&mut parse.chain, rows, Default::default())
    else {
        panic!("inconsistent counts must refuse the group");
    };
    assert!(
        matches!(
            end,
            End::Content {
                recorded: false,
                ..
            }
        ),
        "{end:?}"
    );
    parse.ended = Some(end);
    let mut result = parse.finish(None);
    result.answered();
    assert!(
        matches!(result.end, End::Content { recorded: true, .. }),
        "{:?}",
        result.end
    );
    assert!(engine.writer.flush_rows().unwrap().errors.is_empty());
    let reader = engine.reads.reader().unwrap();
    let failed = reader
        .chain_state(&input, reader.latest_chain(&input).unwrap().unwrap().chain)
        .unwrap();
    assert!(matches!(failed, ChainState::Failed { .. }), "{failed:?}");
    assert_eq!((failed.parsed_to(), failed.seen_to()), (prefix, stored));
    assert_eq!(failed.counts().records(), 1);
    assert!(result.chain.checkpoint().current(&reader).unwrap());
    drop(reader);
    assert_eq!(home.texts("group"), ["valid prefix"]);
}

#[test]
fn marker_written_when_message_parsed_and_reparse_writes_nothing_new() {
    let home = ClaudeHome::new();
    home.append(
        "continuation.jsonl",
        &polylogue_testkit::claude_assistant(
            "reply",
            "continuation",
            "::finding: Reproduced the missing row.",
        ),
    );
    for rebuild in [false, true] {
        if rebuild {
            polylogue_testkit::delete_index(&home.root);
        }
        let (mut engine, _lock) = crate::import::tests::engine(&home, 4096);
        let report = engine.run_until_idle().unwrap();
        assert!(report.errors.is_empty(), "{report:?}");
        assert_eq!(home.count("SELECT count(*) AS n FROM authored.annotation WHERE via='markup' AND author='agent:claude-code:continuation' AND kind='finding' AND json_extract(value,'$')='Reproduced the missing row.'"),1);
        assert_eq!(home.count("SELECT count(*) AS n FROM authored.annotation_link WHERE role='origin' AND ref='message:claude-code:reply'"),1);
    }
}

#[test]
fn marker_heading_and_slot_write_page_structure() {
    let home = ClaudeHome::new();
    home.append("continuation.jsonl",&polylogue_testkit::claude_assistant("reply","continuation","::heading(page=plan, level=2): Evidence\n::slot(page=plan, section=Evidence): session:claude-code:continuation"));
    let (mut engine, _lock) = crate::import::tests::engine(&home, 4096);
    let report = engine.run_until_idle().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    assert_eq!(
        home.count(
            "SELECT count(*) AS n FROM authored.annotation WHERE kind='page' AND key='plan'"
        ),
        1
    );
    assert_eq!(
        home.count(
            "SELECT count(*) AS n FROM authored.annotation WHERE kind='slot' AND via='markup'"
        ),
        2
    );
}

#[test]
fn marker_on_page_pins_its_footnote() {
    let home = ClaudeHome::new();
    home.append(
        "continuation.jsonl",
        &claude_user("prompt", "continuation", "a missing row"),
    );
    home.append("continuation.jsonl",&polylogue_testkit::claude_assistant("reply","continuation","::finding(page=plan, section=Evidence): Reproduced.[^1]\n  [^1]: \"missing row\" <message:claude-code:prompt>"));
    let (mut engine, _lock) = crate::import::tests::engine(&home, 4096);
    let report = engine.run_until_idle().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    assert_eq!(home.count("SELECT count(*) AS n FROM authored.annotation_link WHERE role='cites' AND ref='span:message:claude-code:prompt#b=2-13'"),1);
}

#[test]
fn ordinary_double_colons_leave_no_marker_or_parse_failure() {
    let home = ClaudeHome::new();
    home.append(
        "continuation.jsonl",
        &polylogue_testkit::claude_assistant(
            "reply",
            "continuation",
            ":: Processing package changes...\n:::writing{id=1}\n::browser-complete{title=\"ok\"}\n::other(broken\n  ::note: kept",
        ),
    );
    let (mut engine, _lock) = crate::import::tests::engine(&home, 4096);
    let report = engine.run_until_idle().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    assert_eq!(home.read(|reader| reader.status()).unapplied_markers, 0);
    assert_eq!(
        home.count(
            "SELECT count(*) AS n FROM authored.annotation WHERE kind='note' AND via='markup'"
        ),
        1
    );
}

#[test]
fn an_invalid_marker_is_counted_without_losing_the_next_note() {
    let home = ClaudeHome::new();
    home.append(
        "continuation.jsonl",
        &polylogue_testkit::claude_assistant(
            "reply",
            "continuation",
            "::setting: forbidden\n::note: kept",
        ),
    );
    let (mut engine, _lock) = crate::import::tests::engine(&home, 4096);
    let report = engine.run_until_idle().unwrap();
    assert!(
        report
            .errors
            .iter()
            .any(|error| error.to_string().contains("unsupported marker setting")),
        "{report:?}"
    );
    assert_eq!(home.read(|reader| reader.status()).unapplied_markers, 1);
    assert_eq!(
        home.count(
            "SELECT count(*) AS n FROM authored.annotation WHERE kind='note' AND via='markup'"
        ),
        1
    );
}

#[test]
fn finding_marker_in_reply_becomes_an_answer_annotation() {
    let home = ClaudeHome::new();
    home.append(
        "continuation.jsonl",
        &claude_user(
            "prompt",
            "continuation",
            "::question: Can you reproduce it?",
        ),
    );
    let (mut engine, _lock) = crate::import::tests::engine(&home, 4096);
    let report = engine.run_until_idle().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    let questions = home.read(|reader| {
        reader.query(
            "SELECT id FROM authored.annotation WHERE kind='question' AND author='operator'",
            &[],
        )
    });
    let id = questions[0]["id"].as_str().unwrap();
    let question = format!("annotation:{id}@{id}");
    home.append(
        "continuation.jsonl",
        &polylogue_testkit::claude_assistant(
            "reply",
            "continuation",
            &format!("::finding(replies_to={question}): Reproduced."),
        ),
    );
    let report = engine.run_until_idle().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    let answers=home.read(|reader|reader.query("SELECT l.ref AS target FROM authored.annotation a JOIN authored.annotation_link l ON a.id=l.annotation WHERE a.kind='finding' AND l.role='replies_to'",&[]));
    assert_eq!(answers, vec![serde_json::json!({"target":question})]);
}

#[test]
fn marker_gone_leaves_results_without_erasing_its_history() {
    let home = ClaudeHome::new();
    let file = "continuation.jsonl";
    // The same provider message can be selected again with a changed body.
    for (text, expected) in [
        ("::note: Keep the trace", 1),
        ("No directive here", 0),
        ("::note: Keep the trace", 1),
    ] {
        std::fs::write(
            home.file(file),
            polylogue_testkit::claude_assistant("reply", "continuation", text),
        )
        .unwrap();
        let (mut engine, _lock) = crate::import::tests::engine(&home, 4096);
        let report = engine.run_until_idle().unwrap();
        assert!(report.errors.is_empty(), "{report:?}");
        assert_eq!(home.count("SELECT count(*) AS n FROM authored.annotation a JOIN authored.revision_standing s ON s.kind='annotation' AND s.id=a.id WHERE a.kind='note' AND s.state='current'"),expected);
        assert_eq!(
            home.count("SELECT count(*) AS n FROM authored.annotation WHERE kind='note'"),
            1
        );
    }
}

#[test]
fn two_instruction_paths_share_one_captured_input_and_keep_both_observations() {
    let home = ClaudeHome::new();
    let root = home.home.join(".codex");
    std::fs::create_dir_all(&root).unwrap();
    let target = root.join("AGENTS.override.md");
    let alias = root.join("AGENTS.md");
    std::fs::write(&target, "Check the build").unwrap();
    std::os::unix::fs::symlink("AGENTS.override.md", &alias).unwrap();
    for pass in 0..2 {
        let (mut engine, _lock) = crate::import::tests::engine(&home, 1024);
        let report = engine.run_until_idle().unwrap();
        assert!(report.errors.is_empty(), "{report:?}");
        if pass == 1 {
            assert_eq!(report.bytes_stored, 0);
        }
        let reader = engine.reads.reader().unwrap();
        let input = |path: &std::path::Path| {
            reader
                .known_watched_input_at(&engine.config.machine, path.as_os_str().as_encoded_bytes())
                .unwrap()
                .unwrap()
                .input_id
        };
        let id = input(&target);
        assert_eq!(input(&alias), id);
        let rows = reader
            .query(
                "SELECT d.id FROM document d JOIN input_key i ON i.pk=d.input_pk WHERE i.id=?1",
                &[polylogue_store::read::SqlValue::Text(id)],
            )
            .unwrap();
        assert_eq!(rows.len(), 1);
        let doc = reader
            .document(&polylogue_model::DocumentId::parse(rows[0]["id"].as_str().unwrap()).unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(doc.purpose, polylogue_model::DocumentPurpose::Instruction);
        assert_eq!(doc.authorship, polylogue_model::DocumentAuthorship::Unknown);
    }
}

#[test]
fn reparse_tool_context_replaces_only_projected_documents() {
    use polylogue_store::writer::Again;
    let home = ClaudeHome::new();
    let root = home.home.join(".codex");
    std::fs::create_dir_all(root.join("shell_snapshots")).unwrap();
    std::fs::write(root.join("AGENTS.md"), "Check the orchard.").unwrap();
    std::fs::write(root.join("shell_snapshots/example.sh"), "echo orchard").unwrap();
    let (mut engine, _lock) = crate::import::tests::engine(&home, 1024);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(
        engine
            .writer
            .again(Again::Origin("tool-context".into()))
            .unwrap(),
        1
    );
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(
        engine
            .writer
            .again(Again::OriginWaiting("tool-context".into()))
            .unwrap(),
        0
    );
    let rows = engine
        .reads
        .reader()
        .unwrap()
        .query("SELECT count(*) AS n FROM document", &[])
        .unwrap();
    assert_eq!(rows[0]["n"], 1);
}

/// A tool output file already stored is read where it is: its parse is new,
/// its input and its bytes are the ones the archive has.
#[test]
fn a_stored_side_file_is_read_again_under_its_parser_not_stored_twice() {
    use polylogue_store::writer::Again;
    let home = ClaudeHome::new();
    let log = home.home.join(".grok/sessions/%2Fw/s1/terminal/call_1.log");
    std::fs::create_dir_all(log.parent().unwrap()).unwrap();
    std::fs::write(&log, "every line\n").unwrap();
    let (mut engine, _lock) = crate::import::tests::engine(&home, 1024);
    let state = |engine: &mut crate::Engine| {
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
        engine
            .reads
            .reader()
            .unwrap()
            .query(
                "SELECT (SELECT count(*) FROM inputs.input) AS inputs,
                    (SELECT count(*) FROM inputs.revision) AS revisions,
                    (SELECT count(*) FROM event WHERE kind='tool_output_file') AS events",
                &[],
            )
            .unwrap()
            .remove(0)
    };
    let first = state(&mut engine);
    assert_eq!(first["events"], 1);
    assert_eq!(
        engine
            .writer
            .again(Again::Origin("tool-context".into()))
            .unwrap(),
        1
    );
    assert_eq!(state(&mut engine), first);
}

/// The documents of the archive: title, text, directory, session, in the
/// order their inputs were stored.
fn native_documents(engine: &crate::Engine) -> Vec<(String, String, String, serde_json::Value)> {
    let reader = engine.reads.reader().unwrap();
    let mut documents: Vec<_> = reader
        .query("SELECT id FROM document", &[])
        .unwrap()
        .iter()
        .map(|row| {
            let id = polylogue_model::DocumentId::parse(row["id"].as_str().unwrap()).unwrap();
            let document = reader.document(&id).unwrap().unwrap();
            (
                document.metadata["directory"].as_str().unwrap().to_owned(),
                document.metadata["chain"].as_i64().unwrap(),
                document.title.unwrap(),
                document.blocks[0].text().unwrap().to_owned(),
                document.metadata["session"].clone(),
            )
        })
        .collect();
    documents.sort_by(|a, b| (&a.0, &a.2, a.1).cmp(&(&b.0, &b.2, b.1)));
    documents
        .into_iter()
        .map(|(directory, _, title, text, session)| (title, text, directory, session))
        .collect()
}

/// Global, repository and nested instructions are documents of their own
/// directory. A rewrite is a further version; a second name for one file is
/// no second document.
#[test]
fn instruction_files_are_documents_of_the_directory_they_apply_to() {
    let home = ClaudeHome::new();
    let root = home.home.join(".codex");
    let repository = home.dir.path().join("work/orchard");
    let nested = repository.join("press");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&nested).unwrap();
    std::fs::write(root.join("AGENTS.override.md"), "For every project").unwrap();
    std::os::unix::fs::symlink("AGENTS.override.md", root.join("AGENTS.md")).unwrap();
    std::fs::write(repository.join("AGENTS.md"), "For the orchard").unwrap();
    std::fs::write(nested.join("AGENTS.md"), "For the press").unwrap();
    let local =
        std::collections::BTreeSet::from([repository.join("AGENTS.md"), nested.join("AGENTS.md")]);
    let (mut engine, _lock) = crate::import::tests::engine(&home, 1024);
    let read = |engine: &mut crate::Engine| {
        engine.capture.instructions(local.clone());
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
        native_documents(engine)
            .into_iter()
            .map(|(_, text, directory, _)| (directory, text))
            .collect::<Vec<_>>()
    };
    let at = |directory: &std::path::Path, text: &str| {
        (directory.to_str().unwrap().to_owned(), text.to_owned())
    };
    let global = at(&root, "For every project");
    let press = at(&nested, "For the press");
    assert_eq!(
        read(&mut engine),
        [
            global.clone(),
            at(&repository, "For the orchard"),
            press.clone()
        ]
    );
    std::fs::write(repository.join("AGENTS.md"), "Prune in winter").unwrap();
    assert_eq!(
        read(&mut engine),
        [
            global,
            at(&repository, "For the orchard"),
            at(&repository, "Prune in winter"),
            press
        ]
    );
}

/// What an agent wrote for its conversation, rewritten: both versions stay,
/// under one input and one conversation.
#[test]
fn a_rewritten_artifact_keeps_both_versions_of_its_conversation() {
    let home = ClaudeHome::new();
    let task = home
        .home
        .join(".gemini/antigravity-cli/brain/orchard/task.md");
    std::fs::create_dir_all(task.parent().unwrap()).unwrap();
    let (mut engine, _lock) = crate::import::tests::engine(&home, 1024);
    for text in ["- [ ] prune", "- [x] prune"] {
        std::fs::write(&task, text).unwrap();
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
    }
    let documents = native_documents(&engine);
    let texts: Vec<_> = documents.iter().map(|d| d.1.as_str()).collect();
    assert_eq!(texts, ["- [ ] prune", "- [x] prune"]);
    for (title, _, _, session) in &documents {
        assert_eq!(title, "task.md");
        assert_eq!(session, "antigravity:orchard");
    }
    let inputs = engine
        .reads
        .reader()
        .unwrap()
        .query("SELECT count(DISTINCT input_pk) AS n FROM document", &[])
        .unwrap();
    assert_eq!(inputs[0]["n"], 1);
}

/// In the example archive every stored file is read or is of a kind
/// docs/capture.md keeps as bytes: none waits for a reader.
#[test]
fn status_counts_no_file_without_a_reader_in_the_example_archive() {
    use polylogue_store::read::FileState;
    use polylogue_testkit::{Morrow, MorrowSet};
    let morrow = Morrow::build(MorrowSet::Main);
    let pool = morrow.reads();
    let files = pool
        .reader()
        .unwrap()
        .file_counts(&crate::parser_contracts())
        .unwrap();
    assert!(files.total(FileState::Read) > 0);
    assert_eq!(files.total(FileState::NoReader), 0, "{files:?}");
    assert_eq!(files.total(FileState::UnknownOrigin), 0, "{files:?}");
}

/// Three parses of one input: the first still contributes a distinct
/// message and the middle one is covered in full. A kept file has no
/// parse. Check coverage and counts on the same snapshot, including after
/// the index has been rebuilt from these originals.
#[test]
fn complete_coverage_counts_shown_rows_once_across_rewrites_and_a_kept_file() {
    use polylogue_store::read::FileState;
    let home = ClaudeHome::new();
    let shared = claude_user("same", "history", "shared");
    let path = home.file("history.jsonl");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let side = home.home.join(".codex/shell_snapshots");
    std::fs::create_dir_all(&side).unwrap();
    std::fs::write(side.join("snapshot.sh"), b"kept without a parser\n").unwrap();
    let check = |engine: &crate::Engine| {
        polylogue_store::fixture::assert_figures(engine.archive.paths());
        let reader = engine.reads.reader().unwrap();
        let status = reader.status().unwrap();
        let files = reader.file_counts(&crate::parser_contracts()).unwrap();
        assert_eq!(files.total(FileState::Read), 3, "{files:?}");
        assert_eq!(files.total(FileState::Side), 1, "{files:?}");
        assert!(
            reader
                .status_missing(&files, Some(status.summaries_pending))
                .unwrap()
                .is_empty()
        );
        let shown = reader
            .messages(
                &polylogue_model::SessionId::parse("claude-code:history").unwrap(),
                false,
            )
            .unwrap();
        let mut texts: Vec<_> = shown
            .iter()
            .map(|message| message.blocks[0].text().unwrap())
            .collect();
        texts.sort();
        assert_eq!(texts, ["latest", "older only", "shared"]);
        let totals = status.totals.unwrap();
        assert_eq!(
            (status.sessions, totals.messages, totals.tool_calls),
            (1, shown.len() as u64, 0)
        );
        let summaries = reader
            .query(
                "SELECT message_count,human_prompt_count,tool_call_count,error_count FROM session",
                &[],
            )
            .unwrap();
        assert_eq!(
            summaries,
            [
                serde_json::json!({"message_count":3,"human_prompt_count":3,"tool_call_count":0,"error_count":0})
            ]
        );
    };
    {
        let (mut engine, _lock) = crate::import::tests::engine(&home, 1024);
        for bytes in [
            claude_user("older", "history", "older only") + &shared,
            shared.clone(),
            claude_user("latest", "history", "latest") + &shared,
        ] {
            std::fs::write(&path, bytes).unwrap();
            let pass = engine.run_until_idle().unwrap();
            assert!(pass.errors.is_empty(), "{pass:?}");
        }
        check(&engine);
    }
    polylogue_testkit::delete_index(&home.root);
    let (mut engine, _lock) = crate::import::tests::engine(&home, 1024);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    check(&engine);
}
