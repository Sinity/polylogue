use super::*;
use polylogue_model::{Document, DocumentId, DocumentPurpose, DocumentRow};
use serde_json::json;

const EXPORT_RECORD: [u8; 100] = [b'e'; 100];

fn fixture(changed: bool) -> Vec<Batch> {
    let message = |id, text| text_message(id, "main", Role::Assistant, text, Some("end_turn"));
    let mut main = batch(
        "a-main-file",
        Route::Live,
        0,
        vec![
            row(10, message("shared", "the main session's reading")),
            row(
                if changed { 80 } else { 20 },
                message("moved", "same text, later record"),
            ),
            row(
                30,
                message(
                    if changed { "renamed" } else { "before-name" },
                    "renamed message",
                ),
            ),
        ],
        &["main"],
    );
    if !changed {
        main.parse[0]
            .output
            .messages
            .push(row(40, message("dropped", "removed by the new parser")));
    }
    let mut child = batch(
        "child-file",
        Route::Live,
        0,
        vec![row(
            1,
            text_message(
                "shared",
                "child",
                Role::Assistant,
                "copied into the subagent",
                Some("end_turn"),
            ),
        )],
        &["child"],
    );
    child.parse[0].output.sessions[0].kind = SessionKind::Subagent;
    let browser_message = || {
        let mut m = message("browser-shared", "page reading");
        m.id = MessageId::parse("chatgpt:shared").unwrap();
        m.session = SessionId::parse("chatgpt:conversation").unwrap();
        m
    };
    let mut browser = batch(
        "browser",
        Route::Capture,
        0,
        vec![row(9, browser_message())],
        &[],
    );
    browser.input.format = "browser-capture".into();
    browser.parse[0].output.sessions.push(Session::new(
        SessionId::parse("chatgpt:conversation").unwrap(),
        SessionKind::Main,
    ));
    let mut export = browser.clone();
    export.input.id = polylogue_model::BlobHash::of(&EXPORT_RECORD).to_string();
    export.input.route = polylogue_model::Route::Export;
    export.input.format = "chatgpt".into();
    export.observation.as_mut().unwrap().path = "/p/export".into();
    export.parse[0].output.messages[0].offset = 50;
    export.parse[0].output.messages[0].message.blocks = vec![Block::Text {
        text: "export reading".into(),
    }];
    for (b, limit) in [
        (&mut main, if changed { 90 } else { 100 }),
        (&mut child, 100),
    ] {
        b.parse[0].output.events.push(Event {
            at_quality: polylogue_model::TimeQuality::Intrinsic,
            at_precision: Some(polylogue_model::Precision::Instant),
            at_until: None,
            session: Some(sid("main")),
            kind: "quota_report".into(),
            at: Timestamp::from_unix_ms(1000),
            after: None,
            range: Some((1, 2)),
            data: json!({"report_id":"quota-shared","limit":limit}),
        });
        b.parse[0].output.links.push(Link {
            parent: sid("main"),
            child: sid("child"),
            kind: LinkKind::Spawn,
            copies_prefix: false,
            reason: None,
            branch_point: None,
            call_id: None,
            evidence: b.input.id.clone(),
        });
    }
    if !changed {
        main.parse[0].output.events.push(Event {
            at_quality: polylogue_model::TimeQuality::Intrinsic,
            at_precision: Some(polylogue_model::Precision::Instant),
            at_until: None,
            session: Some(sid("main")),
            kind: "hook_notification".into(),
            at: Timestamp::from_unix_ms(2000),
            after: None,
            range: Some((50, 60)),
            data: json!({"notification_type":"permission_prompt"}),
        });
    }
    main.parse[0].output.links[0].branch_point =
        Some(MessageId::parse("claude-code:shared").unwrap());
    child.parse[0].output.links[0].call_id = Some("spawn-call".into());
    let mut doc = Document::new(
        DocumentId::parse("claude-ai:instructions").unwrap(),
        DocumentPurpose::Instruction,
    );
    doc.blocks = vec![Block::Text {
        text: if changed {
            "new document"
        } else {
            "old document"
        }
        .into(),
    }];
    doc.source_time = Timestamp::from_unix_ms(if changed { 2000 } else { 1000 });
    doc.source_time_quality = polylogue_model::TimeQuality::Intrinsic;
    doc.source_time_precision = Some(polylogue_model::Precision::Instant);
    main.parse[0].output.documents.push(DocumentRow {
        offset: 60,
        end: 70,
        document: doc.clone(),
    });
    doc.blocks = vec![Block::Text {
        text: "other input's document".into(),
    }];
    doc.source_time = Timestamp::from_unix_ms(1500);
    child.parse[0].output.documents.push(DocumentRow {
        offset: 61,
        end: 71,
        document: doc,
    });
    for b in [&mut main, &mut child, &mut browser, &mut export] {
        b.parse[0].parse_version = if changed {
            "synthetic=2"
        } else {
            "synthetic=1"
        }
        .into();
        b.parse[0].counts = counts(b.parse[0].output.messages.len() as u64);
    }
    vec![main, child, browser, export]
}

fn write(w: &TestArchive, batches: impl IntoIterator<Item = Batch>) {
    for mut b in batches {
        for step in &mut b.parse {
            step.prepare();
        }
        let bytes = (!matches!(b.change, Change::Reparse { .. })).then_some(
            if b.input.route.is_imported() {
                EXPORT_RECORD.as_slice()
            } else {
                SOURCE_RECORD.as_slice()
            },
        );
        w.store_reading(b, bytes).unwrap();
    }
    let report = w.writer.flush().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    w.writer.derive().unwrap();
}

#[test]
fn chain_selection_keeps_changed_readings_and_incomplete_stored_bytes() {
    use polylogue_model::chain::Due;
    let w = test_archive();
    write(
        &w,
        [
            "current",
            "waiting",
            "partial",
            "unparsed",
            "changed",
            "unrelated",
        ]
        .into_iter()
        .map(|input| {
            let mut b = batch(input, Route::Live, 0, vec![], &[]);
            b.parse[0].parse_version = "synthetic=1".into();
            if input == "unrelated" {
                b.input.format = "other".into();
            }
            b
        }),
    );
    let index = crate::archive::open_write(&w.archive.index_db(), 1).unwrap();
    index
        .execute_batch(
            "UPDATE parse_state SET parsed_to=40,waiting=60
            WHERE input_pk=(SELECT pk FROM input_ref WHERE id='waiting');
         UPDATE parse_state SET parsed_to=40,waiting=0
            WHERE input_pk=(SELECT pk FROM input_ref WHERE id='partial');
         UPDATE parse_state SET parser_version='older'
            WHERE input_pk=(SELECT pk FROM input_ref WHERE id='changed');
         DELETE FROM parse_state WHERE input_pk=(SELECT pk FROM input_ref WHERE id='unparsed');",
        )
        .unwrap();
    drop(index);
    let pool = ReadPool::open(&w.archive).unwrap();
    let selected = |version: Option<&str>| {
        let versions = version
            .map(|v| vec![("claude-code".into(), v.into())])
            .unwrap_or_default();
        let mut chains: Vec<_> = pool
            .reader()
            .unwrap()
            .chains_behind_index(&versions, crate::RevisionChains::All, None)
            .unwrap()
            .into_iter()
            .map(|c| (c.input, c.due))
            .collect();
        chains.sort_by(|a, b| a.0.cmp(&b.0));
        chains
    };
    assert_eq!(
        selected(Some("synthetic=1")),
        [
            ("changed".into(), Due::Whole),
            ("partial".into(), Due::Whole),
            ("unparsed".into(), Due::Whole)
        ]
    );
    // An origin with no parser is never due.
    assert_eq!(selected(None), []);
    assert_eq!(
        selected(Some("synthetic=2")),
        ["changed", "current", "partial", "unparsed", "waiting"]
            .map(|input| (input.into(), Due::Whole))
    );
}

fn natural_rows(w: &TestArchive) -> Json {
    let pool = ReadPool::open(&w.archive).unwrap();
    let r = pool.reader().unwrap();
    let mut result = serde_json::Map::new();
    result.insert(
        "live".into(),
        json!(
            r.query(
                "SELECT id,live_facts,live_last_at FROM session ORDER BY id",
                &[]
            )
            .unwrap()
        ),
    );
    for id in [
        "claude-code:main",
        "claude-code:child",
        "chatgpt:conversation",
    ] {
        let id = SessionId::parse(id).unwrap();
        result.insert(
            id.to_string(),
            json!({"session":r.session(&id).unwrap(),"messages":r.messages(&id,false).unwrap()}),
        );
    }
    for (name, sql) in [
        (
            "sources",
            "SELECT m.id,i.id AS input,s.chain,s.source_start,s.source_start+s.source_length AS source_end,(s.input_pk=m.input_pk AND s.chain=m.source_chain) AS shown,hex(s.hash) AS version FROM message_parse s JOIN message m ON m.id=s.message_id JOIN input_ref i ON i.pk=s.input_pk ORDER BY m.id,i.id,s.chain",
        ),
        (
            "order",
            "SELECT m.id,m.session_order FROM message m ORDER BY m.id",
        ),
        (
            "events",
            "SELECT e.id,s.id AS session,e.kind,e.at,i.id AS input,e.source_chain,e.source_start,e.source_end,(SELECT pl_text_at(g.body,e.content_start+e.content_length,e.data_length) FROM content_group g WHERE g.id=e.content_group) AS data FROM event e LEFT JOIN session s ON s.pk=e.session_pk JOIN input_ref i ON i.pk=e.input_pk ORDER BY e.id",
        ),
        (
            "links",
            "SELECT parent_id,child_id,kind,reason,branch_point,spawning_call,evidence,i.id AS input,source_chain FROM session_link l JOIN input_ref i ON i.pk=l.input_pk ORDER BY parent_id,child_id,kind,reason,branch_point,spawning_call,evidence,input,source_chain",
        ),
        (
            "event_sources",
            "SELECT s.event_id AS id,i.id AS input,s.chain,hex(s.hash) AS hash FROM event_parse s JOIN input_ref i ON i.pk=s.input_pk ORDER BY s.event_id,i.id,s.chain",
        ),
        (
            "link_sources",
            "SELECT s.parent_id,s.child_id,i.id AS input,s.chain,hex(s.hash) AS hash FROM link_parse s JOIN input_ref i ON i.pk=s.input_pk ORDER BY s.parent_id,s.child_id,i.id,s.chain",
        ),
        (
            "documents",
            "SELECT d.id,i.id AS input,source_chain,source_start,source_end,hex(d.version_hash) AS version FROM document d JOIN input_ref i ON i.pk=d.input_pk ORDER BY d.id",
        ),
        (
            "parse",
            "SELECT i.id,p.chain,p.parser_version AS parse_version,p.used+p.skipped+p.unreadable AS records,p.parsed_to AS parsed_upto,CASE WHEN p.state='failed' AND p.failure_kind='refused' THEN 'refused' WHEN p.state='failed' THEN 'failed' WHEN p.waiting>0 THEN 'waiting' ELSE 'done' END AS status FROM parse_state p JOIN input_ref i ON i.pk=p.input_pk ORDER BY i.id,p.chain",
        ),
    ] {
        result.insert(name.into(), json!(r.query(sql, &[]).unwrap()));
    }
    Json::Object(result)
}

#[test]
fn replacing_each_chain_equals_a_fresh_build_and_plan_order_does_not_matter() {
    let reparsed = test_archive();
    write(&reparsed, fixture(false));
    for mut b in fixture(true) {
        let mut reading = Replacement::new().unwrap();
        reading.push(&mut b.parse[0]).unwrap();
        reparsed
            .writer
            .replace_chain(b.input, 1, b.length, reading)
            .unwrap();
    }
    reparsed.writer.derive().unwrap();
    let fresh = test_archive();
    write(&fresh, fixture(true));
    let reverse = test_archive();
    write(&reverse, fixture(true).into_iter().rev());
    assert_eq!(natural_rows(&reparsed), natural_rows(&fresh));
    assert_eq!(natural_rows(&fresh), natural_rows(&reverse));
    let pool = ReadPool::open(&reparsed.archive).unwrap();
    let r = pool.reader().unwrap();
    assert!(r.query("PRAGMA foreign_key_check", &[]).unwrap().is_empty());
    assert_eq!(r.query("SELECT count(*) AS n FROM message WHERE id IN ('claude-code:dropped','claude-code:before-name')",&[]).unwrap()[0]["n"],0);
    assert_eq!(
        r.query(
            &format!(
                "SELECT count(*) AS n FROM ({})",
                crate::search::matching_texts(crate::search::SnippetIndex::Prose, "'removed'")
            ),
            &[]
        )
        .unwrap()[0]["n"],
        0
    );
}

#[test]
fn retracting_the_winner_restores_complete_structured_payloads() {
    let w = test_archive();
    let original = super::hash_order::structured_message(false);
    let mut winner = original.clone();
    winner.blocks = vec![Block::Text {
        text: "shown first".into(),
    }];
    write(
        &w,
        [
            batch("a", Route::Live, 0, vec![row(1, winner)], &["hash-order"]),
            batch(
                &polylogue_model::BlobHash::of(&EXPORT_RECORD).to_string(),
                Route::Export,
                0,
                vec![row(3, original.clone())],
                &["hash-order"],
            ),
        ],
    );
    let mut reading = Replacement::new().unwrap();
    reading
        .push(&mut ParsePart::new(
            Output::default(),
            RecordCounts::default(),
            0..100,
            true,
        ))
        .unwrap();
    w.writer
        .replace_chain(
            InputKey {
                id: "a".into(),
                format: "claude-code".into(),
                route: polylogue_model::Route::Live,
            },
            1,
            100,
            reading,
        )
        .unwrap();
    w.writer.derive().unwrap();
    let pool = ReadPool::open(&w.archive).unwrap();
    let r = pool.reader().unwrap();
    assert_eq!(r.messages(&sid("hash-order"), false).unwrap(), [original]);
}

#[test]
fn newest_chain_is_selected_before_comparing_inputs() {
    let mut expected = None;
    for order in [
        [0, 1, 2],
        [2, 1, 0],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [0, 2, 1],
    ] {
        let w = test_archive();
        let batches = [
            batch(
                "a",
                Route::Live,
                0,
                vec![row(
                    1,
                    text_message(
                        "same",
                        "s",
                        Role::Assistant,
                        "old complete",
                        Some("end_turn"),
                    ),
                )],
                &["s"],
            ),
            batch(
                "b",
                Route::Live,
                0,
                vec![row(
                    1,
                    text_message(
                        "same",
                        "s",
                        Role::Assistant,
                        "other complete",
                        Some("end_turn"),
                    ),
                )],
                &["s"],
            ),
            {
                let mut b = batch(
                    "a",
                    Route::Live,
                    0,
                    vec![row(
                        1,
                        text_message("same", "s", Role::Assistant, "new open", None),
                    )],
                    &["s"],
                );
                b.change = Change::Rewritten;
                b
            },
        ];
        // Chain numbers are archive facts, independent of parse-plan order.
        for b in &batches {
            let mut bytes = b.clone();
            bytes.parse.clear();
            w.store_reading(bytes, Some(&SOURCE_RECORD)).unwrap();
        }
        assert!(w.writer.flush().unwrap().errors.is_empty());
        for i in order {
            let mut b = batches[i].clone();
            b.change = Change::Reparse {
                chain: if i == 2 { 2 } else { 1 },
            };
            w.store_reading(b, None).unwrap();
        }
        assert!(w.writer.flush().unwrap().errors.is_empty());
        let got = texts(&w, "s");
        assert_eq!(got, ["other complete"]);
        if let Some(e) = &expected {
            assert_eq!(&got, e);
        } else {
            expected = Some(got);
        }
    }
}

#[test]
fn a_later_reading_failure_rolls_back_retraction_and_prior_steps() {
    let w = test_archive();
    write(&w, fixture(false));
    let before = natural_rows(&w);
    let mut b = fixture(true).remove(0);
    let mut reading = Replacement::new().unwrap();
    let mut later = b.parse[0].clone();
    reading.push(&mut b.parse[0]).unwrap();
    later.output.events.push(Event {
        at_quality: polylogue_model::TimeQuality::Unknown,
        at_precision: None,
        at_until: None,
        session: None,
        kind: "unbound".into(),
        at: None,
        after: None,
        range: None,
        data: Json::Null,
    });

    reading.push(&mut later).unwrap();
    assert!(
        w.writer
            .replace_chain(b.input, 1, b.length, reading)
            .is_err()
    );
    assert_eq!(natural_rows(&w), before);
}

#[test]
fn a_chain_reading_preserves_deep_structured_values() {
    let w = test_archive();
    write(
        &w,
        [batch(
            "a",
            Route::Live,
            0,
            vec![row(
                1,
                text_message("deep", "s", Role::User, "before", None),
            )],
            &["s"],
        )],
    );
    let nested = (0..200).fold(json!("leaf"), |value, _| json!({"nested":value}));
    let mut message = text_message("deep", "s", Role::User, "", None);
    message.blocks = vec![Block::Other {
        type_name: "nested".into(),
        data: nested,
    }];
    let mut b = batch("a", Route::Live, 0, vec![row(1, message.clone())], &["s"]);
    let mut reading = Replacement::new().unwrap();
    reading.push(&mut b.parse[0]).unwrap();
    w.writer
        .replace_chain(b.input, 1, b.length, reading)
        .unwrap();
    let reads = ReadPool::open(&w.archive).unwrap();
    assert_eq!(
        reads.reader().unwrap().messages(&sid("s"), false).unwrap(),
        [message]
    );
}

#[test]
fn a_later_complete_conversation_updates_its_shown_message_body() {
    let w = test_archive();
    write(
        &w,
        [batch(
            "a",
            Route::Live,
            0,
            vec![row(
                1,
                text_message(
                    "same",
                    "s",
                    Role::Assistant,
                    "first reading",
                    Some("end_turn"),
                ),
            )],
            &["s"],
        )],
    );
    let mut appended = batch(
        "a",
        Route::Live,
        100,
        vec![row(
            120,
            text_message(
                "same",
                "s",
                Role::Assistant,
                "later reading",
                Some("end_turn"),
            ),
        )],
        &["s"],
    );
    appended.parse[0].repeats_whole_conversations = true;
    write(&w, [appended]);
    assert_eq!(texts(&w, "s"), ["later reading"]);
}

#[test]
fn hook_event_times_produce_the_same_live_state_in_both_input_orders() {
    let make = |input, kind: &str, at, data| {
        let mut b = batch(input, Route::Live, 0, Vec::new(), &["s"]);
        b.parse[0].output.events.push(Event {
            at_quality: polylogue_model::TimeQuality::Intrinsic,
            at_precision: Some(polylogue_model::Precision::Instant),
            at_until: None,
            session: Some(sid("s")),
            kind: kind.into(),
            at: Timestamp::from_unix_ms(at),
            after: None,
            range: Some((1, 2)),
            data,
        });
        b
    };
    for end_at in [1000, 2000] {
        let batches = [
            make("a", "hook_permission_request", 1000, json!({})),
            make("b", "hook_stop", end_at, json!({})),
            make(
                "c",
                "hook_notification",
                3000,
                json!({"notification_type":"other"}),
            ),
        ];
        let first = test_archive();
        write(&first, batches.clone());
        let reverse = test_archive();
        write(&reverse, batches.into_iter().rev());
        assert_eq!(natural_rows(&first), natural_rows(&reverse));
    }
}

#[test]
fn a_session_stated_later_in_a_reading_is_not_removed_mid_transaction() {
    let w = test_archive();
    let original = batch(
        "a",
        Route::Live,
        0,
        vec![row(1, text_message("same", "s", Role::User, "kept", None))],
        &["s"],
    );
    write(
        &w,
        [
            original.clone(),
            batch("b", Route::Live, 0, Vec::new(), &["other"]),
        ],
    );
    let pool = ReadPool::open(&w.archive).unwrap();
    let before = pool
        .reader()
        .unwrap()
        .query("SELECT pk FROM session WHERE id='claude-code:s'", &[])
        .unwrap();
    let mut reading = Replacement::new().unwrap();
    let mut prefix = ParsePart::new(Output::default(), RecordCounts::default(), 0..0, false);
    prefix.parse_version = original.parse[0].parse_version.clone();
    reading.push(&mut prefix).unwrap();
    let mut replacement = original;
    reading.push(&mut replacement.parse[0]).unwrap();
    w.writer
        .replace_chain(replacement.input, 1, replacement.length, reading)
        .unwrap();
    w.writer.derive().unwrap();
    assert_eq!(
        pool.reader()
            .unwrap()
            .query("SELECT pk FROM session WHERE id='claude-code:s'", &[])
            .unwrap(),
        before
    );
    assert_eq!(texts(&w, "s"), ["kept"]);
}

#[test]
fn changing_a_shared_event_marks_the_old_and_restored_sessions() {
    let w = test_archive();
    let make = |input, session, rank, limit| {
        let mut b = batch(input, rank, 0, Vec::new(), &[session]);
        b.parse[0].output.events.push(Event {
            at_quality: polylogue_model::TimeQuality::Intrinsic,
            at_precision: Some(polylogue_model::Precision::Instant),
            at_until: None,
            session: Some(sid(session)),
            kind: "quota_report".into(),
            at: Timestamp::from_unix_ms(1000),
            after: None,
            range: Some((1, 2)),
            data: json!({"report_id":"shared","limit":limit}),
        });
        b
    };
    let pool = ReadPool::open(&w.archive).unwrap();
    let changed = || {
        pool.reader()
            .unwrap()
            .query("SELECT changed FROM session WHERE id='claude-code:b'", &[])
            .unwrap()[0]["changed"]
            .as_i64()
            .unwrap()
    };
    write(&w, [make("b", "b", Route::Capture, 100)]);
    let before = changed();
    let winner = make("a", "a", Route::Live, 90);
    write(&w, [winner.clone()]);
    let moved = changed();
    assert!(moved > before);
    let mut reading = Replacement::new().unwrap();
    reading
        .push(&mut ParsePart::new(
            Output::default(),
            RecordCounts::default(),
            0..100,
            true,
        ))
        .unwrap();
    w.writer
        .replace_chain(winner.input, 1, winner.length, reading)
        .unwrap();
    w.writer.derive().unwrap();
    assert!(changed() > moved);
    assert_eq!(
        pool.reader()
            .unwrap()
            .query(
                "SELECT s.id FROM event e JOIN session s ON s.pk=e.session_pk",
                &[]
            )
            .unwrap(),
        [json!({"id":"claude-code:b"})]
    );
}

#[test]
fn missing_source_kinds_do_not_depend_on_an_earlier_derive() {
    let mut facts = batch("kind-facts", Route::Live, 0, vec![], &["copy"]);
    facts.parse[0].output.sessions[0].kind = SessionKind::Subagent;
    let copy = batch(
        "copy",
        Route::Live,
        0,
        vec![row(
            1,
            text_message(
                "shared",
                "copy",
                Role::Assistant,
                "unclassified reading",
                Some("end_turn"),
            ),
        )],
        &[],
    );
    let main = batch(
        "main",
        Route::Capture,
        0,
        vec![row(
            1,
            text_message(
                "shared",
                "main",
                Role::Assistant,
                "declared main reading",
                Some("end_turn"),
            ),
        )],
        &["main"],
    );
    let fresh = test_archive();
    write(&fresh, [copy.clone(), facts.clone(), main.clone()]);
    let separate_passes = test_archive();
    write(&separate_passes, [facts]);
    write(&separate_passes, [copy, main]);
    assert_eq!(natural_rows(&separate_passes), natural_rows(&fresh));
}

#[test]
fn repeated_kind_facts_use_the_same_first_kind_in_whole_and_appended_steps() {
    let mut facts = batch("copy", Route::Live, 0, vec![], &["copy"]);
    facts.parse[0].output.sessions[0].kind = SessionKind::Subagent;
    let mut whole = facts.clone();
    whole.length = 200;
    whole.parse[0].parsed_upto = 200;
    whole.parse[0].counts = counts(1);
    whole.parse[0].output.messages.push(row(
        101,
        text_message(
            "shared",
            "copy",
            Role::Assistant,
            "copied reading",
            Some("end_turn"),
        ),
    ));
    let appended = batch(
        "copy",
        Route::Live,
        100,
        whole.parse[0].output.messages.clone(),
        &["copy"],
    );
    let main = batch(
        "main",
        Route::Capture,
        0,
        vec![row(
            1,
            text_message(
                "shared",
                "main",
                Role::Assistant,
                "originating reading",
                Some("end_turn"),
            ),
        )],
        &["main"],
    );
    let fresh = test_archive();
    let whole = fresh.commit_source(whole, &[b'r'; 200]).unwrap();
    write(&fresh, [whole, main.clone()]);
    let parts = test_archive();
    write(&parts, [facts]);
    write(&parts, [appended, main]);
    assert_eq!(natural_rows(&parts), natural_rows(&fresh));
}

#[test]
fn events_follow_late_moved_and_removed_messages_without_changing_their_own_positions() {
    let w = test_archive();
    let pool = ReadPool::open(&w.archive).unwrap();
    let positions = || {
        pool.reader().unwrap().query(
        "SELECT e.kind,m.id AS after,e.position FROM event e LEFT JOIN message m ON m.id=e.after_message_id ORDER BY e.kind", &[]).unwrap()
    };
    let changed = || {
        pool.reader()
            .unwrap()
            .query(
                "SELECT changed FROM session WHERE id='claude-code:events'",
                &[],
            )
            .unwrap()[0]["changed"]
            .as_i64()
            .unwrap()
    };
    let mut events = batch("events", Route::Live, 0, vec![], &["events"]);
    for (kind, range) in [("message_position", None), ("own_position", Some((7, 8)))] {
        events.parse[0].output.events.push(Event {
            at_quality: polylogue_model::TimeQuality::Intrinsic,
            at_precision: Some(polylogue_model::Precision::Instant),
            at_until: None,
            session: Some(sid("events")),
            kind: kind.into(),
            at: Timestamp::from_unix_ms(1000),
            after: Some(MessageId::parse("claude-code:anchor").unwrap()),
            range,
            data: json!({}),
        });
    }
    write(&w, [events]);
    assert_eq!(
        json!(positions()),
        json!([
            {"kind":"message_position","after":null,"position":0},
            {"kind":"own_position","after":null,"position":7},
        ])
    );
    let before = changed();
    let mut messages = batch(
        "messages",
        Route::Live,
        0,
        vec![row(
            10,
            text_message("anchor", "main", Role::User, "anchor text", None),
        )],
        &["main"],
    );
    write(&w, [messages.clone()]);
    assert_eq!(
        json!(positions()),
        json!([
            {"kind":"message_position","after":"claude-code:anchor","position":10},
            {"kind":"own_position","after":"claude-code:anchor","position":7},
        ])
    );
    assert!(changed() > before);
    messages.parse[0].output.messages[0].offset = 50;
    let mut reading = Replacement::new().unwrap();
    reading.push(&mut messages.parse[0]).unwrap();
    let before = changed();
    w.writer
        .replace_chain(messages.input.clone(), 1, 100, reading)
        .unwrap();
    w.writer.derive().unwrap();
    assert_eq!(
        json!(positions()),
        json!([
            {"kind":"message_position","after":"claude-code:anchor","position":50},
            {"kind":"own_position","after":"claude-code:anchor","position":7},
        ])
    );
    assert!(changed() > before);
    let mut reading = Replacement::new().unwrap();
    reading
        .push(&mut ParsePart::new(
            Output::default(),
            RecordCounts::default(),
            0..100,
            true,
        ))
        .unwrap();
    let before = changed();
    w.writer
        .replace_chain(messages.input, 1, 100, reading)
        .unwrap();
    w.writer.derive().unwrap();
    assert_eq!(
        json!(positions()),
        json!([
            {"kind":"message_position","after":null,"position":0},
            {"kind":"own_position","after":null,"position":7},
        ])
    );
    assert!(changed() > before);
}

#[test]
fn messages_without_session_facts_show_a_transcript_in_either_reparse_order() {
    for messages_first in [false, true] {
        let w = test_archive();
        let mut events = batch("events", Route::Live, 0, vec![], &[]);
        events.parse[0].output.events.push(Event {
            at_quality: polylogue_model::TimeQuality::Intrinsic,
            at_precision: Some(polylogue_model::Precision::Instant),
            at_until: None,
            session: Some(sid("main")),
            kind: "hook_notification".into(),
            at: Timestamp::from_unix_ms(1_000),
            after: None,
            range: Some((1, 2)),
            data: json!({"notification_type":"permission_prompt"}),
        });
        write(&w, [events.clone()]);
        let pool = ReadPool::open(&w.archive).unwrap();
        let transcript = || {
            pool.reader()
                .unwrap()
                .query("SELECT has_transcript FROM session", &[])
                .unwrap()
        };
        assert_eq!(transcript(), [json!({"has_transcript": 0})]);
        let messages = batch(
            "messages",
            Route::Live,
            0,
            vec![row(
                10,
                text_message("m", "main", Role::User, "A prompt", None),
            )],
            &[],
        );
        if messages_first {
            write(&w, [messages.clone()]);
            assert_eq!(transcript(), [json!({"has_transcript": 1})]);
        }
        events.parse[0].output.events[0].range = Some((2, 3));
        let mut reading = Replacement::new().unwrap();
        reading.push(&mut events.parse[0]).unwrap();
        w.writer
            .replace_chain(events.input, 1, 100, reading)
            .unwrap();
        w.writer.derive().unwrap();
        if !messages_first {
            assert_eq!(transcript(), [json!({"has_transcript": 0})]);
            write(&w, [messages]);
        }
        assert_eq!(transcript(), [json!({"has_transcript": 1})]);
    }
}

#[test]
fn status_lists_capture_faults_by_kind() {
    use crate::{CaptureFault, CaptureFaultCategory};
    use polylogue_model::{Attachment, AttachmentFailure, RecordOutcome};

    let w = test_archive();
    let mut message = text_message("attachment", "main", Role::User, "readable", None);
    let image = |failure| {
        Block::Image(Attachment {
            failure,
            ..Attachment::default()
        })
    };
    message.blocks.extend([
        image(Some(AttachmentFailure::InvalidBase64)),
        image(Some(AttachmentFailure::InvalidBase64)),
        image(Some(AttachmentFailure::InvalidBlobHash)),
        image(None),
    ]);
    let mut input = batch("faults", Route::Live, 0, vec![row(10, message)], &["main"]);
    let counts = &mut input.parse[0].counts;
    for reason in ["invalid JSON", "invalid JSON", "invalid timestamp"] {
        counts.records += 1;
        counts.add("hook", &RecordOutcome::unreadable(reason));
    }
    counts.unread("hook", "extra");
    write(&w, [input.clone()]);

    let pool = ReadPool::open(&w.archive).unwrap();
    let status = || {
        pool.reader()
            .unwrap()
            .status(&crate::fixture::synthetic_contracts())
            .unwrap()
    };
    let initial = status();
    assert_eq!(initial.unused_fields, 1);
    assert_eq!(initial.unused, [("field:hook.extra".to_owned(), 1)]);
    assert_eq!(
        initial.capture_faults,
        [
            CaptureFault {
                category: CaptureFaultCategory::UnreadableRecord,
                kind: "hook".into(),
                count: 3,
                most_common_reason: "invalid JSON".into(),
            },
            CaptureFault {
                category: CaptureFaultCategory::FieldFault,
                kind: "attachment".into(),
                count: 3,
                most_common_reason: "invalid inline base64".into(),
            },
        ],
    );

    let mut reading = Replacement::new().unwrap();
    reading
        .push(&mut ParsePart::new(
            Output::default(),
            RecordCounts::default(),
            0..100,
            true,
        ))
        .unwrap();
    w.writer
        .replace_chain(input.input, 1, 100, reading)
        .unwrap();
    assert!(status().capture_faults.is_empty());
    assert_eq!(status().unused_fields, 0);
}

/// The totals `status` reads, counted again from the rows once the
/// session summaries, which message and tool call totals are summed from,
/// have caught up.
fn assert_totals_equal_a_recount(w: &TestArchive) {
    w.writer.derive().unwrap();
    let pool = ReadPool::open(&w.archive).unwrap();
    let r = pool.reader().unwrap();
    let status = r.status(&crate::fixture::synthetic_contracts()).unwrap();
    let count = |sql: &str| r.query(sql, &[]).unwrap()[0]["n"].as_u64().unwrap();
    // Each chain shown by the rules of `docs/archive.md` (parse versions).
    let parse_states: std::collections::BTreeMap<String, u64> = r
        .query(
            "SELECT CASE WHEN s.origin <> 'claude-code' THEN 'no_parser'
                    WHEN p.input_pk IS NULL OR p.parser_version <> 'synthetic=1'
                      OR p.parsed_to + p.waiting <> c.length THEN 'parsing'
                    WHEN p.state = 'failed' AND p.failure_kind = 'refused' THEN 'refused'
                    WHEN p.state = 'failed' THEN 'failed'
                    WHEN p.waiting > 0 THEN 'waiting' ELSE 'done' END AS status,
                count(*) AS n
             FROM (SELECT input, chain, max(length) AS length FROM source_revision
                   GROUP BY input, chain) c
             JOIN source_input s ON s.id = c.input
             LEFT JOIN input_ref i ON i.id = c.input
             LEFT JOIN parse_state p ON p.input_pk = i.pk AND p.chain = c.chain
             GROUP BY 1",
            &[],
        )
        .unwrap()
        .into_iter()
        .map(|row| {
            (
                row["status"].as_str().unwrap().to_owned(),
                row["n"].as_u64().unwrap(),
            )
        })
        .collect();
    let unused: Vec<(String, u64)> = r
        .query(
            "SELECT item, sum(count) AS n FROM unused WHERE item GLOB 'field:*'
             GROUP BY item HAVING sum(count) > 0 ORDER BY n DESC, item LIMIT 20",
            &[],
        )
        .unwrap()
        .into_iter()
        .map(|row| {
            (
                row["item"].as_str().unwrap().to_owned(),
                row["n"].as_u64().unwrap(),
            )
        })
        .collect();
    assert_eq!(status.parse_states, parse_states);
    assert_eq!(status.unused, unused);
    assert_eq!(
        status.search_pending,
        count("SELECT count(*) AS n FROM search_pending")
    );
    assert_eq!(
        status.sessions_physical,
        count("SELECT count(*) AS n FROM session WHERE has_transcript = 1")
    );
    assert_eq!(status.messages, count("SELECT count(*) AS n FROM message"));
    assert_eq!(
        status.documents,
        count("SELECT count(*) AS n FROM document")
    );
    assert_eq!(
        status.tool_calls,
        count("SELECT count(*) AS n FROM tool_call")
    );
}

#[test]
fn status_totals_equal_a_recount_across_imports_reparses_and_retractions() {
    let w = test_archive();
    // First readings, with records set aside and fields left unread.
    for mut b in fixture(false) {
        b.parse[0].counts.records += 1;
        b.parse[0]
            .counts
            .add("progress", &RecordOutcome::skipped("display only"));
        b.parse[0].counts.unread("user", "extra");
        for step in &mut b.parse {
            step.prepare();
        }
        let bytes = if b.input.route.is_imported() {
            EXPORT_RECORD.as_slice()
        } else {
            SOURCE_RECORD.as_slice()
        };
        w.store_reading(b, Some(bytes)).unwrap();
        assert!(w.writer.flush().unwrap().errors.is_empty());
        assert_totals_equal_a_recount(&w);
    }
    // A live append adds to its chain's counts.
    let mut append = batch(
        "a-main-file",
        Route::Live,
        100,
        vec![row(
            110,
            text_message("appended", "main", Role::User, "later", Some("end_turn")),
        )],
        &["main"],
    );
    append.parse[0].counts.records += 1;
    append.parse[0]
        .counts
        .add("progress", &RecordOutcome::skipped("display only"));
    append.parse[0].prepare();
    w.store_reading(append, Some(&SOURCE_RECORD)).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    assert_totals_equal_a_recount(&w);
    // Re-parses retract each chain's rows and counts and write the new reading's.
    for mut b in fixture(true) {
        if b.input.id == "a-main-file" {
            let mut stale = Replacement::new().unwrap();
            stale.push(&mut b.parse[0].clone()).unwrap();
            assert!(matches!(
                w.writer.replace_chain(b.input.clone(), 1, b.length, stale),
                Err(crate::StoreError::SourceChanged(_))
            ));
            assert_totals_equal_a_recount(&w);
            // The new parser reads the append too and does not retain its message.
            let start = b.length;
            b.length += SOURCE_RECORD.len() as u64;
            b.parse[0].at_end = false;
            let mut counts = RecordCounts {
                records: 1,
                ..Default::default()
            };
            counts.add("progress", &RecordOutcome::skipped("display only"));
            let mut tail = ParsePart::new(Output::default(), counts, start..b.length, true);
            tail.parse_version.clone_from(&b.parse[0].parse_version);
            b.parse.push(tail);
        }
        let mut reading = Replacement::new().unwrap();
        for step in &mut b.parse {
            reading.push(step).unwrap();
        }
        w.writer
            .replace_chain(b.input, 1, b.length, reading)
            .unwrap();
        assert_totals_equal_a_recount(&w);
    }
    w.writer.derive().unwrap();
    assert_totals_equal_a_recount(&w);
}

/// Texts that no reading holds.
fn unreferenced(w: &TestArchive) -> Json {
    let pool = ReadPool::open(&w.archive).unwrap();
    let r = pool.reader().unwrap();
    json!(
        r.query(
            "SELECT (SELECT count(*) FROM text t
                WHERE NOT EXISTS(SELECT 1 FROM parse_text r WHERE r.text_id = t.id)) AS texts",
            &[]
        )
        .unwrap()
    )
}

#[test]
fn no_unreferenced_versions_after_each_operation() {
    let none = json!([{"texts":0}]);
    let w = test_archive();
    // Each commit, with no derive between them, leaves nothing unreferenced:
    // the first readings, readings that replace another input's shown
    // version, and replacements of whole chains that drop messages, events,
    // documents and links.
    for mut b in fixture(false) {
        for step in &mut b.parse {
            step.prepare();
        }
        let bytes = if b.input.route.is_imported() {
            EXPORT_RECORD.as_slice()
        } else {
            SOURCE_RECORD.as_slice()
        };
        w.store_reading(b, Some(bytes)).unwrap();
        let report = w.writer.flush().unwrap();
        assert!(report.errors.is_empty(), "{report:?}");
        assert_eq!(unreferenced(&w), none);
    }
    for mut b in fixture(true) {
        let mut reading = Replacement::new().unwrap();
        reading.push(&mut b.parse[0]).unwrap();
        w.writer
            .replace_chain(b.input, 1, b.length, reading)
            .unwrap();
        assert_eq!(unreferenced(&w), none);
    }
}

#[test]
fn replacement_keeps_unchanged_calls_and_updates_their_search_and_pairing() {
    let w = test_archive();
    let call = |id: &str, command: &str| Block::ToolCall {
        written_text: None,
        run_by_script: false,
        call_id: Some(id.into()),
        tool: Some("Bash".into()),
        action: polylogue_model::ToolAction::Shell,
        input: serde_json::Value::Null,
        command: Some(command.into()),
        path: None,
    };
    let result = |id, outcome| {
        let mut m = text_message(id, "blocks", Role::User, "", None);
        m.blocks = vec![Block::ToolResult {
            reported_duration_ms: None,
            call_id: Some("shared".into()),
            outcome,
            output: Some(format!("{id} compiler output")),
            data: None,
            attachments: vec![],
        }];
        m
    };
    let mut message = text_message("calls", "blocks", Role::Assistant, "original prose", None);
    message.blocks.extend([
        call("shared", "cargo check"),
        call("shared", "cargo check"),
        Block::Text {
            text: "removed prose".into(),
        },
    ]);
    write(
        &w,
        [batch(
            "commands",
            Route::Live,
            0,
            vec![row(1, message.clone())],
            &["blocks"],
        )],
    );
    // A later call keeps both row-ID spaces above the edited message.
    let mut anchor = text_message("anchor", "blocks", Role::Assistant, "", None);
    anchor.blocks = vec![call("anchor", "git status")];
    write(
        &w,
        [batch(
            "results",
            Route::Live,
            0,
            vec![
                row(4, result("first-output", ToolOutcome::Ok)),
                row(
                    8,
                    result(
                        "later-output",
                        ToolOutcome::Error {
                            reason: Some(ErrorReason::ExitCode(2)),
                        },
                    ),
                ),
                row(12, anchor.clone()),
            ],
            &["blocks"],
        )],
    );
    let read_calls = |archive: &Archive| {
        let pool = ReadPool::open(archive).unwrap();
        pool.reader()
            .unwrap()
            .query(
                "SELECT b.pk AS block, t.pk AS call, t.command, t.result_message_id AS result,
                        t.outcome FROM tool_call t JOIN block b ON b.pk=t.call_block_pk
                 JOIN message m ON m.pk=b.message_pk WHERE m.id='claude-code:calls'
                 ORDER BY b.position",
                &[],
            )
            .unwrap()
    };
    let trigram_rows = || {
        let pool = ReadPool::open(&w.archive).unwrap();
        pool.reader()
            .unwrap()
            .query(
                "SELECT id,hex(block) AS bytes FROM tool_call_trigram_data ORDER BY id",
                &[],
            )
            .unwrap()
    };
    let search = |text: &str| {
        let pool = ReadPool::open(&w.archive).unwrap();
        pool.reader()
            .unwrap()
            .query(
                "SELECT count(*) AS n FROM tool_call_trigram WHERE tool_call_trigram MATCH ?1",
                &[crate::read::SqlValue::Text(text.into())],
            )
            .unwrap()[0]["n"]
            .as_u64()
            .unwrap()
    };
    let replace = |input, rows| {
        let mut next = batch(input, Route::Live, 0, rows, &["blocks"]);
        next.change = Change::Reparse { chain: 1 };
        write(&w, [next]);
    };

    let first = read_calls(&w.archive);
    assert_eq!(first.len(), 2);
    assert_eq!(first[0]["result"], "claude-code:first-output");
    assert_eq!(first[1]["result"], "claude-code:first-output");
    assert_eq!(search("check"), 2);
    let before_edit = trigram_rows();

    message.blocks[0] = Block::Text {
        text: "edited prose".into(),
    };
    message.blocks.pop();
    replace("commands", vec![row(1, message.clone())]);
    assert_eq!(read_calls(&w.archive), first);
    assert_eq!(search("check"), 2);
    assert_eq!(trigram_rows(), before_edit);
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    let messages = reader.messages(&sid("blocks"), false).unwrap();
    let edited = messages
        .iter()
        .find(|m| m.id.native().as_str() == "calls")
        .unwrap();
    assert_eq!(edited.blocks.len(), 3);
    assert_eq!(edited.blocks[0].text(), Some("edited prose"));
    drop(reader);

    message.blocks[1] = call("shared", "cargo build");
    replace("commands", vec![row(1, message)]);
    let edited_calls = read_calls(&w.archive);
    assert_eq!(edited_calls[0]["block"], first[0]["block"]);
    assert_eq!(edited_calls[0]["call"], first[0]["call"]);
    assert_eq!(edited_calls[0]["command"], "cargo build");
    assert_eq!(edited_calls[1], first[1]);
    assert_eq!(search("check"), 1);
    assert_eq!(search("build"), 1);

    replace(
        "results",
        vec![
            row(
                4,
                result(
                    "later-output",
                    ToolOutcome::Error {
                        reason: Some(ErrorReason::ExitCode(2)),
                    },
                ),
            ),
            row(8, result("first-output", ToolOutcome::Ok)),
            row(12, anchor),
        ],
    );
    let moved = read_calls(&w.archive);
    assert_eq!(moved.len(), 2);
    for (after, before) in moved.iter().zip(&edited_calls) {
        assert_eq!(after["block"], before["block"]);
        assert_eq!(after["call"], before["call"]);
        assert_eq!(after["result"], "claude-code:later-output");
        assert_eq!(after["outcome"], "error");
    }
    drop(pool);
    let TestArchive {
        mut writer,
        _lock,
        archive,
        _dir,
    } = w;
    let root = archive.root.clone();
    writer.stop();
    drop(writer);
    drop(archive);
    drop(_lock);
    let (reopened, _lock) = Archive::open_or_create(&root).unwrap();
    assert_eq!(read_calls(&reopened), moved);
}
