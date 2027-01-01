use super::*;
use crate::fixture::arrivals::text_storage;
use crate::read::FileState;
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
            row(10, message("shared", "the main session's parse")),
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
        text: "export parse".into(),
    }];
    for (b, limit) in [
        (&mut main, if changed { 90 } else { 100 }),
        (&mut child, 100),
    ] {
        b.parse[0].output.push_event(Event {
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
        main.parse[0].output.push_event(Event {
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
    for b in batches {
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
    w.writer.summarize().unwrap();
}

#[test]
fn chain_selection_keeps_changed_readings_and_incomplete_stored_bytes() {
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
            "UPDATE parse_state SET parsed_length=40,waiting=60
            WHERE input_pk=(SELECT pk FROM input_key WHERE id='waiting');
         UPDATE parse_state SET parsed_length=40,waiting=0
            WHERE input_pk=(SELECT pk FROM input_key WHERE id='partial');
         UPDATE parse_state SET parser_version='older'
            WHERE input_pk=(SELECT pk FROM input_key WHERE id='changed');
         DELETE FROM parse_state WHERE input_pk=(SELECT pk FROM input_key WHERE id='unparsed');",
        )
        .unwrap();
    drop(index);
    let pool = ReadPool::open(&w.archive).unwrap();
    let selected = |version: Option<&str>| {
        let versions = version
            .map(|v| vec![("claude-code".into(), v.into())])
            .unwrap_or_default();
        let reader = pool.reader().unwrap();
        let inputs = reader.pending_at_start(&versions).unwrap().unwrap();
        let inputs: Vec<&str> = inputs.iter().map(String::as_str).collect();
        let mut chains: Vec<_> = reader
            .pending_chains_for(&inputs, &versions)
            .unwrap()
            .into_iter()
            .map(|c| (c.input, c.parse_from))
            .collect();
        chains.sort_by(|a, b| a.0.cmp(&b.0));
        chains
    };
    assert_eq!(
        selected(Some("synthetic=1")),
        [
            ("changed".into(), 0),
            ("partial".into(), 0),
            ("unparsed".into(), 0)
        ]
    );
    // An origin with no parser is never due.
    assert_eq!(selected(None), []);
    assert_eq!(
        selected(Some("synthetic=2")),
        ["changed", "current", "partial", "unparsed", "waiting"].map(|input| (input.into(), 0))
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
            "SELECT p.message_id,p.session_id,m.id AS member,i.id AS input,p.chain,p.source_start,
                    p.source_start+p.source_length AS source_end,m.statement_pk IS p.pk AS shown,
                    hex(p.hash) AS version
             FROM message_parse p JOIN input_key i ON i.pk=p.input_pk
             LEFT JOIN message m ON m.pk=p.message_pk
             ORDER BY p.message_id,p.session_id,i.id,p.chain",
        ),
        (
            "order",
            "SELECT m.id,m.session_order FROM message m ORDER BY m.id",
        ),
        (
            "events",
            "SELECT e.id,s.id AS session,e.kind,e.at,i.id AS input,p.chain,p.event_id,p.session_id,
                    p.source_start,p.source_start+p.source_length AS source_end,
                    (SELECT pl_text_at(pl_group_body(g.body,g.at,g.length),
                                       p.content_start+p.content_length,p.data_length)
                     FROM content_group g WHERE g.id=p.content_group) AS data
             FROM event e JOIN event_parse p ON p.pk=e.statement_pk
             LEFT JOIN session s ON s.pk=e.session_pk JOIN input_key i ON i.pk=p.input_pk
             ORDER BY e.id",
        ),
        (
            "links",
            "SELECT parent_id,child_id,kind,reason,branch_point,spawning_call,evidence,i.id AS input,source_chain FROM session_link l JOIN input_key i ON i.pk=l.input_pk ORDER BY parent_id,child_id,kind,reason,branch_point,spawning_call,evidence,input,source_chain",
        ),
        (
            "event_sources",
            "SELECT p.event_id AS id,p.session_id,p.position,p.after_message_id,p.source_start,
                    p.source_length,i.id AS input,p.chain,hex(p.hash) AS hash
             FROM event_parse p JOIN input_key i ON i.pk=p.input_pk
             ORDER BY p.event_id,i.id,p.chain",
        ),
        (
            "link_sources",
            "SELECT s.parent_id,s.child_id,i.id AS input,s.chain,hex(s.hash) AS hash FROM link_parse s JOIN input_key i ON i.pk=s.input_pk ORDER BY s.parent_id,s.child_id,i.id,s.chain",
        ),
        (
            "documents",
            "SELECT d.id,i.id AS input,source_chain,source_start,source_start+source_length AS source_end,hex(d.version_hash) AS version FROM document d JOIN input_key i ON i.pk=d.input_pk ORDER BY d.id",
        ),
        (
            "parse",
            "SELECT i.id,p.chain,p.parser_version AS parse_version,p.used+p.skipped+p.unreadable AS records,p.parsed_length AS parsed_upto,CASE WHEN p.state='failed' AND p.failure_kind='refused' THEN 'refused' WHEN p.state='failed' THEN 'failed' WHEN p.waiting>0 THEN 'waiting' ELSE 'done' END AS status FROM parse_state p JOIN input_key i ON i.pk=p.input_pk ORDER BY i.id,p.chain",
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
        let mut parse = Replacement::new().unwrap();
        parse.push(b.parse.remove(0)).unwrap();
        reparsed
            .writer
            .replace_chain(b.input, 1, b.length, parse)
            .unwrap();
    }
    reparsed.writer.summarize().unwrap();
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
                crate::search::matching_rows(crate::search::SnippetIndex::Prose, "'removed'")
            ),
            &[]
        )
        .unwrap()[0]["n"],
        0
    );
}

/// A replacement as the engine makes it: planned from the parse the index
/// holds, whose rows the parse worker compares with the new ones.
fn planned(w: &TestArchive, b: &Batch) -> (Replacement, std::sync::mpsc::Receiver<Result<()>>) {
    let pool = ReadPool::open(&w.archive).unwrap();
    let checkpoint = pool
        .reader()
        .unwrap()
        .parse_checkpoint(&b.input, 1, b.length, &b.parse[0].parse_version)
        .unwrap();
    let (replacement, committed) =
        Replacement::of(&w.writer.sender(), b.input.clone(), 1, b.length).unwrap();
    (replacement.continuing(checkpoint), committed)
}

/// The messages and events the writer is given of a replacement.
fn given(replacement: &mut Replacement) -> (usize, usize) {
    let mut rows = (0, 0);
    replacement.finish().unwrap();
    replacement
        .read_parts(|part| {
            rows.0 += part.rows.messages.len();
            rows.1 += part.rows.events.len();
            Ok(true)
        })
        .unwrap();
    rows
}

#[test]
fn a_parse_that_states_the_stored_rows_gives_the_writer_none_of_them() {
    let w = test_archive();
    write(&w, fixture(false));
    // Everything but the parser versions, which do change.
    let shown = |w: &TestArchive| {
        let mut rows = natural_rows(w);
        rows.as_object_mut().unwrap().remove("parse").unwrap();
        rows
    };
    let before = shown(&w);
    let keys = |w: &TestArchive| {
        let pool = ReadPool::open(&w.archive).unwrap();
        let reader = pool.reader().unwrap();
        // A session composed or summarized again takes the transaction's number.
        [
            "message_parse",
            "event_parse",
            "message",
            "event",
            "session",
            "session_link",
        ]
        .map(|table| {
            reader
                .query(&format!("SELECT * FROM {table}"), &[])
                .unwrap()
        })
    };
    let stored = keys(&w);
    for mut b in fixture(false) {
        b.parse[0].parse_version = "synthetic=2".into();
        let (mut replacement, committed) = planned(&w, &b);
        replacement.push(b.parse.remove(0)).unwrap();
        // An export's newest message time is read from all its messages.
        let whole = usize::from(b.input.route == Route::Export);
        assert_eq!(given(&mut replacement), (whole, 0), "{}", b.input.id);
        replacement.end().unwrap();
        committed.recv().unwrap().unwrap();
    }
    write(&w, []);
    assert_eq!(shown(&w), before);
    assert_eq!(keys(&w), stored);
    let pool = ReadPool::open(&w.archive).unwrap();
    assert_eq!(
        pool.reader()
            .unwrap()
            .query("SELECT DISTINCT parser_version AS v FROM parse_state", &[])
            .unwrap(),
        [json!({"v":"synthetic=2"})]
    );
}

#[test]
fn a_compared_replacement_equals_a_fresh_build() {
    let compared = test_archive();
    write(&compared, fixture(false));
    for mut b in fixture(true) {
        let (mut replacement, committed) = planned(&compared, &b);
        replacement.push(b.parse.remove(0)).unwrap();
        replacement.end().unwrap();
        committed.recv().unwrap().unwrap();
    }
    write(&compared, []);
    let fresh = test_archive();
    write(&fresh, fixture(true));
    assert_eq!(natural_rows(&compared), natural_rows(&fresh));
}

/// Parts of one chain, each stating one message and one event; `texts`
/// names the messages in order, so a name can come again.
fn parts(texts: &[(&str, &str)], version: &str) -> Vec<ParsePart> {
    texts
        .iter()
        .enumerate()
        .map(|(n, (id, text))| {
            let at = n as u64 * 10;
            let message = text_message(id, "main", Role::Assistant, text, Some("end_turn"));
            let mut part = batch(
                "main",
                Route::Live,
                0,
                vec![row(at + 1, message)],
                &["main"],
            )
            .parse
            .remove(0);
            part.output.push_event(Event {
                at_quality: polylogue_model::TimeQuality::Intrinsic,
                at_precision: Some(polylogue_model::Precision::Instant),
                at_until: None,
                session: Some(sid("main")),
                kind: "quota_report".into(),
                at: Timestamp::from_unix_ms(1000),
                after: None,
                range: Some((at + 2, at + 3)),
                data: json!({"report_id":format!("report-{id}"),"limit":text}),
            });
            part.start = at;
            part.parsed_upto = if n + 1 == texts.len() { 100 } else { at + 10 };
            part.at_end = n + 1 == texts.len();
            part.reset = n == 0;
            part.parse_version = version.into();
            part
        })
        .collect()
}

#[test]
fn only_the_parts_that_differ_reach_the_writer_whichever_they_are() {
    let old = [("a", "one"), ("b", "two"), ("c", "three"), ("d", "four")];
    let cases: [(&[(&str, &str)], usize); 6] = [
        (
            &[("a", "one"), ("b", "TWO"), ("c", "three"), ("d", "four")],
            1,
        ),
        // Left out: the writer withdraws it, though no part names it.
        (&[("a", "one"), ("b", "two"), ("c", "three")], 0),
        (
            &[("a", "one"), ("b", "two"), ("c", "three"), ("e", "five")],
            1,
        ),
        // Stated again by a later part, once stored as it was and once not.
        (
            &[("a", "one"), ("b", "two"), ("c", "three"), ("a", "ONE")],
            1,
        ),
        (
            &[("a", "ONE"), ("b", "two"), ("c", "three"), ("a", "one")],
            2,
        ),
        (
            &[("d", "four"), ("c", "three"), ("b", "two"), ("a", "one")],
            4,
        ),
    ];
    for (texts, whole) in cases {
        let build = |texts: &[(&str, &str)], version: &str| {
            let w = test_archive();
            let mut b = batch("main", Route::Live, 0, vec![], &[]);
            b.parse = parts(texts, version);
            write(&w, [b]);
            w
        };
        let w = build(&old, "synthetic=1");
        let mut b = batch("main", Route::Live, 0, vec![], &[]);
        b.parse = parts(texts, "synthetic=2");
        let (mut replacement, committed) = planned(&w, &b);
        for part in b.parse.drain(..) {
            replacement.push(part).unwrap();
        }
        assert_eq!(given(&mut replacement), (whole, whole), "{texts:?}");
        replacement.end().unwrap();
        committed.recv().unwrap().unwrap();
        write(&w, []);
        assert_eq!(
            natural_rows(&w),
            natural_rows(&build(texts, "synthetic=2")),
            "{texts:?}"
        );
    }
}

#[test]
fn a_comparison_with_rows_since_replaced_is_refused() {
    let w = test_archive();
    write(&w, fixture(false));
    let mut late = fixture(false).remove(0);
    late.parse[0].parse_version = "synthetic=3".into();
    let (mut replacement, committed) = planned(&w, &late);
    replacement.push(late.parse.remove(0)).unwrap();
    let mut first = fixture(true).remove(0);
    let (mut other, done) = planned(&w, &first);
    other.push(first.parse.remove(0)).unwrap();
    other.end().unwrap();
    done.recv().unwrap().unwrap();
    // The live state follows with the summaries.
    write(&w, []);
    let stands = natural_rows(&w);
    replacement.end().unwrap();
    assert!(matches!(
        committed.recv().unwrap(),
        Err(StoreError::SourceChanged(_))
    ));
    assert_eq!(natural_rows(&w), stands);
}

#[test]
fn retracting_the_winner_restores_complete_structured_payloads() {
    let w = test_archive();
    let original = super::hash_order::structured_message(false);
    let mut selected = original.clone();
    selected.blocks = vec![Block::Text {
        text: "shown first".into(),
    }];
    write(
        &w,
        [
            batch("a", Route::Live, 0, vec![row(1, selected)], &["hash-order"]),
            batch(
                &polylogue_model::BlobHash::of(&EXPORT_RECORD).to_string(),
                Route::Export,
                0,
                vec![row(3, original.clone())],
                &["hash-order"],
            ),
        ],
    );
    let mut parse = Replacement::new().unwrap();
    parse
        .push(ParsePart::new(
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
            parse,
        )
        .unwrap();
    w.writer.summarize().unwrap();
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
            // The rewrite saves other bytes, so it starts chain 2.
            let body = if matches!(b.change, Change::Rewritten) {
                [b'w'; 100]
            } else {
                SOURCE_RECORD
            };
            w.store_reading(bytes, Some(&body)).unwrap();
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
    let mut parse = Replacement::new().unwrap();
    let mut later = b.parse[0].clone();
    parse.push(b.parse.remove(0)).unwrap();
    later.output.push_event(Event {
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

    parse.push(later).unwrap();
    assert!(w.writer.replace_chain(b.input, 1, b.length, parse).is_err());
    assert_eq!(natural_rows(&w), before);
}

#[test]
fn a_replacement_of_two_parser_versions_or_short_of_its_source_changes_nothing() {
    let w = test_archive();
    write(&w, fixture(false));
    let before = natural_rows(&w);

    let mut b = fixture(true).remove(0);
    let mut parse = Replacement::new().unwrap();
    let mut later = b.parse[0].clone();
    later.parse_version.push_str("-next");
    parse.push(b.parse.remove(0)).unwrap();
    parse.push(later).unwrap();
    let refused = w
        .writer
        .replace_chain(b.input, 1, b.length, parse)
        .unwrap_err();
    assert!(
        refused.to_string().contains("several parse versions"),
        "{refused}"
    );
    assert_eq!(natural_rows(&w), before);

    let mut b = fixture(true).remove(0);
    let mut parse = Replacement::new().unwrap();
    b.parse[0].at_end = false;
    parse.push(b.parse.remove(0)).unwrap();
    let refused = w
        .writer
        .replace_chain(b.input, 1, b.length, parse)
        .unwrap_err();
    assert!(
        refused
            .to_string()
            .contains("must read its stored bytes to their end"),
        "{refused}"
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
    let mut parse = Replacement::new().unwrap();
    parse.push(b.parse.remove(0)).unwrap();
    w.writer.replace_chain(b.input, 1, b.length, parse).unwrap();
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
                    "first parse",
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
                "later parse",
                Some("end_turn"),
            ),
        )],
        &["s"],
    );
    appended.parse[0].repeats_whole_conversations = true;
    write(&w, [appended]);
    assert_eq!(texts(&w, "s"), ["later parse"]);
}

#[test]
fn appending_uses_the_last_parse_time_and_inserting_before_it_updates_later_rows() {
    let w = test_archive();
    let part = |from, entries: &[(&str, &str, u64, Option<i64>)]| {
        let messages = entries
            .iter()
            .enumerate()
            .map(|(index, &(id, session, _, at))| {
                let mut message = text_message(id, session, Role::User, id, None);
                message.at = at.and_then(Timestamp::from_unix_ms);
                row(from + 10 * (index as u64 + 1), message)
            })
            .collect();
        let mut batch = batch("ordered", Route::Live, from, messages, &["s", "other"]);
        for (row, &(_, _, position, _)) in batch.parse[0].output.messages.iter_mut().zip(entries) {
            row.attributes.order = Some(position);
        }
        batch
    };
    let times = || {
        ReadPool::open(&w.archive)
            .unwrap()
            .reader()
            .unwrap()
            .query(
                "SELECT message_id,order_time FROM message_parse ORDER BY position,message_id",
                &[],
            )
            .unwrap()
            .iter()
            .map(|row| {
                (
                    row["message_id"].as_str().unwrap().to_owned(),
                    row["order_time"].as_i64(),
                )
            })
            .collect::<Vec<_>>()
    };
    let named = |id, at| (format!("claude-code:{id}"), at);
    write(
        &w,
        [
            part(
                0,
                &[("first", "s", 10, Some(1_000)), ("tail", "s", 30, None)],
            ),
            part(
                100,
                &[("append", "s", 40, None), ("another", "other", 50, None)],
            ),
        ],
    );
    assert_eq!(
        times(),
        [
            named("first", Some(1_000)),
            named("tail", Some(1_000)),
            named("append", Some(1_000)),
            named("another", None),
        ]
    );

    write(&w, [part(200, &[("earlier", "s", 20, Some(2_000))])]);
    assert_eq!(
        times(),
        [
            named("first", Some(1_000)),
            named("earlier", Some(2_000)),
            named("tail", Some(2_000)),
            named("append", Some(2_000)),
            named("another", None),
        ]
    );
}

#[test]
fn hook_event_times_produce_the_same_live_state_in_both_input_orders() {
    let make = |input, kind: &str, at, data| {
        let mut b = batch(input, Route::Live, 0, Vec::new(), &["s"]);
        b.parse[0].output.push_event(Event {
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
    let mut parse = Replacement::new().unwrap();
    let mut prefix = ParsePart::new(Output::default(), RecordCounts::default(), 0..0, false);
    prefix.parse_version = original.parse[0].parse_version.clone();
    parse.push(prefix).unwrap();
    let mut replacement = original;
    parse.push(replacement.parse.remove(0)).unwrap();
    w.writer
        .replace_chain(replacement.input, 1, replacement.length, parse)
        .unwrap();
    w.writer.summarize().unwrap();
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
        b.parse[0].output.push_event(Event {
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
            .query(
                "SELECT commit_number FROM session WHERE id='claude-code:b'",
                &[],
            )
            .unwrap()[0]["commit_number"]
            .as_i64()
            .unwrap()
    };
    write(&w, [make("b", "b", Route::Capture, 100)]);
    let before = changed();
    let selected = make("a", "a", Route::Live, 90);
    write(&w, [selected.clone()]);
    let moved = changed();
    assert!(moved > before);
    let mut parse = Replacement::new().unwrap();
    parse
        .push(ParsePart::new(
            Output::default(),
            RecordCounts::default(),
            0..100,
            true,
        ))
        .unwrap();
    w.writer
        .replace_chain(selected.input, 1, selected.length, parse)
        .unwrap();
    w.writer.summarize().unwrap();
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
                "declared main parse",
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
                "SELECT commit_number FROM session WHERE id='claude-code:events'",
                &[],
            )
            .unwrap()[0]["commit_number"]
            .as_i64()
            .unwrap()
    };
    let mut events = batch("events", Route::Live, 0, vec![], &["events"]);
    for (kind, range) in [("message_position", None), ("own_position", Some((7, 8)))] {
        events.parse[0].output.push_event(Event {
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
    let mut parse = Replacement::new().unwrap();
    parse.push(messages.parse[0].clone()).unwrap();
    let before = changed();
    w.writer
        .replace_chain(messages.input.clone(), 1, 100, parse)
        .unwrap();
    w.writer.summarize().unwrap();
    assert_eq!(
        json!(positions()),
        json!([
            {"kind":"message_position","after":"claude-code:anchor","position":50},
            {"kind":"own_position","after":"claude-code:anchor","position":7},
        ])
    );
    assert!(changed() > before);
    let mut parse = Replacement::new().unwrap();
    parse
        .push(ParsePart::new(
            Output::default(),
            RecordCounts::default(),
            0..100,
            true,
        ))
        .unwrap();
    let before = changed();
    w.writer
        .replace_chain(messages.input, 1, 100, parse)
        .unwrap();
    w.writer.summarize().unwrap();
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
        events.parse[0].output.push_event(Event {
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
        events.parse[0].output.events[0].event.range = Some((2, 3));
        let mut parse = Replacement::new().unwrap();
        parse.push(events.parse.remove(0)).unwrap();
        w.writer.replace_chain(events.input, 1, 100, parse).unwrap();
        w.writer.summarize().unwrap();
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
    let status = || pool.reader().unwrap().status().unwrap();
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

    let mut parse = Replacement::new().unwrap();
    parse
        .push(ParsePart::new(
            Output::default(),
            RecordCounts::default(),
            0..100,
            true,
        ))
        .unwrap();
    w.writer.replace_chain(input.input, 1, 100, parse).unwrap();
    assert!(status().capture_faults.is_empty());
    assert_eq!(status().unused_fields, 0);
}

/// The totals `status` reads, once the session summaries, which message and
/// tool call totals are summed from, have caught up: each file's state
/// and the unread `user.extra` field as the test's inputs make them, and the
/// row totals counted again from the rows.
fn assert_totals(w: &TestArchive, files: &[(FileState, u64)], unread: u64) {
    w.writer.summarize().unwrap();
    let pool = ReadPool::open(&w.archive).unwrap();
    let r = pool.reader().unwrap();
    let status = r.status().unwrap();
    let count = |sql: &str| r.query(sql, &[]).unwrap()[0]["n"].as_u64().unwrap();
    let counted = r
        .file_counts(&crate::fixture::synthetic_contracts())
        .unwrap();
    assert_eq!(
        counted.counts.iter().map(|count| count.count).sum::<u64>(),
        files.iter().map(|(_, n)| n).sum::<u64>(),
        "{counted:?}"
    );
    for &(state, n) in files {
        assert_eq!(counted.total(state), n, "{state:?}: {counted:?}");
    }
    let unused: Vec<(String, u64)> = if unread == 0 {
        Vec::new()
    } else {
        vec![("field:user.extra".to_owned(), unread)]
    };
    assert_eq!(status.unused, unused);
    assert_eq!(
        status.search_pending,
        count("SELECT count(*) AS n FROM output_pending")
            + count("SELECT count(*) AS n FROM prose_pending")
    );
    assert_eq!(
        status.sessions_physical,
        count("SELECT count(*) AS n FROM session WHERE has_transcript = 1")
    );
    assert_eq!(
        status.totals.unwrap().messages,
        count("SELECT count(*) AS n FROM message")
    );
    assert_eq!(
        status.documents,
        count("SELECT count(*) AS n FROM document")
    );
    assert_eq!(
        status.totals.unwrap().tool_calls,
        count("SELECT count(*) AS n FROM tool_call")
    );
}

#[test]
fn status_totals_equal_a_recount_across_imports_reparses_and_retractions() {
    let w = test_archive();
    // First parses, with records set aside and fields left unread.
    let mut stored = 0;
    for mut b in fixture(false) {
        b.parse[0].counts.records += 1;
        b.parse[0]
            .counts
            .add("progress", &RecordOutcome::skipped("display only"));
        b.parse[0].counts.unread("user", "extra");
        let bytes = if b.input.route.is_imported() {
            EXPORT_RECORD.as_slice()
        } else {
            SOURCE_RECORD.as_slice()
        };
        w.store_reading(b, Some(bytes)).unwrap();
        assert!(w.writer.flush().unwrap().errors.is_empty());
        // The two claude-code inputs have a parser; the browser capture and
        // the export have none. Each first parse left `user.extra` unread.
        stored += 1;
        let parsed = stored.min(2);
        let mut states = vec![(FileState::Read, parsed)];
        if stored > 2 {
            states.push((FileState::UnknownOrigin, stored - 2));
        }
        assert_totals(&w, &states, stored);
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
    w.store_reading(append, Some(&SOURCE_RECORD)).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    assert_totals(
        &w,
        &[(FileState::Read, 2), (FileState::UnknownOrigin, 2)],
        4,
    );
    // Re-parses retract each chain's rows and counts and write the new parse's.
    let mut replaced = 0;
    for mut b in fixture(true) {
        if b.input.id == "a-main-file" {
            let mut stale = Replacement::new().unwrap();
            stale.push(b.parse[0].clone()).unwrap();
            assert!(matches!(
                w.writer.replace_chain(b.input.clone(), 1, b.length, stale),
                Err(crate::StoreError::SourceChanged(_))
            ));
            assert_totals(
                &w,
                &[(FileState::Read, 2), (FileState::UnknownOrigin, 2)],
                4,
            );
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
        let mut parse = Replacement::new().unwrap();
        for step in b.parse {
            parse.push(step).unwrap();
        }
        w.writer.replace_chain(b.input, 1, b.length, parse).unwrap();
        // Each new parse is of parser version 2, which the contract does
        // not expect, and leaves no field unread.
        replaced += 1;
        let parsing = replaced.min(2);
        let mut states = vec![
            (FileState::UnknownOrigin, 2),
            (FileState::ReadAgain, parsing),
        ];
        if parsing < 2 {
            states.push((FileState::Read, 2 - parsing));
        }
        assert_totals(&w, &states, 4 - replaced);
    }
    w.writer.summarize().unwrap();
    assert_totals(
        &w,
        &[(FileState::UnknownOrigin, 2), (FileState::ReadAgain, 2)],
        0,
    );
}

#[test]
fn no_unreferenced_versions_after_each_operation() {
    let none = json!([{"texts":0,"wrong_owner_counts":0}]);
    let w = test_archive();
    // Each commit, with no derive between them, leaves nothing unreferenced:
    // the first parses, parses that replace another input's shown
    // version, and replacements of whole chains that drop messages, events,
    // documents and links.
    for (index, mut b) in fixture(false).into_iter().enumerate() {
        if index == 0 {
            let blocks = &mut b.parse[0].output.messages[0].message.blocks;
            blocks.push(blocks[0].clone());
        }
        let bytes = if b.input.route.is_imported() {
            EXPORT_RECORD.as_slice()
        } else {
            SOURCE_RECORD.as_slice()
        };
        w.store_reading(b, Some(bytes)).unwrap();
        let report = w.writer.flush().unwrap();
        assert!(report.errors.is_empty(), "{report:?}");
        assert_eq!(text_storage(&w), none);
    }
    for mut b in fixture(true) {
        let mut parse = Replacement::new().unwrap();
        parse.push(b.parse.remove(0)).unwrap();
        w.writer.replace_chain(b.input, 1, b.length, parse).unwrap();
        assert_eq!(text_storage(&w), none);
    }
}

/// A rewrite back to an earlier chain's exact bytes continues that chain
/// (inputs.sql, revision): the index shows that chain's parse again,
/// although a chain with a higher number is parsed.
#[test]
fn a_rewrite_back_to_an_earlier_chain_shows_that_chain_again() {
    let mut w = test_archive();
    let parse = |text: &str| {
        let mut input = batch(
            "file",
            Route::Live,
            0,
            vec![row(1, text_message("m", "s", Role::User, text, None))],
            &["s"],
        );
        input.parse[0].output.sessions[0].offer_title(text, TitleSource::Generated);
        input
    };
    let title = "SELECT title FROM session WHERE id='claude-code:s'";
    w.store_reading(parse("first"), Some(&[b'a'; 100])).unwrap();
    let mut second = parse("second");
    second.change = Change::Rewritten;
    let stored = w.store_reading(second, Some(&[b'b'; 100])).unwrap();
    assert_eq!(stored.chain, 2);
    assert!(w.writer.flush().unwrap().errors.is_empty());
    w.writer.summarize().unwrap();
    assert_eq!(w.rows(title), [json!({"title":"second"})]);
    assert_eq!(texts(&w, "s"), ["second"]);
    assert_eq!(
        text_storage(&w),
        json!([{"texts":0,"wrong_owner_counts":0}])
    );
    // The file is saved back to its first bytes: a revision of chain 1, with
    // nothing to parse.
    let mut back = batch("file", Route::Live, 0, vec![], &["s"]);
    back.change = Change::Rewritten;
    back.parse.clear();
    let stored = w.store_reading(back, Some(&[b'a'; 100])).unwrap();
    assert_eq!(stored.chain, 1);
    assert!(w.writer.flush().unwrap().errors.is_empty());
    w.writer.summarize().unwrap();
    assert_eq!(texts(&w, "s"), ["first"]);
    assert_eq!(w.rows(title), [json!({"title":"first"})]);
    w.restart();
    w.writer.summarize().unwrap();
    assert_eq!(w.rows(title), [json!({"title":"first"})]);
    let append = batch("file", Route::Live, 100, vec![], &["s"]);
    w.store_reading(append, Some(&SOURCE_RECORD)).unwrap();
    w.writer.summarize().unwrap();
    assert_eq!(w.rows(title), [json!({"title":"first"})]);
    assert_eq!(
        text_storage(&w),
        json!([{"texts":0,"wrong_owner_counts":0}])
    );
}

/// A file that states no session facts, a message, and an event about the
/// file itself is rewritten and then saved back to its first bytes: what
/// the first contents state is shown again.
#[test]
fn a_rewrite_back_shows_the_earlier_chain_of_a_file_without_session_facts() {
    let w = test_archive();
    let parse = |text: &str, kind: &str| {
        let mut read = batch(
            "file",
            Route::Live,
            0,
            vec![row(1, text_message("m", "s", Role::User, text, None))],
            &[],
        );
        read.parse[0].output.push_event(Event {
            at_quality: polylogue_model::TimeQuality::Unknown,
            at_precision: None,
            at_until: None,
            session: None,
            kind: kind.into(),
            at: None,
            after: None,
            range: Some((10, 20)),
            data: Json::Null,
        });
        read
    };
    w.store_reading(parse("first", "first-kind"), Some(&[b'a'; 100]))
        .unwrap();
    let mut second = parse("second", "second-kind");
    second.change = Change::Rewritten;
    w.store_reading(second, Some(&[b'b'; 100])).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    assert_eq!(texts(&w, "s"), ["second"]);
    let mut back = batch("file", Route::Live, 0, vec![], &[]);
    back.change = Change::Rewritten;
    back.parse.clear();
    let stored = w.store_reading(back, Some(&[b'a'; 100])).unwrap();
    assert_eq!(stored.chain, 1);
    assert!(w.writer.flush().unwrap().errors.is_empty());
    w.writer.summarize().unwrap();
    assert_eq!(texts(&w, "s"), ["first"]);
}

#[test]
fn replacing_a_message_keeps_links_after_combining_all_their_observations() {
    fn reading(text: &str, version: &str, evidence: &[&str]) -> Batch {
        let mut b = batch("main", Route::Live, 0, vec![], &[]);
        b.parse = parts(&[("a", text), ("b", "two")], version);
        for (part, &field) in b.parse.iter_mut().zip(evidence) {
            part.output
                .links
                .push(Link::new(LinkKind::Spawn, sid("main"), sid("child"), field));
        }
        b
    }
    let w = test_archive();
    write(&w, [reading("one", "synthetic=1", &["first", "last"])]);
    let db = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    db.execute_batch(
        "CREATE TABLE link_changes(action TEXT NOT NULL);
         CREATE TRIGGER link_added AFTER INSERT ON link_parse
           BEGIN INSERT INTO link_changes VALUES ('insert'); END;
         CREATE TRIGGER link_removed AFTER DELETE ON link_parse
           BEGIN INSERT INTO link_changes VALUES ('delete'); END;
         CREATE TRIGGER link_updated AFTER UPDATE ON link_parse
           BEGIN INSERT INTO link_changes VALUES ('update'); END;",
    )
    .unwrap();
    for (version, fields, change) in [
        ("synthetic=2", &["last", "first"][..], ""),
        ("synthetic=3", &["last"][..], "update"),
        ("synthetic=4", &[][..], "delete"),
        ("synthetic=5", &["first"][..], "insert"),
    ] {
        let mut b = reading("ONE", version, fields);
        let (mut replacement, committed) = planned(&w, &b);
        for part in b.parse.drain(..) {
            replacement.push(part).unwrap();
        }
        replacement.end().unwrap();
        committed.recv().unwrap().unwrap();
        write(&w, []);
        let actions: String = db
            .query_row(
                "SELECT coalesce(group_concat(action),'') FROM link_changes",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(actions, change, "{version}");
        db.execute("DELETE FROM link_changes", []).unwrap();
        let fresh = test_archive();
        write(&fresh, [reading("ONE", version, fields)]);
        assert_eq!(natural_rows(&w), natural_rows(&fresh), "{version}");
    }
}
