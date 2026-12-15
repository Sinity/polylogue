//! A message projection selects one statement. All statements
//! record their original coordinates and their association to a projection.
use super::*;
use serde_json::json;

fn said(id: &str, text: &str, at: i64) -> Message {
    let mut message = text_message(id, "s", Role::User, text, Some("end_turn"));
    message.at = Timestamp::from_unix_ms(at);
    message
}

/// The first reading of `input`, stating `messages` of session `s`, each in
/// a record of its own.
fn stating(input: &str, route: Route, messages: Vec<Message>) -> Batch {
    let rows = messages
        .into_iter()
        .enumerate()
        .map(|(n, message)| row(10 * (n as u64 + 1), message))
        .collect();
    batch(input, route, 0, rows, &["s"])
}

fn rows(w: &TestArchive, sql: &str) -> Vec<Json> {
    let pool = ReadPool::open(&w.archive).unwrap();
    pool.reader().unwrap().query(sql, &[]).unwrap()
}

const STATEMENTS: &str = "SELECT p.message_id AS message, i.id AS input, p.chain, p.source_start
     FROM message_parse p JOIN input_key i ON i.pk=p.input_pk ORDER BY p.message_id,p.session_id,i.id,p.chain";
const SHOWN: &str = "SELECT m.id, i.id AS input, s.id AS session,
        (SELECT group_concat(x.hash) FROM (SELECT hex(t.hash) AS hash FROM block b
             JOIN text t ON t.id=b.text_id WHERE b.message_pk=m.pk ORDER BY b.position) x) AS texts
     FROM message m JOIN message_parse chosen ON chosen.pk=m.statement_pk
             JOIN input_key i ON i.pk=chosen.input_pk JOIN session s ON s.pk=m.session_pk
     ORDER BY m.id";
const MEMBERSHIP: &str = "SELECT p.message_id AS message,i.id AS input,p.chain,
        p.session_id AS stated_session,m.id AS member,m.statement_pk IS p.pk AS shown
     FROM message_parse p JOIN input_key i ON i.pk=p.input_pk
     LEFT JOIN message m ON m.pk=p.message_pk ORDER BY p.message_id,p.session_id,i.id,p.chain";

fn unselected(w: &TestArchive) -> usize {
    rows(w, MEMBERSHIP)
        .iter()
        .filter(|row| row["shown"] == 0)
        .count()
}

fn texts(w: &TestArchive) -> Vec<String> {
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    reader
        .messages(&sid("s"), false)
        .unwrap()
        .iter()
        .map(|message| message.text())
        .collect()
}

#[test]
fn each_displayed_message_selects_its_single_statement() {
    let w = test_archive();
    w.store_reading(
        stating(
            "only",
            Route::Live,
            vec![said("a", "first", 1_000), said("b", "second", 2_000)],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    assert_eq!(texts(&w), ["first", "second"]);
    assert_eq!(unselected(&w), 0);
    assert_eq!(
        rows(&w, STATEMENTS),
        [
            json!({"message": "claude-code:a", "input": "only", "chain": 1, "source_start": 10}),
            json!({"message": "claude-code:b", "input": "only", "chain": 1, "source_start": 20}),
        ]
    );
    assert_eq!(
        rows(
            &w,
            "SELECT p.message_id,
                    json_extract(p.text_keys,'$.0') IS b.text_id AS shown_text,t.parse_holds
             FROM message_parse p JOIN message m ON m.statement_pk=p.pk
             JOIN block b ON b.message_pk=m.pk JOIN text t ON t.id=b.text_id
             ORDER BY p.message_id",
        ),
        [
            json!({"message_id":"claude-code:a","shown_text":1,"parse_holds":1}),
            json!({"message_id":"claude-code:b","shown_text":1,"parse_holds":1}),
        ]
    );
}

#[test]
fn both_statements_belong_to_the_message_whichever_came_first() {
    // The capture states the first message with another text and does not
    // state the second.
    let live = || {
        stating(
            "live",
            Route::Live,
            vec![
                said("a", "as the tool wrote it", 1_000),
                said("b", "second", 2_000),
            ],
        )
    };
    let capture = || {
        stating(
            "capture",
            Route::Capture,
            vec![said("a", "as the page showed it", 1_000)],
        )
    };
    let found = |order: [Batch; 2]| {
        let w = test_archive();
        for read in order {
            w.store_reading(read, Some(&SOURCE_RECORD)).unwrap();
        }
        (
            texts(&w),
            rows(&w, SHOWN),
            rows(&w, MEMBERSHIP),
            rows(&w, STATEMENTS),
        )
    };
    let live_first = found([live(), capture()]);
    let capture_first = found([capture(), live()]);
    assert_eq!(live_first, capture_first);
    let (texts, shown, membership, statements) = live_first;
    assert_eq!(texts, ["as the tool wrote it", "second"]);
    assert_eq!(shown.len(), 2);
    assert_eq!(
        membership,
        [
            json!({"message":"claude-code:a","input":"capture","chain":1,
                   "stated_session":"claude-code:s","member":"claude-code:a","shown":0}),
            json!({"message":"claude-code:a","input":"live","chain":1,
                   "stated_session":"claude-code:s","member":"claude-code:a","shown":1}),
            json!({"message":"claude-code:b","input":"live","chain":1,
                   "stated_session":"claude-code:s","member":"claude-code:b","shown":1}),
        ]
    );
    assert_eq!(
        statements
            .iter()
            .map(|row| (row["message"].clone(), row["input"].clone()))
            .collect::<Vec<_>>(),
        [
            (json!("claude-code:a"), json!("capture")),
            (json!("claude-code:a"), json!("live")),
            (json!("claude-code:b"), json!("live")),
        ]
    );
}

/// Records every write to the message, block and tool call rows and to the
/// message statements in `row_write`, from now on.
fn record_row_writes(w: &TestArchive) {
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let conn = crate::archive::open_write(&w.archive.index_db(), 1).unwrap();
    let mut sql = String::from("CREATE TABLE row_write(what TEXT NOT NULL) STRICT;");
    for table in ["message", "block", "tool_call", "message_parse"] {
        for (event, row) in [("INSERT", "new"), ("UPDATE", "new"), ("DELETE", "old")] {
            sql.push_str(&format!(
                "CREATE TRIGGER row_write_{table}_{event} AFTER {event} ON {table} BEGIN
                   INSERT INTO row_write VALUES ('{event} {table} ' || {row}.rowid); END;"
            ));
        }
    }
    conn.execute_batch(&sql).unwrap();
}

fn row_writes(w: &TestArchive) -> Vec<String> {
    rows(w, "SELECT what FROM row_write ORDER BY rowid")
        .iter()
        .map(|row| row["what"].as_str().unwrap().to_owned())
        .collect()
}

/// Replace the parse of the current chain, including all its appends.
fn replace(w: &TestArchive, mut read: Batch) {
    let head = w.head(&read.input.id).unwrap();
    let mut parse = Replacement::new().unwrap();
    parse.push(read.parse.remove(0)).unwrap();
    w.writer
        .replace_chain(read.input, head.chain, head.stored, parse)
        .unwrap();
}

#[test]
fn compaction_completion_keeps_main_session_path_and_exact_sources() {
    use polylogue_model::{FieldGroup, Reference, read::TraceStep};

    let id = |name: &str| MessageId::parse(&format!("claude-code:{name}")).unwrap();
    let mut main = with_call();
    main[1].parent = Some(id("a"));
    main[1].usage.output = Some(2);
    main[1].blocks.push(Block::Text {
        text: "Found the".into(),
    });
    main[2].parent = Some(id("call"));
    let mut original = stating("work-log", Route::Live, main.clone());
    original.parse[0].output.messages[1].end = 26;
    original.parse[0].output.messages[1].response = Some("response-1".into());
    original.parse[0].output.events.push(
        polylogue_model::Event {
            session: Some(sid("s")),
            kind: "active_leaf".into(),
            at: Timestamp::from_unix_ms(4_000),
            at_quality: polylogue_model::TimeQuality::Intrinsic,
            at_precision: Some(polylogue_model::Precision::Instant),
            at_until: None,
            after: Some(id("result")),
            range: Some((90, 99)),
            data: Json::Null,
        }
        .into(),
    );

    let mut complete = main[1].clone();
    complete.session = sid("replay");
    complete.parent = Some(id("replay-root"));
    complete.stop_reason = Some("tool_use".into());
    complete.model = Some("complete-model".into());
    complete.usage.output = Some(11);
    complete.blocks[1] = Block::Text {
        text: "Found the matching record.".into(),
    };

    for (case, kind, promote) in [
        ("extended text", SessionKind::Compaction, true),
        ("extra block", SessionKind::Compaction, true),
        ("parent unstated", SessionKind::Compaction, true),
        ("different text", SessionKind::Compaction, false),
        ("different call", SessionKind::Compaction, false),
        ("different response", SessionKind::Compaction, false),
        ("other work session", SessionKind::Sidechain, false),
    ] {
        let mut original = original.clone();
        if case == "parent unstated" {
            original.parse[0].output.messages[1].message.parent = None;
        }
        let parent = &original.parse[0].output.messages[1].message.parent;
        let mut replay = complete.clone();
        match case {
            "extra block" => {
                replay.blocks[1] = main[1].blocks[1].clone();
                replay.blocks.extend(call_message("call", "c2").blocks);
            }
            "different text" => {
                replay.blocks[1] = Block::Text {
                    text: "Nothing matched.".into(),
                }
            }
            "different call" => {
                replay.blocks[0] = call_message("call", "other-call").blocks.remove(0)
            }
            _ => {}
        }
        let mut root = text_message("replay-root", "replay", Role::User, "Replay context", None);
        root.prompt_kind = None;
        let mut copied_prompt = main[0].clone();
        copied_prompt.session = sid("replay");
        copied_prompt.prompt_kind = None;
        let mut answer = row(60, replay.clone());
        answer.end = 73;
        answer.response = Some(
            if case == "different response" {
                "response-2"
            } else {
                "response-1"
            }
            .into(),
        );
        let mut compaction = batch(
            "compaction-log",
            Route::Live,
            0,
            vec![row(40, root), row(50, copied_prompt), answer],
            &["replay"],
        );
        compaction.parse[0].output.sessions[0].kind = kind;

        for replay_first in [false, true] {
            let w = test_archive();
            let sources = if replay_first {
                [&compaction, &original]
            } else {
                [&original, &compaction]
            };
            for source in sources {
                w.store_reading(source.clone(), Some(&SOURCE_RECORD))
                    .unwrap();
                assert!(w.writer.flush_rows().unwrap().errors.is_empty());
            }
            let check = |promoted, replay_present| {
                w.writer.summarize().unwrap();
                let pool = ReadPool::open(&w.archive).unwrap();
                let read = pool.reader().unwrap();
                let messages = read.messages(&sid("s"), false).unwrap();
                assert_eq!(
                    messages.iter().map(|m| m.id.clone()).collect::<Vec<_>>(),
                    [id("a"), id("call"), id("result")]
                );
                assert_eq!(messages[0].prompt_kind, Some(PromptKind::Prose));
                assert_eq!(&messages[1].parent, parent);
                assert_eq!(read.message_session(&id("call")).unwrap(), Some(sid("s")));
                assert_eq!(
                    read.messages(&sid("replay"), false)
                        .unwrap()
                        .iter()
                        .map(|m| m.id.clone())
                        .collect::<Vec<_>>(),
                    [id("replay-root")]
                );
                assert_eq!(
                    read.query(
                        "SELECT id FROM message WHERE on_active_path=1 ORDER BY id",
                        &[]
                    )
                    .unwrap(),
                    ["a", "call", "result"]
                        .into_iter()
                        .filter(|name| *name != "a" || parent.is_some())
                        .map(|name| json!({"id": id(name)}))
                        .collect::<Vec<_>>()
                );

                let expected = if promoted { &replay } else { &main[1] };
                assert_eq!(
                    messages[1].blocks, expected.blocks,
                    "{case}, replay first={replay_first}"
                );
                assert_eq!(messages[1].stop_reason, expected.stop_reason);
                assert_eq!(messages[1].model, expected.model);
                assert_eq!(messages[1].usage, expected.usage);
                assert_eq!(
                    read.query(
                        "SELECT in_progress FROM message WHERE id='claude-code:call'",
                        &[]
                    )
                    .unwrap(),
                    [json!({"in_progress": if replay_present { 0 } else { 1 }})]
                );

                let pair = read.message_tool_pair(&id("call"), 0).unwrap().unwrap();
                assert_eq!(pair.call.source.source_session, Some(sid("s")));
                assert_eq!(pair.result.unwrap().source.message, Some(id("result")));
                assert_eq!(
                    read.message_tool_pair(&id("call"), 2).unwrap().is_some(),
                    promoted && case == "extra block"
                );

                let trace = read
                    .record_chain(&Reference::Message(id("call")))
                    .unwrap()
                    .unwrap();
                let records: Vec<_> = trace
                    .chain
                    .into_iter()
                    .filter(|step| matches!(step, TraceStep::InputRecord { .. }))
                    .collect();
                let original = TraceStep::InputRecord {
                    input: "work-log".into(),
                    chain: 1,
                    start: 20,
                    end: 26,
                    route: Route::Live,
                    shown: !promoted,
                    stated_message: replay_present.then(|| id("call")),
                    stated_session: replay_present.then(|| sid("s")),
                    field_groups: (promoted && parent.is_some())
                        .then_some(FieldGroup::Parent)
                        .into_iter()
                        .collect(),
                };
                let copy = TraceStep::InputRecord {
                    input: "compaction-log".into(),
                    chain: 1,
                    start: 60,
                    end: 73,
                    route: Route::Live,
                    shown: promoted,
                    stated_message: Some(id("call")),
                    stated_session: Some(sid("replay")),
                    field_groups: Vec::new(),
                };
                if promoted {
                    assert_eq!(records, [copy, original]);
                } else if replay_present {
                    assert_eq!(records, [original, copy]);
                } else {
                    assert_eq!(records, [original]);
                }
            };
            check(promote, true);

            if case == "extended text" {
                let mut rival = replay.clone();
                rival.blocks[1] = Block::Text {
                    text: "Found the older record.".into(),
                };
                let mut rival = batch(
                    "another-compaction",
                    Route::Live,
                    0,
                    vec![row(10, rival)],
                    &["replay"],
                );
                rival.parse[0].output.sessions[0].kind = SessionKind::Compaction;
                w.store_reading(rival.clone(), Some(&SOURCE_RECORD))
                    .unwrap();
                assert!(w.writer.flush_rows().unwrap().errors.is_empty());
                let pool = ReadPool::open(&w.archive).unwrap();
                let messages = pool.reader().unwrap().messages(&sid("s"), false).unwrap();
                assert_eq!(messages[1], main[1]);
                rival.parse[0].output.messages.clear();
                replace(&w, rival);
                check(true, true);
            }

            if promote {
                let mut changed = compaction.clone();
                changed.parse[0].output.messages.pop();
                replace(&w, changed);
                check(false, false);
            }
        }
    }
}

#[test]
fn late_chatgpt_owner_and_retracted_content_keep_exact_field_sources() {
    use polylogue_model::TimeQuality;

    let native = |session: &str| SessionId::parse(&format!("chatgpt:{session}")).unwrap();
    let shared = MessageId::parse("chatgpt:shared").unwrap();
    let reading = |input: &str, session: &str, start: i64, offset: u64, model: Option<&str>| {
        let mut message = said("shared", "identical text", 1_000);
        message.id = shared.clone();
        message.session = native(session);
        message.model = model.map(str::to_owned);
        let mut source = batch(input, Route::Live, 0, Vec::new(), &[]);
        source.input.format = "chatgpt".into();
        let mut record = row(offset, message);
        record.end = offset + 5;
        let mut facts = Session::new(native(session), SessionKind::Main);
        facts.started = Timestamp::from_unix_ms(start);
        facts.started_quality = TimeQuality::Intrinsic;
        source.parse[0].output.messages.push(record);
        source.parse[0].output.sessions.push(facts);
        source
    };
    let first = reading("branch-capture", "branch", 3_000, 20, None);
    let mut original = reading("original-capture", "original", 0, 45, Some("source-model"));
    // A lower-ranked route still supplies the model and the owner evidence.
    original.input.route = Route::Capture;
    let w = test_archive();
    let pool = ReadPool::open(&w.archive).unwrap();
    let shown = |reader: &crate::Reader<'_>, session: &str| {
        assert_eq!(
            reader.message_session(&shared).unwrap(),
            Some(native(session))
        );
        let messages = reader.messages(&native(session), false).unwrap();
        let message = messages
            .into_iter()
            .find(|message| message.id == shared)
            .unwrap();
        assert_eq!(message.text(), "identical text");
        message.model
    };
    let provenance = |reader: &crate::Reader<'_>| {
        reader
            .query(
                "SELECT i.id AS input,chosen.source_start,chosen.source_length,
                (SELECT k.id FROM message_route r JOIN message_parse donor ON donor.pk=r.statement_pk
                       JOIN input_key k ON k.pk=donor.input_pk
                 WHERE r.message_pk=m.pk AND r.field_group='model') AS model_source
             FROM message m JOIN message_parse chosen ON chosen.pk=m.statement_pk
             JOIN input_key i ON i.pk=chosen.input_pk WHERE m.id='chatgpt:shared'",
                &[],
            )
            .unwrap()
    };

    w.store_reading(first.clone(), Some(&[b'b'; 100])).unwrap();
    w.writer.flush().unwrap();
    assert_eq!(shown(&pool.reader().unwrap(), "branch"), None);
    w.store_reading(original, Some(&[b'o'; 100])).unwrap();
    w.writer.flush().unwrap();
    let before = pool.reader().unwrap();
    assert_eq!(shown(&before, "original").as_deref(), Some("source-model"));
    for (name, inherited) in [("original", false), ("branch", true)] {
        let mut sources = Vec::new();
        before
            .select_messages(&native(name), true)
            .unwrap()
            .visit_with_sources(Default::default(), |message, parse| {
                assert_eq!(message.content_hash().unwrap(), parse.blocks.source_version);
                sources.push((message.session, message.model, parse.inherited));
                std::ops::ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(sources, [(native("branch"), None, inherited)]);
    }
    let branch_credit = json!({
        "input":"branch-capture", "source_start":20, "source_length":5, "model_source":"original-capture"
    });
    assert_eq!(
        provenance(&before).as_slice(),
        std::slice::from_ref(&branch_credit)
    );
    let trace = before
        .record_chain(&polylogue_model::Reference::Message(shared.clone()))
        .unwrap()
        .unwrap();
    assert!(matches!(
        &trace.chain[1],
        polylogue_model::read::TraceStep::InputRecord {
            shown: true,
            stated_session: Some(session),
            ..
        } if session == &native("branch")
    ));
    // A fresh copy of the branch beats its original on credit only.
    // The original conversation still owns the node and supplies model.
    let mut copy = reading("another-branch", "branch", 3_000, 65, None);
    w.store_reading(copy.clone(), Some(&[b'x'; 100])).unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    {
        let current = pool.reader().unwrap();
        assert_eq!(shown(&current, "original").as_deref(), Some("source-model"));
        assert_eq!(
            provenance(&current),
            [json!({
                "input":"another-branch", "source_start":65, "source_length":5, "model_source":"original-capture"
            })]
        );
    }
    copy.parse[0].output.messages.clear();
    replace(&w, copy);
    assert_eq!(
        provenance(&pool.reader().unwrap()).as_slice(),
        std::slice::from_ref(&branch_credit)
    );
    let mut branch_without_shared = first;
    branch_without_shared.parse[0].output.messages.clear();
    replace(&w, branch_without_shared);
    let after = pool.reader().unwrap();
    assert_eq!(shown(&after, "original").as_deref(), Some("source-model"));
    assert_eq!(
        provenance(&after),
        [json!({
            "input":"original-capture", "source_start":45, "source_length":5, "model_source":null
        })]
    );
    assert_eq!(provenance(&before), [branch_credit]);
}

#[test]
fn late_parent_of_the_displayed_claim_resolves_in_its_own_conversation() {
    let session = |id: &str| SessionId::parse(&format!("chatgpt:{id}")).unwrap();
    let shared = MessageId::parse("chatgpt:shared").unwrap();
    let parent = MessageId::parse("chatgpt:parent").unwrap();
    let reading = |owner: bool, start: u64, with_parent: bool| {
        let name = if owner { "original" } else { "branch" };
        let route = if owner { Route::Capture } else { Route::Live };
        let mut source = batch(name, route, start, Vec::new(), &[]);
        source.input.format = "chatgpt".into();
        let output = &mut source.parse[0].output;
        let mut facts = Session::new(session(name), SessionKind::Main);
        facts.started = Timestamp::from_unix_ms(if owner { 0 } else { 3_000 });
        facts.started_quality = polylogue_model::TimeQuality::Intrinsic;
        output.sessions.push(facts);
        if start == 0 {
            let mut message = said("shared", "same words", 1_000);
            message.session = session(name);
            message.id = shared.clone();
            message.parent = (!owner).then(|| parent.clone());
            message.model = owner.then(|| "original-model".to_owned());
            let mut record = row(if owner { 45 } else { 20 }, message);
            record.end = record.offset + 5;
            output.messages.push(record);
        }
        if with_parent {
            let mut message = said("parent", "earlier", 500);
            message.session = session("branch");
            message.id = parent.clone();
            output.messages.push(row(110, message));
        }
        source
    };
    let check = |reader: &crate::Reader<'_>, resolved: bool| {
        let messages = reader.messages(&session("original"), false).unwrap();
        let [message] = messages.as_slice() else {
            panic!("expected the shared message")
        };
        assert_eq!(message.id, shared);
        assert_eq!(message.text(), "same words");
        assert_eq!(message.model.as_deref(), Some("original-model"));
        assert_eq!(message.parent, resolved.then(|| parent.clone()));
        assert_eq!(
            reader
                .query(
                    "SELECT i.id AS content, chosen.source_start, chosen.source_length, chosen.session_id AS stated_session,
                    k.id AS model, m.parent_id, p.statement_pk IS NOT NULL AS has_parent_donor
             FROM message m JOIN message_parse chosen ON chosen.pk=m.statement_pk
             JOIN input_key i ON i.pk=chosen.input_pk
             JOIN message_route r ON r.message_pk=m.pk AND r.field_group='model'
             JOIN message_parse donor ON donor.pk=r.statement_pk
             JOIN input_key k ON k.pk=donor.input_pk
             LEFT JOIN message_route p ON p.message_pk=m.pk AND p.field_group='parent'
             WHERE m.id='chatgpt:shared'",
                    &[]
                )
                .unwrap(),
            [
                json!({"content":"branch", "source_start":20, "source_length":5,
                "stated_session":"chatgpt:branch", "model":"original",
                "parent_id":resolved.then_some("chatgpt:parent"), "has_parent_donor":0})
            ]
        );
    };
    for parent_first in [true, false] {
        let w = test_archive();
        let pool = ReadPool::open(&w.archive).unwrap();
        let publish = |batch| {
            w.store_reading(batch, Some(&SOURCE_RECORD)).unwrap();
            assert!(w.writer.flush().unwrap().errors.is_empty());
        };
        publish(reading(false, 0, false));
        if !parent_first {
            publish(reading(true, 0, false));
            check(&pool.reader().unwrap(), false);
        }
        publish(reading(false, 100, true));
        if parent_first {
            publish(reading(true, 0, false));
        }
        let pinned = pool.reader().unwrap();
        check(&pinned, true);
        let reparse = |with_parent| {
            let mut branch = reading(false, 0, with_parent);
            branch.length = 200;
            branch.parse[0].parsed_upto = 200;
            replace(&w, branch);
        };
        reparse(false);
        check(&pool.reader().unwrap(), false);
        check(&pinned, true);
        reparse(true);
        check(&pool.reader().unwrap(), true);

        // An earlier intrinsic start makes both conversations eligible.
        // Without a unique owner the content route supplies placement.
        let mut correction = reading(false, 200, false);
        correction.parse[0].output.sessions[0].started = Timestamp::from_unix_ms(0);
        publish(correction);
        assert_eq!(
            pool.reader().unwrap().message_session(&shared).unwrap(),
            Some(session("branch"))
        );
        // A source recording the copy last gives ownership back to the
        // original conversation, without restating either message.
        let mut copy = reading(false, 300, false);
        copy.parse[0]
            .output
            .copies
            .push(polylogue_model::CopyObservation::Member {
                run: polylogue_model::CopyRun {
                    parent: session("original"),
                    child: session("branch"),
                    mode: polylogue_model::CopyMode::Listed,
                    source: None,
                },
                message: shared.clone(),
                agreeing_blocks: None,
                position: [310, 0],
            });
        publish(copy);
        check(&pool.reader().unwrap(), true);
        check(&pinned, true);
    }
}

#[test]
fn a_joint_export_withdraws_each_conversation_claim_independently() {
    let session = |name: &str| SessionId::parse(&format!("chatgpt:{name}")).unwrap();
    let shared = MessageId::parse("chatgpt:shared").unwrap();
    let reading = |keep: Option<&str>| {
        let mut source = batch("both", Route::Live, 0, Vec::new(), &[]);
        source.input.format = "chatgpt".into();
        let output = &mut source.parse[0].output;
        for (name, start, offset) in [("original", 0, 20), ("branch", 3_000, 45)] {
            let mut header = Session::new(session(name), SessionKind::Main);
            header.started = Timestamp::from_unix_ms(start);
            header.started_quality = polylogue_model::TimeQuality::Intrinsic;
            output.sessions.push(header);
            if keep.is_none_or(|kept| kept == name) {
                let mut message = said("shared", name, 1_000);
                message.id = shared.clone();
                message.session = session(name);
                let mut claim = row(offset, message);
                claim.end = offset + 5;
                output.messages.push(claim);
            }
        }
        source
    };
    let w = test_archive();
    w.store_reading(reading(None), Some(&SOURCE_RECORD))
        .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let pool = ReadPool::open(&w.archive).unwrap();
    let claims = "SELECT session_id,source_start,source_length FROM message_parse
        WHERE message_id='chatgpt:shared' ORDER BY source_start";
    for (name, offset) in [("branch", 45), ("original", 20)] {
        let both = pool.reader().unwrap();
        let sources = [
            json!({"session_id":"chatgpt:original","source_start":20,"source_length":5}),
            json!({"session_id":"chatgpt:branch","source_start":45,"source_length":5}),
        ];
        assert_eq!(both.query(claims, &[]).unwrap(), sources);
        let before = crate::writer::record::record();
        replace(&w, reading(Some(name)));
        let after = crate::writer::record::record();
        assert_eq!(
            after.sessions_composed_whole,
            before.sessions_composed_whole
        );
        assert_eq!(after.composed_messages - before.composed_messages, 1);
        let one = pool.reader().unwrap();
        assert_eq!(one.message_session(&shared).unwrap(), Some(session(name)));
        assert_eq!(one.messages(&session(name), false).unwrap()[0].text(), name);
        assert_eq!(
            one.query(claims, &[]).unwrap(),
            [json!({
                "session_id":format!("chatgpt:{name}"), "source_start":offset,"source_length":5
            })]
        );
        assert_eq!(both.query(claims, &[]).unwrap(), sources);
        replace(&w, reading(None));
        assert_eq!(pool.reader().unwrap().query(claims, &[]).unwrap(), sources);
    }
}

fn joint_export(claims: Vec<MessageRow>) -> Batch {
    let input = polylogue_model::BlobHash::of(&SOURCE_RECORD).to_string();
    let mut source = batch(&input, Route::Export, 0, claims, &[]);
    source.input.format = "chatgpt".into();
    for session in ["chatgpt:original", "chatgpt:branch"] {
        source.parse[0].output.sessions.push(Session::new(
            SessionId::parse(session).unwrap(),
            SessionKind::Main,
        ));
    }
    source
}

fn joint_claim(session: &str, offset: u64, text: Option<&str>) -> MessageRow {
    let mut message = text_message("shared", "s", Role::Assistant, "", None);
    message.id = MessageId::parse("chatgpt:shared").unwrap();
    message.session = SessionId::parse(&format!("chatgpt:{session}")).unwrap();
    message
        .set_time(None, polylogue_model::TimeAccuracy::UNKNOWN)
        .unwrap();
    message.blocks = text
        .into_iter()
        .map(|text| Block::Text { text: text.into() })
        .collect();
    let mut claim = row(offset, message);
    claim.end = offset + 5;
    claim
}

#[test]
fn joint_export_lends_fields_without_changing_the_source_record() {
    use polylogue_model::{Precision, TimeQuality, read::TraceStep};
    let body = joint_claim("original", 10, Some("original answer"));
    let id = &body.message.id;
    let reading = |time: Option<i64>, model: &str| {
        let mut claims = vec![body.clone()];
        if let Some(time) = time {
            let mut supplier = joint_claim("branch", 50, None);
            supplier.message.at = Timestamp::from_unix_ms(time);
            supplier.message.at_quality = TimeQuality::Intrinsic;
            supplier.message.at_precision = Some(Precision::Second);
            supplier.message.model = Some(model.into());
            supplier.message.usage.output = Some(17);
            claims.push(supplier);
        }
        joint_export(claims)
    };
    let w = test_archive();
    let before = record().message_reads;
    w.store_reading(reading(Some(1_000), "first"), Some(&SOURCE_RECORD))
        .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let after = record().message_reads;
    // Selection read each candidate's header. Binding the selected blocks
    // must use the composed fields without reading either header again.
    assert_eq!(after.header_decodes - before.header_decodes, 2);
    assert_eq!(after.prepared_values - before.prepared_values, 1);
    assert_eq!(after.full_values, before.full_values);
    let pool = ReadPool::open(&w.archive).unwrap();
    let check = |reader: &crate::Reader<'_>, time: Option<i64>, model: Option<&str>| {
        let mut expected = body.message.clone();
        if let Some(time) = time {
            expected.at = Timestamp::from_unix_ms(time);
            expected.at_quality = TimeQuality::Intrinsic;
            expected.at_precision = Some(Precision::Second);
            expected.model = model.map(str::to_owned);
            expected.usage.output = Some(17);
        }
        assert_eq!(
            reader.messages(&body.message.session, false).unwrap(),
            [expected]
        );
        let trace = reader
            .record_chain(&polylogue_model::Reference::Message(id.clone()))
            .unwrap()
            .unwrap();
        let ranges: Vec<_> = trace
            .chain
            .into_iter()
            .filter_map(|step| match step {
                TraceStep::InputRecord {
                    start, end, shown, ..
                } => Some((start, end, shown)),
                _ => None,
            })
            .collect();
        let mut sources = vec![(10, 15, true)];
        if time.is_some() {
            sources.push((50, 55, false));
        }
        assert_eq!(ranges, sources);
        let (source, blocks) = reader.message_with_block_selection(id).unwrap().unwrap();
        assert_eq!(source, body.message);
        assert_eq!(source.content_hash().unwrap(), blocks.source_version);
        assert_eq!(
            reader
                .query(
                    "SELECT at FROM message_parse WHERE session_id='chatgpt:original'",
                    &[]
                )
                .unwrap(),
            [json!({"at":null})]
        );
        let groups = reader
            .query(
                "SELECT field_group FROM message_route ORDER BY field_group",
                &[],
            )
            .unwrap();
        if time.is_some() {
            assert_eq!(
                groups,
                ["model", "time", "usage"].map(|field_group| json!({ "field_group": field_group }))
            );
        } else {
            assert!(groups.is_empty());
        }
    };
    let pinned = pool.reader().unwrap();
    check(&pinned, Some(1_000), Some("first"));
    replace(&w, reading(Some(2_000), "second"));
    check(&pool.reader().unwrap(), Some(2_000), Some("second"));
    replace(&w, reading(None, ""));
    check(&pool.reader().unwrap(), None, None);
    check(&pinned, Some(1_000), Some("first"));
}

#[test]
fn joint_export_credits_each_field_to_its_stated_conversation() {
    let reading = |model_from_branch: bool| {
        let mut branch = joint_claim("branch", 30, None);
        let mut sibling = joint_claim("sibling", 60, None);
        let (model, usage) = if model_from_branch {
            (&mut branch, &mut sibling)
        } else {
            (&mut sibling, &mut branch)
        };
        model.message.model = Some("fixture-model".into());
        usage.message.usage.output = Some(17);
        let mut source = joint_export(vec![
            joint_claim("original", 10, Some("answer")),
            branch,
            sibling,
        ]);
        source.parse[0].output.sessions.push(Session::new(
            SessionId::parse("chatgpt:sibling").unwrap(),
            SessionKind::Main,
        ));
        source
    };
    let w = test_archive();
    w.store_reading(reading(true), Some(&SOURCE_RECORD))
        .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let pool = ReadPool::open(&w.archive).unwrap();
    let check = |reader: &crate::Reader<'_>, model_from_branch: bool| {
        use polylogue_model::{FieldGroup, Reference, read::TraceStep};
        let body = joint_claim("original", 10, Some("answer")).message;
        let mut shown = body.clone();
        shown.model = Some("fixture-model".into());
        shown.usage.output = Some(17);
        assert_eq!(reader.messages(&body.session, false).unwrap(), [shown]);
        let card = reader
            .record_chain(&Reference::Message(body.id.clone()))
            .unwrap()
            .unwrap();
        let blob = polylogue_model::BlobHash::of(&SOURCE_RECORD);
        let id = blob.to_string();
        let sources: Vec<_> = card
            .chain
            .iter()
            .filter_map(|step| match step {
                TraceStep::InputRecord {
                    input,
                    chain,
                    start,
                    end,
                    route,
                    shown,
                    stated_message,
                    stated_session,
                    field_groups,
                } => {
                    assert_eq!((input, *chain, *route), (&id, 1, Route::Export));
                    assert_eq!(stated_message.as_ref(), Some(&body.id));
                    Some((
                        stated_session.as_ref().unwrap().to_string(),
                        *start,
                        *end,
                        *shown,
                        field_groups.as_slice(),
                    ))
                }
                _ => None,
            })
            .collect();
        let (branch, sibling) = if model_from_branch {
            (FieldGroup::Model, FieldGroup::Usage)
        } else {
            (FieldGroup::Usage, FieldGroup::Model)
        };
        assert_eq!(
            sources,
            [
                ("chatgpt:original".into(), 10, 15, true, &[][..]),
                (
                    "chatgpt:branch".into(),
                    30,
                    35,
                    false,
                    std::slice::from_ref(&branch)
                ),
                (
                    "chatgpt:sibling".into(),
                    60,
                    65,
                    false,
                    std::slice::from_ref(&sibling)
                ),
            ]
        );
        assert_eq!(
            card.chain
                .iter()
                .filter(|step| matches!(step,
                    TraceStep::StoredBytes { blob: hash, offset: 0, .. } if *hash == blob
                ))
                .count(),
            3
        );
    };
    record_row_writes(&w);
    let pinned = pool.reader().unwrap();
    check(&pinned, true);
    // Only the credits change. Neither the shown values nor their input and chain change.
    replace(&w, reading(false));
    check(&pool.reader().unwrap(), false);
    check(&pinned, true);
    let writes = row_writes(&w);
    assert!(
        !writes.iter().any(|write| write.contains(" block ")),
        "{writes:?}"
    );
}

#[test]
fn joint_export_fields_must_agree_with_the_whole_sparse_union() {
    use polylogue_model::{Reference, bundle::ShownBlocks, read::TraceStep};
    let mut full = joint_claim("original", 10, Some("first")).message;
    full.blocks.push(Block::Text {
        text: "second".into(),
    });
    let partial = |ordinal: usize| {
        let mut claim = row(10, full.clone());
        claim.end = 15;
        claim.message.blocks = vec![full.blocks[ordinal].clone()];
        claim.attributes.block_selection = Some(ShownBlocks {
            source_version: full.content_hash().unwrap(),
            block_count: 2,
            block_ordinals: vec![ordinal as u64],
        });
        claim
    };
    let mut supplier = joint_claim("branch", 50, Some("first"));
    supplier.message.model = Some("short-only".into());
    supplier.message.usage.output = Some(1);
    let export = joint_export(vec![partial(1), supplier.clone()]);
    let mut capture = batch("capture", Route::Capture, 0, vec![partial(0)], &[]);
    capture.input.format = "browser-capture".into();
    capture.parse[0]
        .output
        .sessions
        .push(Session::new(full.session.clone(), SessionKind::Main));
    let w = test_archive();
    w.store_reading(capture, Some(&[b'c'; 100])).unwrap();
    w.store_reading(export, Some(&SOURCE_RECORD)).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let pool = ReadPool::open(&w.archive).unwrap();
    let pinned = pool.reader().unwrap();
    assert_eq!(
        pinned.messages(&full.session, false).unwrap().as_slice(),
        std::slice::from_ref(&full)
    );
    let trace = pinned
        .record_chain(&Reference::parse("block:chatgpt:shared#1").unwrap())
        .unwrap()
        .unwrap();
    assert!(
        trace
            .missing
            .iter()
            .any(|item| item == "per-block origins for sparse content")
    );
    assert!(!trace.chain.iter().any(|step| matches!(
        step, TraceStep::InputRecord { field_groups, .. } if !field_groups.is_empty()
    )));
    // The same-session exception for finished text must compare both
    // recovered text blocks too, even if the first fragment agrees.
    let mut short = joint_claim("original", 10, Some("first"));
    short.message.model = Some("short-finished".into());
    short.message.stop_reason = Some("end_turn".into());
    let mut other = batch("other", Route::Recorded, 0, vec![short], &[]);
    other.input.format = "chatgpt".into();
    w.store_reading(other, Some(&[b'o'; 100])).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    assert_eq!(
        pool.reader()
            .unwrap()
            .messages(&full.session, false)
            .unwrap()
            .as_slice(),
        std::slice::from_ref(&full)
    );
    supplier.message.blocks.clone_from(&full.blocks);
    replace(&w, joint_export(vec![partial(1), supplier.clone()]));
    let mut expected = full.clone();
    expected.model = supplier.message.model;
    expected.usage = supplier.message.usage;
    assert_eq!(
        pool.reader()
            .unwrap()
            .messages(&full.session, false)
            .unwrap(),
        [expected]
    );
    // Removing the second fragment leaves a hole. The shorter complete
    // message can no longer supply usage to this partial version.
    let mut shorter = joint_claim("branch", 50, Some("first"));
    shorter.message.usage.output = Some(1);
    replace(&w, joint_export(vec![shorter]));
    let now = pool.reader().unwrap();
    assert_eq!(
        now.messages(&full.session, false).unwrap()[0].usage.output,
        None
    );
    let fragment = partial(0);
    assert_eq!(
        now.message_with_block_selection(&full.id).unwrap().unwrap(),
        (
            fragment.message,
            fragment.attributes.block_selection.unwrap()
        )
    );
    replace(&w, joint_export(vec![partial(1)]));
    assert_eq!(
        pool.reader()
            .unwrap()
            .messages(&full.session, false)
            .unwrap(),
        [full]
    );
}

fn with_call() -> Vec<Message> {
    let mut call = call_message("call", "c1");
    call.at = Timestamp::from_unix_ms(2_000);
    let mut result = text_message("result", "s", Role::User, "", None);
    result.at = Timestamp::from_unix_ms(3_000);
    result.blocks = vec![Block::ToolResult {
        reported_duration_ms: None,
        call_id: Some("c1".into()),
        outcome: ToolOutcome::Ok,
        output: Some("done".into()),
        data: None,
        attachments: Vec::new(),
    }];
    vec![said("a", "first", 1_000), call, result]
}

#[test]
fn a_parse_replaced_by_the_same_statements_writes_no_message_row() {
    let w = test_archive();
    w.store_reading(
        stating("chain", Route::Live, with_call()),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.store_reading(
        stating("other", Route::Capture, vec![said("a", "first", 1_000)]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    let before = (rows(&w, SHOWN), rows(&w, MEMBERSHIP), rows(&w, STATEMENTS));
    let groups = rows(&w, "SELECT count(*) AS n FROM content_group");
    record_row_writes(&w);

    replace(&w, stating("chain", Route::Live, with_call()));
    assert_eq!(row_writes(&w), Vec::<String>::new());
    assert_eq!(
        (rows(&w, SHOWN), rows(&w, MEMBERSHIP), rows(&w, STATEMENTS)),
        before
    );
    // The replacement's content was stored already: nothing is stored twice.
    assert_eq!(rows(&w, "SELECT count(*) AS n FROM content_group"), groups);
}

#[test]
fn a_replaced_chain_keeps_only_the_messages_its_new_parse_states() {
    let w = test_archive();
    w.store_reading(
        stating(
            "chain",
            Route::Live,
            vec![
                said("kept", "kept", 1_000),
                said("dropped", "dropped", 2_000),
                said("changed", "before", 3_000),
                said("shared", "shared", 4_000),
            ],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.store_reading(
        stating("other", Route::Live, vec![said("shared", "shared", 4_000)]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    let kept_row = rows(&w, "SELECT pk FROM message WHERE id='claude-code:kept'")[0]["pk"].clone();
    record_row_writes(&w);

    // The new parse states `kept` as before and `changed` with another
    // text, and no longer states `dropped` or `shared`.
    replace(
        &w,
        stating(
            "chain",
            Route::Live,
            vec![said("kept", "kept", 1_000), {
                let mut changed = said("changed", "after", 3_000);
                changed.at = Timestamp::from_unix_ms(3_000);
                changed
            }],
        ),
    );
    // The replacement placed `changed` second, where `dropped` was.
    assert_eq!(texts(&w), ["kept", "after", "shared"]);
    assert_eq!(
        rows(&w, STATEMENTS)
            .iter()
            .map(|row| (row["message"].clone(), row["input"].clone()))
            .collect::<Vec<_>>(),
        [
            (json!("claude-code:changed"), json!("chain")),
            (json!("claude-code:kept"), json!("chain")),
            (json!("claude-code:shared"), json!("other")),
        ]
    );
    assert_eq!(unselected(&w), 0);
    // The message stated again unchanged was not written.
    let writes = row_writes(&w);
    let kept = format!("message {kept_row}");
    assert!(
        !writes.iter().any(|write| write.ends_with(&kept)),
        "{writes:?}"
    );
}

#[test]
fn a_content_named_message_a_rewrite_dropped_is_not_shown_whichever_chain_is_parsed_first() {
    // The file's first contents state a message named by its content; the
    // rewrite, a new chain of the same input, no longer holds it.
    let gone = || polylogue_model::MessageRow {
        id_kind: polylogue_model::IdKind::Content,
        ..row(10, said("s~user-00-0", "dropped by the rewrite", 1_000))
    };
    let found = |rewrite_first: bool| {
        let w = test_archive();
        let first = batch(
            "file",
            Route::Live,
            0,
            vec![gone(), row(20, said("kept", "kept", 2_000))],
            &["s"],
        );
        let first = w.commit_source(first, &[b'a'; 100]).unwrap();
        let mut second = batch(
            "file",
            Route::Live,
            0,
            vec![row(10, said("kept", "kept", 2_000))],
            &["s"],
        );
        second.change = Change::Rewritten;
        let second = w.commit_source(second, &[b'b'; 100]).unwrap();
        let order = if rewrite_first {
            [second, first]
        } else {
            [first, second]
        };
        for part in order {
            w.writer.send(part).unwrap();
            assert!(w.writer.flush().unwrap().errors.is_empty());
        }
        assert!(
            rows(
                &w,
                "SELECT message_id FROM current_message_parse WHERE message_id='claude-code:s~user-00-0'"
            )
            .is_empty()
        );
        (
            texts(&w),
            rows(&w, SHOWN),
            rows(&w, MEMBERSHIP),
            rows(&w, STATEMENTS),
        )
    };
    let in_order = found(false);
    assert_eq!(in_order, found(true));
    let (texts, _, membership, statements) = in_order;
    assert_eq!(texts, ["kept"]);
    assert_eq!(
        membership,
        [
            json!({"message":"claude-code:kept","input":"file","chain":1,
                   "stated_session":"claude-code:s","member":"claude-code:kept","shown":0}),
            json!({"message":"claude-code:kept","input":"file","chain":2,
                   "stated_session":"claude-code:s","member":"claude-code:kept","shown":1}),
            json!({"message":"claude-code:s~user-00-0","input":"file","chain":1,
                   "stated_session":"claude-code:s","member":null,"shown":0}),
        ]
    );
    assert_eq!(statements.len(), 3);
}

/// The same with another input still stating the dropped message, so it
/// stays shown: the dropped chain's statement belongs to no row, whether it
/// arrives before or after the rewrite, even when it states exactly what
/// the shown statement states.
#[test]
fn a_statement_a_rewrite_dropped_joins_no_row_beside_a_surviving_supplier_in_either_order() {
    let gone = || polylogue_model::MessageRow {
        id_kind: polylogue_model::IdKind::Content,
        ..row(10, said("s~user-00-0", "dropped by the rewrite", 1_000))
    };
    let found = |rewrite_first: bool| {
        let w = test_archive();
        let supplier = batch("a-supplier", Route::Live, 0, vec![gone()], &["s"]);
        let supplier = w.commit_source(supplier, &[b'c'; 100]).unwrap();
        w.writer.send(supplier).unwrap();
        assert!(w.writer.flush().unwrap().errors.is_empty());
        let first = batch(
            "file",
            Route::Live,
            0,
            vec![gone(), row(20, said("kept", "kept", 2_000))],
            &["s"],
        );
        let first = w.commit_source(first, &[b'a'; 100]).unwrap();
        let mut second = batch(
            "file",
            Route::Live,
            0,
            vec![row(10, said("kept", "kept", 2_000))],
            &["s"],
        );
        second.change = Change::Rewritten;
        let second = w.commit_source(second, &[b'b'; 100]).unwrap();
        let order = if rewrite_first {
            [second, first]
        } else {
            [first, second]
        };
        for part in order {
            w.writer.send(part).unwrap();
            assert!(w.writer.flush().unwrap().errors.is_empty());
        }
        (texts(&w), rows(&w, SHOWN), rows(&w, MEMBERSHIP))
    };
    let in_order = found(false);
    assert_eq!(in_order, found(true));
    let (_, _, membership) = in_order;
    assert!(
        membership
            .iter()
            .any(|m| m["message"] == "claude-code:s~user-00-0"
                && m["input"] == "file"
                && m["member"].is_null()),
        "{membership:?}"
    );
}

/// A capture log restating whole conversations, in two records: the first
/// states `a` and `b`, the second states them again with `c` after them.
fn restating_records() -> Batch {
    let step = |range: std::ops::Range<u64>, rows: Vec<MessageRow>, at_end: bool| {
        let mut step = ParsePart::new(
            Output {
                sessions: vec![Session::new(sid("s"), SessionKind::Main)],
                messages: rows,
                ..Output::default()
            },
            counts(1),
            range,
            at_end,
        );
        step.repeats_whole_conversations = true;
        step.parse_version = "synthetic=1".into();
        step
    };
    let mut read = batch("log", Route::Capture, 0, Vec::new(), &["s"]);
    read.parse = vec![
        step(
            0..50,
            vec![
                row(10, said("a", "first", 1_000)),
                row(20, said("b", "second", 2_000)),
            ],
            false,
        ),
        step(
            50..100,
            vec![
                row(60, said("a", "first", 1_000)),
                row(70, said("b", "second", 2_000)),
                row(80, said("c", "third", 3_000)),
            ],
            true,
        ),
    ];
    read
}

#[test]
fn a_restating_chain_replaced_by_the_same_records_composes_only_what_it_states() {
    let w = test_archive();
    let receipt = w
        .store_reading(restating_records(), Some(&SOURCE_RECORD))
        .unwrap();
    // Another input states one more message of the session.
    w.store_reading(
        stating("other", Route::Live, vec![said("d", "fourth", 4_000)]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let before = (rows(&w, SHOWN), rows(&w, STATEMENTS));
    assert_eq!(texts(&w), ["first", "second", "third", "fourth"]);

    // Each message is stated twice on the way: the replacement's first
    // statement of `a` differs from the one the parse before ends with, its
    // last one does not. So the session is not composed whole: `a` and
    // `b`, whose statements moved on the way, are composed again; `c`,
    // stated once as before, and the other input's `d` are not.
    let again = restating_records();
    let mut parse = Replacement::new().unwrap();
    for step in again.parse {
        parse.push(step).unwrap();
    }
    let composed = || crate::writer::record::record().messages;
    let before_composed = composed();
    w.writer
        .replace_chain(again.input, receipt.chain, receipt.length, parse)
        .unwrap();
    assert_eq!(composed() - before_composed, 2);
    assert_eq!((rows(&w, SHOWN), rows(&w, STATEMENTS)), before);
}

#[test]
fn overlapping_routes_reduce_only_the_id_whose_votes_or_content_changed() {
    let w = test_archive();
    let claim = |id: &str, text: &str, at| {
        let mut message = said(id, text, at);
        message.parent = match id {
            "b" => Some(MessageId::parse("claude-code:a").unwrap()),
            "c" => Some(MessageId::parse("claude-code:b").unwrap()),
            _ => None,
        };
        message
    };
    let live = |text| {
        stating(
            "live",
            Route::Live,
            vec![
                claim("a", "first", 1_000),
                claim("b", text, 2_000),
                claim("c", "last", 3_000),
            ],
        )
    };
    w.store_reading(live("middle"), Some(&SOURCE_RECORD))
        .unwrap();
    // Distinct versions of three IDs. No statement changes membership
    // or contributes a new parent, including the second route to each ID.
    for (start, id, at) in [(0, "a", 1_000), (100, "b", 2_000), (200, "c", 3_000)] {
        let before = crate::writer::record::record();
        let capture = batch(
            "capture",
            Route::Capture,
            start,
            vec![row(start + 10, claim(id, "other version", at))],
            &["s"],
        );
        w.store_reading(capture, Some(&SOURCE_RECORD)).unwrap();
        assert!(w.writer.flush().unwrap().errors.is_empty());
        let after = crate::writer::record::record();
        assert_eq!(after.messages - before.messages, 1);
        assert_eq!(after.composed_messages - before.composed_messages, 1);
        assert_eq!(
            after.sessions_composed_whole,
            before.sessions_composed_whole
        );
    }
    let before = crate::writer::record::record();
    replace(&w, live("corrected"));
    let after = crate::writer::record::record();
    assert_eq!(after.messages - before.messages, 1);
    assert_eq!(after.composed_messages - before.composed_messages, 1);
    assert_eq!(
        after.sessions_composed_whole,
        before.sessions_composed_whole
    );
    assert_eq!(texts(&w), ["first", "corrected", "last"]);
    assert_eq!(rows(&w, STATEMENTS).len(), 6);

    // Withdrawing the third statement from capture leaves the same edge on
    // the live route. The competing versions of a and b stay untouched.
    let mut capture = batch(
        "capture",
        Route::Capture,
        0,
        vec![
            row(10, claim("a", "other version", 1_000)),
            row(110, claim("b", "other version", 2_000)),
        ],
        &["s"],
    );
    capture.length = 300;
    capture.parse[0].parsed_upto = 300;
    let before = crate::writer::record::record();
    replace(&w, capture);
    let after = crate::writer::record::record();
    assert_eq!(after.composed_messages - before.composed_messages, 1);
    assert_eq!(
        after.sessions_composed_whole,
        before.sessions_composed_whole
    );
    assert_eq!(rows(&w, STATEMENTS).len(), 5);
    assert_eq!(texts(&w), ["first", "corrected", "last"]);
}

#[test]
fn replacement_changes_one_message_in_an_unshared_session() {
    let w = test_archive();
    let reading = |middle: &str| {
        stating(
            "chain",
            Route::Live,
            vec![
                said("a", "first", 1_000),
                said("b", middle, 2_000),
                said("c", "third", 3_000),
            ],
        )
    };
    w.store_reading(reading("middle"), Some(&SOURCE_RECORD))
        .unwrap();
    w.writer.summarize().unwrap();
    let ranges = rows(&w, STATEMENTS);
    let composed = crate::writer::record::record().messages;

    replace(&w, reading("corrected"));

    assert_eq!(crate::writer::record::record().messages - composed, 1);
    assert_eq!(texts(&w), ["first", "corrected", "third"]);
    assert_eq!(rows(&w, STATEMENTS), ranges);
    w.writer.summarize().unwrap();
    assert_eq!(texts(&w), ["first", "corrected", "third"]);
}

#[test]
fn successive_corrections_and_withdrawals_keep_only_the_last_claims() {
    let w = test_archive();
    let make = |input, body: Option<&str>, offset| {
        let mut read = stating(
            input,
            Route::Live,
            body.into_iter().map(|text| said("a", text, 1000)).collect(),
        );
        read.parse[0].parse_version = format!("synthetic={offset}");
        if let Some(message) = read.parse[0].output.messages.first_mut() {
            message
                .message
                .blocks
                .push(message.message.blocks[0].clone());
            message.offset = offset;
            message.end = offset + 3;
            read.parse[0].output.events.push(
                Event {
                    session: Some(sid("s")),
                    kind: "marker".into(),
                    at: None,
                    at_quality: polylogue_model::TimeQuality::Unknown,
                    at_precision: None,
                    at_until: None,
                    after: Some(MessageId::parse("claude-code:a").unwrap()),
                    range: Some((offset + 4, offset + 5)),
                    data: Json::Null,
                }
                .into(),
            );
        }
        read
    };
    let owner = w
        .store_reading(make("owner", Some("original"), 1), Some(&SOURCE_RECORD))
        .unwrap();
    let second = w
        .commit_source(make("second", Some("different"), 15), &SOURCE_RECORD)
        .unwrap();
    let third = w
        .commit_source(make("third", Some("different"), 25), &SOURCE_RECORD)
        .unwrap();
    w.writer.flush_rows().unwrap();
    let before = record();
    for step in [
        second,
        third,
        make("owner", Some("temporary"), 35).into_parsed(&owner),
        make("owner", None, 0).into_parsed(&owner),
        make("owner", Some("final"), 45).into_parsed(&owner),
    ] {
        commit_unit(&w.writer, step).unwrap();
    }
    let report = w.writer.flush_rows().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    let after = record();
    assert_eq!(
        after.composed_messages - before.composed_messages,
        after.batches - before.batches
    );
    assert_eq!(
        rows(
            &w,
            "SELECT i.id, p.source_start FROM message_parse p JOIN input_key i ON i.pk=p.input_pk ORDER BY i.id"
        ),
        [
            json!({"id":"owner", "source_start":45}),
            json!({"id":"second","source_start":15}),
            json!({"id":"third","source_start":25})
        ]
    );
    assert_eq!(
        rows(
            &w,
            "SELECT i.id, p.source_start FROM event_parse p JOIN input_key i ON i.pk=p.input_pk ORDER BY i.id"
        ),
        [
            json!({"id":"owner", "source_start":49}),
            json!({"id":"second","source_start":19}),
            json!({"id":"third","source_start":29})
        ]
    );
    assert_eq!(
        rows(
            &w,
            "SELECT count(*) AS pieces FROM (SELECT DISTINCT content_group, content_start FROM message_parse)"
        ),
        [json!({"pieces":2})]
    );
    assert_eq!(
        super::reparse::text_storage(&w),
        json!([{"texts":0,"wrong_owner_counts":0}])
    );
    replace(&w, make("second", None, 0));
    replace(&w, make("third", None, 0));
    assert_eq!(texts(&w), ["final\n\nfinal"]);
    assert_eq!(
        super::reparse::text_storage(&w),
        json!([{"texts":0,"wrong_owner_counts":0}])
    );
    assert_eq!(
        rows(
            &w,
            "SELECT p.source_start FROM event e JOIN event_parse p ON p.pk=e.statement_pk"
        ),
        [json!({"source_start":49})]
    );
}

#[test]
fn joined_resets_withdraw_the_same_competing_statements_as_separate_batches() {
    use crate::fault::{self, Action};
    use crate::staging::PreparedBatch;

    let competing = |messages| {
        let mut batch = stating("capture", Route::Capture, messages);
        let output = &mut batch.parse[0].output;
        output.events = output
            .messages
            .iter()
            .map(|message| {
                Event {
                    session: Some(sid("s")),
                    kind: "marker".into(),
                    at: None,
                    at_quality: polylogue_model::TimeQuality::Unknown,
                    at_precision: None,
                    at_until: None,
                    after: Some(message.message.id.clone()),
                    range: Some((message.offset + 1, message.offset + 2)),
                    data: Json::Null,
                }
                .into()
            })
            .collect();
        batch
    };
    let statement = |id, text| {
        let mut message = said(id, text, 1_000);
        message.blocks.push(message.blocks[0].clone());
        message
    };
    let (first, last) = {
        let mut first = competing(vec![statement("a", "restated"), statement("b", "new")]);
        let mut last = competing(Vec::new());
        for (batch, version) in [(&mut first, "synthetic=2"), (&mut last, "synthetic=3")] {
            batch.parse[0].parse_version = version.into();
        }
        (first, last)
    };
    let setup = || {
        let w = test_archive();
        w.store_reading(
            stating(
                "live",
                Route::Live,
                vec![said("a", "first", 1_000), said("b", "second", 1_000)],
            ),
            Some(&SOURCE_RECORD),
        )
        .unwrap();
        w.store_reading(
            competing(vec![statement("a", "restated")]),
            Some(&[b'c'; 100]),
        )
        .unwrap();
        assert_eq!(unselected(&w), 1);
        w
    };
    let write = |w: &TestArchive, batches: &[Batch]| {
        let head = w.head("capture").unwrap();
        w.writer
            .store_group(
                batches
                    .iter()
                    .cloned()
                    .map(|mut batch| {
                        batch.change = Change::Reparse { chain: head.chain };
                        batch.observation = None;
                        batch.length = head.stored;
                        PreparedBatch::new(batch, Vec::new())
                    })
                    .collect(),
            )
            .unwrap()
    };
    let check = |w: &TestArchive, version, competing_count| {
        assert_eq!(texts(w), ["first", "second"]);
        assert_eq!(
            rows(
                w,
                "SELECT p.parser_version FROM parse_state p JOIN input_key i ON i.pk=p.input_pk
                 WHERE i.id='capture'",
            ),
            [json!({"parser_version":version})]
        );
        assert_eq!(unselected(w), competing_count);
        assert_eq!(
            rows(w, "SELECT count(*) AS n FROM event_parse"),
            [json!({"n":competing_count})]
        );
        assert_eq!(
            rows(w, "SELECT parse_holds FROM text ORDER BY parse_holds"),
            vec![json!({"parse_holds":1}); 2 + competing_count]
        );
        assert_eq!(
            super::reparse::text_storage(w),
            json!([{"texts":0,"wrong_owner_counts":0}])
        );
        assert_eq!(
            w.archive
                .stored_chain("capture", 1, 100)
                .unwrap()
                .read_range(&w.archive.blobs().unwrap(), 0, 100)
                .unwrap(),
            [b'c'; 100]
        );
    };

    let separate = setup();
    for batch in [&first, &last] {
        write(&separate, std::slice::from_ref(batch))
            .pop()
            .unwrap()
            .unwrap();
    }
    check(&separate, "synthetic=3", 0);

    let joined = setup();
    let replacements = [first, last];
    fault::arm("write.index_commit", "", Action::Record, 0, 3);
    let before = record().batches;
    let answers = write(&joined, &replacements);
    let units = fault::recorded("write.index_commit").len();
    fault::clear();
    assert_eq!(answers.len(), 2);
    assert!(answers.into_iter().all(|answer| answer.is_ok()));
    assert_eq!(units, 2, "each reset was admitted once");
    assert_eq!(
        record().batches - before,
        1,
        "both resets published together"
    );
    check(&joined, "synthetic=3", 0);
    assert_eq!(rows(&joined, STATEMENTS), rows(&separate, STATEMENTS));

    let rolled_back = setup();
    fault::arm("write.batch_commit", "", Action::Fail, 0, 1);
    let answers = write(&rolled_back, &replacements);
    fault::clear();
    assert_eq!(answers.len(), 2);
    assert!(answers.into_iter().all(|answer| {
        answer
            .unwrap_err()
            .to_string()
            .contains("write.batch_commit")
    }));
    check(&rolled_back, "synthetic=1", 1);

    let retried = setup();
    // Refuse the second reset after it withdrew its competing statements.
    // It cannot be separated from the batch holding the first reset: both
    // roll back, the first answered as stale, and both apply when retried.
    fault::arm("write.unit_rows", "", Action::Refuse, 1, 1);
    let mut answers = write(&retried, &replacements).into_iter();
    fault::clear();
    let beside = answers.next().unwrap().unwrap_err();
    assert_eq!(
        polylogue_model::HasCause::code(&beside),
        polylogue_model::Code::Stale,
        "{beside}"
    );
    assert!(
        answers
            .next()
            .unwrap()
            .unwrap_err()
            .to_string()
            .contains("injected refusal")
    );
    assert!(answers.next().is_none());
    check(&retried, "synthetic=1", 1);
    assert!(
        write(&retried, &replacements)
            .into_iter()
            .all(|answer| answer.is_ok())
    );
    check(&retried, "synthetic=3", 0);
}

#[test]
fn statement_holds_follow_successful_units_and_live_appends() {
    use crate::fault::{self, Action};

    let w = test_archive();
    let live = stating("live", Route::Live, vec![said("a", "shown", 1_000)]);
    w.store_reading(live, Some(&SOURCE_RECORD)).unwrap();
    let competing = |input, text| {
        let mut message = said("a", text, 1_000);
        message.blocks.push(message.blocks[0].clone());
        stating(input, Route::Capture, vec![message])
    };
    let receipt = w
        .store_reading(competing("rejected", "kept"), Some(&SOURCE_RECORD))
        .unwrap();
    let first = w
        .commit_source(competing("first", "shared"), &SOURCE_RECORD)
        .unwrap();
    let mut rejected = competing("rejected", "rolled back").into_parsed(&receipt);
    rejected.parse[0].parse_version = "synthetic=2".into();
    let last = w
        .commit_source(competing("last", "shared"), &SOURCE_RECORD)
        .unwrap();
    w.writer.flush_rows().unwrap();

    let first_again = w
        .commit_source(competing("first", "shared"), &SOURCE_RECORD)
        .unwrap();
    let group = [first, rejected, last]
        .into_iter()
        .map(|batch| crate::staging::PreparedBatch::new(batch, Vec::new()))
        .collect();
    // Only the middle unit is refused after writing its statements. It
    // rolls back the batch the first unit joined; the first is answered as
    // stale and read again, as catch-up does, and the last begins a batch.
    fault::arm("write.unit_rows", "rejected", Action::Refuse, 0, 1);
    let before = record().batches;
    let mut answers = w.writer.store_group(group).unwrap().into_iter();
    fault::clear();
    let beside = answers.next().unwrap().unwrap_err();
    assert_eq!(
        polylogue_model::HasCause::code(&beside),
        polylogue_model::Code::Stale,
        "{beside}"
    );
    let error = answers.next().unwrap().unwrap_err();
    assert!(error.to_string().contains("injected refusal"), "{error}");
    answers.next().unwrap().unwrap();
    assert!(answers.next().is_none());
    let again = vec![crate::staging::PreparedBatch::new(first_again, Vec::new())];
    for answer in w.writer.store_group(again).unwrap() {
        answer.unwrap();
    }
    w.writer.flush_rows().unwrap();
    assert_eq!(record().batches - before, 2);
    let counts = |expected| {
        assert_eq!(
            super::reparse::text_storage(&w),
            json!([{"texts":0,"wrong_owner_counts":0}])
        );
        assert_eq!(
            rows(&w, "SELECT parse_holds FROM text ORDER BY parse_holds"),
            expected
        );
    };
    // The main statement holds its text once, as does each of the other
    // statements even when two positions use the same text.
    counts(vec![
        json!({"parse_holds":1}),
        json!({"parse_holds":1}),
        json!({"parse_holds":2}),
    ]);
    assert_eq!(texts(&w), ["shown"]);
    replace(&w, stating("rejected", Route::Capture, Vec::new()));

    let mut appended = batch(
        "first",
        Route::Capture,
        100,
        vec![row(110, said("a", "appended", 2_000))],
        &["s"],
    );
    appended.parse[0].repeats_whole_conversations = true;
    w.store_reading(appended, Some(&[b'a'; 100])).unwrap();
    counts(vec![
        json!({"parse_holds":1}),
        json!({"parse_holds":1}),
        json!({"parse_holds":1}),
    ]);
    replace(&w, stating("last", Route::Capture, Vec::new()));
    counts(vec![json!({"parse_holds":1}), json!({"parse_holds":1})]);
    replace(&w, stating("live", Route::Live, Vec::new()));
    counts(vec![json!({"parse_holds":1})]);
    assert_eq!(texts(&w), ["appended"]);
}

/// The best content source and the source which orders the messages can
/// be different even when both state exactly the same complete bodies.
#[test]
fn equal_content_changes_selection_without_losing_statement_membership() {
    let earlier = input_sorting_before("a", "z");
    let reading = |input: &str, names: [&str; 2]| {
        let mut read = stating(
            input,
            Route::Live,
            names
                .into_iter()
                .map(|name| said(name, name, 1_000))
                .collect(),
        );
        for row in &mut read.parse[0].output.messages {
            row.end = row.offset + if input == "a" { 3 } else { 5 };
            row.response = Some(format!("{input}-{}", row.message.id));
        }
        read
    };
    for reverse in [false, true] {
        let w = test_archive();
        let mut sources = [reading("a", ["x", "y"]), reading(&earlier, ["y", "x"])];
        if reverse {
            sources.reverse();
        }
        for (n, source) in sources.into_iter().enumerate() {
            w.store_reading(source, Some(&SOURCE_RECORD)).unwrap();
            assert!(w.writer.flush_rows().unwrap().errors.is_empty());
            if reverse && n == 0 {
                assert_eq!(
                    rows(&w, MEMBERSHIP),
                    [
                        json!({"message":"claude-code:x","input":earlier,"chain":1,
                               "stated_session":"claude-code:s","member":"claude-code:x","shown":1}),
                        json!({"message":"claude-code:y","input":earlier,"chain":1,
                               "stated_session":"claude-code:s","member":"claude-code:y","shown":1}),
                    ]
                );
            }
        }
        assert_eq!(texts(&w), ["y", "x"]);
        assert_eq!(
            rows(
                &w,
                "SELECT m.id,i.id AS selected,chosen.source_start,chosen.source_length,
                        j.id AS other,other.source_start AS other_start,
                        other.source_length AS other_length,
                        other.hash=chosen.hash AS equal_value,
                        json_extract(other.text_keys,'$.0') IS b.text_id AS other_text,
                        json_extract(chosen.text_keys,'$.0') IS b.text_id AS selected_text,
                        t.parse_holds
                 FROM message m JOIN message_parse chosen ON chosen.pk=m.statement_pk
                 JOIN input_key i ON i.pk=chosen.input_pk
                 JOIN message_parse other ON other.message_pk=m.pk AND other.pk<>chosen.pk
                 JOIN input_key j ON j.pk=other.input_pk
                 JOIN block b ON b.message_pk=m.pk JOIN text t ON t.id=b.text_id ORDER BY m.id"
            ),
            [
                json!({"id":"claude-code:x","selected":"a","source_start":10,"source_length":3,
                       "other":earlier,"other_start":20,"other_length":5,"equal_value":1,
                       "other_text":1,"selected_text":1,"parse_holds":2}),
                json!({"id":"claude-code:y","selected":"a","source_start":20,"source_length":3,
                       "other":earlier,"other_start":10,"other_length":5,"equal_value":1,
                       "other_text":1,"selected_text":1,"parse_holds":2}),
            ]
        );

        assert!(
            rows(
                &w,
                "SELECT 1 FROM message_parse p JOIN input_key i ON i.pk=p.input_pk
             WHERE p.response_key IS NOT (i.id || '-' || p.message_id)"
            )
            .is_empty()
        );

        // The latest chain of the same input supersedes its order
        // statement. Treating it as an independent repeat would keep y first.
        let mut rewrite = reading(&earlier, ["x", "y"]);
        rewrite.change = Change::Rewritten;
        w.store_reading(rewrite, Some(&[b'w'; 100])).unwrap();
        assert!(w.writer.flush_rows().unwrap().errors.is_empty());
        assert_eq!(texts(&w), ["x", "y"]);
        assert_eq!(rows(&w, STATEMENTS).len(), 6);
    }
}

#[cfg(feature = "faults")]
#[test]
fn a_failed_publication_preserves_statement_selection_and_text_holds() {
    use crate::fault::{self, Action};
    let w = test_archive();
    w.store_reading(stating("z", Route::Live, with_call()), Some(&SOURCE_RECORD))
        .unwrap();
    let next = w
        .commit_source(stating("a", Route::Live, with_call()), &SOURCE_RECORD)
        .unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    let before = rows(&w, SHOWN);
    let claims = rows(&w, MEMBERSHIP);
    let head = w.head("a").unwrap();
    fault::arm("write.batch_commit", "", Action::Fail, 0, 1);
    w.writer.send(next.clone()).unwrap();
    let report = w.writer.flush_rows().unwrap();
    assert_eq!(fault::recorded("write.batch_commit").len(), 1);
    fault::clear();
    assert_eq!(report.errors.len(), 1);
    assert!(
        report.errors[0].message.contains("write.batch_commit"),
        "{report:?}"
    );
    assert_eq!(rows(&w, MEMBERSHIP), claims);
    assert_eq!(retained_bytes(&w, "a"), SOURCE_RECORD);
    assert_eq!(rows(&w, SHOWN), before);
    assert_eq!(unselected(&w), 0);
    assert_eq!(
        super::reparse::text_storage(&w),
        json!([{"texts":0,"wrong_owner_counts":0}])
    );
    w.writer.send(next).unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    assert_eq!(w.head("a").unwrap().revision, head.revision);
    assert_eq!(unselected(&w), before.len());
    assert!(rows(&w, SHOWN).iter().all(|row| row["input"] == "a"));
    assert_eq!(
        super::reparse::text_storage(&w),
        json!([{"texts":0,"wrong_owner_counts":0}])
    );
}

/// Publish one group of synthetic statements over the acknowledged originals.
fn publish(w: &TestArchive, sources: &[Batch], bytes: impl Fn(&str) -> Vec<u8>) {
    let originals = sources.iter().map(|source| {
        let body = bytes(&source.input.id);
        (
            source.clone(),
            w.archive.prepare_bytes(body.as_slice()).unwrap(),
        )
    });
    let group = w
        .commit_readings(originals)
        .unwrap()
        .into_iter()
        .map(|(_, parse)| PreparedBatch::new(parse, vec![]))
        .collect();
    let replies = w.writer.store_group(group).unwrap();
    assert_eq!(replies.len(), sources.len());
    for reply in replies {
        reply.unwrap();
    }
}

/// Rebuild from the actual bytes and the final statements, all at
/// once. No earlier statement or incremental summary survives into this index.
fn fresh_index(w: &TestArchive, sources: &[Batch]) -> TestArchive {
    let fresh = test_archive();
    publish(&fresh, sources, |input| retained_bytes(w, input));
    for archive in [w, &fresh] {
        super::recompute::settled(archive);
        assert_eq!(
            super::reparse::text_storage(archive),
            json!([{"texts":0,"wrong_owner_counts":0}])
        );
    }
    assert_eq!(super::arrival_orders::differences(w, &fresh), "");
    fresh
}

#[test]
fn a_large_shared_header_is_read_once_per_selection_without_merging_sources() {
    let w = test_archive();
    let mut message = said("shared", "a reply", 1_000);
    message
        .attrs
        .insert("detail".into(), json!("x".repeat(100_000)));
    let sources: Vec<_> = ["c", "b", "a"]
        .into_iter()
        .map(|input| {
            let mut read = stating(input, Route::Live, vec![message.clone()]);
            read.parse[0].output.messages[0].response = Some(input.to_owned());
            read
        })
        .collect();
    let before = record().message_reads;
    publish(&w, &sources, |_| SOURCE_RECORD.to_vec());
    let after = record().message_reads;
    assert_eq!(after.header_decodes - before.header_decodes, 1);
    assert_eq!(after.header_hits - before.header_hits, 2);
    assert_eq!(rows(&w, SHOWN)[0]["input"], "a");
    assert_eq!(
        rows(
            &w,
            "SELECT response_key FROM message_parse WHERE message_pk IS NOT NULL ORDER BY response_key"
        ),
        [
            json!({"response_key":"a"}),
            json!({"response_key":"b"}),
            json!({"response_key":"c"})
        ]
    );
}

#[test]
fn repeated_inputs_across_commits_match_whole_composition_after_withdrawal_and_reopen() {
    let earliest = ["a", "b", "c", "d", "e", "f"]
        .into_iter()
        .min_by_key(|name| *blake3::hash(name.as_bytes()).as_bytes())
        .unwrap();
    let earlier = input_sorting_before(earliest, "z");
    let source = |input: &str, shift: u64| {
        let mut messages = with_call();
        let mut second = said("b", "second", 1_000);
        second.parent = Some(MessageId::parse("claude-code:a").unwrap());
        messages.insert(1, second);
        if input == earlier {
            messages.swap(0, 1);
        }
        let mut read = stating(input, Route::Live, messages);
        for row in &mut read.parse[0].output.messages {
            row.offset += shift;
            row.end = row.offset + 3;
        }
        read.parse[0].output.events.push(
            Event {
                session: Some(sid("s")),
                kind: "marker".into(),
                at: None,
                at_quality: polylogue_model::TimeQuality::Unknown,
                at_precision: None,
                at_until: None,
                after: Some(MessageId::parse("claude-code:a").unwrap()),
                range: None,
                data: Json::Null,
            }
            .into(),
        );
        read
    };
    let mut incremental = test_archive();
    let mut final_reads = Vec::new();
    for (n, inputs) in [
        vec!["f"],
        vec!["e", "d"],
        vec!["c", "b"],
        vec!["a", &earlier],
    ]
    .into_iter()
    .enumerate()
    {
        let parts: Vec<_> = inputs
            .iter()
            .enumerate()
            .map(|(i, input)| source(input, (2 * n + i) as u64))
            .collect();
        publish(&incremental, &parts, |_| SOURCE_RECORD.to_vec());
        final_reads.extend(parts);
        fresh_index(&incremental, &final_reads);
        if n == 1 {
            incremental.restart();
        }
    }
    assert_eq!(&texts(&incremental)[..2], ["second", "first"]);
    for (remove, selected) in [("a", "b"), (&earlier, "b"), ("b", "c")] {
        let empty = stating(remove, Route::Live, vec![]);
        replace(&incremental, empty.clone());
        *final_reads
            .iter_mut()
            .find(|part| part.input.id == remove)
            .unwrap() = empty;
        fresh_index(&incremental, &final_reads);
        assert_eq!(
            rows(
                &incremental,
                "SELECT DISTINCT i.id FROM message m JOIN message_parse chosen ON chosen.pk=m.statement_pk
             JOIN input_key i ON i.pk=chosen.input_pk"
            ),
            [json!({"id":selected})]
        );
    }
}

#[test]
fn a_promoted_repeat_and_changed_ancestry_match_whole_composition() {
    use polylogue_model::{FieldGroup, Reference, read::TraceStep};

    let id = |name: &str| MessageId::parse(&format!("claude-code:{name}")).unwrap();
    let claim = |parent: &str| {
        let mut message = said("reply", "same reply", 1_000);
        message.parent = Some(id(parent));
        message.model = Some("fixture-model".into());
        message.usage.output = Some(17);
        message
    };
    let reading = |input, route, messages| {
        let mut source = stating(input, route, messages);
        for record in &mut source.parse[0].output.messages {
            record.end = record.offset + 5;
        }
        source
    };
    let q = said("q", "second parent", 4_000);
    let mut edge = q.clone();
    edge.parent = Some(id("p"));
    let incremental = test_archive();
    let mut final_reads = Vec::new();
    let record = |input: &str, start, route, shown, field_groups| TraceStep::InputRecord {
        input: input.into(),
        chain: 1,
        start,
        end: start + 5,
        route,
        shown,
        stated_message: Some(id("reply")),
        stated_session: Some(sid("s")),
        field_groups,
    };
    let original = |shown| record("z-original", 30, Route::Live, shown, vec![]);
    let repeat = || record("a-repeat", 10, Route::Live, true, vec![]);
    let competing = |owns_parent| {
        record(
            "competing",
            20,
            Route::Capture,
            false,
            if owns_parent {
                vec![FieldGroup::Parent]
            } else {
                vec![]
            },
        )
    };
    let check = |sources: &[Batch], order: [&str; 4], parent, records: Vec<TraceStep>| {
        let reference = fresh_index(&incremental, sources);
        for w in [&incremental, &reference] {
            let pool = ReadPool::open(&w.archive).unwrap();
            let reader = pool.reader().unwrap();
            assert_eq!(
                reader.message_session(&id("reply")).unwrap(),
                Some(sid("s"))
            );
            let messages = reader.messages(&sid("s"), false).unwrap();
            assert_eq!(
                messages.iter().map(|m| m.id.clone()).collect::<Vec<_>>(),
                order.map(id)
            );
            assert_eq!(
                messages.iter().find(|m| m.id == id("reply")),
                Some(&claim(parent))
            );
            let trace = reader
                .record_chain(&Reference::Message(id("reply")))
                .unwrap()
                .unwrap();
            assert_eq!(
                trace
                    .chain
                    .into_iter()
                    .filter(|step| matches!(step, TraceStep::InputRecord { .. }))
                    .collect::<Vec<_>>(),
                records
            );
        }
    };

    let initial = [
        reading(
            "z-original",
            Route::Live,
            vec![
                said("marker", "marker", 2_000),
                said("p", "first parent", 3_000),
                claim("p"),
            ],
        ),
        reading("competing", Route::Capture, vec![q, claim("q")]),
    ];
    publish(&incremental, &initial, |_| SOURCE_RECORD.to_vec());
    final_reads.extend(initial);
    check(
        &final_reads,
        ["marker", "p", "reply", "q"],
        "p",
        vec![original(true), competing(false)],
    );

    // The repeat changes the selected source and its order statement before the edge
    // arrives. The edge alone makes q the nearer parent at publication.
    let additions = [
        reading("a-repeat", Route::Live, vec![claim("p")]),
        reading("ancestry", Route::Recorded, vec![edge]),
    ];
    publish(&incremental, &additions, |_| SOURCE_RECORD.to_vec());
    final_reads.extend(additions);
    check(
        &final_reads,
        ["reply", "marker", "p", "q"],
        "q",
        vec![repeat(), competing(true), original(false)],
    );

    final_reads[2] = reading("a-repeat", Route::Live, vec![]);
    replace(&incremental, final_reads[2].clone());
    check(
        &final_reads,
        ["marker", "p", "reply", "q"],
        "q",
        vec![original(true), competing(true)],
    );

    // Removing just the ancestor edge must also remove the competing statement's
    // parent credit, although neither remaining reply statement changes.
    final_reads[3] = reading("ancestry", Route::Recorded, vec![]);
    replace(&incremental, final_reads[3].clone());
    check(
        &final_reads,
        ["marker", "p", "reply", "q"],
        "p",
        vec![original(true), competing(false)],
    );
}

fn ordered(id: &str, offset: u64, position: u64, time: Option<i64>) -> MessageRow {
    let mut message = said(id, id, time.unwrap_or_default());
    if time.is_none() {
        message.at = None;
        message.at_quality = polylogue_model::TimeQuality::Unknown;
        message.at_precision = None;
    }
    let mut claim = row(offset, message);
    claim.attributes.order = Some(position);
    claim
}

#[test]
fn equal_positions_cross_pages_and_an_insert_changes_the_surviving_suffix() {
    let w = test_archive();
    let mut messages: Vec<_> = (0..270)
        .rev()
        .map(|i| {
            ordered(
                &format!("m{i:03}"),
                10,
                7,
                match i {
                    1 => Some(0),
                    267 => Some(20),
                    _ => None,
                },
            )
        })
        .collect();
    messages.push(ordered("tail", 20, 8, None));
    let read = batch("source", Route::Live, 0, messages, &["s"]);
    w.store_reading(read, Some(&SOURCE_RECORD)).unwrap();
    let clocks = || {
        rows(
            &w,
            "SELECT order_time AS t,count(*) AS n FROM message_parse
        GROUP BY order_time ORDER BY order_time",
        )
    };
    assert_eq!(
        clocks(),
        [
            json!({"t":null,"n":1}),
            json!({"t":0,"n":266}),
            json!({"t":20,"n":4})
        ]
    );
    let append = batch(
        "source",
        Route::Live,
        100,
        vec![ordered("m001a", 110, 7, Some(9))],
        &["s"],
    );
    w.store_reading(append, Some(&SOURCE_RECORD)).unwrap();
    assert_eq!(
        clocks(),
        [
            json!({"t":null,"n":1}),
            json!({"t":0,"n":1}),
            json!({"t":9,"n":266}),
            json!({"t":20,"n":4})
        ]
    );
    assert_eq!(
        rows(
            &w,
            "SELECT count(*) AS n FROM message m JOIN message_parse p ON m.statement_pk=p.pk
        WHERE m.session_order=(SELECT session_order FROM message WHERE id='claude-code:m001a')"
        ),
        [json!({"n":266})]
    );
}

#[test]
fn grouped_replacement_withdraws_maximum_and_repairs_both_sides_of_a_move() {
    let w = test_archive();
    let mut transfer = ordered("transfer", 20, 2, Some(50));
    let zero = ordered("zero", 10, 1, Some(0));
    let after = ordered("after", 60, 3, None);
    let mut other = ordered("other", 70, 4, None);
    other.message.session = sid("other");
    let before = batch(
        "source",
        Route::Live,
        0,
        vec![
            zero.clone(),
            transfer.clone(),
            ordered("gone", 30, 2, Some(80)),
            after.clone(),
            other.clone(),
        ],
        &["s", "other"],
    );
    let input = before.input.clone();
    let stored = w.store_reading(before, Some(&SOURCE_RECORD)).unwrap();
    let clocks = || {
        rows(
            &w,
            "SELECT message_id AS id,order_time AS t FROM message_parse ORDER BY message_id",
        )
    };
    assert_eq!(clocks()[0], json!({"id":"claude-code:after","t":80}));
    transfer.message.session = sid("other");
    let mut replacement = Replacement::new().unwrap();
    for (range, messages, end) in [
        (0..50, vec![zero, transfer], false),
        (50..100, vec![after, other], true),
    ] {
        let mut step = ParsePart::new(
            Output {
                messages,
                sessions: vec![
                    Session::new(sid("s"), SessionKind::Main),
                    Session::new(sid("other"), SessionKind::Main),
                ],
                ..Default::default()
            },
            counts(2),
            range,
            end,
        );
        step.parse_version = "synthetic=2".into();
        replacement.push(step).unwrap();
    }
    w.writer
        .replace_chain(input, stored.chain, stored.length, replacement)
        .unwrap();
    assert_eq!(
        clocks(),
        [
            json!({"id":"claude-code:after","t":0}),
            json!({"id":"claude-code:other","t":50}),
            json!({"id":"claude-code:transfer","t":50}),
            json!({"id":"claude-code:zero","t":0}),
        ]
    );
}

#[test]
fn same_slot_selects_the_version_before_union_and_rejects_equal_layout_conflicts() {
    let mut full = said("same", "one", 200);
    full.blocks.push(Block::Text { text: "two".into() });
    let fragment = |offset, ordinal: usize| {
        let mut part = row(offset, full.clone());
        part.message.blocks = vec![full.blocks[ordinal].clone()];
        part.attributes.block_selection = Some(polylogue_model::bundle::ShownBlocks {
            source_version: full.content_hash().unwrap(),
            block_count: 2,
            block_ordinals: vec![ordinal as u64],
        });
        part
    };
    let original = said("same", "original", 100);
    for restates in [false, true] {
        let w = test_archive();
        let mut read = batch(
            "source",
            Route::Live,
            0,
            vec![row(10, original.clone()), fragment(20, 0), fragment(30, 1)],
            &["s"],
        );
        read.parse[0].repeats_whole_conversations = restates;
        w.store_reading(read, Some(&SOURCE_RECORD)).unwrap();
        let expected = if restates { &full } else { &original };
        let pool = ReadPool::open(&w.archive).unwrap();
        assert_eq!(
            pool.reader()
                .unwrap()
                .messages(&sid("s"), false)
                .unwrap()
                .as_slice(),
            std::slice::from_ref(expected)
        );
        assert_eq!(
            rows(&w, STATEMENTS)[0]["source_start"],
            if restates { 30 } else { 10 }
        );
    }
    let w = test_archive();
    // A new parse cannot inherit the other ordinal, or the old
    // dictionary text at the same ordinal of a partial observation.
    let mut mistaken = fragment(10, 0);
    mistaken.message.blocks = vec![Block::Text {
        text: "mistaken".into(),
    }];
    w.store_reading(
        stating("source", Route::Live, vec![full.clone()]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    for part in [mistaken, fragment(10, 0)] {
        replace(
            &w,
            batch("source", Route::Live, 0, vec![part.clone()], &["s"]),
        );
        let pool = ReadPool::open(&w.archive).unwrap();
        assert_eq!(
            pool.reader()
                .unwrap()
                .message_with_block_selection(&full.id)
                .unwrap()
                .unwrap(),
            (part.message, part.attributes.block_selection.unwrap())
        );
    }

    for restates in [false, true] {
        for covered in [false, true] {
            let w = test_archive();
            let mut conflict = fragment(30, 0);
            conflict.message.blocks = vec![Block::Text {
                text: "disagreement".into(),
            }];
            let mut claims = vec![fragment(10, 0)];
            if covered {
                claims.push(fragment(20, 1));
            }
            claims.push(conflict);
            let mut read = batch("source", Route::Live, 0, claims, &["s"]);
            read.parse[0].repeats_whole_conversations = restates;
            let queued = w.commit_source(read, &SOURCE_RECORD).unwrap();
            let refusal = commit_unit(&w.writer, queued).unwrap_err();
            assert!(
                refusal
                    .to_string()
                    .contains("partial message observations conflict"),
                "{refusal}"
            );
            assert!(w.writer.flush_rows().unwrap().errors.is_empty());
            assert!(rows(&w, STATEMENTS).is_empty());
        }
    }
}

#[test]
fn withdrawn_before_publication_never_creates_display_rows_or_text_holds() {
    let w = test_archive();
    let first = w
        .commit_source(
            stating("source", Route::Live, vec![said("transient", "one", 10)]),
            &SOURCE_RECORD,
        )
        .unwrap();
    let mut empty = first.clone();
    empty.parse[0].output.messages.clear();
    empty.parse[0].counts = counts(0);
    empty.parse[0].parse_version = "synthetic=2".into();
    record_row_writes(&w);
    let group = [first, empty]
        .into_iter()
        .map(|part| PreparedBatch::new(part, vec![]))
        .collect();
    let results = w.writer.store_group(group).unwrap();
    assert_eq!(results.len(), 2);
    for result in results {
        result.unwrap();
    }
    let writes = row_writes(&w);
    assert!(
        writes
            .iter()
            .any(|write| write.starts_with("INSERT message_parse "))
    );
    assert!(
        writes
            .iter()
            .any(|write| write.starts_with("DELETE message_parse "))
    );
    assert!(
        writes.iter().all(|write| write.contains(" message_parse ")),
        "{writes:?}"
    );
    assert!(rows(&w, STATEMENTS).is_empty());
    assert!(rows(&w, "SELECT id FROM text").is_empty());
}

#[test]
fn prepared_projection_follows_omissions_and_spooled_replacement() {
    let w = test_archive();
    for replacement in [false, true] {
        let mut messages = with_call();
        let version = if replacement {
            "second version"
        } else {
            "first"
        };
        messages[0] = said("a", version, 1_000);
        messages[0].blocks.push(Block::Thinking {
            summary: None,
            text: Some("two words".into()),
            signature: Some("synthetic".into()),
            redacted: false,
        });
        // A large decoded header must neither fill the block budget nor
        // lose nested fields when its measurements come from the queue.
        messages[2]
            .attrs
            .insert("detail".into(), json!(vec![0; 6_000]));
        messages[2].production.permission =
            Some(json!({"decision": [version, vec![false; 2_000]]}));
        if let Block::ToolCall { command, input, .. } = &mut messages[1].blocks[0] {
            *command = None;
            *input = json!({"target":version});
        }
        if let Block::ToolResult {
            output,
            data,
            reported_duration_ms,
            ..
        } = &mut messages[2].blocks[0]
        {
            *output = Some(format!("{version}\n{}", "large output\n".repeat(8192)));
            *data = Some(json!({"nested":[version, 123]}));
            *reported_duration_ms = Some(23);
        }
        // A discarded occurrence precedes the call and result in their
        // prepared frame. Their block addresses must move with the pieces.
        let mut input = messages.clone();
        input.insert(1, said("a", "discard this longer duplicate", 1_500));
        let mut read = stating("original", Route::Live, input);
        let before = record().message_reads;
        if replacement {
            read.parse[0].parse_version = "synthetic=2".into();
            replace(&w, read);
        } else {
            w.store_reading(read, Some(&SOURCE_RECORD)).unwrap();
        }
        assert!(w.writer.flush_rows().unwrap().errors.is_empty());
        let after = record().message_reads;
        let queued = if replacement { 0 } else { 3 };
        assert_eq!(after.prepared_values - before.prepared_values, queued);
        // A prepared projection carries its parsed header.
        assert_eq!(after.header_decodes - before.header_decodes, 0);
        assert_eq!(after.full_values - before.full_values, 3 - queued);
        let pool = ReadPool::open(&w.archive).unwrap();
        let reader = pool.reader().unwrap();
        assert_eq!(reader.messages(&sid("s"), false).unwrap(), messages);
        assert_eq!(
            reader.query(
                "SELECT count(b.text_id) AS texts, count(DISTINCT b.text_id) AS distinct_texts,
                        sum(b.text_id IS NOT json_extract(p.text_keys,'$.' || b.position)) AS mismatches
                 FROM block b JOIN message m ON m.pk=b.message_pk
                 JOIN message_parse p ON p.pk=m.statement_pk",
                &[]
            ).unwrap(),
            [json!({"texts":3,"distinct_texts":3,"mismatches":0})]
        );
        assert_eq!(
            reader
                .query("SELECT words FROM message WHERE id='claude-code:a'", &[])
                .unwrap(),
            [json!({"words": if replacement { 4 } else { 3 }})]
        );
        assert_eq!(
            reader
                .query(
                    "SELECT written_by FROM message WHERE id='claude-code:result'",
                    &[]
                )
                .unwrap(),
            [json!({"written_by":"tool"})]
        );
        assert_eq!(
            reader
                .query(
                    "SELECT call_id,reported_duration_ms,result_message_id FROM tool_call",
                    &[]
                )
                .unwrap(),
            [
                json!({"call_id":"c1","reported_duration_ms":23,"result_message_id":"claude-code:result"})
            ]
        );
        super::items::assert_matches_rows(&w, "s");
    }
}

#[test]
fn oversized_projection_uses_the_stored_value_without_excluding_neighbours() {
    let w = test_archive();
    let mut wide = said("wide", "one two", 1_000);
    // The header is kept with the measured blocks. Its decoded size
    // alone exceeds what the part may keep.
    let allowance = crate::archive::MemoryBudget::default().prepared_bytes();
    wide.attrs
        .insert("detail".into(), json!("x".repeat(allowance / 2)));
    wide.blocks.push(Block::Other {
        type_name: "x".into(),
        data: json!({"nested": [null, true]}),
    });
    let messages = vec![wide, said("small", "three", 2_000)];
    let before = record().message_reads;
    w.store_reading(
        stating("source", Route::Live, messages.clone()),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    let after = record().message_reads;
    assert_eq!(after.prepared_values - before.prepared_values, 1);
    assert_eq!(after.full_values - before.full_values, 1);
    let pool = ReadPool::open(&w.archive).unwrap();
    assert_eq!(
        pool.reader().unwrap().messages(&sid("s"), false).unwrap(),
        messages
    );
    super::items::assert_matches_rows(&w, "s");
}
