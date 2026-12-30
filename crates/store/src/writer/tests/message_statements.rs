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

/// Records every write to the message, block, tool call, event and relation
/// rows and to the message statements in `row_write`, from now on.
fn record_row_writes(w: &TestArchive) {
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let conn = crate::archive::open_write(&w.archive.index_db(), 1).unwrap();
    let mut sql = String::from("CREATE TABLE row_write(what TEXT NOT NULL) STRICT;");
    for table in [
        "message",
        "block",
        "tool_call",
        "message_parse",
        "event",
        "session_link",
        "message_marker",
        "message_route",
    ] {
        let key = match table {
            "message_marker" | "message_route" => "message_pk",
            _ => "rowid",
        };
        for (event, row) in [("INSERT", "new"), ("UPDATE", "new"), ("DELETE", "old")] {
            sql.push_str(&format!(
                "CREATE TRIGGER row_write_{table}_{event} AFTER {event} ON {table} BEGIN
                   INSERT INTO row_write VALUES ('{event} {table} ' || {row}.{key}); END;"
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

/// After checking which rows moved, compare every derived table, including
/// the summaries and search entries, with a first fill of the final reading.
fn assert_as_filled(w: &TestArchive, reading: Batch) {
    assert!(w.writer.flush().unwrap().errors.is_empty());
    // The test's write log is the only table that records the edit itself.
    crate::archive::open_write(&w.archive.index_db(), 1)
        .unwrap()
        .execute("DELETE FROM row_write", [])
        .unwrap();
    let fresh = TestArchive::unread();
    fresh.store_reading(reading, Some(&SOURCE_RECORD)).unwrap();
    fresh.writer.index_filled();
    fresh.writer.summarize().unwrap();
    assert!(fresh.writer.flush().unwrap().errors.is_empty());
    let compared =
        crate::index_rows::compare(&w.archive.index_db(), &fresh.archive.index_db(), 5).unwrap();
    assert!(
        compared.differences.is_empty(),
        "{:?}",
        compared.differences
    );
}

/// Replace the parse of the current chain, including all its appends.
fn replace(w: &TestArchive, mut read: Batch) {
    let head = w.head(&read.input.id).unwrap();
    let mut parse = Replacement::new().unwrap();
    parse.push(read.parse.remove(0)).unwrap();
    w.writer
        .replace_chain(read.input, head.chain, head.length, parse)
        .unwrap();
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
        output_file: None,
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

/// A replacement writes the messages it changes and no other. Equal
/// statements of two inputs are stored once, and when the one that lends a
/// field leaves, the other's credit writes none of the message's blocks.
#[test]
fn a_replacement_writes_only_what_it_changes() {
    let w = test_archive();
    let lent = |input, model: Option<&str>| {
        let mut message = said("kept", "kept", 1_000);
        message.model = model.map(str::to_owned);
        stating(input, Route::Capture, vec![message])
    };
    let chain = |others: Vec<Message>| {
        let mut messages = vec![said("kept", "kept", 1_000)];
        messages.extend(others);
        stating("chain", Route::Live, messages)
    };
    let before = vec![
        said("dropped", "dropped", 2_000),
        said("changed", "before", 3_000),
    ];
    for read in [
        chain(before),
        lent("one", Some("lent")),
        lent("two", Some("lent")),
    ] {
        w.store_reading(read, Some(&SOURCE_RECORD)).unwrap();
    }
    record_row_writes(&w);
    assert_eq!(
        rows(
            &w,
            "SELECT count(DISTINCT content_group || ':' || content_start) AS n
             FROM message_parse p JOIN input_key i ON i.pk=p.input_pk
             WHERE i.id IN ('one','two')"
        ),
        [json!({"n": 1})]
    );
    let kept = rows(&w, "SELECT pk FROM message WHERE id='claude-code:kept'")[0]["pk"].clone();
    replace(&w, chain(vec![said("changed", "after", 3_000)]));
    assert_eq!(texts(&w), ["kept", "after"]);
    let writes = row_writes(&w);
    let kept = format!(" message {kept}");
    assert!(writes.iter().any(|write| write.contains(" message ")));
    assert!(
        !writes.iter().any(|write| write.ends_with(&kept)),
        "{writes:?}"
    );

    let lender = || {
        let lender = rows(
            &w,
            "SELECT i.id FROM message_route r JOIN message_parse p ON p.pk=r.statement_pk
             JOIN input_key i ON i.pk=p.input_pk WHERE r.field_group='model'",
        );
        lender[0]["id"].as_str().unwrap().to_owned()
    };
    let first = lender();
    let blocks = || {
        let writes = row_writes(&w);
        writes
            .iter()
            .filter(|write| write.contains(" block "))
            .count()
    };
    let so_far = blocks();
    replace(&w, lent(if first == "one" { "one" } else { "two" }, None));
    assert_ne!(lender(), first);
    assert_eq!(
        rows(&w, "SELECT model FROM message WHERE id='claude-code:kept'"),
        [json!({"model": "lent"})]
    );
    assert_eq!(blocks(), so_far);
}

/// A field no block or call row holds changes the message's row alone: the
/// blocks point at the content's new place and stay, with their calls and
/// search entries, the event after it and the session's relation are not
/// written, and the rows are those of a first build.
#[test]
fn a_message_changed_outside_its_blocks_keeps_their_rows() {
    let model = |model: &str| {
        let mut messages = with_call();
        messages[0] = said("a", "::note: keep this marker", 1_000);
        for message in &mut messages {
            message.model = Some(model.into());
        }
        let mut read = stating("chain", Route::Live, messages);
        let after = Some("claude-code:a");
        read.parse[0].output.events =
            vec![crate::fixture::writer::event("claude-code:s", "synthetic", 1_500, after).into()];
        read.parse[0].output.links = vec![crate::fixture::writer::link(
            polylogue_model::LinkKind::Resume,
            "claude-code:before",
            "claude-code:s",
        )];
        read
    };
    let w = test_archive();
    w.store_reading(model("before"), Some(&SOURCE_RECORD))
        .unwrap();
    w.writer.summarize().unwrap();
    let shown = texts(&w);
    const MARKERS: &str =
        "SELECT block,offset,id,problem FROM message_marker ORDER BY block,offset";
    assert_eq!(rows(&w, MARKERS).len(), 1);
    record_row_writes(&w);
    replace(&w, model("after"));
    w.writer.summarize().unwrap();
    let writes = row_writes(&w);
    assert!(
        writes.iter().any(|write| write.starts_with("UPDATE block")),
        "the content did not move: {writes:?}"
    );
    assert!(
        writes.iter().all(|write| write.starts_with("UPDATE")
            && !write.contains(" event ")
            && !write.contains(" session_link ")
            && !write.contains(" message_marker ")
            && !write.contains(" message_route ")),
        "{writes:?}"
    );
    assert_eq!(texts(&w), shown);
    assert_eq!(
        rows(
            &w,
            "SELECT count(*) AS events, (SELECT count(*) FROM session_link) AS links FROM event"
        ),
        [json!({"events": 1, "links": 1})]
    );
    assert_eq!(
        rows(
            &w,
            "SELECT model, count(*) AS messages FROM message GROUP BY model"
        ),
        [json!({"model": "after", "messages": 3})]
    );
    assert_as_filled(&w, model("after"));
}

#[test]
fn correcting_the_call_time_keeps_the_block_and_pairing() {
    let reading = |ms| {
        let mut messages = with_call();
        messages[1].at = Timestamp::from_unix_ms(ms);
        stating("chain", Route::Live, messages)
    };
    let w = test_archive();
    w.store_reading(reading(2_000), Some(&SOURCE_RECORD))
        .unwrap();
    w.writer.summarize().unwrap();
    record_row_writes(&w);
    replace(&w, reading(2_100));
    w.writer.summarize().unwrap();
    let writes = row_writes(&w);
    assert!(
        writes.iter().all(|write| write.starts_with("UPDATE")),
        "{writes:?}"
    );
    const CALL: &str = "SELECT at,result_at,outcome,result_message_id FROM tool_call";
    let call = rows(&w, CALL);
    assert_eq!(call[0]["at"], 2_100);
    assert_eq!(call[0]["result_at"], 3_000);
    assert_eq!(call[0]["outcome"], "ok");
    assert_eq!(call[0]["result_message_id"], "claude-code:result");
    assert_as_filled(&w, reading(2_100));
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
    let composed = facts().messages;
    w.writer
        .replace_chain(again.input, receipt.chain, receipt.length, parse)
        .unwrap();
    assert!(
        facts().messages - composed < 4,
        "every message was composed"
    );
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
    // Every step composes fewer messages than the session's three.
    let partial = |step: &dyn Fn()| {
        let before = (facts().messages, counted::WHOLE_SESSIONS.get());
        step();
        assert!(facts().messages - before.0 < 3);
        assert_eq!(counted::WHOLE_SESSIONS.get(), before.1);
    };
    // Distinct versions of three IDs. No statement changes membership
    // or contributes a new parent, including the second route to each ID.
    for (start, id, at) in [(0, "a", 1_000), (100, "b", 2_000), (200, "c", 3_000)] {
        let capture = batch(
            "capture",
            Route::Capture,
            start,
            vec![row(start + 10, claim(id, "other version", at))],
            &["s"],
        );
        partial(&|| {
            w.store_reading(capture.clone(), Some(&SOURCE_RECORD))
                .unwrap();
            assert!(w.writer.flush().unwrap().errors.is_empty());
        });
    }
    partial(&|| replace(&w, live("corrected")));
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
    partial(&|| replace(&w, capture.clone()));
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
    let composed = facts().messages;

    replace(&w, reading("corrected"));

    assert!(
        facts().messages - composed < 3,
        "every message was composed"
    );
    assert_eq!(texts(&w), ["first", "corrected", "third"]);
    assert_eq!(rows(&w, STATEMENTS), ranges);
    w.writer.summarize().unwrap();
    assert_eq!(texts(&w), ["first", "corrected", "third"]);
}

#[test]
fn joined_resets_withdraw_the_same_competing_statements_as_separate_batches() {
    use crate::fault::{self, Action};
    use crate::fixture::changes::PreparedBatch;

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
                        batch.length = head.length;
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
            crate::fixture::arrivals::text_storage(w),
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
    let before = counted::BATCHES.get();
    let answers = write(&joined, &replacements);
    let units = fault::recorded("write.index_commit").len();
    fault::clear();
    assert_eq!(answers.len(), 2);
    assert!(answers.into_iter().all(|answer| answer.is_ok()));
    assert_eq!(units, 2, "each reset was admitted once");
    assert_eq!(
        counted::BATCHES.get() - before,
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
        .map(|batch| crate::fixture::changes::PreparedBatch::new(batch, Vec::new()))
        .collect();
    // Only the middle unit is refused after writing its statements. It
    // rolls back the batch the first unit joined; the first is answered as
    // stale and read again, as catch-up does, and the last begins a batch.
    fault::arm("write.unit_rows", "rejected", Action::Refuse, 0, 1);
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
    let again = vec![crate::fixture::changes::PreparedBatch::new(
        first_again,
        Vec::new(),
    )];
    for answer in w.writer.store_group(again).unwrap() {
        answer.unwrap();
    }
    w.writer.flush_rows().unwrap();
    let counts = |expected| {
        assert_eq!(
            crate::fixture::arrivals::text_storage(&w),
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
        crate::fixture::arrivals::text_storage(&w),
        json!([{"texts":0,"wrong_owner_counts":0}])
    );
    w.writer.send(next).unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    assert_eq!(w.head("a").unwrap().number, head.number);
    assert_eq!(unselected(&w), before.len());
    assert!(rows(&w, SHOWN).iter().all(|row| row["input"] == "a"));
    assert_eq!(
        crate::fixture::arrivals::text_storage(&w),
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
    let before = counted::HEADERS_DECODED.get();
    publish(&w, &sources, |_| SOURCE_RECORD.to_vec());
    let decodes = counted::HEADERS_DECODED.get() - before;
    assert!(
        decodes < 3,
        "{decodes} decodes of a header three sources share"
    );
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
fn fragments_of_one_block_that_disagree_are_refused() {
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
        if replacement {
            read.parse[0].parse_version = "synthetic=2".into();
            replace(&w, read);
        } else {
            w.store_reading(read, Some(&SOURCE_RECORD)).unwrap();
        }
        assert!(w.writer.flush_rows().unwrap().errors.is_empty());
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
fn oversized_value_refuses_its_record_only() {
    use rusqlite::limits::Limit::SQLITE_LIMIT_LENGTH;
    let w = test_archive();
    let conn = Connection::open_in_memory().unwrap();
    let bundled = conn.set_limit(SQLITE_LIMIT_LENGTH, 4096).unwrap();
    assert_eq!(bundled as usize, ParsePart::CELL_BYTES);
    let limit = conn.limit(SQLITE_LIMIT_LENGTH).unwrap() as usize;
    let wide = "x".repeat(limit + 1);
    let error = conn
        .query_row("SELECT length(?1)", [&wide], |row| row.get::<_, i64>(0))
        .unwrap_err();
    assert!(matches!(StoreError::from(error), StoreError::ValueTooLong));

    // Three records in one callback. The middle record states a second
    // row as well. The last line is large but its two values each fit.
    let last = "y".repeat(3000);
    let bytes = format!("before\n{wide}\n{last} {last}\n");
    let mut reading = stating(
        "source",
        Route::Live,
        vec![
            said("a", "before", 1_000),
            said("b", &wide, 2_000),
            said("c", &last, 3_000),
        ],
    );
    reading.length = bytes.len() as u64;
    let step = &mut reading.parse[0];
    step.parsed_upto = reading.length;
    let end = 7 + wide.len() as u64;
    let messages = &mut step.output.messages;
    for (row, (offset, end)) in
        messages
            .iter_mut()
            .zip([(0, 6), (7, end), (end + 1, reading.length - 1)])
    {
        row.offset = offset;
        row.end = end;
    }
    messages[2].response = Some(last.clone());
    let mut sibling = row(7, said("d", "second row", 2_000));
    sibling.end = end;
    messages.push(sibling);

    for shared in 0..3 {
        let mut part = step.clone();
        match shared {
            0 => part.order_from = Some(0),
            1 => part.delivery = Some(0),
            _ => part.repeats_whole_conversations = true,
        }
        let part = part
            .prepare_for_cells(crate::memory::PREPARED_VALUES, limit)
            .unwrap();
        assert_eq!(part.rows.messages.len(), 4);
        assert!(part.rows.refused.is_empty());
    }
    let (stored, mut reading) = w.commit_reading(reading, bytes.as_bytes()).unwrap();
    let part = reading
        .parse
        .pop()
        .unwrap()
        .prepare_for_cells(crate::memory::PREPARED_VALUES, limit)
        .unwrap();
    let (reply, received) = sync_channel(1);
    w.writer
        .sender()
        .index
        .send(IndexWriterMessage::Batch(capture::ParsedGroup {
            batches: vec![ParsedBatch {
                source: ParsedChain {
                    input: reading.input,
                    chain: stored.chain,
                    length: stored.length,
                },
                parts: vec![part],
                _release: InFlight::default(),
            }],
            atomic: false,
            replay: true,
            waits: Waits::Reader,
            reply: capture::Reply::Stored {
                stored: vec![Ok(stored)],
                positions: vec![0],
                reply,
            },
        }))
        .unwrap();
    received.recv().unwrap().pop().unwrap().unwrap();
    assert_eq!(retained_bytes(&w, "source"), bytes.as_bytes());
    assert_eq!(texts(&w), ["before", last.as_str()]);
    assert_eq!(
        rows(
            &w,
            "SELECT parsed_length, used, unreadable FROM parse_state"
        ),
        [json!({"parsed_length":bytes.len(),"used":2,"unreadable":1})]
    );
    assert_eq!(
        rows(&w, "SELECT item, count FROM parse_unused"),
        [
            json!({"item":"unreadable:message: 4097-byte value exceeds SQLite's 4096-byte cell limit","count":1})
        ]
    );
}

#[test]
fn oversized_projection_uses_the_stored_value_without_excluding_neighbours() {
    let w = test_archive();
    let mut wide = said("wide", "one two", 1_000);
    // The header is kept with the measured blocks. Its decoded size
    // alone exceeds what the part may keep.
    let allowance = crate::memory::PREPARED_VALUES;
    wide.attrs
        .insert("detail".into(), json!("x".repeat(allowance / 2)));
    wide.blocks.push(Block::Other {
        type_name: "x".into(),
        data: json!({"nested": [null, true]}),
    });
    let messages = vec![wide, said("small", "three", 2_000)];
    w.store_reading(
        stating("source", Route::Live, messages.clone()),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    let pool = ReadPool::open(&w.archive).unwrap();
    assert_eq!(
        pool.reader().unwrap().messages(&sid("s"), false).unwrap(),
        messages
    );
    super::items::assert_matches_rows(&w, "s");
}
