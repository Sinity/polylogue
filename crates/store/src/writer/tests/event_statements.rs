//! Every event statement retains its source independently of which statement the
//! displayed event selects.
use super::*;
use serde_json::json;

/// An event of session `s` at `at`, read from `range` of its input.
fn stated(kind: &str, at: i64, range: (u64, u64)) -> Event {
    Event {
        session: Some(sid("s")),
        kind: kind.into(),
        at: Timestamp::from_unix_ms(at),
        at_quality: polylogue_model::TimeQuality::Captured,
        at_precision: None,
        at_until: None,
        after: None,
        range: Some(range),
        data: serde_json::json!({"kind": kind}),
    }
}

/// The first reading of `input`, stating `events`.
fn stating(input: &str, route: Route, events: Vec<Event>) -> Batch {
    let mut read = batch(input, route, 0, Vec::new(), &["s"]);
    read.parse[0].output.events = events.into_iter().map(Into::into).collect();
    read
}

fn rows(w: &TestArchive, sql: &str) -> Vec<Json> {
    let pool = ReadPool::open(&w.archive).unwrap();
    pool.reader().unwrap().query(sql, &[]).unwrap()
}

const STATEMENTS: &str = "SELECT p.event_id AS event, i.id AS input, p.chain, p.kind, p.at
     FROM event_parse p JOIN input_key i ON i.pk=p.input_pk ORDER BY p.at, i.id";
const SHOWN: &str = "SELECT e.kind, i.id AS input, s.id AS session FROM event e
     JOIN event_parse p ON p.pk=e.statement_pk JOIN input_key i ON i.pk=p.input_pk
     JOIN session s ON s.pk=e.session_pk ORDER BY e.at";
const UNSELECTED: &str = "SELECT p.kind, i.id AS input FROM event_parse p
     JOIN input_key i ON i.pk=p.input_pk
     WHERE NOT EXISTS(SELECT 1 FROM event e WHERE e.statement_pk=p.pk)
     ORDER BY p.at, i.id";

#[test]
fn an_event_one_chain_states_selects_its_only_statement() {
    let w = test_archive();
    w.store_reading(
        stating(
            "only",
            Route::Live,
            vec![
                stated("first", 1_000, (0, 10)),
                stated("second", 2_000, (10, 20)),
            ],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    assert_eq!(
        rows(&w, SHOWN),
        [
            json!({"kind": "first", "input": "only", "session": "claude-code:s"}),
            json!({"kind": "second", "input": "only", "session": "claude-code:s"}),
        ]
    );
    assert_eq!(rows(&w, UNSELECTED), Vec::<Json>::new());
    let statements = rows(&w, STATEMENTS);
    assert_eq!(
        statements
            .iter()
            .map(|row| (
                row["input"].clone(),
                row["chain"].clone(),
                row["kind"].clone()
            ))
            .collect::<Vec<_>>(),
        [
            (json!("only"), json!(1), json!("first")),
            (json!("only"), json!(1), json!("second")),
        ]
    );
    // The statement names the event by the ID its row is shown under.
    assert_eq!(
        statements
            .iter()
            .map(|row| &row["event"])
            .collect::<Vec<_>>(),
        rows(&w, "SELECT id FROM event ORDER BY at")
            .iter()
            .map(|row| &row["id"])
            .collect::<Vec<_>>()
    );
}

#[test]
fn an_event_selects_one_of_two_retained_statements_in_either_arrival_order() {
    let event = || vec![stated("shared", 1_000, (0, 10))];
    let found = |order: [(&str, Route); 2]| {
        let w = test_archive();
        for (input, route) in order {
            w.store_reading(stating(input, route, event()), Some(&SOURCE_RECORD))
                .unwrap();
        }
        (rows(&w, SHOWN), rows(&w, UNSELECTED), rows(&w, STATEMENTS))
    };
    let live_first = found([("live", Route::Live), ("capture", Route::Capture)]);
    let capture_first = found([("capture", Route::Capture), ("live", Route::Live)]);
    assert_eq!(live_first, capture_first);
    let (shown, unselected, statements) = live_first;
    assert_eq!(shown.len(), 1);
    assert_eq!(unselected.len(), 1);
    assert_ne!(shown[0]["input"], unselected[0]["input"]);
    assert_eq!(
        statements
            .iter()
            .map(|row| (row["input"].clone(), row["kind"].clone()))
            .collect::<Vec<_>>(),
        [
            (json!("capture"), json!("shared")),
            (json!("live"), json!("shared")),
        ]
    );
}

#[test]
fn an_event_can_change_winner_while_an_unselected_source_keeps_its_session() {
    // All suppliers give the same data and route, so the first input ID
    // wins. Only the event statements name these sessions.
    let supplier = |name: &str| {
        let mut read = batch(name, Route::Live, 0, vec![], &[]);
        let mut event = stated("shared", 1_000, (0, 10));
        event.session = Some(sid(name));
        read.parse[0].output.push_event(event);
        read.parse[0].output.events[0].id = Some("7".repeat(64));
        read
    };
    let w = test_archive();
    let sessions = "SELECT s.id, count(e.pk) AS n FROM session s LEFT JOIN event e
                    ON e.session_pk=s.pk WHERE s.has_transcript=0 GROUP BY s.id ORDER BY s.id";
    for name in ["b", "c", "a"] {
        w.store_reading(supplier(name), Some(&SOURCE_RECORD))
            .unwrap();
        assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    }
    assert_eq!(
        rows(&w, sessions),
        [
            json!({"id":"claude-code:a","n":1}),
            json!({"id":"claude-code:b","n":0}),
            json!({"id":"claude-code:c","n":0}),
        ]
    );
    replace(&w, batch("a", Route::Live, 0, vec![], &[]));
    assert_eq!(
        rows(&w, sessions),
        [
            json!({"id":"claude-code:b","n":1}),
            json!({"id":"claude-code:c","n":0}),
        ]
    );
}

/// Records every write to projections and statements in `event_write`.
fn record_event_writes(w: &TestArchive) {
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let conn = crate::archive::open_write(&w.archive.index_db(), 1).unwrap();
    conn.execute_batch(
        "CREATE TABLE event_write(what TEXT NOT NULL) STRICT;
         CREATE TRIGGER event_write_inserted AFTER INSERT ON event BEGIN
           INSERT INTO event_write VALUES ('insert ' || new.kind); END;
         CREATE TRIGGER event_write_updated AFTER UPDATE ON event BEGIN
           INSERT INTO event_write VALUES ('update ' || new.kind); END;
         CREATE TRIGGER event_write_deleted AFTER DELETE ON event BEGIN
           INSERT INTO event_write VALUES ('delete ' || old.kind); END;
         CREATE TRIGGER event_write_statement_inserted AFTER INSERT ON event_parse BEGIN
           INSERT INTO event_write VALUES ('insert statement ' || new.kind); END;
         CREATE TRIGGER event_write_statement_updated AFTER UPDATE ON event_parse BEGIN
           INSERT INTO event_write VALUES ('update statement ' || new.kind); END;
         CREATE TRIGGER event_write_statement_deleted AFTER DELETE ON event_parse BEGIN
           INSERT INTO event_write VALUES ('delete statement ' || old.kind); END;",
    )
    .unwrap();
}

fn event_writes(w: &TestArchive) -> Vec<String> {
    rows(w, "SELECT what FROM event_write ORDER BY what")
        .iter()
        .map(|row| row["what"].as_str().unwrap().to_owned())
        .collect()
}

/// Replaces the first chain of `read`'s input with its parse.
fn replace(w: &TestArchive, mut read: Batch) {
    let mut parse = Replacement::new().unwrap();
    parse.push(read.parse.remove(0)).unwrap();
    w.writer
        .replace_chain(read.input, 1, read.length, parse)
        .unwrap();
}

#[test]
fn a_parse_replaced_by_the_same_statements_writes_no_event_row() {
    let w = test_archive();
    let events = || {
        vec![
            stated("first", 1_000, (0, 10)),
            stated("second", 2_000, (10, 20)),
            stated("third", 3_000, (20, 30)),
        ]
    };
    w.store_reading(
        stating("chain", Route::Live, events()),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.store_reading(
        stating(
            "other",
            Route::Capture,
            vec![stated("second", 2_000, (0, 10))],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    let before = (rows(&w, SHOWN), rows(&w, UNSELECTED), rows(&w, STATEMENTS));
    let groups = rows(&w, "SELECT count(*) AS n FROM content_group");
    record_event_writes(&w);

    replace(&w, stating("chain", Route::Live, events()));
    assert_eq!(event_writes(&w), Vec::<String>::new());
    assert_eq!(
        (rows(&w, SHOWN), rows(&w, UNSELECTED), rows(&w, STATEMENTS)),
        before
    );
    // The replacement's content was stored already: nothing is stored twice.
    assert_eq!(rows(&w, "SELECT count(*) AS n FROM content_group"), groups);
}

#[test]
fn a_replaced_chain_keeps_only_the_events_its_new_parse_states() {
    let w = test_archive();
    w.store_reading(
        stating(
            "chain",
            Route::Live,
            vec![
                stated("kept", 1_000, (0, 10)),
                stated("dropped", 2_000, (10, 20)),
                stated("shared", 3_000, (20, 30)),
            ],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.store_reading(
        stating("other", Route::Live, vec![stated("shared", 3_000, (0, 10))]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    let before = rows(
        &w,
        "SELECT e.pk AS shown, p.pk AS survivor
        FROM event e JOIN event_parse p ON p.event_id=e.id JOIN input_key i ON i.pk=p.input_pk
        WHERE e.kind='shared' AND i.id='other'",
    );
    assert_eq!(before.len(), 1);
    assert_eq!(
        rows(
            &w,
            "SELECT 1 AS selected FROM event e
        JOIN event_parse p ON p.pk=e.statement_pk JOIN input_key i ON i.pk=p.input_pk
        WHERE e.kind='shared' AND i.id='chain'"
        )
        .len(),
        1
    );
    record_event_writes(&w);

    // The new parse states `kept` as before, no longer states `dropped` or
    // `shared`, and states `added`.
    replace(
        &w,
        stating(
            "chain",
            Route::Live,
            vec![
                stated("kept", 1_000, (0, 10)),
                stated("added", 4_000, (30, 40)),
            ],
        ),
    );
    assert_eq!(
        rows(&w, STATEMENTS)
            .iter()
            .map(|row| (row["input"].clone(), row["kind"].clone()))
            .collect::<Vec<_>>(),
        [
            (json!("chain"), json!("kept")),
            (json!("other"), json!("shared")),
            (json!("chain"), json!("added")),
        ]
    );
    // `shared` is shown from the statement that remains.
    assert_eq!(
        rows(&w, SHOWN)
            .iter()
            .map(|row| (row["kind"].clone(), row["input"].clone()))
            .collect::<Vec<_>>(),
        [
            (json!("kept"), json!("chain")),
            (json!("shared"), json!("other")),
            (json!("added"), json!("chain")),
        ]
    );
    assert_eq!(rows(&w, UNSELECTED), Vec::<Json>::new());
    let writes = event_writes(&w);
    assert_eq!(
        writes,
        [
            "delete dropped",
            "delete statement dropped",
            "delete statement shared",
            "insert added",
            "insert statement added",
            "update shared",
        ]
    );
    assert_eq!(
        rows(
            &w,
            "SELECT pk AS shown,statement_pk AS survivor FROM event WHERE kind='shared'"
        ),
        before
    );
}

#[test]
fn restating_a_selected_event_updates_it_under_the_same_source_key() {
    let w = test_archive();
    let read = |kind, at| {
        let mut batch = stating("chain", Route::Live, vec![stated(kind, at, (0, 10))]);
        batch.parse[0].output.events[0].id = Some("1".repeat(64));
        batch
    };
    w.store_reading(read("before", 1_000), Some(&SOURCE_RECORD))
        .unwrap();
    let keys = "SELECT e.pk,p.pk AS statement_pk FROM event e
                JOIN event_parse p ON p.pk=e.statement_pk";
    let before = rows(&w, keys);
    assert_eq!(before.len(), 1);
    record_event_writes(&w);

    replace(&w, read("after", 2_000));
    assert_eq!(rows(&w, keys), before);
    assert_eq!(
        rows(&w, "SELECT kind,at FROM event"),
        [json!({"kind": "after", "at": 2_000})]
    );
    assert_eq!(
        rows(
            &w,
            "SELECT kind,at,source_start,source_length FROM event_parse"
        ),
        [json!({"kind": "after", "at": 2_000, "source_start": 0, "source_length": 10})]
    );
    assert_eq!(event_writes(&w), ["update after", "update statement after"]);
}

#[test]
fn changing_only_the_winners_precision_replaces_the_projected_interval() {
    use polylogue_model::Precision;

    let w = test_archive();
    let reading = |input: &str, route, precision| {
        let mut event = stated("shared", 1_000, (0, 10));
        event.at_precision = Some(precision);
        stating(input, route, vec![event])
    };
    w.store_reading(
        reading("winner", Route::Live, Precision::Instant),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    record_event_writes(&w);
    // Neither the event ID nor the hash of its data includes precision.
    replace(&w, reading("winner", Route::Live, Precision::Second));
    w.store_reading(
        reading("other", Route::Capture, Precision::Minute),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    assert_eq!(
        rows(&w, "SELECT at,at_until,at_precision FROM event"),
        [json!({"at":1000,"at_until":2000,"at_precision":"second"})]
    );
    assert_eq!(
        event_writes(&w),
        [
            "insert statement shared",
            "update shared",
            "update statement shared"
        ]
    );
}

#[test]
fn the_latest_revision_can_elect_an_older_chain_of_the_same_event() {
    let w = test_archive();
    let reading = |at| {
        let mut read = stating("file", Route::Live, vec![stated("marker", at, (0, 10))]);
        read.parse[0].output.events[0].id = Some("2".repeat(64));
        read
    };
    let selected = "SELECT p.chain,e.at FROM event e JOIN event_parse p ON p.pk=e.statement_pk";
    w.store_reading(reading(1_000), Some(&[b'a'; 100])).unwrap();
    let mut rewrite = reading(2_000);
    rewrite.change = Change::Rewritten;
    w.store_reading(rewrite, Some(&[b'b'; 100])).unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    assert_eq!(rows(&w, selected), [json!({"chain":2,"at":2000})]);

    let mut back = reading(1_000);
    back.change = Change::Rewritten;
    back.parse.clear();
    assert_eq!(w.store_reading(back, Some(&[b'a'; 100])).unwrap().chain, 1);
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    assert_eq!(rows(&w, selected), [json!({"chain":1,"at":1000})]);
    assert_eq!(rows(&w, STATEMENTS).len(), 2);
}

#[test]
fn adding_a_supplier_and_renaming_a_winner_in_one_batch_reselects_across_pages() {
    crate::writer::session_rows::set_events_per_page(1);
    let w = test_archive();
    let mut copied = stated("shared", 1_000, (10, 20));
    copied.session = Some(sid("copy"));
    let mut copy = batch("copy", Route::Live, 0, vec![], &["copy"]);
    copy.parse[0].output.push_event(copied);
    w.store_reading(copy, Some(&SOURCE_RECORD)).unwrap();
    w.store_reading(
        stating(
            "native",
            Route::Capture,
            vec![stated("shared", 1_000, (0, 10))],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    assert_eq!(rows(&w, SHOWN).len(), 2);
    // The same parse adds a third supplier for the native ID and renames
    // the live copy to that ID. Comparing only the newcomer with the old
    // native winner would miss the live statement.
    let mut names = stating(
        "third",
        Route::Capture,
        vec![stated("shared", 1_000, (0, 10))],
    );
    names.parse[0].output.sessions[0].aliases.push(sid("copy"));
    w.store_reading(names, Some(&SOURCE_RECORD)).unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    assert_eq!(
        rows(&w, SHOWN),
        [json!({"kind":"shared","input":"copy","session":"claude-code:s"})]
    );
    assert_eq!(
        rows(&w, UNSELECTED),
        [
            json!({"kind":"shared","input":"native"}),
            json!({"kind":"shared","input":"third"}),
        ]
    );
    // Another session explicitly uses the original name of the copy.
    // Composing just that session must not take the statement chosen from the copy.
    let mut other = batch("other", Route::Capture, 0, vec![], &["other"]);
    let mut event = stated("separate", 2_000, (0, 10));
    event.session = Some(sid("other"));
    other.parse[0].output.push_event(event);
    let copy_id = rows(&w, "SELECT event_id FROM event_parse WHERE source_start=10");
    other.parse[0].output.events[0].id = Some(copy_id[0]["event_id"].as_str().unwrap().to_owned());
    w.store_reading(other.clone(), Some(&SOURCE_RECORD))
        .unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    other.parse[0].output.sessions[0].kind = SessionKind::Compaction;
    replace(&w, other);
    assert_eq!(
        rows(&w, SHOWN),
        [
            json!({"kind":"shared","input":"copy","session":"claude-code:s"}),
            json!({"kind":"separate","input":"other","session":"claude-code:other"}),
        ]
    );
    replace(&w, batch("copy", Route::Live, 0, vec![], &["copy"]));
    assert_eq!(
        rows(&w, SHOWN),
        [
            json!({"kind":"shared","input":"native","session":"claude-code:s"}),
            json!({"kind":"separate","input":"other","session":"claude-code:other"}),
        ]
    );
    assert_eq!(rows(&w, STATEMENTS).len(), 3);
}

const SHOWN_EVENT: &str = "SELECT e.id, e.kind, i.id AS input, s.id AS session FROM event e
    JOIN event_parse p ON p.pk=e.statement_pk JOIN input_key i ON i.pk=p.input_pk
    JOIN session s ON s.pk=e.session_pk";

fn aliased_event_with_unrelated_selection(alias_first: bool) -> (TestArchive, String, String) {
    crate::writer::session_rows::set_events_per_page(1);
    let w = test_archive();
    let mut copied = stated("copied", 1_000, (10, 20));
    let shown_id = crate::encoding::event_content_id(&copied).unwrap();
    copied.session = Some(sid("copy"));
    let copy_id = crate::encoding::event_content_id(&copied).unwrap();
    assert_ne!(copy_id, shown_id);
    let mut copy = batch("copy", Route::Capture, 0, vec![], &["copy"]);
    copy.parse[0].output.push_event(copied);
    w.store_reading(copy, Some(&SOURCE_RECORD)).unwrap();
    assert_eq!(
        rows(&w, SHOWN_EVENT),
        [json!({"id": copy_id, "kind": "copied", "input": "copy", "session": "claude-code:copy"})]
    );

    let mut names = stating("names", Route::Live, vec![]);
    names.parse[0].output.sessions[0].aliases.push(sid("copy"));
    let mut other = batch("other", Route::Live, 0, vec![], &["other"]);
    let mut explicit = stated("explicit", 2_000, (30, 40));
    explicit.session = Some(sid("other"));
    other.parse[0].output.push_event(explicit);
    other.parse[0].output.events[0].id = Some(shown_id.clone());

    if alias_first {
        w.store_reading(names, Some(&SOURCE_RECORD)).unwrap();
        assert_eq!(
            rows(&w, SHOWN_EVENT),
            [
                json!({"id": shown_id, "kind": "copied", "input": "copy", "session": "claude-code:s"})
            ]
        );
        w.store_reading(other, Some(&SOURCE_RECORD)).unwrap();
    } else {
        w.store_reading(other, Some(&SOURCE_RECORD)).unwrap();
        w.store_reading(names, Some(&SOURCE_RECORD)).unwrap();
    }
    assert_eq!(
        rows(&w, SHOWN_EVENT),
        [
            json!({"id": shown_id, "kind": "explicit", "input": "other", "session": "claude-code:other"})
        ]
    );
    assert_eq!(
        rows(&w, STATEMENTS),
        [
            json!({"event": copy_id, "input": "copy", "chain": 1, "kind": "copied", "at": 1_000}),
            json!({"event": shown_id, "input": "other", "chain": 1, "kind": "explicit", "at": 2_000}),
        ]
    );
    (w, copy_id, shown_id)
}

#[test]
fn an_unrelated_event_winner_keeps_the_aliased_sources_traceable() {
    let found = [false, true].map(|alias_first| {
        let (w, _, _) = aliased_event_with_unrelated_selection(alias_first);
        let pool = ReadPool::open(&w.archive).unwrap();
        let reader = pool.reader().unwrap();
        let conn = reader.conn().unwrap();
        let pk = conn
            .query_row("SELECT pk FROM event", [], |r| r.get(0))
            .unwrap();
        let mut sources: Vec<_> = crate::writer::session_rows::event_parses(conn, pk)
            .unwrap()
            .into_iter()
            .map(|p| (p.input, p.chain, p.start, p.end))
            .collect();
        sources.sort_unstable();
        sources
    });
    let expected = vec![
        ("copy".to_owned(), 1, Some(10), Some(20)),
        ("other".to_owned(), 1, Some(30), Some(40)),
    ];
    assert_eq!(found, [expected.clone(), expected]);
}

#[test]
fn withdrawing_an_unrelated_event_winner_keeps_the_aliased_event() {
    let found = [false, true].map(|alias_first| {
        let (w, copy_id, shown_id) = aliased_event_with_unrelated_selection(alias_first);
        replace(&w, batch("other", Route::Live, 0, vec![], &["other"]));
        assert_eq!(
            rows(&w, STATEMENTS),
            [json!({"event": copy_id, "input": "copy", "chain": 1, "kind": "copied", "at": 1_000})]
        );
        (rows(&w, SHOWN_EVENT), shown_id)
    });
    for (shown, shown_id) in found {
        assert_eq!(
            shown,
            [
                json!({"id": shown_id, "kind": "copied", "input": "copy", "session": "claude-code:s"})
            ]
        );
    }
}

fn follows(session: &str) -> Event {
    Event {
        session: Some(sid("s")),
        kind: "followed".into(),
        at: None,
        at_quality: polylogue_model::TimeQuality::Unknown,
        at_precision: None,
        at_until: None,
        after: Some(MessageId::parse(&format!("claude-code:{session}~m")).unwrap()),
        range: Some((10, 11)),
        data: json!({}),
    }
}

/// The session's message and the copy's statement of it: the copy names it
/// by a content name of the copy, which the session recording the copy
/// shows under its own.
fn copy_and_own_message() -> Vec<MessageRow> {
    vec![
        row(10, text_message("s~m", "s", Role::User, "text", None)),
        MessageRow {
            id_kind: polylogue_model::IdKind::Content,
            ..row(10, text_message("c~m", "c", Role::User, "text", None))
        },
    ]
}

#[test]
fn a_multipart_replacement_names_an_event_using_the_restored_alias() {
    use polylogue_model::bundle::StatedSource;

    let mut original = batch("chain", Route::Live, 0, copy_and_own_message(), &["s"]);
    original.parse[0].output.sessions[0].aliases.push(sid("c"));

    // The same session and anchor survive. Only the second callback says
    // that c names s, after the first has placed an event after c~m.
    let mut revised = original.clone();
    let first = &mut revised.parse[0];
    first.output.sessions[0].aliases.clear();
    first.output.push_event(follows("c"));
    first.parsed_upto = 50;
    first.at_end = false;
    let mut last = ParsePart::new(Output::default(), counts(0), 50..original.length, true);
    last.output.sessions = original.parse[0].output.sessions.clone();
    revised.parse.push(last);
    for part in &mut revised.parse {
        part.parse_version = "synthetic=2".into();
    }

    let fresh = test_archive();
    fresh
        .store_reading(revised.clone(), Some(&SOURCE_RECORD))
        .unwrap();

    let replaced = test_archive();
    let stored = replaced
        .store_reading(original, Some(&SOURCE_RECORD))
        .unwrap();
    let mut replacement = Replacement::new().unwrap();
    for part in revised.parse {
        replacement.push(part).unwrap();
    }
    replaced
        .writer
        .replace_chain(revised.input, stored.chain, stored.length, replacement)
        .unwrap();

    let shown = follows("s");
    let id = crate::encoding::event_content_id(&shown).unwrap();
    assert_ne!(
        id,
        crate::encoding::event_content_id(&follows("c")).unwrap()
    );
    let read = |w: &TestArchive| {
        let pool = ReadPool::open(&w.archive).unwrap();
        let reader = pool.reader().unwrap();
        assert_eq!(
            reader.query("SELECT id, position FROM event", &[]).unwrap(),
            [json!({"id": id, "position": 10})]
        );
        reader.event_record(&id).unwrap().unwrap()
    };
    let record = read(&fresh);
    assert_eq!(record.event, shown);
    assert_eq!(record.reference, format!("event:{id}"));
    assert_eq!(record.identity.id, id);
    assert_eq!(
        record.identity.sources,
        [StatedSource {
            input: "chain".into(),
            source: "claude-code".into(),
            source_chain: 1,
            source_start: Some(10),
            source_end: Some(11),
        }]
    );
    assert_eq!(read(&replaced), record);
}

/// One step states an event twice: once following a copy's message and
/// once following the session's own. The session records the copy, so the
/// two statements select one displayed event, whether the message they
/// follow arrived before or after them.
#[test]
fn one_step_stating_an_event_under_a_copy_and_the_session_writes_one_row() {
    let found = |message_first: bool| {
        let w = test_archive();
        let mut names = batch("names", Route::Live, 0, Vec::new(), &["s"]);
        names.parse[0].output.sessions[0].aliases.push(sid("c"));
        let message = batch("message", Route::Capture, 0, copy_and_own_message(), &["s"]);
        let both = stating("events", Route::Live, vec![follows("c"), follows("s")]);
        let order = if message_first {
            [names, message, both]
        } else {
            [names, both, message]
        };
        for read in order {
            w.store_reading(read, Some(&SOURCE_RECORD)).unwrap();
            assert!(w.writer.flush().unwrap().errors.is_empty());
        }
        let pool = ReadPool::open(&w.archive).unwrap();
        let reader = pool.reader().unwrap();
        let conn = reader.conn().unwrap();
        let (event_pk, selected): (i64, i64) = conn
            .query_row("SELECT pk,statement_pk FROM event", [], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })
            .unwrap();
        let evidence = crate::writer::session_rows::event_parses(conn, event_pk).unwrap();
        assert_eq!(evidence.len(), 2);
        assert!(evidence.iter().any(|source| source.pk == selected));
        assert!(evidence.iter().all(|source| source.input == "events"));
        (
            rows(
                &w,
                "SELECT e.position,e.after_message_id AS after,p.after_message_id AS stated_after
                 FROM event e JOIN event_parse p ON p.pk=e.statement_pk",
            ),
            rows(
                &w,
                "SELECT p.after_message_id AS after FROM event_parse p
                 WHERE NOT EXISTS(SELECT 1 FROM event e WHERE e.statement_pk=p.pk)",
            ),
        )
    };
    let message_first = found(true);
    assert_eq!(message_first, found(false));
    assert_eq!(
        message_first,
        (
            vec![
                json!({"position": 10, "after": "claude-code:s~m", "stated_after": "claude-code:s~m"})
            ],
            vec![json!({"after": "claude-code:c~m"})],
        )
    );
}

/// A hook event of session `s` at one instant. The recorder of summer 2026
/// wrote it to one file with `id` and to another without.
fn hook_line(id: Option<&str>, prompt: &str, start: u64) -> Event {
    let mut event = stated("hook_user_prompt_submit", 1_000, (start, start + 10));
    event.data = json!({"prompt": prompt});
    if let Some(id) = id {
        event.data["event_id"] = json!(id);
    }
    event
}

/// Each shown event's name with the number of statements shown as it.
fn named(w: &TestArchive) -> Vec<(String, i64)> {
    rows(
        w,
        "SELECT e.id, (SELECT count(*) FROM event_parse p
             WHERE coalesce(p.shown_as,p.event_id)=e.id) AS statements
         FROM event e ORDER BY e.id",
    )
    .iter()
    .map(|row| {
        (
            row["id"].as_str().unwrap().to_owned(),
            row["statements"].as_i64().unwrap(),
        )
    })
    .collect()
}

fn event_name(event: &Event) -> String {
    crate::encoding::event_content_id(event).unwrap()
}

/// The lines two recorders wrote: two prompts of equal text in one second
/// and one of another text with an ID each, the same without, and one that
/// only the recorder without IDs kept.
fn two_recorders() -> [(&'static str, Vec<Event>); 2] {
    [
        (
            "with-ids",
            vec![
                hook_line(Some("a"), "again", 0),
                hook_line(Some("b"), "again", 10),
                hook_line(Some("c"), "other", 20),
            ],
        ),
        (
            "without-ids",
            vec![
                hook_line(None, "again", 0),
                hook_line(None, "other", 10),
                hook_line(None, "alone", 20),
            ],
        ),
    ]
}

/// The four events of [`two_recorders`] with their statements.
fn events_of_both() -> Vec<(String, i64)> {
    let name = |id, prompt| event_name(&hook_line(id, prompt, 0));
    let equal = [name(Some("a"), "again"), name(Some("b"), "again")];
    let first = equal.iter().min().unwrap().clone();
    let second = equal.iter().max().unwrap().clone();
    let mut events = vec![
        (first, 2),
        (second, 1),
        (name(Some("c"), "other"), 2),
        (name(None, "alone"), 1),
    ];
    events.sort();
    events
}

#[test]
fn an_event_two_recorders_wrote_is_shown_once_whichever_is_read_first() {
    let read = |mut inputs: Vec<(&'static str, Vec<Event>)>, reverse: bool| {
        if reverse {
            inputs.reverse();
        }
        let w = test_archive();
        for (input, events) in inputs {
            w.store_reading(stating(input, Route::Live, events), Some(&SOURCE_RECORD))
                .unwrap();
        }
        w
    };
    for reverse in [false, true] {
        let w = read(two_recorders().into(), reverse);
        assert_eq!(named(&w), events_of_both(), "reverse: {reverse}");
        assert_eq!(
            rows(&w, "SELECT count(*) AS n FROM event_parse"),
            [json!({"n": 6})]
        );
    }
    // One file can hold the lines of both, as the converted day files do.
    let [(_, mut all), (_, without)] = two_recorders();
    for (n, mut event) in without.into_iter().enumerate() {
        event.range = Some((100 + 10 * n as u64, 110 + 10 * n as u64));
        all.push(event);
    }
    assert_eq!(named(&read(vec![("both", all)], false)), events_of_both());
}

#[test]
fn a_line_that_names_its_process_is_no_second_recording() {
    let mut own = hook_line(Some("a"), "again", 0);
    own.data["harness_pid"] = json!(41);
    let w = test_archive();
    for (input, event) in [("own", own.clone()), ("other", hook_line(None, "again", 0))] {
        w.store_reading(
            stating(input, Route::Live, vec![event]),
            Some(&SOURCE_RECORD),
        )
        .unwrap();
    }
    let mut expected = vec![
        (event_name(&own), 1),
        (event_name(&hook_line(None, "again", 0)), 1),
    ];
    expected.sort();
    assert_eq!(named(&w), expected);
}

#[test]
fn withdrawing_either_recording_leaves_the_event_of_the_other() {
    let start = || {
        let w = test_archive();
        for (input, events) in two_recorders() {
            w.store_reading(stating(input, Route::Live, events), Some(&SOURCE_RECORD))
                .unwrap();
        }
        w
    };
    let name = |id, prompt| event_name(&hook_line(id, prompt, 0));
    let sorted = |mut events: Vec<(String, i64)>| {
        events.sort();
        events
    };

    // Without the lines that have no ID, each other line is its own event.
    let w = start();
    replace(
        &w,
        stating(
            "without-ids",
            Route::Live,
            vec![hook_line(None, "alone", 20)],
        ),
    );
    assert_eq!(
        named(&w),
        sorted(vec![
            (name(Some("a"), "again"), 1),
            (name(Some("b"), "again"), 1),
            (name(Some("c"), "other"), 1),
            (name(None, "alone"), 1),
        ])
    );

    // Without the first of two equal events, the line is shown as the second;
    // without "c", its line is an event of its own.
    let w = start();
    let (first, second) = if name(Some("a"), "again") < name(Some("b"), "again") {
        ("a", "b")
    } else {
        ("b", "a")
    };
    assert!(named(&w).contains(&(name(Some(first), "again"), 2)));
    replace(
        &w,
        stating(
            "with-ids",
            Route::Live,
            vec![hook_line(Some(second), "again", 10)],
        ),
    );
    assert_eq!(
        named(&w),
        sorted(vec![
            (name(Some(second), "again"), 2),
            (name(None, "other"), 1),
            (name(None, "alone"), 1),
        ])
    );
}

/// Lines of a session's copy follow it to the session shown, together.
#[test]
fn an_event_two_recorders_wrote_moves_with_its_copied_session() {
    for alias_first in [false, true] {
        let w = test_archive();
        let name_copy = || {
            let mut names = stating("names", Route::Live, vec![]);
            names.parse[0].output.sessions[0].aliases.push(sid("copy"));
            w.store_reading(names, Some(&SOURCE_RECORD)).unwrap();
        };
        if alias_first {
            name_copy();
        }
        for (input, id) in [("without-ids", None), ("with-ids", Some("a"))] {
            let mut line = hook_line(id, "again", 0);
            line.session = Some(sid("copy"));
            let mut read = batch(input, Route::Live, 0, vec![], &["copy"]);
            read.parse[0].output.push_event(line);
            w.store_reading(read, Some(&SOURCE_RECORD)).unwrap();
        }
        if !alias_first {
            name_copy();
        }
        assert!(w.writer.flush_rows().unwrap().errors.is_empty());
        assert_eq!(
            named(&w),
            [(event_name(&hook_line(Some("a"), "again", 0)), 2)],
            "alias first: {alias_first}"
        );
    }
}
