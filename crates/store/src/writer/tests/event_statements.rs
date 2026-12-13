//! Every event claim retains its source independently of which claim the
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

/// One step states an event twice: once following a copy's message and
/// once following the session's own. The session records the copy, so the
/// two statements select one displayed event, whether the message they
/// follow arrived before or after them.
#[test]
fn one_step_stating_an_event_under_a_copy_and_the_session_writes_one_row() {
    let follows = |session: &str| Event {
        session: Some(sid("s")),
        kind: "followed".into(),
        at: None,
        at_quality: polylogue_model::TimeQuality::Unknown,
        at_precision: None,
        at_until: None,
        after: Some(MessageId::parse(&format!("claude-code:{session}~m")).unwrap()),
        range: None,
        data: json!({}),
    };
    let found = |message_first: bool| {
        let w = test_archive();
        let mut names = batch("names", Route::Live, 0, Vec::new(), &["s"]);
        names.parse[0].output.sessions[0].aliases.push(sid("c"));
        let message = batch(
            "message",
            Route::Capture,
            0,
            vec![row(10, text_message("s~m", "s", Role::User, "text", None))],
            &["s"],
        );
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
