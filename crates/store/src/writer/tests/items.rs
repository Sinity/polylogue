use super::*;

fn stored(w: &TestArchive, session: &str) -> crate::items::StoredItems {
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    reader.item_index(&sid(session)).unwrap().expect("indexed")
}

/// The stored index lists a header, then one entry per stored block, each
/// named by its source block position (`EntryKind`: one message gives a
/// header entry and one entry per stored block): `(block, kind)` in order.
pub(super) fn assert_entry_kinds(
    w: &TestArchive,
    session: &str,
    expected: &[(Option<u64>, polylogue_model::read::EntryKind)],
) {
    let found: Vec<_> = stored(w, session)
        .entries
        .iter()
        .map(|entry| match &entry.key {
            polylogue_model::read::EntryKey::Message { block, .. } => (*block, entry.kind),
            other => panic!("unexpected key {other:?}"),
        })
        .collect();
    assert_eq!(found, expected, "session {session}");
}

/// The stored index equals entries computed from the rows alone.
pub(super) fn assert_matches_rows(w: &TestArchive, session: &str) {
    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    let index = reader.item_index(&sid(session)).unwrap().expect("indexed");
    let computed =
        crate::summary::lines::computed_entries(reader.conn().unwrap(), index.session_pk).unwrap();
    assert_eq!(index.entries, computed, "session {session}");
    // What is stored beside the entries equals a recount of every entry.
    let classes = polylogue_model::read::entry_classes(&computed);
    let (columns, entries, total) =
        crate::summary::lines::stored_columns(reader.conn().unwrap(), index.session_pk).unwrap();
    assert_eq!(entries, computed.len() as u64, "session {session}");
    let mut running = polylogue_model::read::ItemCounts::default();
    let units: Vec<bool> = {
        let conn = reader.conn().unwrap();
        let mut statement = conn
            .prepare(
                "SELECT source_key IS NOT NULL FROM transcript_line WHERE session_pk = ?1 ORDER BY position",
            )
            .unwrap();
        statement
            .query_map([index.session_pk], |row| row.get::<_, bool>(0))
            .unwrap()
            .map(|unit| unit.unwrap())
            .collect()
    };
    for (at, ((entry, class), (stored_class, call_id, counts))) in
        computed.iter().zip(&classes).zip(&columns).enumerate()
    {
        assert_eq!(stored_class, class, "session {session} entry {at}");
        assert_eq!(call_id, &entry.call_id, "session {session} entry {at}");
        assert_eq!(
            counts.as_ref(),
            units[at].then_some(&running),
            "session {session} entry {at}"
        );
        running.add(entry, *class);
    }
    assert_eq!(total, running, "session {session}");
}

/// What the transcript line runs of `work` read and wrote: event rows,
/// units placed, messages made from their blocks, lines written.
fn lines_counted<T>(work: impl FnOnce() -> T) -> (T, [u64; 4]) {
    let before = crate::summary::lines::counted::now();
    let out = work();
    let after = crate::summary::lines::counted::now();
    (out, [0, 1, 2, 3].map(|n| after[n] - before[n]))
}

fn message(id: &str, role: Role, text: &str) -> Message {
    text_message(id, "s", role, text, Some("end_turn"))
}

#[test]
fn an_unrecorded_eviction_and_an_empty_one_stay_apart_when_stored() {
    for evicted in [None, Some(Vec::new())] {
        let w = test_archive();
        let mut input = batch("boundary", Route::Live, 0, vec![], &["s"]);
        input.parse[0].output.push_event(Event {
            range: Some((0, 1)),
            ..Event::new(
                Some(sid("s")),
                "compaction",
                None,
                serde_json::to_value(polylogue_model::CompactionBoundary {
                    evicted: evicted.clone(),
                    ..Default::default()
                })
                .unwrap(),
            )
        });
        w.store_reading(input, Some(&SOURCE_RECORD)).unwrap();
        assert!(w.writer.flush().unwrap().errors.is_empty());
        let boundaries: Vec<_> = stored(&w, "s")
            .entries
            .into_iter()
            .filter_map(|entry| entry.compaction)
            .collect();
        assert_eq!(boundaries.len(), 1);
        assert_eq!(boundaries[0].evicted, evicted);
        assert_matches_rows(&w, "s");
    }
}

#[test]
fn identical_lower_priority_messages_leave_items_unchanged() {
    let w = test_archive();
    let messages: Vec<_> = (0..256)
        .map(|n| {
            let mut m = message(&format!("m{n}"), Role::Assistant, "same answer");
            m.at = Timestamp::from_unix_ms(1000 + n * 10);
            row(n as u64 / 3, m)
        })
        .collect();
    // The shown place comes from the input that sorts first.
    let main = input_sorting_before("z-extra", "a-main");
    w.store_reading(
        batch(&main, Route::Live, 0, messages.clone(), &["s"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.writer.flush().unwrap();
    let before = stored(&w, "s");
    let conn = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    conn.execute_batch(
        "CREATE TABLE test_message_updates(n INTEGER NOT NULL);
         INSERT INTO test_message_updates VALUES(0);
         CREATE TRIGGER test_message_updates AFTER UPDATE OF
         statement_pk,session_order,in_progress ON message
         BEGIN UPDATE test_message_updates SET n=n+1; END;",
    )
    .unwrap();
    let (report, counted) = lines_counted(|| {
        w.store_reading(
            batch("z-extra", Route::Capture, 0, messages, &[]),
            Some(&SOURCE_RECORD),
        )
        .unwrap();
        w.writer.flush().unwrap()
    });
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let claims: i64 = conn
        .query_row("SELECT count(*) FROM message_parse", [], |r| r.get(0))
        .unwrap();
    assert_eq!(claims, 512);
    assert_eq!(stored(&w, "s").entries, before.entries);
    assert_matches_rows(&w, "s");
    let updates: i64 = conn
        .query_row("SELECT n FROM test_message_updates", [], |r| r.get(0))
        .unwrap();
    assert_eq!(
        (updates, counted[2], counted[3]),
        (0, 0, 0),
        "unchanged displayed message updates, message bodies read and lines written"
    );
}

#[test]
fn a_new_citation_chain_does_not_reread_unchanged_message_items() {
    let w = test_archive();
    let messages: Vec<_> = (0..256)
        .map(|n| {
            let mut m = message(&format!("m{n}"), Role::Assistant, "same answer");
            m.at = Timestamp::from_unix_ms(1000 + n * 10);
            row(n as u64 / 3, m)
        })
        .collect();
    w.store_reading(
        batch("main", Route::Live, 0, messages.clone(), &["s"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.writer.flush().unwrap();
    let before = stored(&w, "s").entries;
    let mut rewrite = batch("main", Route::Live, 0, messages, &[]);
    rewrite.change = Change::Rewritten;
    let (report, counted) = lines_counted(|| {
        w.store_reading(rewrite, Some(&[b'x'; 100])).unwrap();
        w.writer.flush().unwrap()
    });
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let conn = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    assert_eq!(
        conn.query_row(
            "SELECT count(*) FROM message m JOIN message_parse chosen ON chosen.pk=m.statement_pk
             WHERE chosen.chain=2",
            [],
            |r| r.get::<_, i64>(0)
        )
        .unwrap(),
        256
    );
    assert_eq!(
        conn.query_row("SELECT count(*) FROM message_parse", [], |r| r
            .get::<_, i64>(0))
            .unwrap(),
        512
    );
    assert_eq!(stored(&w, "s").entries, before);
    assert_matches_rows(&w, "s");
    assert_eq!(
        (counted[2], counted[3]),
        (0, 0),
        "citation-only changes keep every message's lines"
    );
}

#[test]
fn removing_a_redundant_source_invalidates_derivations() {
    let w = test_archive();
    let replacement = MessageRow {
        id_kind: polylogue_model::IdKind::Content,
        ..row(10, message("shared", Role::User, "same prompt"))
    };
    let main = input_sorting_before("z-copy", "a-main");
    for (input, route, sessions) in [
        (main.as_str(), Route::Live, &["s"][..]),
        ("z-copy", Route::Capture, &[][..]),
    ] {
        w.store_reading(
            batch(input, route, 0, vec![replacement.clone()], sessions),
            Some(&SOURCE_RECORD),
        )
        .unwrap();
        assert!(w.writer.flush().unwrap().errors.is_empty());
    }
    w.writer.summarize().unwrap();
    let before = stored(&w, "s").entries;
    let conn = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    assert_eq!(
        conn.query_row("SELECT count(*) FROM summary_pending", [], |r| r
            .get::<_, i64>(0))
            .unwrap(),
        0
    );
    conn.execute_batch(
        "CREATE TABLE test_message_updates(n INTEGER NOT NULL);
         INSERT INTO test_message_updates VALUES(0);
         CREATE TRIGGER test_message_updates AFTER UPDATE OF
         statement_pk,session_order,in_progress ON message
         BEGIN UPDATE test_message_updates SET n=n+1; END;",
    )
    .unwrap();
    let folded = crate::summary::rows_summarized();
    let mut empty = batch("z-copy", Route::Capture, 0, vec![], &[]);
    empty.change = Change::Rewritten;
    w.store_reading(empty, Some(&[b'x'; 100])).unwrap();
    let report = w.writer.flush_rows().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(
        conn.query_row("SELECT count(*) FROM current_message_parse", [], |r| r
            .get::<_, i64>(0))
            .unwrap(),
        1
    );
    assert_eq!(
        conn.query_row("SELECT n FROM test_message_updates", [], |r| r
            .get::<_, i64>(0))
            .unwrap(),
        0
    );
    // The summary worker runs on its own after each commit and may already
    // have taken the session's pending mark: the removal marked it when its
    // summary is computed again by the time a summary pass ends.
    w.writer.summarize().unwrap();
    assert!(
        crate::summary::rows_summarized() > folded,
        "source membership remains an input to session derivations"
    );
    let (entries, counted) = lines_counted(|| stored(&w, "s").entries);
    assert_eq!(entries, before);
    assert_eq!((counted[2], counted[3]), (0, 0), "{counted:?}");
}

#[test]
fn an_append_moves_only_the_append_counter() {
    let w = test_archive();
    w.store_reading(
        batch(
            "i1",
            Route::Live,
            0,
            vec![row(10, message("a", Role::User, "question"))],
            &["s"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.writer.flush().unwrap();
    let before = stored(&w, "s");
    for n in 1..=20u64 {
        w.store_reading(
            batch(
                "i1",
                Route::Live,
                n * 100,
                vec![row(
                    n * 100 + 10,
                    message(&format!("m{n}"), Role::Assistant, "more"),
                )],
                &["s"],
            ),
            Some(&SOURCE_RECORD),
        )
        .unwrap();
        w.writer.flush().unwrap();
    }
    let after = stored(&w, "s");
    assert_eq!(after.rewrite_version, before.rewrite_version);
    assert_eq!(after.append_seq, before.append_seq + 20);
    assert_eq!(after.entries[..before.entries.len()], before.entries[..]);
    assert_matches_rows(&w, "s");
}

#[test]
fn a_changed_earlier_message_moves_the_rewrite_version() {
    let w = test_archive();
    w.store_reading(
        batch(
            "i1",
            Route::Live,
            0,
            vec![
                row(0, text_message("r", "s", Role::Assistant, "part", None)),
                row(10, message("q", Role::User, "later question")),
            ],
            &["s"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.writer.flush().unwrap();
    let before = stored(&w, "s");
    w.store_reading(
        batch(
            "i1",
            Route::Live,
            100,
            vec![row(
                0,
                text_message(
                    "r",
                    "s",
                    Role::Assistant,
                    "part, said otherwise",
                    Some("end_turn"),
                ),
            )],
            &["s"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.writer.flush().unwrap();
    let after = stored(&w, "s");
    assert!(after.rewrite_version > before.rewrite_version);
    assert_matches_rows(&w, "s");
}

/// The last line of a transcript may grow in place without making cursors
/// stale. Another text of the same length, alone or with a block after it,
/// is a rewrite, as is another content of an event.
#[test]
fn a_last_line_changed_at_the_same_length_moves_the_rewrite_version() {
    let said = |text: &str, more: Option<&str>| {
        let mut message = message("r", Role::Assistant, text);
        message
            .blocks
            .extend(more.map(|text| Block::Text { text: text.into() }));
        batch("i1", Route::Live, 0, vec![row(0, message)], &["s"])
    };
    let happened = |detail: &str| {
        let mut input = said("read the red page", None);
        let mut event = polylogue_model::batch::EventRow::from(Event {
            range: Some((50, 60)),
            ..Event::new(
                Some(sid("s")),
                "notice",
                Timestamp::from_unix_ms(9_000_000_000_000).map(|at| {
                    polylogue_model::SourceTime::intrinsic(at, polylogue_model::Precision::Instant)
                }),
                Json::from(detail),
            )
        });
        event.id = Some("claude-code:e".into());
        input.parse[0].output.events.push(event);
        input
    };
    let grown = said("read the red page", Some("and then the next"));
    for (first, then, rewritten) in [
        (
            said("read the red page", None),
            said("read the old page", None),
            true,
        ),
        (
            said("read the red page", None),
            said("read the old page", Some("and then the next")),
            true,
        ),
        (said("read the red page", None), grown, false),
        (happened("red"), happened("old"), true),
    ] {
        let w = test_archive();
        w.store_reading(first, Some(&SOURCE_RECORD)).unwrap();
        w.writer.flush().unwrap();
        let before = stored(&w, "s");
        w.store_reading(then, Some(&SOURCE_RECORD)).unwrap();
        w.writer.flush().unwrap();
        let after = stored(&w, "s");
        assert_eq!(
            after.rewrite_version > before.rewrite_version,
            rewritten,
            "{:?} then {:?}",
            before.entries,
            after.entries
        );
        assert_matches_rows(&w, "s");
    }
}

#[test]
fn a_newly_stored_parent_link_moves_the_child_rewrite_version() {
    let w = test_archive();
    w.store_reading(
        batch(
            "child-file",
            Route::Live,
            0,
            vec![row(
                0,
                text_message("c1", "child", Role::User, "go on", None),
            )],
            &["child"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.writer.flush().unwrap();
    let before = stored(&w, "child");
    let mut linked = batch("child-file", Route::Live, 100, vec![], &["child"]);
    linked.parse[0].output.links.push(polylogue_model::Link {
        parent: sid("parent"),
        child: sid("child"),
        kind: polylogue_model::LinkKind::Fork,
        copies_prefix: false,
        reason: None,
        branch_point: Some(MessageId::parse("claude-code:p1").unwrap()),
        call_id: None,
        evidence: "fixture".into(),
    });
    linked.parse[0].counts = counts(0);
    w.store_reading(linked, Some(&SOURCE_RECORD)).unwrap();
    w.writer.flush().unwrap();
    let after = stored(&w, "child");
    assert!(after.rewrite_version > before.rewrite_version);
    assert_eq!(after.entries, before.entries);
}

#[test]
fn a_growing_last_message_is_an_append() {
    let w = test_archive();
    let mut first = message("g", Role::Assistant, "start");
    first.stop_reason = None;
    w.store_reading(
        batch("i1", Route::Live, 0, vec![row(0, first.clone())], &["s"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.writer.flush().unwrap();
    let before = stored(&w, "s");
    let mut grown = first;
    grown.blocks.push(Block::Text {
        text: "and a second block".into(),
    });
    grown.stop_reason = Some("end_turn".into());
    w.store_reading(
        batch("i1", Route::Live, 100, vec![row(0, grown)], &["s"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.writer.flush().unwrap();
    let after = stored(&w, "s");
    assert_eq!(after.rewrite_version, before.rewrite_version);
    assert_eq!(after.entries.len(), before.entries.len() + 1);
    assert_matches_rows(&w, "s");
}

#[test]
fn an_event_naming_no_message_keeps_later_messages_appends() {
    let w = test_archive();
    let mut first = message("a", Role::User, "question");
    first.at = Timestamp::from_unix_ms(1_000);
    let mut opening = batch("i1", Route::Live, 0, vec![row(10, first)], &["s"]);
    opening.parse[0].output.push_event(polylogue_model::Event {
        session: Some(sid("s")),
        kind: "hook_run".into(),
        at: Timestamp::from_unix_ms(2_000),
        at_quality: polylogue_model::TimeQuality::Captured,
        at_precision: None,
        at_until: None,
        after: None,
        range: Some((20, 30)),
        data: serde_json::json!({"hook": "synthetic"}),
    });
    w.store_reading(opening, Some(&SOURCE_RECORD)).unwrap();
    w.writer.flush().unwrap();
    let before = stored(&w, "s");
    let mut later = message("b", Role::Assistant, "answer");
    later.at = Timestamp::from_unix_ms(3_000);
    w.store_reading(
        batch("i1", Route::Live, 100, vec![row(110, later)], &["s"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.writer.flush().unwrap();
    let after = stored(&w, "s");
    assert_eq!(after.rewrite_version, before.rewrite_version);
    assert_eq!(after.entries[..before.entries.len()], before.entries[..]);
    assert_eq!(
        after.entries[before.entries.len()].key,
        polylogue_model::read::EntryKey::header(&MessageId::parse("claude-code:b").unwrap())
    );
    assert_matches_rows(&w, "s");
}

fn hook_event(at: i64, range: (u64, u64)) -> polylogue_model::Event {
    polylogue_model::Event {
        session: Some(sid("s")),
        kind: "hook_run".into(),
        at: Timestamp::from_unix_ms(at),
        at_quality: polylogue_model::TimeQuality::Captured,
        at_precision: None,
        at_until: None,
        after: None,
        range: Some(range),
        data: serde_json::json!({"hook": "synthetic"}),
    }
}

/// An event moves with the message it names: when another reading gives the
/// message another time, when a repeat hides it and when the repeat is
/// withdrawn. The transcript's lines and the stored orders agree each time.
#[test]
fn an_event_moves_with_the_message_it_names() {
    let w = test_archive();
    let said = |id: &str, text: &str, at| {
        let mut m = message(id, Role::User, text);
        m.at = Timestamp::from_unix_ms(at);
        m
    };
    let units = || -> Vec<String> {
        assert_matches_rows(&w, "s");
        let pool = ReadPool::open(&w.archive).unwrap();
        let reader = pool.reader().unwrap();
        let ids = |sql: &str| -> Vec<String> {
            let conn = reader.conn().unwrap();
            let mut statement = conn.prepare(sql).unwrap();
            statement
                .query_map([], |row| row.get(0))
                .unwrap()
                .collect::<rusqlite::Result<_>>()
                .unwrap()
        };
        let lines = ids("SELECT coalesce(m.id, e.id) FROM transcript_line l
             LEFT JOIN message m ON m.pk = l.message_pk LEFT JOIN event e ON e.pk = l.event_pk
             WHERE l.source_key IS NOT NULL ORDER BY l.position");
        let stored = ids(
            "SELECT id FROM (SELECT id, session_order FROM message WHERE duplicate_of IS NULL
                             UNION ALL SELECT id, session_order FROM event)
             ORDER BY session_order, id",
        );
        assert_eq!(lines, stored);
        lines
            .iter()
            .map(|id| id.trim_start_matches("claude-code:").to_owned())
            .collect()
    };
    let store = |read: Batch| {
        let stored = w.store_reading(read, Some(&SOURCE_RECORD)).unwrap();
        let report = w.writer.flush().unwrap();
        assert!(report.errors.is_empty(), "{report:?}");
        stored
    };
    let mut captured = batch(
        "capture",
        Route::Capture,
        0,
        vec![
            row(10, said("named", "plan the work", 10_000)),
            row(20, said("next", "and then test it", 20_000)),
        ],
        &["s"],
    );
    captured.input.format = "browser-capture".into();
    let mut event = hook_event(50_000, (1, 2));
    event.after = Some(MessageId::parse("claude-code:named").unwrap());
    let mut events = batch("events", Route::Live, 0, Vec::new(), &["s"]);
    events.parse[0].output.push_event(event);
    events.parse[0].output.events[0].id = Some("event".into());
    store(captured);
    store(events);
    // Its own time is later than both messages.
    assert_eq!(units(), ["named", "event", "next"]);

    let earlier = batch(
        "earlier",
        Route::Live,
        0,
        vec![row(10, said("next", "and then test it", 5_000))],
        &["s"],
    );
    store(earlier);
    assert_eq!(units(), ["next", "named", "event"]);

    let repeat = batch(
        "repeat",
        Route::Live,
        0,
        vec![row(10, said("other", "plan the work", 60_000))],
        &["s"],
    );
    let stored = store(repeat.clone());
    // The event names a hidden message, so it goes by its own time.
    assert_eq!(units(), ["next", "event", "other"]);

    let mut withdrawn = repeat.parse[0].clone();
    withdrawn.output.messages.clear();
    let mut replacement = Replacement::new().unwrap();
    replacement.push(withdrawn).unwrap();
    w.writer
        .replace_chain(
            repeat.input.clone(),
            stored.chain,
            repeat.length,
            replacement,
        )
        .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    assert_eq!(units(), ["next", "named", "event"]);
}

#[test]
fn inserting_before_a_long_transcript_keeps_every_following_entry_and_count() {
    let w = test_archive();
    let rows = (0..2100u64)
        .map(|n| {
            let mut m = message(&format!("m{n}"), Role::Assistant, &format!("answer {n}"));
            m.at = Timestamp::from_unix_ms(1000 + n as i64);
            row(n / 21, m)
        })
        .collect();
    w.store_reading(
        batch("i1", Route::Live, 0, rows, &["s"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let before = stored(&w, "s");
    assert_eq!(before.entries.len(), 4200);
    let mut earlier = message("earlier", Role::User, "first question");
    earlier.at = Timestamp::from_unix_ms(900);
    w.store_reading(
        batch("i2", Route::Live, 0, vec![row(10, earlier)], &["s"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let after = stored(&w, "s");
    assert!(after.rewrite_version > before.rewrite_version);
    assert_eq!(after.entries[2..], before.entries);
    assert_matches_rows(&w, "s");
}

#[test]
fn long_session_append_visits_only_suffix() {
    let w = test_archive();
    // 300 timed messages, with hook lines between them, in one parse.
    let rows = (0..300u64)
        .map(|n| {
            let mut m = message(&format!("m{n}"), Role::Assistant, "earlier work");
            m.at = Timestamp::from_unix_ms(1_000 + n as i64 * 10);
            // One 100-byte chunk holds them all, several to a record.
            row(n / 3, m)
        })
        .collect();
    let mut opening = batch("i1", Route::Live, 0, rows, &["s"]);
    for n in 0..300u64 {
        opening.parse[0]
            .output
            .events
            .push(hook_event(1_005 + n as i64 * 10, (n / 3, n / 3 + 1)).into());
    }
    w.store_reading(opening, Some(&SOURCE_RECORD)).unwrap();
    w.writer.flush().unwrap();
    let before = stored(&w, "s");
    // A live append: one message and the hook line after it.
    let mut appended = message("next", Role::User, "one more question");
    appended.at = Timestamp::from_unix_ms(5_000);
    let mut append = batch("i1", Route::Live, 100, vec![row(110, appended)], &["s"]);
    append.parse[0]
        .output
        .events
        .push(hook_event(5_005, (115, 116)).into());
    let (report, counted) = lines_counted(|| {
        w.store_reading(append, Some(&SOURCE_RECORD)).unwrap();
        w.writer.flush().unwrap()
    });
    assert!(report.errors.is_empty(), "{report:?}");
    // The two new units alone: the unit before them gives the line they
    // start at, and layout reuses the fresh message's composition.
    assert_eq!(counted[1..], [2, 0, 3], "{counted:?}");
    let after = stored(&w, "s");
    assert_eq!(after.rewrite_version, before.rewrite_version);
    assert_eq!(after.append_seq, before.append_seq + 1);
    assert_eq!(after.entries[..before.entries.len()], before.entries[..]);
    assert_matches_rows(&w, "s");
}

#[test]
fn settling_an_old_call_rewrites_none_of_its_session_lines() {
    for history in [64, 768u64] {
        let w = test_archive();
        let mut call = text_message("early-call", "s", Role::Assistant, "", None);
        call.at = Timestamp::from_unix_ms(1_000);
        call.blocks = vec![Block::ToolCall {
            call_id: Some("original-call".into()),
            tool: Some("exec_command".into()),
            action: polylogue_model::ToolAction::Shell,
            input: Json::Null,
            written_text: None,
            command: Some("sleep 1".into()),
            path: None,
            run_by_script: false,
        }];
        let rows = std::iter::once(row(0, call.clone()))
            .chain((0..history).map(|n| {
                let mut message = message(&format!("previous-{n}"), Role::Assistant, "work");
                message.at = Timestamp::from_unix_ms(2_000 + n as i64 * 10);
                row(1 + n * 96 / history, message)
            }))
            .collect();
        w.store_reading(
            batch("i1", Route::Live, 0, rows, &["s"]),
            Some(&SOURCE_RECORD),
        )
        .unwrap();
        let report = w.writer.flush().unwrap();
        assert!(report.errors.is_empty(), "{report:?}");
        // The summary worker runs on its own after each commit: settle the
        // history's summaries so the window below counts only the append's.
        w.writer.summarize().unwrap();
        let before = stored(&w, "s");

        let settled = polylogue_model::batch::BackgroundUpdate {
            turn_id: None,
            result_at: Timestamp::from_unix_ms(99_000),
            result_at_evidence: Default::default(),
            reported_duration_ms: Some(25),
            session: sid("s"),
            task_id: "synthetic-process".into(),
            call_id: Some("original-call".into()),
            outcome: ToolOutcome::Error {
                reason: Some(ErrorReason::ExitCode(1)),
            },
            output_file: None,
            of_item: false,
        };
        let mut next = message("next", Role::User, "new question");
        next.at = Timestamp::from_unix_ms(100_000);
        let mut append = batch("i1", Route::Live, 100, vec![row(110, next)], &["s"]);
        append.parse[0].output.background.push(settled.clone());
        let (report, counted) = lines_counted(|| {
            w.store_reading(append, Some(&SOURCE_RECORD)).unwrap();
            let report = w.writer.flush().unwrap();
            w.writer.summarize().unwrap();
            report
        });
        assert!(report.errors.is_empty(), "{report:?}");
        // The settled call's message is reached, so the session's rows from
        // it are placed again. The new message's composition supplies both
        // new lines, and layout reads no message bodies.
        assert_eq!(counted[2..], [0, 2], "{history}: {counted:?}");
        let after = stored(&w, "s");
        assert_eq!(after.entries[..before.entries.len()], before.entries[..]);
        assert_eq!(after.append_seq, before.append_seq + 1);
        assert_eq!(after.rewrite_version, before.rewrite_version);
        assert_matches_rows(&w, "s");
        let pool = ReadPool::open(&w.archive).unwrap();
        let reader = pool.reader().unwrap();
        let facts: (String, i64, i64, i64, i64) = reader
            .conn()
            .unwrap()
            .query_row(
                "SELECT t.outcome,t.exit_code,t.result_at,t.reported_duration_ms,s.error_count
                 FROM tool_call t JOIN session s ON s.pk=t.session_pk WHERE t.call_id='original-call'",
                [],
                |row| <(_, _, _, _, _)>::try_from(row),
            )
            .unwrap();
        assert_eq!(facts, ("error".into(), 1, 99_000, 25, 1));
        drop(reader);

        call.stop_reason = Some("end_turn".into());
        call.blocks.push(Block::Text {
            text: "changed call message".into(),
        });
        let mut edit = batch("i1", Route::Live, 200, vec![row(0, call)], &["s"]);
        edit.parse[0].output.background.push(settled);
        let (report, counted) = lines_counted(|| {
            w.store_reading(edit, Some(&SOURCE_RECORD)).unwrap();
            w.writer.flush().unwrap()
        });
        assert!(report.errors.is_empty(), "{report:?}");
        assert_eq!(counted[1..3], [history + 2, 0], "{counted:?}");
        assert!(stored(&w, "s").rewrite_version > after.rewrite_version);
        assert_matches_rows(&w, "s");
    }
}

#[test]
fn a_late_hook_line_is_placed_by_its_time_from_the_suffix() {
    let w = test_archive();
    let rows = (0..20u64)
        .map(|n| {
            let mut m = message(&format!("m{n}"), Role::Assistant, "work");
            m.at = Timestamp::from_unix_ms(1_000 + n as i64 * 10);
            row(n * 5, m)
        })
        .collect();
    w.store_reading(
        batch("i1", Route::Live, 0, rows, &["s"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.writer.flush().unwrap();
    // A hook line from another input, timed between the 15th and 16th messages.
    let mut late = batch("i2", Route::Live, 0, Vec::new(), &["s"]);
    late.parse[0].output.push_event(hook_event(1_155, (1, 2)));
    let (report, counted) = lines_counted(|| {
        w.store_reading(late, Some(&SOURCE_RECORD)).unwrap();
        w.writer.flush().unwrap()
    });
    assert!(report.errors.is_empty(), "{report:?}");
    assert!(counted[1] < 10, "{counted:?}");
    assert_matches_rows(&w, "s");
}

/// A sparse message, one an event already follows and another statement of
/// its turn are placed from their rows: no message is made from its blocks.
#[test]
fn placing_a_message_reads_no_bodies() {
    use polylogue_model::bundle::ShownBlocks;

    let w = test_archive();
    let said = |name: &str, text: &str, at| {
        let mut message = message(name, Role::User, text);
        message.at = Timestamp::from_unix_ms(at);
        message
    };
    let mut opening = batch(
        "messages",
        Route::Live,
        0,
        vec![row(10, said("first", "first", 10_000))],
        &["s"],
    );
    let mut hook = hook_event(5_000, (20, 21));
    hook.after = Some(MessageId::parse("claude-code:late").unwrap());
    opening.parse[0].output.push_event(hook);
    let mut whole = said("sparse", "kept", 20_000);
    whole.blocks.push(Block::Text {
        text: "omitted".into(),
    });
    let selection = ShownBlocks {
        source_version: whole.content_hash().unwrap(),
        block_count: 2,
        block_ordinals: vec![0],
    };
    whole.blocks.truncate(1);
    let mut sparse = row(110, whole);
    sparse.attributes.block_selection = Some(selection);
    let sparse = batch("messages", Route::Live, 100, vec![sparse], &["s"]);
    let late = vec![row(10, said("late", "late", 30_000))];
    let mut late = batch("capture", Route::Capture, 0, late, &["s"]);
    late.input.format = "browser-capture".into();
    let exported = vec![row(210, said("exported", "late", 40_000))];
    let exported = batch("messages", Route::Live, 200, exported, &["s"]);

    w.store_reading(opening, Some(&SOURCE_RECORD)).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    for (how, arrival) in [("sparse", sparse), ("late", late), ("exported", exported)] {
        let (report, counted) = lines_counted(|| {
            w.store_reading(arrival, Some(&SOURCE_RECORD)).unwrap();
            w.writer.flush().unwrap()
        });
        assert!(report.errors.is_empty(), "{how}: {report:?}");
        assert!(counted[3] > 0, "{how}: its lines were written");
        assert_eq!(counted[2], 0, "{how}: {counted:?}");
    }
}

/// A second reply changes the line of the message it answers, which is not
/// stated again: a cursor held on the session must notice.
#[test]
fn a_second_reply_to_an_unchanged_message_moves_the_rewrite_version() {
    let w = test_archive();
    let said = |name: &str, parent: Option<&str>, at| {
        let mut message = message(name, Role::Assistant, name);
        message.at = Timestamp::from_unix_ms(at);
        message.parent = parent.map(|id| MessageId::parse(&format!("claude-code:{id}")).unwrap());
        message
    };
    let opening = vec![
        row(0, said("root", None, 1_000)),
        row(1, said("first", Some("root"), 2_000)),
    ];
    let second = vec![row(110, said("second", Some("root"), 3_000))];
    let mut versions = Vec::new();
    for (start, rows) in [(0, opening), (100, second)] {
        let part = batch("replies", Route::Live, start, rows, &["s"]);
        w.store_reading(part, Some(&SOURCE_RECORD)).unwrap();
        assert!(w.writer.flush().unwrap().errors.is_empty());
        let stored = stored(&w, "s");
        versions.push((stored.entries[0].branch_point, stored.rewrite_version));
    }
    assert!(!versions[0].0 && versions[1].0);
    assert!(versions[1].1 > versions[0].1);
}

/// An append reads from the event table only the events it reaches. Events
/// placed before the appended message (after the message they follow, or
/// by their time) are stored history the append does not change; their
/// number changes neither what the line run reads from the event table nor
/// what it writes.
#[test]
fn an_append_reads_no_event_rows_of_stored_history() {
    let mut counts = Vec::new();
    for history in [8u64, 256] {
        let w = test_archive();
        let rows = (0..20u64)
            .map(|n| {
                let mut m = message(&format!("m{n}"), Role::Assistant, "earlier work");
                m.at = Timestamp::from_unix_ms(1_000 + n as i64 * 10);
                row(n, m)
            })
            .collect();
        w.store_reading(
            batch("i1", Route::Live, 0, rows, &["s"]),
            Some(&SOURCE_RECORD),
        )
        .unwrap();
        // Side records of the session from another input, before the
        // append: half timed between the messages, half following one.
        let mut side = batch("i2", Route::Live, 0, Vec::new(), &["s"]);
        for n in 0..history {
            let mut event = hook_event(1_001 + (n % 190) as i64, (n % 99, n % 99 + 1));
            event.data = serde_json::json!({"number": n});
            if n % 2 == 0 {
                event.kind = "file_snapshot".into();
                event.after = Some(MessageId::parse(&format!("claude-code:m{}", n % 19)).unwrap());
            }
            side.parse[0].output.push_event(event);
        }
        w.store_reading(side, Some(&SOURCE_RECORD)).unwrap();
        let report = w.writer.flush().unwrap();
        assert!(report.errors.is_empty(), "{report:?}");
        // As above: the window counts only the append's summary work.
        w.writer.summarize().unwrap();
        let before = stored(&w, "s");

        let mut appended = message("next", Role::User, "one more question");
        appended.at = Timestamp::from_unix_ms(5_000);
        let mut append = batch("i1", Route::Live, 100, vec![row(110, appended)], &["s"]);
        append.parse[0]
            .output
            .events
            .push(hook_event(5_005, (115, 116)).into());
        let (report, counted) = lines_counted(|| {
            w.store_reading(append, Some(&SOURCE_RECORD)).unwrap();
            let report = w.writer.flush().unwrap();
            w.writer.summarize().unwrap();
            report
        });
        assert!(report.errors.is_empty(), "{report:?}");
        counts.push([counted[0], counted[2], counted[3]]);

        let after = stored(&w, "s");
        assert_eq!(after.entries.len(), before.entries.len() + 3);
        assert_eq!(after.entries[..before.entries.len()], before.entries[..]);
        assert_matches_rows(&w, "s");
    }
    assert_eq!(
        counts[0], counts[1],
        "event rows read, message bodies read and lines written by one append, \
         with 8 and with 256 events of stored history"
    );
}

/// An event goes right after the message it names, whichever of the two
/// arrives first (docs/sessions.md, messages).
#[test]
fn an_untimed_event_goes_after_the_message_it_names_in_either_arrival_order() {
    let orders = |event_first: bool| -> (Vec<u8>, Vec<u8>) {
        let w = test_archive();
        let mut followed = message("m1", Role::Assistant, "work");
        followed.at = Timestamp::from_unix_ms(7_000);
        let messages = batch("i1", Route::Live, 0, vec![row(10, followed)], &["s"]);
        let mut side = batch("i2", Route::Live, 0, Vec::new(), &["s"]);
        side.parse[0].output.push_event(polylogue_model::Event {
            session: Some(sid("s")),
            kind: "progress".into(),
            at: None,
            at_quality: polylogue_model::TimeQuality::Unknown,
            at_precision: None,
            at_until: None,
            after: Some(MessageId::parse("claude-code:m1").unwrap()),
            range: Some((20, 21)),
            data: serde_json::json!({}),
        });
        let arrivals = if event_first {
            [side, messages]
        } else {
            [messages, side]
        };
        for (n, arrival) in arrivals.into_iter().enumerate() {
            let bytes = [b'a' + n as u8; 100];
            w.store_reading(arrival, Some(&bytes)).unwrap();
            let report = w.writer.flush().unwrap();
            assert!(report.errors.is_empty(), "{report:?}");
        }
        let conn = crate::archive::open_read(&w.archive.index_db()).unwrap();
        let order = |sql: &str| -> Vec<u8> { conn.query_row(sql, [], |row| row.get(0)).unwrap() };
        (
            order("SELECT session_order FROM message WHERE id = 'claude-code:m1'"),
            order("SELECT session_order FROM event WHERE kind = 'progress'"),
        )
    };
    let (message_order, event_order) = orders(false);
    use polylogue_model::session_order::{event_order as placed, order_time};
    assert_eq!(event_order, placed(Some(&message_order), None, 20, 20));
    assert_eq!(order_time(&message_order), Some(7_000));
    assert_eq!(
        orders(true),
        (message_order, event_order),
        "the event arriving before its message is placed the same"
    );
}

/// A message stated after one with a later time (its own time reaches back
/// before what a stored state of the span fold had settled) makes a run that
/// resumes from that state start over from the first row. The run from the
/// first row keeps the state before its first unanswered call, so the
/// appends after it, each answering the call before it, fold from there and
/// read only their own rows, not the whole session again each time.
#[test]
fn appends_after_a_message_out_of_time_order_fold_from_the_open_call() {
    check_open_call(false);
}

#[test]
fn a_missing_old_result_does_not_make_later_results_fold_the_session_again() {
    check_open_call(true);
}

fn check_open_call(missing_result: bool) {
    const FIRST: u64 = 1_201;
    const APPENDS: u64 = 4;
    const PER_APPEND: u64 = 8;
    let w = test_archive();
    // Even messages make a call, odd ones carry its result.
    let said = |n: u64, at: i64| {
        let mut m = if n.is_multiple_of(2) {
            let mut m = message(&format!("m{n}"), Role::Assistant, "work");
            m.blocks.push(Block::ToolCall {
                call_id: Some(format!("call-{n}")),
                tool: Some("exec_command".into()),
                action: polylogue_model::ToolAction::Shell,
                input: Json::Null,
                written_text: None,
                command: Some(format!("step {n}")),
                path: None,
                run_by_script: false,
            });
            m
        } else {
            let mut m = message(&format!("m{n}"), Role::User, "");
            m.blocks = vec![Block::ToolResult {
                reported_duration_ms: None,
                call_id: Some(format!("call-{}", n - 1)),
                outcome: ToolOutcome::Ok,
                output: Some("done".into()),
                data: None,
                attachments: vec![],
                output_file: None,
            }];
            m
        };
        m.at = Timestamp::from_unix_ms(at);
        m
    };
    // Past two stored states; one message near the end is stated with a
    // time from early in the session.
    let rows = (0..FIRST)
        .filter(|&n| !missing_result || n != 3)
        .map(|n| {
            let at = 1_000_000 + n as i64 * 1_000;
            row(n / 13, said(n, at))
        })
        .chain(std::iter::once({
            let mut late = message("late", Role::User, "a prompt stated late");
            late.at = Timestamp::from_unix_ms(2_000);
            row(85, late)
        }))
        .collect();
    w.store_reading(
        batch("i1", Route::Live, 0, rows, &["s"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    w.writer.summarize().unwrap();
    let before = crate::summary::rows_summarized();
    for a in 0..APPENDS {
        let rows = (0..PER_APPEND)
            .map(|i| {
                let n = FIRST + a * PER_APPEND + i;
                row(
                    100 * (a + 1) + i * 10,
                    said(n, 1_000_000 + n as i64 * 1_000),
                )
            })
            .collect();
        w.store_reading(
            batch("i1", Route::Live, 100 * (a + 1), rows, &["s"]),
            Some(&SOURCE_RECORD),
        )
        .unwrap();
        assert!(w.writer.flush().unwrap().errors.is_empty());
        w.writer.summarize().unwrap();
    }
    let read = crate::summary::rows_summarized() - before;
    // Each append reads its own rows and again the message whose call its
    // first message answers.
    let appended = APPENDS * PER_APPEND;
    assert!(
        read <= appended + 2 * APPENDS,
        "{read} session rows folded for {appended} rows appended in {APPENDS} appends to a session of {FIRST}"
    );
}

/// Appending to a long session folds each row once, whatever the session's
/// length: a fold resumes from the end state of the one before it, however
/// large that state (the span fold keeps a time per tool command, so it
/// grows with the session past what is stored). Each batch here ends with
/// a call the next batch's first message answers, and with an event that
/// has no time of its own: the result reaches back only to its call, and
/// the event joins the session at its end.
#[test]
fn appending_to_a_long_session_folds_each_row_once() {
    const BATCHES: u64 = 8;
    const PER_BATCH: u64 = 128;
    // Use distinct programs with long names to reach the saved-state
    // size limit in a small fixture. Arguments to one program share a key.
    let prefix = "test-program-".repeat(11);
    let w = test_archive();
    let before = crate::summary::rows_summarized();
    for b in 0..BATCHES {
        let rows = (0..PER_BATCH)
            .map(|i| {
                let n = b * PER_BATCH + i;
                let mut m = message(&format!("m{n}"), Role::Assistant, "work");
                m.at = Timestamp::from_unix_ms(1_000 + n as i64 * 10);
                if n > 0 {
                    m.blocks.push(Block::ToolResult {
                        reported_duration_ms: None,
                        call_id: Some(format!("call-{}", n - 1)),
                        outcome: ToolOutcome::Ok,
                        output: Some(format!("step-{} done", n - 1)),
                        data: None,
                        attachments: vec![],
                        output_file: None,
                    });
                }
                m.blocks.push(Block::ToolCall {
                    call_id: Some(format!("call-{n}")),
                    tool: Some("exec_command".into()),
                    action: polylogue_model::ToolAction::Shell,
                    input: Json::Null,
                    written_text: None,
                    command: Some(format!("{prefix}{n} run")),
                    path: None,
                    run_by_script: false,
                });
                row(b * 100 + i / 5, m)
            })
            .collect();
        let mut part = batch("i1", Route::Live, b * 100, rows, &["s"]);
        let last = b * PER_BATCH + PER_BATCH - 1;
        part.parse[0].output.push_event(polylogue_model::Event {
            session: Some(sid("s")),
            kind: "progress".into(),
            at: None,
            at_quality: polylogue_model::TimeQuality::Unknown,
            at_precision: None,
            at_until: None,
            after: Some(MessageId::parse(&format!("claude-code:m{last}")).unwrap()),
            range: Some((b * 100 + 99, b * 100 + 100)),
            data: serde_json::json!({}),
        });
        w.store_reading(part, Some(&SOURCE_RECORD)).unwrap();
        let report = w.writer.flush().unwrap();
        assert!(report.errors.is_empty(), "{report:?}");
        if b == BATCHES - 2 {
            let conn = crate::archive::open_read(&w.archive.index_db()).unwrap();
            let last_saved: u64 = conn
                .query_row("SELECT max(rows) FROM summary_resume", [], |row| row.get(0))
                .unwrap();
            let end = (b + 1) * (PER_BATCH + 1);
            assert!(
                last_saved + 2 * BATCHES < end,
                "the last append must resume past the last saved state ({last_saved} of {end} rows)"
            );
        }
    }
    let rows = BATCHES * (PER_BATCH + 1);
    let read = crate::summary::rows_summarized() - before;
    // Besides its own rows, a batch reads again the message whose call its
    // first message answers and the event after it.
    assert!(
        (rows..=rows + 2 * BATCHES).contains(&read),
        "{read} session rows folded for {rows} rows appended in {BATCHES} batches"
    );
    let conn = crate::archive::open_read(&w.archive.index_db()).unwrap();
    let unanswered: i64 = conn
        .query_row(
            "SELECT count(*) FROM tool_call WHERE result_message_id IS NULL",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(unanswered, 1, "every call but the last has its result");
}

/// An event with no time and no message to follow (a Claude Code side
/// file) comes after the session's placed rows: appending one folds the
/// session's tail, not every row from the first (docs/sessions.md, events).
#[test]
fn an_unplaced_event_folds_only_the_session_tail() {
    let w = test_archive();
    let rows = (0..1_200u64)
        .map(|n| {
            let mut m = message(&format!("m{n}"), Role::Assistant, "earlier work");
            m.at = Timestamp::from_unix_ms(1_000 + n as i64 * 10);
            row(n / 12, m)
        })
        .collect();
    w.store_reading(
        batch("i1", Route::Live, 0, rows, &["s"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    w.writer.summarize().unwrap();
    let folded = crate::summary::rows_summarized();
    let mut side = batch("i2-side-file", Route::Live, 0, vec![], &[]);
    side.parse[0].output.push_event(polylogue_model::Event {
        session: Some(sid("s")),
        kind: "tool_output_file".into(),
        at: None,
        at_quality: polylogue_model::TimeQuality::Unknown,
        at_precision: None,
        at_until: None,
        after: None,
        range: Some((0, 100)),
        data: serde_json::json!({"file": "synthetic.txt"}),
    });
    w.store_reading(side, Some(&SOURCE_RECORD)).unwrap();
    let report = w.writer.flush().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    w.writer.summarize().unwrap();
    let read = crate::summary::rows_summarized() - folded;
    assert!(
        (1..crate::summary::ordered::EVERY).contains(&read),
        "an unplaced event refolded {read} rows"
    );
    assert_matches_rows(&w, "s");
}

#[test]
fn exchanging_two_calls_preserves_later_lines_and_moves_the_spawn_card() {
    fn reading(swapped: bool, count: u64) -> Batch {
        let rows = (0..count)
            .map(|i| {
                let mut m = message(&format!("entry-{i}"), Role::Assistant, "same");
                m.at = Timestamp::from_unix_ms(1000 + i as i64);
                if i < 2 {
                    let active = (i == 0) != swapped;
                    m.blocks = vec![Block::ToolCall {
                        call_id: Some(if active { "active" } else { "other" }.into()),
                        tool: Some("exec_command".into()),
                        action: polylogue_model::ToolAction::Shell,
                        input: Json::Null,
                        written_text: None,
                        command: Some("true".into()),
                        path: None,
                        run_by_script: false,
                    }];
                }
                row(i, m)
            })
            .collect();
        let mut b = batch("origin", Route::Live, 0, rows, &["s", "child"]);
        let mut link = Link::new(LinkKind::Spawn, sid("s"), sid("child"), "source");
        link.call_id = Some("active".into());
        b.parse[0].output.links.push(link);
        b
    }
    let w = test_archive();
    let source = w
        .store_reading(reading(false, 64), Some(&SOURCE_RECORD))
        .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    w.writer.summarize().unwrap();
    let db = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    let card = || {
        db.query_row(
            "SELECT c.position FROM spawn_card c JOIN spawn_place p USING(link)
         WHERE c.position=p.position AND c.call_id='active'",
            [],
            |r| r.get::<_, i64>(0),
        )
        .unwrap()
    };
    let first = card();
    let before = stored(&w, "s");
    db.execute_batch(
        "CREATE TABLE line_deletions(position INTEGER);
         CREATE TRIGGER count_lines AFTER DELETE ON transcript_line
         BEGIN INSERT INTO line_deletions VALUES(old.position); END;",
    )
    .unwrap();
    for (count, deleted, inserted) in [(64, 4, 4), (32, 64, 0), (64, 0, 64)] {
        let mut b = reading(true, count);
        let mut parse = Replacement::new().unwrap();
        parse.push(b.parse.remove(0)).unwrap();
        let (_, counted) = lines_counted(|| {
            w.writer
                .replace_chain(b.input, source.chain, b.length, parse)
                .unwrap();
            assert!(w.writer.flush().unwrap().errors.is_empty());
            w.writer.summarize().unwrap();
        });
        assert!(card() > first);
        assert_matches_rows(&w, "s");
        let removed = db
            .query_row("SELECT count(*) FROM line_deletions", [], |r| {
                r.get::<_, i64>(0)
            })
            .unwrap();
        eprintln!("{count} messages, {removed} transcript lines deleted");
        assert_eq!((removed, counted[3]), (deleted, inserted));
        db.execute("DELETE FROM line_deletions", []).unwrap();
    }
    db.execute_batch("DROP TRIGGER count_lines; DROP TABLE line_deletions;")
        .unwrap();
    let fresh = test_archive();
    fresh
        .store_reading(reading(true, 64), Some(&SOURCE_RECORD))
        .unwrap();
    assert!(fresh.writer.flush().unwrap().errors.is_empty());
    fresh.writer.summarize().unwrap();
    let compared =
        crate::index_rows::compare(&w.archive.index_db(), &fresh.archive.index_db(), 2).unwrap();
    assert!(
        compared.differences.is_empty(),
        "{:?}",
        compared.differences
    );
    assert!(stored(&w, "s").rewrite_version > before.rewrite_version);
}
