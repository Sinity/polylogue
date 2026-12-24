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
fn equal_length_context_boundary_changes_refresh_typed_event_items() {
    for kind in ["compaction", "microcompaction"] {
        let w = test_archive();
        let (before, after) = if kind == "compaction" {
            (
                serde_json::to_value(polylogue_model::CompactionBoundary {
                    pre_tokens: Some(111),
                    ..Default::default()
                })
                .unwrap(),
                serde_json::to_value(polylogue_model::CompactionBoundary {
                    pre_tokens: Some(222),
                    ..Default::default()
                })
                .unwrap(),
            )
        } else {
            (
                serde_json::to_value(polylogue_model::MicrocompactionBoundary {
                    removed_calls: vec!["call-a".into()],
                    ..Default::default()
                })
                .unwrap(),
                serde_json::to_value(polylogue_model::MicrocompactionBoundary {
                    removed_calls: vec!["call-b".into()],
                    ..Default::default()
                })
                .unwrap(),
            )
        };
        let mut packer = crate::encoding::RowPacker::new().unwrap();
        assert_eq!(
            packer.pack_json(&before).unwrap().len(),
            packer.pack_json(&after).unwrap().len(),
            "the fixture must discriminate equal stored length for {kind}"
        );
        let mut input = batch("boundary", Route::Live, 0, vec![], &["s"]);
        input.parse[0].output.push_event(Event {
            at_quality: polylogue_model::TimeQuality::Unknown,
            at_precision: None,
            at_until: None,
            session: Some(sid("s")),
            kind: kind.into(),
            at: None,
            after: None,
            range: Some((0, 1)),
            data: before,
        });
        input.parse[0].output.events[0].id = Some("synthetic-boundary".into());
        w.store_reading(input.clone(), Some(&SOURCE_RECORD))
            .unwrap();
        assert!(w.writer.flush().unwrap().errors.is_empty());
        let original = stored(&w, "s");
        input.parse[0].output.events[0].event.data = after;
        input.parse[0].parse_version = "synthetic=2".into();
        let expected = input.parse[0].output.events[0].event.clone();
        let mut replacement = Replacement::new().unwrap();
        replacement.push(input.parse.remove(0)).unwrap();
        w.writer
            .replace_chain(input.input.clone(), 1, 100, replacement)
            .unwrap();
        w.writer.summarize().unwrap();
        let pool = ReadPool::open(&w.archive).unwrap();
        assert_eq!(
            pool.reader()
                .unwrap()
                .event_record("synthetic-boundary")
                .unwrap()
                .unwrap()
                .event,
            expected
        );
        assert_ne!(
            stored(&w, "s").entries,
            original.entries,
            "typed {kind} payload must refresh"
        );
        assert_matches_rows(&w, "s");
    }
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
fn selected_event_changes_keep_their_payload_fields_and_placement() {
    for change in 0..6 {
        let w = test_archive();
        let mut input = batch(
            "events",
            Route::Live,
            0,
            vec![
                row(0, message("anchor", Role::User, "first")),
                row(1, message("next", Role::User, "second")),
            ],
            &["s"],
        );
        let event = Event {
            at_quality: polylogue_model::TimeQuality::Unknown,
            at_precision: None,
            at_until: None,
            session: Some(sid("s")),
            kind: "synthetic.observation".into(),
            at: None,
            after: Some(MessageId::parse("claude-code:anchor").unwrap()),
            range: Some((0, 1)),
            data: serde_json::json!({"value": 1}),
        };
        input.parse[0].output.push_event(event);
        input.parse[0].output.events[0].id = Some("synthetic-event".into());
        w.store_reading(input.clone(), Some(&SOURCE_RECORD))
            .unwrap();
        assert!(w.writer.flush().unwrap().errors.is_empty());
        let event = &mut input.parse[0].output.events[0].event;
        match change {
            0 => {
                event.data =
                    serde_json::json!({"value": "a payload with a different stored length"})
            }
            1 => event.kind = "synthetic.revised".into(),
            2 => event.at = Timestamp::from_unix_ms(1000),
            3 => event.after = Some(MessageId::parse("claude-code:next").unwrap()),
            4 => event.range = Some((1, 2)),
            5 => input.parse[0].order_from = Some(9),
            _ => unreachable!(),
        }
        input.parse[0].parse_version = "synthetic=2".into();
        let expected = input.parse[0].output.events[0].event.clone();
        let mut replacement = Replacement::new().unwrap();
        replacement.push(input.parse.remove(0)).unwrap();
        w.writer
            .replace_chain(input.input, 1, 100, replacement)
            .unwrap();
        w.writer.summarize().unwrap();
        let pool = ReadPool::open(&w.archive).unwrap();
        let reader = pool.reader().unwrap();
        assert_eq!(
            reader
                .event_record("synthetic-event")
                .unwrap()
                .unwrap()
                .event,
            expected,
            "changed event field {change}"
        );
        if change == 5 {
            assert_eq!(
                reader.query("SELECT position FROM event", &[]).unwrap()[0]["position"],
                9
            );
        }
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
fn unchanged_shown_message_still_moves_events_to_its_new_source_sequence() {
    let w = test_archive();
    let rows = vec![row(10, message("anchor", Role::User, "anchor"))];
    // The shown place comes from the input that sorts first.
    let first = input_sorting_before("z-main", "a-order");
    w.store_reading(
        batch(&first, Route::Capture, 0, rows.clone(), &["s"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    let mut main = batch("z-main", Route::Live, 0, rows, &["s"]);
    main.parse[0].order_from = Some(9);
    w.store_reading(main.clone(), Some(&SOURCE_RECORD)).unwrap();
    let mut events = batch("events", Route::Live, 0, vec![], &[]);
    events.parse[0].output.push_event(Event {
        at_quality: polylogue_model::TimeQuality::Unknown,
        at_precision: None,
        at_until: None,
        session: Some(sid("s")),
        kind: "message_position".into(),
        at: None,
        after: Some(MessageId::parse("claude-code:anchor").unwrap()),
        range: None,
        data: serde_json::json!({}),
    });
    w.store_reading(events, Some(&SOURCE_RECORD)).unwrap();
    w.writer.flush().unwrap();
    let pool = ReadPool::open(&w.archive).unwrap();
    let shown = || {
        pool.reader()
            .unwrap()
            .query(
                "SELECT i.id AS input,chosen.chain,chosen.message_id,chosen.session_id,m.session_order,m.in_progress
                 FROM message m JOIN message_parse chosen ON chosen.pk=m.statement_pk
                 JOIN input_key i ON i.pk=chosen.input_pk ORDER BY m.id",
                &[],
            )
            .unwrap()
    };
    let before = shown();
    assert_eq!(
        pool.reader()
            .unwrap()
            .query("SELECT position FROM event", &[])
            .unwrap()[0]["position"],
        9
    );
    main.parse[0].order_from = Some(1);
    let mut replacement = Replacement::new().unwrap();
    replacement.push(main.parse[0].clone()).unwrap();
    w.writer
        .replace_chain(main.input, 1, 100, replacement)
        .unwrap();
    w.writer.summarize().unwrap();
    assert_eq!(shown(), before);
    assert_eq!(
        pool.reader()
            .unwrap()
            .query("SELECT position FROM event", &[])
            .unwrap()[0]["position"],
        1
    );
    assert_matches_rows(&w, "s");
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
fn every_committed_batch_leaves_the_index_equal_to_the_rows() {
    let w = test_archive();
    w.store_reading(
        batch(
            "i1",
            Route::Live,
            0,
            vec![
                row(10, message("a", Role::User, "first question")),
                row(20, message("b", Role::Assistant, "first answer")),
            ],
            &["s"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.writer.flush().unwrap();
    assert_matches_rows(&w, "s");
    assert_eq!(stored(&w, "s").entries.len(), 4);
    w.store_reading(
        batch(
            "i1",
            Route::Live,
            100,
            vec![row(110, message("c", Role::User, "second question"))],
            &["s"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    w.writer.flush().unwrap();
    assert_matches_rows(&w, "s");
    assert_eq!(stored(&w, "s").entries.len(), 6);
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

#[test]
fn transcript_uses_event_time_until_its_anchor_is_shown() {
    use polylogue_model::read::EntryKey;

    let w = test_archive();
    let timed_message = |id, session, at| {
        let mut m = text_message(id, session, Role::User, id, None);
        m.at = Timestamp::from_unix_ms(at);
        m
    };
    let open = batch(
        "messages",
        Route::Live,
        0,
        vec![
            row(10, timed_message("first", "s", 10_000)),
            row(20, timed_message("second", "s", 20_000)),
            row(30, timed_message("foreign", "other", 30_000)),
        ],
        &["s", "other"],
    );
    w.store_reading(open, Some(&SOURCE_RECORD)).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());

    let mut early = hook_event(5_000, (1, 2));
    early.after = Some(MessageId::parse("claude-code:late").unwrap());
    let mut foreign = hook_event(15_000, (2, 3));
    foreign.after = Some(MessageId::parse("claude-code:foreign").unwrap());
    let mut unknown = hook_event(0, (3, 4));
    unknown.at = None;
    unknown.at_quality = polylogue_model::TimeQuality::Unknown;
    unknown.after = Some(MessageId::parse("claude-code:missing").unwrap());
    let mut events = batch("events", Route::Live, 0, Vec::new(), &["s"]);
    events.parse[0].output.events = vec![early, foreign, unknown]
        .into_iter()
        .map(Into::into)
        .collect();
    for (n, id) in ["early-event", "foreign-event", "unknown-event"]
        .into_iter()
        .enumerate()
    {
        events.parse[0].output.events[n].id = Some(id.into());
    }
    w.store_reading(events, Some(&SOURCE_RECORD)).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());

    let units = || {
        stored(&w, "s")
            .entries
            .into_iter()
            .filter_map(|entry| match entry.key {
                EntryKey::Message {
                    message,
                    block: None,
                } => Some(message.native().to_string()),
                EntryKey::Message { .. } => None,
                EntryKey::Event { event } => Some(event),
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        units(),
        [
            "early-event",
            "first",
            "foreign-event",
            "second",
            "unknown-event"
        ]
    );

    let mut reveal = batch(
        "capture",
        Route::Capture,
        0,
        vec![row(10, timed_message("late", "s", 30_000))],
        &["s"],
    );
    reveal.input.format = "browser-capture".into();
    let (report, counted) = lines_counted(|| {
        w.store_reading(reveal, Some(&SOURCE_RECORD)).unwrap();
        w.writer.flush().unwrap()
    });
    assert!(report.errors.is_empty(), "{report:?}");
    assert_eq!(counted[2], 0, "{counted:?}");
    assert_eq!(
        units(),
        [
            "first",
            "foreign-event",
            "second",
            "late",
            "early-event",
            "unknown-event"
        ]
    );

    let mut exported = timed_message("exported", "s", 40_000);
    exported.blocks = vec![Block::Text {
        text: "late".into(),
    }];
    let export = batch(
        "messages",
        Route::Live,
        100,
        vec![row(110, exported)],
        &["s"],
    );
    let (report, counted) = lines_counted(|| {
        w.store_reading(export, Some(&SOURCE_RECORD)).unwrap();
        w.writer.flush().unwrap()
    });
    assert!(report.errors.is_empty(), "{report:?}");
    assert_eq!(counted[2], 0, "{counted:?}");
    // The archive now shows the other parse of the same turn.
    assert_eq!(
        units(),
        [
            "early-event",
            "first",
            "foreign-event",
            "second",
            "exported",
            "unknown-event"
        ]
    );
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
fn fresh_sparse_message_places_lines_without_reading_bodies() {
    use polylogue_model::bundle::ShownBlocks;
    use polylogue_model::read::{EntryKey, EntryKind};

    let w = test_archive();
    let mut anchor = message("sparse-anchor", Role::Assistant, "step α");
    anchor.at = Timestamp::from_unix_ms(3_000);
    anchor.usage = Usage {
        input: Some(17),
        cached_input: Some(5),
        cache_write: Some(11),
        ..Usage::default()
    };
    let omitted = Block::Text {
        text: "omitted".into(),
    };
    anchor.blocks.extend([
        omitted.clone(),
        Block::ToolCall {
            call_id: Some("sparse-call".into()),
            tool: Some("Bash".into()),
            action: polylogue_model::ToolAction::Shell,
            input: serde_json::json!({"command": "printf x"}),
            written_text: None,
            command: Some("printf x".into()),
            path: None,
            run_by_script: false,
        },
        omitted,
        Block::ToolResult {
            reported_duration_ms: None,
            call_id: Some("sparse-call".into()),
            outcome: ToolOutcome::Ok,
            output: Some("one\ntwo".into()),
            data: None,
            attachments: vec![],
            output_file: None,
        },
    ]);
    let selection = ShownBlocks {
        source_version: anchor.content_hash().unwrap(),
        block_count: 5,
        block_ordinals: vec![0, 2, 4],
    };
    anchor.blocks.remove(3);
    anchor.blocks.remove(1);

    let mut opening = batch(
        "messages",
        Route::Live,
        0,
        vec![row(10, message("turn", Role::User, "question"))],
        &["s"],
    );
    let mut hook = hook_event(500, (20, 21));
    hook.after = Some(anchor.id.clone());
    opening.parse[0].output.push_event(hook);
    opening.parse[0].output.events[0].id = Some("anchored-hook".into());
    w.store_reading(opening, Some(&SOURCE_RECORD)).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let before = stored(&w, "s");
    assert_eq!(before.entries.len(), 3);
    assert_eq!(
        before.entries[0].key,
        EntryKey::Event {
            event: "anchored-hook".into()
        }
    );

    let mut part = row(110, anchor.clone());
    part.attributes.block_selection = Some(selection.clone());
    let append = batch("messages", Route::Live, 100, vec![part], &[]);
    let (report, counted) = lines_counted(|| {
        w.store_reading(append, Some(&SOURCE_RECORD)).unwrap();
        w.writer.flush().unwrap()
    });
    assert!(report.errors.is_empty(), "{report:?}");
    assert_eq!(counted[2], 0, "{counted:?}");

    let after = stored(&w, "s");
    assert!(after.rewrite_version > before.rewrite_version);
    assert_eq!(after.entries.len(), 7);
    assert_eq!(after.entries[..2], before.entries[1..]);
    assert_eq!(after.entries[6], before.entries[0]);
    let [header, text, call, result] = &after.entries[2..6] else {
        unreachable!()
    };
    assert_eq!(header.context_tokens, Some(33));
    assert_eq!(call.target.as_deref(), Some("printf x"));
    assert_eq!(call.call_id.as_deref(), Some("sparse-call"));
    assert_eq!(result.call_id, call.call_id);
    assert_eq!(result.output_lines, 2);
    for (entry, block, kind, bytes, line, full) in [
        (header, None, EntryKind::Header, 0, 15, 15),
        (text, Some(0), EntryKind::Text, 7, 3, 3),
        (call, Some(2), EntryKind::Call, 22, 9, 15),
        (result, Some(4), EntryKind::Result, 7, 0, 3),
    ] {
        assert_eq!(
            entry.key,
            EntryKey::Message {
                message: anchor.id.clone(),
                block
            }
        );
        assert_eq!(entry.kind, kind);
        assert_eq!(
            (entry.body_bytes, entry.tokens_line, entry.tokens_full),
            (bytes, line, full)
        );
    }

    let pool = ReadPool::open(&w.archive).unwrap();
    let reader = pool.reader().unwrap();
    let (shown, blocks) = reader
        .message_with_block_selection(&anchor.id)
        .unwrap()
        .unwrap();
    assert_eq!(shown.blocks, anchor.blocks);
    assert_eq!(blocks, selection);
    let state = reader.item_state(&sid("s")).unwrap().unwrap();
    assert_eq!(state.counts.count(|_| true), 7);
    assert_eq!(
        state.counts.tokens_full,
        before.entries.iter().map(|e| e.tokens_full).sum::<u64>() + 36
    );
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
    // The last earlier message and its hook line, then the two new units.
    // Layout reuses the earlier lines and the fresh message's composition.
    assert_eq!(counted[1..], [4, 0, 3], "{counted:?}");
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

#[test]
fn reply_batches_keep_changed_and_unchanged_parent_branch_points_current() {
    let w = test_archive();
    let mut root = message("root", Role::User, "question");
    root.at = Timestamp::from_unix_ms(1000);
    let mut tail = message("old-tail", Role::Assistant, "first reply");
    tail.at = Timestamp::from_unix_ms(2000);
    tail.parent = Some(root.id.clone());
    w.store_reading(
        batch(
            "replies",
            Route::Live,
            0,
            vec![row(0, root.clone()), row(1, tail)],
            &["s"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let before = stored(&w, "s");
    assert!(!before.entries[0].branch_point);
    assert_eq!(before.entries[0].at, Some(1000));
    let rows = (0..128)
        .map(|n| {
            let mut reply = message(&format!("reply-{n}"), Role::Assistant, "more work");
            reply.at = Timestamp::from_unix_ms(3000 + n as i64 * 10);
            reply.parent = Some(if n == 0 {
                root.id.clone()
            } else {
                MessageId::parse(&format!("claude-code:reply-{}", n - 1)).unwrap()
            });
            row(110 + n / 3, reply)
        })
        .collect();
    w.store_reading(
        batch("replies", Route::Live, 100, rows, &["s"]),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    let report = w.writer.flush().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let after = stored(&w, "s");
    assert!(after.entries[0].branch_point);
    assert_eq!(after.entries[0].key, before.entries[0].key);
    assert_eq!(after.entries[0].at, Some(1000));
    assert!(
        after.rewrite_version > before.rewrite_version,
        "the unchanged root gained a second child"
    );
    assert_matches_rows(&w, "s");
    // A parent that changes in the same transaction is covered by its own
    // old header, while the reply chain still contributes its own rows.
    root.blocks = vec![Block::Text {
        text: "corrected question".into(),
    }];
    let mut reply = message("last-reply", Role::Assistant, "another root reply");
    reply.parent = Some(root.id.clone());
    reply.at = Timestamp::from_unix_ms(6000);
    let mut corrected = row(0, root.clone());
    corrected.end = 211;
    w.store_reading(
        batch(
            "replies",
            Route::Live,
            200,
            vec![corrected, row(211, reply)],
            &["s"],
        ),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let pool = ReadPool::open(&w.archive).unwrap();
    let selected = pool
        .reader()
        .unwrap()
        .message_with_block_selection(&root.id)
        .unwrap()
        .unwrap()
        .0;
    assert_eq!(selected.blocks, root.blocks);
    assert_eq!(selected.at, Timestamp::from_unix_ms(1000));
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
