use super::*;

#[test]
fn raw_event_reads_the_selected_source_without_scanning_unrelated_events() {
    use crate::fixture::writer::{WriterArchive, event, prose};

    let mut fixture = WriterArchive::new();
    fixture.events = (1..=2_048)
        .map(|at| event("claude-code:other", "unrelated", at, None))
        .collect();
    fixture.write("other", prose("other", 1, 1, "other source"));
    let mut marker = event("claude-code:selected", "marker", 3_000, None);
    marker.range = Some((1, 2));
    fixture.events = vec![marker];
    fixture.write("selected", prose("selected", 1, 1, "selected source"));
    let rows = fixture.rows("SELECT id FROM event WHERE kind = 'marker'");
    let id = rows[0]["id"].as_str().unwrap();
    let pool = crate::ReadPool::open(&fixture.archive).unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        reader.event_record(id).unwrap().unwrap().event.kind,
        "marker"
    );

    let ((selected, missing), steps) = crate::fixture::steps(reader.conn().unwrap(), |_| {
        (
            reader.stored_record(RecordTable::Event, id).unwrap(),
            reader.stored_record(RecordTable::Event, "absent").unwrap(),
        )
    });

    assert_eq!(
        selected,
        Some(StoredRecord {
            input: "input-selected".into(),
            bytes: vec![b'\n'],
        })
    );
    assert_eq!(missing, None);
    // Fewer than two steps for each unrelated event.
    assert!(steps < 3_000, "both lookups took {steps} SQLite steps");
}

#[test]
fn counts_blob_lists_each_class_once() {
    let class = EntryClass::from_bits(1).unwrap();
    let mut counts = ItemCounts {
        tokens_full: 5,
        ..ItemCounts::default()
    };
    counts.classes.insert(class, 3);
    let encoded = encode_counts(&counts);
    assert_eq!(decode_counts(&encoded).unwrap().classes[&class], 3);
    // The same class entry appended again.
    let mut repeated = encoded.clone();
    repeated.extend_from_slice(&encoded[1..]);
    assert!(matches!(
        decode_counts(&repeated),
        Err(StoreError::StoredValue { column: None, .. })
    ));
}

#[test]
fn a_reverse_window_recovers_the_skipped_message_header_and_stops_at_one_line() {
    use crate::fixture::writer::{WriterArchive, prose};

    let mut fixture = WriterArchive::new();
    let mut messages = prose("selected", 1, 10, "first");
    messages.extend(prose("selected", 2, 20, "second"));
    fixture.write("selected", messages);
    let pool = crate::ReadPool::open(&fixture.archive).unwrap();
    let reader = pool.reader().unwrap();
    let conn = reader.conn().unwrap();
    let session = conn
        .query_row("SELECT pk FROM session", [], |row| row.get(0))
        .unwrap();
    let last = read_entries(conn, session, 0..i64::MAX, false, 1, |_| true).unwrap();
    assert_eq!(last.len(), 1);
    assert_eq!(
        last[0].entry.key,
        polylogue_model::read::EntryKey::Message {
            message: MessageId::parse("claude-code:selected-p2").unwrap(),
            block: Some(0)
        }
    );
    assert_eq!(last[0].entry.at, Some(20));
    assert!(
        read_entries(conn, session, 0..i64::MAX, false, 0, |_| true)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn a_block_lookup_stops_early_and_can_also_cross_several_windows() {
    use crate::fixture::writer::{WriterArchive, prose};
    use polylogue_model::read::EntryKey;

    let mut fixture = WriterArchive::new();
    let mut messages = prose("wide", 1, 10, "first");
    let message = messages[0].id.clone();
    messages[0].blocks = (0..1000)
        .map(|i| polylogue_model::Block::Text {
            text: format!("line {i}"),
        })
        .collect();
    messages.extend(prose("wide", 2, 20, "next message"));
    fixture.write("wide", messages);
    let pool = crate::ReadPool::open(&fixture.archive).unwrap();
    let reader = pool.reader().unwrap();
    let pk = reader
        .item_state(&SessionId::parse("claude-code:wide").unwrap())
        .unwrap()
        .unwrap()
        .session_pk;
    let place = |block| {
        reader
            .item_place(
                pk,
                &EntryKey::Message {
                    message: message.clone(),
                    block: Some(block),
                },
            )
            .unwrap()
    };
    let before = entries_decoded();
    assert_eq!(place(0), Some(1));
    assert!(entries_decoded() - before < 500);
    assert_eq!(place(999), Some(1000));
    assert_eq!(place(1000), None);
}

#[test]
fn a_hidden_run_keeps_only_the_open_unit_in_either_direction() {
    use crate::fixture::writer::{WriterArchive, prose, sid};
    let mut world = WriterArchive::new();
    world.write(
        "quiet",
        (0..64)
            .flat_map(|i| prose("quiet", i, i64::from(i) + 1, "hidden"))
            .collect(),
    );
    let pool = world.reads().unwrap();
    let reader = pool.reader().unwrap();
    let pk = reader
        .item_state(&sid("quiet"))
        .unwrap()
        .unwrap()
        .session_pk;
    let conn = reader.conn().unwrap();
    for forward in [true, false] {
        let query = if forward {
            TranscriptLine::FORWARD
        } else {
            TranscriptLine::BACKWARD
        };
        let mut run = ItemRun::new(conn, pk, forward);
        let mut scanned = 0;
        let _flow = conn
            .each(&query, params![pk, 0, 128], |row| {
                run.visit(row, &EntryClass::is_call)?;
                scanned += 1;
                assert_eq!(run.len(), 0);
                if let Some((start, _)) = &run.start {
                    assert!(forward);
                    assert_eq!(start.position, (scanned - 1) / 2 * 2);
                }
                Ok(ControlFlow::<()>::Continue(()))
            })
            .unwrap();
        assert_eq!(scanned, 128);
        assert!(run.finish().unwrap().is_empty());

        // Both clipped ends need a header that the filter never selects.
        let rows = read_entries(conn, pk, 1..128, forward, 3, |class| !class.is_header()).unwrap();
        let places: Vec<_> = rows.iter().map(|row| row.seq).collect();
        assert_eq!(places, if forward { [1, 3, 5] } else { [127, 125, 123] });
        for row in rows {
            assert_eq!(
                row.entry.key.message().unwrap().to_string(),
                format!("claude-code:quiet-p{}", row.seq / 2)
            );
        }
    }
}
