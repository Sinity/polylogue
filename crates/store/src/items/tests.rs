use super::*;

#[test]
fn raw_event_reads_the_selected_source_without_scanning_unrelated_events() {
    use crate::fixture::writer::{WriterArchive, event, prose};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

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

    let conn = reader.conn().unwrap();
    let work = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&work);
    conn.progress_handler(
        100,
        Some(move || {
            count.fetch_add(1, Ordering::Relaxed);
            false
        }),
    )
    .unwrap();
    let selected = reader.stored_record(RecordTable::Event, id).unwrap();
    let missing = reader.stored_record(RecordTable::Event, "absent").unwrap();
    conn.progress_handler(0, None::<fn() -> bool>).unwrap();

    assert_eq!(
        selected,
        Some(StoredRecord {
            input: "input-selected".into(),
            bytes: vec![b'\n'],
        })
    );
    assert_eq!(missing, None);
    let work = work.load(Ordering::Relaxed);
    assert!(
        work < 30,
        "both lookups used at least {} VM steps",
        work * 100
    );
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
