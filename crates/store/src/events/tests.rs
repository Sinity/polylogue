use crate::{
    ReadPool, StoreError,
    fixture::writer::{WriterArchive, event, prose},
};
use polylogue_model::Code;
use std::ops::ControlFlow;

#[test]
fn an_event_kind_can_be_read_in_reverse_time_without_other_events() {
    let mut fixture = WriterArchive::new();
    fixture.events = [
        ("chosen", 1000),
        ("other", 4000),
        ("chosen", 3000),
        ("chosen", 2000),
    ]
    .into_iter()
    .map(|(kind, at)| event("claude-code:events", kind, at, None))
    .collect();
    fixture.write("events", prose("events", 1, 500, "start"));
    let pool = ReadPool::open(&fixture.archive).unwrap();
    let mut times = Vec::new();
    pool.reader()
        .unwrap()
        .visit_events_by_kind("chosen", |event| {
            assert_eq!(event.kind, "chosen");
            times.push(event.at.unwrap().unix_ms());
            if times.len() == 2 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .unwrap();
    assert_eq!(times, [3000, 2000]);
}

#[test]
fn unreadable_event_coordinates_are_stored_value_failures() {
    for (change, column, reason) in [
        (
            "UPDATE event_parse SET source_start=0,source_length=-1",
            5,
            Some("negative event source coordinate"),
        ),
        (
            "UPDATE event_parse SET source_start=-1,source_length=2",
            3,
            None,
        ),
    ] {
        // An event the writer stored with its byte range and the archive
        // extent its commit is read from; the change below corrupts it.
        let mut fixture = WriterArchive::new();
        fixture.events = vec![polylogue_model::Event {
            range: Some((0, 1)),
            ..event("claude-code:events", "marker", 1000, None)
        }];
        fixture.write("events", prose("events", 1, 500, "start"));
        let id = fixture.rows("SELECT id FROM event")[0]["id"]
            .as_str()
            .unwrap()
            .to_owned();
        let conn = crate::archive::open_write(&fixture.archive.paths.index_db(), 1).unwrap();
        let pool = ReadPool::open(&fixture.archive).unwrap();
        {
            let reader = pool.reader().unwrap();
            assert!(reader.event_record(&id).unwrap().is_some());
        }
        conn.execute_batch("PRAGMA ignore_check_constraints=ON")
            .unwrap();
        conn.execute(change, []).unwrap();
        let error = pool.reader().unwrap().event_record(&id).unwrap_err();
        match &error {
            StoreError::StoredValue {
                column: found,
                reason: found_reason,
            } => {
                assert_eq!(*found, Some(column));
                if let Some(reason) = reason {
                    assert_eq!(found_reason, reason);
                }
            }
            other => panic!("expected a stored value failure, got {other:?}"),
        }
        assert_eq!(error.code(), Code::Store);
    }
}
