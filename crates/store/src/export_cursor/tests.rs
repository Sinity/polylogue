use super::*;
use crate::ParsePart;
use polylogue_model::{BlobHash, Output, RecordCounts, RecordOutcome};

const VERSION: &str = "crate::export::VERSION=2";

fn database() -> Connection {
    let conn = Connection::open_in_memory().unwrap();
    crate::schema::create_index(&conn).unwrap();
    conn.execute_batch("INSERT INTO input_key(pk,id,origin) VALUES(1,'input','fixture');")
        .unwrap();
    conn
}
fn callback(ordinal: u64, delivery_source: ExportDeliverySource, previous: BlobHash) -> ParsePart {
    let complete = matches!(delivery_source, ExportDeliverySource::Complete { .. });
    let end = match delivery_source {
        ExportDeliverySource::Complete { length, .. } => length,
        _ => 0,
    };
    let mut step = ParsePart::new(Output::default(), RecordCounts::default(), 0..end, complete);
    step.parse_version = VERSION.into();
    step.reset = ordinal == 0;
    if matches!(delivery_source, ExportDeliverySource::Item { .. }) {
        step.counts.records = 1;
        step.counts.add("item", &RecordOutcome::Used);
    }
    step.seal_export(ordinal, delivery_source, previous)
        .unwrap();
    step
}
/// What the writer does with a step's cursor beside its rows: whether it was
/// written.
fn apply_step(conn: &mut Connection, length: u64, step: &ParsePart) -> Result<bool> {
    let step = step.clone().prepare(|_| Ok(None))?;
    let tx = conn.transaction()?;
    if !accept(&tx, "input", 1, length, &step)? {
        return Ok(false);
    }
    if step.reset {
        tx.execute("DELETE FROM export_cursor", [])?;
    }
    write(&tx, 1, 1, length, &step)?;
    tx.execute(
        "INSERT OR REPLACE INTO parse_state(input_pk,chain,parser_version,state,parsed_length,waiting)
         VALUES (1,1,?1,'parsed',0,0)",
        [&step.parse_version],
    )?;
    tx.commit()?;
    Ok(true)
}
fn assert_rejected(result: Result<bool>, reason: &str) {
    match result {
        Err(StoreError::Internal(message)) => assert_eq!(message, reason),
        other => panic!("expected the rejection {reason:?}, got {other:?}"),
    }
}
fn cursor(conn: &Connection) -> (u64, bool, bool, ExportDelivery) {
    let old = stored(conn, "input", 1, VERSION).unwrap().unwrap();
    (old.length, old.has_header, old.refused, old.last)
}

#[test]
fn callback_prefix_retries_are_read_only_and_completion_waits_for_every_prior_callback() {
    let mut conn = database();
    let header = callback(
        0,
        ExportDeliverySource::ContainerHeader,
        ExportDelivery::seed(),
    );
    apply_step(&mut conn, 2, &header).unwrap();
    let mut item = callback(
        1,
        ExportDeliverySource::Item { start: 0, end: 1 },
        header.delivery.unwrap().prefix_hash,
    );
    apply_step(&mut conn, 2, &item).unwrap();
    let saved = cursor(&conn);
    assert_eq!(saved, (2, true, false, item.delivery.unwrap()));
    assert!(!apply_step(&mut conn, 2, &header).unwrap());
    assert!(!apply_step(&mut conn, 2, &item).unwrap());
    assert_eq!(cursor(&conn), saved);
    let gap = callback(
        3,
        ExportDeliverySource::Item { start: 1, end: 2 },
        item.delivery.unwrap().prefix_hash,
    );
    assert_rejected(
        apply_step(&mut conn, 2, &gap),
        "export delivery ordinal is not the expected callback position",
    );
    assert_eq!(cursor(&conn), saved);
    let mut conflict = item.clone();
    conflict.counts.used.clear();
    conflict.counts.skipped.insert("item".into(), 1);
    conflict
        .seal_export(
            1,
            ExportDeliverySource::Item { start: 0, end: 1 },
            header.delivery.unwrap().prefix_hash,
        )
        .unwrap();
    assert_rejected(
        apply_step(&mut conn, 2, &conflict),
        "export returned different data for a part already stored",
    );
    let wrong = callback(
        2,
        ExportDeliverySource::Complete {
            length: 2,
            item_count: 2,
            delivery_count: 2,
        },
        item.delivery.unwrap().prefix_hash,
    );
    assert_rejected(
        apply_step(&mut conn, 2, &wrong),
        "export completion does not account for its committed callbacks",
    );
    assert_eq!(cursor(&conn), saved);
    let complete = callback(
        2,
        ExportDeliverySource::Complete {
            length: 2,
            item_count: 1,
            delivery_count: 2,
        },
        item.delivery.unwrap().prefix_hash,
    );
    apply_step(&mut conn, 2, &complete).unwrap();
    let done = cursor(&conn);
    assert_eq!(done.3, complete.delivery.unwrap());
    assert!(!apply_step(&mut conn, 2, &complete).unwrap());
    // A single kept latest callback cannot check each older callback. Older
    // callbacks are read-only; the new prefix must reach the saved latest one
    // before it can extend or acknowledge completion.
    for step in [&header, &item, &conflict] {
        assert!(!apply_step(&mut conn, 2, step).unwrap());
    }
    assert_eq!(cursor(&conn), done);
    let forked_completion = callback(
        2,
        ExportDeliverySource::Complete {
            length: 2,
            item_count: 1,
            delivery_count: 2,
        },
        conflict.delivery.unwrap().prefix_hash,
    );
    assert_rejected(
        apply_step(&mut conn, 2, &forked_completion),
        "export returned different data for a part already stored",
    );
    let after_complete = callback(
        3,
        ExportDeliverySource::Item { start: 1, end: 2 },
        complete.delivery.unwrap().prefix_hash,
    );
    assert_rejected(
        apply_step(&mut conn, 2, &after_complete),
        "a completed immutable export cannot acquire another callback",
    );
    assert_eq!(cursor(&conn), done);
    item.delivery = None;
    assert_rejected(
        apply_step(&mut conn, 2, &item),
        "an export parse cannot switch to byte ranges",
    );
}

#[test]
fn a_refusal_stands_until_the_source_grows() {
    let mut conn = database();
    let mut refused = callback(
        0,
        ExportDeliverySource::ContainerHeader,
        ExportDelivery::seed(),
    );
    refused.counts.records = 1;
    refused
        .counts
        .add("export", &RecordOutcome::unreadable("truncated export"));
    refused.failure = Some(polylogue_model::ChainFailure::refused("truncated export"));
    refused
        .seal_export(
            0,
            ExportDeliverySource::ContainerHeader,
            ExportDelivery::seed(),
        )
        .unwrap();
    apply_step(&mut conn, 1, &refused).unwrap();
    let original = cursor(&conn);
    assert_eq!(original, (1, true, true, refused.delivery.unwrap()));
    assert!(!apply_step(&mut conn, 1, &refused).unwrap());
    assert_eq!(cursor(&conn), original);
    let header = callback(
        0,
        ExportDeliverySource::ContainerHeader,
        ExportDelivery::seed(),
    );
    assert_rejected(
        apply_step(&mut conn, 1, &header),
        "a refused immutable source cannot change its callback without a new source length",
    );
    apply_step(&mut conn, 2, &header).unwrap();
    let complete = callback(
        1,
        ExportDeliverySource::Complete {
            length: 2,
            item_count: 0,
            delivery_count: 1,
        },
        header.delivery.unwrap().prefix_hash,
    );
    apply_step(&mut conn, 2, &complete).unwrap();
    let finished = cursor(&conn);
    assert_eq!(finished, (2, true, false, complete.delivery.unwrap()));
}

#[test]
fn seals_bind_original_event_identities_and_counts() {
    let mut step = callback(
        0,
        ExportDeliverySource::ContainerHeader,
        ExportDelivery::seed(),
    );
    step.validate_export().unwrap();
    step.output.events.push(polylogue_model::EventRow {
        id: Some("original-event".into()),
        ..polylogue_model::Event {
            session: None,
            kind: "synthetic".into(),
            at: None,
            at_quality: polylogue_model::TimeQuality::Unknown,
            at_precision: None,
            at_until: None,
            after: None,
            range: Some((0, 1)),
            data: serde_json::Value::Null,
        }
        .into()
    });
    assert!(step.validate_export().is_err());
}

#[test]
fn header_line_failures_preserve_counts_and_allow_valid_items_and_complete() {
    let mut conn = database();
    let mut header = callback(
        0,
        ExportDeliverySource::ContainerHeader,
        ExportDelivery::seed(),
    );
    header.counts.records = 1;
    header
        .counts
        .add("line", &RecordOutcome::unreadable("malformed JSON line"));
    header
        .seal_export(
            0,
            ExportDeliverySource::ContainerHeader,
            ExportDelivery::seed(),
        )
        .unwrap();
    assert!(!is_refusal(&header.clone().prepare(|_| Ok(None)).unwrap()));
    apply_step(&mut conn, 2, &header).unwrap();
    assert_eq!(cursor(&conn), (2, true, false, header.delivery.unwrap()));
    let item = callback(
        1,
        ExportDeliverySource::Item { start: 0, end: 2 },
        header.delivery.unwrap().prefix_hash,
    );
    apply_step(&mut conn, 2, &item).unwrap();
    let complete = callback(
        2,
        ExportDeliverySource::Complete {
            length: 2,
            item_count: 1,
            delivery_count: 2,
        },
        item.delivery.unwrap().prefix_hash,
    );
    apply_step(&mut conn, 2, &complete).unwrap();
    let saved = cursor(&conn);
    assert_eq!(saved, (2, true, false, complete.delivery.unwrap()));
    for step in [&header, &item, &complete] {
        assert!(!apply_step(&mut conn, 2, step).unwrap());
    }
    assert_eq!(cursor(&conn), saved);
}

/// A cursor counts for the parser version its chain's parse continues with:
/// a chain to be read again begins its export again.
#[test]
fn a_parse_that_starts_again_starts_its_deliveries_again() {
    let mut conn = database();
    let header = callback(
        0,
        ExportDeliverySource::ContainerHeader,
        ExportDelivery::seed(),
    );
    assert!(apply_step(&mut conn, 2, &header).unwrap());
    assert!(!apply_step(&mut conn, 2, &header).unwrap());
    conn.execute("UPDATE parse_state SET force_reparse = 1", [])
        .unwrap();
    assert!(apply_step(&mut conn, 2, &header).unwrap());
    let mut later = header.clone();
    later.parse_version = "later".into();
    later
        .seal_export(
            0,
            ExportDeliverySource::ContainerHeader,
            ExportDelivery::seed(),
        )
        .unwrap();
    assert!(apply_step(&mut conn, 2, &later).unwrap());
}
