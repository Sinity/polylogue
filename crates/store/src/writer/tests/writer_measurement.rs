use super::*;

fn reading(input: &str) -> Batch {
    batch(
        input,
        Route::Live,
        0,
        vec![row(
            0,
            text_message(input, input, Role::User, "hello", None),
        )],
        &[input],
    )
}

#[test]
fn writer_measurement_counts_deferred_writes_at_the_outer_commit() {
    let w = test_archive();
    w.store_reading(reading("copy"), Some(&SOURCE_RECORD))
        .unwrap();
    let report = w.writer.flush_rows().unwrap();
    assert_eq!(report.messages, 1);

    // A late alias moves the existing message, with no messages supplied
    // by this parse. The move is only composed when the batch ends.
    let mut alias = batch("original", Route::Live, 0, vec![], &["original"]);
    alias.parse[0].output.sessions[0].aliases.push(sid("copy"));
    let alias = w.commit_source(alias, &SOURCE_RECORD).unwrap();
    assert_eq!(w.writer.flush_rows().unwrap().messages, 0);
    #[cfg(feature = "faults")]
    {
        let before = record();
        crate::fault::arm("write.batch_commit", "", crate::fault::Action::Fail, 0, 1);
        w.writer.send(alias.clone()).unwrap();
        let report = w.writer.flush_rows().unwrap();
        crate::fault::clear();
        assert_eq!(report.errors.len(), 1, "{report:?}");
        assert_eq!((report.batches, report.messages), (0, 0));
        assert_eq!(texts(&w, "copy"), ["hello"]);
        let after = record();
        assert_eq!(
            after.sessions_composed_whole - before.sessions_composed_whole,
            2
        );
        assert_eq!(after.composed_messages - before.composed_messages, 1);
        assert_eq!(after.messages - before.messages, 1);
    }

    let before = record();
    w.writer.send(alias).unwrap();
    let report = w.writer.flush_rows().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    assert_eq!((report.batches, report.messages), (1, 1));
    assert_eq!(texts(&w, "original"), ["hello"]);
    let after = record();
    assert_eq!(
        after.sessions_composed_whole - before.sessions_composed_whole,
        2
    );
    assert_eq!(after.composed_messages - before.composed_messages, 1);
    assert_eq!(after.inserted_messages - before.inserted_messages, 0);
    assert_eq!(after.messages - before.messages, 1);
}

#[cfg(feature = "faults")]
#[test]
fn writer_measurement_counts_rolled_back_units_as_work() {
    let w = test_archive();
    let group = ["first", "second"]
        .into_iter()
        .map(|input| {
            let mut batch = reading(input);
            let (blob, file) = w.archive.prepare_blob(&SOURCE_RECORD).unwrap();
            batch.new_blob = Some(blob);
            crate::staging::PreparedBatch {
                batch,
                files: file.into_iter().collect(),
            }
        })
        .collect();
    let before = record();

    // Fail the joined unit after its two direct inserts, leaving the individual
    // retries to run inside the reopened batch.
    crate::fault::arm("write.index_commit", "", crate::fault::Action::Fail, 0, 1);
    let answers = w.writer.store_group(group).unwrap();
    let report = w.writer.flush_rows().unwrap();
    crate::fault::clear();

    assert!(answers.into_iter().all(|answer| answer.is_ok()));
    assert!(report.errors.is_empty(), "{report:?}");
    assert_eq!(report.messages, 2);
    let after = record();
    assert_eq!(after.units - before.units, 3);
    assert_eq!(after.inserted_messages - before.inserted_messages, 4);
    assert_eq!(after.composed_messages - before.composed_messages, 0);
    assert_eq!(after.messages - before.messages, 4);
    assert!(after.parse_statements > before.parse_statements);
}

#[test]
fn writer_measurement_ignores_already_applied_export_deliveries() {
    use polylogue_model::batch::{ExportDelivery, ExportDeliverySource};

    let w = test_archive();
    let mut export = reading("export");
    export.input.route = Route::Export;
    export.input.id = blake3::hash(&SOURCE_RECORD).to_string();
    let mut item = export.parse.remove(0);
    let mut header = ParsePart::new(Output::default(), Default::default(), 0..0, false);
    header.parse_version = item.parse_version.clone();
    header.reset = true;
    header
        .seal_export(
            0,
            ExportDeliverySource::ContainerHeader,
            ExportDelivery::seed(),
        )
        .unwrap();
    (item.start, item.parsed_upto, item.at_end, item.reset) = (0, 0, false, false);
    item.seal_export(
        1,
        ExportDeliverySource::Item { start: 0, end: 100 },
        header.delivery.as_ref().unwrap().prefix_hash,
    )
    .unwrap();
    export.parse = vec![header, item];
    let export = w.commit_source(export, &SOURCE_RECORD).unwrap();
    assert_eq!(w.writer.flush_rows().unwrap().messages, 0);
    w.writer.send(export.clone()).unwrap();
    let first = w.writer.flush_rows().unwrap();
    assert!(first.errors.is_empty(), "{first:?}");
    assert_eq!((first.batches, first.messages), (1, 1));

    let before = record();
    w.writer.send(export).unwrap();
    let second = w.writer.flush_rows().unwrap();
    assert!(second.errors.is_empty(), "{second:?}");
    assert_eq!((second.batches, second.messages), (0, 0));
    let after = record();
    assert_eq!(after.units, before.units);
    assert_eq!(after.messages, before.messages);
    assert_eq!(texts(&w, "export"), ["hello"]);
}

#[test]
fn construction_work_across_inputs() {
    for inputs in [1, 4, 16, 64] {
        measure(false, inputs, false, false);
        measure(false, inputs, true, false);
    }
}

#[test]
fn construction_work_in_a_private_index() {
    measure(true, 64, false, false);
    measure(true, 64, true, false);
}

#[test]
fn construction_work_with_distinct_versions() {
    for inputs in [16, 64] {
        measure(false, inputs, true, true);
    }
}

/// Submit one replay unit at a time. The receipt lets the next unit enter
/// the same open batch, without coalescing them into one savepoint.
fn measure(private: bool, inputs: u64, shared: bool, distinct: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    const WIDTH: u64 = 8;
    let w = test_archive();
    let mut parts = Vec::new();
    let mut originals = Vec::new();
    for n in 0..inputs {
        let source = format!("input-{n:02}");
        let name = if shared { "shared" } else { &source };
        let messages = (0..WIDTH)
            .map(|i| {
                let id = format!("{name}-{i}");
                let text = if distinct { &source } else { &id };
                let mut message = text_message(&id, "s", Role::User, text, None);
                if i > 0 {
                    message.parent =
                        Some(MessageId::parse(&format!("claude-code:{name}-{}", i - 1)).unwrap());
                }
                row(10 * i, message)
            })
            .collect();
        let mut part = batch(&source, Route::Live, 0, messages, &["s"]);
        part.parse[0].output.events.push(
            Event {
                session: Some(sid("s")),
                kind: "marker".into(),
                at: None,
                at_quality: polylogue_model::TimeQuality::Unknown,
                at_precision: None,
                at_until: None,
                after: Some(MessageId::parse(&format!("claude-code:{name}-0")).unwrap()),
                range: Some((90, 95)),
                data: Json::Null,
            }
            .into(),
        );
        let mut bytes = part.clone();
        bytes.parse.clear();
        let (blob, file) = w.archive.prepare_blob(&SOURCE_RECORD).unwrap();
        bytes.new_blob = Some(blob);
        originals.push(crate::staging::PreparedBatch {
            batch: bytes,
            files: file.into_iter().collect(),
        });
        part.change = Change::Reparse { chain: 1 };
        part.observation = None;
        parts.push(part);
    }
    for stored in w.writer.admit_group(originals).unwrap().outcome {
        assert_eq!(stored.unwrap().chain, 1);
    }
    let building = private.then(|| w.writer.start_replacement().unwrap());
    let writer = building.as_ref().unwrap_or(&w.writer);
    assert!(writer.flush_rows().unwrap().errors.is_empty());
    let before = record();
    let reads = record::MESSAGE_READS.load(Relaxed);
    let events = record::EVENT_READS.load(Relaxed);
    let settled = record::SETTLED.load(Relaxed);
    for batch in parts {
        admit_unit(writer, batch).unwrap();
    }
    let report = writer.flush_rows().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    let after = record();
    let reads = record::MESSAGE_READS.load(Relaxed) - reads;
    let events = record::EVENT_READS.load(Relaxed) - events;
    let settled = record::SETTLED.load(Relaxed) - settled;
    let batches = after.batches - before.batches;
    let composed = after.composed_messages - before.composed_messages;
    let shown = if shared { WIDTH } else { inputs * WIDTH };
    eprintln!(
        "private={private} shared={shared} distinct={distinct} inputs={inputs} batches={batches} composed={composed} reads={reads} events={events} settled={settled} steps={} rows={} pages={} writer={:?}",
        after.vm_steps - before.vm_steps,
        after.rows - before.rows,
        after.pages_written - before.pages_written,
        after.parse_rows - before.parse_rows + (after.compose - before.compose)
    );
    assert_eq!(after.units - before.units, inputs);
    assert_eq!(settled, batches);
    if shared && inputs > 1 {
        assert!((WIDTH..=WIDTH * batches).contains(&composed));
        // One carrier probe on admission and one final reduction
        // per key. A real early commit can revisit earlier claims.
        // Different versions may also need one parent membership
        // lookup per message, shared among the competing versions.
        let passes = if distinct { 2 } else { 1 };
        assert!(reads <= WIDTH * (inputs - 1 + passes * batches * inputs));
        assert!(events <= inputs * (1 + 2 * batches) + batches);
    } else {
        assert_eq!((composed, reads, events), (0, 0, 0));
    }
    let pool = writer.read_pool(1, 8 << 20).unwrap();
    let reader = pool.reader().unwrap();
    let conn = reader.conn().unwrap();
    assert_eq!(
        conn.scalar::<u64>("SELECT count(*) FROM message_parse", [])
            .unwrap(),
        inputs * WIDTH
    );
    assert_eq!(
        conn.scalar::<u64>("SELECT count(*) FROM message", [])
            .unwrap(),
        shown
    );
    assert_eq!(
        conn.scalar::<u64>("SELECT count(*) FROM event", [])
            .unwrap(),
        shown / WIDTH
    );
    assert_eq!(
        conn.scalar::<u64>("SELECT count(*) FROM event_parse", [])
            .unwrap(),
        inputs
    );
    assert_eq!(after.inserted_messages - before.inserted_messages, shown);
    assert_eq!(
        conn.scalar::<u64>(
            "SELECT count(*) FROM (SELECT DISTINCT message_id, hash FROM message_parse)",
            []
        )
        .unwrap(),
        if distinct { inputs * WIDTH } else { shown }
    );
}
