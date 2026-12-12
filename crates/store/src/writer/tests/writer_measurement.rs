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
