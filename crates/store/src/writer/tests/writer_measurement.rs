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
    let group = ["first", "refused", "second"]
        .into_iter()
        .map(|input| {
            let batch = reading(input);
            let file = w.archive.prepare_bytes(SOURCE_RECORD.as_slice()).unwrap();
            crate::staging::PreparedBatch::new(batch, vec![file])
        })
        .collect();
    let before = record();

    // The middle unit wrote claims before its savepoint rolled back.
    // Both neighbours reach projection together at the outer commit.
    crate::fault::arm("write.index_commit", "", crate::fault::Action::Fail, 1, 1);
    let answers = w.writer.store_group(group).unwrap();
    let report = w.writer.flush_rows().unwrap();
    crate::fault::clear();

    assert!(
        matches!(answers.as_slice(), [Ok(_), Err(_), Ok(_)]),
        "{answers:?}"
    );
    assert!(
        answers[1]
            .as_ref()
            .unwrap_err()
            .to_string()
            .contains("write.index_commit")
    );
    assert!(report.errors.is_empty(), "{report:?}");
    assert_eq!(report.messages, 2);
    let after = record();
    assert_eq!(after.units - before.units, 3);
    assert_eq!(after.batches - before.batches, 1);
    assert_eq!(after.inserted_messages - before.inserted_messages, 2);
    assert_eq!(after.composed_messages - before.composed_messages, 0);
    assert_eq!(after.messages - before.messages, 2);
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
        let file = w.archive.prepare_bytes(SOURCE_RECORD.as_slice()).unwrap();
        originals.push(crate::staging::PreparedBatch::new(bytes, vec![file]));
        part.change = Change::Reparse { chain: 1 };
        part.observation = None;
        parts.push(part);
    }
    for stored in w.writer.archive().admit_group(originals).unwrap().outcome {
        assert_eq!(stored.unwrap().chain, 1);
    }
    let building = private.then(|| w.writer.start_replacement().unwrap());
    let writer = building.as_ref().unwrap_or(&w.writer);
    assert!(writer.flush_rows().unwrap().errors.is_empty());
    let before = record();
    let reads = record::MESSAGE_READS.load(Relaxed);
    let witnesses = record::WITNESS_READS.load(Relaxed);
    let prefixes = record::PUBLISHED_PREFIXES.load(Relaxed);
    let events = record::EVENT_READS.load(Relaxed);
    let settled = record::SETTLED.load(Relaxed);
    for (i, batch) in parts.into_iter().enumerate() {
        admit_unit(writer, batch).unwrap();
        // Exercise successful publication boundaries even on a fast host.
        if private && (i + 1).is_multiple_of(4) {
            assert!(writer.flush_rows().unwrap().errors.is_empty());
        }
    }
    let report = writer.flush_rows().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    let after = record();
    let reads = record::MESSAGE_READS.load(Relaxed) - reads;
    let events = record::EVENT_READS.load(Relaxed) - events;
    let settled = record::SETTLED.load(Relaxed) - settled;
    let batches = after.batches - before.batches;
    let witnesses = record::WITNESS_READS.load(Relaxed) - witnesses;
    let prefixes = record::PUBLISHED_PREFIXES.load(Relaxed) - prefixes - batches * before.units;
    let composed = after.composed_messages - before.composed_messages;
    let shown = if shared { WIDTH } else { inputs * WIDTH };
    eprintln!(
        "private={private} shared={shared} distinct={distinct} inputs={inputs} batches={batches} composed={composed} prefixes={prefixes} witnesses={witnesses} reads={reads} events={events} settled={settled} steps={} rows={} pages={} writer={:?}",
        after.vm_steps - before.vm_steps,
        after.rows - before.rows,
        after.pages_written - before.pages_written,
        after.parse_rows - before.parse_rows + (after.compose - before.compose)
    );
    assert_eq!(after.units - before.units, inputs);
    assert_eq!(settled, batches);
    // Every unit introduces WIDTH claims. Admission reads just one
    // independent witness for an overlap. Each publication visits every
    // current candidate once for a changed key, including the first
    // publication. Repeated bodies still have independent votes.
    assert!((inputs..=inputs * (inputs + 1) / 2).contains(&prefixes));
    let candidates = if shared { prefixes } else { inputs };
    let decisions = if shared { batches } else { inputs };
    assert_eq!(witnesses, if shared { WIDTH * (inputs - 1) } else { 0 });
    assert_eq!(reads, WIDTH * candidates);
    if shared && !distinct {
        // After the first candidate of each key, every vote can reuse
        // that exact piece's decoded header for this publication.
        assert_eq!(
            after.message_reads.header_hits - before.message_reads.header_hits,
            WIDTH * (prefixes - batches)
        );
    }
    assert_eq!(after.messages - before.messages, WIDTH * decisions);
    assert_eq!(composed, WIDTH * decisions - shown);
    let decoded = after.message_reads.full_values - before.message_reads.full_values;
    let prepared = after.message_reads.prepared_values - before.message_reads.prepared_values;
    assert_eq!(decoded + prepared, WIDTH * decisions);
    // A distinct later version may lose to an earlier publication. Equal
    // statements share the exact stored piece, whichever input wins credit.
    if distinct {
        assert!(prepared >= WIDTH);
    } else {
        assert_eq!(decoded, 0);
    }
    assert!((1..=32 * 1024 * 1024).contains(&after.message_reads.peak_prepared_charge));
    // Only election needs the statements. Discovery needs session names.
    assert_eq!(events, candidates);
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

/// Replay the same population with one input per publication and with
/// several. Include opposite arrival orders, unrelated versions of every
/// key, and entirely disjoint keys (one candidate each).
#[test]
#[ignore = "writer cost measurement"]
fn overlapping_writer_cost() {
    use std::sync::atomic::Ordering::Relaxed;
    const WIDTH: u64 = 1024;
    const INPUTS: u64 = 12;
    crate::timing::set_workers_enabled(true);
    for (stride, reverse, window) in [
        (Some(0), false, 1),
        (Some(0), true, 1),
        (Some(8), false, 1),
        (Some(8), true, 1),
        (Some(1), false, 1),
        (None, false, 1),
        (Some(0), false, 4),
        (Some(8), true, 4),
        (Some(1), false, 4),
    ] {
        let w = test_archive();
        let mut parts = Vec::new();
        for n in 0..INPUTS {
            let input = format!("source-{n:02}");
            let mut bytes = Vec::new();
            let mut rows = Vec::new();
            for i in 0..WIDTH {
                let variant = if stride.is_some_and(|s| s != 0 && i.is_multiple_of(s)) {
                    n
                } else {
                    0
                };
                let name = if stride.is_none() { &input } else { "node" };
                let id = format!("{name}-{i:04}");
                let text = format!("{id} version {variant:02} {}", "word ".repeat(96));
                let mut message = text_message(&id, "shared", Role::User, &text, None);
                if i > 0 {
                    message.parent = Some(
                        MessageId::parse(&format!("claude-code:{name}-{:04}", i - 1)).unwrap(),
                    );
                }
                let mut record = row(bytes.len() as u64, message);
                bytes.extend_from_slice(text.as_bytes());
                bytes.push(b'\n');
                record.end = bytes.len() as u64;
                rows.push(record);
            }
            let mut part = batch(&input, Route::Live, 0, rows, &["shared"]);
            part.length = bytes.len() as u64;
            part.parse[0].parsed_upto = part.length;
            let part = w.commit_source(part, &bytes).unwrap();
            parts.push(part);
        }
        if reverse {
            parts.reverse();
        }
        let building = w.writer.start_replacement().unwrap();
        let writer = &building;
        assert!(writer.flush_rows().unwrap().errors.is_empty());
        let before = record();
        let reads = record::MESSAGE_READS.load(Relaxed);
        let peak = super::whole_session_memory::peak_growth(|| {
            for (i, part) in parts.into_iter().enumerate() {
                admit_unit(writer, part).unwrap();
                if (i + 1) % window == 0 {
                    assert!(writer.flush_rows().unwrap().errors.is_empty());
                }
            }
        });
        let after = record();
        eprintln!(
            "stride={stride:?} reverse={reverse} window={window} peak_bytes={peak} batches={} composed={} statement_reads={} sql_statements={} steps={} parse_steps={} pages={} parse={:?} compose={:?} full_values={} prepared_values={} peak_prepared_charge={}",
            after.batches - before.batches,
            after.composed_messages - before.composed_messages,
            record::MESSAGE_READS.load(Relaxed) - reads,
            after.statements - before.statements,
            after.vm_steps - before.vm_steps,
            after.parse_vm_steps - before.parse_vm_steps,
            after.pages_written - before.pages_written,
            after.parse_rows - before.parse_rows,
            after.compose - before.compose,
            after.message_reads.full_values - before.message_reads.full_values,
            after.message_reads.prepared_values - before.message_reads.prepared_values,
            after.message_reads.peak_prepared_charge,
        );
        let shown = if stride.is_none() {
            WIDTH * INPUTS
        } else {
            WIDTH
        };
        let changed = match stride {
            None | Some(0) => 0,
            Some(n) => WIDTH.div_ceil(n),
        };
        let pool = writer.read_pool(1, 8 << 20).unwrap();
        let reader = pool.reader().unwrap();
        let conn = reader.conn().unwrap();
        assert_eq!(
            conn.scalar::<u64>("SELECT count(*) FROM message", [])
                .unwrap(),
            shown
        );
        assert_eq!(
            conn.scalar::<u64>(
                "SELECT count(*) FROM message_parse WHERE message_pk IS NOT NULL",
                []
            )
            .unwrap(),
            WIDTH * INPUTS
        );
        assert_eq!(
            conn.scalar::<u64>(
                "SELECT count(*) FROM (SELECT DISTINCT message_id, hash FROM message_parse)",
                []
            )
            .unwrap(),
            shown + changed * (INPUTS - 1)
        );
        drop(reader);
        drop(pool);
        drop(building);
        let worker = crate::timing::workers()
            .into_iter()
            .rfind(|worker| worker.name == WRITER_THREAD)
            .unwrap();
        eprintln!(
            "private writer lifetime CPU seconds {:?}",
            worker.cpu_seconds
        );
        drop(w);
    }
    crate::timing::set_workers_enabled(false);
}

#[test]
fn replacing_only_the_working_directory_keeps_the_transcript_and_search() {
    let width = 64;
    let mut w = test_archive();
    let transcript = batch(
        "transcript",
        Route::Live,
        0,
        (0..width)
            .map(|i| {
                row(
                    0,
                    text_message(
                        &format!("line-{i}"),
                        "s",
                        Role::User,
                        &format!("albatross {i}"),
                        None,
                    ),
                )
            })
            .collect(),
        &["s"],
    );
    let mut header = batch("header", Route::Recorded, 0, vec![], &["s"]);
    header.parse[0].output.sessions[0].cwd = vec!["/before".into()];
    w.store_reading(transcript, Some(&SOURCE_RECORD)).unwrap();
    let stored = w.store_reading(header.clone(), Some(&[b'h'; 100])).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let pool = ReadPool::open(&w.archive).unwrap();
    let expected = pool.reader().unwrap().messages(&sid("s"), false).unwrap();
    assert_eq!(expected.len(), width);
    let path = "/after";
    let mut step = header.parse[0].clone();
    step.output.sessions[0].cwd = vec![path.into()];
    let mut replacement = Replacement::new().unwrap();
    replacement.push(step).unwrap();
    let before = record();
    w.writer
        .replace_chain(
            header.input.clone(),
            stored.chain,
            header.length,
            replacement,
        )
        .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let after = record();
    assert_eq!(after.composed_messages, before.composed_messages);
    assert_eq!(
        after.sessions_composed_whole,
        before.sessions_composed_whole
    );
    assert_eq!(after.fold_rows, before.fold_rows);
    let r = pool.reader().unwrap();
    let headers = r
        .query(
            "SELECT cwd,message_count FROM session WHERE id='claude-code:s'",
            &[],
        )
        .unwrap();
    assert_eq!(
        headers,
        [serde_json::json!({"cwd":path,"message_count":width})]
    );
    drop(r);
    drop(pool);
    w.writer.stop();
    w.writer = Writer::start(&w.archive).unwrap();
    let pool = ReadPool::open(&w.archive).unwrap();
    let r = pool.reader().unwrap();
    assert_eq!(r.messages(&sid("s"), false).unwrap(), expected);
    let found = r
        .query(
            &format!(
                "SELECT count(*) AS n FROM ({})",
                crate::search::matching_texts(crate::search::SnippetIndex::Prose, "'albatross'")
            ),
            &[],
        )
        .unwrap();
    assert_eq!(found[0]["n"], width);
}
