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
    {
        crate::fault::arm("write.batch_commit", "", crate::fault::Action::Fail, 0, 1);
        w.writer.send(alias.clone()).unwrap();
        let report = w.writer.flush_rows().unwrap();
        crate::fault::clear();
        assert_eq!(report.errors.len(), 1, "{report:?}");
        assert_eq!((report.batches, report.messages), (0, 0));
        assert_eq!(texts(&w, "copy"), ["hello"]);
    }

    w.writer.send(alias).unwrap();
    let report = w.writer.flush_rows().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    assert_eq!((report.batches, report.messages), (1, 1));
    assert_eq!(texts(&w, "original"), ["hello"]);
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

    w.writer.send(export).unwrap();
    let second = w.writer.flush_rows().unwrap();
    assert!(second.errors.is_empty(), "{second:?}");
    assert_eq!((second.batches, second.messages), (0, 0));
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

/// Submit one replay unit at a time. The commit result lets the next unit
/// enter the same open batch, without coalescing them into one savepoint.
fn measure(private: bool, inputs: u64, shared: bool, distinct: bool) {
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
        originals.push(crate::fixture::changes::PreparedBatch::new(
            bytes,
            vec![file],
        ));
        part.change = Change::Reparse { chain: 1 };
        part.observation = None;
        parts.push(part);
    }
    for stored in w
        .writer
        .archive()
        .commit_batches(originals)
        .unwrap()
        .outcome
    {
        assert_eq!(stored.unwrap().chain, 1);
    }
    let building = private.then(|| w.writer.start_replacement().unwrap());
    let writer = building.as_ref().unwrap_or(&w.writer);
    assert!(writer.flush_rows().unwrap().errors.is_empty());
    let before = facts();
    let batches = counted::BATCHES.get();
    for (i, batch) in parts.into_iter().enumerate() {
        commit_unit(writer, batch).unwrap();
        // Exercise successful commit boundaries even on a fast host.
        if private && (i + 1).is_multiple_of(4) {
            assert!(writer.flush_rows().unwrap().errors.is_empty());
        }
    }
    let report = writer.flush_rows().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    if private {
        assert_eq!(facts().messages, before.messages, "a batch composed");
        writer.index_filled();
        assert!(writer.flush_rows().unwrap().errors.is_empty());
    }
    let after = facts();
    let batches = counted::BATCHES.get() - batches;
    let evaluated = after.messages - before.messages;
    let shown = if shared { WIDTH } else { inputs * WIDTH };
    // Each message is decided once per commit that changes it: with
    // separate keys once in all, with one shared key at most once per
    // batch. The work never grows with the number of earlier statements.
    // An index nobody reads decides each once, at the end of its fill.
    let decisions = match (private, shared) {
        (_, false) => inputs,
        (true, true) => 1,
        (false, true) => batches,
    };
    assert!(
        evaluated <= WIDTH * decisions,
        "{evaluated} > {WIDTH} * {decisions}"
    );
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
    assert_eq!(
        conn.scalar::<u64>(
            "SELECT count(*) FROM (SELECT DISTINCT message_id, hash FROM message_parse)",
            []
        )
        .unwrap(),
        if distinct { inputs * WIDTH } else { shown }
    );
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
    let before = (
        facts().messages,
        counted::WHOLE_SESSIONS.get(),
        crate::summary::rows_summarized(),
    );
    w.writer
        .replace_chain(
            header.input.clone(),
            stored.chain,
            header.length,
            replacement,
        )
        .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let after = (
        facts().messages,
        counted::WHOLE_SESSIONS.get(),
        crate::summary::rows_summarized(),
    );
    assert_eq!(after, before);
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
                crate::search::matching_rows(crate::search::SnippetIndex::Prose, "'albatross'")
            ),
            &[],
        )
        .unwrap();
    assert_eq!(found[0]["n"], width);
}
