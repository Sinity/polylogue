use super::*;

#[test]
fn a_failed_middle_batch_blocks_its_suffix_until_a_committed_progress_retry() {
    let w = test_archive();
    let make = |input, start, id, text| {
        batch(
            input,
            Route::Live,
            start,
            vec![row(start, text_message(id, input, Role::User, text, None))],
            &[input],
        )
    };
    let mut bytes_only = make("input", 0, "first", "first");
    bytes_only.parse.clear();
    bytes_only.length = 300;
    w.store_reading(bytes_only, Some(&[b'r'; 300])).unwrap();
    let batch = |start, id, text| {
        let mut b = make("input", start, id, text);
        b.change = Change::Reparse { chain: 1 };
        b.observation = None;
        b.length = 300;
        b
    };
    w.writer.send(batch(0, "first", "first")).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let mut bad = batch(100, "middle", "middle");
    bad.parse[0].counts.records = 0;
    // Worker validation can refuse a batch before it reaches the writer.
    // The committed parse position still decides where a retry starts, in either case.
    let refused_before_queue = match w.writer.send(bad) {
        Ok(()) => false,
        Err(StoreError::Counts(_)) => true,
        Err(error) => panic!("unexpected malformed-count refusal: {error}"),
    };
    match w.writer.send(batch(200, "last", "last")) {
        Ok(()) | Err(StoreError::Invalid(_)) => {}
        Err(error) => panic!("unexpected suffix refusal: {error}"),
    }
    // Stored as capture stores it, so the refusals above are still in the
    // report of the flush that follows.
    let mut unrelated = make("unrelated", 0, "other", "other");
    let (blob, files) = w.archive.prepare_blob(&SOURCE_RECORD).unwrap();
    unrelated.new_blob = Some(blob);
    w.writer
        .store_group(vec![crate::staging::PreparedBatch {
            batch: unrelated,
            files: files.into_iter().collect(),
        }])
        .unwrap();
    let report = w.writer.flush().unwrap();
    assert!(refused_before_queue || !report.errors.is_empty());
    assert_eq!(texts(&w, "input"), ["first"]);
    assert_eq!(texts(&w, "unrelated"), ["other"]);
    let reader = ReadPool::open(&w.archive).unwrap();
    let r = reader.reader().unwrap();
    let checkpoint = r.known_input_at("m", b"/p/input").unwrap().unwrap();
    let state = r
        .chain_state(&checkpoint.input_id, checkpoint.chain.unwrap())
        .unwrap();
    assert_eq!(state.parsed_to(), 100);
    drop(r);
    drop(reader);
    w.writer.send(batch(100, "middle", "middle")).unwrap();
    w.writer.send(batch(200, "last", "last")).unwrap();
    let report = w.writer.flush().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    assert_eq!(texts(&w, "input"), ["first", "middle", "last"]);
}
