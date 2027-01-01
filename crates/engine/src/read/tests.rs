use super::*;

impl ImportedBlobReader {
    /// One stored blob read forward with its verification counted.
    fn open(
        store: &polylogue_store::blobs::Blobs,
        hash: polylogue_model::BlobHash,
        length: u64,
    ) -> polylogue_store::Result<Self> {
        Ok(Self {
            reader: Decoder::Plain(Box::new(store.read_plain(
                &hashed_blobs::Hash(hash.0),
                length,
                || Ok(()),
            )?)),
            start: 0,
            pending: Vec::new(),
        })
    }
}

fn stats(source: &ImportedBlobReader) -> hashed_blobs::VerificationStats {
    match &source.reader {
        Decoder::Plain(reader) => reader.stats(),
        Decoder::Chain(_) | Decoder::Unopened(_) => panic!("the plain reader is the counted case"),
    }
}

fn commit_blob(engine: &crate::Engine, bytes: impl std::io::Read) -> polylogue_model::BlobHash {
    let file = engine.archive.prepare_bytes(bytes).unwrap();
    engine.writer.store_blob(file).unwrap()
}

#[test]
fn stored_bytes_are_opened_at_their_first_read() {
    let home = polylogue_testkit::ClaudeHome::new();
    let body = "synthetic stored body ".repeat(10_000);
    home.append(
        "large.jsonl",
        &polylogue_testkit::claude_user("u1", "s", &body),
    );
    let (mut engine, _lock) = crate::import::tests::engine(&home, 64 << 20);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let blobs = std::sync::Arc::clone(&engine.blobs);
    let (input, chain, length): (String, i64, i64) =
        rusqlite::Connection::open(home.root.join("archive/inputs.db"))
            .unwrap()
            .query_row("SELECT input, chain, length FROM revision", [], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })
            .unwrap();
    let reads = home.reads();
    let stored = reads
        .reader()
        .unwrap()
        .stored_chain(&input, chain, length as u64)
        .unwrap();
    let hash = stored
        .single_file_blob()
        .expect("one complete segment blob");
    let extent = blobs.extent(&hashed_blobs::Hash(hash.0)).unwrap();
    let file = home.root.join("archive").join(&extent.segment);
    let aside = home.root.join("aside.hb");
    std::fs::rename(&file, &aside).unwrap();
    // A plan holds no open file: making one succeeds, reading it fails.
    let mut missing =
        ImportedBlobReader::from_chain(stored.clone(), std::sync::Arc::clone(&blobs), 0);
    assert!(missing.read_range(0, 16).is_err());
    std::fs::rename(&aside, &file).unwrap();
    let mut present = ImportedBlobReader::from_chain(stored, blobs, 0);
    assert_eq!(present.read_range(0, 1).unwrap(), b"{");
}

#[test]
fn imported_ranges_decode_each_checked_frame_once_and_release_consumed_chunks() {
    let home = polylogue_testkit::ClaudeHome::new();
    let (engine, _lock) = crate::import::tests::engine(&home, 64 << 20);
    let size = 10 * 1024 * 1024;
    let hash = commit_blob(&engine, std::io::repeat(b'x').take(size as u64));
    let mut source = ImportedBlobReader::open(&engine.blobs, hash, size as u64).unwrap();
    let verified = stats(&source);
    assert_eq!(verified.decoded_bytes, 0);
    let chunk = 1024;
    for start in (0..size).step_by(chunk) {
        let end = (start + chunk).min(size);
        assert_eq!(
            source.read_range(start as u64, end as u64).unwrap(),
            vec![b'x'; end - start]
        );
        source.consume(end as u64);
        assert!(source.pending.is_empty());
        assert!(source.pending.capacity() <= chunk);
    }
    let stats = stats(&source);
    assert_eq!(stats.decoded_bytes, size as u64);
    assert_eq!(
        stats.frames,
        size.div_ceil(hashed_blobs::DEFAULT_FRAME) as u64
    );
}

#[test]
fn imported_ranges_keep_only_the_incomplete_record_overlap() {
    let home = polylogue_testkit::ClaudeHome::new();
    let (engine, _lock) = crate::import::tests::engine(&home, 64 << 20);
    let hash = commit_blob(&engine, b"complete\npartial\n".as_slice());
    let mut source = ImportedBlobReader::open(&engine.blobs, hash, 17).unwrap();
    assert_eq!(source.read_range(0, 12).unwrap(), b"complete\npar");
    source.consume(9);
    assert_eq!(source.pending, b"par");
    assert_eq!(source.read_range(9, 17).unwrap(), b"partial\n");
    source.consume(17);
    assert!(source.pending.is_empty());
    assert_eq!(stats(&source).decoded_bytes, 17);
}

#[test]
fn a_smaller_parse_range_can_reuse_already_decoded_overlap() {
    let home = polylogue_testkit::ClaudeHome::new();
    let (engine, _lock) = crate::import::tests::engine(&home, 64 << 20);
    let hash = commit_blob(&engine, b"0123456789abcdef".as_slice());
    let mut source = ImportedBlobReader::open(&engine.blobs, hash, 16).unwrap();
    assert_eq!(source.read_range(0, 14).unwrap(), b"0123456789abcd");
    source.consume(0);
    assert_eq!(source.read_range(0, 14).unwrap(), b"0123456789abcd");
    source.consume(4);
    assert_eq!(source.read_range(4, 8).unwrap(), b"4567");
    source.consume(8);
    assert_eq!(source.read_range(8, 16).unwrap(), b"89abcdef");
    assert_eq!(stats(&source).decoded_bytes, 16);
}

#[test]
fn export_scanning_uses_one_forward_pass_over_checked_frames() {
    let home = polylogue_testkit::ClaudeHome::new();
    let (engine, _lock) = crate::import::tests::engine(&home, 64 << 20);
    let mut bytes = b"[{}".to_vec();
    for _ in 0..10_000 {
        bytes.extend_from_slice(b",{\"padding\":\"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx\"}");
    }
    bytes.push(b']');
    let hash = commit_blob(&engine, bytes.as_slice());
    let mut source = engine
        .blobs
        .read_plain(&hashed_blobs::Hash(hash.0), bytes.len() as u64, || Ok(()))
        .unwrap();
    let verified = source.stats();
    let scan = polylogue_sources::export::scan(&mut source, |_, _| Ok(())).unwrap();
    assert_eq!(scan.elements, 10_001);
    assert!(scan.peak_element_bytes < 256);
    let stats = source.stats();
    assert_eq!(verified.decoded_bytes, 0);
    assert_eq!(stats.decoded_bytes, bytes.len() as u64);
    assert_eq!(stats.frames, verified.frames + 1);
}

#[test]
fn source_range_binds_opened_file_and_rejects_swaps() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("native");
    std::fs::write(&path, b"original body").unwrap();
    let metadata = std::fs::metadata(&path).unwrap();
    let facts = polylogue_store::FileFacts::of(&metadata);
    let source = Source::open(&path, facts, false, None).unwrap();
    assert_eq!(source.range(0, facts.size).unwrap(), b"original body");
    let replacement = dir.path().join("replacement");
    std::fs::write(&replacement, b"different body").unwrap();
    std::fs::rename(replacement, &path).unwrap();
    let refused = source.range(0, facts.size).unwrap_err();
    assert!(crate::EngineError::from(refused).source_changed());
    assert!(Source::open(&path, facts, false, None).is_err());
}

/// A file removed after it was compared, or removed and not yet written
/// again, is a changed source to look at again, not a read failure.
#[test]
fn source_range_of_a_file_gone_since_planning_is_a_changed_source() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("native");
    std::fs::write(&path, b"stored line\n").unwrap();
    let facts = FileFacts::of(&std::fs::metadata(&path).unwrap());
    std::fs::remove_file(&path).unwrap();
    let refused = Source::open(&path, facts, false, None)
        .err()
        .expect("a file gone since planning cannot be read");
    assert!(crate::EngineError::from(refused).source_changed());
}

/// A version opened stops being read once the file is written, and is not
/// opened again unless the file only grew. A grown one is read to the end it
/// was found with, by a caller that compares its bytes first.
#[test]
fn a_changed_file_is_opened_again_only_when_it_grew() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("native");
    let original = b"stored line\nplanned line\n";
    let rewrites: [(&[u8], bool); 4] = [
        (b"stored line\n", false),
        (b"STORED LINE\nplanned line\n", false),
        (b"STORED LINE\nplanned line\nand more after it\n", true),
        (b"stored line\nplanned line\nand more after it\n", true),
    ];
    for (rewrite, grew) in rewrites {
        std::fs::write(&path, original).unwrap();
        let planned = std::fs::metadata(&path).unwrap();
        let facts = FileFacts::of(&planned);
        let source = Source::open(&path, facts, false, None).unwrap();
        std::fs::write(&path, rewrite).unwrap();
        // A rewrite within the filesystem's time granularity keeps the old
        // modification time; set a later one so only the change is tested.
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(planned.modified().unwrap() + std::time::Duration::from_secs(1))
            .unwrap();
        let refused = source.range(12, facts.size).unwrap_err();
        assert!(crate::EngineError::from(refused).source_changed());
        match Source::open(&path, facts, false, None) {
            Ok(source) => {
                assert!(grew);
                assert_eq!(
                    source.range(0, facts.size).unwrap(),
                    rewrite[..original.len()]
                );
            }
            Err(error) => {
                assert!(!grew);
                assert!(crate::EngineError::from(error).source_changed());
            }
        }
        assert!(
            Source::open(&path, facts, true, None).is_err(),
            "a compressed file is read as found"
        );
    }
}

#[test]
fn a_checked_append_keeps_only_the_tail_and_suffix_of_the_header_sample() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rollout");
    let held = 8192;
    let mut body = vec![b'a'; held];
    body[held - 1] = b'\n';
    body.extend_from_slice(b"new");
    std::fs::write(&path, &body).unwrap();
    let facts = FileFacts::of(&std::fs::metadata(&path).unwrap());
    let mut source = Source::open(&path, facts, false, None).unwrap();
    let mut raced = Source::open(&path, facts, false, None).unwrap();
    assert_eq!(source.range(0, 1).unwrap(), b"a");
    source.keep_append(held as u64, true).unwrap();
    std::fs::write(&path, b"changed during archive lookup").unwrap();
    assert_eq!(source.range(8191, facts.size).unwrap(), b"\nnew");
    for error in [
        source.range(4095, 4096).unwrap_err(),
        source.needs_whole_file().unwrap_err(),
        raced.keep_append(held as u64, true).unwrap_err(),
    ] {
        assert!(crate::EngineError::from(error).source_changed());
    }
}

/// A clone keeps the version it was made of, whatever is written after.
#[test]
fn a_cloned_file_is_read_as_it_was() {
    let dir = tempfile::tempdir_in(polylogue_sandbox::disk_scratch()).unwrap();
    let path = dir.path().join("native");
    std::fs::write(&path, b"original body").unwrap();
    let facts = FileFacts::of(&std::fs::metadata(&path).unwrap());
    let source = Source::open(&path, facts, false, Some(dir.path())).unwrap();
    std::fs::write(&path, b"another body, longer").unwrap();
    match source.range(0, facts.size) {
        Ok(bytes) => assert_eq!(bytes, b"original body"),
        // This file system shares no blocks: the file itself is read.
        Err(error) => assert!(crate::EngineError::from(error).source_changed()),
    }
}

#[test]
fn new_empty_file_has_body_and_eof_without_progress() {
    let home = polylogue_testkit::ClaudeHome::new();
    home.append("empty.jsonl", "");
    let path = home.home.join(".claude/projects/-proj/empty.jsonl");
    let facts = polylogue_store::FileFacts::of(&std::fs::metadata(&path).unwrap());
    let (mut engine, _lock) = crate::import::tests::engine(&home, 64);
    let origin = polylogue_sources::origin::by_name("claude-code").unwrap();
    let found = crate::collect::FoundFile { path, origin };
    let file = engine
        .capture
        .compare_file(&found, facts, true, &mut crate::Report::default())
        .unwrap()
        .expect("a file never read is captured");
    let input = file.input.clone();
    let captured = file.run(&engine.worker_context(), engine.pool.shared());
    captured.result.unwrap();
    assert_eq!(captured.stored, 0);
    assert!(captured.reached.is_some());
    let hash = hashed_blobs::Hash(*blake3::hash(b"").as_bytes());
    assert_eq!(engine.blobs.extent(&hash).unwrap().decoded_len, 0);
    let reader = engine.reads.reader().unwrap();
    let progress = reader.latest_chain(&input.id).unwrap().unwrap();
    assert_eq!(progress.stored, 0);
    assert!((progress.state == polylogue_model::chain::ChainState::Unparsed));
}

#[test]
fn malformed_middle_is_unreadable_and_later_facts_stay() {
    let home = polylogue_testkit::ClaudeHome::new();
    let first = polylogue_testkit::claude_user("first", "raw-error", "valid prefix");
    let later = "stored raw tail ".repeat(128);
    let bytes = [
        first.as_bytes(),
        b"not-json\n",
        polylogue_testkit::claude_user("later", "raw-error", &later).as_bytes(),
    ]
    .concat();
    home.append("corrupt.jsonl", std::str::from_utf8(&bytes).unwrap());
    assert!(bytes.len() > 3 * first.len());
    let mut commit = None;
    for attempt in 0..2 {
        let (mut engine, lock) = crate::import::tests::engine(&home, first.len() as u64);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "attempt {attempt}: {pass:?}");
        if attempt == 1 {
            assert_eq!(pass.bytes_stored, 0);
            assert_eq!(pass.bytes_read, 0);
        }
        let reader = engine.reads.reader().unwrap();
        let known = reader
            .known_watched_input_at(
                "test-machine",
                home.file("corrupt.jsonl").as_os_str().as_encoded_bytes(),
            )
            .unwrap()
            .unwrap();
        let progress = reader.latest_chain(&known.input_id).unwrap().unwrap();
        assert_eq!(progress.stored, bytes.len() as u64);
        assert_eq!(progress.state.parsed_to(), bytes.len() as u64);
        assert!((progress.state != polylogue_model::chain::ChainState::Unparsed));
        assert_eq!(
            reader
                .stored_range(
                    &known.input_id,
                    progress.chain,
                    0,
                    progress.stored,
                    &engine.blobs
                )
                .unwrap(),
            bytes
        );
        let version = polylogue_sources::origin::by_name("claude-code")
            .unwrap()
            .parse_version();
        let state = reader.chain_state(&known.input_id, progress.chain).unwrap();
        assert_eq!(state.version(), Some(version.as_str()));
        assert_eq!(state.parsed_to(), bytes.len() as u64);
        assert!(state.resume().is_some());
        let session = polylogue_model::SessionId::parse("claude-code:raw-error").unwrap();
        assert_eq!(
            reader
                .messages(&session, false)
                .unwrap()
                .iter()
                .map(polylogue_model::Message::text)
                .collect::<Vec<_>>(),
            ["valid prefix", later.as_str()]
        );
        let current = reader
            .message_commit(&polylogue_model::MessageId::parse("claude-code:first").unwrap())
            .unwrap()
            .unwrap();
        if let Some(commit) = commit {
            assert_eq!(current, commit);
        }
        commit = Some(current);
        drop(reader);
        assert_eq!(
            home.count("SELECT sum(used+skipped+unreadable) AS n FROM parse_state"),
            3
        );
        assert_eq!(
            home.count("SELECT sum(unreadable) AS n FROM parse_state"),
            1
        );
        drop(engine);
        drop(lock);
    }
}

#[cfg(feature = "faults")]
#[test]
fn parser_error_keeps_checkpoint_and_eof_across_reopen() {
    use polylogue_store::fault::{self, Action};
    let home = polylogue_testkit::ClaudeHome::new();
    let first = polylogue_testkit::claude_user("first", "raw-error", "valid prefix");
    let bytes = [
        first.as_bytes(),
        polylogue_testkit::claude_user("later", "raw-error", &"stored raw tail ".repeat(128))
            .as_bytes(),
    ]
    .concat();
    home.append("failed.jsonl", std::str::from_utf8(&bytes).unwrap());
    assert!(bytes.len() > 3 * first.len());
    {
        // The file is stored whole before any of it is parsed, so the
        // parse below reads a chain that no longer changes and its
        // failure stands across a reopen. A parse that fails while its
        // file is still being stored is in tests/engine/passes/live_work.rs.
        let (mut engine, _lock) = crate::import::tests::engine(&home, 64 << 20);
        fault::clear();
        fault::arm(
            "parse",
            &home.file("failed.jsonl").to_string_lossy(),
            Action::Fail,
            0,
            u32::MAX,
        );
        let stored = engine.run_until_idle().unwrap();
        fault::clear();
        assert_eq!(stored.bytes_stored, bytes.len() as u64);
    }
    let mut commit = None;
    let mut kept_checkpoint = None;
    for attempt in 0..2 {
        let (mut engine, lock) = crate::import::tests::engine(&home, first.len() as u64);
        fault::clear();
        // The real pool failure boundary is before provider parsing and after
        // byte preparation. The failure stands at the stored length, so a
        // reopen reads nothing of the chain again (docs/archive.md, parse
        // versions).
        fault::arm(
            "parse",
            &home.file("failed.jsonl").to_string_lossy(),
            Action::Panic,
            u32::from(attempt == 0),
            1,
        );
        let result = engine.run_until_idle();
        fault::clear();
        let pass = result.unwrap();
        if attempt == 0 {
            assert!(
                pass.errors
                    .iter()
                    .any(|error| error.to_string().contains("injected panic at parse")),
                "attempt {attempt}: {pass:?}"
            );
        } else {
            assert!(pass.errors.is_empty(), "attempt {attempt}: {pass:?}");
            assert_eq!(pass.bytes_read, 0, "attempt {attempt}: {pass:?}");
        }
        if attempt == 1 {
            assert_eq!(pass.bytes_stored, 0);
        }
        let reader = engine.reads.reader().unwrap();
        let known = reader
            .known_watched_input_at(
                "test-machine",
                home.file("failed.jsonl").as_os_str().as_encoded_bytes(),
            )
            .unwrap()
            .unwrap();
        let progress = reader.latest_chain(&known.input_id).unwrap().unwrap();
        assert_eq!(progress.stored, bytes.len() as u64);
        assert_eq!(progress.state.parsed_to(), first.len() as u64);
        assert!(
            (progress.state != polylogue_model::chain::ChainState::Unparsed),
            "the valid prefix keeps its parse"
        );
        assert_eq!(
            reader
                .stored_range(
                    &known.input_id,
                    progress.chain,
                    0,
                    progress.stored,
                    &engine.blobs
                )
                .unwrap(),
            bytes
        );
        let version = polylogue_sources::origin::by_name("claude-code")
            .unwrap()
            .parse_version();
        let checkpoint = reader.chain_state(&known.input_id, progress.chain).unwrap();
        assert_eq!(checkpoint.version(), Some(version.as_str()));
        assert_eq!(checkpoint.parsed_to(), first.len() as u64);
        assert!(matches!(
            checkpoint,
            polylogue_model::chain::ChainState::Failed { .. }
        ));
        if let Some(previous) = &kept_checkpoint {
            assert_eq!(&checkpoint, previous);
        }
        kept_checkpoint = Some(checkpoint);
        let session = polylogue_model::SessionId::parse("claude-code:raw-error").unwrap();
        assert_eq!(
            reader
                .messages(&session, false)
                .unwrap()
                .iter()
                .map(polylogue_model::Message::text)
                .collect::<Vec<_>>(),
            ["valid prefix"]
        );
        let current = reader
            .message_commit(&polylogue_model::MessageId::parse("claude-code:first").unwrap())
            .unwrap()
            .unwrap();
        if let Some(commit) = commit {
            assert_eq!(current, commit);
        }
        commit = Some(current);
        let report = reader.unexpected_fields(Some("claude-code")).unwrap();
        // The parser failure is the chain's parse state (docs/archive.md).
        assert_eq!(
            report.coverage[0].status(),
            polylogue_store::unexpected_fields::ParseStatus::Failed
        );
        drop(reader);
        assert_eq!(
            home.count("SELECT sum(used+skipped+unreadable) AS n FROM parse_state"),
            1
        );
        assert_eq!(
            home.count("SELECT sum(unreadable) AS n FROM parse_state"),
            0
        );
        assert_eq!(
            home.count("SELECT count(*) AS n FROM parse_state WHERE state='failed' AND failure_detail LIKE '%injected panic at parse%'"),
            1
        );
        drop(engine);
        drop(lock);
    }
}

fn matches(path: &Path, chain: &StoredChain, blobs: &Arc<Blobs>, work: &mut CaptureTimes) -> bool {
    let mut file = io::BufReader::new(File::open(path).unwrap());
    let present = check_present(blobs);
    matches!(
        compare_stream(&mut file, chain, blobs, work, present).unwrap(),
        Prefix::Matches { .. }
    )
}

#[test]
fn a_prefix_ending_inside_a_blob_needs_every_selected_byte() {
    let home = polylogue_testkit::ClaudeHome::new();
    let line = polylogue_testkit::claude_user("first", "cut", &"a".repeat(150_000));
    home.append("cut.jsonl", &line);
    let (mut engine, _lock) = crate::import::tests::engine(&home, 1 << 20);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let path = home.file("cut.jsonl");
    let input = engine.capture.location_id(&path);
    let length = line.len() as u64 - 1;
    let number = home.count(&format!(
        "SELECT min(number) AS n FROM inputs.chain WHERE input='{input}'"
    ));
    let prefix = engine.archive.stored_chain(&input, number, length).unwrap();
    let mut work = CaptureTimes::default();
    assert!(matches(&path, &prefix, &engine.blobs, &mut work));
    assert_eq!(work.prefix_stored_bytes, length);
    let mut changed = line.into_bytes();
    changed[130_000] = b'b';
    std::fs::write(&path, &changed).unwrap();
    assert!(!matches(&path, &prefix, &engine.blobs, &mut work));
    changed[130_000] = b'a';
    std::fs::write(&path, &changed).unwrap();
    let extents = prefix.extents().unwrap();
    let segment = extents[0].segment();
    std::fs::rename(engine.blobs.root().join(segment), home.root.join("aside")).unwrap();
    assert!(!matches(&path, &prefix, &engine.blobs, &mut work));
}
mod growth;
