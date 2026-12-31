use super::*;

impl Engine {
    /// Stores one captured import and brings the index to it.
    pub(crate) fn import_captured(
        &mut self,
        path: &Path,
        origin: &'static OriginSpec,
        captured: PreparedBytes,
        report: &mut ImportReport,
    ) -> Result<(), EngineError> {
        let step = self
            .file_import()
            .import_step(path, origin, None, captured)?;
        self.import_one(path, step, report)
    }

    /// Stores one step of an import and brings the index to it.
    pub(crate) fn import_one(
        &mut self,
        path: &Path,
        step: Store,
        report: &mut ImportReport,
    ) -> Result<(), EngineError> {
        if let Some(due) = self.store_one(path, step, report)? {
            self.catch_up.judge([due.input.id]);
            self.finish_catch_up(&mut report.work)?;
        }
        Ok(())
    }

    /// Stores the complete import once and reads its chain as pending;
    /// `None` when the writer refused it or nothing is pending.
    pub(crate) fn import_pending(
        &mut self,
        path: &Path,
        origin: &'static OriginSpec,
        captured: PreparedBytes,
        report: &mut ImportReport,
    ) -> Result<Option<crate::parse::Pending>, EngineError> {
        let step = self
            .file_import()
            .import_step(path, origin, None, captured)?;
        self.store_one(path, step, report)
    }

    fn store_one(
        &mut self,
        path: &Path,
        step: Store,
        report: &mut ImportReport,
    ) -> Result<Option<crate::parse::Pending>, EngineError> {
        let mut admitted = self.writer.archive().commit_group(vec![step])?;
        let stored = match admitted.outcome.pop().expect("one import outcome") {
            Ok(stored) => stored,
            Err(error) => {
                report
                    .work
                    .errors
                    .push(polylogue_model::Failure::new(path.display(), &error));
                return Ok(None);
            }
        };
        if stored.already_stored {
            report.already_stored.push(path.to_path_buf());
        } else {
            report.imported.push(path.to_path_buf());
            report.work.bytes_stored += stored.length;
        }
        self.pending(&stored.input)
    }

    /// The latest chain of `input` as pending work, when the index is
    /// behind it.
    pub(crate) fn pending(
        &self,
        input: &str,
    ) -> Result<Option<crate::parse::Pending>, EngineError> {
        let pending = self
            .reads
            .reader()?
            .pending_chains_for(&[input], crate::parser_versions())?;
        let found = crate::pool::Found::Committed(std::cmp::Reverse(None));
        Ok(pending
            .into_iter()
            .find(|chain| chain.current)
            .and_then(|chain| crate::parse::Pending::of(chain, found, self.config.chunk)))
    }

    /// Lets catch-up discover and parse the archive's pending chains.
    pub(crate) fn finish_catch_up(&mut self, report: &mut Report) -> Result<(), EngineError> {
        self.drive_catch_up(report, None, |engine| {
            Ok(engine.catch_up.walked() && engine.catch_up.quiet())
        })?;
        self.flush(report)
    }

    /// Parses `chain` on this thread, with the origin's export parser or
    /// the one given, and waits for the writer's answer.
    pub(crate) fn parse_now(
        &self,
        mut chain: crate::parse::Pending,
        export_parser: Option<&mut dyn polylogue_sources::export::ExportParser>,
    ) -> crate::parse::Parsed {
        assert!(
            chain.go_on_from(&self.reads).unwrap(),
            "a stale chain state"
        );
        let mut parsed = crate::parse::parse(
            chain,
            &self.worker_context(),
            &self.writer.sender(),
            self.pool.shared(),
            export_parser,
        );
        parsed.answered();
        parsed
    }
}

/// 256 KiB that share nothing with themselves, a whole number of three-byte
/// groups.
fn large_body() -> Vec<u8> {
    (0..8_193_u32)
        .flat_map(|n| *blake3::hash(&n.to_le_bytes()).as_bytes())
        .collect()
}

/// `bytes`, a whole number of three-byte groups, in base64.
fn base64(bytes: &[u8]) -> String {
    let digits = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let (groups, rest) = bytes.as_chunks::<3>();
    assert!(rest.is_empty());
    groups
        .iter()
        .flat_map(|&[a, b, c]| {
            let group = u32::from_be_bytes([0, a, b, c]);
            [18, 12, 6, 0].map(|shift| char::from(digits[(group >> shift) as usize & 63]))
        })
        .collect()
}

/// Stores `bytes` as an import, which cuts them.
fn import_in_chunks(engine: &Engine, bytes: &[u8]) {
    let prepared = engine.archive.prepare_bytes(bytes).unwrap();
    let input = prepared.hash().to_string();
    let origin = polylogue_sources::origin::by_name("claude-code").unwrap();
    let step = engine
        .file_import()
        .import_step(Path::new("/synthetic/file.bin"), origin, None, prepared)
        .unwrap();
    let stored = engine.writer.archive().commit_group(vec![step]).unwrap();
    stored.outcome.into_iter().for_each(|one| {
        one.unwrap();
    });
    let reader = engine.reads.reader().unwrap();
    let chain = reader.latest_stored_chain(&input).unwrap().unwrap();
    let extents: i64 = rusqlite::Connection::open(engine.archive.paths().inputs_db())
        .unwrap()
        .query_row(
            "SELECT count(*) FROM extent WHERE input = ?1 AND chain = ?2",
            rusqlite::params![input, chain.chain],
            |row| row.get(0),
        )
        .unwrap();
    assert!(extents > 1);
}

/// The body a message names is stored, reads back as `expected`, and the
/// full check finds nothing wrong.
fn assert_named_body(engine: &Engine, hash: polylogue_model::BlobHash, expected: &[u8]) {
    let reader = engine.reads.reader().unwrap();
    let size = expected.len() as u64;
    assert_eq!(reader.stored_body(&hash).unwrap(), Some(size));
    assert!(reader.stored_body_range(&hash, 0, size).unwrap() == expected);
    drop(reader);
    let found =
        polylogue_store::verify::verify(&engine.reads, &engine.blobs, None, &mut |_| Ok(()))
            .unwrap();
    assert!(found.problems.is_empty(), "{:?}", found.problems);
}

#[test]
fn capture_keeps_original_identity_after_the_source_is_rewritten_or_deleted() {
    use polylogue_testkit::{ClaudeHome, claude_user};
    for delete in [false, true] {
        let w = ClaudeHome::new();
        let path = w.dir.path().join("s1.jsonl");
        let original = claude_user("u1", "s1", "captured");
        std::fs::write(&path, &original).unwrap();
        let (mut engine, _lock) = engine(&w, 64);
        let captured = engine
            .archive
            .prepare_bytes(std::fs::File::open(&path).unwrap())
            .unwrap();
        if delete {
            std::fs::remove_file(&path).unwrap();
        } else {
            std::fs::write(&path, claude_user("u1", "s1", "replacement")).unwrap();
        }
        let origin = polylogue_sources::origin::by_name("claude-code").unwrap();
        let mut report = ImportReport::default();
        engine
            .import_captured(&path, origin, captured, &mut report)
            .unwrap();
        assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
        assert_eq!(w.texts("s1"), ["captured"]);
        let reader = engine.reads.reader().unwrap();
        let stored = reader
            .latest_chain(blake3::hash(original.as_bytes()).to_hex().as_ref())
            .unwrap()
            .unwrap();
        assert_eq!(stored.stored, original.len() as u64);
        assert_eq!(stored.state.parsed_to(), original.len() as u64);
        assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.extent"), 1);
        assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.blob"), 1);
    }
}

#[test]
fn a_registered_import_retries_after_restart_without_storing_part_blobs() {
    use polylogue_testkit::{ClaudeHome, claude_user};
    let w = ClaudeHome::new();
    let path = w.dir.path().join("s1.jsonl");
    let original = claude_user("u1", "s1", "stored before parse");
    std::fs::write(&path, &original).unwrap();
    {
        let (mut engine, _lock) = engine(&w, 64);
        let captured = engine
            .archive
            .prepare_bytes(std::fs::File::open(&path).unwrap())
            .unwrap();
        let origin = polylogue_sources::origin::by_name("claude-code").unwrap();
        let mut report = ImportReport::default();
        // Simulate a stop after committing the source and before the parse job.
        let due = engine
            .import_pending(&path, origin, captured, &mut report)
            .unwrap()
            .unwrap();
        assert_eq!(due.stored, original.len() as u64);
    }
    let (mut engine, _lock) = engine(&w, 64);
    let retry = engine
        .import_with_options(
            std::slice::from_ref(&path),
            &ImportOptions {
                origin: Some("claude-code".into()),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(retry.work.errors.is_empty(), "{:?}", retry.work.errors);
    assert_eq!(retry.already_stored, [path]);
    assert_eq!(retry.work.bytes_stored, 0);
    assert_eq!(retry.readable, Readable::Now);
    assert_eq!(w.texts("s1"), ["stored before parse"]);
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.revision"), 1);
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.extent"), 1);
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.blob"), 1);
}

#[cfg(feature = "faults")]
#[test]
fn multipart_import_rolls_back_both_parts_and_retries_with_a_ready_summary() {
    use crate::parse::End;
    use polylogue_store::fault::{self, Action};
    use polylogue_store::writer::PublicationOutcome;
    use polylogue_testkit::ClaudeHome;

    let home = ClaudeHome::new();
    // Codex imports stream at record boundaries. Claude exports need
    // the complete file to resolve ownership before publication.
    let (thread, name, first, last) = codex_parts();
    let session = polylogue_model::SessionId::parse(&format!("codex:{thread}")).unwrap();
    let (mut engine, _lock) = engine_with_workers(&home, first.len() as u64, 1);
    let original = first + &last;
    let captured = engine.archive.prepare_bytes(original.as_bytes()).unwrap();
    let due = engine
        .import_pending(
            &home.dir.path().join(name),
            polylogue_sources::origin::by_name("codex").unwrap(),
            captured,
            &mut ImportReport::default(),
        )
        .unwrap()
        .unwrap();
    let input = due.input.id.clone();
    assert!(engine.writer.flush_rows().unwrap().errors.is_empty());

    // Fail the first publication. Both units must have been admitted by
    // then, or the suffix would be refused on its rolled-back predecessor.
    fault::arm("write.index_commit", "", Action::Record, 0, u32::MAX);
    fault::arm("write.batch_commit", "", Action::Fail, 0, 1);
    let parsed = engine.parse_now(due, None);
    let report = engine.writer.flush_rows().unwrap();
    assert_eq!(fault::recorded("write.index_commit").len(), 2);
    fault::clear();
    assert!(matches!(parsed.end, End::Done), "{:?}", parsed.end);
    assert!(matches!(
        parsed.chain.receipt().unwrap().outcome(),
        Some(PublicationOutcome::RolledBack(_))
    ));
    assert_eq!(report.errors.len(), 1);
    assert_eq!(engine.pending(&input).unwrap().unwrap().from, 0);
    assert!(home.count("SELECT count(*) AS n FROM message") == 0);

    // The terminal part makes this session eligible for immediate
    // summarization even though its prefix was background work.
    let _pause: polylogue_store::fault::Pause = engine.writer.sender().pause_summary_for_test();
    let mut retry = Report::default();
    engine.finish_catch_up(&mut retry).unwrap();
    assert!(retry.errors.is_empty(), "{retry:?}");
    assert!(engine.pending(&input).unwrap().is_none());
    let messages = home.read(|reader| reader.messages(&session, false));
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].blocks[0].text(), Some("original prompt"));
    assert_eq!(messages[1].blocks[0].text(), Some("continued answer"));
    assert_eq!(
        home.count("SELECT count(*) AS n FROM summary_pending WHERE waiting_since IS NULL"),
        1
    );
}

#[cfg(feature = "faults")]
fn commit_import_prefix(
    home: &polylogue_testkit::ClaudeHome,
    path: &std::path::Path,
    origin: &str,
    original: &str,
    cursor: u64,
    deliveries: u32,
) {
    use polylogue_store::fault::{self, Action};
    let (mut engine, _lock) = engine(home, cursor - u64::from(deliveries));
    let origin = polylogue_sources::origin::by_name(origin).unwrap();
    let captured = engine.archive.prepare_bytes(original.as_bytes()).unwrap();
    let due = engine
        .import_pending(path, origin, captured, &mut ImportReport::default())
        .unwrap()
        .unwrap();
    let (input, chain) = (due.input.id.clone(), due.chain);
    // The first batch ends at a byte offset for native lines, or after
    // complete export records (the staged ranges exclude their LF).
    fault::arm(
        "parse",
        &path.to_string_lossy(),
        Action::Fail,
        deliveries.max(1),
        1,
    );
    let parsed = engine.parse_now(due, None);
    fault::clear();
    assert!(
        matches!(parsed.end, crate::parse::End::Failed(_)),
        "{:?}",
        parsed.end
    );
    engine.writer.flush().unwrap();
    let reader = engine.reads.reader().unwrap();
    let state = reader.chain_state(&input, chain).unwrap();
    assert_eq!(state.version(), Some(origin.parse_version().as_str()));
    if deliveries == 0 {
        assert_eq!(state.parsed_to(), cursor);
    } else {
        assert_eq!(state.parsed_to(), 0);
        assert_eq!(
            state.deliveries(original.len() as u64),
            u64::from(deliveries)
        );
    }
    assert!(state.resume().is_some());
}

#[test]
fn reimport_replaces_the_parse_written_by_an_older_parser() {
    use polylogue_model::{Output, Session, SessionId, SessionKind};
    use polylogue_store::fixture::changes::{Batch, Change, PreparedBatch};
    use polylogue_store::writer::ParsePart;
    use polylogue_testkit::{ClaudeHome, claude_user};

    let home = ClaudeHome::new();
    let path = home.dir.path().join("old-parser.jsonl");
    let original = claude_user("user", "correct", "original from the archive");
    std::fs::write(&path, &original).unwrap();
    let (mut engine, _lock) = engine(&home, 64);
    let origin = polylogue_sources::origin::by_name("claude-code").unwrap();
    let captured = engine.archive.prepare_bytes(original.as_bytes()).unwrap();
    let plan = engine
        .import_pending(&path, origin, captured, &mut ImportReport::default())
        .unwrap()
        .unwrap();

    let obsolete = SessionId::parse("claude-code:obsolete").unwrap();
    let mut part = ParsePart::new(
        Output {
            sessions: vec![Session::new(obsolete.clone(), SessionKind::Main)],
            ..Default::default()
        },
        Default::default(),
        0..plan.stored,
        true,
    );
    part.parse_version = "obsolete-parser".into();
    let batch = Batch {
        input: plan.input,
        change: Change::Reparse { chain: plan.chain },
        observation: None,
        length: plan.stored,
        parse: vec![part],
        release: Default::default(),
    };
    for result in engine
        .writer
        .store_group(vec![PreparedBatch::new(batch, Vec::new())])
        .unwrap()
    {
        result.unwrap();
    }
    assert!(
        engine
            .reads
            .reader()
            .unwrap()
            .session(&obsolete)
            .unwrap()
            .is_some()
    );

    let report = engine
        .import_with_options(
            std::slice::from_ref(&path),
            &ImportOptions {
                origin: Some("claude-code".into()),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
    assert_eq!(report.already_stored, [path]);
    assert_eq!(home.texts("correct"), ["original from the archive"]);
    assert!(
        engine
            .reads
            .reader()
            .unwrap()
            .session(&obsolete)
            .unwrap()
            .is_none()
    );
}

#[cfg(feature = "faults")]
#[test]
fn a_claude_import_reopens_its_response_from_the_exact_committed_offset() {
    interrupted_claude("projects/work/import-response.jsonl", 0);
}

#[cfg(feature = "faults")]
#[test]
fn a_renamed_claude_import_reopens_after_the_last_committed_delivery() {
    interrupted_claude("interrupted-response.jsonl", 2);
}

#[cfg(feature = "faults")]
fn interrupted_claude(name: &str, deliveries: u32) {
    use polylogue_model::{BlobHash, MessageId, SessionId};
    use serde_json::json;

    let home = polylogue_testkit::ClaudeHome::new();
    let path = home.dir.path().join(name);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let fragment = |uuid, key, text| {
        format!(
            "{}\n",
            json!({"type":"assistant","uuid":uuid,"sessionId":"import-response","message":{
                "id":key,"role":"assistant","content":[{"type":"text","text":text}]
            }})
        )
    };
    let prefix = fragment("first", "split", "First café fragment.")
        + &fragment("other", "other", "Independent response.");
    let suffix = fragment("last", "split", "Final fragment.");
    let cursor = prefix.len() as u64;
    let original = prefix + &suffix;
    std::fs::write(&path, &original).unwrap();
    commit_import_prefix(&home, &path, "claude-code", &original, cursor, deliveries);
    let unchanged = MessageId::parse("claude-code:other").unwrap();
    let committed = home.read(|r| r.message_commit(&unchanged)).unwrap();

    let (mut engine, _lock) = engine(&home, cursor);
    let retry = engine
        .import_with_options(
            std::slice::from_ref(&path),
            &ImportOptions {
                origin: Some("claude-code".into()),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(
        retry.refused.is_empty() && retry.work.errors.is_empty(),
        "{retry:?}"
    );
    assert_eq!(retry.already_stored.as_slice(), std::slice::from_ref(&path));
    let read = if deliveries == 0 {
        suffix.len()
    } else {
        original.len()
    };
    assert_eq!(retry.work.bytes_read, read as u64);
    assert_eq!(retry.work.bytes_stored, 0);
    let reader = engine.reads.reader().unwrap();
    assert_eq!(reader.message_commit(&unchanged).unwrap(), Some(committed));
    let messages = reader
        .messages(
            &SessionId::parse("claude-code:import-response").unwrap(),
            false,
        )
        .unwrap();
    assert_eq!(
        messages.iter().map(|m| m.text()).collect::<Vec<_>>(),
        [
            "First café fragment.\n\nFinal fragment.",
            "Independent response."
        ]
    );
    let last = MessageId::parse("claude-code:last").unwrap();
    let resolved = reader
        .message_with_block_selection(&last)
        .unwrap()
        .unwrap()
        .0;
    assert_eq!(resolved.id.to_string(), "claude-code:first");
    let input = BlobHash::of(original.as_bytes()).to_string();
    let progress = reader.latest_chain(&input).unwrap().unwrap();
    assert_eq!(progress.state.parsed_to(), original.len() as u64);
    assert_eq!(
        reader
            .stored_range(&input, progress.chain, 0, progress.stored, &engine.blobs)
            .unwrap(),
        original.as_bytes()
    );
    assert_eq!(home.count("SELECT count(*) AS n FROM inputs.extent"), 1);
}

#[cfg(feature = "faults")]
fn codex_parts() -> (&'static str, String, String, String) {
    let thread = "019a0000-0000-7000-8000-000000000001";
    let name = format!("rollout-2026-03-01T10-00-00-{thread}.jsonl");
    let record = |kind, payload| {
        format!(
            "{}\n",
            serde_json::json!({"timestamp":"2026-03-01T10:00:01Z","type":kind,"payload":payload})
        )
    };
    let prefix = record(
        "session_meta",
        serde_json::json!({"id":thread,"timestamp":"2026-03-01T10:00:00Z","cwd":"/work/fixture"}),
    ) + &record(
        "turn_context",
        serde_json::json!({"turn_id":"turn-one","model":"checkpoint-model"}),
    ) + &record(
        "response_item",
        serde_json::json!({"type":"message","id":"before","role":"user","content":[{"type":"input_text","text":"original prompt"}]}),
    );
    let suffix = record(
        "response_item",
        serde_json::json!({"type":"message","id":"after","role":"assistant","content":[{"type":"output_text","text":"continued answer"}]}),
    );
    (thread, name, prefix, suffix)
}

#[cfg(feature = "faults")]
#[test]
fn a_codex_import_retry_reads_only_after_its_committed_checkpoint() {
    let home = polylogue_testkit::ClaudeHome::new();
    let (thread, name, prefix, suffix) = codex_parts();
    let cursor = prefix.len() as u64;
    let original = prefix + &suffix;
    let path = home.dir.path().join(name);
    std::fs::write(&path, &original).unwrap();
    let options = ImportOptions {
        origin: Some("codex".into()),
        ..Default::default()
    };
    commit_import_prefix(&home, &path, "codex", &original, cursor, 0);

    let (mut engine, _lock) = engine(&home, cursor);
    let retry = engine
        .import_with_options(std::slice::from_ref(&path), &options)
        .unwrap();
    assert!(
        retry.refused.is_empty() && retry.work.errors.is_empty(),
        "{retry:?}"
    );
    assert_eq!(retry.already_stored.as_slice(), std::slice::from_ref(&path));
    assert_eq!(retry.work.bytes_stored, 0);
    assert_eq!(retry.work.bytes_read, suffix.len() as u64);
    let reader = engine.reads.reader().unwrap();
    let session = polylogue_model::SessionId::parse(&format!("codex:{thread}")).unwrap();
    let messages = reader.messages(&session, false).unwrap();
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].blocks[0].text(), Some("original prompt"));
    assert_eq!(messages[1].blocks[0].text(), Some("continued answer"));
    assert_eq!(messages[1].model.as_deref(), Some("checkpoint-model"));
    let input = blake3::hash(original.as_bytes()).to_hex();
    let progress = reader.latest_chain(input.as_ref()).unwrap().unwrap();
    assert_eq!(progress.state.parsed_to(), original.len() as u64);
    assert_eq!(
        reader
            .stored_range(
                input.as_ref(),
                progress.chain,
                0,
                progress.stored,
                &engine.blobs
            )
            .unwrap(),
        original.as_bytes()
    );
    let expected = [serde_json::json!({"input": input.to_string()})];
    for table in ["inputs.revision", "inputs.extent"] {
        let rows = reader
            .query(&format!("SELECT input FROM {table} ORDER BY input"), &[])
            .unwrap();
        assert_eq!(rows, expected, "{table}");
    }
}

#[test]
fn pi_session_import_recognizes_a_native_header_and_preserves_bytes() {
    let w = polylogue_testkit::ClaudeHome::new();
    let path = w.dir.path().join("staged/run.jsonl");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let bytes = b"\xEF\xBB\xBF\n{\"type\":\"session\",\"version\":3,\"id\":\"run\",\"timestamp\":\"2026-11-01T00:00:00Z\",\"cwd\":\"/example\"}";
    std::fs::write(&path, bytes).unwrap();
    let (mut engine, _lock) = engine(&w, 64);
    let report = engine.import(std::slice::from_ref(&path)).unwrap();
    assert!(
        report.refused.is_empty() && report.work.errors.is_empty(),
        "{report:?}"
    );
    assert_eq!(report.imported, std::slice::from_ref(&path));
    let [member] = report.members.as_slice() else {
        panic!("one member: {report:?}")
    };
    assert_eq!(
        (member.origin.as_deref(), member.class.as_str()),
        (Some("pi"), "parsed")
    );
    assert_eq!(report.packages[0].assets, 0);
    let input = blake3::hash(bytes).to_hex();
    let reader = engine.reads.reader().unwrap();
    let progress = reader.latest_chain(input.as_ref()).unwrap().unwrap();
    assert_eq!(
        reader
            .stored_range(
                input.as_ref(),
                progress.chain,
                0,
                progress.stored,
                &engine.blobs
            )
            .unwrap(),
        bytes
    );
    let id = polylogue_model::SessionId::parse("pi:run").unwrap();
    assert_eq!(reader.session(&id).unwrap().unwrap().cwd, ["/example"]);
    drop(reader);
    assert_eq!(
        w.count("SELECT COUNT(*) AS n FROM inputs.input WHERE origin = 'pi'"),
        1
    );
    // Named explicitly, the same bytes are already stored.
    let again = engine
        .import_with_options(
            std::slice::from_ref(&path),
            &ImportOptions {
                origin: Some("pi".into()),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(again.refused.is_empty(), "{again:?}");
    assert_eq!(again.already_stored, [path]);
}

#[test]
fn pi_catch_up_parses_already_stored_bytes_without_the_original_path() {
    let home = polylogue_testkit::ClaudeHome::new();
    let path = home.dir.path().join("absent.jsonl");
    let bytes = br#"{"type":"session","version":3,"id":"pending","timestamp":"2026-11-01T00:00:00Z","cwd":"/example"}"#;
    let input = blake3::hash(bytes).to_hex();
    let id = polylogue_model::SessionId::parse("pi:pending").unwrap();
    {
        let (mut engine, _lock) = engine(&home, 1024);
        let origin = polylogue_sources::origin::by_name("pi").unwrap();
        let captured = engine.archive.prepare_bytes(bytes.as_slice()).unwrap();
        let mut report = ImportReport::default();
        assert!(
            engine
                .import_pending(&path, origin, captured, &mut report)
                .unwrap()
                .is_some()
        );
        let reader = engine.reads.reader().unwrap();
        let stored = reader.latest_chain(input.as_ref()).unwrap().unwrap();
        assert_eq!(stored.state, polylogue_model::chain::ChainState::Unparsed);
        assert_eq!(stored.stored, bytes.len() as u64);
        assert!(reader.session(&id).unwrap().is_none());
    }
    let (mut engine, _lock) = engine(&home, 1024);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(pass.bytes_stored, 0);
    assert!(!path.exists());
    let reader = engine.reads.reader().unwrap();
    assert_eq!(reader.session(&id).unwrap().unwrap().cwd, ["/example"]);
    let stored = reader.latest_chain(input.as_ref()).unwrap().unwrap();
    assert_eq!(stored.state.parsed_to(), bytes.len() as u64);
}

#[test]
fn dry_run_classifies_members_and_stores_nothing() {
    let w = polylogue_testkit::ClaudeHome::new();
    let path = w
        .dir
        .path()
        .join("staged/.pi/agent/sessions/2026/11/run.jsonl");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, br#"{"type":"session","version":3,"id":"run","timestamp":"2026-11-01T00:00:00Z","cwd":"/example"}"#).unwrap();
    let unknown = w.dir.path().join("staged/notes.txt");
    std::fs::write(&unknown, b"plain text").unwrap();
    let (mut engine, _lock) = engine(&w, 64);
    let report = engine
        .import_with_options(
            &[path.clone(), unknown.clone()],
            &ImportOptions {
                dry_run: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(report.dry_run);
    let classes: Vec<_> = report
        .members
        .iter()
        .map(|member| (member.path.clone(), member.class.as_str()))
        .collect();
    assert_eq!(
        classes,
        [(path.clone(), "parsed"), (unknown.clone(), "refused")]
    );
    assert_eq!(report.refused.len(), 1);
    assert_eq!(report.refused[0].path, unknown);
    assert_eq!(report.imported, [path]);
    assert!(report.already_stored.is_empty());
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.input"), 0);
}

#[test]
fn a_source_changed_during_capture_is_refused_before_registration() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("source");
    std::fs::write(&path, "before").unwrap();
    let file = std::fs::File::open(&path).unwrap();
    let before = FileFacts::of(&file.metadata().unwrap());
    std::fs::write(&path, "after, with another length").unwrap();
    assert!(unchanged(&file, before, before.size).is_err());
    assert!(unchanged(&file, FileFacts::of(&file.metadata().unwrap()), 1).is_err());
}

#[test]
fn capture_failure_leaves_no_catalog_input() {
    struct Failed;
    impl std::io::Read for Failed {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("synthetic interrupted import"))
        }
    }
    let w = polylogue_testkit::ClaudeHome::new();
    let (engine, _lock) = engine(&w, 64);
    assert!(engine.archive.prepare_bytes(Failed).is_err());
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.input"), 0);
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.revision"), 0);
}

pub(crate) fn engine(
    w: &polylogue_testkit::ClaudeHome,
    chunk: u64,
) -> (Engine, polylogue_store::ArchiveLock) {
    engine_with_workers(w, chunk, 3)
}

pub(crate) fn engine_with_workers(
    w: &polylogue_testkit::ClaudeHome,
    chunk: u64,
    workers: usize,
) -> (Engine, polylogue_store::ArchiveLock) {
    let (archive, lock) = Archive::open_or_create(&w.root).unwrap();
    let config = Config {
        clock: polylogue_model::WallClock::fixed("2026-10-07T10:00:00Z".parse().unwrap()),
        roots: crate::Roots::new(w.home.clone()),
        workers,
        reader_memory_bytes: 128 << 20,
        bytes_in_flight: 1 << 20,
        machine: "test-machine".into(),
        host: "test".into(),
        chunk,
        // An import here answers once what it started is parsed, however
        // slow the machine: these tests assert parse outcomes, not the
        // reply deadline (`passes::import_reply` tests that).
        live_every: std::time::Duration::from_secs(3600),
        capture_stall_after: crate::STALLED_AFTER,
        replace_above: 1 << 30,
        captures: true,
    };
    let engine = Engine::new(config, archive).unwrap();
    (engine, lock)
}

#[test]
fn line_import_keeps_a_partial_tail_without_duplicate_parts_on_retry() {
    use polylogue_testkit::{ClaudeHome, claude_user};
    let w = ClaudeHome::new();
    let path = w.dir.path().join("s1.jsonl");
    let original = claude_user("u1", "s1", &"x".repeat(2048)) + "{\"type\":\"user\",\"partial\":";
    std::fs::write(&path, &original).unwrap();
    let (mut engine, _lock) = engine(&w, 64);
    for attempt in 0..2 {
        let report = engine
            .import_with_options(
                std::slice::from_ref(&path),
                &ImportOptions {
                    origin: Some("claude-code".into()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(report.refused.is_empty(), "{report:?}");
        assert!(report.work.errors.is_empty(), "{report:?}");
        assert_eq!(w.texts("s1"), ["x".repeat(2048)]);
        if attempt == 1 {
            assert_eq!(report.work.bytes_read, 0);
        }
        assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.extent"), 1);
        assert_eq!(
            w.count("SELECT SUM(length) AS n FROM inputs.extent"),
            original.len() as i64
        );
    }
}

#[test]
fn duplicate_container_members_share_one_blob_and_the_container_is_not_stored() {
    use std::io::Write;
    let w = polylogue_testkit::ClaudeHome::new();
    let path = w.dir.path().join("export.zip");
    let mut zip = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
    let bytes = vec![0x55; 256 * 1024];
    for name in ["one.bin", "two.bin"] {
        zip.start_file(name, zip::write::SimpleFileOptions::default())
            .unwrap();
        zip.write_all(&bytes).unwrap();
    }
    zip.start_file(
        "conversations.json",
        zip::write::SimpleFileOptions::default(),
    )
    .unwrap();
    zip.write_all(br#"[{"conversation_id":"empty","mapping":{},"current_node":null}]"#)
        .unwrap();
    zip.finish().unwrap();
    let (mut engine, _lock) = engine(&w, 1024);
    let report = engine.import(std::slice::from_ref(&path)).unwrap();
    assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
    assert_eq!(
        report.imported,
        [
            PathBuf::from(format!("{}!/one.bin", path.display())),
            PathBuf::from(format!("{}!/conversations.json", path.display()))
        ]
    );
    assert_eq!(
        report.already_stored,
        [PathBuf::from(format!("{}!/two.bin", path.display()))]
    );
    let id = blake3::hash(&bytes).to_hex().to_string();
    assert_eq!(
        engine
            .reads
            .reader()
            .unwrap()
            .latest_chain(&id)
            .unwrap()
            .unwrap()
            .stored,
        bytes.len() as u64
    );
    // The two equal members share one input and blob; the ZIP is recorded.
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.input"), 2);
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.blob"), 2);
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.extent"), 2);
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.container"), 1);
    assert_eq!(
        w.count("SELECT COUNT(*) AS n FROM inputs.container_member"),
        3
    );
}

#[test]
fn import_reads_bounded_frames_and_keeps_only_a_recognition_prefix() {
    struct Generated {
        left: u64,
        max_request: usize,
    }
    impl std::io::Read for Generated {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            self.max_request = self.max_request.max(out.len());
            let n = out.len().min(self.left as usize);
            out[..n].fill(b'x');
            self.left -= n as u64;
            Ok(n)
        }
    }
    let w = polylogue_testkit::ClaudeHome::new();
    let (engine, _lock) = engine(&w, 1024);
    let size = 3 * hashed_blobs::DEFAULT_FRAME as u64;
    let mut generated = Generated {
        left: size,
        max_request: 0,
    };
    let captured = engine.archive.prepare_bytes(&mut generated).unwrap();
    assert_eq!(captured.len(), size);
    assert_eq!(generated.left, 0);
    assert!(generated.max_request <= hashed_blobs::DEFAULT_FRAME);
}

#[test]
fn restart_parses_a_registered_import_again_after_the_original_is_deleted() {
    use polylogue_testkit::{ClaudeHome, claude_user};
    let w = ClaudeHome::new();
    let path = w.dir.path().join("s1.jsonl");
    let original = claude_user("u1", "s1", "stored, source gone");
    std::fs::write(&path, &original).unwrap();
    {
        let (mut engine, _lock) = engine(&w, 64);
        let captured = engine
            .archive
            .prepare_bytes(std::fs::File::open(&path).unwrap())
            .unwrap();
        let origin = polylogue_sources::origin::by_name("claude-code").unwrap();
        engine
            .import_pending(&path, origin, captured, &mut ImportReport::default())
            .unwrap();
    }
    std::fs::remove_file(&path).unwrap();
    let (mut engine, _lock) = engine(&w, 64);
    let report = engine.run_until_idle().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(w.texts("s1"), ["stored, source gone"]);
    assert_eq!(w.count(SHOWN_FROM_COPY), 1);
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.extent"), 1);
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.blob"), 1);
}

/// An import above 64 KiB is stored in chunks under the hash of its whole
/// bytes (docs/archive.md). The same export again is the same input, also
/// when the archive holds it in one blob from before, and an export that
/// grew shares the chunks it has in common with the earlier one. Every one
/// reads back byte for byte.
#[test]
fn a_large_import_is_cut_recognized_again_and_read_back() {
    use polylogue_testkit::{ClaudeHome, claude_user};
    let lines = |range: std::ops::Range<u32>| -> String {
        range
            .map(|n| {
                let text = blake3::hash(&n.to_le_bytes()).to_hex().repeat(8);
                claude_user(&format!("u{n}"), "s1", &text)
            })
            .collect()
    };
    let export = lines(0..1_500);
    let grown = export.clone() + &lines(1_500..1_600);
    let id = |bytes: &str| polylogue_model::BlobHash::of(bytes.as_bytes()).to_string();
    let origin = polylogue_sources::origin::by_name("claude-code").unwrap();
    for whole_before in [false, true] {
        let w = ClaudeHome::new();
        let path = w.dir.path().join("s1.jsonl");
        let (mut engine, _lock) = engine(&w, 64);
        let import = |engine: &mut Engine, bytes: &str| {
            let captured = engine.archive.prepare_bytes(bytes.as_bytes()).unwrap();
            let mut report = ImportReport::default();
            engine
                .import_captured(&path, origin, captured, &mut report)
                .unwrap();
            assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
            report
        };
        if whole_before {
            let captured = engine.archive.prepare_bytes(export.as_bytes()).unwrap();
            let mut step = engine
                .file_import()
                .import_step(&path, origin, None, captured.clone())
                .unwrap();
            step.op = Op::Replace {
                over: None,
                first: true,
                body: captured.into(),
            };
            engine
                .import_one(&path, step, &mut ImportReport::default())
                .unwrap();
        } else {
            assert_eq!(import(&mut engine, &export).imported.len(), 1);
        }
        let extents = |bytes: &str| {
            w.count(&format!(
                "SELECT count(*) AS n FROM inputs.extent WHERE input = '{}'",
                id(bytes)
            ))
        };
        assert_eq!(extents(&export) == 1, whole_before);

        let again = import(&mut engine, &export);
        assert_eq!(again.already_stored.len(), 1);
        assert!(again.imported.is_empty());
        assert_eq!(extents(&export) == 1, whole_before);

        assert_eq!(import(&mut engine, &grown).imported.len(), 1);
        assert!(extents(&grown) > 1);
        let shared = w.count(&format!(
            "SELECT count(*) AS n FROM inputs.extent a JOIN inputs.extent b ON b.blob = a.blob
             WHERE a.input = '{}' AND b.input = '{}'",
            id(&export),
            id(&grown)
        ));
        assert_eq!(shared > 0, !whole_before);

        assert_eq!(w.texts("s1").len(), 1_600);
        let reader = engine.reads.reader().unwrap();
        for bytes in [&export, &grown] {
            let stored = reader.latest_stored_chain(&id(bytes)).unwrap().unwrap();
            let read = reader
                .stored_range(&id(bytes), stored.chain, 0, stored.length, &engine.blobs)
                .unwrap();
            assert!(read == bytes.as_bytes());
        }
    }
}

/// Messages whose shown reading is an imported copy of a tool's file.
const SHOWN_FROM_COPY: &str = "SELECT count(*) AS n FROM message m JOIN message_parse s
    ON s.pk=m.statement_pk
    WHERE s.route = 'copy'";

#[test]
fn an_import_parsed_again_keeps_the_captured_winner() {
    use polylogue_testkit::{ClaudeHome, claude_user};
    let w = ClaudeHome::new();
    w.append("s1.jsonl", &claude_user("u1", "s1", "native winner"));
    let path = w.dir.path().join("s1.jsonl");
    let original = claude_user("u1", "s1", "imported fallback");
    std::fs::write(&path, &original).unwrap();
    {
        let (mut engine, _lock) = engine(&w, 64);
        engine.run_until_idle().unwrap();
        let captured = engine
            .archive
            .prepare_bytes(std::fs::File::open(&path).unwrap())
            .unwrap();
        let origin = polylogue_sources::origin::by_name("claude-code").unwrap();
        engine
            .import_pending(&path, origin, captured, &mut ImportReport::default())
            .unwrap();
    }
    std::fs::remove_file(&path).unwrap();
    let (mut engine, _lock) = engine(&w, 64);
    let report = engine.run_until_idle().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(w.texts("s1"), ["native winner"]);
    assert_eq!(w.count(SHOWN_FROM_COPY), 0);
}

mod documents;

#[test]
fn batched_and_reversed_import_groups_select_the_same_overlapping_message() {
    use polylogue_testkit::{ClaudeHome, claude_user};

    let batched = ClaudeHome::new();
    let serial = ClaudeHome::new();
    let origin = polylogue_sources::origin::by_name("claude-code").unwrap();
    let inputs = [
        (
            "first.jsonl",
            claude_user("shared", "session", "first parse"),
        ),
        (
            "second.jsonl",
            claude_user("shared", "session", "different reading")
                + &claude_user("next", "session", "another message"),
        ),
    ];
    let group = |engine: &Engine| {
        inputs
            .iter()
            .enumerate()
            .map(|(run, (path, text))| {
                let captured = engine.archive.prepare_bytes(text.as_bytes()).unwrap();
                let path = PathBuf::from(path);
                let step = engine
                    .file_import()
                    .import_step(&path, origin, None, captured)
                    .unwrap();
                let file = ImportedFile {
                    run,
                    classification: run,
                    path,
                    origin,
                    member: None,
                };
                (file, step)
            })
            .collect::<Vec<_>>()
    };
    let classified = || ImportReport {
        members: inputs
            .iter()
            .map(|(path, _)| ImportClassification {
                path: path.into(),
                container_member: None,
                origin: Some(origin.name.into()),
                class: "parsed".into(),
                reason: None,
                accepted: None,
            })
            .collect(),
        ..ImportReport::default()
    };
    let (mut reference, _lock) = engine(&serial, 64);
    let mut report = classified();
    for item in group(&reference) {
        reference
            .file_import()
            .store_import_groups(vec![item], &mut report)
            .unwrap();
    }
    reference.finish_catch_up(&mut report.work).unwrap();
    assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
    let expected = serial.texts("session");
    assert_eq!(expected.len(), 2);

    for repeat in [false, true] {
        let (mut receiver, _lock) = engine(&batched, 64);
        let mut items = group(&receiver);
        if repeat {
            items.reverse();
        }
        let mut report = classified();
        receiver
            .file_import()
            .store_import_groups(items, &mut report)
            .unwrap();
        receiver.finish_catch_up(&mut report.work).unwrap();
        assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
        assert_eq!(batched.texts("session"), expected);
        assert_eq!(
            batched.count("SELECT COUNT(*) AS n FROM inputs.revision"),
            2
        );
        assert_eq!(report.work.bytes_stored == 0, repeat);
    }
}

mod browser_files;
mod browser_receipt;
mod rebuilt;

mod assets;
mod derivation;
mod empty_assets;
mod golden;
mod harness_streams;
mod stored_bytes;

mod container_members;

mod strict;

#[cfg(feature = "faults")]
#[test]
fn repeated_explicit_import_keeps_a_failed_chain_until_its_parser_version_changes() {
    use polylogue_store::fault::{self, Action};
    use polylogue_testkit::{ClaudeHome, claude_user};
    let home = ClaudeHome::new();
    let path = home.dir.path().join("stopped-import.jsonl");
    let content = claude_user("one", "stopped-import", "kept original");
    std::fs::write(&path, &content).unwrap();
    let (mut engine, lock) = engine(&home, 4096);
    let options = ImportOptions {
        origin: Some("claude-code".into()),
        ..Default::default()
    };
    fault::arm("parse", "stopped-import", Action::Panic, 0, u32::MAX);
    let failed = engine
        .import_with_options(std::slice::from_ref(&path), &options)
        .unwrap();
    fault::clear();
    assert!(!failed.work.errors.is_empty(), "{failed:?}");
    let config = engine.config.clone();
    let archive = engine.archive.clone();
    drop(engine);
    let mut engine = Engine::new(config, archive).unwrap();
    let repeat = engine
        .import_with_options(std::slice::from_ref(&path), &options)
        .unwrap();
    assert!(repeat.work.errors.is_empty(), "{repeat:?}");
    assert_eq!(repeat.work.bytes_read, 0, "{repeat:?}");
    let Readable::Incomplete { pending, failed } = &repeat.readable else {
        panic!("the failed checkpoint was reported as readable: {repeat:?}");
    };
    assert!(pending.is_empty(), "{repeat:?}");
    assert_eq!(failed.len(), 1, "{repeat:?}");
    assert_eq!(failed[0].subject, path.display().to_string());
    assert_eq!(
        home.count("SELECT count(*) AS n FROM parse_state WHERE state='failed'"),
        1
    );
    polylogue_store::fixture::older_parse(&engine.archive, "claude-code").unwrap();
    let retried = engine
        .import_with_options(std::slice::from_ref(&path), &options)
        .unwrap();
    assert!(retried.work.errors.is_empty(), "{retried:?}");
    assert_eq!(retried.work.bytes_read, content.len() as u64, "{retried:?}");
    assert_eq!(retried.work.bytes_stored, 0, "{retried:?}");
    assert_eq!(
        home.count("SELECT count(*) AS n FROM parse_state WHERE state='parsed'"),
        1
    );
    assert_eq!(home.count("SELECT count(*) AS n FROM inputs.revision"), 1);
    drop(engine);
    drop(lock);
}

mod hook_batches;
