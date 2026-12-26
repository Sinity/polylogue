use crate::{Archive, Change, ReadPool, Writer};
use polylogue_model::chain::{ChainState, Outcomes, ParserState};
use polylogue_model::{ChainFailure, ChainFailureKind};

/// What a test holds open: the archive's directory and lock, its writer,
/// the chain `bytes` were stored as, and a step over them not yet sent.
type Stored = (
    tempfile::TempDir,
    crate::ArchiveLock,
    Archive,
    Writer,
    i64,
    crate::Batch,
);

fn stored(bytes: &[u8]) -> Stored {
    let dir = tempfile::tempdir().unwrap();
    let (archive, lock) = Archive::open_or_create(&dir.path().join("archive")).unwrap();
    let writer = Writer::start(&archive).unwrap();
    let length = bytes.len() as u64;
    let mut batch = crate::fixture::writer::step(
        "state-input",
        "claude-code",
        "/synthetic/state.jsonl",
        Default::default(),
        0,
        length - 1, // step includes the trailing byte after its records
    );
    let mut raw = batch.clone();
    raw.parse.clear();
    let chain = writer
        .store_bytes(archive.prepare_bytes(bytes).unwrap(), raw)
        .unwrap()
        .chain;
    batch.change = Change::Reparse { chain };
    batch.observation = None;
    (dir, lock, archive, writer, chain, batch)
}

fn state(archive: &Archive, chain: i64) -> ChainState {
    ReadPool::open(archive)
        .unwrap()
        .reader()
        .unwrap()
        .chain_state("state-input", chain)
        .unwrap()
}

#[test]
fn each_state_the_writer_stores_reads_back_as_the_same_value() {
    let (_dir, _lock, archive, writer, chain, mut batch) = stored(b"one\ntwo\nthr");
    assert_eq!(state(&archive, chain), ChainState::Unparsed);
    // Two records parsed, and a third still being written past them.
    batch.parse[0].parsed_upto = 8;
    batch.parse[0].counts = polylogue_model::RecordCounts {
        records: 2,
        used: [("line".to_owned(), 2)].into(),
        ..Default::default()
    };
    batch.parse[0].resume = Some(ParserState(Some(serde_json::json!({"open": "response"}))));
    writer.send(batch.clone()).unwrap();
    let report = writer.flush().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    let stored = ReadPool::open(&archive)
        .unwrap()
        .reader()
        .unwrap()
        .latest_chain("state-input")
        .unwrap()
        .unwrap()
        .stored;
    assert_eq!(
        state(&archive, chain),
        ChainState::Parsed {
            version: "synthetic=1".into(),
            parsed_to: 8,
            seen_to: stored,
            resume: Some(ParserState(Some(serde_json::json!({"open": "response"})))),
            counts: Outcomes {
                used: 2,
                skipped: 0,
                unreadable: 0,
            },
        }
    );
    // The parser fails at the third record: the two before it stay.
    let mut failed = crate::ParsePart::failed(
        8..8,
        ChainFailure {
            kind: ChainFailureKind::Malformed,
            detail: "line 3 is not JSON".into(),
        },
    );
    failed.parse_version = "synthetic=1".into();
    batch.parse = vec![failed];
    writer.send(batch).unwrap();
    let report = writer.flush().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    assert_eq!(
        state(&archive, chain),
        ChainState::Failed {
            version: "synthetic=1".into(),
            parsed_to: 8,
            seen_to: stored,
            failure: ChainFailure {
                kind: ChainFailureKind::Malformed,
                detail: "line 3 is not JSON".into(),
            },
            counts: Outcomes {
                used: 2,
                skipped: 0,
                unreadable: 0,
            },
        }
    );
}

#[test]
fn a_failed_chain_cannot_carry_a_checkpoint() {
    let (_dir, _lock, archive, writer, chain, mut batch) = stored(b"failed\n");
    let mut failed = crate::ParsePart::failed(0..0, ChainFailure::malformed("invalid record"));
    failed.parse_version = "synthetic=1".into();
    batch.parse = vec![failed];
    writer.send(batch).unwrap();
    assert!(writer.flush().unwrap().errors.is_empty());

    assert!(matches!(state(&archive, chain), ChainState::Failed { .. }));
    let index = crate::archive::open_write(&archive.index_db(), 1).unwrap();
    let refused = index
        .execute("UPDATE parse_state SET resumes = 1", [])
        .unwrap_err()
        .to_string();
    assert!(refused.contains("CHECK constraint failed"), "{refused}");
}

#[test]
fn a_part_that_does_not_start_where_the_parse_ends_is_refused_and_leaves_the_chain_due() {
    let (_dir, _lock, archive, writer, chain, mut batch) = stored(b"one\ntwo\n");
    batch.parse[0].parsed_upto = 4;
    batch.parse[0].at_end = false;
    batch.parse[0].counts = polylogue_model::RecordCounts {
        records: 1,
        used: [("line".to_owned(), 1)].into(),
        ..Default::default()
    };
    batch.parse[0].resume = Some(ParserState(None));
    writer.send(batch.clone()).unwrap();
    assert!(writer.flush().unwrap().errors.is_empty());
    let before = state(&archive, chain);
    assert_eq!(before.parsed_to(), 4);
    // Planned from an earlier state: it starts at byte 2, not 4.
    let mut stale = batch.clone();
    stale.parse[0].start = 2;
    stale.parse[0].reset = false;
    stale.parse[0].parsed_upto = 8;
    stale.parse[0].at_end = true;
    writer.send(stale).unwrap();
    let report = writer.flush().unwrap();
    let [failure] = &report.errors[..] else {
        panic!("one refusal: {report:?}");
    };
    assert_eq!(failure.cause, polylogue_model::Cause::Transient);
    assert_eq!(state(&archive, chain), before);
    // The chain stays pending from its stored state.
    let facts = polylogue_model::chain::ChainFacts {
        not_expanded: None,
        stored: 8,
        parser: Some("synthetic=1".into()),
        finished: false,
    };
    assert_eq!(
        polylogue_model::chain::parse_need(&before, &facts),
        polylogue_model::chain::ParseNeed::Extend { from: 4 }
    );
    assert_eq!(
        failure.message,
        format!(
            "the part of state-input chain {chain} starts at byte 2 under synthetic=1, where its stored parse ends at 4 under synthetic=1"
        )
    );
}

#[test]
fn an_imported_last_record_is_due_in_both_the_chain_counts_and_the_planner() {
    use crate::fixture::writer::{SourceStep, WriterArchive, seen, step};
    let fixture = WriterArchive::new();
    let bytes = b"one\ntwo";
    let input = polylogue_model::BlobHash::of(bytes).to_string();
    let mut observation = seen("m", "/synthetic/import.jsonl", 1);
    observation.import = Some(crate::ImportMember {
        not_expanded: None,
        version: 1,
        import_id: "import".into(),
        member: "import.jsonl".into(),
        format: Some("claude-code".into()),
        authorship: None,
    });
    let stored = fixture.store_step(SourceStep {
        input: &input,
        format: "claude-code",
        change: Change::First,
        observation: Some(observation),
        bytes,
        length: 7,
    });
    let mut batch = step(
        &input,
        "claude-code",
        "/synthetic/import.jsonl",
        Default::default(),
        0,
        6,
    );
    batch.change = Change::Reparse {
        chain: stored.chain,
    };
    batch.observation = None;
    batch.parse[0].parsed_upto = 4;
    batch.parse[0].resume = Some(ParserState(None));
    fixture.writer.send(batch).unwrap();
    assert!(fixture.writer.flush_rows().unwrap().errors.is_empty());
    let reads = fixture.reads().unwrap();
    let reader = reads.reader().unwrap();
    let counts = reader
        .file_counts(&[crate::ParserContract::Expected {
            origin: "claude-code".into(),
            version: "synthetic=1".into(),
        }])
        .unwrap();
    assert_eq!(
        counts.counts,
        [crate::read::FileCount {
            origin: "claude-code".into(),
            state: crate::read::FileState::NewLines,
            count: 1,
            bytes: 3,
        }]
    );
    let pending = reader
        .pending_chains_for(&[&input], &[("claude-code".into(), "synthetic=1".into())])
        .unwrap();
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].parse_from, 4);
    assert!(pending[0].imported);
}

#[test]
fn replacing_a_parse_preserves_a_byte_checkpoint_without_carried_data() {
    let (_dir, _lock, archive, writer, chain, mut batch) = stored(b"one\n");
    batch.parse[0].resume = Some(ParserState(None));
    let mut replacement = crate::writer::Replacement::new().unwrap();
    replacement.push(batch.parse.remove(0)).unwrap();
    writer
        .replace_chain(batch.input, chain, batch.length, replacement)
        .unwrap();
    let facts = polylogue_model::chain::ChainFacts {
        not_expanded: None,
        stored: 8,
        parser: Some("synthetic=1".into()),
        finished: false,
    };
    assert_eq!(
        polylogue_model::chain::parse_need(&state(&archive, chain), &facts),
        polylogue_model::chain::ParseNeed::Extend { from: 4 }
    );
}
