use super::*;
use crate::fixture::writer::{SourceStep, WriterArchive, prose, seen, step};

/// Stores `length` new bytes of `input` (origin `synthetic`) after its
/// stored ones, without parsing them; the chain they are stored in.
fn stored_bytes(stored: &WriterArchive, input: &str, from: u64, length: u64) -> i64 {
    stored
        .store_step(SourceStep {
            input,
            format: "synthetic",
            change: if from == 0 {
                crate::Change::First
            } else {
                crate::Change::Appended { from }
            },
            observation: Some(seen("m", &format!("/p/{input}"), 1)),
            bytes: &vec![b'r'; usize::try_from(length).unwrap()],
            length: from + length,
        })
        .chain
}

fn append_unparsed(stored: &WriterArchive, input: &str, path: &str) -> crate::staging::StoredInput {
    let from = stored.head(input).unwrap().length;
    stored.store_step(SourceStep {
        input,
        format: "claude-code",
        change: crate::Change::Appended { from },
        observation: Some(seen("m", path, 1)),
        bytes: b"r\n",
        length: from + 2,
    })
}

/// Sends the parser's step `part` (at parser version v1) over the stored
/// `length` bytes of `input`'s chain `chain`, and waits for it.
fn parsed(
    stored: &WriterArchive,
    input: &str,
    chain: i64,
    length: u64,
    mut part: crate::writer::ParsePart,
) {
    let mut batch = step(
        input,
        "synthetic",
        &format!("/p/{input}"),
        Default::default(),
        0,
        length - 1,
    );
    batch.change = crate::Change::Reparse { chain };
    batch.observation = None;
    part.parse_version = "v1".into();
    batch.parse = vec![part];
    stored.writer.send(batch).unwrap();
    assert!(stored.writer.flush().unwrap().errors.is_empty());
}

/// A parse of the first `upto` of `length` stored bytes that read to their
/// end: the rest is a record still being written.
fn parsed_to(upto: u64) -> crate::writer::ParsePart {
    crate::writer::ParsePart::new(Default::default(), Default::default(), 0..upto, true)
}

fn expected(origin: &str, version: &str) -> ParserContract {
    ParserContract::Expected {
        origin: origin.into(),
        version: version.into(),
    }
}

/// Each origin's files by state, for counts above zero.
fn files(reader: &Reader<'_>, contracts: &[ParserContract]) -> BTreeMap<(String, FileState), u64> {
    let counts = reader.file_counts(contracts).unwrap();
    assert!(!counts.counting);
    counts
        .counts
        .into_iter()
        .filter(|count| count.count > 0)
        .map(|count| ((count.origin, count.state), count.count))
        .collect()
}

fn one(origin: &str, state: FileState) -> BTreeMap<(String, FileState), u64> {
    BTreeMap::from([((origin.to_owned(), state), 1)])
}

/// The file kinds of a reply's missing items.
fn file_items(missing: &[Missing]) -> Vec<Missing> {
    missing
        .iter()
        .filter(|item| item.origin.is_some())
        .cloned()
        .collect()
}

#[test]
fn derived_writes_count_checkpoints_across_counter_domains() {
    let mut stored = WriterArchive::new();
    stored.write("current", prose("current", 1, 1, "stored source text"));
    let contracts = [expected("claude-code", "synthetic=1")];
    let pool = ReadPool::open(&stored.archive).unwrap();
    let pinned = pool.reader().unwrap();
    let before = pinned.read_position().unwrap();
    assert!(
        before.index > before.inputs,
        "derivation advances only the index domain"
    );
    let measured = pinned.missing(&contracts, None).unwrap();
    assert!(measured.is_empty(), "{measured:?}");

    // Real new source bytes have no new parsed checkpoint. The old reader still
    // sees its own snapshot as complete; a fresh reader must see the lag.
    let appended = append_unparsed(&stored, "input-current", "/p/current");
    assert!(pinned.missing(&contracts, None).unwrap().is_empty());
    drop(pinned);
    let fresh = pool.reader().unwrap();
    assert_eq!(
        file_items(&fresh.missing(&contracts, None).unwrap()),
        [Missing::files(
            MissingKind::NewLinesNotRead,
            "claude-code",
            1
        )]
    );

    // Replacing the parse writes no source bytes and still changes the count.
    let capture = fresh.read_position().unwrap().inputs;
    drop(fresh);
    let mut replacement = step(
        "input-current",
        "claude-code",
        "/p/current",
        Default::default(),
        0,
        appended.length - 1,
    );
    replacement.change = crate::Change::Reparse {
        chain: appended.chain,
    };
    replacement.observation = None;
    stored.writer.send(replacement).unwrap();
    assert!(stored.writer.flush().unwrap().errors.is_empty());
    let fresh = pool.reader().unwrap();
    assert_eq!(fresh.read_position().unwrap().inputs, capture);
    assert!(file_items(&fresh.missing(&contracts, None).unwrap()).is_empty());
}

#[test]
fn waiting_length_and_explicit_kept_contracts_have_distinct_meanings() {
    // The parser read 4 of 10 stored bytes to their end: 6 are a record
    // still being written.
    let fixture = WriterArchive::new();
    let chain = stored_bytes(&fixture, "waiting", 0, 10);
    parsed(&fixture, "waiting", chain, 10, parsed_to(4));
    let pool = fixture.reads().unwrap();
    let v1 = [expected("synthetic", "v1")];
    let reader = pool.reader().unwrap();
    assert!(file_items(&reader.missing(&v1, None).unwrap()).is_empty());
    assert_eq!(files(&reader, &v1), one("synthetic", FileState::Growing));
    // An origin this version does not know is a status count, never missing work.
    assert!(file_items(&reader.missing(&[], None).unwrap()).is_empty());
    assert_eq!(
        files(&reader, &[]),
        one("synthetic", FileState::UnknownOrigin)
    );
    let kept = [ParserContract::Kept {
        origin: "synthetic".into(),
    }];
    assert!(file_items(&reader.missing(&kept, None).unwrap()).is_empty());
    assert_eq!(files(&reader, &kept), one("synthetic", FileState::Side));
    drop(reader);
    // An eleventh byte the parser has not seen.
    stored_bytes(&fixture, "waiting", 10, 1);
    assert_eq!(
        file_items(&pool.reader().unwrap().missing(&v1, None).unwrap()),
        [Missing::files(MissingKind::NewLinesNotRead, "synthetic", 1)]
    );
    // A failure at the stored length waits for new bytes or a new parser:
    // waiting does not end it, so the index is up to date beside it, and
    // the failure is counted by origin for status.
    parsed(
        &fixture,
        "waiting",
        chain,
        11,
        crate::writer::ParsePart::failed(
            4..11,
            polylogue_model::ChainFailure::refused("not a synthetic file"),
        ),
    );
    let reader = pool.reader().unwrap();
    assert!(file_items(&reader.missing(&v1, None).unwrap()).is_empty());
    assert_eq!(files(&reader, &v1), one("synthetic", FileState::Refused));
    drop(reader);
    parsed(
        &fixture,
        "waiting",
        chain,
        11,
        crate::writer::ParsePart::failed(
            4..11,
            polylogue_model::ChainFailure::malformed("not a synthetic record"),
        ),
    );
    let reader = pool.reader().unwrap();
    assert!(file_items(&reader.missing(&v1, None).unwrap()).is_empty());
    assert_eq!(files(&reader, &v1), one("synthetic", FileState::Failed));
}

/// docs/operations.md, Status: a failed and a refused parse are named with
/// their counts and origins, never as parsing behind.
#[test]
fn status_names_failed_and_refused_parses_and_not_lag() {
    let fixture = WriterArchive::new();
    for (input, length, failure) in [
        (
            "broken",
            10,
            polylogue_model::ChainFailure::malformed("not a record"),
        ),
        (
            "foreign",
            7,
            polylogue_model::ChainFailure::refused("no parser reads this path"),
        ),
    ] {
        let chain = stored_bytes(&fixture, input, 0, length);
        parsed(
            &fixture,
            input,
            chain,
            length,
            crate::writer::ParsePart::failed(0..length, failure),
        );
    }
    let contracts = [expected("synthetic", "v1")];
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    assert!(file_items(&reader.missing(&contracts, None).unwrap()).is_empty());
    assert_eq!(
        files(&reader, &contracts),
        BTreeMap::from([
            (("synthetic".to_owned(), FileState::Refused), 1),
            (("synthetic".to_owned(), FileState::Failed), 1),
        ])
    );
}

#[test]
fn bytes_only_declaration_needs_no_parser_or_parsed_coverage() {
    let stored = WriterArchive::new();
    let contracts = [ParserContract::RawOnly {
        origin: "unparsed-provider".into(),
    }];
    let pool = ReadPool::open(&stored.archive).unwrap();
    assert!(files(&pool.reader().unwrap(), &contracts).is_empty());
    import(&stored, b"raw provider bytes", "unparsed-provider");
    // Bytes kept with no parser are counted and leave the index complete.
    let reader = pool.reader().unwrap();
    assert!(file_items(&reader.missing(&contracts, None).unwrap()).is_empty());
    assert_eq!(
        files(&reader, &contracts),
        one("unparsed-provider", FileState::NoReader)
    );
    assert!(matches!(
        reader.missing(&[expected("unparsed-provider", "")], None),
        Err(crate::StoreError::Internal(_))
    ));
}

/// The parsing answer of a walk over every chain of the source joined with
/// its parse state, written from the rules of `docs/archive.md` (parse
/// versions) rather than through `model::chain`: the independent oracle.
fn walked(reader: &Reader<'_>, contracts: &[ParserContract]) -> Walked {
    let declared: BTreeMap<&str, &ParserContract> =
        contracts.iter().map(|c| (c.origin(), c)).collect();
    let conn = reader.conn().unwrap();
    let mut statement = conn
        .prepare(
            "WITH chains AS (
                SELECT input, chain, length FROM (
                    SELECT input, chain, length, row_number() OVER (
                        PARTITION BY input, chain ORDER BY number DESC) AS latest
                    FROM inputs.revision) WHERE latest = 1
            ), formats AS (
                SELECT o.input, json_extract(o.details_json, '$.import_format') AS format,
                    row_number() OVER (PARTITION BY o.input
                        ORDER BY (json_extract(o.details_json, '$.import_format') = 'export-file'),
                                 o.commit_number DESC, o.id DESC) AS choice
                FROM inputs.observation o WHERE o.kind = 'imported' AND json_valid(o.details_json)
                    AND json_type(o.details_json, '$.import_format') = 'text'
            )
            SELECT COALESCE(f.format, i.origin), c.length, p.state, p.parser_version,
                p.parsed_length + p.waiting, p.failure_kind
            FROM chains c JOIN inputs.input i ON i.id = c.input
            LEFT JOIN formats f ON f.input = c.input AND f.choice = 1
            LEFT JOIN input_key ir ON ir.id = c.input
            LEFT JOIN parse_state p ON p.input_pk = ir.pk AND p.chain = c.chain",
        )
        .unwrap();
    let mut rows = statement.query([]).unwrap();
    let mut walked: Walked = BTreeMap::new();
    while let Some(row) = rows.next().unwrap() {
        let origin: String = row.get(0).unwrap();
        let length: i64 = row.get(1).unwrap();
        let state: Option<String> = row.get(2).unwrap();
        let version: Option<String> = row.get(3).unwrap();
        let seen_to: Option<i64> = row.get(4).unwrap();
        let failure: Option<String> = row.get(5).unwrap();
        let state = match declared.get(origin.as_str()) {
            None => FileState::UnknownOrigin,
            Some(ParserContract::Kept { .. }) => FileState::Side,
            Some(ParserContract::RawOnly { .. }) => FileState::NoReader,
            Some(ParserContract::Expected {
                version: wanted, ..
            }) => {
                if state.is_none() {
                    FileState::NotRead
                } else if version.as_ref() != Some(wanted) {
                    FileState::ReadAgain
                } else if seen_to != Some(length) {
                    FileState::NewLines
                } else if failure.as_deref() == Some("refused") {
                    FileState::Refused
                } else if failure.is_some() {
                    FileState::Failed
                } else {
                    FileState::Read
                }
            }
        };
        // An empty chain with no parse state has nothing to read.
        let state = if state == FileState::NotRead && length == 0 {
            FileState::Read
        } else {
            state
        };
        *walked.entry((origin, state)).or_default() += 1;
    }
    walked
}

/// Each origin's files by state.
type Walked = BTreeMap<(String, FileState), u64>;

/// Stores bytes of an export member that the import reads as `format`.
fn import(stored: &WriterArchive, body: &[u8], format: &str) -> crate::staging::StoredInput {
    let mut observation = seen("synthetic-machine", &format!("/synthetic/{format}.json"), 1);
    observation.host = "synthetic-host".into();
    observation.import = Some(crate::ImportMember {
        not_expanded: None,
        version: 1,
        import_id: format!("import-{format}"),
        member: format!("{format}.json"),
        format: Some(format.into()),
        authorship: None,
    });
    stored.store_step(SourceStep {
        input: &polylogue_model::BlobHash::of(body).to_string(),
        format: "export-file",
        change: crate::Change::First,
        observation: Some(observation),
        bytes: body,
        length: body.len() as u64,
    })
}

#[test]
fn caught_up_equals_a_full_walk() {
    let mut stored = WriterArchive::new();
    let pool = ReadPool::open(&stored.archive).unwrap();
    let contract_sets = [
        vec![
            expected("claude-code", "synthetic=1"),
            ParserContract::RawOnly {
                origin: "unparsed-provider".into(),
            },
            ParserContract::Kept {
                origin: "chatgpt-export".into(),
            },
        ],
        vec![
            expected("claude-code", "synthetic=2"),
            expected("chatgpt-export", "synthetic=1"),
        ],
        vec![ParserContract::Kept {
            origin: "claude-code".into(),
        }],
        vec![],
    ];
    let mut answers = Vec::new();
    let mut agree = |stage: &str| {
        let reader = pool.reader().unwrap();
        for contracts in &contract_sets {
            let answer = files(&reader, contracts);
            assert_eq!(answer, walked(&reader, contracts), "{stage}: {contracts:?}");
            answers.push(answer);
        }
    };
    agree("empty archive");

    // Live appends, each parsed to its stored length.
    stored.write("a", prose("a", 1, 1, "first prompt"));
    stored.write("b", prose("b", 1, 2, "another session"));
    agree("parsed inputs");
    stored.write("a", prose("a", 2, 3, "appended prompt"));
    agree("parsed append");

    // Appended bytes stored without their parse: the chain is behind.
    let appended = append_unparsed(&stored, "input-a", "/p/a");
    agree("unparsed append");

    // Bytes of an origin that has no parser, and an import read as another format.
    stored.store_step(SourceStep {
        input: "raw-input",
        format: "unparsed-provider",
        change: crate::Change::First,
        observation: Some(seen("m", "/p/raw", 1)),
        bytes: b"rrr\n",
        length: 4,
    });
    let export = import(&stored, b"synthetic export member", "chatgpt-export");
    agree("raw-only store and import");

    // The appended chain re-parsed at a new parse version, then the import parsed.
    let mut reparse = step(
        "input-a",
        "claude-code",
        "/p/a",
        Default::default(),
        0,
        appended.length - 1,
    );
    reparse.change = crate::Change::Reparse {
        chain: appended.chain,
    };
    reparse.observation = None;
    reparse.parse[0].parse_version = "synthetic=2".into();
    stored.writer.send(reparse).unwrap();
    assert!(stored.writer.flush().unwrap().errors.is_empty());
    agree("re-parse at a new parse version");
    let mut parsed = step(
        &export.input,
        "chatgpt-export",
        "/synthetic/chatgpt-export.json",
        Default::default(),
        0,
        export.length - 1,
    );
    parsed.input.route = polylogue_model::Route::Export;
    parsed.change = crate::Change::Reparse {
        chain: export.chain,
    };
    parsed.observation = None;
    stored.writer.send(parsed).unwrap();
    assert!(stored.writer.flush().unwrap().errors.is_empty());
    agree("import parsed");

    // A new writer on the same archive reads the same states.
    stored.restart();
    agree("writer restarted");
    // The stages differ, so agreement is not that of answers that never change.
    answers.sort_by_key(|answer| format!("{answer:?}"));
    answers.dedup();
    assert!(answers.len() > contract_sets.len() * 2, "{answers:?}");
}

/// A reply asks what is missing each time, so that costs the same however
/// many files the archive holds, also right after a change.
#[test]
fn counting_costs_the_same_at_both_archive_sizes() {
    let measure = |sessions: usize| {
        let mut stored = WriterArchive::new();
        for n in 0..sessions {
            let session = format!("s{n}");
            stored.write_underived(&session, prose(&session, 1, 1, "a prompt"));
        }
        let pool = ReadPool::open(&stored.archive).unwrap();
        let contracts = [expected("claude-code", "synthetic=1")];
        stored.store_step(SourceStep {
            input: "captured",
            format: "claude-code",
            change: crate::Change::First,
            observation: Some(seen("m", "/p/new", 1)),
            bytes: b"a\n",
            length: 2,
        });
        let reader = pool.reader().unwrap();
        let (counted, steps) =
            crate::fixture::steps(reader.conn().unwrap(), |_| files(&reader, &contracts));
        assert_eq!(counted, walked(&reader, &contracts));
        assert_eq!(counted[&("claude-code".into(), FileState::NotRead)], 1);
        steps
    };
    let (small, large) = (measure(4), measure(60));
    assert!(large <= small + 20, "{small} steps and {large} steps");
}

/// While the group that holds the chains is filled again in place, the
/// counts leave files out and every reply says so.
#[test]
fn counts_say_that_they_are_being_made_while_their_tables_are_refilled() {
    let mut stored = WriterArchive::new();
    for name in ["first", "second", "third"] {
        stored.write(name, prose(name, 1, 1, "a prompt"));
    }
    let contracts = [expected("claude-code", "synthetic=1")];
    let pool = ReadPool::open(&stored.archive).unwrap();
    let missing = || pool.reader().unwrap().missing(&contracts, None).unwrap();
    assert!(missing().is_empty(), "{:?}", missing());
    stored
        .writer
        .again(crate::writer::Again::Group("capture_facts".into()))
        .unwrap();
    assert_eq!(missing(), [Missing::new(MissingKind::FilesBeingCounted)]);
    assert!(
        pool.reader()
            .unwrap()
            .file_counts(&contracts)
            .unwrap()
            .counting
    );
    while stored.writer.recompute_step(1).unwrap().is_some() {}
    assert!(missing().is_empty(), "{:?}", missing());
    let reader = pool.reader().unwrap();
    assert_eq!(files(&reader, &contracts), walked(&reader, &contracts));
}

#[test]
fn an_empty_chain_is_done_without_a_parse_state() {
    // An empty file seen once: a first revision of no bytes.
    let fixture = WriterArchive::new();
    fixture.store_step(crate::fixture::writer::SourceStep {
        input: "empty",
        format: "synthetic",
        change: crate::Change::First,
        observation: Some(crate::fixture::writer::seen("m", "/p/empty", 1)),
        bytes: b"",
        length: 0,
    });
    let contracts = [expected("synthetic", "v1")];
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    assert!(reader.missing(&contracts, None).unwrap().is_empty());
    assert_eq!(
        files(&reader, &contracts),
        one("synthetic", FileState::Read)
    );
}

/// Lines added after a position do not hold it back, and neither does an
/// updated reader; a byte the archive held by then does until it is parsed.
#[test]
fn a_position_is_held_once_its_bytes_are_parsed() {
    let fixture = WriterArchive::new();
    let chain = stored_bytes(&fixture, "growing", 0, 10);
    let first = fixture.writer.archive_position();
    let pool = fixture.reads().unwrap();
    let holds = |version, position| {
        pool.reader()
            .unwrap()
            .holds(&[expected("synthetic", version)], position)
            .unwrap()
    };
    assert!(!holds("v1", &first));
    parsed(&fixture, "growing", chain, 10, parsed_to(10));
    assert!(holds("v1", &first));
    stored_bytes(&fixture, "growing", 10, 5);
    let second = fixture.writer.archive_position();
    fixture.writer.flush().unwrap();
    assert!(holds("v1", &first) && holds("v2", &first));
    assert!(!holds("v1", &second));
    parsed(&fixture, "growing", chain, 15, parsed_to(15));
    assert!(holds("v1", &second));
}

/// A group being recomputed stands empty until its step commits, and a reply
/// says so from the moment the recompute is queued.
#[test]
fn a_table_group_being_recomputed_is_missing_until_it_is_refilled() {
    for (group, kind) in [
        ("places", MissingKind::Places),
        ("live", MissingKind::LiveStates),
        ("summary", MissingKind::SessionDetails),
        ("search", MissingKind::SearchText),
    ] {
        let fixture = WriterArchive::new();
        let pool = fixture.reads().unwrap();
        let missing = || pool.reader().unwrap().missing(&[], None).unwrap();
        fixture
            .writer
            .again(crate::writer::Again::Group(group.into()))
            .unwrap();
        assert_eq!(missing(), [Missing::new(kind)]);
        if group == "summary" {
            let status = pool.reader().unwrap().status().unwrap();
            assert!(status.totals.is_none() && status.last_summaries.is_none());
        }
        while fixture.writer.recompute_step(1).unwrap().is_some() {}
        assert!(missing().is_empty(), "{group}");
    }
}

/// Texts queued by a refill leave a gap; those of lines that came later do not.
#[test]
fn texts_queued_after_a_refill_are_new_lines() {
    use crate::search::files::{mark_refill, refilling};
    let index = Connection::open_in_memory().unwrap();
    index
        .execute_batch(
            "CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
             CREATE TABLE output_pending(text_id INTEGER PRIMARY KEY);
             CREATE TABLE prose_pending(owner INTEGER PRIMARY KEY);
             INSERT INTO prose_pending VALUES (2), (4);",
        )
        .unwrap();
    assert!(!refilling(&index).unwrap());
    mark_refill(&index).unwrap();
    index
        .execute_batch(
            "INSERT INTO prose_pending VALUES (6); INSERT INTO output_pending VALUES (1);",
        )
        .unwrap();
    assert!(refilling(&index).unwrap());
    index
        .execute_batch("DELETE FROM prose_pending WHERE owner <= 4")
        .unwrap();
    assert!(!refilling(&index).unwrap());
}
