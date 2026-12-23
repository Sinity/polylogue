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
    let from = stored.head(input).unwrap().stored;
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
    assert!(!counts.from_previous_run);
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
    // Before any count and with none stored, nothing is known missing.
    assert!(file_items(&pinned.missing_during_catch_up(&contracts).unwrap()).is_empty());
    let measured = pinned.missing(&contracts).unwrap();
    assert!(measured.is_empty(), "{measured:?}");
    assert_eq!(
        pinned.missing_during_catch_up(&contracts).unwrap(),
        measured
    );

    // Real new source bytes have no new parsed checkpoint. The old reader still
    // sees its own snapshot as complete; a fresh reader must see the lag.
    let appended = append_unparsed(&stored, "input-current", "/p/current");
    assert!(pinned.missing(&contracts).unwrap().is_empty());
    drop(pinned);
    let fresh = pool.reader().unwrap();
    assert!(file_items(&fresh.missing_during_catch_up(&contracts).unwrap()).is_empty());
    assert_eq!(
        file_items(&fresh.missing(&contracts).unwrap()),
        [Missing::files(
            MissingKind::NewLinesNotRead,
            "claude-code",
            1
        )]
    );

    // Replacing the parse writes no source bytes. A new reader must stop
    // using the counts for the previous parser state once the parse commits.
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
    assert!(file_items(&fresh.missing(&contracts).unwrap()).is_empty());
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
    assert!(file_items(&reader.missing(&v1).unwrap()).is_empty());
    assert_eq!(files(&reader, &v1), one("synthetic", FileState::Growing));
    // An origin this version does not know is a status count, never missing work.
    assert!(file_items(&reader.missing(&[]).unwrap()).is_empty());
    assert_eq!(
        files(&reader, &[]),
        one("synthetic", FileState::UnknownOrigin)
    );
    let kept = [ParserContract::Kept {
        origin: "synthetic".into(),
    }];
    assert!(file_items(&reader.missing(&kept).unwrap()).is_empty());
    assert_eq!(files(&reader, &kept), one("synthetic", FileState::Side));
    drop(reader);
    // An eleventh byte the parser has not seen.
    stored_bytes(&fixture, "waiting", 10, 1);
    assert_eq!(
        file_items(&pool.reader().unwrap().missing(&v1).unwrap()),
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
    assert!(file_items(&reader.missing(&v1).unwrap()).is_empty());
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
    assert!(file_items(&reader.missing(&v1).unwrap()).is_empty());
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
    assert!(file_items(&reader.missing(&contracts).unwrap()).is_empty());
    assert_eq!(
        files(&reader, &contracts),
        BTreeMap::from([
            (("synthetic".to_owned(), FileState::Refused), 1),
            (("synthetic".to_owned(), FileState::Failed), 1),
        ])
    );
    assert_eq!(
        reader.status(&contracts).unwrap().parse_states,
        BTreeMap::from([("failed".to_owned(), 1), ("refused".to_owned(), 1)])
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
    assert!(file_items(&reader.missing(&contracts).unwrap()).is_empty());
    assert_eq!(
        files(&reader, &contracts),
        one("unparsed-provider", FileState::NoReader)
    );
    assert!(matches!(
        reader.missing(&[expected("unparsed-provider", "")]),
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

#[test]
fn a_second_read_at_one_position_does_not_judge_the_chains_again() {
    let steps = |sessions: usize| {
        let mut stored = WriterArchive::new();
        for n in 0..sessions {
            let session = format!("s{n}");
            stored.write(&session, prose(&session, 1, 1, "a prompt"));
        }
        let pool = ReadPool::open(&stored.archive).unwrap();
        let reader = pool.reader().unwrap();
        let contracts = [expected("claude-code", "synthetic=1")];
        assert!(reader.missing(&contracts).unwrap().is_empty());
        let counted = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = std::sync::Arc::clone(&counted);
        let conn = reader.conn().unwrap();
        conn.progress_handler(
            1,
            Some(move || {
                counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                false
            }),
        )
        .unwrap();
        assert!(reader.missing(&contracts).unwrap().is_empty());
        conn.progress_handler(0, None::<fn() -> bool>).unwrap();
        counted.load(std::sync::atomic::Ordering::Relaxed)
    };
    assert_eq!(steps(2), steps(40));
}

#[test]
fn refreshing_changed_inputs_has_bounded_work_at_both_archive_sizes() {
    let measure = |sessions: usize| {
        let mut stored = WriterArchive::new();
        for n in 0..sessions {
            let session = format!("s{n}");
            stored.write_underived(&session, prose(&session, 1, 1, "a prompt"));
        }
        let pool = ReadPool::open(&stored.archive).unwrap();
        let contracts = [expected("claude-code", "synthetic=1")];
        let reader = pool.reader().unwrap();
        let expected = reader.chain_counts_at_position(&contracts).unwrap();
        assert_eq!(expected.chains.values().sum::<u64>(), sessions as u64);
        drop(reader);

        stored.store_step(SourceStep {
            input: "captured",
            format: "claude-code",
            change: crate::Change::First,
            observation: Some(seen("m", "/p/new", 1)),
            bytes: b"a\n",
            length: 2,
        });
        let head = stored.head("input-s0").unwrap();
        for version in ["synthetic=2", "synthetic=3"] {
            let mut patch = step("input-s0", "claude-code", "/p/s0", Default::default(), 0, 1);
            patch.change = crate::Change::Reparse { chain: head.chain };
            patch.observation = None;
            patch.parse[0].parse_version = version.into();
            stored.writer.send(patch).unwrap();
            assert!(stored.writer.flush().unwrap().errors.is_empty());
        }
        let reader = pool.reader().unwrap();
        let steps = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = Arc::clone(&steps);
        let conn = reader.conn().unwrap();
        conn.progress_handler(
            1,
            Some(move || {
                counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                false
            }),
        )
        .unwrap();
        let updated = reader.chain_counts_at_position(&contracts).unwrap();
        conn.progress_handler(0, None::<fn() -> bool>).unwrap();
        assert_eq!(*updated, reader.chain_counts(&contracts).unwrap());
        assert_eq!(
            updated.pending["claude-code"][&MissingKind::FilesReadAgain],
            1
        );
        assert_eq!(
            updated.pending["claude-code"][&MissingKind::FilesNotRead],
            1
        );
        steps.load(std::sync::atomic::Ordering::Relaxed)
    };
    let smaller = measure(12);
    let larger = measure(180);
    assert!(larger <= 2 * smaller, "{smaller} steps and {larger} steps");
}

#[test]
fn parse_changes_cover_the_visible_commit_and_exclude_a_failed_one() {
    let mut stored = WriterArchive::new();
    for name in ["first", "second"] {
        stored.write(name, prose(name, 1, 1, "a prompt"));
    }
    let pool = ReadPool::open(&stored.archive).unwrap();
    let contracts = [expected("claude-code", "synthetic=1")];
    let reader = pool.reader().unwrap();
    files(&reader, &contracts);
    let before = reader.parsing_position().unwrap().commit;
    let next = before + 1;
    let unit = ParsedInputs {
        scope: reader.scope_token(),
        before,
        through: next,
        inputs: vec!["input-first".into()],
    };
    let db = crate::archive::open_write(&stored.archive.index_db(), crate::archive::cache::SETUP)
        .unwrap();
    let change = std::slice::from_ref(&unit);
    let cache = &reader.index_files().unwrap().counts;
    let base = Arc::clone(&cache.state.locked().latest.as_ref().unwrap().key);
    assert!(
        cache
            .commit_parsing(change, || Err(StoreError::Stopped))
            .is_err()
    );
    assert!(
        cache
            .parse_changes
            .locked()
            .affected(&base, before, next)
            .is_none()
    );

    let tx = db.unchecked_transaction().unwrap();
    crate::meta_set(&tx, "parsing_position", next).unwrap();
    cache
        .commit_parsing(change, || {
            tx.commit()?;
            // The new position is already readable. A count racing this
            // handoff must wait for the affected inputs before choosing a scan.
            assert_eq!(pool.reader()?.parsing_position()?.commit, next);
            assert!(matches!(
                cache.parse_changes.try_lock(),
                Err(std::sync::TryLockError::WouldBlock)
            ));
            Ok(())
        })
        .unwrap();
    assert_eq!(
        cache
            .parse_changes
            .locked()
            .affected(&base, before, next)
            .unwrap(),
        ["input-first"]
    );
}

#[test]
fn a_parse_during_the_first_count_refreshes_only_the_changed_input() {
    let measure = |inputs: usize| {
        let stored = WriterArchive::new();
        let mut first_chain = None;
        for n in 0..inputs {
            let chain = stored_bytes(&stored, &format!("cold-{n}"), 0, 2);
            first_chain.get_or_insert(chain);
        }
        let pool = stored.reads().unwrap();
        let contracts = [expected("synthetic", "v1")];
        let pinned = pool.reader().unwrap();
        let mut patch = step("cold-0", "synthetic", "/p/cold-0", Default::default(), 0, 1);
        patch.change = crate::Change::Reparse {
            chain: first_chain.unwrap(),
        };
        patch.observation = None;
        let mut part = parsed_to(2);
        part.parse_version = "v1".into();
        patch.parse = vec![part];

        let (started, begin) = std::sync::mpsc::channel();
        let (committed, done) = std::sync::mpsc::channel();
        let sender = stored.writer.sender();
        let writer = std::thread::spawn(move || {
            begin.recv().unwrap();
            sender.send(patch).unwrap();
            assert!(sender.flush_rows().unwrap().errors.is_empty());
            committed.send(()).unwrap();
        });
        let index = Arc::clone(pinned.index_files().unwrap());
        let mut paused = false;
        let conn = pinned.conn().unwrap();
        conn.progress_handler(
            1,
            Some(move || {
                // Synchronize at a real SQLite read after the cold count
                // registers, before its pinned answer can be published.
                let measuring = !index.counts.state.locked().measuring.is_empty();
                if !paused && measuring {
                    paused = true;
                    started.send(()).unwrap();
                    done.recv().unwrap();
                }
                false
            }),
        )
        .unwrap();
        let old = files(&pinned, &contracts);
        conn.progress_handler(0, None::<fn() -> bool>).unwrap();
        writer.join().unwrap();
        assert_eq!(
            old,
            BTreeMap::from([(("synthetic".into(), FileState::NotRead), inputs as u64)])
        );
        assert_eq!(old, walked(&pinned, &contracts));

        let fresh = pool.reader().unwrap();
        let steps = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = Arc::clone(&steps);
        let conn = fresh.conn().unwrap();
        conn.progress_handler(
            1,
            Some(move || {
                counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                false
            }),
        )
        .unwrap();
        let updated = files(&fresh, &contracts);
        conn.progress_handler(0, None::<fn() -> bool>).unwrap();
        assert_eq!(
            updated,
            BTreeMap::from([
                (("synthetic".into(), FileState::Read), 1),
                (("synthetic".into(), FileState::NotRead), inputs as u64 - 1),
            ])
        );
        assert_eq!(updated, walked(&fresh, &contracts));
        assert_eq!(files(&pinned, &contracts), old);
        steps.load(std::sync::atomic::Ordering::Relaxed)
    };
    let smaller = measure(12);
    let larger = measure(180);
    eprintln!("cold count refresh: 12 inputs = {smaller} VM steps; 180 inputs = {larger} VM steps");
    assert!(larger <= 2 * smaller, "{smaller} steps and {larger} steps");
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
    assert!(reader.missing(&contracts).unwrap().is_empty());
    assert_eq!(
        reader.status(&contracts).unwrap().parse_states,
        BTreeMap::from([("done".to_owned(), 1)])
    );
}

/// A read that may not count meets a count of its own position in progress:
/// it waits for that count within its optional-work time and answers from
/// it, and past that time answers from the stored counts without waiting
/// for the count to end.
#[test]
fn a_running_count_of_the_same_position_is_waited_for_within_optional_work() {
    let stored = WriterArchive::new();
    stored_bytes(&stored, "cold-0", 0, 2);
    let pool = stored.reads().unwrap();
    let contracts = [expected("synthetic", "v1")];
    let (started, measuring) = std::sync::mpsc::channel();
    let (release, released) = std::sync::mpsc::channel::<()>();
    let (pool, contracts) = (&pool, &contracts);
    std::thread::scope(|threads| {
        let counter = threads.spawn(move || {
            let reader = pool.reader().unwrap();
            let index = Arc::clone(reader.index_files().unwrap());
            let conn = reader.conn().unwrap();
            let mut paused = false;
            conn.progress_handler(
                1,
                Some(move || {
                    if !paused && !index.counts.state.locked().measuring.is_empty() {
                        paused = true;
                        started.send(()).unwrap();
                        released.recv().unwrap();
                    }
                    false
                }),
            )
            .unwrap();
            let counted = file_items(&reader.missing(contracts).unwrap());
            conn.progress_handler(0, None::<fn() -> bool>).unwrap();
            counted
        });
        measuring.recv().unwrap();

        // Past its optional work the read answers from the stored counts
        // (none here) while the count still runs.
        let soon = std::time::Instant::now() + std::time::Duration::from_millis(50);
        let limit = limit::ReadLimit::new(std::time::Duration::from_secs(60), Default::default())
            .with_optional_until(soon);
        let reader = pool.checkout(ConnectionClass::Ordinary, &limit).unwrap();
        assert!(file_items(&reader.missing_during_catch_up(contracts).unwrap()).is_empty());
        assert!(std::time::Instant::now() < soon + std::time::Duration::from_secs(5));
        drop(reader);

        // Within its optional work it answers from the running count.
        let limit = limit::ReadLimit::new(std::time::Duration::from_secs(60), Default::default())
            .with_optional_until(std::time::Instant::now() + std::time::Duration::from_secs(60));
        let waiter = threads.spawn(move || {
            let reader = pool.checkout(ConnectionClass::Ordinary, &limit).unwrap();
            file_items(&reader.missing_during_catch_up(contracts).unwrap())
        });
        std::thread::sleep(std::time::Duration::from_millis(50));
        release.send(()).unwrap();
        let counted = counter.join().unwrap();
        assert!(!counted.is_empty(), "the stored bytes are not read yet");
        assert_eq!(waiter.join().unwrap(), counted);
    });
}
