use super::*;
use crate::Change;
use crate::fixture::writer::{SourceStep, WriterArchive, seen, step};
use crate::{Observation, ParsePart};

/// A chain pending a whole parse; `parsed_to` names a parse it has under
/// version `v`, which a whole parse replaces.
/// `input` names the input and its activity time.
fn expected(
    (input, observed_at): (&str, Option<i64>),
    chain: i64,
    length: u64,
    current: bool,
    source: (&str, Option<&str>),
    imported: bool,
    parsed_to: Option<u64>,
) -> PendingChain {
    PendingChain {
        input: input.into(),
        current,
        format: source.0.into(),
        path: source.1.map(PathBuf::from),
        chain,
        imported,
        stored: length,
        state: parsed_to.map_or(ChainState::Unparsed, |parsed_to| ChainState::Parsed {
            version: "v".into(),
            parsed_to,
            seen_to: parsed_to,
            resume: None,
            counts: Default::default(),
        }),
        parse_from: 0,
        observed_at,
        sidecar: None,
    }
}

/// Every origin these tests store, read under parser version `v`.
fn versions(origins: &[&str]) -> Vec<(String, String)> {
    origins
        .iter()
        .map(|origin| ((*origin).to_owned(), "v".to_owned()))
        .collect()
}

/// The observation by machine `m` of the file at `path` at `seen_at`;
/// `import` makes it an import read as that format (`None`: an import
/// stating no format).
fn at(path: &[u8], seen_at: i64, import: Option<Option<&str>>) -> Option<Observation> {
    let mut observation = seen("m", &String::from_utf8_lossy(path), seen_at);
    observation.path_bytes = path.to_vec();
    observation.import = import.map(|format| crate::ImportMember {
        not_expanded: None,
        version: 1,
        import_id: format!("import-{seen_at}"),
        member: "member.json".into(),
        format: format.map(str::to_owned),
        authorship: None,
    });
    Some(observation)
}

/// Stores one unparsed step of `input` (whose own format is `format`).
fn store(
    fixture: &WriterArchive,
    input: &str,
    format: &str,
    change: Change,
    observation: Option<Observation>,
    bytes: &[u8],
    length: u64,
) -> i64 {
    fixture
        .store_step(SourceStep {
            input,
            format,
            change,
            observation,
            bytes,
            length,
        })
        .chain
}

/// Sends the parser's step `part` over the `length` stored bytes of
/// `input`'s chain `chain` (`input` in `format`), and waits for it.
fn parsed(
    fixture: &WriterArchive,
    (input, format): (&str, &str),
    chain: i64,
    length: u64,
    part: ParsePart,
) {
    let mut batch = step(input, format, "/p", Default::default(), 0, length - 1);
    batch.change = Change::Reparse { chain };
    batch.observation = None;
    batch.parse = vec![part];
    fixture.writer.send(batch).unwrap();
    assert!(fixture.writer.flush().unwrap().errors.is_empty());
}

/// Parser version `version`'s parse of the first `upto` bytes: through the
/// stored end when `at_end` (the rest a record still being written), else
/// stopping there.
fn read_to(version: &str, upto: u64, at_end: bool) -> ParsePart {
    let mut part = ParsePart::new(Default::default(), Default::default(), 0..upto, at_end);
    part.parse_version = version.into();
    part
}

/// Parser version `version` failing the chain's first `length` bytes.
fn failing(version: &str, length: u64, failure: polylogue_model::ChainFailure) -> ParsePart {
    let mut part = ParsePart::failed(0..length, failure);
    part.parse_version = version.into();
    part
}

/// The listed inputs' pending chains, planned `at_once` inputs at a time.
fn listed(reader: &Reader<'_>, versions: &[(String, String)], at_once: usize) -> Vec<PendingChain> {
    let inputs = reader.pending_at_start(versions).unwrap().unwrap();
    inputs
        .chunks(at_once)
        .flat_map(|inputs| {
            let inputs: Vec<&str> = inputs.iter().map(String::as_str).collect();
            reader.pending_chains_for(&inputs, versions).unwrap()
        })
        .collect()
}

#[test]
fn a_recognized_import_replaces_the_opaque_reading_in_every_status_view() {
    let fixture = WriterArchive::new();
    let bytes = b"stored at the source";
    let input = polylogue_model::BlobHash::of(bytes).to_string();
    let observe =
        |path: &[u8], format: &str, at_ms: i64, why: Option<&str>, change, body: &[u8]| {
            let mut observation = at(path, at_ms, Some(Some(format))).unwrap();
            observation.import.as_mut().unwrap().not_expanded = why.map(str::to_owned);
            store(
                &fixture,
                &input,
                "export-file",
                change,
                Some(observation),
                body,
                bytes.len() as u64,
            )
        };
    observe(
        b"/first",
        "export-file",
        101,
        Some("bad container"),
        Change::First,
        bytes,
    );
    let pool = fixture.reads().unwrap();
    let pinned = pool.reader().unwrap();
    let before = pinned.imported_input(&input).unwrap().unwrap();
    assert_eq!(before.not_expanded.as_deref(), Some("bad container"));
    assert_eq!(
        pinned.failed_chains(1).unwrap(),
        [FailedChain {
            input: input.clone(),
            path: Some("/first".into()),
            detail: "bad container".into()
        }]
    );
    let contracts = [
        ParserContract::Expected {
            origin: "export-file".into(),
            version: "v".into(),
        },
        ParserContract::Expected {
            origin: "codex-rollout".into(),
            version: "v".into(),
        },
    ];
    let counted = |reader: &Reader<'_>| -> Vec<(String, FileState, u64)> {
        let counts = reader.file_counts(&contracts).unwrap().counts;
        counts
            .into_iter()
            .map(|count| (count.origin, count.state, count.count))
            .collect()
    };
    assert_eq!(
        counted(&pinned),
        [("export-file".into(), FileState::Refused, 1)]
    );
    observe(b"/read", "codex-rollout", 100, None, Change::Unchanged, b"");
    observe(
        b"/last",
        "export-file",
        102,
        Some("still opaque here"),
        Change::Unchanged,
        b"",
    );
    let reader = pool.reader().unwrap();
    let stored = reader.imported_input(&input).unwrap().unwrap();
    assert_eq!(stored.origin, "codex-rollout");
    assert!(stored.not_expanded.is_none());
    assert!(reader.failed_chains(4).unwrap().is_empty());
    let chains = listed(&reader, &versions(&["codex-rollout"]), 1);
    assert_eq!(chains.len(), 1);
    assert_eq!(chains[0].format, stored.origin);
    assert_eq!(
        chains[0].path.as_deref(),
        Some(std::path::Path::new("/read"))
    );
    assert_eq!(
        counted(&reader),
        [("codex-rollout".into(), FileState::NotRead, 1)]
    );
    assert_eq!(pinned.imported_input(&input).unwrap(), Some(before));
}

#[test]
fn pending_chains_preserve_revision_import_and_parser_choices() {
    let fixture = WriterArchive::new();
    // `b`: a file rewritten, then rewritten back to its first bytes, which
    // makes the first chain current again.
    let b = |change, bytes: &[u8], seen_at| {
        store(
            &fixture,
            "b",
            "native",
            change,
            at(b"/home/op/b", seen_at, None),
            bytes,
            bytes.len() as u64,
        )
    };
    let b1 = b(Change::First, b"bbbbbbbbbb", 400);
    let b2 = b(Change::Rewritten, b"BBBBB", 1);
    b(Change::Rewritten, b"bbbbbbbbbb", 1);
    // `a`, an export file seen as a file five times and imported three
    // times as it then stood: as the kept file first and last, as a Codex
    // rollout between. Chain 2 is parsed part way under version `v`, chain
    // 3 waits at its stored length and chain 4 is parsed to its end.
    let a = |change, bytes: &[u8]| {
        store(
            &fixture,
            "a",
            "export-file",
            change,
            at(b"/home/op/a", 1, None),
            bytes,
            bytes.len() as u64,
        )
    };
    let imported_a = |length, path: &[u8], seen_at, format| {
        store(
            &fixture,
            "a",
            "export-file",
            Change::Unchanged,
            at(path, seen_at, Some(Some(format))),
            b"",
            length,
        )
    };
    let a1 = a(Change::First, &[b'1'; 20]);
    imported_a(20, b"/home/op/export", 10, "export-file");
    let [a2, a3, a4] = [(b'2', 40), (b'3', 30), (b'4', 50)]
        .map(|(fill, length)| a(Change::Rewritten, &vec![fill; length]));
    imported_a(50, b"/home/op/format", 1, "codex-rollout");
    let a5 = a(Change::Rewritten, &[b'5'; 7]);
    imported_a(7, b"/home/op/export", 300, "export-file");
    parsed(
        &fixture,
        ("a", "export-file"),
        a2,
        40,
        read_to("v", 12, false),
    );
    parsed(
        &fixture,
        ("a", "export-file"),
        a3,
        30,
        read_to("v", 2, true),
    );
    parsed(
        &fixture,
        ("a", "export-file"),
        a4,
        50,
        read_to("v", 50, true),
    );
    // `z`: an import stating no format is read as the input's own, from the
    // first path it was seen at.
    // An import is named by its bytes.
    let z = polylogue_model::BlobHash::of(&[b'z'; 10]).to_string();
    let c = polylogue_model::BlobHash::of(&[b'c'; 10]).to_string();
    let z1 = store(
        &fixture,
        &z,
        "fallback",
        Change::First,
        at(b"/home/op/first", 200, Some(None)),
        &[b'z'; 10],
        10,
    );
    store(
        &fixture,
        &z,
        "fallback",
        Change::Unchanged,
        at(b"/home/op/later", 1, None),
        b"",
        10,
    );
    // `c`: only ever imported as the kept file.
    let c1 = store(
        &fixture,
        &c,
        "export-file",
        Change::First,
        at(
            b"/home/op/library_files.json",
            100,
            Some(Some("export-file")),
        ),
        &[b'c'; 10],
        10,
    );
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let counts = reader
        .file_counts(&[
            ParserContract::Expected {
                origin: "codex-rollout".into(),
                version: "v".into(),
            },
            ParserContract::Kept {
                origin: "export-file".into(),
            },
        ])
        .unwrap();
    let total = |origin: &str| {
        counts
            .counts
            .iter()
            .filter(|count| count.origin == origin)
            .map(|count| count.count)
            .sum::<u64>()
    };
    assert_eq!(total("codex-rollout"), 5);
    assert_eq!(total("export-file"), 1);
    assert_eq!(total("fallback"), 1);
    assert_eq!(total("native"), 2);
    assert_eq!(counts.counts.iter().map(|c| c.count).sum::<u64>(), 9);
    let versions = versions(&["codex-rollout", "native", "fallback", "export-file"]);
    let format = ("codex-rollout", Some("/home/op/format"));
    let native = ("native", Some("/home/op/b"));
    let all = vec![
        // Newest activity first; each input's current chain before its
        // older ones, whatever their numbers.
        expected(("b", Some(400)), b1, 10, true, native, false, None),
        expected(("b", Some(400)), b2, 5, false, native, false, None),
        expected(("a", Some(300)), a5, 7, true, format, false, None),
        expected(("a", Some(300)), a2, 40, false, format, false, Some(12)),
        expected(("a", Some(300)), a1, 20, false, format, false, None),
        expected(
            (&z, Some(200)),
            z1,
            10,
            true,
            ("fallback", Some("/home/op/first")),
            true,
            None,
        ),
        expected(
            (&c, Some(100)),
            c1,
            10,
            true,
            ("export-file", Some("/home/op/library_files.json")),
            true,
            None,
        ),
    ];
    for per_page in [1, 2, 10] {
        assert_eq!(listed(&reader, &versions, per_page), all, "{per_page}");
    }
    // Reconstruct each possible cut, including one before the return to
    // b1 with its earlier clock, parser changes, and imports on either side.
    drop(reader);
    let index = Connection::open(fixture.archive.paths().index_db()).unwrap();
    crate::sql_functions::register(&index).unwrap();
    crate::source::attach(
        &index,
        fixture.archive.paths(),
        &[crate::source::ArchiveSchema::Inputs],
    )
    .unwrap();
    let last = crate::index::file::index_position(&index).unwrap().inputs;
    for through in 0..=last {
        index.execute_batch("DELETE FROM stored_chain").unwrap();
        crate::stored_chains::take_in(&index, 0, through as i64).unwrap();
        crate::meta_set(
            &index,
            crate::index::file::INPUTS_COMMIT,
            through.to_string(),
        )
        .unwrap();
        let reader = pool.reader().unwrap();
        assert_eq!(
            reader
                .pending_chains_for(&["b", &c, "a", &z, "missing", "b"], &versions)
                .unwrap(),
            all,
            "followed through {through}/{last}"
        );
    }
    let reader = pool.reader().unwrap();
    // Waiting at its stored length, and parsed to its end: nothing pending.
    let selected = reader.pending_chains_for(&["a", "a"], &versions).unwrap();
    assert_eq!(
        selected,
        all.into_iter()
            .filter(|chain| chain.input == "a")
            .collect::<Vec<_>>()
    );
}

#[test]
fn one_unfollowed_append_does_not_sort_the_chain_history() {
    // Capture a long file, then append one byte without publishing that
    // commit to the index. Split the prefix into one-byte revisions in
    // place so only revision history grows, not paths or the parse state.
    let mut fixture = WriterArchive::new();
    const LENGTH: u64 = 100_000;
    store(
        &fixture,
        "deep",
        "native",
        Change::First,
        at(b"/deep", 1, None),
        &vec![b'x'; LENGTH as usize],
        LENGTH,
    );
    let index = Connection::open(fixture.archive.paths().index_db()).unwrap();
    let prefix = crate::index::file::index_position(&index).unwrap().inputs;
    let mut batch = step("deep", "native", "/deep", Default::default(), LENGTH, 0);
    batch.observation = at(b"/deep", 1000, None);
    fixture.commit_source(batch, b"x").unwrap();
    // The writer can follow the append at any moment. Freeze it and
    // restore the precise prefix, independent of which thread ran first.
    fixture.writer.stop();
    crate::meta_set(
        &index,
        crate::index::file::INPUTS_COMMIT,
        prefix.to_string(),
    )
    .unwrap();
    index
        .execute(
            "UPDATE stored_chain SET stored=?1 WHERE input='deep'",
            [LENGTH],
        )
        .unwrap();
    let db = Connection::open(fixture.archive.paths().inputs_db()).unwrap();
    db.execute(
        "UPDATE revision SET length=1 WHERE input='deep' AND kind='first'",
        [],
    )
    .unwrap();
    db.execute(
        "WITH RECURSIVE n(i) AS (SELECT 2 UNION ALL SELECT i+1 FROM n WHERE i<?1)
         INSERT INTO revision(input,number,kind,chain,length,seen_at,recorder,sequence,commit_number)
         SELECT input, number+i-1, 'appended', chain, i, seen_at, recorder, 100+i, commit_number
         FROM revision CROSS JOIN n WHERE input='deep' AND kind='first'",
        [LENGTH],
    ).unwrap();
    drop(db);
    let pool = fixture.reads().unwrap();
    let measure = |lagging| {
        let reader = pool.reader().unwrap();
        let conn = reader.conn().unwrap();
        let cut = crate::stored_chains::unfollowed(conn).unwrap();
        if lagging {
            let (after, last) = cut.unwrap();
            assert_eq!(last, after + 1);
        } else {
            assert!(cut.is_none());
        }
        conn.pragma_update(None, "cache_size", -1024).unwrap();
        crate::memory::take_temp_writes(conn);
        let (rows, steps) = crate::fixture::steps(conn, |_| {
            reader
                .pending_chains_for(&["deep"], &versions(&["native"]))
                .unwrap()
        });
        (rows, steps, crate::memory::take_temp_writes(conn))
    };
    let (tail, steps, spill) = measure(true);
    assert_eq!(tail.len(), 1);
    assert_eq!(tail[0].stored, LENGTH + 1);
    // Taking in newest first invalidates the cut. Even with an empty
    // chain table, the raw revision grouping must give the same answer.
    crate::meta_set(&index, "inputs_taking_in", "2 1").unwrap();
    index.execute_batch("DELETE FROM stored_chain").unwrap();
    let (full, full_steps, full_spill) = measure(false);
    eprintln!(
        "one pending append over {LENGTH} revisions: tail {steps} VM / {spill} B temp, full {full_steps} VM / {full_spill} B temp"
    );
    assert_eq!(tail, full);
    assert_eq!(spill, 0);
    assert!(steps * 100 < full_steps, "tail {steps}, full {full_steps}");
}

fn history_work(revisions: usize) -> u64 {
    // Each chain a file rewritten in place and then grown three times, each
    // step seen as another file at the one path.
    let fixture = WriterArchive::new();
    let chains = revisions / 4;
    // Repeating a deep path at each observation would spill even though
    // only one path is needed for all these chains.
    let path = format!("/home/op/{}session.jsonl", "long-component/".repeat(220));
    for number in 1..=revisions as u64 {
        let within = (number - 1) % 4;
        let change = match (number, within) {
            (1, _) => Change::First,
            (_, 0) => Change::Rewritten,
            _ => Change::Appended { from: within },
        };
        let mut observation = at(path.as_bytes(), 1, None);
        if let Some(observation) = &mut observation {
            observation.facts = Some(crate::FileFacts {
                device: 1,
                inode: number,
                size: within + 1,
                // Activity at 1 ms.
                mtime_ns: 1_000_000,
                ctime_ns: 1_000_000,
            });
        }
        // A rewrite's first byte names its chain, unlike every earlier one.
        let byte = if within == 0 {
            [u8::try_from(number / 4 + 1).unwrap()]
        } else {
            *b"r"
        };
        store(
            &fixture,
            "synthetic",
            "codex-rollout",
            change,
            observation,
            &byte,
            within + 1,
        );
    }
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let conn = reader.conn().unwrap();
    conn.pragma_update(None, "cache_size", -1024).unwrap();
    crate::memory::take_temp_writes(conn);
    let (found, steps) = crate::fixture::steps(conn, |_| {
        reader
            .pending_chains_for(&["synthetic"], &versions(&["codex-rollout"]))
            .unwrap()
    });
    assert_eq!(crate::memory::take_temp_writes(conn), 0);
    let rows: Vec<_> = (1..=chains)
        .rev()
        .map(|k| {
            // A rewrite's chain is numbered after the revision it starts,
            // from 1 ms in microseconds on.
            expected(
                ("synthetic", Some(1)),
                (1000 + 4 * (k - 1)) as i64,
                4,
                k == chains,
                ("codex-rollout", Some(&path)),
                false,
                None,
            )
        })
        .collect();
    assert_eq!(found, rows);
    steps
}

#[test]
fn pending_chain_work_scales_with_revision_and_observation_history() {
    let small = history_work(128);
    let large = history_work(512);
    assert!(
        large <= small * 6,
        "128 revisions: {small} VM steps; 512 revisions: {large}"
    );
}

#[test]
fn a_chain_waiting_at_its_stored_length_is_due_once_the_length_changes() {
    use polylogue_model::chain::ChainStatus;
    // 100 bytes parsed to 40, reading to their end: 60 are a record still
    // being written.
    let fixture = WriterArchive::new();
    let metadata = ("metadata", "metadata-origin");
    let chain = store(
        &fixture,
        metadata.0,
        metadata.1,
        Change::First,
        at(b"/home/op/metadata", 1, None),
        &[b'r'; 100],
        100,
    );
    parsed(&fixture, metadata, chain, 100, read_to("v", 40, true));
    let versions = versions(&["metadata-origin"]);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let shown = |reader: &crate::Reader<'_>| {
        let latest = reader.latest_chain("metadata").unwrap().unwrap();
        polylogue_model::chain::status(
            &latest.state,
            &polylogue_model::chain::ChainFacts {
                not_expanded: None,
                stored: latest.stored,
                parser: Some("v".into()),
                finished: false,
            },
        )
    };
    assert!(listed(&reader, &versions, 10).is_empty());
    assert_eq!(shown(&reader), ChainStatus::Waiting { length: 100 });
    store(
        &fixture,
        metadata.0,
        metadata.1,
        Change::Appended { from: 100 },
        None,
        &[b'r'; 40],
        140,
    );
    // A read keeps its snapshot.
    assert!(listed(&reader, &versions, 10).is_empty());
    let fresh = pool.reader().unwrap();
    let pending = listed(&fresh, &versions, 10);
    assert_eq!(pending.len(), 1);
    assert_eq!(
        (
            pending[0].state.parsed_to(),
            pending[0].stored,
            pending[0].parse_from
        ),
        (40, 140, 0)
    );
    assert_eq!(shown(&fresh), ChainStatus::Parsing);
}

#[test]
fn failed_and_refused_chains_wait_for_new_bytes_or_a_new_parser_version() {
    let fixture = WriterArchive::new();
    for (input, seen_at, failure) in [
        (
            "failed",
            2,
            polylogue_model::ChainFailure::malformed("original failure"),
        ),
        (
            "refused",
            1,
            polylogue_model::ChainFailure::refused("original refusal"),
        ),
    ] {
        let chain = store(
            &fixture,
            input,
            "claude-code",
            Change::First,
            at(format!("/home/op/{input}").as_bytes(), seen_at, None),
            &[b'r'; 10],
            10,
        );
        parsed(
            &fixture,
            (input, "claude-code"),
            chain,
            10,
            failing("v", 10, failure),
        );
    }
    let reads = fixture.reads().unwrap();
    let pending = |version: &str| {
        listed(
            &reads.reader().unwrap(),
            &[("claude-code".into(), version.into())],
            10,
        )
        .into_iter()
        .map(|chain| (chain.input, chain.parse_from))
        .collect::<Vec<_>>()
    };
    assert_eq!(pending("v"), vec![]);
    assert_eq!(
        pending("v2"),
        vec![("failed".into(), 0), ("refused".into(), 0)]
    );
    store(
        &fixture,
        "failed",
        "claude-code",
        Change::Appended { from: 10 },
        None,
        &[b'r'; 10],
        20,
    );
    assert_eq!(pending("v"), vec![("failed".into(), 0)]);
}

/// A file whose time is in the future counts as active when it was read:
/// a file written after that goes before it, in the list and by the time
/// each chain states. A time already recorded in the future is bounded
/// when it is read.
#[test]
fn an_activity_time_is_never_later_than_when_the_bytes_were_read() {
    let fixture = WriterArchive::new();
    let file = |input: &str, modified_ms: i64, seen_at: i64| {
        let mut observation = at(format!("/home/op/{input}").as_bytes(), seen_at, None).unwrap();
        observation.facts = Some(crate::FileFacts {
            device: 1,
            inode: seen_at as u64,
            size: 10,
            mtime_ns: i128::from(modified_ms) * 1_000_000,
            ctime_ns: 0,
        });
        store(
            &fixture,
            input,
            "native",
            Change::First,
            Some(observation),
            &[b'r'; 10],
            10,
        );
    };
    const FAR: i64 = 4_000_000_000_000;
    file("future", FAR, 1_000);
    file("later", 2_000, 2_500);
    file("earlier", 500, 2_600);
    let page = |fixture: &WriterArchive| -> Vec<(String, Option<i64>)> {
        let pool = fixture.reads().unwrap();
        listed(&pool.reader().unwrap(), &versions(&["native"]), 1)
            .into_iter()
            .map(|c| (c.input, c.observed_at))
            .collect()
    };
    let bounded = vec![
        ("later".to_owned(), Some(2_000)),
        ("future".to_owned(), Some(1_000)),
        ("earlier".to_owned(), Some(500)),
    ];
    assert_eq!(page(&fixture), bounded);
    // As an index written before the bound holds it: its place in the list
    // follows the recorded time, the time it states is bounded.
    rusqlite::Connection::open(fixture.archive.paths.index_db())
        .unwrap()
        .execute(
            "UPDATE catch_up_order SET observed_at = ?1 WHERE input = 'future'",
            [FAR],
        )
        .unwrap();
    assert_eq!(
        page(&fixture),
        vec![bounded[1].clone(), bounded[0].clone(), bounded[2].clone()]
    );
}

#[test]
fn the_list_follows_activity_then_input_and_leaves_out_inputs_with_nothing_pending() {
    // Activity times come from when each file was seen; `d` and `e` were
    // stored with no observation, so theirs is unknown.
    let fixture = WriterArchive::new();
    let native = |input: &str, change, seen_at: Option<i64>, bytes: &[u8]| {
        store(
            &fixture,
            input,
            "native",
            change,
            seen_at.and_then(|seen_at| at(format!("/home/op/{input}").as_bytes(), seen_at, None)),
            bytes,
            bytes.len() as u64,
        )
    };
    let a1 = native("a", Change::First, Some(1), &[b'a'; 10]);
    let a = native("a", Change::Rewritten, Some(30), &[b'A'; 20]);
    let b = native("b", Change::First, Some(40), &[b'b'; 30]);
    let c = native("c", Change::First, Some(30), &[b'c'; 40]);
    let d = native("d", Change::First, None, &[b'd'; 5]);
    let e = native("e", Change::First, None, &[b'e'; 6]);
    let done = native("done", Change::First, Some(35), &[b'o'; 7]);
    parsed(&fixture, ("a", "native"), a, 20, read_to("old", 20, true));
    parsed(
        &fixture,
        ("done", "native"),
        done,
        7,
        read_to("new", 7, true),
    );
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let versions = [("native".into(), "new".into())];
    assert_eq!(
        reader.pending_at_start(&versions).unwrap().unwrap(),
        // `b` is newest, `c` and `a` were active at the same time, and the
        // activity of `e` and `d` is unknown.
        ["b", "c", "a", "e", "d"]
    );
    let chain = |input: &str, chain, current| (input.to_owned(), chain, current, true);
    for at_once in [1, 2, 3, 5] {
        let actual: Vec<_> = listed(&reader, &versions, at_once)
            .into_iter()
            .map(|c| (c.input, c.chain, c.current, c.parse_from == 0))
            .collect();
        assert_eq!(
            actual,
            [
                chain("b", b, true),
                chain("c", c, true),
                // An older parser's parse is pending again.
                chain("a", a, true),
                chain("a", a1, false),
                chain("e", e, true),
                chain("d", d, true),
            ],
            "{at_once} at once"
        );
    }
}

/// With nothing pending the list costs the same however many inputs the
/// archive holds.
#[test]
fn listing_nothing_does_not_read_the_stored_chains() {
    let work = |inputs: usize| {
        let mut fixture = WriterArchive::new();
        for n in 0..inputs {
            let session = format!("s{n}");
            fixture.write_underived(
                &session,
                crate::fixture::writer::prose(&session, 1, 1, "a prompt"),
            );
        }
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        let versions = [("claude-code".to_owned(), "synthetic=1".to_owned())];
        let (found, steps) = crate::fixture::steps(reader.conn().unwrap(), |_| {
            reader.pending_at_start(&versions).unwrap()
        });
        assert_eq!(found, Some(Vec::new()));
        steps
    };
    let (small, large) = (work(4), work(60));
    assert!(large <= small + 20, "{small} steps and {large} steps");
}

#[test]
fn parser_paths_keep_raw_bytes_of_one_observation() {
    // `manual` and `fallback` were seen as files, then the same bytes
    // imported from another path as Claude exports.
    let fixture = WriterArchive::new();
    store(
        &fixture,
        "native",
        "claude-code",
        Change::First,
        at(b"/native/\xff.jsonl", 3, None),
        &[b'n'; 10],
        10,
    );
    for (input, first, selected, seen_at) in [
        (
            "manual",
            b"/first.json".as_slice(),
            b"/selected.json".as_slice(),
            2,
        ),
        (
            "fallback",
            b"/fallback.json".as_slice(),
            b"/selected-without-bytes.json".as_slice(),
            1,
        ),
    ] {
        store(
            &fixture,
            input,
            "export-file",
            Change::First,
            at(first, seen_at, None),
            input.as_bytes(),
            input.len() as u64,
        );
        store(
            &fixture,
            input,
            "export-file",
            Change::Unchanged,
            at(selected, seen_at, Some(Some("claude-export"))),
            b"",
            input.len() as u64,
        );
    }
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let versions = versions(&["claude-code", "claude-export"]);
    let rows = listed(&reader, &versions, 10);
    let selected = reader
        .pending_chains_for(&["native", "manual", "fallback"], &versions)
        .unwrap();
    assert_eq!(rows, selected);
    let find = |id| rows.iter().find(|row| row.input == id).unwrap();
    let path = |id| {
        find(id)
            .path
            .as_deref()
            .map(|path| path.as_os_str().as_encoded_bytes())
    };
    assert_eq!(path("native"), Some(b"/native/\xff.jsonl".as_slice()));
    assert_eq!(path("manual"), Some(b"/selected.json".as_slice()));
    assert_eq!(
        path("fallback"),
        Some(b"/selected-without-bytes.json".as_slice())
    );
    assert_eq!(find("fallback").format, "claude-export");
}
