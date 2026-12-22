use super::*;
use crate::Change;
use crate::fixture::writer::{SourceStep, WriterArchive, seen, step};
use crate::{Observation, ParsePart};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// No inputs commit bound: every stored row counts.
const ALL: u64 = i64::MAX as u64;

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

/// The inputs commit of the archive's latest stored step: its latest
/// revision or observation (a step seeing stored bytes adds no revision).
fn inputs_commit(fixture: &WriterArchive) -> u64 {
    fixture.rows(
        "SELECT max((SELECT max(commit_number) FROM inputs.revision),
                    (SELECT max(commit_number) FROM inputs.observation)) AS n",
    )[0]["n"]
        .as_u64()
        .unwrap()
}

/// Every page of the catch-up order, `per_page` inputs at a time, joined.
fn sweep(
    reader: &Reader<'_>,
    versions: &[(String, String)],
    through: u64,
    per_page: usize,
) -> Vec<PendingChain> {
    let mut chains = Vec::new();
    let mut after = None;
    loop {
        let page = reader
            .pending_chains(versions, after.as_ref(), through, per_page)
            .unwrap();
        chains.extend(page.chains);
        match page.next {
            Some(next) => after = Some(next),
            None => return chains,
        }
    }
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
        ParserContract::Kept {
            origin: "export-file".into(),
        },
        ParserContract::Expected {
            origin: "codex-rollout".into(),
            version: "v".into(),
        },
    ];
    assert_eq!(
        pinned
            .chain_counts(&contracts)
            .unwrap()
            .chains
            .get(&("export-file".into(), ChainStatusName::Refused)),
        Some(&1)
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
    let chains = sweep(&reader, &versions(&["codex-rollout"]), ALL, 1);
    assert_eq!(chains.len(), 1);
    assert_eq!(chains[0].format, stored.origin);
    assert_eq!(
        chains[0].path.as_deref(),
        Some(std::path::Path::new("/read"))
    );
    assert_eq!(
        reader
            .chain_counts(&contracts)
            .unwrap()
            .chains
            .get(&("codex-rollout".into(), ChainStatusName::Parsing)),
        Some(&1)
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
    b(Change::First, b"bbbbbbbbbb", 400);
    b(Change::Rewritten, b"BBBBB", 1);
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
    a(Change::First, &[b'1'; 20]);
    imported_a(20, b"/home/op/export", 10, "export-file");
    for (fill, length) in [(b'2', 40), (b'3', 30), (b'4', 50)] {
        a(Change::Rewritten, &vec![fill; length]);
    }
    imported_a(50, b"/home/op/format", 1, "codex-rollout");
    a(Change::Rewritten, &[b'5'; 7]);
    imported_a(7, b"/home/op/export", 300, "export-file");
    parsed(
        &fixture,
        ("a", "export-file"),
        2,
        40,
        read_to("v", 12, false),
    );
    parsed(&fixture, ("a", "export-file"), 3, 30, read_to("v", 2, true));
    parsed(
        &fixture,
        ("a", "export-file"),
        4,
        50,
        read_to("v", 50, true),
    );
    // `z`: an import stating no format is read as the input's own, from the
    // first path it was seen at.
    // An import is named by its bytes.
    let z = polylogue_model::BlobHash::of(&[b'z'; 10]).to_string();
    let c = polylogue_model::BlobHash::of(&[b'c'; 10]).to_string();
    store(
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
    store(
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
        .chain_counts(&[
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
            .chains
            .iter()
            .filter(|((format, _), _)| format == origin)
            .map(|(_, count)| *count)
            .sum::<u64>()
    };
    assert_eq!(total("codex-rollout"), 5);
    assert_eq!(total("export-file"), 1);
    assert_eq!(total("fallback"), 1);
    assert_eq!(total("native"), 2);
    assert_eq!(counts.chains.values().sum::<u64>(), 9);
    let versions = versions(&["codex-rollout", "native", "fallback", "export-file"]);
    let format = ("codex-rollout", Some("/home/op/format"));
    let native = ("native", Some("/home/op/b"));
    let all = vec![
        // Newest activity first; each input's current chain before its
        // older ones, whatever their numbers.
        expected(("b", Some(400)), 1, 10, true, native, false, None),
        expected(("b", Some(400)), 2, 5, false, native, false, None),
        expected(("a", Some(300)), 5, 7, true, format, false, None),
        expected(("a", Some(300)), 2, 40, false, format, false, Some(12)),
        expected(("a", Some(300)), 1, 20, false, format, false, None),
        expected(
            (&z, Some(200)),
            1,
            10,
            true,
            ("fallback", Some("/home/op/first")),
            true,
            None,
        ),
        expected(
            (&c, Some(100)),
            1,
            10,
            true,
            ("export-file", Some("/home/op/library_files.json")),
            true,
            None,
        ),
    ];
    for per_page in [1, 2, 10] {
        assert_eq!(sweep(&reader, &versions, ALL, per_page), all, "{per_page}");
    }
    // Waiting at its stored length, and parsed to its end: nothing pending.
    let selected = reader.pending_chains_for(&["a"], &versions, ALL).unwrap();
    assert_eq!(
        selected,
        all.into_iter()
            .filter(|chain| chain.input == "a")
            .collect::<Vec<_>>()
    );
}

fn history_work(revisions: usize) -> usize {
    // Each chain a file rewritten in place and then grown three times, each
    // step seen as another file at the one path.
    let fixture = WriterArchive::new();
    let chains = revisions / 4;
    let path = b"/home/op/session.jsonl";
    for number in 1..=revisions as u64 {
        let within = (number - 1) % 4;
        let change = match (number, within) {
            (1, _) => Change::First,
            (_, 0) => Change::Rewritten,
            _ => Change::Appended { from: within },
        };
        let mut observation = at(path, 1, None);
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
    let steps = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&steps);
    reader
        .conn()
        .unwrap()
        .progress_handler(
            100,
            Some(move || {
                observed.fetch_add(100, Ordering::Relaxed);
                false
            }),
        )
        .unwrap();
    let found = reader
        .pending_chains(&versions(&["codex-rollout"]), None, ALL, 1)
        .unwrap()
        .chains;
    reader
        .conn()
        .unwrap()
        .progress_handler(0, None::<fn() -> bool>)
        .unwrap();
    let rows: Vec<_> = (1..=chains)
        .rev()
        .map(|k| {
            // A rewrite's chain is numbered after the revision it starts.
            expected(
                ("synthetic", Some(1)),
                (4 * k - 3) as i64,
                4,
                k == chains,
                ("codex-rollout", Some("/home/op/session.jsonl")),
                false,
                None,
            )
        })
        .collect();
    assert_eq!(found, rows);
    steps.load(Ordering::Relaxed)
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
    assert!(sweep(&reader, &versions, ALL, 10).is_empty());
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
    assert!(sweep(&reader, &versions, ALL, 10).is_empty());
    let fresh = pool.reader().unwrap();
    let pending = sweep(&fresh, &versions, ALL, 10);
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
        sweep(
            &reads.reader().unwrap(),
            &[("claude-code".into(), version.into())],
            ALL,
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
/// a file written after that goes before it, in the pages and by the time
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
        let reader = pool.reader().unwrap();
        let mut after = None;
        let mut found = Vec::new();
        loop {
            let page = reader
                .pending_chains(&versions(&["native"]), after.as_ref(), ALL, 1)
                .unwrap();
            found.extend(page.chains.into_iter().map(|c| (c.input, c.observed_at)));
            match page.next {
                Some(next) => after = Some(next),
                None => break found,
            }
        }
    };
    let bounded = vec![
        ("later".to_owned(), Some(2_000)),
        ("future".to_owned(), Some(1_000)),
        ("earlier".to_owned(), Some(500)),
    ];
    assert_eq!(page(&fixture), bounded);
    // As an index written before the bound holds it: the page it comes in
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
fn pages_follow_activity_then_input_and_go_on_past_inputs_with_nothing_pending() {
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
    native("a", Change::First, Some(1), &[b'a'; 10]);
    let a = native("a", Change::Rewritten, Some(30), &[b'A'; 20]);
    native("b", Change::First, Some(40), &[b'b'; 30]);
    native("c", Change::First, Some(30), &[b'c'; 40]);
    native("d", Change::First, None, &[b'd'; 5]);
    native("e", Change::First, None, &[b'e'; 6]);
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
    let mut after = None;
    let mut pages = Vec::new();
    loop {
        let page = reader
            .pending_chains(&versions, after.as_ref(), ALL, 1)
            .unwrap();
        pages.push(
            page.chains
                .iter()
                .map(|c| (c.input.clone(), c.chain, c.current, c.parse_from == 0))
                .collect::<Vec<_>>(),
        );
        match page.next {
            Some(next) => after = Some(next),
            None => break,
        }
    }
    let chain = |input: &str, chain, current| (input.to_owned(), chain, current, true);
    assert_eq!(
        pages,
        vec![
            vec![chain("b", 1, true)],
            // Parsed under the current parser: an empty page that still moves on.
            vec![],
            // The same activity time: input descending.
            vec![chain("c", 1, true)],
            // An older parser's parse is pending again.
            vec![chain("a", 2, true), chain("a", 1, false)],
            // Unknown activity after every known one.
            vec![chain("e", 1, true)],
            vec![chain("d", 1, true)],
            // The last page is short, or empty at the order's end.
            vec![],
        ]
    );
    let all: Vec<_> = pages.into_iter().flatten().collect();
    for size in [2, 3, 5, 10] {
        let actual: Vec<_> = sweep(&reader, &versions, ALL, size)
            .into_iter()
            .map(|c| (c.input, c.chain, c.current, c.parse_from == 0))
            .collect();
        assert_eq!(actual, all, "page size {size}");
    }
    assert_eq!(
        reader
            .pending_chains(
                &versions,
                Some(&OrderKey {
                    observed_at: None,
                    input: "d".into()
                }),
                ALL,
                5
            )
            .unwrap(),
        Page {
            chains: vec![],
            next: None
        }
    );
}

fn page_work(unrelated: usize, after: bool) -> usize {
    // Each input is a file grown three times at one path. For a later page,
    // the unrelated inputs are ahead of the cursor, including ties.
    const NEWEST: i64 = 1_000_000;
    let fixture = WriterArchive::new();
    let inputs: Vec<String> = (0..=unrelated)
        .map(|n| {
            if n == 0 {
                "newest".to_owned()
            } else {
                format!("other-{n}")
            }
        })
        .collect();
    let mut steps = Vec::new();
    for (n, input) in inputs.iter().enumerate() {
        let seen_at = if n == 0 {
            NEWEST
        } else if after {
            NEWEST + (n % 2) as i64
        } else {
            n as i64
        };
        for length in 1..=4 {
            steps.push(SourceStep {
                input: input.as_str(),
                format: "native",
                change: if length == 1 {
                    Change::First
                } else {
                    Change::Appended { from: length - 1 }
                },
                observation: at(b"/home/op/input", seen_at, None),
                bytes: b"r",
                length,
            });
        }
    }
    fixture.store_steps(steps);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let steps = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&steps);
    reader
        .conn()
        .unwrap()
        .progress_handler(
            100,
            Some(move || {
                observed.fetch_add(100, Ordering::Relaxed);
                false
            }),
        )
        .unwrap();
    let cursor = after.then(|| OrderKey {
        observed_at: Some(NEWEST),
        input: "other".into(),
    });
    let found = reader
        .pending_chains(&versions(&["native"]), cursor.as_ref(), ALL, 1)
        .unwrap();
    reader
        .conn()
        .unwrap()
        .progress_handler(0, None::<fn() -> bool>)
        .unwrap();
    assert_eq!(
        found.chains,
        vec![expected(
            ("newest", Some(NEWEST)),
            1,
            4,
            true,
            ("native", Some("/home/op/input")),
            false,
            None
        )]
    );
    steps.load(Ordering::Relaxed)
}

#[test]
fn a_page_does_not_scan_the_inputs_after_it() {
    let small = page_work(32, false);
    let large = page_work(512, false);
    assert!(
        large <= small * 2,
        "one page, 32 later inputs: {small} VM steps; 512 later inputs: {large}"
    );
}

#[test]
fn a_later_page_seeks_past_newer_inputs_and_ties() {
    let small = page_work(32, true);
    let large = page_work(512, true);
    assert!(
        large <= small * 2,
        "one page, 32 earlier inputs: {small} VM steps; 512 earlier inputs: {large}"
    );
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
    let rows = sweep(&reader, &versions, ALL, 10);
    let selected = reader
        .pending_chains_for(&["native", "manual", "fallback"], &versions, ALL)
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

#[test]
fn a_sweep_admits_existing_chains_and_uses_current_facts() {
    // `b` is an export file seen at one path, rewritten there, and its new
    // bytes imported from another path as a Codex rollout; `c` comes after
    // both bounds.
    let fixture = WriterArchive::new();
    store(
        &fixture,
        "a",
        "native",
        Change::First,
        at(b"/home/op/a", 3, None),
        &[b'a'; 10],
        10,
    );
    store(
        &fixture,
        "b",
        "export-file",
        Change::First,
        at(b"/home/op/original", 1, None),
        &[b'b'; 30],
        30,
    );
    let first = inputs_commit(&fixture);
    store(
        &fixture,
        "a",
        "native",
        Change::Appended { from: 10 },
        None,
        &[b'a'; 10],
        20,
    );
    store(
        &fixture,
        "b",
        "export-file",
        Change::Rewritten,
        at(b"/home/op/original", 1, None),
        &[b'B'; 40],
        40,
    );
    store(
        &fixture,
        "b",
        "export-file",
        Change::Unchanged,
        at(b"/home/op/later", 2, Some(Some("codex-rollout"))),
        b"",
        40,
    );
    let second = inputs_commit(&fixture);
    store(
        &fixture,
        "c",
        "native",
        Change::First,
        at(b"/home/op/c", 1, None),
        &[b'c'; 50],
        50,
    );
    let versions = versions(&["native", "codex-rollout", "export-file"]);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let later = ("codex-rollout", Some("/home/op/later"));
    let a = ("native", Some("/home/op/a"));
    assert_eq!(
        sweep(&reader, &versions, first, 1),
        [
            expected(("a", Some(3)), 1, 20, true, a, false, None),
            expected(("b", Some(2)), 1, 30, false, later, false, None),
        ],
    );
    assert_eq!(
        reader
            .pending_chains_for(&["a", "b", "c"], &versions, first)
            .unwrap(),
        sweep(&reader, &versions, first, 1),
    );
    assert_eq!(
        sweep(&reader, &versions, second, 1),
        [
            expected(("a", Some(3)), 1, 20, true, a, false, None),
            expected(("b", Some(2)), 2, 40, true, later, false, None),
            expected(("b", Some(2)), 1, 30, false, later, false, None),
        ],
    );
}
