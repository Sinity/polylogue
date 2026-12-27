use crate::Change;
use crate::fixture::writer::{SourceStep, WriterArchive, seen};

/// `length` bytes of source text.
fn bytes(length: usize) -> Vec<u8> {
    vec![b'r'; length]
}

/// Stores one step of `input`'s bytes, unparsed.
fn store(
    fixture: &WriterArchive,
    input: &str,
    format: &str,
    change: Change,
    observation: Option<crate::Observation>,
    bytes: &[u8],
    length: u64,
) {
    fixture.store_step(SourceStep {
        input,
        format,
        change,
        observation,
        bytes,
        length,
    });
}

#[test]
fn exact_revisions_are_distinguishable_and_missing_selection_stays_empty() {
    // First 10 bytes, 10 appended, then rewritten as 5 bytes: a new chain.
    let fixture = WriterArchive::new();
    let input = "input:with:colons";
    let at = || Some(seen("m", "/p/colons", 0));
    store(
        &fixture,
        input,
        "claude-code",
        Change::First,
        at(),
        &bytes(10),
        10,
    );
    store(
        &fixture,
        input,
        "claude-code",
        Change::Appended { from: 10 },
        at(),
        &bytes(10),
        20,
    );
    store(
        &fixture,
        input,
        "claude-code",
        Change::Rewritten,
        at(),
        b"short",
        5,
    );
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let first = reader
        .schema_input("input:with:colons", Some(1))
        .unwrap()
        .unwrap();
    let latest = reader
        .schema_input("input:with:colons", None)
        .unwrap()
        .unwrap();
    assert_eq!((first.revision, first.chain, first.length), (1, 1, 10));
    assert_eq!((latest.revision, latest.chain, latest.length), (3, 3, 5));
    assert!(reader.schema_input("missing", None).unwrap().is_none());
    assert!(
        reader
            .schema_input("input:with:colons", Some(4))
            .unwrap()
            .is_none()
    );
}

#[test]
fn schema_selection_pages_all_origins_and_preserves_missing_revisions_and_unknown_times() {
    // `b`'s first bytes and `c` were stored with no observation.
    let fixture = WriterArchive::new();
    store(
        &fixture,
        "a",
        "claude-code",
        Change::First,
        Some(seen("m", "a.json", 100)),
        &bytes(10),
        10,
    );
    store(&fixture, "b", "codex", Change::First, None, &bytes(20), 20);
    store(
        &fixture,
        "b",
        "codex",
        Change::Appended { from: 20 },
        Some(seen("m", "b.jsonl", 200)),
        &bytes(10),
        30,
    );
    store(
        &fixture,
        "c",
        "claude-code",
        Change::First,
        None,
        &bytes(5),
        5,
    );
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let first = reader
        .schema_inputs_page(None, None, None, None, 1)
        .unwrap();
    let fields = |page: &crate::schema_inputs::SchemaInputsPage| {
        page.inputs
            .iter()
            .map(|i| {
                (
                    i.input.clone(),
                    i.format.clone(),
                    i.revision,
                    i.chain,
                    i.length,
                    i.path.clone(),
                )
            })
            .collect::<Vec<_>>()
    };
    let row = |input: &str, format: &str, revision: i64, chain: i64, length: u64, path: &str| {
        (
            input.to_owned(),
            format.to_owned(),
            revision,
            chain,
            length,
            path.to_owned(),
        )
    };
    assert_eq!(
        fields(&first),
        [row("a", "claude-code", 100_000, 100_000, 10, "a.json")]
    );
    assert_eq!(first.next.as_deref(), Some("a"));
    assert_eq!(first.unknown_time_inputs, Some(1));
    let second = reader
        .schema_inputs_page(None, None, None, first.next.as_deref(), 1)
        .unwrap();
    assert_eq!(
        fields(&second),
        [row("b", "codex", 200_000, 1, 30, "b.jsonl")]
    );
    assert_eq!(second.unknown_time_inputs, None);
    let third = reader
        .schema_inputs_page(None, None, None, second.next.as_deref(), 1)
        .unwrap();
    assert_eq!(fields(&third), [row("c", "claude-code", 1, 1, 5, "")]);
    assert!(third.next.is_none());
    let since = reader
        .schema_inputs_page(None, None, Some(150), None, 2)
        .unwrap();
    assert_eq!(
        since
            .inputs
            .iter()
            .map(|input| input.input.as_str())
            .collect::<Vec<_>>(),
        ["b"]
    );
    assert_eq!(since.unknown_time_inputs, Some(1));
    let missing = reader
        .schema_inputs_page(Some("claude-code"), Some(2), None, None, 1)
        .unwrap();
    assert!(missing.inputs.is_empty());
    assert_eq!(missing.missing_revisions, ["a"]);
    assert_eq!(missing.next.as_deref(), Some("a"));
    let tail = reader
        .schema_inputs_page(
            Some("claude-code"),
            Some(2),
            None,
            missing.next.as_deref(),
            1,
        )
        .unwrap();
    assert_eq!(tail.missing_revisions, ["c"]);
    assert!(tail.next.is_none());
}

#[test]
fn exact_revision_time_selection_reports_missing_separately_from_unobserved_time() {
    // `recent` and `unknown` have a second revision, a rewrite; only
    // `recent`'s was observed, at 200.
    let fixture = WriterArchive::new();
    for input in ["missing", "recent", "unknown"] {
        store(&fixture, input, "fixture", Change::First, None, b"a", 1);
    }
    store(
        &fixture,
        "recent",
        "fixture",
        Change::Rewritten,
        Some(seen("m", "recent.json", 200)),
        b"b",
        1,
    );
    store(
        &fixture,
        "unknown",
        "fixture",
        Change::Rewritten,
        None,
        b"b",
        1,
    );
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    // A revision is named by its time: 200 ms, or 2 when it is unknown.
    let of = |revision| {
        reader
            .schema_inputs_page(Some("fixture"), Some(revision), Some(150), None, 10)
            .unwrap()
    };
    let page = of(200_000);
    assert_eq!(
        page.inputs
            .iter()
            .map(|input| input.input.as_str())
            .collect::<Vec<_>>(),
        ["recent"]
    );
    assert_eq!(page.missing_revisions, ["missing", "unknown"]);
    assert_eq!(page.unknown_time_inputs, Some(0));
    let unobserved = of(2);
    assert!(unobserved.inputs.is_empty());
    assert_eq!(unobserved.missing_revisions, ["missing", "recent"]);
    assert_eq!(unobserved.unknown_time_inputs, Some(1));
    assert!(page.next.is_none());
}
