//! The chain counts must agree with their earlier SQL definition while their work
//! follows stored rows and selected inputs, not temporary archive-wide sorts.
use super::*;
use crate::fixture::writer::{SourceStep, WriterArchive, seen};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// One chain's visible contribution, sorted independently of visit order.
type Count = (String, String, String, Option<String>, u64);

fn count(input: String, origin: String, count: ChainCount) -> Count {
    (
        input,
        origin,
        count.name.as_str().to_owned(),
        count.pending.map(|why| why.as_str().to_owned()),
        count.bytes,
    )
}

fn expected(origin: &str) -> ParserContract {
    ParserContract::Expected {
        origin: origin.to_owned(),
        version: "v".to_owned(),
    }
}

fn counts(
    reader: &Reader<'_>,
    contracts: &[ParserContract],
    selected: Option<&[String]>,
) -> Vec<Count> {
    let mut counts = Vec::new();
    reader
        .visit_counts(contracts, selected, |input, origin, contribution| {
            counts.push(count(input, origin, contribution));
        })
        .unwrap();
    counts.sort();
    counts
}

/// Frozen definitions from before the ordered walks. These deliberately do
/// not call the new format, length, or contract-selection helpers.
const OLD_COLD: &str = "
WITH imported AS MATERIALIZED (
    SELECT o.input, o.path_bytes,
           json_extract(o.details_json, '$.import_format') AS format,
           row_number() OVER (
               PARTITION BY o.input
               ORDER BY (json_extract(o.details_json, '$.import_format') = 'export-file'),
                        o.commit_number DESC, o.id DESC
           ) AS choice
    FROM inputs.observation o
    WHERE o.kind = 'imported'
      AND json_valid(o.details_json)
      AND json_type(o.details_json, '$.import_format') = 'text'
),
formats AS (
    SELECT i.id AS input, coalesce(f.format, i.origin) AS format
    FROM inputs.input i
    LEFT JOIN imported f ON f.input = i.id AND f.choice = 1
)
SELECT c.input, c.length, f.format,
       p.input_pk, p.chain, p.state, p.parser_version, p.parsed_length,
       p.waiting, p.used, p.skipped, p.unreadable, p.parser_state IS NOT NULL,
       p.failure_kind, p.failure_detail, p.incarnation
FROM (
    SELECT input, chain, length FROM (
        SELECT input, chain, length, max(number)
        FROM inputs.revision GROUP BY input, chain
    )
) c
JOIN formats f ON f.input = c.input
LEFT JOIN input_key ir ON ir.id = c.input
LEFT JOIN parse_state p ON p.input_pk = ir.pk AND p.chain = c.chain";

const OLD_SELECTED: &str = "
WITH chosen AS MATERIALIZED (SELECT value AS input FROM json_each(?1)),
formats AS MATERIALIZED (
    SELECT i.id AS input, COALESCE((
        SELECT json_extract(o.details_json, '$.import_format')
        FROM inputs.observation o
        WHERE o.input = i.id
          AND o.kind = 'imported'
          AND json_valid(o.details_json)
          AND json_type(o.details_json, '$.import_format') = 'text'
        ORDER BY (json_extract(o.details_json, '$.import_format') = 'export-file'),
                 o.commit_number DESC, o.id DESC
        LIMIT 1
    ), i.origin) AS format
    FROM chosen CROSS JOIN inputs.input i ON i.id = chosen.input
)
SELECT c.input, c.length, f.format,
       p.input_pk, p.chain, p.state, p.parser_version, p.parsed_length,
       p.waiting, p.used, p.skipped, p.unreadable, p.parser_state IS NOT NULL,
       p.failure_kind, p.failure_detail, p.incarnation
FROM (
    SELECT input, chain, length FROM (
        SELECT input, chain, length, max(number)
        FROM (
            SELECT r.* FROM chosen
            CROSS JOIN inputs.revision r ON r.input = chosen.input
        )
        GROUP BY input, chain
    )
) c
JOIN formats f ON f.input = c.input
LEFT JOIN input_key ir ON ir.id = c.input
LEFT JOIN parse_state p ON p.input_pk = ir.pk AND p.chain = c.chain";

fn previous_counts(
    reader: &Reader<'_>,
    contracts: &[ParserContract],
    selected: Option<&[String]>,
) -> Vec<Count> {
    let conn = reader.conn().unwrap();
    let mut statement = conn
        .prepare(if selected.is_some() {
            OLD_SELECTED
        } else {
            OLD_COLD
        })
        .unwrap();
    let selected = selected.map(|ids| serde_json::to_string(ids).unwrap());
    let mut rows = match &selected {
        Some(ids) => statement.query([ids]).unwrap(),
        None => statement.query([]).unwrap(),
    };
    let mut counts = Vec::new();
    while let Some(row) = rows.next().unwrap() {
        let input = row.get(0).unwrap();
        let stored: u64 = row.get(1).unwrap();
        let origin: String = row.get(2).unwrap();
        let state = crate::parse_state::ParseStateRow::planned(row, 3).unwrap();
        let parser = contracts
            .iter()
            .find(|contract| contract.origin() == origin)
            .and_then(|contract| match contract {
                ParserContract::Expected { version, .. } => Some(version.as_str()),
                _ => None,
            });
        let name = status(&state, &facts(stored, parser, false)).name();
        let pending = (name == ChainStatusName::Parsing).then(|| match state.version() {
            None => MissingKind::FilesNotRead,
            Some(version) if parser != Some(version) => MissingKind::FilesReadAgain,
            Some(_) => MissingKind::NewLinesNotRead,
        });
        let bytes = if pending == Some(MissingKind::NewLinesNotRead) {
            stored.saturating_sub(state.parsed_to())
        } else {
            stored
        };
        counts.push(count(
            input,
            origin,
            ChainCount {
                name,
                pending,
                bytes,
            },
        ));
    }
    counts.sort();
    counts
}

/// Store-level fixtures name exact catalog rows, including metadata that a
/// current writer would not emit. There is no writer while they are changed.
fn metadata_fixture(write: impl FnOnce(&Connection, &Connection)) -> WriterArchive {
    let mut fixture = WriterArchive::new();
    fixture.writer.stop();
    let inputs = Connection::open(fixture.archive.paths().inputs_db()).unwrap();
    let index = Connection::open(fixture.archive.paths().index_db()).unwrap();
    inputs.execute_batch("BEGIN").unwrap();
    index.execute_batch("BEGIN").unwrap();
    write(&inputs, &index);
    inputs.execute_batch("COMMIT").unwrap();
    index.execute_batch("COMMIT").unwrap();
    fixture
}

fn input(conn: &Connection, id: &str, origin: &str) {
    conn.execute(
        "INSERT INTO input(id, origin) VALUES (?1, ?2)",
        params![id, origin],
    )
    .unwrap();
}

fn revision(conn: &Connection, input: &str, number: i64, chain: i64, length: u64) {
    conn.execute(
        "INSERT INTO revision(input, number, kind, chain, length, commit_number)
         VALUES (?1, ?2, 'first', ?3, ?4, ?2)",
        params![input, number, chain, length],
    )
    .unwrap();
}

fn observation(
    conn: &Connection,
    input: &str,
    id: &str,
    kind: &str,
    commit: i64,
    details: Option<&str>,
) {
    conn.execute(
        "INSERT INTO observation(
             id, input, machine, kind, details_json, polylogue_version,
             seen_at, commit_number, path_bytes
         ) VALUES (?1, ?2, 'synthetic', ?3, ?4, 'synthetic', ?5, ?5, ?6)",
        params![
            id,
            input,
            kind,
            details,
            commit,
            b"/home/op/source".as_slice()
        ],
    )
    .unwrap();
}

fn parsed(index: &Connection, input: &str, chain: i64, state: ChainState) {
    index
        .execute(
            "INSERT INTO input_key(id) VALUES (?1) ON CONFLICT(id) DO NOTHING",
            [input],
        )
        .unwrap();
    let pk = index
        .query_row("SELECT pk FROM input_key WHERE id = ?1", [input], |row| {
            row.get(0)
        })
        .unwrap();
    crate::parse_state::write(index, pk, chain, &state, None, 1).unwrap();
}

fn read_to(version: &str, parsed_to: u64, seen_to: u64) -> ChainState {
    ChainState::Parsed {
        version: version.to_owned(),
        parsed_to,
        seen_to,
        resume: Some(Default::default()),
        counts: Default::default(),
    }
}

#[test]
fn chain_counts_matches_previous_sql_for_formats_lengths_and_states() {
    let fixture = metadata_fixture(|inputs, index| {
        for id in [
            "chains",
            "commit",
            "done",
            "empty",
            "failed",
            "fallback",
            "growing",
            "invalid",
            "old-parser",
            "preferred",
            "refused",
            "tie",
            "waiting",
            "zero",
        ] {
            input(inputs, id, "native");
            revision(inputs, id, 1, 1, if id == "zero" { 0 } else { 20 });
        }
        input(inputs, "kept", "kept");
        revision(inputs, "kept", 1, 1, 20);
        input(inputs, "raw", "raw");
        revision(inputs, "raw", 1, 1, 20);
        input(inputs, "unknown", "unknown");
        revision(inputs, "unknown", 1, 1, 20);
        input(inputs, "without-revisions", "native");
        observation(
            inputs,
            "without-revisions",
            "orphan-format",
            "imported",
            1,
            Some(r#"{"import_format":"declared"}"#),
        );
        // The greatest revision number supplies each chain's length. This
        // stored-row case distinguishes that rule from max(length), even if
        // the writer's ordinary append histories have increasing lengths.
        revision(inputs, "chains", 2, 1, 50);
        revision(inputs, "chains", 3, 3, 9);
        revision(inputs, "chains", 4, 1, 7);
        revision(inputs, "chains", 5, 3, 11);
        parsed(index, "chains", 1, read_to("v", 4, 4));
        parsed(index, "done", 1, read_to("v", 20, 20));
        parsed(index, "growing", 1, read_to("v", 4, 4));
        parsed(index, "old-parser", 1, read_to("old", 20, 20));
        parsed(index, "waiting", 1, read_to("v", 12, 20));
        for (id, failure) in [
            (
                "failed",
                polylogue_model::ChainFailure::malformed("synthetic failure"),
            ),
            (
                "refused",
                polylogue_model::ChainFailure::refused("synthetic refusal"),
            ),
        ] {
            parsed(
                index,
                id,
                1,
                ChainState::Failed {
                    version: "v".into(),
                    parsed_to: 4,
                    seen_to: 20,
                    failure,
                    counts: Default::default(),
                },
            );
        }
        for (id, observations) in [
            (
                "preferred",
                vec![
                    ("a-preferred", 1, r#"{"import_format":"declared"}"#),
                    ("z-export", 99, r#"{"import_format":"export-file"}"#),
                ],
            ),
            (
                "commit",
                vec![
                    ("z-old", 2, r#"{"import_format":"other"}"#),
                    ("a-new", 10, r#"{"import_format":"declared"}"#),
                ],
            ),
            (
                "tie",
                vec![
                    ("a-tied", 10, r#"{"import_format":"other"}"#),
                    ("z-tied", 10, r#"{"import_format":"declared"}"#),
                ],
            ),
            (
                "empty",
                vec![("empty-format", 1, r#"{"import_format":""}"#)],
            ),
        ] {
            for (observation_id, commit, details) in observations {
                observation(
                    inputs,
                    id,
                    observation_id,
                    "imported",
                    commit,
                    Some(details),
                );
            }
        }
        for (n, details) in [
            None,
            Some("not json"),
            Some("{}"),
            Some(r#"{"import_format":null}"#),
            Some(r#"{"import_format":17}"#),
            Some(r#"{"import_format":[]}"#),
            Some(r#"{"import_format":{}}"#),
        ]
        .into_iter()
        .enumerate()
        {
            observation(
                inputs,
                "invalid",
                &format!("invalid-{n}"),
                "imported",
                n as i64,
                details,
            );
        }
        observation(
            inputs,
            "invalid",
            "not-an-import",
            "first",
            100,
            Some(r#"{"import_format":"wrong-kind"}"#),
        );
    });
    let contracts = [
        expected("native"),
        expected("declared"),
        expected(""),
        ParserContract::Kept {
            origin: "kept".into(),
        },
        ParserContract::RawOnly {
            origin: "raw".into(),
        },
        // The first declaration wins, as the old linear lookup did.
        ParserContract::Kept {
            origin: "native".into(),
        },
        expected("kept"),
    ];
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let all = counts(&reader, &contracts, None);
    assert_eq!(all, previous_counts(&reader, &contracts, None));
    assert_eq!(all.len(), 18);
    let for_input = |id: &str| {
        all.iter()
            .filter(|row| row.0 == id)
            .cloned()
            .collect::<Vec<_>>()
    };
    assert_eq!(
        for_input("chains"),
        vec![
            (
                "chains".into(),
                "native".into(),
                "parsing".into(),
                Some("files_not_read".into()),
                11
            ),
            (
                "chains".into(),
                "native".into(),
                "parsing".into(),
                Some("new_lines_not_read".into()),
                3
            ),
        ]
    );
    for id in ["preferred", "commit", "tie"] {
        assert_eq!(for_input(id)[0].1, "declared");
    }
    assert_eq!(for_input("empty")[0].1, "");
    assert_eq!(for_input("invalid")[0].1, "native");
    assert_eq!(for_input("fallback")[0].1, "native");
    for (id, state) in [
        ("done", "done"),
        ("waiting", "waiting"),
        ("failed", "failed"),
        ("refused", "refused"),
        ("kept", "no_parser"),
        ("raw", "no_parser"),
        ("unknown", "no_parser"),
        ("zero", "done"),
    ] {
        assert_eq!(for_input(id)[0].2, state, "{id}");
    }
    assert_eq!(for_input("growing")[0].4, 16);
    assert_eq!(
        for_input("old-parser")[0].3.as_deref(),
        Some("files_read_again")
    );

    for selected in [
        vec![],
        vec![
            "tie".into(),
            "chains".into(),
            "invalid".into(),
            "missing".into(),
        ],
        vec!["without-revisions".into()],
    ] {
        let found = counts(&reader, &contracts, Some(&selected));
        assert_eq!(found, previous_counts(&reader, &contracts, Some(&selected)));
        let retained = all
            .iter()
            .filter(|row| selected.contains(&row.0))
            .cloned()
            .collect::<Vec<_>>();
        assert_eq!(found, retained);
    }
}

#[test]
fn chain_counts_streams_keep_the_readers_pinned_snapshot() {
    let fixture = WriterArchive::new();
    fixture.store_step(SourceStep {
        input: "source",
        format: "export-file",
        change: crate::Change::First,
        observation: None,
        bytes: b"aaaa",
        length: 4,
    });
    let contracts = [
        ParserContract::Kept {
            origin: "export-file".into(),
        },
        expected("declared"),
    ];
    let pool = fixture.reads().unwrap();
    let pinned = pool.reader().unwrap();
    let before = counts(&pinned, &contracts, None);
    let mut imported = seen("synthetic", "/home/op/source", 1);
    imported.import = Some(crate::ImportMember {
        not_expanded: None,
        version: 1,
        import_id: "synthetic-import".into(),
        member: "source".into(),
        format: Some("declared".into()),
        authorship: None,
    });
    // Capture the append first, then recognize those already stored bytes.
    // An import observation may specialize export-file, but brings no suffix.
    fixture.store_steps(vec![
        SourceStep {
            input: "source",
            format: "export-file",
            change: crate::Change::Appended { from: 4 },
            observation: None,
            bytes: b"bbbb",
            length: 8,
        },
        SourceStep {
            input: "source",
            format: "export-file",
            change: crate::Change::Unchanged,
            observation: Some(imported),
            bytes: b"",
            length: 8,
        },
    ]);
    assert_eq!(counts(&pinned, &contracts, None), before);
    let selected = vec!["source".to_owned()];
    assert_eq!(counts(&pinned, &contracts, Some(&selected)), before);
    let current = pool.reader().unwrap();
    let after = counts(&current, &contracts, None);
    assert_eq!(after, previous_counts(&current, &contracts, None));
    assert_eq!(before[0].1, "export-file");
    assert_eq!(before[0].4, 4);
    assert_eq!(after[0].1, "declared");
    assert_eq!(after[0].4, 8);
}

/// Exact opcode counts; unlike a wall-clock assertion these do not depend
/// on another test or the machine's load.
fn measured(reader: &Reader<'_>, run: impl FnOnce() -> Vec<Count>) -> (Vec<Count>, usize) {
    let steps = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&steps);
    reader
        .conn()
        .unwrap()
        .progress_handler(
            1,
            Some(move || {
                observed.fetch_add(1, Ordering::Relaxed);
                false
            }),
        )
        .unwrap();
    let rows = run();
    reader
        .conn()
        .unwrap()
        .progress_handler(0, None::<fn() -> bool>)
        .unwrap();
    (rows, steps.load(Ordering::Relaxed))
}

fn counting_work(inputs: usize, revisions: usize, observations: usize, selected: bool) -> usize {
    let fixture = metadata_fixture(|source, _| {
        for n in 0..inputs {
            let id = format!("input-{n:06}");
            input(source, &id, "native");
            for r in 1..=revisions {
                revision(source, &id, r as i64, 1, r as u64);
            }
            for o in 0..observations {
                observation(
                    source,
                    &id,
                    &format!("{id}-observation-{o:06}"),
                    "imported",
                    o as i64,
                    Some(if o % 2 == 0 {
                        r#"{"import_format":"declared"}"#
                    } else {
                        r#"{"import_format":"export-file"}"#
                    }),
                );
            }
        }
    });
    let contracts = [expected("native"), expected("declared")];
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let selected_ids = vec![format!("input-{:06}", inputs / 2)];
    let scope = selected.then_some(selected_ids.as_slice());
    let (old, old_vm) = measured(&reader, || previous_counts(&reader, &contracts, scope));
    let (new, new_vm) = measured(&reader, || counts(&reader, &contracts, scope));
    assert_eq!(new, old);
    let normalized = serde_json::to_vec(&new).unwrap();
    eprintln!(
        "chain_counts_work {}",
        serde_json::json!({
            "inputs": inputs,
            "revisions_per_input": revisions,
            "observations_per_input": observations,
            "selected": selected,
            "old_vm_steps": old_vm,
            "new_vm_steps": new_vm,
            "rows": new.len(),
            "normalized_blake3": blake3::hash(&normalized).to_hex().to_string(),
        })
    );
    if !selected && inputs >= 128 && revisions == 1 {
        assert!(
            new_vm * 2 < old_vm,
            "ordered chain counts: {new_vm}; previous SQL: {old_vm}"
        );
    }
    new_vm
}

#[test]
fn chain_counts_cold_walk_avoids_archive_materialization() {
    counting_work(512, 1, 4, false);
}

#[test]
fn chain_counts_history_work_is_linear() {
    for selected in [false, true] {
        let small = counting_work(1, 128, 128, selected);
        let large = counting_work(1, 512, 512, selected);
        assert!(
            large <= small * 6,
            "selected={selected}; 128 revisions/observations: {small}; 512: {large}"
        );
    }
}

#[test]
fn chain_counts_selected_walk_does_not_scan_unrelated_inputs() {
    let small = counting_work(32, 4, 4, true);
    let large = counting_work(512, 4, 4, true);
    assert!(
        large <= small * 2,
        "one selected input; 32 total inputs: {small}; 512: {large}"
    );
}
