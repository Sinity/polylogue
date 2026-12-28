//! The chain table and its totals against archives written out by hand, in
//! every order their commits and parses can be taken in.
use super::*;
use crate::fixture::writer::WriterArchive;
use polylogue_model::chain::Outcomes;
use rusqlite::params;

/// One input of its own origin, whose name says what it shows.
struct Case {
    origin: &'static str,
    /// Number, chain, kind and length, each committed by its own commit.
    revisions: &'static [(i64, i64, &'static str, u64)],
    /// Kind, details and path of each observation, committed after the bytes.
    observations: &'static [(&'static str, Option<&'static str>, &'static str)],
    /// Chain and state of each parse.
    parses: Vec<(i64, ChainState)>,
    /// The files counted for it: origin, state, files and bytes.
    counted: Vec<(&'static str, FileState, u64, u64)>,
}

fn case(
    origin: &'static str,
    revisions: &'static [(i64, i64, &'static str, u64)],
    parses: Vec<(i64, ChainState)>,
    counted: Vec<(FileState, u64, u64)>,
) -> Case {
    Case {
        origin,
        revisions,
        observations: &[],
        parses,
        counted: counted
            .into_iter()
            .map(|(state, files, bytes)| (origin, state, files, bytes))
            .collect(),
    }
}

fn read_to(version: &str, parsed_to: u64, seen_to: u64) -> ChainState {
    ChainState::Parsed {
        version: version.into(),
        parsed_to,
        seen_to,
        resume: Some(Default::default()),
        counts: Outcomes::default(),
    }
}

fn failed(failure: ChainFailure) -> ChainState {
    ChainState::Failed {
        version: "v".into(),
        parsed_to: 4,
        seen_to: 20,
        failure,
        counts: Outcomes::default(),
    }
}

const TWENTY: &[(i64, i64, &str, u64)] = &[(1, 1, "first", 20)];

fn cases() -> Vec<Case> {
    use FileState as F;
    let imported_as = |origin, observations, counted_as| Case {
        observations,
        counted: vec![(counted_as, F::NotRead, 1, 20)],
        ..case(origin, TWENTY, vec![], vec![])
    };
    vec![
        case(
            "done",
            TWENTY,
            vec![(1, read_to("v", 20, 20))],
            vec![(F::Read, 1, 20)],
        ),
        case("never", TWENTY, vec![], vec![(F::NotRead, 1, 20)]),
        case(
            "empty",
            &[(1, 1, "first", 0)],
            vec![],
            vec![(F::Read, 1, 0)],
        ),
        case(
            "older-parser",
            TWENTY,
            vec![(1, read_to("old", 20, 20))],
            vec![(F::ReadAgain, 1, 20)],
        ),
        case(
            "grew",
            TWENTY,
            vec![(1, read_to("v", 4, 4))],
            vec![(F::NewLines, 1, 16)],
        ),
        case(
            "open-record",
            TWENTY,
            vec![(1, read_to("v", 12, 20))],
            vec![(F::Growing, 1, 20)],
        ),
        // The end of an imported file's bytes ends its last record.
        case(
            "imported",
            &[(1, 1, "imported", 20)],
            vec![(1, read_to("v", 12, 20))],
            vec![(F::NewLines, 1, 8)],
        ),
        // One imported revision finishes the input's other chains too.
        case(
            "one-imported",
            &[
                (1, 1, "first", 20),
                (2, 2, "imported", 9),
                (3, 3, "rewritten", 30),
            ],
            vec![(1, read_to("v", 12, 20)), (3, read_to("v", 25, 30))],
            vec![(F::NotRead, 1, 9), (F::NewLines, 2, 13)],
        ),
        case(
            "failed",
            TWENTY,
            vec![(1, failed(ChainFailure::malformed("m")))],
            vec![(F::Failed, 1, 20)],
        ),
        case(
            "refused",
            TWENTY,
            vec![(1, failed(ChainFailure::refused("r")))],
            vec![(F::Refused, 1, 20)],
        ),
        case(
            "two-chains",
            &[
                (1, 1, "first", 20),
                (2, 1, "appended", 50),
                (3, 3, "rewritten", 9),
            ],
            vec![(1, read_to("v", 20, 20))],
            vec![(F::NotRead, 1, 9), (F::NewLines, 1, 30)],
        ),
        case("kept", TWENTY, vec![], vec![(F::Side, 1, 20)]),
        case("raw", TWENTY, vec![], vec![(F::NoReader, 1, 20)]),
        case(
            "undeclared",
            TWENTY,
            vec![],
            vec![(F::UnknownOrigin, 1, 20)],
        ),
        // A recognized reading is preferred to an opaque file, then the last.
        imported_as(
            "preferred",
            &[
                ("imported", Some(r#"{"import_format":"declared"}"#), "/p/a"),
                (
                    "imported",
                    Some(r#"{"import_format":"export-file"}"#),
                    "/p/a",
                ),
            ],
            "declared",
        ),
        imported_as(
            "last-reading",
            &[
                ("imported", Some(r#"{"import_format":"other"}"#), "/p/a"),
                ("imported", Some(r#"{"import_format":"declared"}"#), "/p/a"),
            ],
            "declared",
        ),
        imported_as(
            "no-reading",
            &[
                ("imported", Some("not json"), "/p/a"),
                ("imported", Some(r#"{"import_format":17}"#), "/p/a"),
                ("first", Some(r#"{"import_format":"declared"}"#), "/p/a"),
            ],
            "no-reading",
        ),
        // An origin that reads some of its paths and keeps the others.
        imported_as(
            "tool-context",
            &[("first", None, "/home/op/.claude/projects/p/memory/note.md")],
            "tool-context",
        ),
        Case {
            observations: &[("first", None, "/p/picture.bin")],
            ..case("export-file", TWENTY, vec![], vec![(F::Side, 1, 20)])
        },
        // The import kept a member whole and says why.
        Case {
            observations: &[(
                "imported",
                Some(r#"{"import_format":"export-file","import":{"not_expanded":"too deep"}}"#),
                "/p/member.bin",
            )],
            counted: vec![("export-file", F::Refused, 1, 20)],
            ..case("kept-whole", TWENTY, vec![], vec![])
        },
    ]
}

fn contracts(cases: &[Case]) -> Vec<ParserContract> {
    let expected = |origin: &str| ParserContract::Expected {
        origin: origin.into(),
        version: "v".into(),
    };
    cases
        .iter()
        .filter(|case| case.origin != "undeclared")
        .map(|case| match case.origin {
            "kept" => ParserContract::Kept {
                origin: "kept".into(),
            },
            "raw" => ParserContract::RawOnly {
                origin: "raw".into(),
            },
            origin => expected(origin),
        })
        .chain([expected("declared")])
        .collect()
}

/// An index connection with the cases' archive attached, and its last commit.
fn archive_of(cases: &[Case]) -> (WriterArchive, Connection, u64) {
    let mut fixture = WriterArchive::new();
    fixture.writer.stop();
    let inputs = Connection::open(fixture.archive.paths().inputs_db()).unwrap();
    inputs.execute_batch("PRAGMA foreign_keys = OFF").unwrap();
    let mut commit = 0_i64;
    // Every case's first commit comes before any case's second.
    let steps = |case: &Case| case.revisions.len() + case.observations.len();
    let longest = cases.iter().map(steps).max().unwrap();
    for case in cases {
        inputs
            .execute(
                "INSERT INTO input(id, origin) VALUES (?1, ?1)",
                [case.origin],
            )
            .unwrap();
    }
    for at in 0..longest {
        for case in cases {
            commit += 1;
            let observation = at.wrapping_sub(case.revisions.len());
            if let Some((number, chain, kind, length)) = case.revisions.get(at) {
                inputs
                    .execute(
                        "INSERT INTO revision(input, number, kind, chain, length, recorder, sequence,
                             commit_number)
                         VALUES (?1, ?2, ?3, ?4, ?5, 1, ?6, ?6)",
                        params![case.origin, number, kind, chain, length, commit],
                    )
                    .unwrap();
            } else if let Some((kind, details, path)) = case.observations.get(observation) {
                inputs
                    .execute(
                        "INSERT INTO observation(id, input, machine, kind, details_json, number, recorder,
                             sequence, seen_at, commit_number, path_bytes)
                         VALUES (printf('%016x', ?1), ?2, 'm', ?3, ?4, ?1, 1, ?1, ?1, ?1, CAST(?5 AS BLOB))",
                        params![commit, case.origin, kind, details, path],
                    )
                    .unwrap();
            }
        }
    }
    drop(inputs);
    let index = Connection::open(fixture.archive.paths().index_db()).unwrap();
    crate::sql_functions::register(&index).unwrap();
    crate::source::attach(
        &index,
        fixture.archive.paths(),
        &[crate::source::ArchiveSchema::Inputs],
    )
    .unwrap();
    for case in cases {
        index
            .execute(
                "INSERT INTO input_key(id, origin) VALUES (?1, ?1)",
                [case.origin],
            )
            .unwrap();
    }
    (fixture, index, u64::try_from(commit).unwrap())
}

fn write_parses(index: &Connection, cases: &[Case]) {
    for case in cases {
        let pk = index
            .query_row(
                "SELECT pk FROM input_key WHERE id = ?1",
                [case.origin],
                |row| row.get(0),
            )
            .unwrap();
        for (chain, state) in &case.parses {
            // Each parse first stands where an earlier parser left it.
            crate::parse_state::write(index, pk, *chain, &read_to("earlier", 0, 3), None, 1)
                .unwrap();
            crate::parse_state::write(index, pk, *chain, state, None, 2).unwrap();
        }
    }
}

type Counted = Vec<(String, FileState, u64, u64)>;

fn counted(index: &Connection, contracts: &[ParserContract]) -> Counted {
    // The totals are those of the table's rows.
    let grouped = "SELECT format, reads, refused, finished, parsed, parser_version, failure, grew, waits,
            count(*), sum(stored), sum(stored - parsed_to) FROM stored_chain GROUP BY 1, 2, 3, 4, 5, 6, 7, 8, 9";
    let differing: i64 = index
        .query_row(
            &format!(
                "SELECT count(*) FROM (SELECT * FROM ({grouped} EXCEPT SELECT * FROM chain_total)
                 UNION ALL SELECT * FROM (SELECT * FROM chain_total EXCEPT {grouped}))"
            ),
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(differing, 0, "the totals differ from their rows");
    file_counts(index, contracts)
        .unwrap()
        .counts
        .into_iter()
        .map(|count| (count.origin, count.state, count.count, count.bytes))
        .collect()
}

#[test]
fn files_are_counted_alike_in_whatever_order_commits_and_parses_come() {
    let cases = cases();
    let contracts = contracts(&cases);
    let (archive, index, last) = archive_of(&cases);
    let last = i64::try_from(last).unwrap();
    let mut expected: Counted = cases
        .iter()
        .flat_map(|case| &case.counted)
        .fold(
            std::collections::BTreeMap::new(),
            |mut sums, &(origin, state, files, bytes)| {
                let sum: &mut (u64, u64) = sums.entry((origin.to_owned(), state)).or_default();
                sum.0 += files;
                sum.1 += bytes;
                sums
            },
        )
        .into_iter()
        .map(|((origin, state), (files, bytes))| (origin, state, files, bytes))
        .collect();
    expected.sort();
    let one_by_one: Vec<(i64, i64)> = (1..=last).map(|commit| (commit - 1, commit)).collect();
    let orders = [
        vec![(0, last)],
        one_by_one.iter().rev().copied().collect(),
        one_by_one,
    ];
    for ranges in &orders {
        // The parses commit before the range numbered `parsed_at`.
        for parsed_at in [0, ranges.len() / 2, ranges.len()] {
            index
                .execute_batch("DELETE FROM parse_state; DELETE FROM parser_checkpoint; DELETE FROM stored_chain;")
                .unwrap();
            assert_eq!(counted(&index, &contracts), [], "no chain leaves no total");
            for at in 0..=ranges.len() {
                if at == parsed_at {
                    write_parses(&index, &cases);
                }
                if let Some(&(after, through)) = ranges.get(at) {
                    take_in(&index, after, through).unwrap();
                    // Taken in again, a range changes nothing.
                    take_in(&index, after, through).unwrap();
                }
            }
            assert_eq!(
                counted(&index, &contracts),
                expected,
                "{} ranges, parsed before range {parsed_at}",
                ranges.len()
            );
        }
    }

    // A count reads the last commits itself when the index has not taken
    // them in, and says so when more are left out than it reads.
    Connection::open(archive.archive.paths().inputs_db())
        .unwrap()
        .execute(
            "INSERT INTO meta(key, value) VALUES ('capture_commit', ?1)
             ON CONFLICT DO UPDATE SET value = excluded.value",
            [last.to_string()],
        )
        .unwrap();
    for taken in 0..=last {
        index.execute_batch("DELETE FROM stored_chain;").unwrap();
        take_in(&index, 0, taken).unwrap();
        crate::meta_set(&index, crate::index::file::INPUTS_COMMIT, taken.to_string()).unwrap();
        assert_eq!(counted(&index, &contracts), expected, "taken in to {taken}");
    }
    assert!(!file_counts(&index, &contracts).unwrap().counting);
    crate::meta_set(&index, "inputs_taking_in", format!("{last} 3")).unwrap();
    assert!(file_counts(&index, &contracts).unwrap().counting);
    index
        .execute("DELETE FROM meta WHERE key = 'inputs_taking_in'", [])
        .unwrap();

    // A reread asked for shows at once; a parse taken back is no parse.
    index
        .execute_batch("UPDATE parse_state SET force_reparse = 1 WHERE input_pk = (SELECT pk FROM input_key WHERE id = 'done')")
        .unwrap();
    index
        .execute_batch("DELETE FROM parse_state WHERE input_pk = (SELECT pk FROM input_key WHERE id = 'failed')")
        .unwrap();
    let after = counted(&index, &contracts);
    assert!(
        after.contains(&("done".into(), FileState::ReadAgain, 1, 20)),
        "{after:?}"
    );
    assert!(
        after.contains(&("failed".into(), FileState::NotRead, 1, 20)),
        "{after:?}"
    );
}

/// A period is parsed once no file that can hold a row of it waits: files
/// last written well before it do not count, files without a time do, and
/// neither an export's nor a database's time says what it holds.
#[test]
fn a_period_is_parsed_while_older_files_wait() {
    const DAY: i64 = 24 * 60 * 60 * 1000;
    let since = 100 * DAY;
    let parsed = |cases: &[Case], times: &[(&str, Option<i64>)], new_lines: bool| {
        let contracts = contracts(cases);
        let (_archive, index, last) = archive_of(cases);
        write_parses(&index, cases);
        take_in(&index, 0, i64::try_from(last).unwrap()).unwrap();
        for (input, at) in times {
            index
                .execute(
                    "INSERT INTO catch_up_order(input, format, observed_at) VALUES (?1, ?1, ?2)",
                    params![input, at],
                )
                .unwrap();
        }
        let parsed = parsed_since(&index, &contracts, since, new_lines).unwrap();
        // While the index takes in which files are stored, none is known.
        crate::meta_set(&index, "inputs_taking_in", format!("{last} 1")).unwrap();
        assert!(!parsed_since(&index, &contracts, since, new_lines).unwrap());
        parsed
    };
    let unread = |origin| case(origin, TWENTY, vec![], vec![]);
    let read = |origin, to| case(origin, TWENTY, vec![(1, read_to("v", to, to))], vec![]);

    let waiting = [unread("claude-code"), read("codex", 20)];
    let codex = ("codex", Some(since + DAY));
    for (at, whole) in [
        (Some(since - 2 * DAY), true),
        (Some(since - DAY / 2), false),
        (Some(since + DAY), false),
        (None, false),
    ] {
        assert_eq!(
            parsed(&waiting, &[("claude-code", at), codex], false),
            whole,
            "an unread file last written at {at:?}"
        );
    }

    let grown = [unread("claude-code"), read("codex", 10)];
    let times = [("claude-code", Some(since - 2 * DAY)), codex];
    assert!(parsed(&grown, &times, false));
    assert!(!parsed(&grown, &times, true), "new lines count when asked");

    for origin in ["chatgpt", "codex-database"] {
        assert!(!parsed(
            &[unread(origin)],
            &[(origin, Some(since - 50 * DAY))],
            false
        ));
        assert!(parsed(&[read(origin, 20)], &[(origin, Some(since))], false));
    }
}
