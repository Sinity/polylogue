//! What the best hits of a search over several full-text files take as the
//! hits grow (docs/testing.md). FTS5's ranking over one table of the same
//! texts is the answer.
use super::*;
use crate::search::files::{FILES, file_of};
use polylogue_growth::{Control, Fails, Family, Growth, INSTRUCTIONS, Work};

const STEPS: &str = "sqlite_steps";
const PAGE: i64 = 10;

/// `size` texts that all hold the word asked for. Each tenth one holds it
/// twice in as many words, so the best are fewer than their ties.
fn hits(size: u64) -> Vec<String> {
    (0..size)
        .map(|n| match n % 10 {
            0 => "amber amber birch cedar".into(),
            other => format!("amber {} cedar delta", WORDS[other as usize]),
        })
        .collect()
}

/// Searches the texts, spread over the files, with `search`.
fn check(size: u64, work: &mut Work, search: impl Fn(&Connection) -> Vec<(i64, f64)>) {
    let texts = hits(size);
    let conn = index(&texts, &[], |n| file_of(n as i64 + 1));
    let (found, steps) = work.measure(|| crate::fixture::steps(&conn, |conn| search(conn)));
    work.count(STEPS, steps);
    let expected: Vec<i64> = one_table(&texts, "amber")
        .into_iter()
        .take(PAGE as usize)
        .map(|(id, _)| id)
        .collect();
    let found: Vec<i64> = found.into_iter().map(|(id, _)| id).collect();
    work.answer(&found, &expected);
}

fn best(conn: &Connection) -> Vec<(i64, f64)> {
    ranked(conn, "amber", Some(PAGE))
}

#[test]
fn the_best_hits_over_several_files() {
    let family = Family {
        name: "search.best",
        size: "matching texts",
        costs: &[(STEPS, Growth::Linear), (INSTRUCTIONS, Growth::Linear)],
    };
    family.check(
        |size, work| check(size, work, best),
        &[
            Control {
                name: "ranks every hit again for each page of them",
                fails: Fails::Grows(STEPS),
                run: &|size, work| {
                    check(size, work, |conn| {
                        for _ in 0..size / PAGE as u64 {
                            ranked(conn, "amber", None);
                        }
                        best(conn)
                    });
                },
            },
            Control {
                name: "takes the first file's best before the next file's",
                fails: Fails::Answers,
                run: &|size, work| {
                    check(size, work, |conn| {
                        let mut found = ranked(conn, "amber", None);
                        found.sort_by_key(|(id, _)| file_of(*id));
                        found.truncate(PAGE as usize);
                        const { assert!(FILES > 1) };
                        found
                    });
                },
            },
        ],
    );
}

#[test]
fn a_deep_page_among_tied_hits() {
    let run = |size: u64, work: &mut Work, passes, shift: i64| {
        let texts = hits(size);
        let conn = index(&texts, &[], |n| file_of(n as i64 + 1));
        let offset = (size as i64 - PAGE) / 2;
        let end = offset + PAGE + shift;
        let (page, steps) = work.measure(|| {
            crate::fixture::steps(&conn, |conn| {
                let mut rows = Vec::new();
                for _ in 0..passes {
                    rows = ranked(conn, "amber", Some(end));
                }
                rows.into_iter()
                    .skip((offset + shift) as usize)
                    .map(|row| row.0)
                    .collect::<Vec<_>>()
            })
        });
        work.count(STEPS, steps);
        let expected = one_table(&texts, "amber")
            .into_iter()
            .skip(offset as usize)
            .take(PAGE as usize)
            .map(|row| row.0)
            .collect::<Vec<_>>();
        work.answer(&page, &expected);
    };
    Family {
        name: "search.deep",
        size: "matching texts",
        costs: &[(STEPS, Growth::Linear), (INSTRUCTIONS, Growth::Linear)],
    }
    .check(
        |n, w| run(n, w, 1, 0),
        &[
            Control {
                name: "ranks the prefix twice",
                fails: Fails::CostsMore(STEPS),
                run: &|n, w| run(n, w, 2, 0),
            },
            Control {
                name: "skips a tied row",
                fails: Fails::Answers,
                run: &|n, w| run(n, w, 1, 1),
            },
        ],
    );
}
