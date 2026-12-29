//! What the best hits of a search over several full-text files take as the
//! hits grow (docs/testing.md). The answer follows from term frequency and text ID.
use super::*;
use crate::search::files::{FILES, file_of};
use polylogue_growth::{Control, Fails, Family, Growth, INSTRUCTIONS, Work};

const STEPS: &str = "sqlite_steps";
const PEAK: &str = "page_peak_rust_bytes";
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

/// All documents have four tokens. Two occurrences outrank one, and
/// within either group the smaller text ID wins, regardless of the file.
fn ordered_ids(size: u64) -> impl Iterator<Item = i64> {
    let ids = 1..=size as i64;
    ids.clone().step_by(10).chain(ids.filter(|id| id % 10 != 1))
}

/// Searches the texts, spread over the files, with `search`.
fn check(size: u64, work: &mut Work, search: impl Fn(&Connection) -> Vec<(i64, f64)>) {
    let texts = hits(size);
    let conn = index(&texts, &[], |n| file_of(n as i64 + 1));
    let ((found, peak), steps) = work
        .measure(|| crate::fixture::steps(&conn, |conn| polylogue_growth::peak(|| search(conn))));
    work.count(PEAK, peak);
    work.count(STEPS, steps);
    let expected = ordered_ids(size).take(PAGE as usize).collect::<Vec<_>>();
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
        costs: &[
            (STEPS, Growth::Linear),
            (INSTRUCTIONS, Growth::Linear),
            (PEAK, Growth::Constant),
        ],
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
                name: "materializes all ties for the first page",
                fails: Fails::CostsMore(PEAK),
                run: &|size, work| {
                    check(size, work, |conn| {
                        let mut found = ranked(conn, "amber", None);
                        found.truncate(PAGE as usize);
                        found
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
        let expected = ordered_ids(size)
            .skip(offset as usize)
            .take(PAGE as usize)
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

#[test]
fn equal_hits_keep_their_order_across_shard_layouts_and_limits() {
    let texts = hits(103);
    let order = ordered_ids(103).collect::<Vec<_>>();
    for shards in [1, FILES] {
        let conn = index(&texts, &[], |n| (n * 7 + 1) % shards);
        for limit in [1, 10, 11, 12, 100, 104] {
            let ids = ranked(&conn, "amber", Some(limit))
                .into_iter()
                .map(|row| row.0)
                .collect::<Vec<_>>();
            assert_eq!(ids, order[..order.len().min(limit as usize)]);
        }
    }
}
