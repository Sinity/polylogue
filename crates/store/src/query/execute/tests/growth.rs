//! What one page of a listing takes as the archive grows (docs/testing.md).
//! The generator says which sessions are the newest.
use super::*;
use crate::fixture::writer::many_sessions;
use polylogue_growth::{ALLOCATED, Control, Fails, Family, Growth, INSTRUCTIONS, Work};

const STEPS: &str = "sqlite_steps";
const PAGE: u64 = 10;
const LAST: i64 = 1_780_000_000_000;

/// The first two pages of the sessions, newest first, with `read` giving
/// the page after the row whose order values it is handed.
fn check(
    size: u64,
    work: &mut Work,
    read: impl Fn(&crate::read::Reader<'_>, &crate::query::Program, Option<&[Value]>) -> Vec<Value>,
) {
    let mut fixture = WriterArchive::new();
    fixture.write_many(many_sessions("/synthetic", size as usize, 2, 0, LAST));
    fixture.writer.summarize().unwrap();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.fields = vec!["id".into()];
    options.page_size = Some(PAGE);
    let program = crate::query::compile("sessions", &options).unwrap();
    let (rows, steps) = work.measure(|| {
        crate::fixture::steps(reader.conn().unwrap(), |_| {
            let mut rows = read(&reader, &program, None);
            let after: Vec<Value> = program
                .order
                .iter()
                .map(|key| rows.last().unwrap()[&key.column].clone())
                .collect();
            rows.extend(read(&reader, &program, Some(&after)));
            rows
        })
    });
    work.count(STEPS, steps);
    let found: Vec<String> = rows
        .iter()
        .map(|row| row["id"].as_str().unwrap().to_owned())
        .collect();
    let newest: Vec<String> = (0..size)
        .rev()
        .take(2 * PAGE as usize)
        .map(|n| format!("test:many-{n}"))
        .collect();
    work.answer(&found, &newest);
}

fn page(
    reader: &crate::read::Reader<'_>,
    program: &crate::query::Program,
    after: Option<&[Value]>,
) -> Vec<Value> {
    reader.query_page(program, after).unwrap().rows
}

#[test]
fn two_pages_of_the_newest_sessions() {
    let family = Family {
        name: "query.page",
        size: "sessions in the archive",
        costs: &[(STEPS, Growth::Constant)],
    };
    family.check(
        |size, work| check(size, work, page),
        &[
            Control {
                name: "sorts every session for each page",
                fails: Fails::Grows(STEPS),
                run: &|size, work| {
                    check(size, work, |reader, program, after| {
                        let conn = reader.conn().unwrap();
                        let mut all = conn
                            .prepare("SELECT id FROM session ORDER BY last_active_at+0 DESC")
                            .unwrap();
                        let ids = all.query_map([], |row| row.get::<_, String>(0)).unwrap();
                        assert_eq!(ids.count() as u64, size);
                        page(reader, program, after)
                    });
                },
            },
            Control {
                name: "gives the first page again",
                fails: Fails::Answers,
                run: &|size, work| {
                    check(size, work, |reader, program, _| page(reader, program, None));
                },
            },
        ],
    );
}

/// Sessions of the archive that a query with many conditions reads.
const FEW: u64 = 10;

/// A query of `size` conditions, any of which may hold. `run` compiles it
/// and prepares its statement, and measures the one of the two it is about.
fn conditions(
    size: u64,
    first: u64,
    work: &mut Work,
    run: impl Fn(
        &mut Work,
        &str,
        &crate::query::Options,
        &rusqlite::Connection,
    ) -> crate::query::Program,
) {
    let mut fixture = WriterArchive::new();
    fixture.write_many(many_sessions("/synthetic", FEW as usize, 2, 0, LAST));
    fixture.writer.summarize().unwrap();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.fields = vec!["id".into()];
    options.page_size = Some(FEW);
    let each: Vec<String> = (first..size).map(|n| format!("id:test:many-{n}")).collect();
    let text = format!("sessions where {}", each.join(" OR "));
    let program = run(work, &text, &options, reader.conn().unwrap());
    let found: Vec<String> = page(&reader, &program, None)
        .iter()
        .map(|row| row["id"].as_str().unwrap().to_owned())
        .collect();
    let newest: Vec<String> = (0..FEW).rev().map(|n| format!("test:many-{n}")).collect();
    work.answer(&found, &newest);
}

fn compiled(text: &str, options: &crate::query::Options) -> crate::query::Program {
    crate::query::compile(text, options).unwrap()
}

#[test]
fn compiling_a_query_of_many_conditions() {
    let family = Family {
        name: "query.compile",
        size: "conditions",
        costs: &[(INSTRUCTIONS, Growth::Linear), (ALLOCATED, Growth::Linear)],
    };
    let once = |size, first, work: &mut Work| {
        conditions(size, first, work, |work, text, options, _| {
            work.measure(|| compiled(text, options))
        });
    };
    family.check(
        |size, work| once(size, 0, work),
        &[
            Control {
                name: "compiles it again for every ten conditions",
                fails: Fails::Grows(ALLOCATED),
                run: &|size, work| {
                    conditions(size, 0, work, |work, text, options, _| {
                        work.measure(|| {
                            for _ in 0..size / 10 {
                                std::hint::black_box(compiled(text, options));
                            }
                            compiled(text, options)
                        })
                    });
                },
            },
            Control {
                name: "leaves the first condition out",
                fails: Fails::Answers,
                run: &|size, work| once(size, 1, work),
            },
        ],
    );
}

/// Families that only the instructions can judge (docs/testing.md).
mod by_instructions {
    use super::*;

    #[test]
    fn preparing_the_statement_of_many_conditions() {
        let family = Family {
            name: "query.prepare",
            size: "conditions",
            costs: &[(INSTRUCTIONS, Growth::Linear)],
        };
        let prepared = |size: u64, first, times: u64, work: &mut Work| {
            conditions(size, first, work, |work, text, options, conn| {
                let program = compiled(text, options);
                work.measure(|| {
                    for _ in 0..times {
                        std::hint::black_box(conn.prepare(&program.statements.selected).unwrap());
                    }
                });
                program
            });
        };
        family.check(
            |size, work| prepared(size, 0, 1, work),
            &[
                Control {
                    name: "prepares it again for every ten conditions",
                    fails: Fails::Grows(INSTRUCTIONS),
                    run: &|size, work| prepared(size, 0, 1 + size / 10, work),
                },
                Control {
                    name: "leaves the first condition out",
                    fails: Fails::Answers,
                    run: &|size, work| prepared(size, 1, 1, work),
                },
            ],
        );
    }
}
