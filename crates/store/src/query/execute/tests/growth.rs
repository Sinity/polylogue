//! What one page of a listing takes as the archive grows (docs/testing.md).
//! The generator says which sessions are the newest.
use super::*;
use crate::fixture::writer::many_sessions;
use polylogue_growth::{Control, Fails, Family, Growth, Work};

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
