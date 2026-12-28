//! The count of tool results whose whole output a search does not read.
use super::*;
use polylogue_growth::{Control, Fails, Family, Growth, Work};
use polylogue_model::{OutputFile, ToolOutcome};

/// A session with one result for each of `files`: the file that keeps its
/// whole output, if one does.
fn session(name: &str, files: &[Option<&str>]) -> (Session, Vec<Message>) {
    let id = SessionId::parse(name).unwrap();
    let blocks = files
        .iter()
        .enumerate()
        .map(|(n, file)| Block::ToolResult {
            reported_duration_ms: None,
            call_id: Some(format!("call-{n}")),
            outcome: ToolOutcome::Ok,
            output: Some(format!("the first part {n}")),
            data: None,
            attachments: Vec::new(),
            output_file: file.map(|file| {
                Box::new(OutputFile {
                    session: id.clone(),
                    name: file.to_owned(),
                })
            }),
        })
        .collect();
    (
        Session::new(id, SessionKind::Main),
        vec![message_in(
            name,
            &format!("{name}-results"),
            Role::User,
            1_000,
            blocks,
        )],
    )
}

fn count(f: &WriterArchive, selection: Option<&str>) -> u64 {
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let program = selection.map(|text| crate::query::compile(text, &options()).unwrap());
    reader
        .unread_outputs(program.as_ref().map(|program| &program.id_checks[0]))
        .unwrap()
        .absent
}

#[test]
fn the_count_follows_the_results_of_each_session() {
    let mut f = WriterArchive::new();
    let (two, rows) = session("claude-code:two", &[Some("a.txt"), None, Some("b.txt")]);
    f.write_session(two, rows);
    let (none, rows) = session("test:none", &[None]);
    f.write_session(none, rows);
    let (one, rows) = session("test:one", &[Some("c.txt")]);
    f.write_session(one, rows);
    assert_eq!(count(&f, None), 3);
    assert_eq!(count(&f, Some("messages where session:claude-code:two")), 2);
    assert_eq!(count(&f, Some("messages where session:test:one")), 1);
    assert_eq!(count(&f, Some("messages where session:test:none")), 0);
    // A later reading of the message holds one of its results whole.
    let (_, rows) = session("claude-code:two", &[Some("a.txt"), None, None]);
    f.write_snapshot("two", rows);
    assert_eq!(count(&f, None), 2);
    assert_eq!(count(&f, Some("messages where session:claude-code:two")), 1);
}

#[test]
fn only_a_search_of_tool_output_asks_for_the_count() {
    let searches = |text: &str| {
        let options = crate::query::Options {
            fields: vec!["id".into()],
            ..options()
        };
        crate::query::compile(text, &options)
            .unwrap()
            .searches_output()
    };
    assert!(searches("messages where output:part"));
    assert!(searches("tool_calls where output:part"));
    assert!(searches("sessions where (output:part OR title:part)"));
    assert!(!searches("messages where part"));
    assert!(!searches("messages where thinking:part"));
    assert!(!searches("sessions"));
}

const STEPS: &str = "sqlite_steps";

fn check(size: u64, work: &mut Work, read: impl Fn(&crate::read::Reader<'_>) -> (u64, u64)) {
    let mut f = WriterArchive::new();
    f.write_many(
        (0..size)
            .map(|n| session(&format!("test:many-{n}"), &[Some("a.txt"), None]))
            .collect(),
    );
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let (found, steps) =
        work.measure(|| crate::fixture::steps(reader.conn().unwrap(), |_| read(&reader)));
    work.count(STEPS, steps);
    work.answer(&found, &(size, 1));
}

#[test]
fn asking_for_the_count() {
    let program = crate::query::compile("messages where session:test:many-3", &options()).unwrap();
    let family = Family {
        name: "query.unread_outputs",
        size: "tool results that name a file",
        costs: &[(STEPS, Growth::Constant)],
    };
    family.check(
        |size, work| {
            check(size, work, |reader| {
                (
                    reader.unread_outputs(None).unwrap().absent,
                    reader
                        .unread_outputs(program.id_checks.first())
                        .unwrap()
                        .absent,
                )
            });
        },
        &[Control {
            name: "counts the results themselves",
            fails: Fails::Grows(STEPS),
            run: &|size, work| {
                check(size, work, |reader| {
                    let all: i64 = reader
                        .conn()
                        .unwrap()
                        .query_row(
                            "SELECT count(*) FROM block
                             WHERE kind = 'tool_result' AND file_name IS NOT NULL",
                            [],
                            |row| row.get(0),
                        )
                        .unwrap();
                    (all as u64, 1)
                });
            },
        }],
    );
}
