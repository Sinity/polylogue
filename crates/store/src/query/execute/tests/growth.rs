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

/// Every session mentions "synthetic", but only the newest has activity
/// since midnight. Separate choosing the recent key from fetching its
/// columns for the word search, where ranking all hits would hide a rescan.
#[test]
fn recent_selection_and_one_search_hit_stay_bounded_as_older_hits_grow() {
    let mut options = options();
    options.fields = vec!["id".into()];
    let recent = compiled("since:2026-01-01T00:00:00Z", &options);
    let search = compiled("synthetic", &options);
    let hydrate = search.statements.hydrate(search.params.len()).unwrap();
    let [small, large] = [32, 256].map(|size| {
        let mut fixture = WriterArchive::new();
        // The last session starts at midnight, the others a minute apart.
        fixture.write_many(many_sessions(
            "/synthetic",
            size,
            2,
            size,
            1_767_225_630_000,
        ));
        fixture.writer.summarize().unwrap();
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        let conn = reader.conn().unwrap();
        let newest = format!("test:many-{}", size - 1);
        let (rows, selection) =
            crate::fixture::steps(conn, |_| reader.query_rows(&recent).unwrap());
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["id"], newest);

        let mut params = search.params.clone();
        params.push(SqlValue::Text(
            serde_json::json!([rows[0]["_pk"]]).to_string(),
        ));
        let (hit, hydration) =
            crate::fixture::steps(conn, |_| reader.query(&hydrate, &params).unwrap());
        assert_eq!(hit.len(), 1);
        assert_eq!(hit[0]["id"], newest);
        let (all, full) = crate::fixture::steps(conn, |_| reader.query_rows(&search).unwrap());
        assert_eq!(all.len(), size);
        [selection, hydration, full]
    });
    // Allow 20% variation for each lookup against eight times as many hits.
    for (i, phase) in ["since", "hydrate"].iter().enumerate() {
        assert!(
            small[i] > 0 && large[i] <= small[i] + small[i] / 5,
            "{phase}: {small:?} -> {large:?}"
        );
    }
    assert!(
        large[2] > 4 * small[2],
        "full search: {small:?} -> {large:?}"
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

/// Every session reads two files and edits one of them.
fn editing_sessions(size: u64) -> Vec<(Session, Vec<Message>)> {
    use polylogue_model::ToolAction::{FileEdit, FileRead};
    let mut sessions = many_sessions("/synthetic", size as usize, 2, 0, LAST);
    for (n, (_, messages)) in sessions.iter_mut().enumerate() {
        let calls = [(FileRead, "a.rs"), (FileRead, "b.rs"), (FileEdit, "a.rs")];
        messages[1].blocks = calls
            .into_iter()
            .enumerate()
            .map(|(call, (action, file))| Block::ToolCall {
                written_text: None,
                run_by_script: false,
                call_id: Some(format!("call-{n}-{call}")),
                tool: Some("editor".into()),
                action,
                input: Value::Null,
                command: None,
                path: Some(format!("/synthetic/{n}/{file}")),
            })
            .collect();
    }
    sessions
}

/// The files of one session and their count, from a program `change`s.
fn check_files(
    size: u64,
    work: &mut Work,
    selection: &str,
    change: impl Fn(&mut crate::query::Program),
) {
    let mut fixture = WriterArchive::new();
    fixture.write_many(editing_sessions(size));
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let mut options = options();
    options.fields = ["path", "reads", "edits"].map(String::from).to_vec();
    options.page_size = Some(PAGE);
    let mut program = crate::query::compile(selection, &options).unwrap();
    change(&mut program);
    let ((rows, count), steps) = work.measure(|| {
        crate::fixture::steps(reader.conn().unwrap(), |_| {
            (
                page(&reader, &program, None),
                reader.query_count(&program).unwrap(),
            )
        })
    });
    work.count(STEPS, steps);
    let mut found: Vec<_> = rows
        .iter()
        .map(|row| {
            (
                row["path"].as_str().unwrap().to_owned(),
                row["reads"].as_i64().unwrap(),
                row["edits"].as_i64().unwrap(),
            )
        })
        .collect();
    found.sort();
    let files = [
        ("/synthetic/3/a.rs".to_owned(), 1, 1),
        ("/synthetic/3/b.rs".to_owned(), 1, 0),
    ];
    work.answer(&(found, count), &(files.to_vec(), Some((2, 0))));
}

#[test]
fn the_files_of_one_session_or_directory() {
    const ONE: &str = "files where session:test:many-3";
    // The condition stands on the rows as well, so the answer stays right
    // when every call of the archive is grouped first.
    let group_everything = |statement: &mut String| {
        let start = statement.find(" AND ft.").unwrap();
        let end = start + statement[start..].find(" GROUP BY ft.").unwrap();
        statement.replace_range(start..end, "");
    };
    // `session:` names the session, a related field its row, a path the calls.
    for (name, selection) in [
        ("query.files-session", ONE),
        (
            "query.files-session-id",
            "files where session.id:test:many-3",
        ),
        ("query.files-path", "files where path:\"/synthetic/3/\""),
    ] {
        Family {
            name,
            size: "sessions in the archive",
            costs: &[(STEPS, Growth::Constant)],
        }
        .check(
            |size, work| check_files(size, work, selection, |_| {}),
            &[
                Control {
                    name: "groups the calls of every session to choose the rows",
                    fails: Fails::Grows(STEPS),
                    run: &|size, work| {
                        check_files(size, work, selection, |program| {
                            group_everything(&mut program.statements.selected);
                        });
                    },
                },
                Control {
                    name: "groups the calls of every session to read the page",
                    fails: Fails::Grows(STEPS),
                    run: &|size, work| {
                        check_files(size, work, selection, |program| {
                            group_everything(program.statements.hydration.as_mut().unwrap());
                        });
                    },
                },
                Control {
                    name: "lists another session's files",
                    fails: Fails::Answers,
                    run: &|size, work| {
                        check_files(size, work, "files where session:test:many-4", |_| {});
                    },
                },
            ],
        );
    }
}

#[test]
fn repeating_a_prepared_page() {
    let run = |repeats: u64, work: &mut Work, passes: u64, stale: bool| {
        let mut fixture = WriterArchive::new();
        fixture.write_many(many_sessions("/synthetic", 20, 2, 0, LAST));
        fixture.writer.summarize().unwrap();
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        let mut opts = options();
        opts.fields = vec!["id".into()];
        opts.page_size = Some(PAGE);
        let program = crate::query::compile("sessions", &opts).unwrap();
        let first = page(&reader, &program, None);
        let after: Vec<_> = program
            .order
            .iter()
            .map(|key| first.last().unwrap()[&key.column].clone())
            .collect();
        let expected: Vec<_> = (0..PAGE).rev().map(|n| format!("test:many-{n}")).collect();
        let read = || page(&reader, &program, (!stale).then_some(after.as_slice()));
        for _ in 0..repeats {
            let (rows, steps) = work.measure(|| {
                crate::fixture::steps(reader.conn().unwrap(), |_| {
                    for _ in 1..passes {
                        read();
                    }
                    read()
                })
            });
            work.count(STEPS, steps);
            let found: Vec<_> = rows.iter().map(|row| row["id"].as_str().unwrap()).collect();
            work.answer(&found, &expected);
        }
    };
    Family {
        name: "query.repeat",
        size: "requests on one connection",
        costs: &[(STEPS, Growth::Linear)],
    }
    .check(
        |n, w| run(n, w, 1, false),
        &[
            Control {
                name: "executes twice per request",
                fails: Fails::CostsMore(STEPS),
                run: &|n, w| run(n, w, 2, false),
            },
            Control {
                name: "forgets the cursor",
                fails: Fails::Answers,
                run: &|n, w| run(n, w, 1, true),
            },
        ],
    );
}

/// `size` answered calls of a common tool months ago, and one in the period.
fn check_tool_period(size: u64, work: &mut Work, change: impl Fn(&mut String)) {
    use crate::fixture::query_archives::call_block;
    let session = |id: &str, calls: u64, from: i64| {
        let said = |n: u64, role, block| {
            let at = from + n as i64;
            message_in(id, &format!("{id}-{n}"), role, at, vec![block])
        };
        let messages = (0..calls)
            .flat_map(|n| {
                let call = format!("{id}-call-{n}");
                [
                    said(
                        2 * n,
                        Role::Assistant,
                        call_block(&call, "Bash", None, None),
                    ),
                    said(
                        2 * n + 1,
                        Role::User,
                        result_block(&call, ToolOutcome::Ok, "ok"),
                    ),
                ]
            })
            .collect();
        let id = polylogue_model::SessionId::parse(id).unwrap();
        (
            Session::new(id, polylogue_model::SessionKind::Main),
            messages,
        )
    };
    let mut fixture = WriterArchive::new();
    fixture.write_many(vec![
        session("test:old", size, LAST - 90 * 86_400_000),
        session("test:new", 1, LAST - 1_000),
    ]);
    fixture.writer.summarize().unwrap();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let selection = "tool_calls where tool:Bash since:2026-05-01 | count";
    let mut program = crate::query::compile(selection, &options()).unwrap();
    change(&mut program.statements.selected);
    let (mut rows, steps) = work.measure(|| {
        crate::fixture::steps(reader.conn().unwrap(), |_| {
            reader.query_rows(&program).unwrap()
        })
    });
    work.count(STEPS, steps);
    for row in &mut rows {
        present(&program, row).unwrap();
    }
    work.answer(&rows, &vec![serde_json::json!({"count": 1})]);
}

#[test]
fn a_common_tool_over_a_short_period_leaves_its_history_alone() {
    Family {
        name: "query.tool_period",
        size: "earlier calls of the tool",
        costs: &[(STEPS, Growth::Constant)],
    }
    .check(
        |size, work| check_tool_period(size, work, |_| {}),
        &[Control {
            name: "reads every session that ever used the tool",
            fails: Fails::Grows(STEPS),
            run: &|size, work| {
                check_tool_period(size, work, |statement| {
                    let condition = " AND NOT s.ended";
                    assert!(statement.contains(condition));
                    *statement = statement.replace(condition, "");
                });
            },
        }],
    );
}

/// Only one annotation changed since the cursor. The other sessions
/// should cost no more than looking up its target by ID.
#[test]
fn moved_session_checks_seek_changed_keys() {
    let measure = |size| {
        let mut fixture = WriterArchive::new();
        fixture.write_many(many_sessions("/synthetic", size, 1, 0, LAST));
        fixture.note("hidden", None, None, "session:test:many-0");
        let pool = fixture.reads().unwrap();
        let reader = pool.reader().unwrap();
        let (keys, steps) = crate::fixture::steps(reader.conn().unwrap(), |_| {
            reader.changed_session_keys(i64::MAX, 0).unwrap()
        });
        assert_eq!(keys.len(), 1);
        assert!(
            reader
                .changed_session_keys(i64::MAX, i64::MAX)
                .unwrap()
                .is_empty()
        );
        steps
    };
    let small = measure(16);
    let large = measure(512);
    assert!(large < small + 256, "{small} -> {large}");
}
