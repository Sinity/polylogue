//! What a live step costs the index writer as the session before it grows:
//! an appended prompt, a prompt stated again with other words at the start,
//! in the middle or at the end, and an append that is rolled back and
//! stored again (docs/testing.md).
//!
//! Before an append, the text of every earlier prompt is made unreadable,
//! so a step that decodes one fails. An edit reads them: its summaries go on
//! from the last state stored before the changed row (docs/measures.md).
use super::*;
use crate::fixture::changes::PreparedBatch;
use crate::fixture::writer::{batch, row};
use polylogue_growth::{Control, Fails, Family, Growth, Work};
use serde_json::json;

const STEPS: &str = "sqlite_steps";
const FOLDED: &str = "rows_folded";
const PAGES: &str = "pages_read";
const COSTS: &[(&str, Growth)] = &[
    (STEPS, Growth::Constant),
    (FOLDED, Growth::Constant),
    (PAGES, Growth::Constant),
];

const LINEAR: &[(&str, Growth)] = &[
    (STEPS, Growth::Linear),
    (FOLDED, Growth::Linear),
    (PAGES, Growth::Linear),
];

fn prompt(n: u64, text: &str) -> Vec<Message> {
    let n = u32::try_from(n).unwrap();
    prose("s", n, 1_000 + i64::from(n) * 20, text)
}

/// A session of `length` prompts, read by a writer that has only just
/// started. No text in it can be decoded unless it is `readable`.
fn session(length: u64, readable: bool) -> WriterArchive {
    crate::activity::enable_writer_profile();
    let mut w = WriterArchive::new();
    w.write(
        "s",
        (0..length).flat_map(|n| prompt(n, "a question")).collect(),
    );
    w.writer.finish_search().unwrap();
    if !readable {
        let index = w.archive.index_db();
        let conn = crate::archive::open_write(&index, crate::archive::cache::SETUP).unwrap();
        crate::content::poison_bodies(&conn, "block", "1", []).unwrap();
    }
    w.restart();
    w
}

const COUNTERS: [&str; 6] = [
    STEPS,
    FOLDED,
    PAGES,
    "sql_calls",
    "rows_changed",
    "rows_returned",
];

/// The writer's costs so far, in the order of [`COUNTERS`].
fn done(w: &WriterArchive) -> [u64; 6] {
    // The writer adds up the pages it read when it takes its next request.
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let profile = crate::activity::writer_profile();
    let folded = crate::summary::rows_summarized();
    [
        profile.vm_steps,
        folded,
        profile.pages_read,
        profile.statements.iter().map(|s| s.executions).sum(),
        profile.statements.iter().map(|s| s.rows_changed).sum(),
        profile.statements.iter().map(|s| s.rows_returned).sum(),
    ]
}

/// Counts what the writer does for `step` and its summaries.
fn count(w: &mut WriterArchive, work: &mut Work, step: impl FnOnce(&mut WriterArchive)) {
    w.writer.summarize().unwrap();
    let before = done(w);
    w.check_after(|w| {
        work.measure(|| {
            step(w);
            w.writer.summarize().unwrap();
        });
    });
    record(work, before, done(w));
}

fn record(work: &mut Work, before: [u64; 6], after: [u64; 6]) {
    for (at, cost) in COUNTERS.into_iter().enumerate() {
        work.count(cost, after[at] - before[at]);
    }
}

/// Counts what the writer does for `step` and its summaries, then checks
/// that the session holds `length` prompts in order, the one at `changed`
/// reading `text`.
fn check(
    w: &mut WriterArchive,
    work: &mut Work,
    (length, changed, text): (u64, u64, &str),
    step: impl FnOnce(&mut WriterArchive),
) {
    count(w, work, step);
    let ids = w.rows("SELECT id FROM message ORDER BY at, pk");
    let expected: Vec<_> = (0..length)
        .map(|n| json!({"id": format!("claude-code:s-p{n}")}))
        .collect();
    work.answer(&ids, &expected);
    let pool = w.reads().unwrap();
    let conn = pool.reader().unwrap();
    let block: i64 = conn
        .conn()
        .unwrap()
        .query_row(
            "SELECT b.pk FROM block b JOIN message m ON m.pk=b.message_pk WHERE m.id=?1",
            [format!("claude-code:s-p{changed}")],
            |r| r.get(0),
        )
        .unwrap();
    let block = crate::ordered_blocks::one(conn.conn().unwrap(), block).unwrap();
    work.answer(&block, &Block::Text { text: text.into() });
}

/// States every prompt of the session again before the step itself.
fn whole_again(w: &mut WriterArchive, length: u64) {
    w.write_snapshot(
        "s",
        (0..length).flat_map(|n| prompt(n, "a question!")).collect(),
    );
}

const WHOLE: &str = "states the whole session again";

/// What one appended prompt takes.
fn family(name: &'static str) -> Family<'static> {
    Family {
        name,
        size: "earlier prompts",
        costs: COSTS,
    }
}

#[test]
fn an_appended_prompt() {
    let run = |size, work: &mut Work, step: &dyn Fn(&mut WriterArchive)| {
        check(
            &mut session(size, false),
            work,
            (size + 1, size, "one more question"),
            |w| step(w),
        );
    };
    // The fixture's check of the summaries would read the earlier prompts.
    let append = |size| {
        move |w: &mut WriterArchive| w.write_underived("s", prompt(size, "one more question"))
    };
    family("writer.append").check(
        |size, work| run(size, work, &append(size)),
        &[
            Control {
                name: WHOLE,
                fails: Fails::Grows(STEPS),
                run: &|size, work| {
                    run(size, work, &|w| {
                        whole_again(w, size);
                        append(size)(w);
                    });
                },
            },
            Control {
                name: "stores other words",
                fails: Fails::Answers,
                run: &|size, work| {
                    run(size, work, &|w| {
                        w.write_underived("s", prompt(size, "one more"));
                    });
                },
            },
        ],
    );
}

/// The most rows an edit of the prompt at `place` has the summaries read:
/// what follows it, and what lies between it and the stored state before
/// it. States lie 512 rows apart within the last 4,096 rows. Of those before
/// them only the ones at 512 times a power of two stay, so at most half the
/// rows before the edit are read again.
fn rows_at_most(length: u64, place: u64) -> u64 {
    let rest = length - place;
    let again = if rest + 512 <= 4_096 {
        512
    } else {
        512.max(place / 2)
    };
    rest + again
}

/// Checks a prompt stated again at the place `at` gives for a length. Its
/// summaries read the rows from the stored state before it.
fn edited(name: &'static str, at: fn(u64) -> u64) {
    let run = |size, work: &mut Work, whole: bool| {
        let place = at(size);
        check(
            &mut session(size, true),
            work,
            (size, place, "another question"),
            |w| {
                if whole {
                    whole_again(w, size);
                }
                let before = crate::summary::rows_summarized();
                w.write_snapshot_at("s", place, prompt(place, "another question"));
                let read = crate::summary::rows_summarized() - before;
                assert!(
                    whole || read <= rows_at_most(size, place),
                    "{read} rows read for prompt {place} of {size}"
                );
            },
        );
    };
    Family {
        costs: LINEAR,
        ..family(name)
    }
    .check(
        |size, work| run(size, work, false),
        &[Control {
            name: WHOLE,
            fails: Fails::CostsMore(STEPS),
            run: &|size, work| run(size, work, true),
        }],
    );
}

#[test]
fn the_first_prompt_edited() {
    edited("writer.edit-first", |_| 0);
}

#[test]
fn the_middle_prompt_edited() {
    edited("writer.edit-middle", |length| length / 2);
}

#[test]
fn the_last_prompt_edited() {
    edited("writer.edit-last", |length| length - 1);
}

/// The rows an edit of the prompt at `place` in a long session has the
/// summaries read, with the states stored for them or without.
fn rows_for_an_edit(length: u64, place: u64, states: bool) -> u64 {
    let mut w = session(length, true);
    w.writer.summarize().unwrap();
    if !states {
        let index = w.archive.index_db();
        let conn = crate::archive::open_write(&index, crate::archive::cache::SETUP).unwrap();
        assert!(conn.execute("DELETE FROM summary_resume", []).unwrap() > 0);
        drop(conn);
        w.restart();
    }
    let before = crate::summary::rows_summarized();
    w.write_snapshot_at("s", place, prompt(place, "another question"));
    w.writer.summarize().unwrap();
    crate::summary::rows_summarized() - before
}

/// In a session longer than the states lie apart, an edit reads what follows
/// it and never the whole. Without the states it does, and the bound says so.
#[test]
fn an_edit_reads_the_rest_and_not_the_whole_session() {
    for (length, place) in [(3_000, 1_500), (3_000, 2_999), (6_000, 1_900)] {
        let rest = length - place;
        let bound = rows_at_most(length, place);
        let read = rows_for_an_edit(length, place, true);
        assert!((rest..=bound).contains(&read), "{read} rows for {place}");
        let read = rows_for_an_edit(length, place, false);
        assert!(read > bound, "{read} rows for {place} without states");
    }
}

/// The step fails after its rows are written, so all of them are rolled
/// back. The same reading is stored again.
#[test]
fn an_append_rolled_back_and_stored_again() {
    let run = |size: u64, work: &mut Work, whole: bool| {
        check(
            &mut session(size, false),
            work,
            (size + 1, size, "one more question"),
            |w| {
                let message = prompt(size, "one more question").pop().unwrap();
                let reading = batch("append", Route::Live, 0, vec![row(0, message)], &["s"]);
                let (_, parse) = w.commit_reading(reading, &[b'x'; 100]).unwrap();
                let store = || {
                    let group = vec![PreparedBatch::new(parse.clone(), vec![])];
                    w.writer.store_group(group).unwrap().pop().unwrap()
                };
                crate::fault::arm("write.index_commit", "", crate::fault::Action::Fail, 0, 1);
                let failed = store().unwrap_err().to_string();
                crate::fault::clear();
                assert!(failed.contains("write.index_commit"), "{failed}");
                store().unwrap();
                if whole {
                    whole_again(w, size);
                }
            },
        );
    };
    family("writer.append-repeated").check(
        |size, work| run(size, work, false),
        &[Control {
            name: WHOLE,
            fails: Fails::Grows(STEPS),
            run: &|size, work| run(size, work, true),
        }],
    );
}

/// Every message of `session` with the history it copied, as a reader sees
/// it.
fn transcript(w: &WriterArchive, session: &str) -> Vec<(String, String)> {
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let id = crate::fixture::writer::sid(session);
    let messages = reader.messages(&id, true).unwrap();
    messages
        .iter()
        .map(|message| (message.id.to_string(), message.text()))
        .collect()
}

/// A run of prompts in a session is stated again with other words. The
/// answer is the transcript of an archive that only ever saw the result.
#[test]
fn a_transcript_after_more_of_it_changed() {
    // A change of more prompts takes a longer session, never a smaller size.
    let length = |size: u64| size.max(1_000);
    let first = |size: u64| (length(size) - size) / 2;
    let text = |n: u64, size: u64| {
        if (first(size)..first(size) + size).contains(&n) {
            "another question"
        } else {
            "a question"
        }
    };
    let linear = Family {
        name: "transcript.changed",
        size: "prompts changed, of 1,000 or as many as change",
        costs: LINEAR,
    };
    let run = |size: u64, work: &mut Work, missed: u64, whole: bool| {
        crate::activity::enable_writer_profile();
        let mut w = WriterArchive::new();
        let all = |of: &dyn Fn(u64) -> &'static str| {
            (0..length(size)).flat_map(|n| prompt(n, of(n))).collect()
        };
        w.write("s", all(&|_| "a question"));
        w.restart();
        count(&mut w, work, |w| {
            if whole {
                w.write_snapshot("s", all(&|n| text(n, size)));
                return;
            }
            let from = first(size) + missed;
            let changed = (from..first(size) + size).flat_map(|n| prompt(n, "another question"));
            w.write_snapshot_at("s", from, changed.collect());
        });
        let mut fresh = WriterArchive::new();
        fresh.write("s", all(&|n| text(n, size)));
        work.answer(&transcript(&w, "s"), &transcript(&fresh, "s"));
    };
    linear.check(
        |size, work| run(size, work, 0, false),
        &[
            Control {
                name: "misses the first change",
                fails: Fails::Answers,
                run: &|size, work| run(size, work, 1, false),
            },
            Control {
                name: "states every prompt again, changed or not",
                fails: Fails::CostsMore(STEPS),
                run: &|size, work| run(size, work, 0, true),
            },
        ],
    );
}

/// Sessions resumed from one parent each hold copies of its prompts. The
/// parent goes on: none of them shows that, and it costs no more with many.
#[test]
fn a_parent_that_goes_on_after_many_resumed_it() {
    let run = |size: u64, work: &mut Work, again: bool| {
        crate::activity::enable_writer_profile();
        let mut w = WriterArchive::new();
        let shared = || (0..3).flat_map(|n| prompt(n, "a question"));
        w.write("s", shared().collect());
        let child = |n: u64| {
            let own = prose(&format!("r{n}"), 0, 500_000, "its own question");
            shared().chain(own).collect::<Vec<_>>()
        };
        // Together: the fixture checks the whole index after each write.
        let resumed = (0..size).map(|n| {
            let id = crate::fixture::writer::sid(&format!("r{n}"));
            let session = polylogue_model::Session::new(id, polylogue_model::SessionKind::Main);
            (session, child(n))
        });
        w.write_many(resumed.collect());
        w.writer.summarize().unwrap();
        w.restart();
        count(&mut w, work, |w| {
            w.write("s", prompt(3, "one more question"));
            if again {
                for n in 0..size / 10 {
                    w.write_snapshot(&format!("r{n}"), child(n));
                }
            }
        });
        let said = |own: (&str, &str)| {
            (0..3)
                .map(|n| (format!("claude-code:s-p{n}"), "a question".to_owned()))
                .chain([(own.0.to_owned(), own.1.to_owned())])
                .collect::<Vec<_>>()
        };
        let last = size - 1;
        work.answer(
            &transcript(&w, "s"),
            &said(("claude-code:s-p3", "one more question")),
        );
        work.answer(
            &transcript(&w, &format!("r{last}")),
            &said((&format!("claude-code:r{last}-p0"), "its own question")),
        );
    };
    Family {
        size: "sessions resumed from it",
        ..family("transcript.fan-out")
    }
    .check(
        |size, work| run(size, work, false),
        &[Control {
            name: "states every tenth resumed session again",
            fails: Fails::Grows(STEPS),
            run: &|size, work| run(size, work, true),
        }],
    );
}

/// The prompts `from..to` of `s`, each answering the one before.
fn chained(from: u64, to: u64) -> Vec<Message> {
    let mut prompts: Vec<_> = (from..to).flat_map(|n| prompt(n, "a question")).collect();
    for (n, prompt) in (from..to).zip(&mut prompts) {
        let before = n.checked_sub(1);
        prompt.parent = before.map(|n| MessageId::parse(&format!("claude-code:s-p{n}")).unwrap());
    }
    prompts
}

const SHARED: u64 = 5;

// Keep one real cross-session parent lookup even in a long chain. The main
// session wins placement but omits the second prompt's parent. Every other
// session can supply it. The length and fan-out families therefore exercise
// both a borrowed parent and the owner's unambiguous parents.
fn origin(shared: u64) -> Vec<Message> {
    let mut messages = chained(0, shared);
    messages[1].parent = None;
    messages
}

fn reply(n: u64) -> polylogue_model::Session {
    polylogue_model::Session::new(
        crate::fixture::writer::sid(&format!("r{n}")),
        polylogue_model::SessionKind::Subagent,
    )
}

/// The session `r{n}`, which goes on from the shared prompts: its file states
/// them as its own, then one more.
fn sharing(n: u64, shared: u64) -> (polylogue_model::Session, Vec<Message>) {
    let name = format!("r{n}");
    let session = reply(n);
    let mut own = prose(&name, 0, 500_000 + n as i64, "its own question");
    own[0].parent = Some(MessageId::parse(&format!("claude-code:s-p{}", shared - 1)).unwrap());
    let mut messages: Vec<_> = chained(0, shared).into_iter().chain(own).collect();
    for message in &mut messages {
        message.session = session.id.clone();
    }
    (session, messages)
}

/// An archive where `size` sessions state the prompts of `s`, read by a
/// writer that has only just started.
fn shared_by(size: u64, shared: u64) -> WriterArchive {
    crate::activity::enable_writer_profile();
    let mut w = WriterArchive::new();
    w.write("s", origin(shared));
    // Together: the fixture checks the whole index after each write.
    w.write_many((0..size).map(|n| sharing(n, shared)).collect());
    w.writer.summarize().unwrap();
    w.restart();
    w
}

const SHARED_COSTS: &[(&str, Growth)] = &[
    (STEPS, Growth::Linear),
    (FOLDED, Growth::Constant),
    (PAGES, Growth::Linear),
];

/// Many sessions state the same messages, and no file says where it has them
/// from. One shared prompt borrows a parent, so composition still has to
/// ask which sessions state that parent. Each shared message is shown once
/// (docs/sessions.md).
#[test]
fn a_prompt_after_messages_that_many_sessions_state() {
    let run = |size: u64, work: &mut Work, per_statement: bool| {
        let mut w = shared_by(size, SHARED);
        count(&mut w, work, |w| {
            w.write_from_underived("input-r0", reply(0), another_question())
        });
        if per_statement {
            // The former lookup, once for each session offering a parent
            // instead of one set of sessions for the parent ID.
            let conn = crate::archive::open_read(&w.archive.index_db()).unwrap();
            let mut query = conn
                .prepare(
                    "SELECT EXISTS(SELECT 1 FROM message_parse
                     WHERE message_id=?1 AND session_id=?2)",
                )
                .unwrap();
            work.measure(|| {
                for n in 0..size {
                    let present: bool = query
                        .query_row(["claude-code:s-p0", &format!("claude-code:r{n}")], |row| {
                            row.get(0)
                        })
                        .unwrap();
                    assert!(present);
                }
            });
            work.count(
                STEPS,
                u64::try_from(query.get_status(rusqlite::StatementStatus::VmStep)).unwrap(),
            );
        }
        let read: Vec<_> = transcript(&w, "r0").into_iter().map(|(id, _)| id).collect();
        work.answer(&read, &vec!["claude-code:r0-p0", "claude-code:r0-p1"]);
        let shared = w.rows("SELECT id FROM message WHERE id GLOB 'claude-code:s-p*' ORDER BY id");
        let once: Vec<_> = (0..SHARED)
            .map(|n| json!({"id": format!("claude-code:s-p{n}")}))
            .collect();
        work.answer(&shared, &once);
        work.answer(
            &w.rows("SELECT parent_id FROM message WHERE id='claude-code:s-p1'"),
            &vec![json!({"parent_id": "claude-code:s-p0"})],
        );
    };
    FAN_OUT.check(
        |size, work| run(size, work, false),
        &[Control {
            name: "ask whether the parent is present once per statement",
            fails: Fails::Grows(STEPS),
            run: &|size, work| run(size, work, true),
        }],
    );
}

const FAN_OUT: Family<'static> = Family {
    name: "writer.shared-messages",
    size: "sessions that state them",
    costs: SHARED_COSTS,
};

fn another_question() -> Vec<Message> {
    let mut next = prose("r0", 1, 600_001, "one more question");
    next[0].parent = Some(MessageId::parse("claude-code:r0-p0").unwrap());
    next
}

fn shared_append(sessions: u64, shared: u64, work: &mut Work, revisit: bool) {
    let mut w = shared_by(sessions, shared);
    if revisit {
        rusqlite::Connection::open(w.archive.index_db())
            .unwrap()
            .execute(
                "UPDATE message_parse SET apart=1 WHERE session_id='claude-code:r0' AND apart=2",
                [],
            )
            .unwrap();
    }
    count(&mut w, work, |w| {
        w.write_from_underived("input-r0", reply(0), another_question())
    });
    // Build the same transcripts without exposing any intermediate
    // projections. Compare the full messages, including parent and order.
    let mut fresh = WriterArchive::unread();
    fresh.write("s", origin(shared));
    fresh.write_many(
        (0..sessions)
            .map(|n| {
                let (session, mut messages) = sharing(n, shared);
                if n == 0 {
                    messages.extend(another_question());
                }
                (session, messages)
            })
            .collect(),
    );
    fresh.writer.index_filled();
    fresh.writer.summarize().unwrap();
    let live = w.reads().unwrap();
    let filled = fresh.reads().unwrap();
    let a = live.reader().unwrap();
    let b = filled.reader().unwrap();
    for name in std::iter::once("s".to_owned()).chain((0..sessions).map(|n| format!("r{n}"))) {
        let id = crate::fixture::writer::sid(&name);
        work.answer(
            &a.messages(&id, true).unwrap(),
            &b.messages(&id, true).unwrap(),
        );
        work.answer(
            &a.shown_elsewhere(&id).unwrap(),
            &b.shown_elsewhere(&id).unwrap(),
        );
    }
}

const LENGTH: Family<'static> = Family {
    name: "writer.shared-prefix-length",
    size: "messages also stated by other sessions",
    costs: COSTS,
};

#[test]
fn a_prompt_after_a_long_shared_prefix() {
    LENGTH.check(
        |size, work| shared_append(6, size, work, false),
        &[Control {
            name: "recompose every shared message",
            fails: Fails::Grows(STEPS),
            run: &|size, work| shared_append(6, size, work, true),
        }],
    );
}

#[test]
#[ignore = "large synthetic populations for both axes"]
fn a_prompt_at_the_limits_of_sharing() {
    let by_sessions = FAN_OUT.measure(&[10, 100, 1_000, 3_400], |size, work| {
        shared_append(size, 40, work, false)
    });
    println!("{by_sessions}");
    assert!(by_sessions.problems.is_empty(), "{by_sessions}");
    let by_length = LENGTH.measure(&[40, 200, 2_000], |size, work| {
        shared_append(60, size, work, false)
    });
    println!("{by_length}");
    assert!(by_length.problems.is_empty(), "{by_length}");
}

#[test]
fn equal_prompt_occurrences_survive_a_retransmission() {
    let run = |size: u64, work: &mut Work, passes, change: fn(&mut Vec<(String, String)>)| {
        crate::activity::enable_writer_profile();
        let mut w = WriterArchive::new();
        let prompts = || {
            (0..size)
                .flat_map(|n| prompt(n, "again"))
                .collect::<Vec<_>>()
        };
        w.write("s", prompts());
        w.restart();
        count(&mut w, work, |w| {
            for _ in 0..passes {
                w.write("s", prompts());
            }
        });
        let mut found = transcript(&w, "s");
        change(&mut found);
        let expected = (0..size)
            .map(|n| (format!("claude-code:s-p{n}"), "again".to_owned()))
            .collect::<Vec<_>>();
        work.answer(&found, &expected);
    };
    Family {
        name: "writer.occurrences",
        size: "distinct prompts with equal bodies",
        costs: &[(STEPS, Growth::Linear)],
    }
    .check(
        |n, w| run(n, w, 1, |_| {}),
        &[
            Control {
                name: "replays the batch three times",
                fails: Fails::CostsMore(STEPS),
                run: &|n, w| run(n, w, 3, |_| {}),
            },
            Control {
                name: "folds equal bodies",
                fails: Fails::Answers,
                run: &|n, w| run(n, w, 1, |rows| rows.dedup_by(|a, b| a.1 == b.1)),
            },
            Control {
                name: "repeats an earlier ID in place of its neighbor",
                fails: Fails::Answers,
                run: &|n, w| run(n, w, 1, |rows| rows[1].0 = rows[0].0.clone()),
            },
        ],
    );
}

/// Append beside a reader checking status, search and parent membership
/// from the same snapshot. Fill changes the parent midway through the child.
#[test]
fn linked_session_under_readers() {
    use crate::fixture::writer::sid;
    use crate::writer::tests::whole_session_memory::peak_growth;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    crate::activity::enable_writer_profile();
    let run = |size: u64, sample: &mut Work, extra: u32, omit: bool| {
        let length = u32::try_from(size).unwrap();
        let mut w = WriterArchive::new();
        w.write("parent", prose("parent", 0, 100, "walrus"));
        w.writer.finish_search().unwrap();
        let pool = w.reads().unwrap();
        let (stop, stopping) = mpsc::channel();
        let (ready, first_read) = mpsc::sync_channel(0);
        let readers = std::thread::spawn(move || {
            let mut reads = 0;
            let mut final_read = false;
            loop {
                {
                    let reader = pool.reader().unwrap();
                    reader.status().unwrap();
                    let conn = reader.conn().unwrap();
                    let hits: i64 = conn
                        .query_row("SELECT count(*) FROM prose('\"walrus\"')", [], |r| r.get(0))
                        .unwrap();
                    assert_eq!(hits, 1);
                    let count: i64 = conn
                        .query_row(
                            "SELECT count(*) FROM message m JOIN session s ON s.pk=m.session_pk
                         WHERE s.id='claude-code:parent'",
                            [],
                            |r| r.get(0),
                        )
                        .unwrap();
                    let entries = reader.item_index(&sid("parent")).unwrap().unwrap().entries;
                    assert_eq!(entries.len(), 2 * count as usize);
                    if reads == 0 {
                        assert_eq!(count, 1);
                        ready.send(()).unwrap();
                    }
                    reads += 1;
                    if final_read {
                        assert_eq!(count, 2);
                        return reads;
                    }
                }
                final_read = !matches!(
                    stopping.recv_timeout(Duration::from_millis(10)),
                    Err(mpsc::RecvTimeoutError::Timeout)
                );
            }
        });
        first_read.recv().unwrap();
        let initial_pages = done(&w)[2];
        let started = Instant::now();
        let mut previous = Some(MessageId::parse("claude-code:parent-p0").unwrap());
        let fill_peak = peak_growth(|| {
            for half in [0..length / 2, length / 2..length] {
                let end = half.end;
                for start in half.step_by(5000) {
                    let mut messages = Vec::new();
                    for n in start..end.min(start.saturating_add(5000)) {
                        let mut m = prose("s", n, 1000 + i64::from(n), "question")
                            .pop()
                            .unwrap();
                        m.parent = previous.take();
                        previous = Some(m.id.clone());
                        messages.push(m);
                    }
                    if start == 0 {
                        w.links = vec![link(LinkKind::Spawn, "claude-code:parent", SESSION)];
                    }
                    w.write_underived("s", messages);
                }
                if end == length / 2 {
                    w.write_underived("parent", prose("parent", 1, 200, "later"));
                }
            }
        });
        let settlement_peak = peak_growth(|| {
            w.writer.summarize().unwrap();
            w.writer.finish_search().unwrap();
        });
        let mut append_peak = 0;
        let fill = started.elapsed();
        let mut times = Vec::new();
        for n in 0..7 + extra - u32::from(omit) {
            let mut m = prose("s", length + n, 200_000 + i64::from(n), "question")
                .pop()
                .unwrap();
            m.parent = previous.take();
            previous = Some(m.id.clone());
            let from = u64::from(n) * 100;
            let append = batch("append", Route::Live, from, vec![row(from, m)], &["s"]);
            let before = done(&w);
            if n == 0 {
                sample.count("fill_pages_read", before[2] - initial_pages);
            }
            let start = Instant::now();
            append_peak = append_peak.max(peak_growth(|| {
                sample.measure(|| {
                    w.store_reading(append, Some(&[b'x'; 100])).unwrap();
                    w.writer.summarize().unwrap();
                    w.writer.finish_search().unwrap();
                })
            }));
            let elapsed = start.elapsed();
            let after = done(&w);
            record(sample, before, after);
            times.push((elapsed, after[0] - before[0], after[1] - before[1]));
        }
        stop.send(()).unwrap();
        let reads = readers.join().unwrap();
        let pool = w.reads().unwrap();
        let reader = pool.reader().unwrap();
        let status = reader.status().unwrap();
        assert_eq!((status.search_pending, status.summaries_pending), (0, 0));
        sample.answer(
            &status.totals.unwrap().messages,
            &(size + 9 + u64::from(extra)),
        );
        sample.count("reader_snapshots", reads);
        for (cost, bytes) in [
            ("writer_fill_peak_bytes", fill_peak),
            ("writer_settlement_peak_bytes", settlement_peak),
            ("writer_append_peak_bytes", append_peak),
        ] {
            sample.count(cost, bytes.try_into().unwrap());
        }
        sample.count(
            "fill_microseconds",
            u64::try_from(fill.as_micros()).unwrap(),
        );
        // A retained SQLite cache is outside the Rust allocator.
        if let Some(bytes) = w
            .archive
            .memory()
            .into_iter()
            .find(|part| part.name == "index writer page cache")
            .and_then(|part| part.used_bytes)
        {
            sample.count("index_writer_cache_bytes", bytes);
        }
        // This is the process high-water mark through this size, including
        // earlier sizes. A fresh process is needed for an isolated peak.
        if let Ok(status) = std::fs::read_to_string("/proc/self/status")
            && let Some(kib) = status.lines().find_map(|line| {
                line.strip_prefix("VmHWM:")?
                    .split_whitespace()
                    .next()?
                    .parse::<u64>()
                    .ok()
            })
        {
            sample.count("process_peak_kib", kib);
        }
        eprintln!(
            "linked {length}: writer peaks in bytes (fill, settlement, append) {fill_peak}/{settlement_peak}/{append_peak}, fill {fill:?}, {reads} reads, appends (time, VM steps, rows) {times:?}"
        );
    };
    Family {
        name: "writer.linked",
        size: "messages in a linked session",
        costs: &[(STEPS, Growth::Constant)],
    }
    .check(
        |n, w| run(n, w, 0, false),
        &[
            Control {
                name: "writes seven more prompts",
                fails: Fails::CostsMore(STEPS),
                run: &|n, w| run(n, w, 7, false),
            },
            Control {
                name: "loses the last append",
                fails: Fails::Answers,
                run: &|n, w| run(n, w, 0, true),
            },
        ],
    );
}

/// Compare otherwise identical published appends with and without the
/// admission index. The single-leaf tree moves only on a new minute.
#[test]
fn an_append_in_the_same_minute_writes_no_extra_index_pages() {
    use crate::fixture::writer::{SourceStep, seen};
    fn pages(index: bool, at: i64) -> (i64, i64) {
        let w = WriterArchive::new();
        let append = |from, time| {
            w.store_step(SourceStep {
                input: "busy",
                format: "claude-code",
                change: if from == 0 {
                    Change::First
                } else {
                    Change::Appended { from }
                },
                observation: Some(seen("host", "/busy.jsonl", time)),
                bytes: b"{}\n",
                length: from + 3,
            });
        };
        append(0, 60_001);
        let db = rusqlite::Connection::open(w.archive.index_db()).unwrap();
        if !index {
            db.execute_batch("DROP INDEX capture_newest").unwrap();
        }
        let busy: i64 = db
            .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |r| r.get(0))
            .unwrap();
        assert_eq!(busy, 0);
        append(3, at);
        let frames: i64 = db
            .query_row("PRAGMA wal_checkpoint(PASSIVE)", [], |r| r.get(1))
            .unwrap();
        assert!(frames > 0);
        let minute = db
            .query_row(
                "SELECT seen_at FROM catch_up_order WHERE input='busy'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        (frames, minute)
    }
    let baseline = pages(false, 119_999);
    assert_eq!(pages(true, 119_999), baseline);
    assert_eq!(baseline.1, 60_000);
    let next = pages(false, 120_000);
    assert_eq!(pages(true, 120_000), (next.0 + 1, 120_000));
}
