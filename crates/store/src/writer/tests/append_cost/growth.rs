//! What a live step costs the index writer as the session before it grows:
//! an appended prompt, a prompt stated again with other words at the start,
//! in the middle or at the end, and an append that is rolled back and
//! stored again (docs/testing.md).
//!
//! The text of every earlier prompt is made unreadable first, so a step
//! that decodes one fails.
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

fn prompt(n: u64, text: &str) -> Vec<Message> {
    let n = u32::try_from(n).unwrap();
    prose("s", n, 1_000 + i64::from(n) * 20, text)
}

/// A session of `length` prompts, read by a writer that has only just
/// started, none of whose texts can be decoded except the one at `readable`.
fn session(length: u64, readable: Option<u64>) -> WriterArchive {
    crate::activity::enable_writer_profile();
    let mut w = WriterArchive::new();
    w.write(
        "s",
        (0..length).flat_map(|n| prompt(n, "a question")).collect(),
    );
    w.writer.finish_search().unwrap();
    let readable = readable.map_or(-1, |n| w.message_pk(&format!("claude-code:s-p{n}")));
    let conn =
        crate::archive::open_write(&w.archive.index_db(), crate::archive::cache::SETUP).unwrap();
    crate::content::poison_bodies(&conn, "block", "message_pk<>?1", [readable]).unwrap();
    drop(conn);
    w.restart();
    w
}

/// The writer's costs so far, in the order of [`COSTS`].
fn done(w: &WriterArchive) -> [u64; 3] {
    // The writer adds up the pages it read when it takes its next request.
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let profile = crate::activity::writer_profile();
    let folded = crate::summary::rows_summarized();
    [profile.vm_steps, folded, profile.pages_read]
}

/// Counts what the writer does for `step` and its summaries.
fn count(w: &mut WriterArchive, work: &mut Work, step: impl FnOnce(&mut WriterArchive)) {
    w.writer.summarize().unwrap();
    let before = done(w);
    work.measure(|| {
        step(w);
        w.writer.summarize().unwrap();
    });
    let after = done(w);
    for (at, (cost, _)) in COSTS.iter().enumerate() {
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
            &mut session(size, None),
            work,
            (size + 1, size, "one more question"),
            |w| step(w),
        );
    };
    let append =
        |size| move |w: &mut WriterArchive| w.write("s", prompt(size, "one more question"));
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
                run: &|size, work| run(size, work, &|w| w.write("s", prompt(size, "one more"))),
            },
        ],
    );
}

/// Checks a prompt stated again at the place `at` gives for a length.
fn edited(name: &'static str, at: fn(u64) -> u64) {
    let run = |size, work: &mut Work, whole: bool| {
        let place = at(size);
        check(
            &mut session(size, Some(place)),
            work,
            (size, place, "another question"),
            |w| {
                if whole {
                    whole_again(w, size);
                }
                w.write_snapshot_at("s", place, prompt(place, "another question"));
            },
        );
    };
    family(name).check(
        |size, work| run(size, work, false),
        &[Control {
            name: WHOLE,
            fails: Fails::Grows(STEPS),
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

/// The step fails after its rows are written, so all of them are rolled
/// back. The same reading is stored again.
#[test]
fn an_append_rolled_back_and_stored_again() {
    let run = |size: u64, work: &mut Work, whole: bool| {
        check(
            &mut session(size, None),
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

/// A share of a session's prompts is stated again with other words. The
/// answer is the transcript of an archive that only ever saw the result.
#[test]
fn a_transcript_after_more_of_it_changed() {
    const LENGTH: u64 = 1_000;
    let text = |n: u64, size: u64| {
        if n % (LENGTH / size) == 0 {
            "another question"
        } else {
            "a question"
        }
    };
    let linear = Family {
        name: "transcript.changed",
        size: "prompts changed of 1,000",
        costs: &[
            (STEPS, Growth::Linear),
            (FOLDED, Growth::Linear),
            (PAGES, Growth::Linear),
        ],
    };
    let run = |size: u64, work: &mut Work, missed: u64, whole: bool| {
        // The larger sizes change every prompt there is.
        let size = size.min(LENGTH);
        crate::activity::enable_writer_profile();
        let mut w = WriterArchive::new();
        let all =
            |of: &dyn Fn(u64) -> &'static str| (0..LENGTH).flat_map(|n| prompt(n, of(n))).collect();
        w.write("s", all(&|_| "a question"));
        w.restart();
        count(&mut w, work, |w| {
            if whole {
                w.write_snapshot("s", all(&|n| text(n, size)));
                return;
            }
            let changed: Vec<_> = (missed..LENGTH)
                .filter(|n| text(*n, size) == "another question")
                .flat_map(|n| prompt(n, "another question"))
                .collect();
            w.write_snapshot("s", changed);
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
        for n in 0..size {
            w.write_underived(&format!("r{n}"), child(n));
        }
        w.writer.summarize().unwrap();
        w.restart();
        count(&mut w, work, |w| {
            w.write("s", prompt(3, "one more question"));
            if again {
                for n in 0..size {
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
            name: "states every resumed session again",
            fails: Fails::Grows(STEPS),
            run: &|size, work| run(size, work, true),
        }],
    );
}
