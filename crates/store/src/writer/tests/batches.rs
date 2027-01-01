//! The index writer's open batch (docs/architecture.md, index commits):
//! what a reader sees of it, what commits it, and what a batch that does
//! not commit leaves.
use super::*;
use crate::fault::{self, Action};
use crate::fixture::changes::PreparedBatch;
use std::collections::BTreeMap;
use std::time::Duration;

fn reading(w: &TestArchive, input: &str) -> (Batch, crate::staging::PreparedBytes) {
    let parse = batch(
        input,
        Route::Live,
        0,
        vec![row(0, text_message(input, input, Role::User, input, None))],
        &[input],
    );
    let bytes: Vec<u8> = input.bytes().cycle().take(100).collect();
    (parse, w.archive.prepare_bytes(bytes.as_slice()).unwrap())
}

fn group(w: &TestArchive, inputs: &[&str]) -> Vec<PreparedBatch> {
    w.commit_readings(inputs.iter().map(|input| reading(w, input)))
        .unwrap()
        .into_iter()
        .map(|(_, parse)| PreparedBatch::new(parse, vec![]))
        .collect()
}

/// Every message a reader sees, by session.
fn read(w: &TestArchive) -> BTreeMap<String, Vec<String>> {
    let conn = crate::archive::open_read(&w.archive.paths.index_db()).unwrap();
    let mut seen = BTreeMap::<String, Vec<String>>::new();
    let rows: Vec<(String, String)> = conn
        .prepare(
            "SELECT s.native_id, m.id FROM message m JOIN session s ON s.pk = m.session_pk
             ORDER BY s.native_id, m.session_order",
        )
        .unwrap()
        .query_map([], |r| <(String, String)>::try_from(r))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    for (session, message) in rows {
        seen.entry(session).or_default().push(message);
    }
    seen
}

/// Each session's commit number and each input's parsed length, as a
/// reader sees them.
fn positions(w: &TestArchive) -> (BTreeMap<String, i64>, BTreeMap<String, i64>) {
    let conn = crate::archive::open_read(&w.archive.paths.index_db()).unwrap();
    let pairs = |sql: &str| -> BTreeMap<String, i64> {
        conn.prepare(sql)
            .unwrap()
            .query_map([], |r| <(String, i64)>::try_from(r))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap()
    };
    (
        pairs("SELECT native_id, commit_number FROM session"),
        pairs(
            "SELECT i.id, p.parsed_length FROM parse_state p JOIN input_key i ON i.pk = p.input_pk",
        ),
    )
}

#[test]
fn archive_commit_returns_while_the_index_commit_is_held() {
    let w = test_archive();
    let sender = w.writer.sender();
    let (mut original, bytes) = reading(&w, "accepted-input");
    original.parse.clear();
    let original = vec![PreparedBatch::new(original, vec![bytes])];

    // In the same writer, hold the transaction of a different input.
    fault::arm("write.index_commit", "", Action::Hold, 0, 1);
    let release = fault::ReleaseOnDrop;
    let unrelated = sender
        .enqueue_group(group(&w, &["unrelated"]), Waits::Nobody)
        .unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(30)));
    let (sent, received) = std::sync::mpsc::sync_channel(1);
    let ready = std::thread::spawn(move || {
        sent.send(sender.archive().commit_batches(original))
            .unwrap()
    });
    let result = received.recv_timeout(Duration::from_secs(5));
    let index_was_held = fault::held();
    drop(release);
    ready.join().unwrap();

    let result = result
        .expect("the archive receipt waited for the unrelated index commit")
        .unwrap();
    assert!(index_was_held);
    assert!(result.position.inputs > 0);
    assert_eq!(result.outcome.len(), 1);
    let accepted = result.outcome.into_iter().next().unwrap().unwrap();
    assert_eq!(accepted.input, "accepted-input");
    let stored = w
        .archive
        .stored_chain(&accepted.input, accepted.chain, 100)
        .unwrap();
    assert_eq!(accepted.length, stored.length);
    unrelated.recv_timeout(Duration::from_secs(30)).unwrap();
    fault::clear();
}

#[test]
fn live_rows_ready_during_a_write_share_its_commit_but_never_cross_a_flush() {
    for barrier in [false, true] {
        let w = test_archive();
        let sender = w.writer.sender();
        let first = group(&w, &["first"]);
        let next = group(&w, &["next"]);
        assert!(w.writer.flush_rows().unwrap().errors.is_empty());
        let pages = facts().pages_written;
        let before = counted::BATCHES.get();
        fault::arm("write.index_commit", "", Action::Hold, 0, 1);
        let release = fault::ReleaseOnDrop;
        let one = sender.enqueue_group(first, Waits::Reader).unwrap();
        assert!(fault::wait_held_within(Duration::from_secs(30)));
        let (reply, flushed) = std::sync::mpsc::sync_channel(1);
        if barrier {
            w.writer
                .index
                .queue
                .send(IndexWriterMessage::Flush {
                    reply,
                    search: None,
                    archive_report: None,
                })
                .unwrap();
        }
        let two = sender.enqueue_group(next, Waits::Reader).unwrap();
        assert!(read(&w).is_empty());
        drop(release);
        for answer in [one, two] {
            for result in answer.recv_timeout(Duration::from_secs(10)).unwrap() {
                result.unwrap();
            }
        }
        if barrier {
            assert!(
                flushed
                    .recv_timeout(Duration::from_secs(10))
                    .unwrap()
                    .unwrap()
                    .errors
                    .is_empty()
            );
        }
        fault::clear();
        assert_eq!(read(&w).len(), 2);
        assert_eq!(counted::BATCHES.get() - before, 1 + u64::from(barrier));
        eprintln!(
            "flush {barrier}, {} writer pages",
            facts().pages_written - pages
        );
    }
}

#[test]
fn a_group_with_a_waiting_reader_commits_the_catch_up_batch_it_arrives_in() {
    let w = test_archive();
    let sender = w.writer.sender();
    // Hold the writer after the catch-up rows have been written into its
    // open transaction.
    fault::arm("write.index_commit", "", Action::Hold, 0, 1);
    let release = fault::ReleaseOnDrop;
    let catch_up = sender
        .enqueue_group(group(&w, &["old-1", "old-2"]), Waits::Nobody)
        .unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(30)));
    assert_eq!(
        read(&w),
        BTreeMap::new(),
        "a reader sees nothing of the open batch"
    );
    // A reader waiting on parsed rows arrives behind them while catch-up groups keep coming,
    // which would hold the batch open for more. Its answer means its rows
    // are readable, and it brings the catch-up groups written before it
    // along.
    let live = sender
        .enqueue_group(group(&w, &["live"]), Waits::Reader)
        .unwrap();
    let stop = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for n in 0.. {
                if stop.load(std::sync::atomic::Ordering::Acquire) {
                    break;
                }
                let name = format!("more-{n}");
                drop(sender.enqueue_group(group(&w, &[name.as_str()]), Waits::Nobody));
                std::thread::sleep(Duration::from_millis(5));
            }
        });
        drop(release);
        let answered = live.recv_timeout(Duration::from_secs(10));
        stop.store(true, std::sync::atomic::Ordering::Release);
        for result in answered.expect("answered while catch-up groups still arrive") {
            result.unwrap();
        }
    });
    fault::clear();
    let seen = read(&w);
    for input in ["live", "old-1", "old-2"] {
        assert_eq!(
            seen.get(input),
            Some(&vec![format!("claude-code:{input}")]),
            "{seen:?}"
        );
    }
    for result in catch_up.try_recv().expect("answered by then") {
        result.unwrap();
    }
}

#[test]
fn background_counts_read_committed_branch_marks() {
    let w = test_archive();
    let sender = w.writer.sender();
    // Keep the automatically scheduled summaries from taking this session.
    // Run the same background pass below, with its writes going through the
    // real writer queue and an unrelated catch-up group ahead of its marks.
    let pause = sender.pause_summary_for_test();
    let message = |id, parent| {
        let mut message = text_message(id, "branched", Role::User, id, None);
        message.parent = parent;
        row(0, message)
    };
    let root = MessageId::parse("claude-code:root").unwrap();
    let mut branched = batch(
        "branched",
        Route::Live,
        0,
        vec![
            message("root", None),
            message("active", Some(root.clone())),
            message("abandoned", Some(root)),
        ],
        &["branched"],
    );
    branched.parse[0].output.events.push(
        polylogue_model::Event {
            session: Some(sid("branched")),
            kind: "active_leaf".into(),
            at: None,
            at_quality: polylogue_model::TimeQuality::Unknown,
            at_precision: None,
            at_until: None,
            after: Some(MessageId::parse("claude-code:active").unwrap()),
            range: None,
            data: Json::Null,
        }
        .into(),
    );
    w.store_reading(branched, Some(&SOURCE_RECORD)).unwrap();
    pause.wait().unwrap();

    let unrelated = batch(
        "unrelated",
        Route::Live,
        0,
        vec![row(
            0,
            text_message("unrelated", "unrelated", Role::User, "catch-up", None),
        )],
        &["unrelated"],
    );
    let mut unrelated = Some(w.commit_source(unrelated, &SOURCE_RECORD).unwrap());
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    let read = crate::archive::open_read(&w.archive.index_db()).unwrap();
    crate::summary::Pass::for_archive(&w.archive)
        .run(
            &read,
            &mut |write| {
                if let Some(catch_up) = unrelated.take() {
                    // The writer takes this step next, after writing the
                    // catch-up group into its still-open transaction.
                    fault::arm("write.index_commit", "", Action::Hold, 0, 1);
                    let release = fault::ReleaseOnDrop;
                    sender.send(catch_up)?;
                    assert!(fault::wait_held_within(Duration::from_secs(30)));
                    let (reply, received) = std::sync::mpsc::sync_channel(1);
                    sender
                        .index
                        .send(IndexWriterMessage::SummaryWrite(
                            Box::new(write),
                            false,
                            reply,
                        ))
                        .unwrap();
                    drop(release);
                    return received.recv_timeout(Duration::from_secs(30)).unwrap();
                }
                sender
                    .index
                    .ask(|reply| IndexWriterMessage::SummaryWrite(Box::new(write), false, reply))
            },
            &|| false,
            false,
            &mut || Ok(()),
        )
        .unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    fault::clear();
    let state = read
        .query_row(
            "SELECT s.message_count,
                    (SELECT count(*) FROM message m WHERE m.session_pk=s.pk AND m.on_active_path=1),
                    (SELECT count(*) FROM summary_pending d WHERE d.session_pk=s.pk)
             FROM session s WHERE s.id='claude-code:branched'",
            [],
            |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, i64>(2)?,
                ))
            },
        )
        .unwrap();
    assert_eq!(state, (2, 2, 0), "stored count, active rows, pending");
    pause.release();
}

#[test]
fn a_refused_first_unit_does_not_hide_the_outer_commit_failure() {
    let w = test_archive();
    let sender = w.writer.sender();
    fault::arm("write.index_commit", "", Action::Fail, 0, 1);
    fault::arm("write.batch_commit", "", Action::Fail, 0, 1);
    let answers = sender.store_group(group(&w, &["first", "second"])).unwrap();
    fault::clear();
    assert_eq!(answers.len(), 2);
    for (answer, point) in answers
        .into_iter()
        .zip(["write.index_commit", "write.batch_commit"])
    {
        let error = answer.unwrap_err();
        assert!(error.to_string().contains(point), "{error}");
    }
    assert!(read(&w).is_empty());
    assert!(positions(&w).1.is_empty());
}

#[test]
fn a_single_refusal_leaves_only_the_later_independent_unit_visible() {
    let w = test_archive();
    let pending = group(&w, &["first", "second"]);
    fault::arm("write.index_commit", "", Action::Fail, 0, 1);
    let answers = w.writer.store_group(pending).unwrap();
    fault::clear();
    assert_eq!(answers.len(), 2);
    let error = answers[0].as_ref().unwrap_err();
    assert!(error.to_string().contains("write.index_commit"), "{error}");
    let accepted = answers[1].as_ref().unwrap();
    assert_eq!(accepted.stored.input, "second");
    assert_eq!(accepted.parse.unwrap().parsed_length, 100);
    assert_eq!(
        read(&w),
        BTreeMap::from([("second".into(), vec!["claude-code:second".into()])])
    );
    assert_eq!(positions(&w).1, BTreeMap::from([("second".into(), 100)]));
}

#[test]
fn atomic_members_share_one_commit_and_rollback() {
    let w = test_archive();
    let sender = w.writer.sender();
    let inputs = w
        .commit_readings(["first", "second"].map(|input| reading(&w, input)))
        .unwrap();
    let submit = || {
        let (reply, received) = sync_channel(1);
        let (stored, batches) = inputs
            .iter()
            .map(|(stored, batch)| {
                (
                    Ok(stored.clone()),
                    ParsedBatch::prepare(
                        ParsedChain {
                            input: batch.input.clone(),
                            chain: stored.chain,
                            length: stored.length,
                        },
                        batch.parse.clone(),
                        InFlight::default(),
                    )
                    .unwrap(),
                )
            })
            .unzip();
        sender
            .index
            .send(IndexWriterMessage::Batch(capture::ParsedGroup {
                batches,
                atomic: true,
                replay: true,
                waits: Waits::Reader,
                reply: capture::Reply::Stored {
                    stored,
                    positions: vec![0, 1],
                    reply,
                },
            }))
            .unwrap();
        received.recv_timeout(Duration::from_secs(30)).unwrap()
    };

    fault::arm("write.index_commit", "", Action::Fail, 0, 1);
    let answers = submit();
    fault::clear();
    assert_eq!(answers.len(), 2);
    for answer in answers {
        let error = answer.unwrap_err();
        assert!(error.to_string().contains("write.index_commit"), "{error}");
    }
    assert!(read(&w).is_empty());
    assert!(positions(&w).1.is_empty());

    let answers = submit();
    assert_eq!(answers.len(), 2);
    assert!(answers.iter().all(Result::is_ok));
    assert_eq!(read(&w).len(), 2);
    assert_eq!(positions(&w).1.len(), 2);
}

#[test]
fn sqlite_rollback_loses_earlier_members_but_later_work_can_publish() {
    let w = test_archive();
    let pending = group(&w, &["first", "abort", "last"]);
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    crate::archive::open_write(&w.archive.index_db(), 1)
        .unwrap()
        .execute_batch(
            "CREATE TRIGGER abort_publication BEFORE INSERT ON parse_state
             WHEN (SELECT id FROM input_key WHERE pk = NEW.input_pk) = 'abort'
             BEGIN SELECT RAISE(ROLLBACK, 'lost publication'); END;",
        )
        .unwrap();

    let answers = w.writer.store_group(pending).unwrap();
    assert!(
        matches!(answers.as_slice(), [Err(_), Err(_), Ok(_)]),
        "{answers:?}"
    );
    for answer in &answers[..2] {
        let error = answer.as_ref().unwrap_err();
        assert!(error.to_string().contains("lost publication"), "{error}");
    }
    assert_eq!(
        read(&w),
        BTreeMap::from([("last".into(), vec!["claude-code:last".into()])])
    );
    assert_eq!(positions(&w).1, BTreeMap::from([("last".into(), 100)]));
    let report = w.writer.flush_rows().unwrap();
    assert_eq!(report.errors.len(), 1, "{report:?}");
    assert_eq!((report.batches, report.messages), (1, 1));
}

fn stale(answer: &crate::Result<impl std::fmt::Debug>) -> bool {
    answer
        .as_ref()
        .is_err_and(|error| polylogue_model::HasCause::code(error) == polylogue_model::Code::Stale)
}

/// A unit refused after it wrote rows takes the units already in its batch
/// with it. They are answered as stale, so catch-up reads them again at
/// once; the loss is counted, not reported as the writer's failure.
#[test]
fn a_unit_refused_mid_batch_answers_the_units_before_it_as_stale() {
    let w = test_archive();
    let pending = group(&w, &["first", "refused", "last"]);
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    let before = facts().log;
    fault::arm("write.unit_rows", "refused", Action::Refuse, 0, 1);
    let answers = w.writer.store_group(pending).unwrap();
    fault::clear();
    assert!(stale(&answers[0]), "{answers:?}");
    assert!(
        answers[1]
            .as_ref()
            .unwrap_err()
            .to_string()
            .contains("injected refusal"),
        "{answers:?}"
    );
    assert!(answers[2].is_ok(), "{answers:?}");
    let report = w.writer.flush_rows().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    assert_eq!(
        read(&w),
        BTreeMap::from([("last".into(), vec!["claude-code:last".into()])])
    );
    let after = facts().log;
    assert_eq!(after.units_refused - before.units_refused, 1);
    assert_eq!(after.batches_lost - before.batches_lost, 1);
}

/// A unit refused before it changed a row (the input moved after its parse
/// was planned) leaves the units already in its batch to commit.
#[test]
fn a_unit_refused_before_writing_leaves_its_batch_to_commit() {
    let w = test_archive();
    let pending = group(&w, &["first", "refused", "last"]);
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    fault::arm("write.catch_up_rows", "", Action::Refuse, 1, 1);
    let answers = w.writer.store_group(pending).unwrap();
    fault::clear();
    assert!(
        matches!(answers.as_slice(), [Ok(_), Err(_), Ok(_)]),
        "{answers:?}"
    );
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    assert_eq!(read(&w).len(), 2);
}

/// A unit that is refused every time it writes takes one batch down, once:
/// its input's next unit begins a batch of its own, which the units after
/// it join.
#[test]
fn a_poison_unit_takes_down_one_batch_at_most() {
    let w = test_archive();
    let first = group(&w, &["a", "poison", "b"]);
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    fault::arm("write.unit_rows", "poison", Action::Refuse, 0, 2);
    let answers = w.writer.store_group(first).unwrap();
    assert!(stale(&answers[0]), "{answers:?}");
    assert!(answers[1].is_err() && !stale(&answers[1]), "{answers:?}");
    assert!(answers[2].is_ok(), "{answers:?}");

    let again = group(&w, &["c", "poison", "d"]);
    let answers = w.writer.store_group(again).unwrap();
    fault::clear();
    assert!(
        matches!(answers.as_slice(), [Ok(_), Err(_), Ok(_)]),
        "{answers:?}"
    );
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    let seen = read(&w);
    assert_eq!(
        seen.keys().map(String::as_str).collect::<Vec<_>>(),
        ["b", "c", "d"]
    );
}

#[test]
fn an_independent_unit_releases_its_payload_before_the_next_commit() {
    let w = test_archive();
    let mut pending = group(&w, &["first", "second"]);
    let (released, observed) = sync_channel(1);
    pending[0].batch_mut().release = InFlight::new(move || {
        // Payload release must not panic again if the assertion already failed.
        released.send(()).ok();
    });
    fault::arm("write.input", "second", Action::Hold, 0, 1);
    let release = fault::ReleaseOnDrop;
    let answer = w.writer.enqueue_group(pending, Waits::Reader).unwrap();
    fault::wait_held();
    assert_eq!(observed.try_recv(), Ok(()));
    assert!(matches!(answer.try_recv(), Err(TryRecvError::Empty)));
    assert!(read(&w).is_empty());
    drop(release);
    let answers = answer.recv_timeout(Duration::from_secs(30)).unwrap();
    fault::clear();
    assert_eq!(answers.len(), 2);
    assert!(answers.iter().all(Result::is_ok));
    assert_eq!(read(&w).len(), 2);
}

#[test]
fn a_batch_that_does_not_commit_leaves_the_index_at_the_commit_before_it() {
    let w = test_archive();
    let sender = w.writer.sender();
    for results in [
        sender.store_group(group(&w, &["a"])).unwrap(),
        sender.store_group(group(&w, &["b"])).unwrap(),
    ] {
        for result in results {
            result.unwrap();
        }
    }
    let committed = (read(&w), positions(&w));
    assert_eq!(committed.0.len(), 2);

    // Two more inputs are stored and their rows written into one batch,
    // whose commit fails.
    let pending = group(&w, &["c", "d"]);
    let retry: Vec<_> = pending.iter().map(|item| item.batch().clone()).collect();
    fault::arm("write.batch_commit", "", Action::Fail, 0, 1);
    let answer = sender.enqueue_group(pending, Waits::Nobody).unwrap();
    let report = w.writer.flush_rows().unwrap();
    fault::clear();
    // The group was answered when its rows were written; the flush, which
    // waits for the commit, reports that it did not happen.
    drop(answer);
    assert_eq!(report.errors.len(), 1, "{:?}", report.errors);
    assert_eq!(
        (read(&w), positions(&w)),
        committed,
        "the index is as the commit before the batch left it"
    );

    // Their bytes are stored and their chains have no parse position, so
    // they are parsed again from stored bytes; what was committed is not
    // written again.
    for again in retry {
        sender.send(again).unwrap();
    }
    let report = w.writer.flush_rows().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let (messages, (sessions, parsed)) = (read(&w), positions(&w));
    assert_eq!(
        messages.keys().collect::<Vec<_>>(),
        ["a", "b", "c", "d"],
        "{messages:?}"
    );
    assert_eq!(parsed.len(), 4, "{parsed:?}");
    for session in ["a", "b"] {
        assert_eq!(sessions[session], committed.1.0[session]);
    }
}

#[test]
fn transcript_rows_and_versions_publish_together_while_summaries_are_pending() {
    use crate::fixture::writer::event;
    use crate::read::limit::ReadLimit;
    use polylogue_model::read::EntryKey;

    let w = test_archive();
    let sender = w.writer.sender();
    let summary = sender.pause_summary_for_test();
    let session = sid("overlap");
    let timed = |id: &str, at| {
        let mut message = text_message(id, "overlap", Role::User, id, None);
        message.at = Timestamp::from_unix_ms(at);
        message
    };
    let history: Vec<_> = (0..256)
        .map(|n| row(n / 3, timed(&format!("turn-{n}"), 1_000 + n as i64)))
        .collect();
    let messages: Vec<_> = history.iter().map(|row| row.message.id.clone()).collect();
    let mut copy = batch("copy", Route::Capture, 0, history[..128].to_vec(), &[]);
    let anchor = timed("anchor", 2_000);
    let mut hook = event(
        &session.to_string(),
        "hook_run",
        500,
        Some(&anchor.id.to_string()),
    );
    hook.range = Some((90, 91));
    let mut hook: polylogue_model::EventRow = hook.into();
    hook.id = Some("hook".into());
    copy.parse[0].output.events.push(hook);
    let opening = batch("live", Route::Live, 0, history, &["overlap"]);
    w.store_reading(opening, Some(&SOURCE_RECORD)).unwrap();
    w.store_reading(copy, Some(&[b'c'; 100])).unwrap();
    summary.wait().unwrap();

    let pool = ReadPool::open(&w.archive).unwrap();
    let checkout = || {
        let limit = ReadLimit::new(Duration::from_secs(5), w.archive.stop().child());
        limit.scope(|| pool.reader()).unwrap()
    };
    let observe = |reader: &crate::Reader<'_>| {
        let state = reader.item_state(&session).unwrap().unwrap();
        let lines = reader
            .item_window(state.session_pk, 0..state.entries, true, usize::MAX, |_| {
                true
            })
            .unwrap();
        let rows: Vec<_> = reader
            .messages(&session, false)
            .unwrap()
            .into_iter()
            .map(|message| message.id)
            .collect();
        let pending: bool = reader
            .conn()
            .unwrap()
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM summary_pending WHERE session_pk = ?1)",
                [state.session_pk],
                |row| row.get(0),
            )
            .unwrap();
        assert!(
            pending,
            "the transcript read must leave summary work pending"
        );
        assert_eq!(state.entries, lines.len() as u64);
        assert_eq!(state.counts.count(|_| true), state.entries);
        (state, lines, rows)
    };
    let message_lines = |id: &MessageId| {
        [
            EntryKey::header(id),
            EntryKey::Message {
                message: id.clone(),
                block: Some(0),
            },
        ]
    };
    let line_keys = |lines: &[crate::items::StoredEntry]| -> Vec<_> {
        lines.iter().map(|line| line.entry.key.clone()).collect()
    };
    let hook = EntryKey::Event {
        event: "hook".into(),
    };
    let history_lines: Vec<_> = messages.iter().flat_map(message_lines).collect();
    let before = observe(&checkout());
    assert_eq!(before.2, messages);
    assert_eq!(
        line_keys(&before.1),
        [std::slice::from_ref(&hook), &history_lines].concat()
    );

    // Revealing the anchor moves the first line to the far end, even
    // though the only new message was appended to the source.
    let catch_up = batch(
        "live",
        Route::Live,
        100,
        vec![row(110, anchor.clone())],
        &[],
    );
    let catch_up = w.commit_source(catch_up, &SOURCE_RECORD).unwrap();
    fault::arm("write.batch_commit", "", Action::Fail, 0, 1);
    sender.send(catch_up.clone()).unwrap();
    let report = w.writer.flush_rows().unwrap();
    assert_eq!(fault::recorded("write.batch_commit").len(), 1);
    fault::clear();
    assert_eq!(report.errors.len(), 1, "{report:?}");
    assert_eq!(
        observe(&checkout()),
        before,
        "a failed commit leaks no rows, lines or versions"
    );

    // At the hold, the writer has composed the batch but has not committed it.
    fault::arm("write.batch_commit", "", Action::Hold, 0, 1);
    let release = fault::ReleaseOnDrop;
    sender.send(catch_up).unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(30)));
    let old_snapshot = checkout();
    assert_eq!(observe(&old_snapshot), before);
    drop(release);
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    fault::clear();
    assert_eq!(observe(&old_snapshot), before);
    drop(old_snapshot);

    let mut expected_lines = history_lines;
    expected_lines.extend(message_lines(&anchor.id));
    expected_lines.push(hook);
    let mut expected_messages = messages;
    expected_messages.push(anchor.id);
    let mut committed = observe(&checkout());
    assert_eq!(line_keys(&committed.1), expected_lines);
    assert_eq!(committed.2, expected_messages);
    assert!(committed.0.versions.rewrite_version > before.0.versions.rewrite_version);
    assert_eq!(
        committed.0.versions.append_seq,
        before.0.versions.append_seq
    );

    // The same continuation resumes through both pure appends.
    let continuation = committed.1.last().unwrap().clone();
    let mut resumed_keys = vec![continuation.entry.key.clone()];
    for (n, at) in [(2, 3_000), (3, 4_000)] {
        let next = timed(&format!("next-{n}"), at);
        let next_lines = message_lines(&next.id);
        resumed_keys.extend(next_lines.clone());
        expected_messages.push(next.id.clone());
        w.store_reading(
            batch(
                "live",
                Route::Live,
                n * 100,
                vec![row(n * 100 + 10, next)],
                &[],
            ),
            Some(&SOURCE_RECORD),
        )
        .unwrap();
        let appended = observe(&checkout());
        assert_eq!(appended.2, expected_messages);
        assert_eq!(
            appended.0.versions.rewrite_version,
            committed.0.versions.rewrite_version
        );
        assert_eq!(
            appended.0.versions.append_seq,
            committed.0.versions.append_seq + 1
        );
        assert_eq!(&appended.1[..committed.1.len()], committed.1.as_slice());
        assert_eq!(line_keys(&appended.1[committed.1.len()..]), next_lines);
        committed = appended;
    }
    let reader = checkout();
    let place = reader
        .item_place(committed.0.session_pk, &continuation.entry.key)
        .unwrap();
    assert_eq!(place, Some(continuation.seq));
    let resumed = reader
        .item_window(
            committed.0.session_pk,
            continuation.seq..committed.0.entries,
            true,
            resumed_keys.len(),
            |_| true,
        )
        .unwrap();
    assert_eq!(line_keys(&resumed), resumed_keys);
    summary.release();
}

/// An archive whose index writer copies its log after every commit of 4 KiB
/// or more and holds its work back past `bytes` of log for at most `hold`.
fn archive_with_log_limit(bytes: u64, hold: Duration) -> TestArchive {
    let dir = tempfile::tempdir().unwrap();
    let (archive, lock) = Archive::open_or_create(&dir.path().join("archive")).unwrap();
    let archive = archive.with_index_log_limit(crate::archive::IndexLogLimit {
        copy_after: 4 << 10,
        bytes,
        hold,
    });
    TestArchive::start(dir, archive, lock)
}

/// The size of the index's log. SQLite keeps it beside the file that the
/// `index.db` link names, not beside the link.
fn log_size(w: &TestArchive) -> u64 {
    let index = w.archive.paths.index_db().canonicalize().unwrap();
    let log = crate::index::file::with_suffix(&index, "-wal");
    std::fs::metadata(log).unwrap().len()
}

fn messages_seen(w: &TestArchive) -> usize {
    read(w).values().map(Vec::len).sum()
}

/// Catch-up groups, each committed in a batch of its own.
fn write_apart(w: &TestArchive, names: std::ops::Range<usize>) {
    let sender = w.writer.sender();
    for n in names {
        drop(
            sender
                .enqueue_group(group(w, &[format!("g{n}").as_str()]), Waits::Nobody)
                .unwrap(),
        );
        std::thread::sleep(Duration::from_millis(300));
    }
}

/// A reader on an earlier state of the index log keeps every copy short of
/// its end. Once the log passes its limit the writer holds back the work
/// nobody waits for until the reader ends, and writes it once the reader has
/// gone (docs/architecture.md, index commits). It still follows what the
/// archive commits meanwhile, a few pages for each input.
#[test]
fn a_log_past_its_limit_holds_catch_up_until_the_reader_ends() {
    const LIMIT: u64 = 256 << 10;
    let w = archive_with_log_limit(LIMIT, Duration::from_secs(120));
    write_apart(&w, 0..1);
    let reader = crate::archive::open_read(&w.archive.paths.index_db()).unwrap();
    reader
        .execute_batch("BEGIN; SELECT count(*) FROM message;")
        .unwrap();
    write_apart(&w, 1..10);
    let (written, log) = (messages_seen(&w), log_size(&w));
    assert!(written < 10, "catch-up was held back: {written} of 10");
    assert!(log > LIMIT, "the log is past its limit: {log} bytes");
    write_apart(&w, 10..30);
    assert_eq!(messages_seen(&w), written, "no held message was written");
    let followed = (log_size(&w) - log) / 20;
    assert!(
        followed < 32 << 10,
        "a held input adds only what following the archive writes: {followed} bytes each"
    );
    reader.execute_batch("COMMIT").unwrap();
    drop(reader);
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while messages_seen(&w) < 30 {
        assert!(
            std::time::Instant::now() < deadline,
            "the held work was written"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    let log = facts().log;
    assert!(log.copies_stopped_short > 0);
    assert!(log.held_seconds > 0.0);
}

/// A reader that outlasts the hold does not stop the writer: past the hold
/// it goes on writing, and the log grows past its limit.
#[test]
fn the_writer_goes_on_after_the_hold() {
    const LIMIT: u64 = 256 << 10;
    let w = archive_with_log_limit(LIMIT, Duration::from_secs(1));
    write_apart(&w, 0..1);
    let reader = crate::archive::open_read(&w.archive.paths.index_db()).unwrap();
    let count = || {
        reader
            .query_row("SELECT count(*) FROM message", [], |row| {
                row.get::<_, u64>(0)
            })
            .unwrap()
    };
    reader.execute_batch("BEGIN").unwrap();
    let pinned = count();
    write_apart(&w, 1..30);
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while messages_seen(&w) < 30 {
        assert!(
            std::time::Instant::now() < deadline,
            "the writer went on while the reader stayed"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(facts().log.largest_log_bytes > LIMIT);
    assert_eq!(count(), pinned, "the held snapshot did not advance");
    reader.execute_batch("COMMIT").unwrap();
    assert_eq!(count(), 30, "the next snapshot includes later commits");
}

const LIMIT: u64 = 256 << 10;

fn store_waited(w: &TestArchive, name: &str) -> Receiver<Vec<crate::Result<Committed>>> {
    let sender = w.writer.sender();
    sender
        .enqueue_group(group(w, &[name]), Waits::Reader)
        .unwrap()
}

#[test]
fn a_summary_committed_after_the_last_batch_starts_its_own_log_copy() {
    let w = archive_with_log_limit(4096, Duration::from_secs(60));
    w.writer.index_filled();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    let summary = w.writer.sender().pause_summary_for_test();
    for answer in store_waited(&w, "standalone").recv().unwrap() {
        answer.unwrap();
    }
    summary.wait().unwrap();

    // Let the parse batch's own copy and truncation finish. There is
    // no later batch to request a copy on the summary's behalf.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while log_size(&w) > 0 {
        assert!(std::time::Instant::now() < deadline, "parse log still held");
        std::thread::sleep(Duration::from_millis(10));
    }
    let copy = fault::pause("index.log_copy", "");
    summary.release();
    copy.wait().unwrap();
    copy.release();
    w.writer.summarize().unwrap();
    assert!(summarized(&w, "standalone"));
}

#[test]
fn a_routine_checkpoint_does_not_stop_catch_up() {
    let w = archive_with_log_limit(64 << 20, Duration::from_secs(60));
    fault::arm("index.log_copy", "", Action::Hold, 0, 1);
    store_waited(&w, "first")
        .recv_timeout(Duration::from_secs(30))
        .unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(30)));
    drop(
        w.writer
            .enqueue_group(group(&w, &["background"]), Waits::Nobody)
            .unwrap(),
    );
    // An unwaited group's reply can precede the idle batch commit. Check
    // what another connection can actually read before resuming the copy.
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while messages_seen(&w) < 2 && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(25));
    }
    let visible = messages_seen(&w);
    fault::release();
    assert_eq!(visible, 2, "catch-up stalled behind the passive checkpoint");
}

/// Delay a real checkpoint result until later commits have overtaken
/// its frame count and crossed the pressure threshold.
fn overtake_copy(w: &TestArchive, limit: u64, stored: &mut usize) -> fault::Pause {
    let copied = fault::pause("index.log_copy", "whole");
    let mut commit = || {
        store_waited(w, &format!("arrival{stored}"))
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        *stored += 1;
        assert!(*stored < 1_000, "the log grows while its copy is held");
    };
    // A successful passive checkpoint can still stop short behind a
    // reader. That calls for a different retry policy. Keep producing
    // the writes that request another copy until we hold a whole one.
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        commit();
        match copied.wait_for(Duration::from_millis(50)) {
            Ok(()) => break,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
                if std::time::Instant::now() < deadline => {}
            Err(error) => panic!("waiting for a whole checkpoint: {error}"),
        }
    }
    // At least one later commit, even if the first already crossed the limit.
    commit();
    while log_size(w) <= limit {
        commit();
    }
    copied
}

/// Small files captured one after another are each waited for, so their
/// commits pass a hold on unwaited work. When one overtook the copy of a log
/// past its limit, the next copy holds them too, but no longer than
/// `ALL_HELD`: here that copy does not end, and the rows are written all the
/// same.
#[test]
fn a_copy_after_an_overtaken_one_holds_waited_rows_for_a_moment() {
    waited_write_during_retry(Duration::from_secs(120));
}

/// Expiring the background hold must not let waited writes overtake
/// every subsequent copy. Even with no budget for holding background
/// work the writer gives a copy that was overtaken one protected retry.
#[test]
fn a_copy_overtaken_after_the_background_hold_still_gets_one_retry() {
    waited_write_during_retry(Duration::ZERO);
}

fn waited_write_during_retry(hold: Duration) {
    crate::activity::enable_writer_profile();
    let w = archive_with_log_limit(LIMIT, hold);
    let mut stored = 0;
    let copied = overtake_copy(&w, LIMIT, &mut stored);
    let retry = fault::pause("index.log_copy", "");
    let overtaken = std::time::Instant::now();
    copied.release();
    retry.wait().unwrap();
    store_waited(&w, "waited")
        .recv_timeout(Duration::from_secs(60))
        .unwrap();
    let waited = overtaken.elapsed();
    assert!(waited >= log_copy::ALL_HELD, "held only {waited:?}");
    let pause = crate::activity::writer_profile().max_all_held_us;
    assert!(pause > 0 && Duration::from_micros(pause) <= waited);
    assert_eq!(messages_seen(&w), stored + 1);

    retry.release();
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while log_size(&w) > LIMIT {
        assert!(
            std::time::Instant::now() < deadline,
            "the log was truncated once its copy ended"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Keep committing through a real checkpoint, after the background hold
/// has expired. On each crossing the protected retry has to make room
/// before the next waiting capture, even if the earlier copy lost the race.
#[test]
fn continuous_waited_captures_restart_the_log_more_than_once() {
    const PRESSURE: u64 = 2 << 20;
    let w = archive_with_log_limit(PRESSURE, Duration::ZERO);
    let mut stored = 0;
    for _ in 0..3 {
        let copied = overtake_copy(&w, PRESSURE, &mut stored);
        // Keep the first copy outstanding for longer than ALL_HELD.
        // Writes during it belong to the much smaller follow-up copy.
        let mut peak = log_size(&w);
        for _ in 0..6 {
            std::thread::sleep(log_copy::ALL_HELD / 5);
            store_waited(&w, &format!("arrival{stored}"))
                .recv_timeout(Duration::from_secs(5))
                .unwrap();
            stored += 1;
            peak = peak.max(log_size(&w));
        }
        assert!(peak < 2 * PRESSURE, "log grew to {peak}");
        let retry = fault::pause("index.log_copy", "");
        copied.release();
        retry.wait().unwrap();
        let start = std::time::Instant::now();
        let pending = store_waited(&w, &format!("arrival{stored}"));
        assert!(matches!(
            pending.recv_timeout(Duration::from_millis(75)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
        ));
        retry.release();
        pending.recv_timeout(Duration::from_secs(5)).unwrap();
        stored += 1;
        let elapsed = start.elapsed();
        let bytes = log_size(&w);
        assert!(
            bytes < PRESSURE,
            "log still at {bytes} after {stored} captures"
        );
        assert_eq!(messages_seen(&w), stored);
        eprintln!("after {stored} captures, log {peak} -> {bytes} bytes, last capture {elapsed:?}");
    }
}

/// Rows held for the log go on after their moment also when copies end and
/// begin meanwhile, here because a reader keeps each of them short.
#[test]
fn waited_rows_held_for_the_log_do_not_wait_for_a_reader() {
    let w = archive_with_log_limit(LIMIT, Duration::from_secs(120));
    let mut stored = 0;
    let copied = overtake_copy(&w, LIMIT, &mut stored);
    let reader = crate::archive::open_read(&w.archive.paths.index_db()).unwrap();
    reader
        .execute_batch("BEGIN; SELECT count(*) FROM message;")
        .unwrap();
    store_waited(&w, "after the reader")
        .recv_timeout(Duration::from_secs(60))
        .unwrap();
    copied.release();
    let waited = store_waited(&w, "waited");
    waited
        .recv_timeout(Duration::from_secs(20))
        .expect("the rows were written while the reader stayed");
    assert_eq!(messages_seen(&w), stored + 2);
    reader.execute_batch("COMMIT").unwrap();
}

/// Readers that follow each other without a gap keep the log from being
/// truncated, and holding writes does not change that. A row somebody waits
/// for is held no longer than by the first hold, however long it goes on.
#[test]
fn readers_do_not_lengthen_the_hold_on_waited_rows() {
    let w = archive_with_log_limit(LIMIT, Duration::from_secs(120));
    drop(store_waited(&w, "first"));
    let mut readers = std::collections::VecDeque::new();
    let started = std::time::Instant::now();
    let mut longest = Duration::ZERO;
    let mut stored = 0;
    while started.elapsed() < Duration::from_secs(10) {
        let reader = crate::archive::open_read(&w.archive.paths.index_db()).unwrap();
        reader
            .execute_batch("BEGIN; SELECT count(*) FROM message;")
            .unwrap();
        readers.push_back(reader);
        // The one before ends only after the next has begun.
        if readers.len() > 2 {
            drop(readers.pop_front());
        }
        let asked = std::time::Instant::now();
        store_waited(&w, &format!("steady{stored}"))
            .recv_timeout(Duration::from_secs(60))
            .unwrap();
        longest = longest.max(asked.elapsed());
        stored += 1;
    }
    assert!(log_size(&w) > LIMIT, "the readers kept the log");
    // The rest is the work of storing itself on a busy machine.
    let most = log_copy::ALL_HELD + Duration::from_secs(1);
    assert!(longest < most, "{longest:?} for one of {stored} rows");
}

/// Stores a session while the first search batch is held, and asks to be
/// told when its search text is settled.
fn wait_for_held_search(w: &TestArchive) -> Receiver<crate::Result<()>> {
    w.writer.index_filled();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    let searched = group(w, &["searched"]);
    fault::arm("search.before_apply", "", Action::Hold, 0, 1);
    for answer in w.writer.store_group(searched).unwrap() {
        answer.unwrap();
    }
    assert!(fault::wait_held_within(Duration::from_secs(30)));
    ask_for_search(w)
}

fn ask_for_search(w: &TestArchive) -> Receiver<crate::Result<()>> {
    let (reply, answer) = std::sync::mpsc::sync_channel(1);
    w.writer
        .index
        .queue
        .send(IndexWriterMessage::FinishSearch(reply))
        .unwrap();
    answer
}

/// A caller that left keeps none of the others waiting: rows and summaries
/// are answered while search is held, and the search wait that stayed is
/// answered once search goes on.
#[test]
fn a_caller_that_left_delays_no_other_answer() {
    let w = test_archive();
    let _release = fault::ReleaseOnDrop;
    drop(wait_for_held_search(&w));
    let stayed = ask_for_search(&w);
    let (reply, summarized) = std::sync::mpsc::sync_channel(1);
    w.writer
        .index
        .queue
        .send(IndexWriterMessage::Summarize(reply, None))
        .unwrap();
    summarized
        .recv_timeout(Duration::from_secs(30))
        .expect("summaries waited for search")
        .unwrap();
    store_waited(&w, "meanwhile")
        .recv_timeout(Duration::from_secs(30))
        .expect("rows waited for search");
    assert!(fault::held());
    assert!(stayed.try_recv().is_err(), "answered before search ran");

    fault::release();
    stayed
        .recv_timeout(Duration::from_secs(30))
        .expect("the wait ended with search")
        .unwrap();
    fault::clear();
}

/// A stop ends every wait: with its answer where the work was done, else
/// with the writer gone.
#[test]
fn a_stop_ends_a_wait_for_search() {
    let mut w = test_archive();
    let _release = fault::ReleaseOnDrop;
    let waiting = wait_for_held_search(&w);
    std::thread::scope(|scope| {
        let writer = &mut w.writer;
        let stopping = scope.spawn(move || writer.stop());
        fault::release();
        stopping.join().unwrap();
    });
    let ended = waiting.recv_timeout(Duration::from_secs(30));
    assert!(
        !matches!(ended, Err(std::sync::mpsc::RecvTimeoutError::Timeout)),
        "the wait outlived its writer"
    );
    fault::clear();
}

/// Whether `session`'s summaries are applied by what the writer does from
/// here on by itself.
fn summarized(w: &TestArchive, session: &str) -> bool {
    let commits = w.writer.sender().completion_commits();
    let index = crate::archive::open_read(&w.archive.paths.index_db()).unwrap();
    let until = std::time::Instant::now() + Duration::from_secs(30);
    loop {
        let due: bool = index
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM summary_pending p
                               JOIN session s ON s.pk = p.session_pk WHERE s.native_id = ?1)",
                [session],
                |row| row.get(0),
            )
            .unwrap();
        if !due {
            return true;
        }
        let left = until.saturating_duration_since(std::time::Instant::now());
        if commits.recv_timeout(left).is_err() {
            return false;
        }
    }
}

/// The problems status names for the summary worker.
fn summary_problems() -> Vec<String> {
    crate::activity::threads(Duration::MAX)
        .iter()
        .filter_map(|thread| thread.worker.as_ref()?.problem(&thread.name))
        .collect()
}

/// Status says why until a pass succeeds, and the next change of any
/// session has the refused one summarized too.
#[test]
fn a_refused_summary_write_shows_and_is_made_with_the_next_commit() {
    let w = test_archive();
    w.writer.index_filled();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    let refused = group(&w, &["refused"]);
    let next = group(&w, &["next"]);
    fault::arm("summary.before_apply", "", Action::Refuse, 0, 1);
    for answer in w.writer.store_group(refused).unwrap() {
        answer.unwrap();
    }
    let until = std::time::Instant::now() + Duration::from_secs(30);
    while summary_problems().is_empty() && std::time::Instant::now() < until {
        std::thread::sleep(Duration::from_millis(5));
    }
    let shown = summary_problems();
    fault::clear();
    assert!(
        matches!(shown.as_slice(), [only] if only.contains("injected refusal")),
        "{shown:?}"
    );
    for answer in w.writer.store_group(next).unwrap() {
        answer.unwrap();
    }
    assert!(summarized(&w, "refused") && summarized(&w, "next"));
    // Answered once the pass before it has ended.
    w.writer.summarize().unwrap();
    assert_eq!(summary_problems(), Vec::<String>::new());
}

/// Summaries join the open batch, and one that rolls back takes them along.
#[test]
fn summaries_in_a_lost_batch_are_made_again_without_new_input() {
    let w = test_archive();
    w.writer.index_filled();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    let first = group(&w, &["first"]);
    let second = group(&w, &["second"]);
    let summary = w.writer.sender().pause_summary_for_test();
    for answer in w.writer.store_group(first).unwrap() {
        answer.unwrap();
    }
    summary.wait().unwrap();
    fault::arm("write.batch_commit", "", Action::Fail, 0, 1);
    let written = w.writer.enqueue_group(second, Waits::Nobody).unwrap();
    written.recv().unwrap();
    summary.release();
    let completed = summarized(&w, "first");
    fault::clear();
    assert!(completed, "the summaries of the lost batch are still due");
    assert_eq!(read(&w).len(), 1);
}

/// A batch can hold a session's summaries and rows that make them due again.
/// A pass leaves out a session whose summaries are not committed yet, so the
/// one its commit asks for must come after they are.
#[test]
fn a_session_changed_in_the_batch_of_its_summaries_is_summarized_again() {
    let w = test_archive();
    w.writer.index_filled();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    let first = group(&w, &["first"]);
    // It has no session, so no summary of its own keeps the worker busy.
    let document = super::documents::document("blocker", "no session", 1);
    let blocker = super::documents::doc_batch("blocker", document);
    let more = batch(
        "more",
        Route::Live,
        0,
        vec![row(
            0,
            text_message("more", "first", Role::User, "more", None),
        )],
        &["first"],
    );
    let stored = |reading: Batch, bytes: [u8; 100]| -> Vec<_> {
        let bytes = w.archive.prepare_bytes(bytes.as_slice()).unwrap();
        w.commit_readings([(reading, bytes)])
            .unwrap()
            .into_iter()
            .map(|(_, parse)| PreparedBatch::new(parse, vec![]))
            .collect()
    };
    let (blocker, more) = (stored(blocker, [b'b'; 100]), stored(more, [b'm'; 100]));
    let summary = w.writer.sender().pause_summary_for_test();
    for answer in w.writer.store_group(first).unwrap() {
        answer.unwrap();
    }
    summary.wait().unwrap();

    // Close the blocker's group before letting the next rows arrive.
    // They must share a batch with the summary, not the blocker.
    fault::arm("write.batch_commit", "", Action::Hold, 0, 1);
    let release = fault::ReleaseOnDrop;
    let blocked = w.writer.enqueue_group(blocker, Waits::Reader).unwrap();
    fault::wait_held();
    let written = w.writer.enqueue_group(more, Waits::Reader).unwrap();
    summary.release();
    std::thread::sleep(Duration::from_millis(200));
    // The blocker's batch passes; the next one is held once it committed.
    fault::arm("write.batch_answered", "", Action::Hold, 1, 1);
    fault::release_held();
    blocked.recv().unwrap();
    fault::wait_held();
    // Long enough for a pass asked for too early to come and go.
    std::thread::sleep(Duration::from_millis(200));
    drop(release);
    for answer in written.recv().unwrap() {
        answer.unwrap();
    }
    let completed = summarized(&w, "first");
    fault::clear();
    assert!(completed, "the session's new rows are not summarized");
}

/// An archive commit ends the open batch of a serving index. Its own commits
/// must not, or each batch would cut the next one short.
#[test]
fn an_index_commit_is_not_announced_as_an_archive_commit() {
    let w = test_archive();
    let parses = group(&w, &["first"]);
    let archive = w.writer.archive().commit_reader().subscribe(|| {});
    let readers = w.writer.completion_commits();
    for answer in w.writer.store_group(parses).unwrap() {
        answer.unwrap();
    }
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    assert!(readers.try_recv().unwrap().content);
    assert!(archive.try_recv().is_err());
    group(&w, &["second"]);
    assert!(archive.try_recv().unwrap().content);
    assert!(readers.try_recv().unwrap().content);
}
