use super::*;
use crate::fixture::writer::{WriterArchive, bash, event, message, prose, sid};
use crate::summary::{Applied, Pass, Write, parallel::FoldWorkers};
use polylogue_model::{Block, Role};
use std::time::Duration;

#[test]
fn pending_transcript_does_not_wait_for_an_unrelated_background_summary() {
    use crate::read::limit::ReadLimit;
    use std::time::Instant;

    let mut fixture = WriterArchive::new();
    fixture.write("settled", prose("settled", 0, 1, "settled"));
    let sender = fixture.writer.sender();
    let background = sender.pause_summary_for_test();
    fixture.write_underived("background", prose("background", 0, 2, "background"));
    background.wait().unwrap();
    fixture.mid_parse = true;
    fixture.write_underived("requested", prose("requested", 0, 3, "requested"));

    let pool = fixture.reads().unwrap();
    let read = |session| {
        let limit = ReadLimit::new(Duration::from_secs(1), fixture.archive.stop().child());
        let began = Instant::now();
        let result = limit.scope(|| pool.reader()?.item_index(&sid(session)));
        eprintln!(
            "{session}: {:?}; {} SQLite steps; {:?}",
            began.elapsed(),
            limit.sqlite_steps(),
            result
                .as_ref()
                .map(|items| items.as_ref().map(|index| index.entries.len())),
        );
        result
    };
    assert_eq!(read("settled").unwrap().unwrap().entries.len(), 2);
    let index = read("requested").unwrap().unwrap();
    assert_eq!(index.entries.len(), 2);
    assert_eq!(
        index.entries[0].key,
        polylogue_model::read::EntryKey::header(
            &polylogue_model::MessageId::parse("claude-code:requested-p0").unwrap()
        )
    );
    background.release();
    assert!(fixture.writer.flush().unwrap().errors.is_empty());
}

#[test]
fn committed_transcript_is_readable_during_its_own_summary() {
    use crate::read::limit::ReadLimit;

    let mut fixture = WriterArchive::new();
    let background = fixture.writer.sender().pause_summary_for_test();
    let messages = (0..128)
        .flat_map(|n| prose("shared", n, n as i64 + 1, "request"))
        .collect();
    fixture.write_underived("shared", messages);
    background.wait().unwrap();

    let pool = fixture.reads().unwrap();
    let limit = ReadLimit::new(Duration::from_millis(500), fixture.archive.stop().child());
    let index = limit
        .scope(|| pool.reader()?.item_index(&sid("shared")))
        .unwrap()
        .unwrap();
    assert_eq!(index.entries.len(), 256);
    background.release();
    assert_eq!(
        pool.reader()
            .unwrap()
            .item_index(&sid("shared"))
            .unwrap()
            .unwrap()
            .entries
            .len(),
        256
    );
}

#[test]
fn oversized_requests_wait_for_the_background_lane_while_small_reads_finish() {
    use crate::read::limit::ReadLimit;

    // Summary work small enough that the second session alone fills the
    // foreground lane's eighth of it.
    let mut fixture = WriterArchive::with_archive(|archive| archive.with_summary_work_kib(96));
    let sender = fixture.writer.sender();
    let background = sender.pause_summary_for_test();
    // One message can be large even though the message count is small.
    let wide = |session| {
        vec![message(
            "wide",
            session,
            Role::User,
            1,
            (0..128)
                .map(|n| Block::Text {
                    text: format!("block {n}"),
                })
                .collect(),
        )]
    };
    fixture.write_underived("first", wide("first"));
    background.wait().unwrap();
    fixture.mid_parse = true;
    fixture.write_underived("second", prose("second", 0, 2, &"word ".repeat(32_768)));
    fixture.mid_parse = true;
    fixture.write_underived("small", prose("small", 0, 3, "request"));

    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let large = reader
        .index_files()
        .unwrap()
        .summaries
        .ask(sid("second"))
        .unwrap();
    let request = reader
        .index_files()
        .unwrap()
        .summaries
        .ask(sid("small"))
        .unwrap();
    drop(reader);
    let limit = ReadLimit::new(Duration::from_secs(2), fixture.archive.stop().child());
    assert!(request.wait(Some(&limit), fixture.archive.stop()).unwrap());
    let small = limit
        .scope(|| pool.reader()?.item_index(&sid("small")))
        .unwrap()
        .unwrap();
    assert_eq!(small.entries.len(), 2);
    // The second request was ahead of the small one in the foreground inbox.
    // Holding the first output must leave it pending until that lane is free.
    let read = fixture.archive.open_index_read().unwrap();
    assert!(read.scalar::<bool>(
        "SELECT EXISTS(SELECT 1 FROM summary_pending d JOIN session s ON s.pk = d.session_pk WHERE s.id = ?1)",
        [sid("second").to_string()],
    ).unwrap());

    background.release();
    let limit = ReadLimit::new(Duration::from_secs(5), fixture.archive.stop().child());
    assert!(large.wait(Some(&limit), fixture.archive.stop()).unwrap());
    let second = limit
        .scope(|| pool.reader()?.item_index(&sid("second")))
        .unwrap()
        .unwrap();
    assert_eq!(second.entries.len(), 2);
}

#[test]
fn import_can_time_out_while_its_transcript_is_readable() {
    use crate::read::limit::ReadLimit;

    let mut fixture = WriterArchive::new();
    let sender = fixture.writer.sender();
    let requested = sender.pause_requested_summary_for_test();
    fixture.mid_parse = true;
    fixture.write_underived("session", prose("session", 0, 1, "current source"));
    let pool = fixture.reads().unwrap();
    let limit = ReadLimit::new(Duration::from_millis(500), fixture.archive.stop().child());
    let request = pool
        .reader()
        .unwrap()
        .index_files()
        .unwrap()
        .summaries
        .ask(sid("session"))
        .unwrap();
    requested.wait().unwrap();
    assert!(matches!(
        request.wait(Some(&limit), fixture.archive.stop()),
        Err(StoreError::ReadDeadlineExceeded)
    ));
    let reader = pool.reader().unwrap();
    let stored = reader.item_index(&sid("session")).unwrap().unwrap();
    assert_eq!(stored.entries.len(), 2);
    requested.release();
}

#[test]
fn waiting_import_wakes_when_its_request_is_dropped() {
    use crate::cancellation::Cancellation;
    use crate::read::limit::ReadLimit;
    use crate::summary::ask::SummaryWorkerHandle;

    let worker = SummaryWorkerHandle::default();
    worker.serve(drop);
    let stop = Cancellation::default();
    let limit = ReadLimit::new(Duration::from_secs(1), stop.child());
    assert!(matches!(
        worker
            .ask(sid("session"))
            .unwrap()
            .wait(Some(&limit), &stop),
        Err(StoreError::WriterGone)
    ));
}

#[test]
fn pending_transcript_rejects_a_background_write_from_an_earlier_pending_cycle() {
    let mut fixture = WriterArchive::new();
    let sender = fixture.writer.sender();
    let background = sender.pause_summary_for_test();
    fixture.write_underived("session", prose("session", 0, 1, "one original"));
    background.wait().unwrap();

    let pool = fixture.reads().unwrap();
    let read = || {
        pool.reader()
            .unwrap()
            .item_index(&sid("session"))
            .unwrap()
            .unwrap()
    };
    // Drive the conflicting write directly to exercise the writer's token
    // wait independently of the workers' shared commit.
    let conn = fixture.archive.open_index_read().unwrap();
    // Reuse the original position and mark count. Moving to an older page
    // would let the same pass compute the new cycle after rejecting the old one.
    let (observed, marked): (Option<i64>, i64) = conn
        .query_row(
            "SELECT observed_at, marked FROM summary_pending",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(
        Pass::for_archive(&fixture.archive)
            .run(
                &conn,
                &mut |step| send_step(&sender, step),
                &|| false,
                true,
                &mut || Ok(())
            )
            .unwrap(),
        1
    );
    let first = read();
    assert_eq!(first.entries.len(), 2);

    // Mark the same rows pending again, as an external summary input can.
    // Its next pass is explicitly requested so the old write goes first.
    let conn =
        crate::archive::open_write(&fixture.archive.index_db(), crate::archive::cache::SETUP)
            .unwrap();
    let tx = conn.unchecked_transaction().unwrap();
    tx.execute(
        "INSERT INTO summary_pending(session_pk, from_order, observed_at, marked)
         VALUES (?1, X'', ?2, ?3)",
        params![first.session_pk, observed, marked],
    )
    .unwrap();
    tx.commit().unwrap();
    // Queue the next pass before releasing the stale write, so an automatic
    // pass cannot consume the mark ahead of the counted request.
    let (reply, result) = sync_channel(1);
    sender
        .index
        .send(IndexWriterMessage::Summarize(reply, None))
        .unwrap();
    assert!(sender.flush_rows().unwrap().errors.is_empty());
    background.release();
    assert_eq!(result.recv().unwrap().unwrap(), 1);
    assert_eq!(read().entries, first.entries);
}

#[test]
fn branch_marks_are_current_before_the_worker_starts_the_fold() {
    let mut fixture = WriterArchive::new();
    let sender = fixture.writer.sender();
    let pause = sender.pause_summary_for_test();
    let ordinary_sessions = 24;
    for n in 0..ordinary_sessions {
        let session = format!("ordinary-{n}");
        fixture.write_underived(
            &session,
            bash(&session, 1, 1_000, "cargo test -p fixture", true, "ok"),
        );
        if n == 0 {
            pause.wait().unwrap();
        }
    }
    let active = message("active", "branch", Role::User, 2_000, vec![]);
    let abandoned = message("abandoned", "branch", Role::User, 3_000, vec![]);
    fixture.events.push(event(
        "claude-code:branch",
        "active_leaf",
        4_000,
        Some(&active.id.to_string()),
    ));
    fixture.write_underived("branch", vec![active, abandoned]);
    let branch = fixture.session_pk("claude-code:branch");
    let read = fixture.archive.open_index_read().unwrap();
    assert_eq!(
        read.scalar::<i64>(
            "SELECT count(*) FROM message WHERE session_pk = ?1 AND on_active_path = 1",
            [branch]
        )
        .unwrap(),
        1
    );
    let mut writes = 0;
    let done = Pass::for_archive(&fixture.archive)
        .run(
            &read,
            &mut |write| {
                writes += 1;
                assert!(!write.precedes_folds());
                assert_eq!(write.session_rows().count(), ordinary_sessions + 1);
                send_step(&sender, write)
            },
            &|| false,
            true,
            &mut || Ok(()),
        )
        .unwrap();
    assert_eq!(writes, 1);
    assert_eq!(done, (ordinary_sessions + 1) as u64);
    let counts: (i64, i64, i64) = read
        .query_row(
            "SELECT (SELECT message_count FROM session WHERE pk = ?1),
                    (SELECT count(*) FROM tool_call WHERE command_norm = 'cargo test'),
                    (SELECT count(*) FROM session_lineage)",
            [branch],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .unwrap();
    assert_eq!(counts, (1, ordinary_sessions as i64, done as i64));
    pause.release();
}

fn send_step(sender: &WriterSender, write: Write) -> Result<Applied> {
    sender
        .index
        .ask(|reply| IndexWriterMessage::SummaryWrite(Box::new(write), true, reply))
}

/// Workers that run each job on a thread of its own, up to `slots` at once.
fn threads(archive: &Archive, slots: usize) -> FoldWorkers {
    FoldWorkers {
        slots,
        submit: Arc::new(|job| {
            std::thread::spawn(job);
            true
        }),
        path: archive.index_db(),
        archive: archive.clone(),
        cache_mib: 1,
        stop: archive.stop().clone(),
    }
}

/// `count` sessions of one message each, all pending: the summary thread
/// is held until the returned pause is released.
fn pending_sessions(fixture: &mut WriterArchive, count: i64) -> crate::fault::Pause {
    let pause = fixture.writer.sender().pause_summary_for_test();
    for n in 0..count {
        let session = format!("s{n}");
        fixture.write_underived(&session, prose(&session, 0, n + 1, "request"));
        if n == 0 {
            pause.wait().unwrap();
        }
    }
    pause
}

#[test]
fn a_long_fold_holds_up_no_other_session() {
    let mut fixture = WriterArchive::new();
    let sender = fixture.writer.sender();
    let pause = pending_sessions(&mut fixture, 12);
    let archive = fixture.archive.clone();
    // The first job lent for a fold waits until every other session is
    // written; a charge is read before any fold, so jobs alternate freely.
    let (release, released) = std::sync::mpsc::channel::<()>();
    let held = Arc::new(Mutex::new(Some(released)));
    let mut workers = threads(&archive, 3);
    let jobs = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let count = Arc::clone(&jobs);
    workers.submit = Arc::new(move |job| {
        // The third job on: by then a session's charge has been read.
        let hold = (count.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 3)
            .then(|| held.locked().take())
            .flatten();
        std::thread::spawn(move || {
            if let Some(hold) = hold {
                hold.recv().ok();
            }
            job();
        });
        true
    });
    let read = archive.open_index_read().unwrap();
    let mut written = 0;
    let mut release = Some(release);
    let done = Pass::for_archive(&archive)
        .with_fold_workers(Some(workers))
        .run(
            &read,
            &mut |step| {
                written += step.session_rows().count();
                if written >= 11 {
                    release.take();
                }
                send_step(&sender, step)
            },
            &|| false,
            true,
            &mut || Ok(()),
        )
        .unwrap();
    assert_eq!(done, 12);
    assert!(jobs.load(std::sync::atomic::Ordering::Relaxed) >= 12);
    pause.release();
}

#[test]
fn a_session_over_the_allowance_is_folded_with_no_other() {
    let mut fixture = WriterArchive::new();
    let sender = fixture.writer.sender();
    let pause = pending_sessions(&mut fixture, 6);
    let archive = fixture.archive.clone();
    let read = archive.open_index_read().unwrap();
    // Every session is over an allowance of 1 KiB.
    let mut most = 0;
    let done = Pass::for_archive(&archive)
        .with_work_kib(1)
        .with_fold_workers(Some(threads(&archive, 4)))
        .run(
            &read,
            &mut |step| {
                most = most.max(step.session_rows().count());
                send_step(&sender, step)
            },
            &|| false,
            true,
            &mut || Ok(()),
        )
        .unwrap();
    assert_eq!((done, most), (6, 1));
    pause.release();
}

#[test]
fn a_pass_finishes_when_no_worker_takes_or_keeps_its_jobs() {
    for keeps in [false, true] {
        let mut fixture = WriterArchive::new();
        let sender = fixture.writer.sender();
        let pause = pending_sessions(&mut fixture, 5);
        let archive = fixture.archive.clone();
        let mut workers = threads(&archive, 2);
        // Refused, or accepted by a pool that then drops what it queued.
        workers.submit = Arc::new(move |_| keeps);
        let read = archive.open_index_read().unwrap();
        let done = Pass::for_archive(&archive)
            .with_fold_workers(Some(workers))
            .run(
                &read,
                &mut |step| send_step(&sender, step),
                &|| false,
                true,
                &mut || Ok(()),
            )
            .unwrap();
        assert_eq!(done, 5, "accepted: {keeps}");
        pause.release();
    }
}
