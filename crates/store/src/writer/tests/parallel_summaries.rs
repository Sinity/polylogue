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
        "INSERT INTO summary_pending(session_pk, from_order, waiting_since) VALUES (?1, X'', ?2)",
        params![first.session_pk, i64::MAX],
    )
    .unwrap();
    tx.commit().unwrap();
    background.release();
    assert_eq!(fixture.writer.summarize().unwrap(), 1);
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

#[test]
fn a_large_fold_publishes_its_result_before_lending_another_session() {
    let mut fixture = WriterArchive::new();
    let sender = fixture.writer.sender();
    let pause = sender.pause_summary_for_test();
    let prompt = |name, id, at| {
        message(
            id,
            name,
            Role::User,
            at,
            vec![Block::Text {
                text: format!("request {id}"),
            }],
        )
    };
    fixture.write_underived("small", vec![prompt("small", "one", 1)]);
    pause.wait().unwrap();
    fixture.write_underived("other", vec![prompt("other", "one", 2)]);
    for name in ["large", "larger"] {
        let leaf = prompt(name, "three", 5);
        fixture.events.push(event(
            &sid(name).to_string(),
            "active_leaf",
            6,
            Some(&leaf.id.to_string()),
        ));
        fixture.write_underived(
            name,
            vec![prompt(name, "one", 3), prompt(name, "two", 4), leaf],
        );
    }

    let archive = fixture.archive.clone();
    let observing = archive.clone();
    let offers = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let count = Arc::clone(&offers);
    let workers = FoldWorkers {
        slots: 2,
        submit: Arc::new(move |_| {
            let read = observing.open_index_read().unwrap();
            let settled = read
                .scalar::<u64>(
                    "SELECT count(*) FROM session
                 WHERE id IN ('claude-code:large', 'claude-code:larger') AND message_count = 1",
                    [],
                )
                .unwrap();
            assert_eq!(settled, 2);
            count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            false
        }),
        path: archive.index_db(),
        archive: archive.clone(),
        cache_mib: 1,
        stop: archive.stop().clone(),
    };
    let read = archive.open_index_read().unwrap();
    let mut unordered = 0;
    let done = Pass::for_archive(&archive)
        .with_work_kib(4)
        .with_fold_workers(Some(workers))
        .run(
            &read,
            &mut |step| {
                if step.precedes_folds() {
                    assert_eq!(step.session_rows().count(), 1);
                    unordered += 1;
                }
                send_step(&sender, step)
            },
            &|| false,
            true,
            &mut || Ok(()),
        )
        .unwrap();
    assert_eq!(unordered, 0);
    assert_eq!(done, 4);
    assert_eq!(offers.load(std::sync::atomic::Ordering::Relaxed), 2);
    pause.release();
}
