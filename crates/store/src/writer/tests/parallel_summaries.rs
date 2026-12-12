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
fn pending_transcript_still_observes_its_deadline_before_publication() {
    use crate::read::limit::ReadLimit;

    let mut fixture = WriterArchive::new();
    let sender = fixture.writer.sender();
    let requested = sender.pause_requested_summary_for_test();
    fixture.mid_parse = true;
    fixture.write_underived("session", prose("session", 0, 1, "current source"));
    let pool = fixture.reads().unwrap();
    let limit = ReadLimit::new(Duration::from_millis(500), fixture.archive.stop().child());
    std::thread::scope(|scope| {
        let requested = requested;
        let reader = scope.spawn(|| limit.scope(|| pool.reader()?.item_index(&sid("session"))));
        requested.wait().unwrap();
        assert!(matches!(
            reader.join().unwrap(),
            Err(StoreError::ReadDeadlineExceeded)
        ));
        assert_eq!(limit.stage(), Some("waiting for transcript summary"));
        requested.release();
    });
    let reader = pool.reader().unwrap();
    let stored = reader.item_index(&sid("session")).unwrap().unwrap();
    assert_eq!(stored.entries.len(), 2);
}

#[test]
fn pending_transcript_wakes_when_its_request_is_dropped() {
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
    let background = fixture.writer.sender().pause_summary_for_test();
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
fn only_changed_fold_inputs_publish_before_the_fold() {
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
    let mut writes = 0;
    let done = Pass::for_archive(&fixture.archive)
        .run(
            &read,
            &mut |write| {
                writes += 1;
                if write.precedes_folds() {
                    assert_eq!(write.session_rows().collect::<Vec<_>>(), [branch]);
                } else {
                    assert_eq!(write.session_rows().count(), ordinary_sessions + 1);
                }
                send_step(&sender, write)
            },
            &|| false,
            true,
        )
        .unwrap();
    assert_eq!(writes, 2);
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
    fixture.write_underived(
        "large",
        vec![prompt("large", "one", 2), prompt("large", "two", 3)],
    );

    let archive = fixture.archive.clone();
    let observing = archive.clone();
    let offers = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let count = Arc::clone(&offers);
    let workers = FoldWorkers {
        slots: 2,
        submit: Arc::new(move |_| {
            let read = observing.open_index_read().unwrap();
            let messages: Option<i64> = read
                .query_row(
                    "SELECT message_count FROM session WHERE id = 'claude-code:large'",
                    [],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(messages, Some(2));
            count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            false
        }),
        path: archive.index_db(),
        archive: archive.clone(),
        cache_mib: 1,
        row_budget: 1,
        stop: archive.stop().clone(),
    };
    let read = archive.open_index_read().unwrap();
    let done = Pass::for_archive(&archive)
        .with_fold_workers(Some(workers))
        .run(&read, &mut |step| send_step(&sender, step), &|| false, true)
        .unwrap();
    assert_eq!(done, 2);
    assert_eq!(offers.load(std::sync::atomic::Ordering::Relaxed), 1);
    pause.release();
}
