use super::*;
use crate::fixture::writer::{WriterArchive, bash, event, message, sid};
use crate::summary::{Pass, Write, ask, parallel::FoldWorkers};
use polylogue_model::{Block, Role};
use std::cell::RefCell;
use std::sync::mpsc::{channel, sync_channel};
use std::time::Duration;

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
            &Vec::new,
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

#[test]
fn independent_folds_leave_the_coordinator_free_for_a_reader() {
    let mut fixture = WriterArchive::new();
    let pause = fixture.writer.sender().pause_summary_for_test();
    for (n, name) in ["foreground", "older", "newer"].into_iter().enumerate() {
        fixture.write_underived(
            name,
            vec![message(
                "prompt",
                name,
                Role::User,
                n as i64 + 1,
                vec![Block::Text {
                    text: format!("request in {name}"),
                }],
            )],
        );
        if n == 0 {
            pause.wait().unwrap();
        }
    }
    let archive = fixture.archive.clone();
    let (release, held) = channel::<SummaryJob>();
    let (received, answer) = sync_channel(1);
    let foreground = RefCell::new(Some(ask::SummaryRequest {
        session: sid("foreground"),
        reply: received,
    }));
    let submitted = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let offers = Arc::clone(&submitted);
    let workers = FoldWorkers {
        slots: 2,
        submit: Arc::new(move |job| {
            let submitted = offers.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if submitted < 2 {
                release.send(job).is_ok()
            } else {
                false
            }
        }),
        path: archive.index_db(),
        archive: archive.clone(),
        cache_mib: 1,
        row_budget: 1_000,
        stop: archive.stop().clone(),
    };

    std::thread::scope(|scope| {
        let sender = fixture.writer.sender();
        let pass = scope.spawn(move || {
            let read = archive.open_index_read().unwrap();
            Pass::for_archive(&archive)
                .with_fold_workers(Some(workers))
                .run(
                    &read,
                    &mut |step| send_step(&sender, step),
                    &|| false,
                    &|| {
                        if submitted.load(std::sync::atomic::Ordering::Relaxed) >= 2 {
                            foreground.take().into_iter().collect()
                        } else {
                            vec![]
                        }
                    },
                    true,
                )
                .unwrap();
        });
        let timeout = Duration::from_secs(5);
        let older = held.recv_timeout(timeout).unwrap();
        let newer = held.recv_timeout(timeout).unwrap();
        // Neither borrowed fold is free to run. A reader for a different
        // session can already see that session's committed transcript.
        assert!(answer.recv_timeout(timeout).unwrap().unwrap());
        let pool = fixture.reads().unwrap();
        let read = pool.reader().unwrap();
        assert!(
            read.item_state(&sid("foreground"))
                .unwrap()
                .unwrap()
                .entries
                > 0
        );
        scope.spawn(older).join().unwrap();
        scope.spawn(newer).join().unwrap();
        pass.join().unwrap();
    });
    pause.release();
    assert!(fixture.writer.flush().unwrap().errors.is_empty());
    let pool = fixture.reads().unwrap();
    let read = pool.reader().unwrap();
    for name in ["older", "newer"] {
        assert!(read.item_state(&sid(name)).unwrap().unwrap().entries > 0);
    }
}

fn send_step(sender: &WriterSender, write: Write) -> Result<Vec<bool>> {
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
        .run(
            &read,
            &mut |step| send_step(&sender, step),
            &|| false,
            &Vec::new,
            true,
        )
        .unwrap();
    assert_eq!(done, 2);
    assert_eq!(offers.load(std::sync::atomic::Ordering::Relaxed), 1);
    pause.release();
}
