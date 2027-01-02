//! Each caller of the index writer is answered by what it asked for and
//! waits for nothing else ([`crate::writer::turn`]).

use super::search_settles::output_batch;
use super::*;
use crate::fault::{self, Action};
use crate::writer::turn::{HeldBack, Hold, Turn};
use std::time::Duration;

const ANSWERED: Duration = Duration::from_secs(20);

fn ask<T>(
    w: &TestArchive,
    message: impl FnOnce(SyncSender<T>) -> IndexWriterMessage,
) -> Receiver<T> {
    let (reply, answer) = sync_channel(1);
    w.writer.index.queue.send(message(reply)).unwrap();
    answer
}

fn summaries(w: &TestArchive) -> Receiver<Result<u64>> {
    ask(w, |reply| IndexWriterMessage::Summarize(reply, None))
}

fn search(w: &TestArchive) -> Receiver<Result<()>> {
    ask(w, IndexWriterMessage::FinishSearch)
}

fn rows(w: &TestArchive) -> Receiver<Result<WriteReport>> {
    ask(w, |reply| IndexWriterMessage::Flush {
        reply,
        search: None,
        archive_report: None,
    })
}

fn waits<T>(answer: &Receiver<T>) -> bool {
    matches!(answer.try_recv(), Err(TryRecvError::Empty))
}

/// Queues one session's rows without asking for their commit.
fn queue_session(w: &TestArchive, name: &str) -> Receiver<Vec<Result<Committed>>> {
    queue_for(w, name, Waits::Nobody)
}

fn queue_for(w: &TestArchive, name: &str, waits: Waits) -> Receiver<Vec<Result<Committed>>> {
    w.writer
        .enqueue_group(
            vec![PreparedBatch::new(
                output_batch(name, "narwhal"),
                Vec::new(),
            )],
            waits,
        )
        .unwrap()
}

#[test]
fn rows_and_search_are_answered_while_summaries_are_held() {
    let w = test_archive();
    let held = w.writer.pause_summary_for_test();
    drop(queue_session(&w, "one"));
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    held.wait().unwrap();

    let summaries = summaries(&w);
    search(&w).recv_timeout(ANSWERED).unwrap().unwrap();
    rows(&w).recv_timeout(ANSWERED).unwrap().unwrap();
    assert!(waits(&summaries), "the fold it waits for is still held");

    held.release();
    summaries.recv_timeout(ANSWERED).unwrap().unwrap();
    assert_eq!(w.writer.summaries_pending().unwrap(), 0);
}

#[test]
fn rows_and_summaries_are_answered_while_search_is_held() {
    let w = test_archive();
    fault::arm("search.before_apply", "", Action::Hold, 0, 1);
    let release = fault::ReleaseOnDrop;
    drop(queue_session(&w, "one"));
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    assert!(fault::wait_held_within(ANSWERED));

    let search = search(&w);
    summaries(&w).recv_timeout(ANSWERED).unwrap().unwrap();
    rows(&w).recv_timeout(ANSWERED).unwrap().unwrap();
    assert_eq!(w.writer.summaries_pending().unwrap(), 0);
    assert!(waits(&search), "the entry it waits for is still held");

    drop(release);
    search.recv_timeout(ANSWERED).unwrap().unwrap();
    fault::clear();
}

/// The rows of the lost batch are its own senders' business: whoever waits
/// for summaries or search of what is committed is answered as if the batch
/// had not been.
#[test]
fn a_lost_batch_fails_its_own_senders_only() {
    let w = test_archive();
    drop(queue_session(&w, "kept"));
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    // Held in the open batch until the callers are queued behind it.
    fault::arm("write.index_commit", "", Action::Hold, 0, 1);
    let release = fault::ReleaseOnDrop;
    let lost = queue_for(&w, "lost", Waits::Sender);
    assert!(fault::wait_held_within(ANSWERED));
    fault::arm("write.batch_commit", "", Action::Fail, 0, 1);
    let (summaries, search) = (summaries(&w), search(&w));
    drop(release);

    let answers = lost.recv_timeout(ANSWERED).unwrap();
    assert!(
        matches!(answers.as_slice(), [Err(error)] if error.to_string().contains("write.batch_commit")),
        "{answers:?}"
    );
    summaries.recv_timeout(ANSWERED).unwrap().unwrap();
    search.recv_timeout(ANSWERED).unwrap().unwrap();
    fault::clear();
    let report = w.writer.flush_rows().unwrap();
    assert_eq!(report.errors.len(), 1, "{report:?}");
}

#[test]
fn callers_that_have_gone_keep_nobody_waiting() {
    let w = test_archive();
    let held = w.writer.pause_summary_for_test();
    drop(queue_session(&w, "one"));
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    held.wait().unwrap();
    drop((summaries(&w), search(&w), rows(&w)));
    let (summaries, search, rows) = (summaries(&w), search(&w), rows(&w));
    rows.recv_timeout(ANSWERED).unwrap().unwrap();
    search.recv_timeout(ANSWERED).unwrap().unwrap();
    held.release();
    summaries.recv_timeout(ANSWERED).unwrap().unwrap();
}

/// A stop answers whoever still waits: with a failure, or by closing the
/// channel. No caller is told that work was done that was not.
#[test]
fn a_stop_leaves_nobody_waiting() {
    let w = test_archive();
    let held = w.writer.pause_summary_for_test();
    drop(queue_session(&w, "one"));
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    held.wait().unwrap();
    let summaries = summaries(&w);
    // The writer has taken the request once it answers a later one.
    rows(&w).recv_timeout(ANSWERED).unwrap().unwrap();
    w.archive.stop().cancel();
    held.release();
    let answer = summaries.recv_timeout(ANSWERED);
    assert!(
        matches!(
            answer,
            Ok(Err(_)) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected)
        ),
        "{answer:?}"
    );
}

fn take(turn: &mut Turn, message: IndexWriterMessage, held_back: &mut HeldBack) {
    let (_sender, nothing_more) = sync_channel(1);
    turn.fill(message, usize::MAX, &nothing_more, held_back);
}

fn some_rows(waits: Waits) -> IndexWriterMessage {
    IndexWriterMessage::Batch(capture::ParsedGroup {
        batches: Vec::new(),
        atomic: false,
        replay: true,
        waits,
        reply: capture::Reply::Nobody,
    })
}

fn a_settle() -> IndexWriterMessage {
    IndexWriterMessage::SearchSettle(
        Box::new((
            String::new(),
            crate::text_rows::WrittenEntries::Output(Vec::new()),
        )),
        sync_channel(1).0,
    )
}

/// At the log limit a copy holds rows nobody waits for. A request
/// about rows sent before it stays behind them; one with nothing held before
/// it goes ahead, and so do rows a reader waits for.
#[test]
fn a_log_copy_holds_a_request_only_behind_held_rows() {
    let copying = || Turn::new(Hold::Unwaited, false, false);
    let mut held_back = HeldBack::new();
    let mut turn = copying();
    take(
        &mut turn,
        IndexWriterMessage::FinishSearch(sync_channel(1).0),
        &mut held_back,
    );
    assert!(turn.waiting.needs_commit() && held_back.is_empty());

    take(&mut copying(), some_rows(Waits::Nobody), &mut held_back);
    assert_eq!(held_back.len(), 1);
    let mut turn = copying();
    take(
        &mut turn,
        IndexWriterMessage::FinishSearch(sync_channel(1).0),
        &mut held_back,
    );
    assert!(!turn.waiting.needs_commit());
    assert!(matches!(
        held_back.make_contiguous(),
        [
            IndexWriterMessage::Batch(_),
            IndexWriterMessage::FinishSearch(_)
        ]
    ));

    let mut turn = copying();
    take(&mut turn, some_rows(Waits::Reader), &mut held_back);
    assert_eq!((turn.group.len(), held_back.len()), (1, 2));
}

/// While a copy that was overtaken is made good, rows a reader waits for are
/// held as well, and keep their place; only the copy's end and a stop pass.
#[test]
fn a_copy_that_was_overtaken_holds_every_write() {
    let mut held_back = HeldBack::new();
    let mut turn = Turn::new(Hold::Everything, true, false);
    for message in [
        some_rows(Waits::Reader),
        a_settle(),
        IndexWriterMessage::Follow,
        IndexWriterMessage::FinishSearch(sync_channel(1).0),
    ] {
        take(&mut turn, message, &mut held_back);
    }
    assert!(turn.group.is_empty() && !turn.follow && !turn.waiting.needs_commit());
    assert!(turn.take_settles(&mut held_back).is_empty());
    assert!(matches!(
        held_back.make_contiguous(),
        [
            IndexWriterMessage::Batch(_),
            IndexWriterMessage::SearchSettle(..),
            IndexWriterMessage::Follow,
            IndexWriterMessage::FinishSearch(_)
        ]
    ));
    take(&mut turn, IndexWriterMessage::Stop, &mut held_back);
    assert!(turn.stopping);
}

/// A held settle leaves the queue for the first caller that waits for
/// search, in its order and without the rows held around it.
#[test]
fn a_log_copy_lets_settles_go_to_a_caller_waiting_for_search() {
    let mut held_back = HeldBack::new();
    let mut turn = Turn::new(Hold::Unwaited, false, false);
    take(&mut turn, a_settle(), &mut held_back);
    take(&mut turn, some_rows(Waits::Nobody), &mut held_back);
    assert_eq!(held_back.len(), 2);
    assert!(turn.take_settles(&mut held_back).is_empty());

    let mut turn = Turn::new(Hold::Unwaited, true, false);
    take(&mut turn, a_settle(), &mut held_back);
    assert_eq!(turn.take_settles(&mut held_back).len(), 2);
    assert!(matches!(
        held_back.make_contiguous(),
        [IndexWriterMessage::Batch(_)]
    ));
}

#[test]
fn ready_rows_share_a_background_summary_but_do_not_cross_a_flush() {
    use crate::fixture::writer::{WriterArchive, prose};
    use crate::summary::{self, Pass, VERSIONS};
    let mut w = WriterArchive::new();
    w.write("s", prose("s", 0, 1000, "open"));
    let pk = w.session_pk("claude-code:s");
    w.writer.stop();
    let db = crate::archive::open_write(&w.archive.index_db(), 64).unwrap();
    summary::mark(
        &db,
        pk,
        &crate::summary::Impact::messages(summary::Key::start()),
        None,
    )
    .unwrap();
    for (waited, barrier) in [(false, false), (true, false), (false, true)] {
        let mut turn = Turn::new(Hold::Nothing, false, false);
        let mut held = HeldBack::new();
        let (sender, ready) = sync_channel(2);
        if barrier {
            sender
                .send(IndexWriterMessage::Flush {
                    reply: sync_channel(1).0,
                    search: None,
                    archive_report: None,
                })
                .unwrap();
        }
        sender.send(some_rows(Waits::Reader)).unwrap();
        let result = Pass::new(&VERSIONS).run(
            &db,
            &mut |write| {
                assert!(write.finishes());
                turn.fill(
                    IndexWriterMessage::SummaryWrite(Box::new(write), waited, sync_channel(1).0),
                    usize::MAX,
                    &ready,
                    &mut held,
                );
                Err(StoreError::WriterGone)
            },
            &|| false,
            true,
            &mut || Ok(()),
        );
        assert!(matches!(result, Err(StoreError::WriterGone)));
        assert_eq!(turn.group.len(), usize::from(!waited && !barrier));
        assert_eq!(
            matches!(held.front(), Some(IndexWriterMessage::Flush { .. })),
            barrier
        );
        assert_eq!(ready.try_recv().is_ok(), waited || barrier);
    }
}
