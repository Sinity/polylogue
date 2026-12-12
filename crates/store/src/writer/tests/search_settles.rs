//! A search thread's settle requests in flight (docs/search.md, entries
//! follow the index through one queue). One file thread runs against a
//! stand-in for the writer that answers nothing until the thread waits for
//! an answer, as a writer busy with a commit or a copy of its log does; the
//! test then changes the index as the writer would and answers in order,
//! through the writer's own [`answer_settle`].

use super::documents::{doc_batch, document};
use super::*;
use crate::fault::{self, Action};
use crate::writer::search::{Fence, SETTLES_IN_FLIGHT, Worker, answer_settle};
use std::sync::mpsc::{Sender, channel};

/// The prose index's bit in `text.indexed` and `search_pending.fts_table`.
const PROSE: i64 = 1;

enum Event {
    /// The thread finished a step; whether it has more to do at once.
    Done(bool),
    /// The thread waits for the answer to its oldest settle request.
    Waiting,
}

struct Settles {
    w: TestArchive,
    /// The stand-in writer's connection to the index.
    index: rusqlite::Connection,
    file: usize,
    /// The texts queued for `file`, in key order.
    texts: Vec<i64>,
    steps: Option<Sender<Vec<Fence>>>,
    /// The thread's events; `None` when it did not wait for an answer
    /// within a minute of a hold.
    events: Receiver<Option<Event>>,
    event: Sender<Option<Event>>,
    requests: Option<Receiver<IndexWriterMessage>>,
    /// Settle requests received and not answered, oldest first.
    unanswered: Vec<IndexWriterMessage>,
    received: usize,
    worker: Option<JoinHandle<()>>,
    answering: Option<JoinHandle<usize>>,
}

impl Settles {
    /// `count` texts of one full-text file queued for their entries and in
    /// no file yet, and a thread for that file that reads one text a batch.
    fn start(count: usize) -> Self {
        let mut w = test_archive();
        fault::clear();
        // The writer's own search threads write nothing.
        fault::arm("search.read_queue", "background", Action::Fail, 0, u32::MAX);
        let files = crate::search::files::FILES;
        for n in 0..(count + 1) * files {
            let name = format!("text-{n}");
            w.store_reading(
                doc_batch(&name, document(&name, &format!("walrus {n}"), 1), true),
                Some(&SOURCE_RECORD),
            )
            .unwrap();
        }
        assert!(w.writer.flush_rows().unwrap().errors.is_empty());
        w.writer.stop();
        fault::clear();

        let index_db = w.archive.index_db().canonicalize().unwrap();
        let index = rusqlite::Connection::open(&index_db).unwrap();
        index
            .busy_timeout(std::time::Duration::from_secs(30))
            .unwrap();
        let queued: Vec<i64> = index
            .prepare("SELECT text_id FROM search_pending WHERE fts_table = 1 ORDER BY text_id")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        let file_of = |text: i64| text.rem_euclid(files as i64) as usize;
        let file = (0..files)
            .max_by_key(|&file| queued.iter().filter(|&&t| file_of(t) == file).count())
            .unwrap();
        let mut in_file = queued.into_iter().filter(|&t| file_of(t) == file);
        let texts: Vec<i64> = in_file.by_ref().take(count).collect();
        assert_eq!(texts.len(), count);
        for extra in in_file {
            index
                .execute("DELETE FROM search_pending WHERE text_id = ?1", [extra])
                .unwrap();
        }

        let (sender, requests) = sync_channel(64);
        let queue = Arc::new(WriterQueue {
            summary_workers: Mutex::default(),
            bulk: Mutex::new(Some(sender)),
            wake: Arc::new(Mutex::new(None)),
            location: w.archive.clone(),
            files: Weak::new(),
            commits: Arc::default(),
            published: Arc::default(),
            dispatch: Default::default(),
        });
        let mut worker = Worker::new(file, index_db, queue, w.archive.stop().child(), 4, 1);
        let (steps, step_requests) = channel::<Vec<Fence>>();
        let (event, events) = channel();
        let done = event.clone();
        let worker = std::thread::spawn(move || {
            let mut after = None;
            for fences in step_requests {
                let more = worker.step(fences, &mut after);
                if done.send(Some(Event::Done(more))).is_err() {
                    return;
                }
            }
        });
        Self {
            w,
            index,
            file,
            texts,
            steps: Some(steps),
            events,
            event,
            requests: Some(requests),
            unanswered: Vec::new(),
            received: 0,
            worker: Some(worker),
            answering: None,
        }
    }

    /// Holds the thread's next wait for an answer, and reports it.
    fn hold_next_wait(&self) {
        fault::arm("search.wait_settle", "", Action::Hold, 0, 1);
        let event = self.event.clone();
        std::thread::spawn(move || {
            let held = fault::wait_held_within(std::time::Duration::from_secs(60));
            let _ = event.send(held.then_some(Event::Waiting));
        });
    }

    fn step(&self, fences: Vec<Fence>) {
        self.steps.as_ref().unwrap().send(fences).unwrap();
    }

    fn fence(&self, through: i64, reply: SearchReply) {
        self.step(Fence::for_threads((through, PROSE), 1, reply, None).collect());
    }

    fn next(&self) -> Event {
        self.events
            .recv()
            .unwrap()
            .expect("the thread waits for an answer within a minute")
    }

    /// Takes the settle requests the thread sent before its last event,
    /// until every request is answered as it comes.
    fn take_sent(&mut self) {
        let Some(requests) = &self.requests else {
            return;
        };
        let sent: Vec<_> = requests.try_iter().collect();
        self.received += sent.len();
        self.unanswered.extend(sent);
    }

    /// Answers the requests taken, in order, lets the waiting thread go on
    /// and answers every later request as it comes.
    fn answer_all(&mut self) {
        for request in self.unanswered.drain(..) {
            answer(&self.index, request);
        }
        let requests = self.requests.take().unwrap();
        let index = rusqlite::Connection::open(self.w.archive.index_db()).unwrap();
        index
            .busy_timeout(std::time::Duration::from_secs(30))
            .unwrap();
        self.answering = Some(std::thread::spawn(move || {
            let mut answered = 0;
            for request in requests {
                answer(&index, request);
                answered += 1;
            }
            answered
        }));
        fault::release();
    }

    /// Ends the thread; how many settle requests it sent in all.
    fn finish(&mut self) -> usize {
        self.steps.take();
        self.worker.take().unwrap().join().unwrap();
        self.received + self.answering.take().map_or(0, |a| a.join().unwrap())
    }

    /// A block holding `text` is written (`member`) or its last one goes,
    /// as the writer's membership triggers do.
    fn set_member(&self, text: i64, member: bool) {
        let tx = self.index.unchecked_transaction().unwrap();
        tx.execute(
            "INSERT OR IGNORE INTO search_pending(text_id, fts_table) VALUES (?1, ?2)",
            [text, PROSE],
        )
        .unwrap();
        let set = if member {
            "UPDATE text SET indexed = indexed | ?2 WHERE id = ?1"
        } else {
            "UPDATE text SET indexed = indexed & ~?2 WHERE id = ?1"
        };
        tx.execute(set, [text, PROSE]).unwrap();
        tx.commit().unwrap();
    }

    fn member(&self, text: i64) -> bool {
        self.index
            .query_row(
                "SELECT indexed & ?2 <> 0 FROM text WHERE id = ?1",
                [text, PROSE],
                |row| row.get(0),
            )
            .unwrap()
    }

    fn pending(&self, text: i64) -> bool {
        self.index
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM search_pending WHERE text_id = ?1 AND fts_table = ?2)",
                [text, PROSE],
                |row| row.get(0),
            )
            .unwrap()
    }

    /// Whether the thread's full-text file holds an entry for `text`.
    fn entry(&self, text: i64) -> bool {
        let path = crate::search::files::paths(&self.index)
            .unwrap()
            .unwrap()
            .swap_remove(self.file);
        rusqlite::Connection::open(path)
            .unwrap()
            .query_row(
                &format!(
                    "SELECT EXISTS(SELECT 1 FROM {}_docsize WHERE id = ?1)",
                    crate::search::table_of_bit(PROSE)
                ),
                [text],
                |row| row.get(0),
            )
            .unwrap()
    }
}

/// Settles `request` on `index`, committing on its own, or inside a batch
/// left open whose owed answers go into `open`.
fn settle(index: &rusqlite::Connection, request: IndexWriterMessage, open: Option<&mut Vec<Owed>>) {
    let IndexWriterMessage::SearchSettle(entries, reply) = request else {
        panic!("a search thread sent the writer something other than a settle request");
    };
    answer_settle(
        crate::text_rows::settle_entries(index, &entries),
        reply,
        open,
    );
}

fn answer(index: &rusqlite::Connection, request: IndexWriterMessage) {
    settle(index, request, None);
}

/// Settles sent by background batches are answered before a fence walks
/// from the first row, so the walk reads only what is still queued: each
/// text is written once.
#[test]
fn a_fence_waits_for_the_settles_in_flight_before_its_walk() {
    let mut s = Settles::start(4);
    s.hold_next_wait();
    let (reply, fenced) = sync_channel(1);
    let mut reply = Some(reply);
    let mut background = 1;
    s.step(Vec::new());
    loop {
        match s.next() {
            Event::Done(more) => {
                s.take_sent();
                if background < 3 {
                    background += 1;
                    s.step(Vec::new());
                } else if let Some(reply) = reply.take() {
                    s.fence(*s.texts.last().unwrap(), reply);
                } else if more {
                    s.step(Vec::new());
                } else {
                    break;
                }
            }
            Event::Waiting => {
                s.take_sent();
                assert_eq!(s.unanswered.len(), 3);
                s.answer_all();
            }
        }
    }
    fenced.recv().unwrap().unwrap();
    assert_eq!(s.finish(), s.texts.len());
    for &text in &s.texts {
        assert!(s.entry(text) && !s.pending(text), "text {text}");
    }
}

/// A walk that fails waits for the settles it sent before it starts again
/// from the first row. Otherwise the new walk writes a newer entry for a row
/// an older request still answers, and that request, answered later,
/// removes the row the newer entry no longer answers: the text stays a
/// member with no entry and nothing queued.
fn a_failed_walk_starts_again_only_with_every_settle_answered(kind: &str) {
    let mut s = Settles::start(1);
    s.hold_next_wait();
    let text = s.texts[0];
    // The walk's second batch fails, with the first one's settle unanswered.
    fault::arm("search.read_queue", kind, Action::Fail, 1, 1);
    let (reply, fenced) = sync_channel(1);
    if kind == "finish" {
        s.fence(text, reply);
    } else {
        drop(reply);
        s.step(Vec::new());
    }
    let mut removed = false;
    let mut answered = false;
    loop {
        match s.next() {
            Event::Done(more) => {
                s.take_sent();
                // The text's last block goes after its entry was written.
                if !removed && !s.unanswered.is_empty() {
                    s.set_member(text, false);
                    removed = true;
                }
                if !more && answered {
                    break;
                }
                s.step(Vec::new());
            }
            Event::Waiting => {
                s.take_sent();
                if !removed {
                    s.set_member(text, false);
                    removed = true;
                }
                // A block holding the same text comes back before the
                // writer's turn answers the requests.
                s.set_member(text, true);
                s.answer_all();
                answered = true;
            }
        }
    }
    if kind == "finish" {
        assert!(fenced.recv().unwrap().is_err());
    }
    s.finish();
    assert!(s.member(text));
    assert!(
        s.entry(text) || s.pending(text),
        "a member text has its entry or a queued change to it"
    );
}

#[test]
fn a_failed_fence_walk_starts_again_only_with_every_settle_answered() {
    a_failed_walk_starts_again_only_with_every_settle_answered("finish");
}

#[test]
fn a_failed_background_walk_starts_again_only_with_every_settle_answered() {
    a_failed_walk_starts_again_only_with_every_settle_answered("background");
}

/// A thread with its bound of settle requests unanswered waits for the
/// oldest answer before it reads its next batch.
#[test]
fn a_search_thread_has_at_most_its_bound_of_settles_unanswered() {
    let mut s = Settles::start(SETTLES_IN_FLIGHT + 2);
    s.hold_next_wait();
    let mut unanswered_when_waiting = None;
    s.step(Vec::new());
    loop {
        match s.next() {
            Event::Done(more) => {
                s.take_sent();
                if !more {
                    break;
                }
                s.step(Vec::new());
            }
            Event::Waiting => {
                s.take_sent();
                unanswered_when_waiting = Some(s.unanswered.len());
                s.answer_all();
            }
        }
    }
    assert_eq!(unanswered_when_waiting, Some(SETTLES_IN_FLIGHT));
    assert_eq!(s.finish(), s.texts.len());
    for &text in &s.texts {
        assert!(s.entry(text) && !s.pending(text), "text {text}");
    }
}

/// A settle the writer applies inside a batch it has not committed is
/// answered only at that commit. Answered before, a fence's walk would read
/// the queue row as still queued and the text's membership as last
/// committed, write an entry from it, and send a settle that finds the row
/// gone once the batch commits: the text keeps the wrong entry with nothing
/// queued to correct it.
fn a_settle_in_an_open_batch_is_answered_at_its_commit(member_at_end: bool) {
    let mut s = Settles::start(1);
    let text = s.texts[0];
    if !member_at_end {
        // The text's entry is written and settled, and its last block goes:
        // its removal is queued.
        s.step(Vec::new());
        assert!(matches!(s.next(), Event::Done(true)));
        s.take_sent();
        for request in s.unanswered.drain(..) {
            answer(&s.index, request);
        }
        s.set_member(text, false);
        s.step(Vec::new());
        assert!(matches!(s.next(), Event::Done(true)));
        assert!(s.entry(text));
    }
    // The thread writes the text's queued change; its settle is unanswered.
    s.step(Vec::new());
    assert!(matches!(s.next(), Event::Done(true)));
    s.take_sent();
    assert_eq!(s.unanswered.len(), 1);
    assert_eq!(s.entry(text), member_at_end);
    // Committed: the membership flips. Then the writer opens a batch in
    // which it flips back and applies the settle, which finds its row
    // current and removes it.
    s.set_member(text, !member_at_end);
    s.index.execute_batch("BEGIN").unwrap();
    let flip = if member_at_end {
        "UPDATE text SET indexed = indexed | ?2 WHERE id = ?1"
    } else {
        "UPDATE text SET indexed = indexed & ~?2 WHERE id = ?1"
    };
    s.index.execute(flip, [text, PROSE]).unwrap();
    let mut owed = Vec::new();
    settle(&s.index, s.unanswered.remove(0), Some(&mut owed));
    // A fence arrives while that batch is open.
    s.hold_next_wait();
    let (reply, fenced) = sync_channel(1);
    s.fence(text, reply);
    assert!(matches!(s.next(), Event::Waiting));
    fault::release();
    // A walk that went on before the commit sends its settle now.
    let early = s
        .requests
        .as_ref()
        .unwrap()
        .recv_timeout(std::time::Duration::from_secs(2))
        .ok();
    s.index.execute_batch("COMMIT").unwrap();
    for owed_answer in owed {
        owed_answer(None);
    }
    s.unanswered.extend(early);
    s.answer_all();
    loop {
        match s.next() {
            Event::Done(true) => s.step(Vec::new()),
            Event::Done(false) => break,
            Event::Waiting => unreachable!("one wait is held"),
        }
    }
    fenced.recv().unwrap().unwrap();
    s.finish();
    assert_eq!(s.member(text), member_at_end);
    assert!(
        s.entry(text) == member_at_end || s.pending(text),
        "a member has its entry, a text that is not has none, or a change is queued"
    );
}

#[test]
fn a_member_keeps_its_entry_when_a_settle_is_answered_at_its_commit() {
    a_settle_in_an_open_batch_is_answered_at_its_commit(true);
}

#[test]
fn a_removed_text_loses_its_entry_when_a_settle_is_answered_at_its_commit() {
    a_settle_in_an_open_batch_is_answered_at_its_commit(false);
}

/// Prepares one catch-up group of one document input for the real writer.
fn catch_up_group(w: &TestArchive, name: &str) -> Vec<crate::staging::PreparedBatch> {
    let mut b = doc_batch(name, document(name, &format!("narwhal {name}"), 1), true);
    let bytes: Vec<u8> = name.bytes().cycle().take(100).collect();
    let (blob, file) = w.archive.prepare_blob(&bytes).unwrap();
    b.new_blob = Some(blob);
    vec![crate::staging::PreparedBatch {
        batch: b,
        files: file.into_iter().collect(),
    }]
}

/// Writes the first pending search text into its full-text file and returns
/// the written entries for the real writer to settle, without settling it.
fn prepare_written_entry(w: &TestArchive) -> (i64, crate::text_rows::WrittenEntries) {
    let index = crate::archive::open_read(&w.archive.index_db()).unwrap();
    let entries = crate::text_rows::pending_entries(
        &index,
        crate::text_rows::SEARCH_BYTES,
        crate::text_rows::FIRST_SEARCH_KEY,
        crate::text_rows::LAST_SEARCH_KEY,
        None,
    )
    .unwrap();
    let (text_id, _) = entries.last_key().expect("at least one pending text");
    let file = crate::search::files::file_of(text_id);
    let path = crate::search::files::paths(&index)
        .unwrap()
        .unwrap()
        .swap_remove(file);
    let fts = crate::archive::open_write(&path, 4).unwrap();
    let written =
        crate::text_rows::write_file_entries(&fts, &index, w.archive.paths(), entries).unwrap();
    assert!(!written.is_empty());
    (text_id, written)
}

fn pending_count(w: &TestArchive, text_id: i64) -> i64 {
    let index = crate::archive::open_read(&w.archive.index_db()).unwrap();
    index
        .query_row(
            "SELECT count(*) FROM search_pending WHERE text_id = ?1",
            [text_id],
            |row| row.get(0),
        )
        .unwrap()
}

/// Through the real index writer, settle requests applied inside an open
/// batch — both one that deletes a row and no-ops (`Ok(0)`) — are answered
/// only once that batch commits.
#[test]
fn a_settle_inside_an_open_batch_waits_for_commit_including_no_op() {
    use std::time::Duration;

    fault::clear();
    let w = test_archive();
    let sender = w.writer.sender();
    fault::arm("search.read_queue", "background", Action::Fail, 0, u32::MAX);
    w.store_reading(
        doc_batch("seed", document("seed", "beluga", 1), true),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    let (text_id, first) = prepare_written_entry(&w);
    let (_, duplicate) = prepare_written_entry(&w);
    assert_eq!(pending_count(&w, text_id), 1);

    // Hold the writer right before COMMIT of an open catch-up batch that has
    // already applied three settles (one real, one duplicate no-op, one empty
    // no-op). `wait_handed_on` places the catch-up group in the writer's queue
    // ahead of the settles and the flush that triggers `commit_batch`.
    fault::arm("search.before_queue", "", Action::Record, 0, u32::MAX);
    fault::arm("write.batch_commit", "", Action::Hold, 0, 1);
    let catch_up = sender
        .enqueue_group(catch_up_group(&w, "open-1"), Waits::Nobody)
        .unwrap();
    sender.capture.wait_handed_on();

    let (tx1, rx1) = sync_channel(1);
    let (tx2, rx2) = sync_channel(1);
    let (tx3, rx3) = sync_channel(1);
    sender
        .index
        .send(IndexWriterMessage::SearchSettle(Box::new(first), tx1))
        .unwrap();
    sender
        .index
        .send(IndexWriterMessage::SearchSettle(Box::new(duplicate), tx2))
        .unwrap();
    sender
        .index
        .send(IndexWriterMessage::SearchSettle(Box::default(), tx3))
        .unwrap();
    let (flush_tx, flush_rx) = sync_channel(1);
    sender
        .index
        .send(IndexWriterMessage::Flush {
            reply: flush_tx,
            search: None,
            archive_report: None,
        })
        .unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(30)));
    assert_eq!(
        fault::recorded("search.before_queue").len(),
        2,
        "both non-empty settles must have run inside the open batch before commit"
    );

    assert!(
        matches!(rx1.try_recv(), Err(TryRecvError::Empty)),
        "applied settle must not be answered before commit"
    );
    assert!(
        matches!(rx2.try_recv(), Err(TryRecvError::Empty)),
        "duplicate no-op settle must not be answered before commit"
    );
    assert!(
        matches!(rx3.try_recv(), Err(TryRecvError::Empty)),
        "empty no-op settle must not be answered before commit"
    );
    assert_eq!(
        pending_count(&w, text_id),
        1,
        "uncommitted settle stays pending to readers"
    );

    fault::release();
    assert_eq!(
        rx1.recv_timeout(Duration::from_secs(10)).unwrap().unwrap(),
        1
    );
    assert_eq!(
        rx2.recv_timeout(Duration::from_secs(10)).unwrap().unwrap(),
        0
    );
    assert_eq!(
        rx3.recv_timeout(Duration::from_secs(10)).unwrap().unwrap(),
        0
    );
    let report = flush_rx
        .recv_timeout(Duration::from_secs(10))
        .unwrap()
        .unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    drop(catch_up);
    assert_eq!(pending_count(&w, text_id), 0);
    fault::clear();
}

/// When an open batch holding applied and no-op settles rolls back, every
/// owed settle receives an error and the queue row stays pending for replay.
#[test]
fn a_rolled_back_batch_fails_owed_settles_including_no_op_and_leaves_pending() {
    use std::time::Duration;

    fault::clear();
    let w = test_archive();
    let sender = w.writer.sender();
    fault::arm("search.read_queue", "background", Action::Fail, 0, u32::MAX);
    w.store_reading(
        doc_batch("seed-rb", document("seed-rb", "manatee", 1), true),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    let (text_id, first) = prepare_written_entry(&w);
    let (_, duplicate) = prepare_written_entry(&w);

    fault::arm("write.index_commit", "", Action::Hold, 0, 1);
    let _catch_up = sender
        .enqueue_group(catch_up_group(&w, "rb-1"), Waits::Nobody)
        .unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(30)));

    fault::arm("write.batch_commit", "", Action::Fail, 0, 1);
    let (tx1, rx1) = sync_channel(1);
    let (tx2, rx2) = sync_channel(1);
    sender
        .index
        .send(IndexWriterMessage::SearchSettle(Box::new(first), tx1))
        .unwrap();
    sender
        .index
        .send(IndexWriterMessage::SearchSettle(Box::new(duplicate), tx2))
        .unwrap();
    let (flush_tx, flush_rx) = sync_channel(1);
    sender
        .index
        .send(IndexWriterMessage::Flush {
            reply: flush_tx,
            search: None,
            archive_report: None,
        })
        .unwrap();
    fault::release();

    assert!(
        rx1.recv_timeout(Duration::from_secs(10)).unwrap().is_err(),
        "applied settle in rolled-back batch must fail"
    );
    assert!(
        rx2.recv_timeout(Duration::from_secs(10)).unwrap().is_err(),
        "no-op settle in rolled-back batch must fail"
    );
    let report = flush_rx
        .recv_timeout(Duration::from_secs(10))
        .unwrap()
        .unwrap();
    assert!(!report.errors.is_empty());
    assert_eq!(
        pending_count(&w, text_id),
        1,
        "rolled-back settle leaves its row queued"
    );

    fault::clear();
    w.writer.finish_search().unwrap();
    assert_eq!(pending_count(&w, text_id), 0);
}

/// While a search fence is active and catch-up groups keep opening held
/// batches, the fence's settle commits its open batch at once instead of
/// stalling behind `BATCH_AGE` or deadlocking.
#[test]
fn a_fence_commits_an_open_batch_holding_its_settle_while_catch_up_runs() {
    use std::time::Duration;

    fault::clear();
    let w = test_archive();
    let sender = w.writer.sender();
    fault::arm("search.read_queue", "background", Action::Fail, 0, u32::MAX);
    w.store_reading(
        doc_batch("fenced", document("fenced", "orca", 1), true),
        Some(&SOURCE_RECORD),
    )
    .unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());

    // Start a real fence and hold its search thread right before writing, so
    // the fence is active on the writer before catch-up opens a new batch.
    fault::arm("search.before_apply", "finish", Action::Hold, 0, 1);
    let (reply, fenced) = sync_channel(1);
    sender
        .index
        .send(IndexWriterMessage::FinishSearch(reply))
        .unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(30)));

    // Open a real held catch-up batch while the fence is active, then keep
    // catch-up groups flowing while releasing the hold so the batch would
    // otherwise stay open up to BATCH_AGE (20 s).
    fault::arm("write.index_commit", "", Action::Record, 0, u32::MAX);
    let stop = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for n in 0.. {
                if stop.load(std::sync::atomic::Ordering::Acquire) {
                    break;
                }
                let name = format!("cu-{n}");
                drop(sender.enqueue_group(catch_up_group(&w, &name), Waits::Nobody));
                std::thread::sleep(Duration::from_millis(5));
            }
        });
        let started = std::time::Instant::now();
        while fault::recorded("write.index_commit").is_empty() {
            assert!(
                started.elapsed() < Duration::from_secs(10),
                "catch-up did not open an index batch while fence was held"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        fault::release();
        let outcome = fenced.recv_timeout(Duration::from_secs(5));
        stop.store(true, std::sync::atomic::Ordering::Release);
        outcome
            .expect("fence commits its open batch promptly while catch-up runs")
            .unwrap();
    });
    fault::clear();
}

/// Stopping the writer while an open batch holds an owed settle answers it
/// according to whether that batch committed (or rolled back on cancel) and
/// ends cleanly without deadlock.
#[test]
fn stopping_the_writer_answers_owed_settles_according_to_commit_without_deadlock() {
    use std::time::Duration;

    for cancel in [false, true] {
        fault::clear();
        let mut w = test_archive();
        let sender = w.writer.sender();
        fault::arm("search.read_queue", "background", Action::Fail, 0, u32::MAX);
        w.store_reading(
            doc_batch("stop-doc", document("stop-doc", "dugong", 1), true),
            Some(&SOURCE_RECORD),
        )
        .unwrap();
        assert!(w.writer.flush_rows().unwrap().errors.is_empty());
        let (text_id, written) = prepare_written_entry(&w);

        fault::arm("write.index_commit", "", Action::Hold, 0, 1);
        let _catch_up = sender
            .enqueue_group(catch_up_group(&w, "stop-open"), Waits::Nobody)
            .unwrap();
        assert!(fault::wait_held_within(Duration::from_secs(30)));

        if cancel {
            fault::arm("write.batch_commit", "", Action::Fail, 0, 1);
        }
        let (tx, rx) = sync_channel(1);
        sender
            .index
            .send(IndexWriterMessage::SearchSettle(Box::new(written), tx))
            .unwrap();
        let stop_token = w.archive.stop().clone();
        std::thread::scope(|scope| {
            let releaser = scope.spawn(move || {
                if cancel {
                    stop_token.cancel();
                }
                fault::release();
            });
            w.writer.stop();
            releaser.join().unwrap();
        });
        fault::clear();

        let still_pending = pending_count(&w, text_id);
        let received = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("stop answers owed settle rather than timing out or dropping it");
        if cancel {
            assert!(
                received.is_err(),
                "cancelled rollback case must report an error to the owed settle"
            );
            assert_eq!(
                still_pending, 1,
                "cancelled rollback must leave the row pending"
            );
        } else {
            assert_eq!(
                received.unwrap(),
                1,
                "clean stop must commit the open batch and answer the owed settle"
            );
            assert_eq!(
                still_pending, 0,
                "committed settle on clean stop must delete the pending row"
            );
        }
    }
}
