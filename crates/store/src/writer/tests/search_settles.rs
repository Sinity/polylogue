//! A search thread's settle requests in flight (docs/search.md, entries
//! follow the index through one queue). One file thread runs against a
//! stand-in for the writer that answers nothing until the thread waits for
//! an answer, as a writer busy with a commit or a copy of its log does; the
//! test then changes the index as the writer would and answers in order,
//! through the writer's own [`answer_settle`]. The real writer tests below
//! exercise the same requests alongside replay of already stored inputs.

use super::*;
use crate::fault::{self, Action};
use crate::writer::search::{Part, SETTLES_IN_FLIGHT, SearchWait, Worker, answer_settle};
use std::sync::mpsc::{Sender, channel};
use std::time::Duration;

/// A session whose one message holds the tool output `body`.
pub(super) fn output_batch(name: &str, body: &str) -> Batch {
    let mut message = text_message(name, name, Role::Assistant, "", None);
    message.blocks = vec![crate::fixture::writer::result_block(
        "call",
        polylogue_model::ToolOutcome::Ok,
        body,
    )];
    batch(name, Route::Capture, 0, vec![row(0, message)], &[name])
}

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
    steps: Option<Sender<Vec<SearchWait>>>,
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
                output_batch(&name, &format!("walrus {n}")),
                Some(&SOURCE_RECORD),
            )
            .unwrap();
        }
        assert!(w.writer.flush_rows().unwrap().errors.is_empty());
        w.writer.stop();
        fault::clear();

        let index_db = w.archive.index_db().canonicalize().unwrap();
        let index = rusqlite::Connection::open(&index_db).unwrap();
        index.busy_timeout(Duration::from_secs(30)).unwrap();
        let queued: Vec<i64> = index
            .prepare("SELECT text_id FROM output_pending ORDER BY text_id")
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
                .execute("DELETE FROM output_pending WHERE text_id = ?1", [extra])
                .unwrap();
        }

        let (queue, requests) = stand_in_queue(&w);
        let mut worker = Worker::new(
            Part::Output(file),
            index_db,
            queue,
            w.archive.stop().child(),
            4,
            1,
        );
        let (steps, step_requests) = channel::<Vec<SearchWait>>();
        let (event, events) = channel();
        let done = event.clone();
        let worker = std::thread::spawn(move || {
            let mut after = None;
            for waits in step_requests {
                let more = worker.step(waits, &mut after);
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
    fn hold_next_wait(&self) -> fault::ReleaseOnDrop {
        fault::arm("search.wait_settle", "", Action::Hold, 0, 1);
        let event = self.event.clone();
        std::thread::spawn(move || {
            let held = fault::wait_held_within(Duration::from_secs(60));
            event.send(held.then_some(Event::Waiting)).unwrap();
        });
        fault::ReleaseOnDrop
    }

    fn step(&self, waits: Vec<SearchWait>) {
        self.steps.as_ref().unwrap().send(waits).unwrap();
    }

    fn wait_for_search(&self, through: i64, reply: SearchReply) {
        self.step(SearchWait::for_threads(vec![through], reply, None).collect());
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
        index.busy_timeout(Duration::from_secs(30)).unwrap();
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

    /// The tool blocks naming `text` come back (`member`) or leave,
    /// in one transaction; the membership triggers queue the change.
    fn set_member(&self, text: i64, member: bool) {
        let tx = self.index.unchecked_transaction().unwrap();
        flip_member(&tx, text, member);
        tx.commit().unwrap();
    }

    /// Whether a tool block names `text`.
    fn member(&self, text: i64) -> bool {
        self.index
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM block WHERE text_id = ?1 AND role = 2)",
                [text],
                |row| row.get(0),
            )
            .unwrap()
    }

    fn pending(&self, text: i64) -> bool {
        self.index
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM output_pending WHERE text_id = ?1)",
                [text],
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
        has_entry(&path, text)
    }
}

/// The queue of a writer that is not there, and what is sent to it.
fn stand_in_queue(w: &TestArchive) -> (Arc<WriterQueue>, Receiver<IndexWriterMessage>) {
    let (sender, requests) = sync_channel(64);
    let queue = Arc::new(WriterQueue {
        summary_workers: Mutex::default(),
        bulk: Mutex::new(Some(sender)),
        wake: Arc::new(Mutex::new(None)),
        location: w.archive.clone(),
        files: Weak::new(),
        commits: Arc::default(),
        published: Arc::default(),
    });
    (queue, requests)
}

/// A wait that arrives while a long walk has entries uncommitted starts from
/// the first row. Each queue row still has one settle: a second could answer
/// a change queued after the first.
#[test]
fn a_search_wait_during_a_long_prose_walk_settles_each_row_once() {
    let mut w = test_archive();
    fault::clear();
    fault::arm("search.read_queue", "background", Action::Fail, 0, u32::MAX);
    for n in 0..3 {
        let name = format!("text-{n}");
        let message = text_message(&name, &name, Role::User, &format!("walrus {n}"), None);
        w.store_reading(
            batch(&name, Route::Capture, 0, vec![row(0, message)], &[&name]),
            Some(&SOURCE_RECORD),
        )
        .unwrap();
    }
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    w.writer.stop();
    fault::clear();
    let index_db = w.archive.index_db().canonicalize().unwrap();
    let index = rusqlite::Connection::open(&index_db).unwrap();
    index.busy_timeout(Duration::from_secs(30)).unwrap();
    let waiting = |index: &rusqlite::Connection| -> i64 {
        index
            .query_row("SELECT count(*) FROM prose_pending", [], |row| row.get(0))
            .unwrap()
    };
    assert_eq!(waiting(&index), 3);
    let (queue, requests) = stand_in_queue(&w);
    let mut worker = Worker::new(Part::Prose, index_db, queue, w.archive.stop().child(), 4, 1);
    let answering = std::thread::spawn(move || {
        let mut settled = Vec::new();
        for request in requests {
            if let IndexWriterMessage::SearchSettle(entries, _) = &request
                && let crate::text_rows::WrittenEntries::Prose(rows) = &entries.1
            {
                settled.extend(rows.iter().map(|(key, _)| *key));
            }
            answer(&index, request);
        }
        (settled, waiting(&index))
    });
    // The first batch holds one row and commits nothing.
    let mut after = None;
    assert!(worker.step(Vec::new(), &mut after));
    let (reply, waited_on) = sync_channel(1);
    let waits = SearchWait::for_threads(vec![i64::MAX - 1], reply, None).collect();
    worker.step(waits, &mut after);
    waited_on.recv().unwrap().unwrap();
    drop(worker);
    let (mut settled, left) = answering.join().unwrap();
    assert_eq!(left, 0);
    assert_eq!(settled.len(), 3);
    settled.sort_unstable();
    settled.dedup();
    assert_eq!(settled.len(), 3);
}

fn has_entry(file: &std::path::Path, text: i64) -> bool {
    rusqlite::Connection::open(file)
        .unwrap()
        .query_row(
            &format!(
                "SELECT EXISTS(SELECT 1 FROM {}_docsize WHERE id = ?1)",
                crate::search::OUTPUT_TABLE
            ),
            [text],
            |row| row.get(0),
        )
        .unwrap()
}

/// Moves the tool blocks naming `text` back from (`member`) or into a
/// side table of this connection, through the ordinary delete and insert
/// the membership triggers follow.
fn flip_member(conn: &rusqlite::Connection, text: i64, member: bool) {
    // Every stored column; `role` is computed.
    const COLUMNS: &str = "pk, message_pk, session_pk, position, kind, text_id, content_group,
        content_start, content_length, data_length, call_id, blob_hash, direction, media_type,
        file_name, size, url, encrypted, other_type, source_position";
    conn.execute_batch(&format!(
        "CREATE TEMP TABLE IF NOT EXISTS held_back AS SELECT {COLUMNS} FROM main.block WHERE 0"
    ))
    .unwrap();
    let (from, to) = if member {
        ("temp.held_back", "main.block")
    } else {
        ("main.block", "temp.held_back")
    };
    conn.execute(
        &format!("INSERT INTO {to}({COLUMNS}) SELECT {COLUMNS} FROM {from} WHERE text_id = ?1"),
        [text],
    )
    .unwrap();
    conn.execute(&format!("DELETE FROM {from} WHERE text_id = ?1"), [text])
        .unwrap();
}

fn answer(index: &rusqlite::Connection, request: IndexWriterMessage) {
    let IndexWriterMessage::SearchSettle(entries, reply) = request else {
        panic!("expected a settle");
    };
    answer_settle(
        crate::text_rows::settle_entries(index, &entries.1),
        reply,
        None,
    );
}

/// Settles sent by background batches are answered before a wait walks
/// from the first row, so the walk reads only what is still queued: each
/// text is written once.
#[test]
fn a_search_wait_waits_for_the_settles_in_flight_before_its_walk() {
    let mut s = Settles::start(4);
    let _release: crate::fault::ReleaseOnDrop = s.hold_next_wait();
    let (reply, waited_on) = sync_channel(1);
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
                    s.wait_for_search(*s.texts.last().unwrap(), reply);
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
    waited_on.recv().unwrap().unwrap();
    assert_eq!(s.finish(), s.texts.len());
    for &text in &s.texts {
        assert!(s.entry(text) && !s.pending(text), "text {text}");
    }
}

/// A power cut keeps only what was synced of the full-text file's log, while
/// the index's own log may have reached the disk in full. Every text is
/// then either in its file or still queued.
#[test]
fn a_power_cut_after_a_settle_leaves_each_text_written_or_queued() {
    let mut s = Settles::start(1);
    let text = s.texts[0];
    fault::arm("search.sync", "", Action::Record, 0, u32::MAX);
    s.step(Vec::new());
    assert!(matches!(s.next(), Event::Done(_)));
    s.take_sent();
    assert_eq!(s.unanswered.len(), 1);
    let synced = !fault::recorded("search.sync").is_empty();
    let path = crate::search::files::paths(&s.index)
        .unwrap()
        .unwrap()
        .swap_remove(s.file);
    let after_cut = tempfile::tempdir().unwrap();
    let kept = after_cut.path().join("search.db");
    std::fs::copy(&path, &kept).unwrap();
    if synced {
        let log = |path: &std::path::Path| format!("{}-wal", path.display());
        std::fs::copy(log(&path), log(&kept)).unwrap();
    }
    s.answer_all();
    s.finish();
    assert!(
        has_entry(&kept, text) || s.pending(text),
        "a text lost from its file must still be queued"
    );
}

/// The entries are not settled when their log could not be synced, nor by a
/// later turn whose sync would succeed.
#[test]
fn a_failed_sync_of_a_full_text_log_leaves_its_entries_queued() {
    let mut s = Settles::start(1);
    fault::arm("search.sync", "", Action::Fail, 0, 1);
    s.step(Vec::new());
    assert!(matches!(s.next(), Event::Done(_)));
    s.take_sent();
    assert!(s.unanswered.is_empty());
    assert!(crate::storage_failure::recorded().is_some());
    s.step(Vec::new());
    assert!(matches!(s.next(), Event::Done(_)));
    s.take_sent();
    assert!(s.unanswered.is_empty());
    assert!(s.pending(s.texts[0]));
    s.answer_all();
    s.finish();
}

/// A walk that fails waits for the settles it sent before it starts again
/// from the first row. Otherwise the new walk writes a newer entry for a row
/// an older request still answers, and that request, answered later,
/// removes the row the newer entry no longer answers: the text stays a
/// member with no entry and nothing queued.
fn a_failed_walk_starts_again_only_with_every_settle_answered(kind: &str) {
    let mut s = Settles::start(1);
    let _release: crate::fault::ReleaseOnDrop = s.hold_next_wait();
    let text = s.texts[0];
    // The walk's second batch fails, with the first one's settle unanswered.
    fault::arm("search.read_queue", kind, Action::Fail, 1, 1);
    let (reply, waited_on) = sync_channel(1);
    if kind == "finish" {
        s.wait_for_search(text, reply);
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
        assert!(waited_on.recv().unwrap().is_err());
    }
    s.finish();
    assert!(s.member(text));
    assert!(
        s.entry(text) || s.pending(text),
        "a member text has its entry or a queued change to it"
    );
}

#[test]
fn a_failed_search_wait_walk_starts_again_only_with_every_settle_answered() {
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
    let _release: crate::fault::ReleaseOnDrop = s.hold_next_wait();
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
/// answered only at that commit. Answered before, a wait's walk would read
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
    flip_member(&s.index, text, member_at_end);
    let IndexWriterMessage::SearchSettle(entries, reply) = s.unanswered.remove(0) else {
        panic!("expected a settle");
    };
    let mut owed = Vec::new();
    // Observe the answer before passing it to the file thread. The thread
    // cannot consume an early answer before we check for it.
    let (tx, answer) = sync_channel(1);
    answer_settle(
        crate::text_rows::settle_entries(&s.index, &entries.1),
        tx,
        Some(&mut owed),
    );
    let _release: crate::fault::ReleaseOnDrop = s.hold_next_wait();
    let (wait, waited_on) = sync_channel(1);
    s.wait_for_search(text, wait);
    assert!(matches!(s.next(), Event::Waiting));
    assert!(matches!(answer.try_recv(), Err(TryRecvError::Empty)));
    s.index.execute_batch("COMMIT").unwrap();
    for owed_answer in owed {
        owed_answer(None);
    }
    let settled = answer.try_recv().unwrap().unwrap();
    assert_eq!(settled, 1);
    reply.send(Ok(settled)).unwrap();
    s.answer_all();
    loop {
        match s.next() {
            Event::Done(true) => s.step(Vec::new()),
            Event::Done(false) => break,
            Event::Waiting => unreachable!("one wait is held"),
        }
    }
    waited_on.recv().unwrap().unwrap();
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

fn seeded_archive(name: &str, body: &str) -> TestArchive {
    fault::clear();
    let w = test_archive();
    fault::arm("search.read_queue", "background", Action::Fail, 0, u32::MAX);
    w.store_reading(output_batch(name, body), Some(&SOURCE_RECORD))
        .unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    w
}

/// Acquire the original and finish following it before opening a replay
/// batch. A new capture would itself ask the writer to commit and follow.
fn catch_up(w: &TestArchive, name: &str) -> (Batch, ParseCheckpoint) {
    let reading = output_batch(name, &format!("narwhal {name}"));
    let bytes: Vec<u8> = name.bytes().cycle().take(100).collect();
    let (stored, parse) = w.commit_reading(reading, &bytes).unwrap();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    let pool = w.writer.read_pool(1, 8 << 20).unwrap();
    let base = pool
        .reader()
        .unwrap()
        .parse_checkpoint(
            &parse.input,
            stored.chain,
            stored.length,
            &parse.parse[0].parse_version,
        )
        .unwrap();
    assert_eq!(base.parsed_to(), 0);
    (parse, base)
}

/// Stop at the writer's payload release, after writing the unit and before
/// answering commit or starting its idle wait. Dropping the sender also
/// opens the gate on a panic. A local preparation failure must never block
/// the submitting thread in the payload's destructor.
struct GatedParse {
    entered: Receiver<()>,
    release: SyncSender<()>,
    accepted: Receiver<Result<ParseCheckpoint>>,
}

impl GatedParse {
    fn queue(w: &TestArchive, (mut parse, base): (Batch, ParseCheckpoint)) -> Self {
        let (enter, entered) = sync_channel(1);
        let (release, resume) = sync_channel(1);
        let submitter = std::thread::current().id();
        parse.release = InFlight::new(move || {
            if std::thread::current().id() != submitter && enter.send(()).is_ok() {
                // Dropping the sender on a failed assertion must also release this gate.
                resume.recv().ok();
            }
        });
        let accepted = w
            .writer
            .enqueue_parse(parse.parsed(base), vec![], Waits::Nobody)
            .unwrap();
        Self {
            entered,
            release,
            accepted,
        }
    }

    fn wait(&self) {
        self.entered.recv_timeout(Duration::from_secs(10)).unwrap();
    }

    fn resume(self) -> ParseCheckpoint {
        drop(self.release);
        let checkpoint = self
            .accepted
            .recv_timeout(Duration::from_secs(10))
            .unwrap()
            .unwrap();
        assert_eq!(checkpoint.parsed_to(), 100);
        checkpoint
    }
}

/// Writes the first pending search text into its full-text file and returns
/// the written entries for the real writer to settle, without settling it.
fn prepare_written_entry(w: &TestArchive) -> (i64, crate::text_rows::WrittenEntries) {
    let index = crate::archive::open_read(&w.archive.index_db()).unwrap();
    let entries = crate::text_rows::pending_entries(
        &index,
        None,
        crate::text_rows::SEARCH_BYTES,
        crate::text_rows::FIRST_SEARCH_KEY,
        crate::text_rows::LAST_SEARCH_KEY,
        None,
    )
    .unwrap();
    let text_id = entries.last_key().expect("at least one pending text");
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
            "SELECT count(*) FROM output_pending WHERE text_id = ?1",
            [text_id],
            |row| row.get(0),
        )
        .unwrap()
}

/// The second parse cannot reach its gate until the writer has processed
/// all three settles. Its rows are in the same open batch as the first
/// parse, so the first parse's result must still be unresolved.
struct HeldSettles {
    first: ParseCheckpoint,
    next: GatedParse,
    text: i64,
    answers: [Receiver<Result<u64>>; 3],
}

impl HeldSettles {
    fn start(w: &TestArchive) -> Self {
        let first = catch_up(w, "open-1");
        let next = catch_up(w, "open-2");
        let (text, written) = prepare_written_entry(w);
        let (same, duplicate) = prepare_written_entry(w);
        assert_eq!(same, text);
        fault::arm("search.before_queue", "", Action::Record, 0, u32::MAX);
        let first = GatedParse::queue(w, first);
        first.wait();
        let index = crate::archive::open_read(&w.archive.index_db()).unwrap();
        let set = crate::search::files::named(&index).unwrap().unwrap();
        let answers = [
            written,
            duplicate,
            crate::text_rows::WrittenEntries::Output(vec![]),
        ]
        .map(|entries| {
            let (reply, answer) = sync_channel(1);
            w.writer
                .index
                .queue
                .send(IndexWriterMessage::SearchSettle(
                    Box::new((set.clone(), entries)),
                    reply,
                ))
                .unwrap();
            answer
        });
        let next = GatedParse::queue(w, next);
        let first = first.resume();
        next.wait();
        assert_eq!(fault::recorded("search.before_queue").len(), 2);
        assert!(first.receipt().unwrap().outcome().is_none());
        assert_unanswered(&answers);
        assert_eq!(pending_count(w, text), 1);
        Self {
            first,
            next,
            text,
            answers,
        }
    }
}

fn assert_unanswered(answers: &[Receiver<Result<u64>>]) {
    for (kind, answer) in ["applied", "duplicate", "empty"].into_iter().zip(answers) {
        assert!(
            matches!(answer.try_recv(), Err(TryRecvError::Empty)),
            "{kind} settle answered before commit"
        );
    }
}

fn queue_flush(w: &TestArchive) -> Receiver<Result<WriteReport>> {
    let (reply, report) = sync_channel(1);
    w.writer
        .index
        .queue
        .send(IndexWriterMessage::Flush {
            reply,
            search: None,
            archive_report: None,
        })
        .unwrap();
    report
}

#[test]
fn a_settle_inside_an_open_batch_waits_for_commit_including_no_op() {
    let w = seeded_archive("seed", "beluga");
    let HeldSettles {
        first,
        next,
        text,
        answers,
    } = HeldSettles::start(&w);
    fault::arm("write.batch_commit", "", Action::Hold, 0, 1);
    let release = fault::ReleaseOnDrop;
    let report = queue_flush(&w);
    let next = next.resume();
    assert!(fault::wait_held_within(Duration::from_secs(30)));
    assert_unanswered(&answers);
    assert!(matches!(report.try_recv(), Err(TryRecvError::Empty)));
    for parse in [&first, &next] {
        assert!(parse.receipt().unwrap().outcome().is_none());
    }
    assert_eq!(
        pending_count(&w, text),
        1,
        "no uncommitted deletion is visible"
    );
    drop(release);

    for (answer, count) in answers.into_iter().zip([1, 0, 0]) {
        assert_eq!(
            answer
                .recv_timeout(Duration::from_secs(10))
                .unwrap()
                .unwrap(),
            count
        );
        for parse in [&first, &next] {
            assert!(matches!(
                parse.receipt().unwrap().outcome(),
                Some(PublicationOutcome::Visible)
            ));
        }
    }
    let report = report
        .recv_timeout(Duration::from_secs(10))
        .unwrap()
        .unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    assert_eq!(report.batches, 2);
    assert_eq!(pending_count(&w, text), 0);
    fault::clear();
}

#[test]
fn a_rolled_back_batch_fails_owed_settles_including_no_op_and_leaves_pending() {
    let w = seeded_archive("seed-rb", "manatee");
    let HeldSettles {
        first,
        next,
        text,
        answers,
    } = HeldSettles::start(&w);
    fault::arm("write.batch_commit", "", Action::Fail, 0, 1);
    let report = queue_flush(&w);
    let next = next.resume();
    for answer in answers {
        let Err(StoreError::Failed(error)) = answer.recv_timeout(Duration::from_secs(10)).unwrap()
        else {
            panic!("every settle must fail with its parent commit");
        };
        assert!(error.message.contains("write.batch_commit"), "{error:?}");
        for parse in [&first, &next] {
            let Some(PublicationOutcome::RolledBack(parent)) = parse.receipt().unwrap().outcome()
            else {
                panic!("rollback must be published before answering settles");
            };
            assert_eq!(parent.message, error.message);
        }
    }
    let report = report
        .recv_timeout(Duration::from_secs(10))
        .unwrap()
        .unwrap();
    assert_eq!(report.errors.len(), 1, "{report:?}");
    assert_eq!(report.batches, 0);
    assert_eq!(pending_count(&w, text), 1);
    fault::clear();
    w.writer.finish_search().unwrap();
    assert_eq!(pending_count(&w, text), 0);
}

/// Queue a real wait's settle between two replays. The writer has more
/// catch-up ready when it processes the settle. The wait must finish before
/// the next replay can publish, without an idle wait or a flush.
#[test]
fn a_search_wait_commits_an_open_batch_holding_its_settle_while_catch_up_runs() {
    let w = seeded_archive("waiting", "orca");
    let first = catch_up(&w, "cu-1");
    let next = catch_up(&w, "cu-2");
    let before = counted::BATCHES.get();
    fault::arm("search.before_apply", "finish", Action::Hold, 0, 1);
    let release = fault::ReleaseOnDrop;
    fault::arm("search.wait_settle", "", Action::Record, 0, 1);
    let (reply, waited_on) = sync_channel(1);
    w.writer
        .index
        .queue
        .send(IndexWriterMessage::FinishSearch(reply))
        .unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(30)));
    let first = GatedParse::queue(&w, first);
    first.wait();
    drop(release);
    fault::wait_recorded("search.wait_settle");
    let next = GatedParse::queue(&w, next);
    let first = first.resume();
    next.wait();
    assert!(matches!(
        first.receipt().unwrap().outcome(),
        Some(PublicationOutcome::Visible)
    ));
    waited_on
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    assert_eq!(counted::BATCHES.get() - before, 1);
    let next = next.resume();
    assert!(w.writer.flush_rows().unwrap().errors.is_empty());
    assert!(matches!(
        next.receipt().unwrap().outcome(),
        Some(PublicationOutcome::Visible)
    ));
    fault::clear();
}

/// Cancel only after the writer owes the answers. A cancellable replay
/// must roll back on stop without a separate injected commit failure.
#[test]
fn stopping_the_writer_answers_owed_settles_according_to_commit_without_deadlock() {
    for cancel in [false, true] {
        let mut w = seeded_archive("stop-doc", "dugong");
        let HeldSettles {
            first,
            next,
            text,
            answers,
        } = HeldSettles::start(&w);
        if cancel {
            w.archive.stop().cancel();
        }
        // Queue the real stop while the writer is still inside its last
        // unit. No idle commit can race the shutdown request.
        w.writer.index.queue.stop();
        let next = next.resume();
        w.writer.stop();
        for (answer, count) in answers.into_iter().zip([1, 0, 0]) {
            let received = answer.recv_timeout(Duration::from_secs(5)).unwrap();
            if cancel {
                assert!(matches!(received, Err(StoreError::Stopped)), "{received:?}");
            } else {
                assert_eq!(received.unwrap(), count);
            }
        }
        for parse in [first, next] {
            let outcome = parse.receipt().unwrap().outcome();
            if cancel {
                assert!(matches!(outcome, Some(PublicationOutcome::RolledBack(_))));
            } else {
                assert!(matches!(outcome, Some(PublicationOutcome::Visible)));
            }
        }
        assert_eq!(pending_count(&w, text), i64::from(cancel));
        fault::clear();
    }
}

#[test]
fn a_commit_to_retired_files_cannot_settle_the_replacement_queue() {
    let w = seeded_archive("old", "walrus");
    let index = crate::archive::open_read(&w.archive.index_db()).unwrap();
    let old = crate::search::files::named(&index).unwrap().unwrap();
    let (text, written) = prepare_written_entry(&w);
    w.writer.again(Again::Group("search".into())).unwrap();
    assert_eq!(w.writer.recompute_step(1).unwrap().unwrap().group, "search");
    let (reply, answer) = sync_channel(1);
    w.writer
        .index
        .queue
        .send(IndexWriterMessage::SearchSettle(
            Box::new((old, written)),
            reply,
        ))
        .unwrap();
    assert_eq!(
        answer
            .recv_timeout(Duration::from_secs(10))
            .unwrap()
            .unwrap(),
        0
    );
    assert_eq!(pending_count(&w, text), 1);
    fault::clear();
    w.writer.finish_search().unwrap();
    assert_eq!(pending_count(&w, text), 0);
}
