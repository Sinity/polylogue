//! A search thread's settle requests in flight (docs/search.md, entries
//! follow the index through one queue). One file thread runs against a
//! stand-in for the writer that answers nothing until the thread waits for
//! an answer, as a writer busy with a commit or a copy of its log does; the
//! test then changes the index as the writer would and answers in order.

use super::documents::{doc_batch, document};
use super::*;
use crate::fault::{self, Action};
use crate::writer::search::{Fence, SETTLES_IN_FLIGHT, Worker};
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
    events: Receiver<Event>,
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
        let queue = WriterQueue {
            summary_workers: Arc::default(),
            bulk: Arc::new(Mutex::new(Some(sender))),
            wake: Arc::new(Mutex::new(None)),
            location: w.archive.clone(),
            files: Weak::new(),
            commits: Arc::default(),
            published: Arc::default(),
            settles_open: Arc::default(),
            dispatch: Default::default(),
        };
        let mut worker = Worker::new(file, index_db, queue, w.archive.stop().child(), 4, 1);
        let (steps, step_requests) = channel::<Vec<Fence>>();
        let (event, events) = channel();
        let done = event.clone();
        let worker = std::thread::spawn(move || {
            let mut after = None;
            for fences in step_requests {
                let more = worker.step(fences, &mut after);
                if done.send(Event::Done(more)).is_err() {
                    return;
                }
            }
        });
        // The first wait for an answer is held, and reported.
        fault::arm("search.wait_settle", "", Action::Hold, 0, 1);
        std::thread::spawn(move || {
            if fault::wait_held_within(std::time::Duration::from_secs(60)) {
                let _ = event.send(Event::Waiting);
            }
        });
        Self {
            w,
            index,
            file,
            texts,
            steps: Some(steps),
            events,
            requests: Some(requests),
            unanswered: Vec::new(),
            received: 0,
            worker: Some(worker),
            answering: None,
        }
    }

    fn step(&self, fences: Vec<Fence>) {
        self.steps.as_ref().unwrap().send(fences).unwrap();
    }

    fn fence(&self, through: i64, reply: SearchReply) {
        self.step(Fence::for_threads((through, PROSE), 1, reply).collect());
    }

    fn next(&self) -> Event {
        self.events.recv().unwrap()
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

fn answer(index: &rusqlite::Connection, request: IndexWriterMessage) {
    let IndexWriterMessage::SearchSettle(entries, reply) = request else {
        panic!("a search thread sent the writer something other than a settle request");
    };
    let _ = reply.send(crate::text_rows::settle_entries(index, &entries));
}

/// Settles sent by background batches are answered before a fence walks
/// from the first row, so the walk reads only what is still queued: each
/// text is written once.
#[test]
fn a_fence_waits_for_the_settles_in_flight_before_its_walk() {
    let mut s = Settles::start(4);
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
