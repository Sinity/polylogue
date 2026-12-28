//! The search threads (docs/search.md, Index maintenance): one per full-text file
//! of tool output ([`crate::search::files::FILES`]) and one for the prose
//! index ([`crate::search::prose`]). Shortly after rows commit, each reads
//! the queued changes to its entries (`output_pending`, `prose_pending`) on its own
//! read connection of the index, folds their text, and writes them into its
//! file or index itself, so full-text writes leave the writer thread and
//! are done in parallel. It then asks the writer to
//! settle the queue rows its entries answer
//! ([`crate::text_rows::settle_entries`]): the writer is the one connection
//! that writes the index. It goes on to its next batch without waiting for
//! that answer, with at most [`SETTLES_IN_FLIGHT`] unanswered: the writer
//! settles in a later turn and answers once that settle has committed
//! ([`answer_settle`]), which can be seconds behind its open batch or a copy
//! of the index log, so a thread that waited for every answer spent nearly
//! all its time waiting.
//!
//! A walk starts again from the first row only with every request
//! answered. It reads the rows those requests answer: an older request
//! answered after the entry was written again could settle a row the newer
//! entry no longer answers, and a settle answered before its commit leaves
//! its row reading as queued here while the writer has already decided it,
//! so the walk would write an entry from a membership the open batch has
//! since changed, and its own settle would then find no row.

use super::*;
use crate::text_rows::{FIRST_SEARCH_KEY, LAST_SEARCH_KEY, SearchKey};
use std::sync::mpsc::{Sender, channel};

pub(super) type SearchReply = SyncSender<Result<()>>;

/// Sends a settle request's `result` to the search thread once what it
/// changed is committed. Inside the writer's `open` batch the answer is
/// owed until that batch commits, and fails with it when it is lost; with
/// no batch open the settle committed on its own. A thread that has its
/// answers therefore reads the queue on its own connection as they left
/// it, which is what lets every walk, the background's and a wait's
/// alike, start again from the first row once its answers are in.
///
/// Inside a batch the answer waits for its commit: at most `BATCH_AGE`
/// while catch-up keeps the batch open, `BATCH_IDLE` once nothing more
/// arrives (the writer commits an idle batch on its own), and at once when
/// a wait or flush asks for committed rows or a wait is active. A thread
/// at its bound of answers waits that long.
pub(super) fn answer_settle(
    result: Result<u64>,
    reply: SyncSender<Result<u64>>,
    open: Option<&mut Vec<Owed>>,
) {
    match open {
        Some(owed) if result.is_ok() => owed.push(Box::new(move |lost| {
            // The transaction has settled even if the search thread shut down.
            reply
                .send(match lost {
                    Some(error) => Err(error.for_group_member()),
                    None => result,
                })
                .ok();
        })),
        _ => {
            // A stopped search thread needs no acknowledgement.
            reply.send(result).ok();
        }
    }
}

/// The last row of each queue when a wait began.
#[derive(Debug, Clone, Copy)]
pub(super) struct Boundaries {
    pub output: SearchKey,
    pub prose: SearchKey,
}

/// A wait for a thread's queue up to `through` to be settled: the last
/// thread to finish answers.
pub(super) struct SearchWait {
    through: SearchKey,
    /// Taken when the file thread answers; a wait its thread never
    /// answers (the thread stopped first) answers as stopped when dropped.
    shared: Option<Arc<SearchWaitReply>>,
}

impl SearchWait {
    /// One wait for each thread, by where its queue ends; the last to
    /// answer replies, with the first failure.
    pub(super) fn for_threads(
        through: Vec<SearchKey>,
        reply: SearchReply,
        active: Option<Arc<std::sync::atomic::AtomicUsize>>,
    ) -> impl Iterator<Item = SearchWait> {
        if let Some(active) = &active {
            active.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
        let shared = Arc::new(SearchWaitReply {
            left: Mutex::new((through.len(), None)),
            reply,
            active,
        });
        through.into_iter().map(move |through| SearchWait {
            through,
            shared: Some(Arc::clone(&shared)),
        })
    }

    fn answer(mut self, result: Result<()>) {
        if let Some(shared) = self.shared.take() {
            shared.done(result);
        }
    }
}

impl Drop for SearchWait {
    fn drop(&mut self) {
        if let Some(shared) = self.shared.take() {
            shared.done(Err(StoreError::Stopped));
        }
    }
}

struct SearchWaitReply {
    /// Threads still walking, and the first failure.
    left: Mutex<(usize, Option<StoreError>)>,
    reply: SearchReply,
    /// Active waits on [`Search`]; decremented when this wait ends.
    active: Option<Arc<std::sync::atomic::AtomicUsize>>,
}

impl Drop for SearchWaitReply {
    fn drop(&mut self) {
        if let Some(active) = &self.active {
            active.fetch_sub(1, std::sync::atomic::Ordering::Release);
        }
    }
}

impl SearchWaitReply {
    fn done(&self, result: Result<()>) {
        let mut left = self.left.lock().unwrap_or_else(|e| e.into_inner());
        left.0 -= 1;
        if let Err(error) = result
            && left.1.is_none()
        {
            left.1 = Some(error);
        }
        if left.0 == 0 {
            // The final waiter may have cancelled while other files settled.
            self.reply
                .send(match left.1.take() {
                    Some(error) => Err(error),
                    None => Ok(()),
                })
                .ok();
        }
    }
}

/// The most settle requests a search thread has unanswered: with this many,
/// it waits for the oldest answer before it reads its next batch. This
/// bounds what a thread has written to its file and not yet seen settled
/// (a batch is up to [`crate::text_rows::SEARCH_BYTES`] of text). A writer
/// turn takes one request unless it follows a batch of rows, and answers
/// come at commits, so it does not bound how many turns or commits that
/// takes.
pub(super) const SETTLES_IN_FLIGHT: usize = 4;

/// What a search thread writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Part {
    /// The tool output entries of one full-text file.
    Output(usize),
    Prose,
}

impl std::fmt::Display for Part {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Output(file) => write!(f, "{file}"),
            Self::Prose => f.write_str("prose"),
        }
    }
}

/// One search thread's handle.
struct Thread {
    part: Part,
    wake: Option<SyncSender<()>>,
    waits: Sender<SearchWait>,
    handle: Option<JoinHandle<()>>,
}

/// The search threads' handle. Dropping it stops them.
pub(super) struct Search {
    threads: Vec<Thread>,
    stop: crate::cancellation::Cancellation,
    /// Search waits handed to the file threads and not yet answered.
    waits: Arc<std::sync::atomic::AtomicUsize>,
}

impl Search {
    pub(super) fn start(
        index_db: std::path::PathBuf,
        queue: Arc<WriterQueue>,
        stop: crate::cancellation::Cancellation,
        cache_mib: i64,
    ) -> Result<Self> {
        let mut threads = Vec::with_capacity(crate::search::files::FILES + 1);
        let parts = (0..crate::search::files::FILES)
            .map(Part::Output)
            .chain([Part::Prose]);
        for part in parts {
            let (wake, rx) = sync_channel::<()>(1);
            let (waits, requests) = channel();
            let worker = Worker::new(
                part,
                index_db.clone(),
                queue.clone(),
                stop.clone(),
                cache_mib,
                crate::text_rows::SEARCH_BYTES,
            );
            let handle =
                polylogue_model::spawn_named(format!("polylogue-search-{part}"), move || {
                    worker.run(rx, requests)
                })?;
            threads.push(Thread {
                part,
                wake: Some(wake),
                waits,
                handle: Some(handle),
            });
        }
        Ok(Self {
            threads,
            stop,
            waits: Arc::default(),
        })
    }

    pub(super) fn has_waits(&self) -> bool {
        self.waits.load(std::sync::atomic::Ordering::Acquire) > 0
    }

    pub(super) fn wake(&self) {
        for thread in &self.threads {
            if let Some(w) = &thread.wake {
                // One wake covers all outstanding rows until the thread drains its queue.
                w.try_send(()).ok();
            }
        }
    }

    /// Answers `reply` once every thread has settled its queue up to
    /// `through`.
    pub(super) fn finish_through(&self, through: Boundaries, reply: SearchReply) {
        let through = self
            .threads
            .iter()
            .map(|thread| match thread.part {
                Part::Output(_) => through.output,
                Part::Prose => through.prose,
            })
            .collect();
        let waits = SearchWait::for_threads(through, reply, Some(Arc::clone(&self.waits)));
        for (thread, wait) in self.threads.iter().zip(waits) {
            if let Err(refused) = thread.waits.send(wait) {
                refused.0.answer(Err(StoreError::WriterGone));
            }
        }
        self.wake();
    }

    /// Ends the threads. The writer has stopped taking messages, so a batch
    /// a thread sends is refused rather than waiting.
    pub(super) fn stop(&mut self) {
        self.stop.cancel();
        for thread in &mut self.threads {
            thread.wake.take();
        }
        for thread in &mut self.threads {
            if let Some(h) = thread.handle.take()
                && h.join().is_err()
            {
                crate::log!(error, "search worker panicked during execution");
            }
        }
    }
}

impl Drop for Search {
    fn drop(&mut self) {
        // A writer unwinding from a panic may still hold a batch a thread
        // waits on; it ends on its own once the queue is gone.
        if std::thread::panicking() {
            for thread in &mut self.threads {
                thread.wake.take();
            }
            return;
        }
        self.stop();
    }
}

/// How many prose changes are written before a commit while more wait: a
/// commit makes a segment and settles its rows, so a long queue commits
/// seldom, and one that is short commits at its end.
const PROSE_COMMIT_ROWS: usize = 64_000;

/// Where a thread writes its entries.
enum Target {
    /// The write connection of a full-text file and its page size.
    File(Connection, u64),
    /// The writer of the prose index, and what it has not committed.
    Prose(
        Box<crate::search::prose::Writer>,
        crate::search::prose::queue::Written,
    ),
}

/// A search thread reads the index the writer writes on a connection of its
/// own and writes its entries to its [`Target`].
pub(super) struct Worker {
    part: Part,
    index_db: std::path::PathBuf,
    queue: Arc<WriterQueue>,
    stop: crate::cancellation::Cancellation,
    cache_mib: i64,
    /// The text a batch reads before it stops (it reads at least one row).
    batch_bytes: usize,
    /// The index read connection and where the entries go.
    opened: Option<(Connection, Target)>,
    /// A late commit to retired files cannot answer the new set's queue.
    set: String,
    /// Answers to settle requests sent and not yet received, oldest first.
    settling: std::collections::VecDeque<Receiver<Result<u64>>>,
}

impl Worker {
    pub(super) fn new(
        part: Part,
        index_db: std::path::PathBuf,
        queue: Arc<WriterQueue>,
        stop: crate::cancellation::Cancellation,
        cache_mib: i64,
        batch_bytes: usize,
    ) -> Self {
        Self {
            part,
            index_db,
            queue,
            stop,
            cache_mib,
            batch_bytes,
            opened: None,
            set: String::new(),
            settling: std::collections::VecDeque::new(),
        }
    }

    fn run(mut self, wake: Receiver<()>, requests: Receiver<SearchWait>) {
        let mut more = false;
        let mut was_busy = false;
        // Where the walk of the queue is; `None` starts it from the first row.
        let mut after = None;
        loop {
            if !more {
                if was_busy && let Some((index, target)) = self.opened.as_ref() {
                    crate::archive::shrink_memory(index);
                    if let Target::File(file, _) = target {
                        crate::archive::shrink_memory(file);
                    }
                    was_busy = false;
                }
                match wake.recv_timeout(std::time::Duration::from_secs(1)) {
                    Ok(()) | Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
                }
            }
            if self.stop.is_cancelled() {
                return;
            }
            let waits: Vec<_> = requests.try_iter().collect();
            let had_waits = !waits.is_empty();
            more = self.step(waits, &mut after);
            was_busy |= more || had_waits;
        }
    }

    /// One turn of the thread: answers `waits`, or with none writes the
    /// next batch of the walk at `after`. Returns whether there is more to
    /// do at once.
    pub(super) fn step(&mut self, waits: Vec<SearchWait>, after: &mut Option<SearchKey>) -> bool {
        if !waits.is_empty() {
            let opened = self.open();
            for wait in waits {
                let result = match &opened {
                    Ok(()) => self.finish(&wait),
                    Err(error) => Err(StoreError::Failed(polylogue_model::Failure::new(
                        "open the search index",
                        error,
                    ))),
                };
                wait.answer(result);
            }
            self.restart(after);
            return true;
        }
        match self
            .open()
            .and_then(|()| self.batch(after.unwrap_or(FIRST_SEARCH_KEY), LAST_SEARCH_KEY))
        {
            Ok(Some(next)) => {
                *after = Some(next);
                true
            }
            // The end: a walk that started from the first row found nothing
            // more; one that started further on goes back for what a later
            // write left behind it, once what it wrote is settled, so it
            // does not read those entries again.
            Ok(None) => {
                let from_first = after.is_none();
                self.restart(after) && !from_first
            }
            Err(error) => {
                self.restart(after);
                if !matches!(error, StoreError::WriterGone | StoreError::ScopeChanged) {
                    crate::log!(warning, "search thread {}: {error}", self.part);
                }
                false
            }
        }
    }

    /// Sets the walk to start again from the first row, once every settle
    /// request sent is answered. Returns whether they all succeeded.
    fn restart(&mut self, after: &mut Option<SearchKey>) -> bool {
        let settled = self.settled();
        *after = None;
        match settled {
            Ok(()) => true,
            Err(error) => {
                if !matches!(error, StoreError::WriterGone) {
                    crate::log!(warning, "search thread {}: {error}", self.part);
                }
                false
            }
        }
    }

    fn open(&mut self) -> Result<()> {
        if let Some((index, _)) = &self.opened {
            if crate::search::files::named(index)?.as_ref() == Some(&self.set) {
                return Ok(());
            }
            self.opened = None;
        }
        let index = self.queue.location.open_index_connection(&self.index_db)?;
        index.pragma_update(None, "cache_size", -(self.cache_mib * 1024))?;
        let stop = self.stop.clone();
        crate::cancellation::interrupt_on(&index, move || stop.check())?;
        let snapshot = index.unchecked_transaction()?;
        self.set = crate::search::files::named(&snapshot)?
            .ok_or_else(|| StoreError::internal("the index names no search set"))?;
        let number = match self.part {
            Part::Output(number) => number,
            Part::Prose => {
                let prose = crate::search::files::prose(&index)?
                    .ok_or_else(|| StoreError::internal("the index names no prose index"))?;
                let writer = Box::new(crate::search::prose::Writer::new(prose)?);
                snapshot.finish()?;
                self.opened = Some((index, Target::Prose(writer, Default::default())));
                return Ok(());
            }
        };
        let path = crate::search::files::paths(&index)?
            .and_then(|paths| paths.into_iter().nth(number))
            .ok_or_else(|| StoreError::internal("the index names no full-text file on disk"))?;
        snapshot.finish()?;
        let file = crate::archive::open_write(&path, self.cache_mib)?;
        file.busy_timeout(crate::archive::BUSY_TIMEOUT)?;
        crate::search::publication::prepare(&file, self.queue.location.paths())?;
        // This thread copies its file's log itself, between two of its
        // transactions ([`crate::archive::copy_and_truncate_log`]).
        file.pragma_update(None, "wal_autocheckpoint", 0)?;
        let page: u64 = file.query_row("PRAGMA main.page_size", [], |row| row.get(0))?;
        crate::archive::count_log_frames(&file);
        self.opened = Some((index, Target::File(file, page)));
        Ok(())
    }

    fn finish(&mut self, wait: &SearchWait) -> Result<()> {
        // What earlier walks wrote is settled first: a batch here reads the
        // queue rows those settles answer, as their commits left them.
        self.settled()?;
        // Walk the prefix present at the writer's boundary. New work above
        // `through`, or requeued behind this cursor, belongs to later catch-up.
        let mut after = FIRST_SEARCH_KEY;
        let walked = loop {
            match self.batch(after, wait.through) {
                Ok(Some(next)) => after = next,
                Ok(None) => break Ok(()),
                Err(error) => break Err(error),
            }
        };
        // A failed walk leaves nothing in flight either: the next walk
        // starts from the first row.
        match (walked, self.settled()) {
            (Err(walk), Err(settle)) => {
                let failures = [
                    polylogue_model::Failure::of(&walk),
                    polylogue_model::Failure::new("settling what the walk wrote", &settle),
                ];
                Err(StoreError::Failed(
                    polylogue_model::Failure::joined(&failures)
                        .unwrap_or_else(|| polylogue_model::Failure::of(&walk)),
                ))
            }
            (walked, settled) => walked.and(settled),
        }
    }

    /// Waits for every settle request sent; the first failure.
    fn settled(&mut self) -> Result<()> {
        let mut result = Ok(());
        while !self.settling.is_empty() {
            let answered = self.wait_oldest();
            if result.is_ok() {
                result = answered;
            }
        }
        result
    }

    /// Waits for the answer to the oldest settle request unanswered.
    fn wait_oldest(&mut self) -> Result<()> {
        if self.settling.is_empty() {
            return Ok(());
        }
        crate::fault::check("search.wait_settle", "")?;
        let answer = self.settling.pop_front().expect("checked above");
        answer
            .recv()
            .map_err(|std::sync::mpsc::RecvError| StoreError::WriterGone)
            .and_then(|settled| settled.map(|_| ()))
    }

    /// Writes the entries of the next queue rows after `after`, up to
    /// `through`, and asks the writer to settle what they answer. Returns
    /// the last row read, or `None` at the end.
    fn batch(&mut self, after: SearchKey, through: SearchKey) -> Result<Option<SearchKey>> {
        self.stop.check()?;
        if self.settling.len() >= SETTLES_IN_FLIGHT {
            self.wait_oldest()?;
        }
        let kind = if through == LAST_SEARCH_KEY {
            "background"
        } else {
            "finish"
        };
        crate::fault::check("search.read_queue", kind)?;
        if after == FIRST_SEARCH_KEY {
            self.settle_unfinished()?;
        }
        let written = match self.part {
            Part::Output(number) => self.output_batch(number, after, through, kind),
            Part::Prose => {
                let written = self.prose_batch(after, through, kind);
                if written.is_err() {
                    // The writer still holds entries of the failed batch,
                    // and one that failed takes no more. What it had not
                    // committed is still queued.
                    self.opened = None;
                }
                written
            }
        }?;
        let Some((last, written)) = written else {
            return Ok(None);
        };
        self.settle(written)?;
        // A later commit that overtook this read leaves its queue row for
        // ordinary catch-up. It cannot keep the older request here.
        Ok(Some(last))
    }

    /// Asks the writer to settle the queue rows `written` answers.
    fn settle(&mut self, written: crate::text_rows::WrittenEntries) -> Result<()> {
        if !written.is_empty() {
            let (reply, answer) = sync_channel(1);
            self.queue.send(IndexWriterMessage::SearchSettle(
                Box::new((self.set.clone(), written)),
                reply,
            ))?;
            self.settling.push_back(answer);
        }
        Ok(())
    }

    /// Commits and settles what a walk that stopped early wrote, before
    /// another starts from the first row. Read again, a row would have two
    /// settles, and the second could answer a change queued after the first.
    fn settle_unfinished(&mut self) -> Result<()> {
        let Some((_, Target::Prose(writer, written))) = self.opened.as_mut() else {
            return Ok(());
        };
        if written.rows.is_empty() {
            return Ok(());
        }
        let paths = Some(self.queue.location.paths());
        let rows = crate::search::prose::queue::commit(writer, written, paths)
            // The writer that failed takes no more.
            .inspect_err(|_| self.opened = None)?;
        self.settle(crate::text_rows::WrittenEntries::Prose(rows))?;
        self.settled()
    }

    fn output_batch(
        &mut self,
        number: usize,
        after: SearchKey,
        through: SearchKey,
        kind: &str,
    ) -> Result<Option<(SearchKey, crate::text_rows::WrittenEntries)>> {
        let Some((index, Target::File(file, page))) = self.opened.as_ref() else {
            return Err(StoreError::internal("a search file was not opened"));
        };
        let entries = crate::text_rows::pending_entries(
            index,
            Some(&self.queue.location),
            self.batch_bytes,
            after,
            through,
            Some(number),
        )?;
        let Some(last) = entries.last_key() else {
            return Ok(None);
        };
        crate::fault::check("search.before_apply", kind)?;
        self.stop.check()?;
        let written = crate::text_rows::write_file_entries(
            file,
            index,
            self.queue.location.paths(),
            entries,
        )?;
        if crate::archive::log_bytes(*page) >= crate::archive::LOG_RESTART_BYTES
            && let Err(error) = crate::archive::copy_and_truncate_log(
                file,
                "main",
                crate::archive::LOG_RESTART_WAIT,
            )
        {
            // A failed copy loses nothing: the log stays for the next one.
            crate::log!(warning, "search thread {number}: copying its log: {error}");
        }
        Ok(Some((last, written)))
    }

    fn prose_batch(
        &mut self,
        after: SearchKey,
        through: SearchKey,
        kind: &str,
    ) -> Result<Option<(SearchKey, crate::text_rows::WrittenEntries)>> {
        use crate::search::prose::queue;
        let Some((index, Target::Prose(writer, written))) = self.opened.as_mut() else {
            return Err(StoreError::internal("the prose index was not opened"));
        };
        let changes = queue::pending(index, self.batch_bytes, after, through)?;
        let end = changes.last;
        let last = changes.changes.last().map(|change| change.key);
        if last.is_none() && written.rows.is_empty() {
            return Ok(None);
        }
        crate::fault::check("search.before_apply", kind)?;
        self.stop.check()?;
        queue::write(writer, changes, written)?;
        let rows = if end || written.rows.len() >= PROSE_COMMIT_ROWS {
            queue::commit(writer, written, Some(self.queue.location.paths()))?
        } else {
            vec![]
        };
        Ok(Some((
            last.unwrap_or(after),
            crate::text_rows::WrittenEntries::Prose(rows),
        )))
    }
}
