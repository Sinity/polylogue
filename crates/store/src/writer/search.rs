//! The search threads (docs/search.md, Index maintenance): one per full-text file
//! ([`crate::search::files::FILES`]). Shortly after rows commit, each reads
//! the queued changes to its file's entries (`search_pending`) on its own
//! read connection of the index, folds their text, and writes them into its
//! file on a connection of its own, so full-text writes leave the writer
//! thread and the files are written in parallel. It then asks the writer to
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

/// A wait for the queue up to `through` to be settled in every file: the
/// last file thread to finish answers.
pub(super) struct SearchWait {
    through: SearchKey,
    /// Taken when the file thread answers; a wait its thread never
    /// answers (the thread stopped first) answers as stopped when dropped.
    shared: Option<Arc<SearchWaitReply>>,
}

impl SearchWait {
    /// One wait for each of `threads` file threads; the last to answer
    /// replies, with the first failure.
    pub(super) fn for_threads(
        through: SearchKey,
        threads: usize,
        reply: SearchReply,
        active: Option<Arc<std::sync::atomic::AtomicUsize>>,
    ) -> impl Iterator<Item = SearchWait> {
        if let Some(active) = &active {
            active.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
        let shared = Arc::new(SearchWaitReply {
            left: Mutex::new((threads, None)),
            reply,
            active,
        });
        (0..threads).map(move |_| SearchWait {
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
    /// File threads still walking, and the first failure.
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

/// One file thread's handle.
struct FileThread {
    wake: Option<SyncSender<()>>,
    waits: Sender<SearchWait>,
    handle: Option<JoinHandle<()>>,
}

/// The search threads' handle. Dropping it stops them.
pub(super) struct Search {
    files: Vec<FileThread>,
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
        let mut files = Vec::with_capacity(crate::search::files::FILES);
        for file in 0..crate::search::files::FILES {
            let (wake, rx) = sync_channel::<()>(1);
            let (waits, requests) = channel();
            let worker = Worker::new(
                file,
                index_db.clone(),
                queue.clone(),
                stop.clone(),
                cache_mib,
                crate::text_rows::SEARCH_BYTES,
            );
            let handle =
                polylogue_model::spawn_named(format!("polylogue-search-{file}"), move || {
                    worker.run(rx, requests)
                })?;
            files.push(FileThread {
                wake: Some(wake),
                waits,
                handle: Some(handle),
            });
        }
        Ok(Self {
            files,
            stop,
            waits: Arc::default(),
        })
    }

    pub(super) fn has_waits(&self) -> bool {
        self.waits.load(std::sync::atomic::Ordering::Acquire) > 0
    }

    pub(super) fn wake(&self) {
        for file in &self.files {
            if let Some(w) = &file.wake {
                // One wake covers all outstanding rows until the thread drains its queue.
                w.try_send(()).ok();
            }
        }
    }

    /// Answers `reply` once every file thread has settled the queue up to
    /// `through`.
    pub(super) fn finish_through(&self, through: SearchKey, reply: SearchReply) {
        let waits = SearchWait::for_threads(
            through,
            self.files.len(),
            reply,
            Some(Arc::clone(&self.waits)),
        );
        for (file, wait) in self.files.iter().zip(waits) {
            if let Err(refused) = file.waits.send(wait) {
                refused.0.answer(Err(StoreError::WriterGone));
            }
        }
        self.wake();
    }

    /// Ends the threads. The writer has stopped taking messages, so a batch
    /// a thread sends is refused rather than waiting.
    pub(super) fn stop(&mut self) {
        self.stop.cancel();
        for file in &mut self.files {
            file.wake.take();
        }
        for file in &mut self.files {
            if let Some(h) = file.handle.take()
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
            for file in &mut self.files {
                file.wake.take();
            }
            return;
        }
        self.stop();
    }
}

/// A file thread reads the index the writer writes on one connection and
/// writes its full-text file on another.
pub(super) struct Worker {
    file: usize,
    index_db: std::path::PathBuf,
    queue: Arc<WriterQueue>,
    stop: crate::cancellation::Cancellation,
    cache_mib: i64,
    /// The text a batch reads before it stops (it reads at least one row).
    batch_bytes: usize,
    /// The index read connection, the file's write connection and its
    /// page size.
    opened: Option<(Connection, Connection, u64)>,
    /// Answers to settle requests sent and not yet received, oldest first.
    settling: std::collections::VecDeque<Receiver<Result<u64>>>,
}

impl Worker {
    pub(super) fn new(
        file: usize,
        index_db: std::path::PathBuf,
        queue: Arc<WriterQueue>,
        stop: crate::cancellation::Cancellation,
        cache_mib: i64,
        batch_bytes: usize,
    ) -> Self {
        Self {
            file,
            index_db,
            queue,
            stop,
            cache_mib,
            batch_bytes,
            opened: None,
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
                if was_busy && let Some((index, file, _)) = self.opened.as_ref() {
                    crate::archive::shrink_memory(index);
                    crate::archive::shrink_memory(file);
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
                    crate::log!(warning, "search thread {}: {error}", self.file);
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
                    crate::log!(warning, "search thread {}: {error}", self.file);
                }
                false
            }
        }
    }

    fn open(&mut self) -> Result<()> {
        if self.opened.is_some() {
            return Ok(());
        }
        let index = self.queue.location.open_index_connection(&self.index_db)?;
        index.pragma_update(None, "cache_size", -(self.cache_mib * 1024))?;
        let stop = self.stop.clone();
        crate::cancellation::interrupt_on(&index, move || stop.check())?;
        let path = crate::search::files::paths(&index)?
            .and_then(|paths| paths.into_iter().nth(self.file))
            .ok_or_else(|| StoreError::internal("the index names no full-text file on disk"))?;
        let file = crate::archive::open_write(&path, self.cache_mib)?;
        file.busy_timeout(crate::archive::BUSY_TIMEOUT)?;
        crate::search::publication::prepare(&file, self.queue.location.paths())?;
        // This thread copies its file's log itself, between two of its
        // transactions ([`crate::archive::copy_and_truncate_log`]).
        file.pragma_update(None, "wal_autocheckpoint", 0)?;
        let page: u64 = file.query_row("PRAGMA main.page_size", [], |row| row.get(0))?;
        crate::archive::count_log_frames(&file);
        self.opened = Some((index, file, page));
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

    fn batch(&mut self, after: SearchKey, through: SearchKey) -> Result<Option<SearchKey>> {
        self.stop.check()?;
        if self.settling.len() >= SETTLES_IN_FLIGHT {
            self.wait_oldest()?;
        }
        let (index, file, page) = self.opened.as_ref().expect("search index was opened");
        let kind = if through == LAST_SEARCH_KEY {
            "background"
        } else {
            "finish"
        };
        crate::fault::check("search.read_queue", kind)?;
        let entries = crate::text_rows::pending_entries(
            index,
            self.batch_bytes,
            after,
            through,
            Some(self.file),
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
            crate::log!(
                warning,
                "search thread {}: copying its log: {error}",
                self.file
            );
        }
        let (reply, answer) = sync_channel(1);
        self.queue
            .send(IndexWriterMessage::SearchSettle(Box::new(written), reply))?;
        self.settling.push_back(answer);
        // A later commit that overtook this read leaves its queue row for
        // ordinary catch-up. It cannot keep the older request here.
        Ok(Some(last))
    }
}
