//! The search threads (layout/WRITE-PATH.md step 3): one per full-text file
//! ([`crate::search::files::FILES`]). Shortly after rows commit, each reads
//! the queued changes to its file's entries (`search_pending`) on its own
//! read connection of the index, folds their text, and writes them into its
//! file on a connection of its own, so full-text writes leave the writer
//! thread and the files are written in parallel. It then asks the writer to
//! settle the queue rows its entries answer
//! ([`crate::text_rows::settle_entries`]): the writer is the one connection
//! that writes the index. It goes on to its next batch without waiting for
//! that answer, up to [`SETTLES_IN_FLIGHT`] unanswered: the writer settles
//! in its next turn, and a turn can wait behind a commit or a copy of the
//! index log for seconds, so a thread that waited for every answer spent
//! nearly all its time waiting.

use super::*;
use crate::text_rows::{FIRST_SEARCH_KEY, LAST_SEARCH_KEY, SearchKey};
use std::sync::mpsc::{Sender, channel};

pub(super) type SearchReply = SyncSender<Result<()>>;

/// A wait for the queue up to `through` to be settled in every file: the
/// last file thread to finish answers.
struct Fence {
    through: SearchKey,
    /// Taken when the file thread answers; a fence its thread never
    /// answers (the thread stopped first) answers as stopped when dropped.
    shared: Option<Arc<FenceReply>>,
}

impl Fence {
    fn answer(mut self, result: Result<()>) {
        if let Some(shared) = self.shared.take() {
            shared.done(result);
        }
    }
}

impl Drop for Fence {
    fn drop(&mut self) {
        if let Some(shared) = self.shared.take() {
            shared.done(Err(StoreError::Stopped));
        }
    }
}

struct FenceReply {
    /// File threads still walking, and the first failure.
    left: Mutex<(usize, Option<StoreError>)>,
    reply: SearchReply,
}

impl FenceReply {
    fn done(&self, result: Result<()>) {
        let mut left = self.left.lock().unwrap_or_else(|e| e.into_inner());
        left.0 -= 1;
        if let Err(error) = result
            && left.1.is_none()
        {
            left.1 = Some(error);
        }
        if left.0 == 0 {
            let _ = self.reply.send(match left.1.take() {
                Some(error) => Err(error),
                None => Ok(()),
            });
        }
    }
}

/// Settle requests a search thread sends before it waits for the oldest
/// answer. The writer takes every request waiting at its turn together, so
/// this bounds what a thread has written to its file and not yet settled
/// (a batch is up to [`crate::text_rows::SEARCH_BYTES`] of text), not the
/// writer's turns.
const SETTLES_IN_FLIGHT: usize = 4;

/// One file thread's handle.
struct FileThread {
    wake: Option<SyncSender<()>>,
    fences: Sender<Fence>,
    handle: Option<JoinHandle<()>>,
}

/// The search threads' handle. Dropping it stops them.
pub(super) struct Search {
    files: Vec<FileThread>,
    stop: crate::cancellation::Cancellation,
}

impl Search {
    pub(super) fn start(
        index_db: std::path::PathBuf,
        queue: WriterQueue,
        stop: crate::cancellation::Cancellation,
        cache_mib: i64,
    ) -> Result<Self> {
        let mut files = Vec::with_capacity(crate::search::files::FILES);
        for file in 0..crate::search::files::FILES {
            let (wake, rx) = sync_channel::<()>(1);
            let (fences, requests) = channel();
            let worker = Worker {
                file,
                index_db: index_db.clone(),
                queue: queue.clone(),
                stop: stop.clone(),
                cache_mib,
                opened: None,
                settling: std::collections::VecDeque::new(),
            };
            let handle =
                polylogue_model::spawn_named(format!("polylogue-search-{file}"), move || {
                    worker.run(rx, requests)
                })?;
            files.push(FileThread {
                wake: Some(wake),
                fences,
                handle: Some(handle),
            });
        }
        Ok(Self { files, stop })
    }

    pub(super) fn wake(&self) {
        for file in &self.files {
            if let Some(w) = &file.wake {
                let _ = w.try_send(());
            }
        }
    }

    /// Answers `reply` once every file thread has settled the queue up to
    /// `through`.
    pub(super) fn finish_through(&self, through: SearchKey, reply: SearchReply) {
        let shared = Arc::new(FenceReply {
            left: Mutex::new((self.files.len(), None)),
            reply,
        });
        for file in &self.files {
            let fence = Fence {
                through,
                shared: Some(Arc::clone(&shared)),
            };
            if let Err(refused) = file.fences.send(fence) {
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
            if let Some(h) = file.handle.take() {
                let _ = h.join();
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
struct Worker {
    file: usize,
    index_db: std::path::PathBuf,
    queue: WriterQueue,
    stop: crate::cancellation::Cancellation,
    cache_mib: i64,
    /// The index read connection, the file's write connection and its
    /// page size.
    opened: Option<(Connection, Connection, u64)>,
    /// Answers to settle requests sent and not yet received, oldest first.
    settling: std::collections::VecDeque<Receiver<Result<u64>>>,
}

impl Worker {
    fn run(mut self, wake: Receiver<()>, requests: Receiver<Fence>) {
        let mut more = false;
        // Where the walk of the queue is; `None` starts it from the first row.
        let mut after = None;
        loop {
            if !more {
                match wake.recv_timeout(std::time::Duration::from_secs(1)) {
                    Ok(()) | Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
                }
            }
            if self.stop.is_cancelled() {
                return;
            }
            let fences: Vec<_> = requests.try_iter().collect();
            if fences.is_empty() {
                // Entries the writer settled in its open batch read as
                // queued here until that batch commits: the walk goes on
                // past them, and starts again from the first row only once
                // they are committed (a commit wakes this thread).
                let settles_open = Arc::clone(&self.queue.settles_open);
                let settles_open = || settles_open.load(std::sync::atomic::Ordering::Acquire);
                if after.is_none() && settles_open() {
                    more = false;
                    continue;
                }
                // Check for requests between batches even when the queue
                // never empties.
                match self
                    .open()
                    .and_then(|()| self.batch(after.unwrap_or(FIRST_SEARCH_KEY), LAST_SEARCH_KEY))
                {
                    Ok(Some(next)) => {
                        after = Some(next);
                        more = true;
                    }
                    Ok(None) => {
                        // The end: a walk that started from the first row
                        // found nothing more; one that started further on
                        // goes back for what a later write left behind it,
                        // once what it wrote is settled, so it does not
                        // read those entries again.
                        match self.settled() {
                            Ok(()) => more = after.take().is_some() && !settles_open(),
                            Err(error) => {
                                after = None;
                                more = false;
                                if !matches!(error, StoreError::WriterGone) {
                                    crate::log!(warning, "search thread {}: {error}", self.file);
                                }
                            }
                        }
                    }
                    Err(error) => {
                        let _ = self.settled();
                        after = None;
                        more = false;
                        if !matches!(error, StoreError::WriterGone | StoreError::ScopeChanged) {
                            crate::log!(warning, "search thread {}: {error}", self.file);
                        }
                    }
                }
            } else {
                let opened = self.open();
                for fence in fences {
                    let result = match &opened {
                        Ok(()) => self.finish(&fence),
                        Err(error) => Err(StoreError::Failed(polylogue_model::Failure::new(
                            "open the search index",
                            error,
                        ))),
                    };
                    fence.answer(result);
                }
                after = None;
                more = true;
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
        // This thread copies its file's log itself, between two of its
        // transactions ([`crate::archive::copy_and_truncate_log`]).
        file.pragma_update(None, "wal_autocheckpoint", 0)?;
        let page: u64 = file.query_row("PRAGMA main.page_size", [], |row| row.get(0))?;
        crate::archive::count_log_frames(&file);
        self.opened = Some((index, file, page));
        Ok(())
    }

    fn finish(&mut self, fence: &Fence) -> Result<()> {
        // What earlier walks wrote is settled first: a batch here reads the
        // queue rows those settles answer.
        self.settled()?;
        // Walk the prefix present at the writer's boundary. New work above
        // `through`, or requeued behind this cursor, belongs to later catch-up.
        let mut after = FIRST_SEARCH_KEY;
        while let Some(next) = self.batch(after, fence.through)? {
            after = next;
        }
        self.settled()
    }

    /// Waits for every settle request sent; the first failure.
    fn settled(&mut self) -> Result<()> {
        let mut result = Ok(());
        while let Some(answer) = self.settling.pop_front() {
            let answered = answer
                .recv()
                .map_err(|_| StoreError::WriterGone)
                .and_then(|settled| settled.map(|_| ()));
            if result.is_ok() {
                result = answered;
            }
        }
        result
    }

    fn batch(&mut self, after: SearchKey, through: SearchKey) -> Result<Option<SearchKey>> {
        self.stop.check()?;
        let (index, file, page) = self.opened.as_ref().expect("search index was opened");
        let kind = if through == LAST_SEARCH_KEY {
            "background"
        } else {
            "finish"
        };
        crate::fault::check("search.read_queue", kind)?;
        let entries = crate::text_rows::pending_entries(
            index,
            crate::text_rows::SEARCH_BYTES,
            after,
            through,
            Some(self.file),
        )?;
        let Some(last) = entries.last_key() else {
            return Ok(None);
        };
        crate::fault::check("search.before_apply", kind)?;
        self.stop.check()?;
        let written = crate::text_rows::write_file_entries(file, index, entries)?;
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
            .send(IndexWriterMessage::SearchSettle(Box::new(written), reply))
            .map_err(|_| StoreError::WriterGone)?;
        self.settling.push_back(answer);
        // A later commit that overtook this read leaves its queue row for
        // ordinary catch-up. It cannot keep the older request here.
        if self.settling.len() > SETTLES_IN_FLIGHT
            && let Some(oldest) = self.settling.pop_front()
        {
            oldest.recv().map_err(|_| StoreError::WriterGone)??;
        }
        Ok(Some(last))
    }
}
