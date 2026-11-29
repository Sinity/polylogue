//! The search thread: shortly after rows commit, it reads the full-text
//! entries the writer queued in `search_pending` on its own read
//! connection, folds their text there, and sends each batch to the writer,
//! which only applies it ([`crate::text_rows::apply_entries`]). The writer
//! is the one connection that writes the index.

use super::*;
use crate::text_rows::{FIRST_SEARCH_KEY, LAST_SEARCH_KEY, SearchKey};
use std::sync::mpsc::{Sender, channel};

pub(super) type SearchReply = SyncSender<Result<()>>;

struct Fence {
    generation: String,
    through: SearchKey,
    reply: SearchReply,
}

/// The search thread's handle. Dropping it stops the thread.
pub(super) struct Search {
    wake: Option<SyncSender<()>>,
    fences: Sender<Fence>,
    stop: crate::cancellation::Cancellation,
    ready: Arc<std::sync::atomic::AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Search {
    pub(super) fn start(
        index_db: std::path::PathBuf,
        queue: WriterQueue,
        ready: bool,
        stop: crate::cancellation::Cancellation,
        cache_mib: i64,
    ) -> Result<Self> {
        let flag = Arc::new(std::sync::atomic::AtomicBool::new(ready));
        let (wake, rx) = sync_channel::<()>(1);
        let (fences, requests) = channel();
        let worker = Worker {
            index_db,
            queue,
            ready: flag.clone(),
            stop: stop.clone(),
            cache_mib,
            opened: None,
        };
        let handle =
            polylogue_model::spawn_named("polylogue-search", move || worker.run(rx, requests))?;
        Ok(Self {
            wake: Some(wake),
            fences,
            stop,
            ready: flag,
            handle: Some(handle),
        })
    }

    pub(super) fn wake(&self) {
        if let Some(w) = &self.wake {
            let _ = w.try_send(());
        }
    }

    pub(super) fn finish_through(
        &self,
        generation: String,
        through: SearchKey,
        reply: SearchReply,
    ) {
        if let Err(refused) = self.fences.send(Fence {
            generation,
            through,
            reply,
        }) {
            let _ = refused.0.reply.send(Err(StoreError::WriterGone));
        }
        self.wake();
    }

    /// The index has left its first build: the thread may open it.
    pub(super) fn ready(&self) {
        self.ready.store(true, std::sync::atomic::Ordering::Release);
        self.wake();
    }

    /// Ends the thread. The writer has stopped taking messages, so a batch
    /// the thread sends is refused rather than waiting.
    pub(super) fn stop(&mut self) {
        self.stop.cancel();
        self.wake.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for Search {
    fn drop(&mut self) {
        // A writer unwinding from a panic may still hold a batch the thread
        // waits on; it ends on its own once the queue is gone.
        if std::thread::panicking() {
            self.wake.take();
            return;
        }
        self.stop();
    }
}

/// The worker reads the installed WAL index. A private build completes
/// its own full-text files before installing them.
struct Worker {
    index_db: std::path::PathBuf,
    queue: WriterQueue,
    ready: Arc<std::sync::atomic::AtomicBool>,
    stop: crate::cancellation::Cancellation,
    cache_mib: i64,
    opened: Option<(Connection, String)>,
}

impl Worker {
    fn run(mut self, wake: Receiver<()>, requests: Receiver<Fence>) {
        let mut more = false;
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
            if !self.ready.load(std::sync::atomic::Ordering::Acquire) {
                continue;
            }
            let fences: Vec<_> = requests.try_iter().collect();
            if fences.is_empty() {
                // Check for requests between batches even when the queue
                // never empties.
                match self
                    .open()
                    .and_then(|()| self.batch(FIRST_SEARCH_KEY, LAST_SEARCH_KEY))
                {
                    Ok(Some(_)) => more = true,
                    Ok(None) => more = false,
                    Err(error) => {
                        more = false;
                        if !matches!(error, StoreError::WriterGone | StoreError::ScopeChanged) {
                            crate::log!(warning, "search thread: {error}");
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
                    let _ = fence.reply.send(result);
                }
                more = true;
            }
        }
    }

    fn open(&mut self) -> Result<()> {
        if self
            .opened
            .as_ref()
            .is_some_and(|(_, generation)| self.queue.published.is_generation(generation))
        {
            return Ok(());
        }
        self.opened.take();
        let conn = self
            .queue
            .location
            .open_index_connection(&self.index_db, crate::archive::index_build::Reads::Serving)?;
        conn.pragma_update(None, "cache_size", -(self.cache_mib * 1024))?;
        let stop = self.stop.clone();
        crate::cancellation::interrupt_on(&conn, move || stop.check())?;
        let generation = index_generation(&conn)?;
        self.opened = Some((conn, generation));
        Ok(())
    }

    fn finish(&self, fence: &Fence) -> Result<()> {
        if !self.queue.published.is_generation(&fence.generation) {
            return Err(StoreError::ScopeChanged);
        }
        // Walk the prefix present at the writer's boundary. New work above
        // `through`, or requeued behind this cursor, belongs to later upkeep.
        let mut after = FIRST_SEARCH_KEY;
        while let Some(next) = self.batch(after, fence.through)? {
            after = next;
        }
        Ok(())
    }

    fn batch(&self, after: SearchKey, through: SearchKey) -> Result<Option<SearchKey>> {
        self.stop.check()?;
        let (conn, generation) = self.opened.as_ref().expect("search index was opened");
        if !self.queue.published.is_generation(generation) {
            return Err(StoreError::ScopeChanged);
        }
        let kind = if through == LAST_SEARCH_KEY {
            "background"
        } else {
            "finish"
        };
        crate::fault::check("search.read_queue", kind)?;
        let entries = crate::text_rows::pending_entries(
            conn,
            crate::text_rows::SEARCH_BYTES,
            after,
            through,
        )?;
        let Some((len, last)) = entries.progress() else {
            if !self.queue.published.is_generation(generation) {
                return Err(StoreError::ScopeChanged);
            }
            return Ok(None);
        };
        crate::fault::check("search.before_apply", kind)?;
        self.stop.check()?;
        let applied = self
            .queue
            .ask(|reply| Msg::SearchWrite(generation.clone(), Box::new(entries), reply))?;
        // If a row changed after this read, revisit just this range. Rows
        // that were settled are gone; the changed row still needs applying.
        Ok(Some(if applied == len { last } else { after }))
    }
}
