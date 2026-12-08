//! Copying the index's write-ahead log into the index
//! (docs/architecture.md, index commits). After a batch commits with the
//! log grown past [`crate::archive::LOG_RESTART_BYTES`], this thread copies
//! the log on a connection of its own while the writer holds back the work
//! nobody waits for. Nothing is written to the log meanwhile, so each page
//! in it is copied once, and the writer's next batch, begun once the copy
//! is done, finds the log wholly copied and writes it again from its start.
//! Work somebody waits for (a live capture, a flush) is written at once all
//! the same: the log then starts over after a later batch. A reader still on
//! an earlier state of the log keeps the copy from reaching its end; the
//! copy then takes what it can and returns, and waits for such readers only
//! once the log holds [`crate::archive::LOG_LIMIT_BYTES`].

use super::{IndexWriterMessage, WriterQueue};
use crate::Result;
use rusqlite::{Connection, OpenFlags};
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// The copy thread's handle. Dropping it ends the thread after the copy in
/// progress.
pub(super) struct LogCopier {
    start: Option<SyncSender<bool>>,
    handle: Option<JoinHandle<()>>,
}

impl LogCopier {
    pub(super) fn start(index_db: PathBuf, queue: WriterQueue) -> Result<Self> {
        let conn = Connection::open_with_flags(
            &index_db,
            OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        let (start, started) = sync_channel(1);
        let handle = polylogue_model::spawn_named("polylogue-log-copy", move || {
            run(&conn, &started, &queue)
        })?;
        Ok(Self {
            start: Some(start),
            handle: Some(handle),
        })
    }

    /// Asks for one copy, which waits for readers still on an earlier
    /// state of the log only when `wait_for_readers`; whether the thread
    /// took the request. The writer is told when it is done
    /// ([`IndexWriterMessage::LogCopied`]).
    pub(super) fn copy(&self, wait_for_readers: bool) -> bool {
        self.start
            .as_ref()
            .is_some_and(|start| start.try_send(wait_for_readers).is_ok())
    }

    pub(super) fn stop(&mut self) {
        self.start.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for LogCopier {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Tells the writer a copy ended, however it ended: the writer holds work
/// back until it hears.
struct Done<'q> {
    queue: &'q WriterQueue,
    frames: u64,
    started: Instant,
}

impl Drop for Done<'_> {
    fn drop(&mut self) {
        let _ = self.queue.send(IndexWriterMessage::LogCopied(
            self.frames,
            self.started.elapsed(),
        ));
    }
}

fn run(conn: &Connection, started: &Receiver<bool>, queue: &WriterQueue) {
    while let Ok(wait_for_readers) = started.recv() {
        // A copy that does not wait takes what no reader or writer holds:
        // with no busy handler, SQLite copies as far as it can and returns.
        let wait = if wait_for_readers {
            crate::archive::LOG_RESTART_WAIT
        } else {
            Duration::ZERO
        };
        if let Err(error) = conn.busy_timeout(wait) {
            crate::log!(warning, "copying the index log: {error}");
        }
        let _doing = crate::activity::doing("copying the index log into the index");
        let mut done = Done {
            queue,
            frames: 0,
            started: Instant::now(),
        };
        match conn.query_row("PRAGMA main.wal_checkpoint(FULL)", [], |row| {
            row.get::<_, i64>(2)
        }) {
            Ok(frames) => done.frames = u64::try_from(frames).unwrap_or(0),
            // A failed copy loses nothing: the log stays for the next one.
            Err(error) => crate::log!(warning, "copying the index log: {error}"),
        }
    }
}

/// How long the writer waits to hear of a copy before it stops holding
/// work back: a copy that takes longer has met a failing disk.
pub(super) const COPY_LIMIT: Duration = Duration::from_secs(600);
