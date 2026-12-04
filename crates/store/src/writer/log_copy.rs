//! Copies the main index log beside ordinary writes. The amount committed
//! to the current WAL, rather than its allocation on disk, drives requests.
//! A reader can hold the log in use even after every page was copied. At
//! that point only foreground writes go ahead until the WAL can be reused.

use super::{IndexWriterMessage, WriterQueue};
use crate::Result;
use rusqlite::{Connection, OpenFlags};
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub(super) struct Limits {
    pub copy_bytes: u64,
    pub hold_at_bytes: u64,
}

pub(super) const LIMITS: Limits = Limits {
    copy_bytes: crate::archive::LOG_RESTART_BYTES,
    hold_at_bytes: 256 << 20,
};

/// After a reader or writer kept a large log pinned, let it finish before
/// asking SQLite to truncate the log again.
pub(super) const RETRY: Duration = Duration::from_millis(250);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Copy,
    Truncate,
}

/// One checkpoint's result. SQLite reports the committed and the already
/// copied frames in this WAL, including pages copied by earlier attempts.
pub(super) struct Copied {
    pub pending_frames: Option<u64>,
    pub incomplete: bool,
    pub truncated: bool,
    pub elapsed: Duration,
}

pub(super) struct LogCopier {
    start: Option<SyncSender<Mode>>,
    handle: Option<JoinHandle<()>>,
    limits: Limits,
    active: bool,
    last_copy_at: u64,
    retry_at: Instant,
}

impl LogCopier {
    pub(super) fn start(index_db: PathBuf, queue: WriterQueue, limits: Limits) -> Result<Self> {
        let conn = Connection::open_with_flags(
            &index_db,
            OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        // Under pressure TRUNCATE is only useful if it can take the locks
        // immediately. Waiting there would block new foreground writes.
        conn.busy_timeout(Duration::ZERO)?;
        let (start, started) = sync_channel(1);
        let handle = polylogue_model::spawn_named("polylogue-log-copy", move || {
            run(&conn, &started, &queue)
        })?;
        Ok(Self {
            start: Some(start),
            handle: Some(handle),
            limits,
            active: false,
            last_copy_at: 0,
            retry_at: Instant::now(),
        })
    }

    pub(super) fn holds_background(&self, bytes: u64) -> bool {
        bytes >= self.limits.hold_at_bytes
    }

    /// A background attempt after another interval of frames. A lower frame
    /// count means the writer began using the WAL from its start again.
    pub(super) fn copy(&mut self, bytes: u64) {
        if bytes < self.last_copy_at {
            self.last_copy_at = 0;
        }
        let now = Instant::now();
        let mode = if self.holds_background(bytes) {
            if now < self.retry_at {
                return;
            }
            Mode::Truncate
        } else if bytes - self.last_copy_at >= self.limits.copy_bytes {
            Mode::Copy
        } else {
            return;
        };
        if !self.active
            && self
                .start
                .as_ref()
                .is_some_and(|start| start.try_send(mode).is_ok())
        {
            self.active = true;
            self.last_copy_at = bytes;
        }
    }

    /// The writer wakes on the result of an active copy. Otherwise it wakes
    /// at the next pressure retry, even when no new requests arrive.
    pub(super) fn retry_in(&self) -> Option<Duration> {
        (!self.active).then(|| self.retry_at.saturating_duration_since(Instant::now()))
    }

    pub(super) fn finished(&mut self, copied: &Copied) {
        self.active = false;
        self.retry_at = Instant::now() + RETRY;
        if copied.truncated {
            self.last_copy_at = 0;
        }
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

fn run(conn: &Connection, started: &Receiver<Mode>, queue: &WriterQueue) {
    while let Ok(mode) = started.recv() {
        let _doing = crate::activity::doing("copying the index log into the index");
        let start = Instant::now();
        let result = (|| -> Result<(bool, i64, i64)> {
            crate::fault::check("write.checkpoint", &queue.location.root.to_string_lossy())?;
            let checkpoint =
                |sql| conn.query_row(sql, [], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)));
            let passive = checkpoint("PRAGMA main.wal_checkpoint(PASSIVE)")?;
            if mode == Mode::Truncate
                && matches!(passive, (false, frames, copied) if frames >= 0 && frames == copied)
            {
                // Copy without the writer lock first. Truncation then holds
                // it only to reuse the WAL and catch up any intervening work.
                Ok(checkpoint("PRAGMA main.wal_checkpoint(TRUNCATE)")?)
            } else {
                Ok(passive)
            }
        })();
        let (busy, frames, copied) = match result {
            Ok(result) => result,
            Err(error) => {
                crate::log!(warning, "copying the index log: {error}");
                (true, -1, -1)
            }
        };
        let pending_frames = if frames >= 0 && copied >= 0 {
            u64::try_from(frames - copied).ok()
        } else {
            None
        };
        let _ = queue.send(IndexWriterMessage::LogCopied(Copied {
            pending_frames,
            incomplete: busy || pending_frames != Some(0),
            truncated: mode == Mode::Truncate && !busy && frames == 0,
            elapsed: start.elapsed(),
        }));
    }
}
