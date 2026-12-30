//! Copying the index's write-ahead log into the index
//! (docs/architecture.md, index commits). After a batch commits with the
//! log grown past [`crate::archive::LOG_RESTART_BYTES`], this thread copies
//! the log on a connection of its own while the writer holds back the work
//! nobody waits for. The copy leaves the write lock available
//! for work somebody waits for. The writer then truncates the wholly copied log
//! on its own connection ([`truncate_copied`]), so its next batch appends
//! to an empty file: written again from its start in place, a log of a
//! gigabyte that has left memory is read back from the drive, since a frame
//! (a page and its header) never covers whole pages of the file and each
//! write fills part of a page the file system must read first. This thread
//! does not truncate: starting the log over rewrites its header, and a
//! connection that finds the header rewritten by another drops its whole
//! page cache, up to 2 GiB while the index fills. A reader on the
//! log keeps it from being truncated; while it stays, the next batch
//! appends.
//! Work somebody waits for (a live capture, a flush) is written at once all
//! the same: the log then starts over after a later batch. A reader still on
//! an earlier state of the log keeps the copy from reaching its end; the
//! copy then takes what it can and returns, and waits for such readers only
//! once the log holds [`crate::archive::LOG_LIMIT_BYTES`], and then at most
//! [`crate::archive::LOG_RESTART_WAIT`] per copy: a reader that lasts longer
//! leaves the log growing until it ends.
//! The copy starts after a commit leaves the log at 64 MiB or more. From
//! 1 GiB the writer keeps holding back unwaited work and copies again until
//! the log is truncated, so beyond 1 GiB it takes in only the open batch,
//! what somebody waits for and what following the archive writes; after a
//! minute it goes on and logs why. After that, each copy triggered by new
//! growth still gets one retry if overtaken, without starting another minute
//! of retries. A copy a commit overtook leaves only what
//! that commit wrote: the next copy holds back every write for a moment, so that
//! captures that never pause cannot overtake each copy. The moment is
//! [`ALL_HELD`]. It doubles, up to [`ALL_HELD_MOST`], each time it ended before
//! the copy it was for did: how long a copy and its sync take is up to the
//! drive. Holding writes gains nothing against a reader, so a copy that one
//! kept waiting or stopped short never lengthens it and ends it at once.
//! The writer counts copies a reader cut
//! short, truncations a reader refused, the largest log a batch left and the
//! time it held work back. Each full-text file's thread copies and
//! truncates its own log with the same wait, holding back only its own
//! work.

use super::{IndexWriterMessage, WriterQueue};
use crate::Result;
use rusqlite::{Connection, OpenFlags};
use std::path::PathBuf;
use std::sync::Arc;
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
    pub(super) fn start(index_db: PathBuf, queue: Arc<WriterQueue>) -> Result<Self> {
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
        if let Some(handle) = self.handle.take()
            && handle.join().is_err()
        {
            crate::log!(error, "log copier panicked during execution");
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
    copied: Option<Copied>,
}

impl Drop for Done<'_> {
    fn drop(&mut self) {
        // An exited writer has no remaining work blocked on this copy.
        self.queue
            .send(IndexWriterMessage::LogCopied(
                self.copied.unwrap_or_default(),
            ))
            .ok();
    }
}

fn run(conn: &Connection, started: &Receiver<bool>, queue: &WriterQueue) {
    let mut last_copy: Option<Instant> = None;
    while let Ok(wait_for_readers) = started.recv() {
        let wait = if wait_for_readers {
            // A reader on the last frame allows a complete passive copy
            // but prevents truncation. Pace retries here, off the writer,
            // even when every passive copy completes immediately.
            if let Some(at) = last_copy {
                std::thread::sleep(RETRY.saturating_sub(at.elapsed()));
            }
            crate::archive::LOG_RESTART_WAIT
        } else {
            Duration::ZERO
        };
        let _doing: crate::activity::ActivityGuard =
            crate::activity::doing("copying the index log into the index");
        let mut done = Done {
            queue,
            copied: None,
        };
        crate::fault::check("index.log_copy", "").ok();
        last_copy = Some(Instant::now());
        match copy(conn, wait).and_then(|copied| sync(conn).map(|()| copied)) {
            Ok(copied) => done.copied = Some(copied),
            // A failed copy loses nothing: the log stays for the next one.
            Err(error) => {
                crate::write_failure::observe(conn, "index log copier", "copy", &error);
                crate::log!(warning, "copying the index log: {error}");
            }
        }
    }
}

const RETRY: Duration = Duration::from_millis(50);

/// How long the first copy after an overtaken one holds a write somebody
/// waits for. If the copy needs longer, the write goes on and the next hold
/// lasts twice as long.
pub(super) const ALL_HELD: Duration = Duration::from_millis(500);

/// The longest a write somebody waits for is held for the log at a time. The
/// copy it is held for has little to write: what came in during the copy
/// before, since that one was synced ([`sync`]). A drive that needs longer than this for that lets the log grow
/// until a copy is faster or the writes pause, which is better than an answer
/// that takes longer still.
pub(super) const ALL_HELD_MOST: Duration = Duration::from_secs(4);

/// The hold on every write while a copy makes good one a commit overtook.
#[derive(Debug, Clone, Copy)]
pub(super) struct AllHeld {
    /// Until when it lasts. Past that it stays set until the writes held so
    /// have gone on, and no new hold begins before: no write is caught by
    /// two of them.
    pub until: Option<Instant>,
    /// Until when the copy under way was to have every write held.
    for_copy: Option<Instant>,
    /// How long the next one lasts.
    next: Duration,
}

impl Default for AllHeld {
    fn default() -> Self {
        Self {
            until: None,
            for_copy: None,
            next: ALL_HELD,
        }
    }
}

impl AllHeld {
    pub(super) fn begin(&mut self, now: Instant) {
        if self.until.is_none() {
            self.until = Some(now + self.next);
            self.for_copy = self.until;
        }
    }

    pub(super) fn holds(&self, now: Instant) -> bool {
        self.until.is_some_and(|until| now < until)
    }

    /// Can an overtaken growth copy get one protected retry? Even if
    /// its hold expired and the writes went on, a retry is not itself a
    /// growth copy. Never catch a waiting write in a second hold either.
    pub(super) fn can_retry(&self) -> bool {
        self.for_copy.is_none() && self.until.is_none()
    }

    /// The writes it held have gone on.
    pub(super) fn end(&mut self) {
        self.until = None;
    }

    /// A copy ended at `now` and `kept` kept the log, or nothing did.
    pub(super) fn copy_ended(&mut self, kept: Option<Kept>, waited_for_reader: bool, now: Instant) {
        let held_until = self.for_copy.take();
        match kept {
            None => self.next = ALL_HELD,
            Some(Kept::Written | Kept::Batch) => {
                if !waited_for_reader && held_until.is_some_and(|until| until <= now) {
                    self.next = (self.next * 2).min(ALL_HELD_MOST);
                }
            }
            Some(Kept::Reader | Kept::ReaderAtEnd) => {
                self.until = self.until.map(|until| until.min(now));
            }
            Some(Kept::Failed) => {}
        }
    }
}

/// What one copy did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Copied {
    /// A reader on an earlier state of the log was still there when the
    /// wait ended: the log was copied only up to what that reader sees, and
    /// it cannot start over until the reader has moved on.
    pub busy: bool,
    /// It waited for such a reader, whether or not that one then moved on.
    pub waited_for_reader: bool,
    /// Frames in the log.
    pub log: u64,
    /// Frames in the log now copied into the index.
    pub frames: u64,
}

impl Copied {
    /// The log is wholly copied, so the next write would start it over.
    pub(super) fn whole(&self) -> bool {
        !self.busy && self.log > 0 && self.frames == self.log
    }
}

/// What kept a log from being truncated after a copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kept {
    /// A reader on an earlier state of the log stopped the copy short.
    Reader,
    /// A reader is still on the last frame of a wholly copied log.
    ReaderAtEnd,
    /// The writer committed while the log was copied.
    Written,
    /// The writer has a batch open.
    Batch,
    /// The copy or the truncation failed.
    Failed,
}

/// How often each reason kept the log, for the writer's warning.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct KeptCounts([u64; 5]);

impl KeptCounts {
    pub(super) fn add(&mut self, kept: Kept) {
        self.0[kept as usize] += 1;
    }
}

impl std::fmt::Display for KeptCounts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        const WHY: [&str; 5] = [
            "stopped short by a reader",
            "followed by a reader still on its end",
            "overtaken by a commit",
            "ended with a batch open",
            "failed",
        ];
        write!(f, "{} copies", self.0.iter().sum::<u64>())?;
        let counted = self.0.iter().zip(WHY).filter(|(count, _)| **count > 0);
        for (nth, (count, why)) in counted.enumerate() {
            write!(f, "{}{count} {why}", if nth == 0 { " (" } else { ", " })?;
        }
        if self.0.iter().any(|count| *count > 0) {
            write!(f, ")")?;
        }
        Ok(())
    }
}

/// Copies the log of `conn`'s main database into the database, waiting at
/// most `wait` for readers still on an earlier state of the log (with no
/// wait, SQLite copies as far as no reader or writer holds and returns).
/// The copy never makes the writer wait: a reader that outlasts the wait
/// leaves the log to grow by every later commit until it ends.
pub(super) fn copy(conn: &Connection, wait: Duration) -> Result<Copied> {
    // FULL holds the write lock even while waiting for readers or disk.
    // PASSIVE can copy a committed prefix alongside an open write batch.
    // It reports success even when readers kept it short of the end.
    let started = Instant::now();
    let mut waited_for_reader = false;
    loop {
        let (busy, log, frames) =
            conn.query_row("PRAGMA main.wal_checkpoint(PASSIVE)", [], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, i64>(2)?,
                ))
            })?;
        let copied = Copied {
            busy: busy != 0 || frames < log,
            waited_for_reader,
            log: u64::try_from(log).unwrap_or(0),
            frames: u64::try_from(frames).unwrap_or(0),
        };
        let left = wait.saturating_sub(started.elapsed());
        if !copied.busy || left.is_zero() {
            return Ok(copied);
        }
        waited_for_reader = true;
        std::thread::sleep(left.min(RETRY));
    }
}

/// Writes what copies left in the page cache to the drive. SQLite does that
/// at the end of a copy, but only if nothing was committed since it began:
/// the first copy that no commit overtook would otherwise have to write out
/// everything that all the overtaken ones before it copied, and it is the one
/// that holds every write.
#[allow(unsafe_code)]
fn sync(conn: &Connection) -> Result<()> {
    use rusqlite::ffi;
    let mut file: *mut ffi::sqlite3_file = std::ptr::null_mut();
    // SAFETY: the handle is this live connection's, which only this thread
    // uses. The file control stores one pointer, to the open database file
    // the connection keeps, and that file's methods live as long as it. A
    // descriptor of our own would drop SQLite's locks when it is closed.
    let rc = unsafe {
        let rc = ffi::sqlite3_file_control(
            conn.handle(),
            c"main".as_ptr(),
            ffi::SQLITE_FCNTL_FILE_POINTER,
            (&raw mut file).cast(),
        );
        match file.as_ref().and_then(|file| file.pMethods.as_ref()) {
            Some(methods) if rc == ffi::SQLITE_OK => methods
                .xSync
                .map_or(ffi::SQLITE_OK, |sync| sync(file, ffi::SQLITE_SYNC_NORMAL)),
            _ => rc,
        }
    };
    if rc == ffi::SQLITE_OK {
        Ok(())
    } else {
        Err(rusqlite::Error::SqliteFailure(ffi::Error::new(rc), None).into())
    }
}

/// Try once on the writing connection to preserve its page cache. A reader
/// can still hold the last frame after a complete copy. Waiting inside
/// TRUNCATE would stall live writes queued behind it.
pub(super) fn truncate_copied(conn: &Connection) -> Result<bool> {
    crate::activity::statements::busy_timeout(conn, Duration::ZERO)?;
    let busy = conn.query_row("PRAGMA main.wal_checkpoint(TRUNCATE)", [], |row| {
        row.get::<_, i64>(0)
    });
    crate::activity::statements::busy_timeout(conn, crate::archive::BUSY_TIMEOUT)?;
    Ok(busy? == 0)
}

/// How long the writer waits to hear of a copy before it stops holding
/// work back: a copy that takes longer has met a failing disk.
pub(super) const COPY_LIMIT: Duration = Duration::from_secs(600);

#[cfg(test)]
mod tests;
