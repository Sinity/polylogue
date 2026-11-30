//! The index's checkpoint thread (layout/WRITE-PATH.md 2.5): it copies the
//! index's write-ahead log, and each full-text file's, into the database
//! files on a connection of its own, so the writer never stops for a
//! checkpoint. A passive checkpoint runs once a log holds a window of
//! frames not yet copied ([`window`], [`full`]); the writer still starts
//! its logs over when it is idle ([`super::Inner::restart_full_logs`]).

use crate::Result;
use rusqlite::{Connection, OpenFlags};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// The smallest log a checkpoint waits for. A random page that many
/// transactions write is copied into the index once per checkpoint, so a
/// large window copies each such page fewer times; 512 MiB is the design's
/// floor, reached early in a catch-up.
const LOG_FLOOR: u64 = 512 << 20;

/// Above the floor, the window is this share of the database file: it grows
/// with the index (about 2.4 GiB at 38 GB) so the checkpoint keeps
/// coalescing random pages as they spread over more of the file.
const LOG_SHARE: u64 = 16;

/// How long a checkpoint waits for the database lock a reader or the writer
/// holds before trying again at the next wake.
const BUSY_WAIT: Duration = Duration::from_millis(100);

/// Frames in the index's log after the writer's last commit, as SQLite's
/// write-ahead log hook reports them, and how many times the log has
/// started over. A log file keeps its size once it has grown, and is
/// written again from its start after a checkpoint copied it all, so its
/// size does not say how much it holds that is not yet copied.
static INDEX_LOG_FRAMES: AtomicI64 = AtomicI64::new(0);
static INDEX_LOG_STARTS: AtomicI64 = AtomicI64::new(0);
/// The start the index's log was on at its last checkpoint, and the frames
/// that checkpoint had copied (-1 before the first).
static INDEX_LOG_COPIED: [AtomicI64; 2] = [AtomicI64::new(0), AtomicI64::new(-1)];

/// Makes the index writer's commits report the frames in its log.
pub(super) fn count_frames(index: &Connection) {
    index.wal_hook(Some(
        |wal: &rusqlite::hooks::Wal, frames: std::ffi::c_int| {
            if wal.name() == c"main" {
                let frames = i64::from(frames);
                // Fewer frames than after the commit before: the log started over.
                if INDEX_LOG_FRAMES.swap(frames, Ordering::Relaxed) > frames {
                    INDEX_LOG_STARTS.fetch_add(1, Ordering::Relaxed);
                }
            }
            Ok(())
        },
    ));
}

/// The frames a log holds that no checkpoint has copied: all of `frames`
/// when it has started over since the checkpoint that copied `copied.1`
/// of them (on start `copied.0`; it is on start `starts` now).
fn uncopied(frames: i64, starts: i64, copied: (i64, i64)) -> i64 {
    if starts == copied.0 {
        frames.saturating_sub(copied.1.max(0))
    } else {
        frames
    }
}

/// Whether a log is copied now: its file exceeds `window`, and, where the
/// frames it holds are known, those not yet copied fill the window too. A
/// page many transactions write is then copied once per window of new
/// frames, not once per commit.
///
/// A log is written from its start again only once every frame in it has
/// been copied, so after a window's copy (`since_copy`: the log has not
/// started over since its last copy) the few frames each commit adds are
/// copied as they come, until the writer's next transaction finds the log
/// wholly copied and starts it over. Without that the log would only grow:
/// the writer does not pause, so a copy that waits for a whole window is
/// never the last word. A reader holding an earlier state of the log holds
/// those copies back, and they then copy nothing until it is done.
fn full(log_bytes: u64, window: u64, uncopied: Option<i64>, page: i64, since_copy: bool) -> bool {
    log_bytes > window
        && uncopied.is_none_or(|frames| {
            u64::try_from(frames.saturating_mul(page)).unwrap_or(0) > window
                || (since_copy && frames > 0)
        })
}

/// The log size above which a database file of `database` bytes is
/// checkpointed.
pub(super) fn window(database: u64) -> u64 {
    LOG_FLOOR.max(database / LOG_SHARE)
}

/// The checkpoint thread's handle. Dropping it ends the thread after the
/// checkpoint in progress.
pub(super) struct Checkpointer {
    wake: Option<SyncSender<()>>,
    handle: Option<JoinHandle<()>>,
}

impl Checkpointer {
    /// Starts the thread for the index at `index_db`.
    pub(super) fn start(index_db: PathBuf) -> Result<Self> {
        let conn = Connection::open_with_flags(
            &index_db,
            OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        conn.busy_timeout(BUSY_WAIT)?;
        crate::search::files::attach(&conn)?;
        let mut logs = vec![("main".to_owned(), index_db.clone())];
        if let Some(files) = crate::search::files::paths(&conn)? {
            logs.extend(
                files
                    .into_iter()
                    .enumerate()
                    .map(|(n, path)| (crate::search::files::schema(n), path)),
            );
        }
        // One wake waits while a checkpoint runs; more coalesce into it.
        let (wake, woken) = sync_channel(1);
        let handle = polylogue_model::spawn_named("polylogue-checkpoint", move || {
            run(&conn, &logs, &woken)
        })?;
        Ok(Self {
            wake: Some(wake),
            handle: Some(handle),
        })
    }

    /// Asks the thread to look at the logs' sizes: the writer committed.
    pub(super) fn wake(&self) {
        if let Some(wake) = &self.wake {
            match wake.try_send(()) {
                Ok(()) | Err(TrySendError::Full(())) | Err(TrySendError::Disconnected(())) => {}
            }
        }
    }

    pub(super) fn stop(&mut self) {
        self.wake.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for Checkpointer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run(conn: &Connection, logs: &[(String, PathBuf)], woken: &Receiver<()>) {
    // Each log's frames and frames copied at its last checkpoint: SQLite
    // reports the log's totals, which a later checkpoint of the same log
    // reports again.
    let mut seen = vec![(0_i64, 0_i64); logs.len()];
    while woken.recv().is_ok() {
        for ((schema, path), seen) in logs.iter().zip(&mut seen) {
            if let Err(error) = checkpoint_if_full(conn, schema, path, seen) {
                // A failed checkpoint loses nothing: the log stays and the
                // next one copies it.
                crate::log!(warning, "index checkpoint of {}: {error}", path.display());
            }
        }
    }
}

/// Copies `schema`'s log into its database file when the log exceeds its
/// window; records the pages copied since `seen` (the log's frames and
/// frames copied at its last checkpoint).
fn checkpoint_if_full(
    conn: &Connection,
    schema: &str,
    path: &Path,
    seen: &mut (i64, i64),
) -> Result<()> {
    let size = |path: &Path| match std::fs::metadata(path) {
        Ok(metadata) => Ok(metadata.len()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(0),
        Err(error) => Err(error),
    };
    let mut log = path.as_os_str().to_owned();
    log.push("-wal");
    let (log_bytes, window) = (size(Path::new(&log))?, window(size(path)?));
    if log_bytes <= window {
        return Ok(());
    }
    // Only the index's own log reports its frames: the full-text files'
    // logs are written by their own threads and judged by size.
    let starts = INDEX_LOG_STARTS.load(Ordering::Relaxed);
    let copied = (
        INDEX_LOG_COPIED[0].load(Ordering::Relaxed),
        INDEX_LOG_COPIED[1].load(Ordering::Relaxed),
    );
    let held = (schema == "main")
        .then(|| uncopied(INDEX_LOG_FRAMES.load(Ordering::Relaxed), starts, copied));
    // The log was copied on the start it is still on.
    let since_copy = copied.1 >= 0 && copied.0 == starts;
    let page: i64 = conn.query_row(&format!("PRAGMA {schema}.page_size"), [], |row| row.get(0))?;
    if !full(log_bytes, window, held, page, since_copy) {
        return Ok(());
    }
    let _doing = crate::activity::doing("checkpointing the index log");
    let started = Instant::now();
    let (_busy, frames, copied): (i64, i64, i64) = conn.query_row(
        &format!("PRAGMA {schema}.wal_checkpoint(PASSIVE)"),
        [],
        |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
    )?;
    if schema == "main" {
        INDEX_LOG_COPIED[0].store(starts, Ordering::Relaxed);
        INDEX_LOG_COPIED[1].store(copied, Ordering::Relaxed);
    }
    // A log that started over since the last checkpoint counts from zero.
    let before = if frames >= seen.0 { seen.1 } else { 0 };
    *seen = (frames, copied);
    super::record::checkpointed(
        u64::try_from(copied - before).unwrap_or(0),
        started.elapsed(),
    );
    Ok(())
}

#[cfg(test)]
mod tests;
