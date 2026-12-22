//! The snapshot lock: an OS lock on the `archive/` directory that lets a read
//! start on one consistent set of files. A reader holds it shared while one
//! statement starts its read, first on `index/index.db`, then on the archive
//! and full-text files. Archive and full-text commits take it exclusively
//! while becoming visible, and index installation holds it while replacing
//! the index file. Index transactions take no lock: the main index can commit
//! while a read opens because the other files stay as they were at the
//! instant main was pinned. Each archive writer's file commits without
//! syncing, and [`commit`] syncs that file's log after releasing the lock, so
//! a reader never waits for a disk sync. Search workers prepare their entries
//! outside the lock and release it before checkpoints. The directory inode
//! survives replacement of any database and keeps this lock separate from
//! SQLite's locks. Readers open it read-only, including on restored copies.
use crate::paths::HomePaths;
use crate::source::ArchiveSchema;
use crate::{Archive, Result, StoreError};
use std::cell::Cell;
use std::fs::{File, OpenOptions, TryLockError};
use std::marker::PhantomData;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

type FileIdentity = (u64, u64);
thread_local! {
    static HELD: Cell<Option<FileIdentity>> = const { Cell::new(None) };
}
fn identity(file: &File) -> std::io::Result<FileIdentity> {
    let metadata = file.metadata()?;
    Ok((metadata.dev(), metadata.ino()))
}

fn open_lock_directory(paths: &HomePaths) -> std::io::Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY)
        .open(paths.archive_dir())
}

/// Held exclusively, as the module describes. While holding it, do not
/// acquire a SQLite write lock on a database whose writer may be waiting here.
/// A second lock on the same thread refuses. The guard stays on the thread
/// whose lock state it clears on drop.
#[must_use]
pub(crate) struct SnapshotLock {
    key: FileIdentity,
    _file: File,
    _thread: PhantomData<*mut ()>,
}
impl Drop for SnapshotLock {
    fn drop(&mut self) {
        HELD.with(|held| {
            debug_assert_eq!(held.get(), Some(self.key));
            held.set(None);
        });
        // Closing the independently opened descriptor releases its OS flock.
    }
}

pub(crate) fn hold(paths: &HomePaths) -> Result<SnapshotLock> {
    hold_with_wait(paths, || Ok(()))
}

pub(crate) fn hold_with_wait(
    paths: &HomePaths,
    on_wait: impl FnOnce() -> Result<()>,
) -> Result<SnapshotLock> {
    let file = open_lock_directory(paths)?;
    let key = identity(&file)?;
    if HELD.with(|held| held.get().is_some()) {
        return Err(StoreError::internal(
            "this thread already holds the snapshot lock",
        ));
    }
    match file.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => {
            on_wait()?;
            file.lock()?;
        }
        Err(TryLockError::Error(error)) if error.kind() == std::io::ErrorKind::Interrupted => {
            file.lock()?;
        }
        Err(TryLockError::Error(error)) => return Err(error.into()),
    }
    HELD.with(|held| held.set(Some(key)));
    Ok(SnapshotLock {
        key,
        _file: file,
        _thread: PhantomData,
    })
}

/// Commits a transaction of the writer of the archive file attached as
/// `schema`, under the lock. The commit then reaches disk when the file's
/// log is synced, outside the lock: the writer's connection commits with
/// `synchronous=NORMAL`, and this sync returns before the commit is
/// acknowledged or anything is written after it, so the file is as safe on
/// disk as with `FULL` while readers that start meanwhile read the commit
/// instead of waiting for the disk.
///
/// A failed sync is recorded ([`crate::storage_failure`]) and stops the
/// writer thread (a panic) instead of returning an error: the commit is
/// already visible, so a retry would find it stored and answer success
/// without it reaching the disk. No writer starts again in this process.
pub(crate) fn commit(
    tx: rusqlite::Transaction<'_>,
    paths: &HomePaths,
    schema: ArchiveSchema,
) -> Result<()> {
    commit_checked(tx, paths, schema, || Ok(()))
}

/// Check the supplying selection after waiting for the snapshot lock.
/// Installation takes the same lock. No work that waits on a writer belongs here.
pub(crate) fn commit_checked(
    tx: rusqlite::Transaction<'_>,
    paths: &HomePaths,
    schema: ArchiveSchema,
    check: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let lock = hold_with_wait(paths, || {
        crate::fault::check("write.wait_snapshot_lock", schema.name())
    })?;
    check()?;
    let committed = tx.commit();
    drop(lock);
    committed?;
    let log = log_of(&schema.path(paths));
    if let Err(error) = sync_archive_log(&log) {
        let failure = crate::storage_failure::StorageFailure::record_sync_failure(log, &error);
        panic!("{failure}");
    }
    Ok(())
}

/// Syncs an archive file and its log before its writer serves anything, so
/// what an earlier process committed and the kernel still holds is written
/// before this writer acknowledges a retry that finds it stored. It cannot
/// repair an earlier failed sync in this boot, which is why a writer refuses
/// to start once one is recorded.
pub(crate) fn sync_at_start(paths: &HomePaths, schema: ArchiveSchema) -> Result<()> {
    if let Some(failure) = crate::storage_failure::recorded() {
        return Err(StoreError::StorageFailed(failure));
    }
    let database = schema.path(paths);
    let log = log_of(&database);
    let (path, synced) = if log.exists() {
        let synced = sync_archive_log(&log);
        (log, synced)
    } else {
        let synced = File::open(&database)
            .and_then(|file| file.sync_all())
            .map_err(StoreError::from);
        (database, synced)
    };
    synced.map_err(|error| {
        let failure = crate::storage_failure::StorageFailure::record_sync_failure(path, &error);
        StoreError::StorageFailed(failure)
    })
}

/// Syncs the log of the full-text file `database` before the index forgets
/// which entries it was to hold. The file commits without syncing, and the
/// index's own log may reach the disk first: a power cut would then lose
/// entries nothing asks for again. A failed sync stops writing as one of an
/// archive file does, because rewriting the entries would append them after
/// frames that may never have been written, and a later sync could succeed
/// without them.
pub(crate) fn sync_full_text(database: &Path) -> Result<()> {
    if let Some(failure) = crate::storage_failure::recorded() {
        return Err(StoreError::StorageFailed(failure));
    }
    let log = log_of(database);
    let synced = crate::fault::check("search.sync", "").and_then(|()| sync_log(&log));
    synced.map_err(|error| {
        StoreError::StorageFailed(crate::storage_failure::StorageFailure::record_sync_failure(
            log, &error,
        ))
    })
}

fn sync_archive_log(log: &Path) -> Result<()> {
    crate::fault::check("write.archive_sync", "")?;
    sync_log(log)
}

fn sync_log(log: &Path) -> Result<()> {
    File::open(log)?.sync_data()?;
    Ok(())
}

fn log_of(database: &Path) -> PathBuf {
    let mut log = database.as_os_str().to_owned();
    log.push("-wal");
    log.into()
}

/// Takes the lock shared for a reader's first read; the caller drops the
/// returned file once its read transaction has started. `wait` runs the
/// reader's stop and interrupt checks while a writer holds the lock.
pub(crate) fn wait_shared(
    archive: &Archive,
    mut wait: impl FnMut() -> Result<()>,
) -> Result<Option<File>> {
    let file = open_lock_directory(&archive.paths)?;
    let key = identity(&file)?;
    if HELD.with(|held| held.get() == Some(key)) {
        return Err(StoreError::internal(
            "cannot start a read while this thread holds the snapshot lock",
        ));
    }
    loop {
        match file.try_lock_shared() {
            Ok(()) => return Ok(Some(file)),
            Err(TryLockError::WouldBlock) => wait()?,
            Err(TryLockError::Error(error)) if error.kind() == std::io::ErrorKind::Interrupted => {
                wait()?
            }
            Err(TryLockError::Error(error)) => return Err(error.into()),
        }
    }
}

#[cfg(test)]
mod tests;
