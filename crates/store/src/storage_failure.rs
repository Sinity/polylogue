//! A failed sync of the archive. After a sync fails the kernel may have
//! marked the unwritten pages clean, so no later sync in this boot, in this
//! process or another, can show that they reached the disk: the page cache
//! that still holds them survives a process restart. Writing therefore stops
//! for the rest of the boot. The process records the failure here; the
//! writer refuses to start once one is recorded, and the daemon stops with
//! its storage exit code and remembers the boot (docs/operations.md,
//! storage failure).
use crate::cancellation::Cancellation;
use polylogue_model::LockExt;
use std::path::PathBuf;
use std::sync::{LazyLock, Mutex};

/// Which file failed to sync, and how.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StorageFailure {
    pub path: PathBuf,
    pub message: String,
    /// The operating system's error number, when the failure came from it.
    pub errno: Option<i32>,
}

impl std::fmt::Display for StorageFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "storage I/O error syncing {}: {}",
            self.path.display(),
            self.message
        )?;
        if let Some(errno) = self.errno {
            write!(f, " (errno {errno})")?;
        }
        f.write_str("; writing stopped for this boot")
    }
}

impl StorageFailure {
    /// Records the failed sync of `path` for this process and returns it.
    pub(crate) fn record_sync_failure(path: PathBuf, error: &crate::StoreError) -> Self {
        let failure = Self::of(path, error);
        record(failure.clone());
        failure
    }

    fn of(path: PathBuf, error: &crate::StoreError) -> Self {
        let errno = match error {
            crate::StoreError::Io(error) | crate::StoreError::IoAt { source: error, .. } => {
                error.raw_os_error()
            }
            _ => None,
        };
        // The display names `path` already; an error naming its own path
        // gives only its cause.
        let message = match error {
            crate::StoreError::IoAt { source, .. } => source.to_string(),
            error => error.to_string(),
        };
        Self {
            path,
            message,
            errno,
        }
    }
}

static FAILED: Mutex<Option<StorageFailure>> = Mutex::new(None);
static NOTIFY: LazyLock<Cancellation> = LazyLock::new(Cancellation::default);

/// Records the first failure of this process; later ones keep the first.
pub(crate) fn record(failure: StorageFailure) {
    let mut failed = FAILED.locked();
    if failed.is_none() {
        *failed = Some(failure.clone());
        drop(failed);
        NOTIFY.cancel();
        crate::log!(error, "{failure}");
    }
}

/// The failure this process recorded, if any.
pub fn recorded() -> Option<StorageFailure> {
    FAILED.locked().clone()
}

/// Wakes the supervisor on the first failure, including one that raced
/// registration. The callback runs on the recording thread and may repeat.
pub fn on_failure(
    wake: impl Fn() + Send + Sync + 'static,
) -> crate::cancellation::CancellationWake {
    NOTIFY.on_cancel(wake)
}
