//! A daemon whose archive database failed a disk sync stops writing for the
//! rest of the boot (docs/operations.md, storage failure). The failure is
//! the daemon's published phase ([`super::phase`]), kept with the boot's
//! identifier. A later boot's identifier differs, so after a reboot the
//! daemon starts again.
use polylogue_store::storage_failure::StorageFailure;
use std::path::Path;

/// Why the daemon stopped, or refuses to start, in this boot.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct StorageStopped(pub String);

fn phase_path(paths: &crate::config::Paths, root: &Path) -> std::path::PathBuf {
    super::phase::path(&paths.socket(root))
}

/// The failure recorded for `root` in this boot, if there is one.
pub(crate) fn this_boot(paths: &crate::config::Paths, root: &Path) -> Option<StorageStopped> {
    match super::phase::current(&phase_path(paths, root)) {
        Ok(Some(record)) if record.phase == super::phase::Phase::StoppedForStorage => {
            Some(StorageStopped(format!(
                "{}; refusing to start until the machine has rebooted (docs/operations.md, storage failure)",
                record.failure.unwrap_or_default()
            )))
        }
        Ok(_) => None,
        // An unreadable record may hide a failure of this boot: refuse.
        Err(error) => Some(StorageStopped(format!(
            "the daemon's phase record could not be read ({error}); refusing to start (docs/operations.md, storage failure)"
        ))),
    }
}

/// Keeps `failure` for the rest of this boot. A machine without a boot
/// identifier keeps nothing, and only the stopped process refuses.
pub(crate) fn remember(paths: &crate::config::Paths, root: &Path, failure: &StorageFailure) {
    let path = phase_path(paths, root);
    if let Err(error) = super::phase::publish(
        &path,
        super::phase::Phase::StoppedForStorage,
        None,
        Some(failure.to_string()),
        None,
    ) {
        polylogue_store::log!(
            error,
            "record the storage failure at {}: {error}",
            path.display()
        );
    }
}

#[cfg(test)]
mod tests;
