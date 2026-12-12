//! A daemon whose archive database failed a disk sync stops writing for the
//! rest of the boot (docs/operations.md, storage failure). The failure is
//! the daemon's published phase ([`super::phase`]), kept with the boot's
//! identifier. A later boot's identifier differs, so after a reboot the
//! daemon starts again.
use super::phase::Phase;
use crate::protocol::status::RunEnd;
use std::path::Path;

/// Why the daemon stopped, or refuses to start, in this boot.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct StorageStopped(pub String);

/// Read once under the archive lock. An unreadable report may hide a
/// same-boot sync failure, so it cannot be treated like a missing report.
pub(super) fn previous(path: &Path) -> Result<Option<RunEnd>, StorageStopped> {
    let record = super::phase::read(path).map_err(|error| StorageStopped(format!(
        "the daemon's phase record could not be read ({error}); refusing to start (docs/operations.md, storage failure)"
    )))?;
    let Some(record) = record else {
        return Ok(None);
    };
    Ok(Some(match record.phase {
        Phase::StoppedForStorage { failure } => {
            if crate::live_events::boot_id().as_deref() == Some(record.process.boot.as_str()) {
                return Err(StorageStopped(format!(
                    "{failure}; refusing to start until the machine has rebooted (docs/operations.md, storage failure)"
                )));
            }
            RunEnd::Failed {
                kind: "io".into(),
                message: failure,
            }
        }
        Phase::Ended { end } => end,
        _ => RunEnd::Unknown,
    }))
}

#[cfg(test)]
mod tests;
