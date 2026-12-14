//! What the daemon saw of the files in its runs that the archive does not
//! determine: the last file counts (counts of stored files by state) and
//! each machine's last completed walk of its watched folders. A reply shows
//! the counts as from the previous run until this run has counted, and the
//! walks say how far discovery reached. Neither is a function of the archive,
//! so neither is in the index (docs/architecture.md, the archive and the
//! index): they are kept in `run-state.json` in the archive home, beside the
//! index and outside `archive/` (a backup does not copy it), written whole
//! by the index writer's thread, and a new index starts with them.

use crate::Result;
use crate::read::FileCounts;
use polylogue_model::capture::FileWalk;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// The run state as stored.
#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RunState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    counts: Option<FileCounts>,
    /// Each machine's last completed walk.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    walks: BTreeMap<String, FileWalk>,
}

/// The stored run state. A missing file is an empty state, and so is one
/// that cannot be read as a run state (written by another build, or
/// damaged): it holds nothing the next count and walk do not bring back, so
/// it never stops a start or a reply, and the next write replaces it.
fn read(path: &Path) -> Result<RunState> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(serde_json::from_slice(&bytes).unwrap_or_else(|error| {
            crate::log!(
                warning,
                "run state: {} is not a run state ({error}); starting from an empty one",
                path.display()
            );
            RunState::default()
        })),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(RunState::default()),
        Err(error) => Err(error.into()),
    }
}

/// Changes the stored run state by `change`, replacing the file whole: the
/// new state is written under a temporary name, synced, and renamed over
/// the old one, so a crash leaves the state before or after the change
/// (and at worst a stray temporary file the next write replaces).
fn update(path: &Path, change: impl FnOnce(&mut RunState)) -> Result<()> {
    use std::io::Write as _;
    let mut state = read(path)?;
    change(&mut state);
    let staged = path.with_extension("json.new");
    let at = || crate::StoreError::at(&staged);
    let mut file = std::fs::File::create(&staged).map_err(at())?;
    file.write_all(&serde_json::to_vec_pretty(&state)?)
        .map_err(at())?;
    file.sync_all().map_err(at())?;
    std::fs::rename(&staged, path).map_err(crate::StoreError::at(path))?;
    Ok(())
}

/// Replaces the stored counts with `counts`. Byte counts are left out: a
/// counts read back in a later run counts files only.
pub(crate) fn record_counts(path: &Path, counts: &FileCounts) -> Result<()> {
    let mut counts = counts.clone();
    counts.from_previous_run = false;
    for count in &mut counts.counts {
        count.bytes = 0;
    }
    update(path, |state| state.counts = Some(counts))
}

/// The counts the last run stored, marked as from before this run's count;
/// empty when none was stored.
pub(crate) fn stored_counts(path: &Path) -> Result<FileCounts> {
    let mut counts = read(path)?.counts.unwrap_or_default();
    counts.from_previous_run = !counts.counts.is_empty();
    Ok(counts)
}

/// Keeps `walk` as its machine's last completed walk.
pub(crate) fn record_walk(path: &Path, walk: &FileWalk) -> Result<()> {
    walk.validate()
        .map_err(|error| polylogue_model::Reason::BadFileWalk {
            problem: error.to_string(),
        })?;
    update(path, |state| {
        state.walks.insert(walk.machine.clone(), walk.clone());
    })
}

/// Every machine's last completed walk, by machine.
pub(crate) fn walks(path: &Path) -> Result<Vec<FileWalk>> {
    Ok(read(path)?.walks.into_values().collect())
}

#[cfg(test)]
mod tests;
