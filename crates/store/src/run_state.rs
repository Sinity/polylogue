//! What the daemon saw of the files in its runs that the archive does not
//! determine: each machine's last completed walk of its watched folders,
//! which says how far discovery reached, and how long the last whole fill of
//! an index took, which the next is compared with. It is not a function of the
//! archive, so it is not in the index (docs/architecture.md, the archive and
//! the index): it is kept in `run-state.json` in the archive home, beside the
//! index and outside `archive/` (a backup does not copy it), written whole,
//! one change at a time, and a new index starts with it.

use crate::Result;
use polylogue_model::capture::FileWalk;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// The run state as stored.
#[derive(Default, Serialize, Deserialize)]
struct RunState {
    /// Each machine's last completed walk.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    walks: BTreeMap<String, FileWalk>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fill: Option<Fill>,
}

/// One fill of an index from empty until everything in it was finished.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Fill {
    pub seconds: f64,
    /// The stored bytes it parsed.
    pub bytes: u64,
    /// The seconds after which each hundredth of them was parsed.
    pub reached: Vec<f64>,
}

impl Fill {
    /// The seconds it took to parse `share` of its bytes, by straight lines
    /// between the hundredths.
    pub fn seconds_at(&self, share: f64) -> Option<f64> {
        let at = share.clamp(0., 1.) * 100.;
        let whole = at.floor() as usize;
        let reached = |n: usize| match n.checked_sub(1) {
            None => Some(0.),
            Some(n) => self.reached.get(n).copied(),
        };
        let from = reached(whole)?;
        Some(from + (reached((whole + 1).min(100))? - from) * at.fract())
    }
}

/// Changes read the state they replace: one at a time.
static CHANGING: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The stored run state. A missing file is an empty state, and so is one
/// that cannot be read as a run state (written by another build, or
/// damaged): it holds nothing the next walk does not bring back, so it
/// never stops a start or a reply, and the next write replaces it.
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
    use polylogue_model::LockExt as _;
    use std::io::Write as _;
    let _changing: std::sync::MutexGuard<'_, ()> = CHANGING.locked();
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

pub(crate) fn record_fill(path: &Path, fill: &Fill) -> Result<()> {
    update(path, |state| state.fill = Some(fill.clone()))
}

pub(crate) fn last_fill(path: &Path) -> Result<Option<Fill>> {
    Ok(read(path)?.fill)
}

#[cfg(test)]
mod tests;
