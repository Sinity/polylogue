//! Watch source directories and the nearest existing parents of missing ones.
//! Parents are watched nonrecursively to exclude unrelated state writes.
use crate::{Config, LoopMsg, collect};
use crossbeam_channel::Sender;
use notify::{RecommendedWatcher, RecursiveMode, Watcher};
use polylogue_model::LockExt;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// What the watcher saw since the last `take`.
#[derive(Default)]
pub(super) struct Changes {
    /// Paths to rescan.
    pub paths: BTreeSet<PathBuf>,
    /// A full scan of every source is needed.
    pub full: bool,
    /// Watcher errors, for the loop's report.
    pub errors: Vec<polylogue_model::Failure>,
}

impl Changes {
    fn record(&mut self, result: notify::Result<notify::Event>) {
        match result {
            Ok(event) if event.need_rescan() => self.full = true,
            Ok(event) if collect::requires_scan(&event) => {
                if event.paths.is_empty() {
                    self.full = true;
                } else {
                    self.paths.extend(event.paths);
                }
            }
            Ok(_) => {}
            Err(error) => {
                self.full = true;
                self.errors.push(polylogue_model::Failure::new(
                    "source watch",
                    &crate::EngineError::from(error),
                ));
            }
        }
    }

    fn pending(&self) -> bool {
        self.full || !self.paths.is_empty()
    }
}

pub(super) struct Roots {
    watcher: RecommendedWatcher,
    active: BTreeMap<PathBuf, bool>,
    changes: Arc<Mutex<Changes>>,
    retry: bool,
    /// What a test does each time the watches have been made.
    #[cfg(test)]
    watched: Option<Box<dyn FnMut() + Send>>,
}

impl Roots {
    pub fn new(
        config: &Config,
        wake: Sender<LoopMsg>,
        stop: &polylogue_store::cancellation::Cancellation,
    ) -> notify::Result<Self> {
        let changes = Arc::new(Mutex::new(Changes::default()));
        let recorded = Arc::clone(&changes);
        let watcher = notify::recommended_watcher(move |result: notify::Result<notify::Event>| {
            let mut changes = recorded.locked();
            let pending = changes.pending();
            changes.record(result);
            if !pending && changes.pending() {
                let _ = wake.send(LoopMsg::Changed);
            }
        })?;
        let mut roots = Self {
            watcher,
            active: BTreeMap::new(),
            changes,
            retry: false,
            #[cfg(test)]
            watched: None,
        };
        match roots.refresh(config, stop) {
            Ok(true) => {}
            // The first walk finds what a watch would miss.
            Ok(false) => roots.changes.locked().full = true,
            Err(error) => roots.changes.locked().record(Err(error)),
        }
        Ok(roots)
    }

    /// What the watcher saw since the last call.
    pub fn take(&mut self) -> Changes {
        self.read_changes()
    }

    pub fn has_changes(&self) -> bool {
        self.changes.locked().pending()
    }

    fn read_changes(&mut self) -> Changes {
        let mut changes = std::mem::take(&mut *self.changes.locked());
        // Root metadata changes need a fresh coverage scan, including
        // permissions changing while no transcript changed.
        changes.full |= changes
            .paths
            .iter()
            .any(|path| self.active.contains_key(path));
        // A watched directory that was deleted loses its watch inside notify,
        // and a recreated one is not watched again unless the next refresh
        // watches it afresh.
        self.retry |= changes.full
            || changes
                .paths
                .iter()
                .any(|path| self.active.contains_key(path));
        changes
    }

    /// Watches the directories the sources are found under, as they
    /// exist now. A directory on the way to a source may be created
    /// between the look for those directories and the watch on the one
    /// found; its creation is then reported by no watch, and nothing
    /// written under it would be seen before the next walk. So they are
    /// looked for again once the watches are made, until the ones found
    /// are the ones watched: whatever is created later is reported, and
    /// the caller's look at the changed paths finds what was created
    /// before.
    ///
    /// This runs on the loop's thread, so it looks at most [`LOOKS`]
    /// times and not at all once `stop` is requested. False when the
    /// directories were still changing then (one that comes and goes, or
    /// is now a file and now a directory): the caller walks the sources,
    /// and the next refresh watches afresh.
    pub fn refresh(
        &mut self,
        config: &Config,
        stop: &polylogue_store::cancellation::Cancellation,
    ) -> notify::Result<bool> {
        for _ in 0..LOOKS {
            if stop.is_cancelled() {
                return Ok(false);
            }
            let wanted: BTreeMap<_, _> = collect::roots(config)
                .into_iter()
                .map(|root| (root.path, root.recursive))
                .collect();
            if !self.retry && wanted == self.active {
                return Ok(true);
            }
            let _ = polylogue_store::fault::check("watch.roots", "");
            for (path, recursive) in &wanted {
                if !self.retry && self.active.get(path) == Some(recursive) {
                    continue;
                }
                let mode = if *recursive {
                    RecursiveMode::Recursive
                } else {
                    RecursiveMode::NonRecursive
                };
                self.watcher.watch(path, mode)?;
            }
            for path in self.active.keys() {
                // A deleted root has already lost its watch, so only an
                // unwatch failure on a path that still exists is an error.
                if !wanted.contains_key(path)
                    && let Err(error) = self.watcher.unwatch(path)
                    && path.exists()
                {
                    return Err(error);
                }
            }
            self.active = wanted;
            self.retry = false;
            #[cfg(test)]
            if let Some(watched) = &mut self.watched {
                watched();
            }
        }
        self.retry = true;
        Ok(false)
    }
}

/// How many times one refresh looks for the directories to watch.
const LOOKS: usize = 8;

#[cfg(test)]
mod tests;
