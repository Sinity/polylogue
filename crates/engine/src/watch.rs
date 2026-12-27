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
    /// The files that changed, for the check that capture stores them.
    pub(super) growth: Arc<crate::growth::Growth>,
    retry: bool,
    /// Watches that could not be installed. Revisit their paths once
    /// after a successful watch to cover writes made in the gap.
    missing: BTreeSet<PathBuf>,
    recovered: BTreeSet<PathBuf>,
    /// What a test does each time the watches have been made.
    #[cfg(test)]
    watched: Option<Box<dyn FnMut() + Send>>,
    /// What a test does before a new directory under a root is watched.
    #[cfg(test)]
    watching_directory: Option<Box<dyn FnMut() + Send>>,
}

impl Roots {
    pub fn new(
        config: &Config,
        wake: Sender<LoopMsg>,
        stop: &polylogue_store::cancellation::Cancellation,
    ) -> notify::Result<Self> {
        let changes = Arc::new(Mutex::new(Changes::default()));
        let recorded = Arc::clone(&changes);
        let growth = Arc::new(crate::growth::Growth::default());
        let grown = Arc::clone(&growth);
        let clock = config.clock.clone();
        let watcher = notify::recommended_watcher(move |result: notify::Result<notify::Event>| {
            #[cfg(feature = "faults")]
            let subject = match &result {
                Ok(event) => format!("{:?} {:?}", event.kind, event.paths),
                Err(_) => String::new(),
            };
            if let Ok(event) = &result
                && collect::requires_scan(event)
            {
                for path in &event.paths {
                    grown.changed(path, clock.now().into());
                }
            }
            {
                let mut changes = recorded.locked();
                let pending = changes.pending();
                changes.record(result);
                if !pending && changes.pending() {
                    // The loop may be gone while the watcher drains its last events.
                    wake.send(LoopMsg::Changed).ok();
                }
            }
            // notify's own watch on a directory this event reports created
            // is made only after this handler returns.
            #[cfg(feature = "faults")]
            polylogue_store::fault::check("watch.event", &subject)
                .expect("watch event observation");
        })?;
        let mut roots = Self {
            watcher,
            active: BTreeMap::new(),
            changes,
            growth,
            retry: false,
            missing: BTreeSet::new(),
            recovered: BTreeSet::new(),
            #[cfg(test)]
            watched: None,
            #[cfg(test)]
            watching_directory: None,
        };
        match roots.refresh(config, stop) {
            Ok(true) => {}
            // The first walk finds what a watch would miss.
            Ok(false) => roots.changes.locked().full = true,
            Err(error) => roots.changes.locked().record(Err(error)),
        }
        Ok(roots)
    }

    /// What the watcher saw since the last call. A directory created under
    /// a recursively watched root is watched before this returns, so the
    /// caller's look at it finds what was written there before, and what is
    /// written later is reported.
    pub fn take(&mut self) -> Changes {
        let mut changes = self.read_changes();
        self.watch_new_directories(&mut changes);
        changes
    }

    /// notify reports a directory created under a recursive watch before it
    /// watches that directory itself. A file written in between would be
    /// reported by no watch and missed by a look made before it was
    /// written, until the next walk. Watching the directory here, on the
    /// loop's thread and before the look, closes that gap; notify's own
    /// later watch on it is the same watch.
    fn watch_new_directories(&mut self, changes: &mut Changes) {
        for path in &changes.paths {
            let under_recursive_root = path
                .ancestors()
                .skip(1)
                .any(|ancestor| self.active.get(ancestor) == Some(&true));
            if !under_recursive_root
                || !std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.is_dir())
            {
                continue;
            }
            #[cfg(test)]
            if let Some(watching) = &mut self.watching_directory {
                watching();
            }
            if let Err(error) = self.watcher.watch(path, RecursiveMode::Recursive) {
                // Gone again, or not readable: the look at the path or the
                // walk finds what is there.
                changes.full = true;
                if path.exists() {
                    changes.errors.push(polylogue_model::Failure::new(
                        "source watch",
                        &crate::EngineError::from(error),
                    ));
                }
            }
        }
    }

    pub fn has_changes(&self) -> bool {
        !self.recovered.is_empty() || self.changes.locked().pending()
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
        self.retry |= changes.full;
        // A recovery needs a look under that directory only. It is not
        // a notification that the root itself moved again.
        changes.paths.append(&mut self.recovered);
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
                self.missing.clear();
                return Ok(true);
            }
            polylogue_store::fault::check("watch.roots", "").expect("watch root synchronization");
            self.install(wanted)?;
            #[cfg(test)]
            if let Some(watched) = &mut self.watched {
                watched();
            }
        }
        self.retry = true;
        Ok(false)
    }

    /// Try every root even if an earlier watch failed.
    fn install(&mut self, wanted: BTreeMap<PathBuf, bool>) -> notify::Result<()> {
        let mut failed = BTreeSet::new();
        let mut failure = None;
        for (path, recursive) in &wanted {
            if !self.retry && self.active.get(path) == Some(recursive) {
                continue;
            }
            let mode = if *recursive {
                RecursiveMode::Recursive
            } else {
                RecursiveMode::NonRecursive
            };
            if let Err(error) = self.watcher.watch(path, mode) {
                failed.insert(path.clone());
                failure.get_or_insert_with(|| error.add_path(path.clone()));
            } else if self.missing.contains(path) {
                self.recovered.insert(path.clone());
            }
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
        self.missing = failed;
        self.active = wanted;
        for path in &self.missing {
            self.active.remove(path);
        }
        self.retry = false;
        if let Some(error) = failure {
            return Err(error);
        }
        Ok(())
    }
}

/// How many times one refresh looks for the directories to watch.
const LOOKS: usize = 8;

#[cfg(test)]
mod tests;
