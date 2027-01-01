//! Watch source directories and the nearest existing parents of missing ones.
//! Parents are watched nonrecursively to exclude unrelated state writes.
use crate::retry::{RETRY_AFTER, Retries};
use crate::{Config, LoopMsg, collect};
use crossbeam_channel::Sender;
use notify::{RecommendedWatcher, RecursiveMode, Watcher};
use polylogue_model::{Failure, LockExt};
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// What the watcher saw since the last `take`.
#[derive(Default)]
pub(super) struct Changes {
    /// Paths to rescan.
    pub paths: BTreeSet<PathBuf>,
    /// A full scan of every source is needed.
    pub full: bool,
    /// Watcher errors, for the loop's report.
    pub errors: Vec<Failure>,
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
    pub(super) missing: Retries<PathBuf>,
    /// Publish current watches at startup and when they change. Only new
    /// failures belong in the pass report.
    pub(super) watch_changes: Option<Vec<Failure>>,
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
            missing: Retries::default(),
            watch_changes: Some(Vec::new()),
            #[cfg(test)]
            watched: None,
            #[cfg(test)]
            watching_directory: None,
        };
        match roots.refresh(config, stop, &mut BTreeSet::new()) {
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
        self.changes.locked().pending()
    }

    fn read_changes(&mut self) -> Changes {
        let mut changes = std::mem::take(&mut *self.changes.locked());
        // A parent watch can report the failed directory itself returning
        // or changing permissions. Leave unrelated retries on their timers.
        for path in &changes.paths {
            self.missing.wake(path);
        }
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
        changed: &mut BTreeSet<PathBuf>,
    ) -> notify::Result<bool> {
        for _ in 0..LOOKS {
            if stop.is_cancelled() {
                return Ok(false);
            }
            let mut wanted: BTreeMap<_, _> = collect::roots(config)
                .into_iter()
                .map(|root| (root.path, root.recursive))
                .collect();
            // The nearest existing parent can change during backoff. Stop
            // retrying a watch that no source still asks for.
            let obsolete: Vec<_> = self
                .missing
                .keys()
                .filter(|path| !wanted.contains_key(*path))
                .cloned()
                .collect();
            for path in obsolete {
                self.missing.ended(&path);
                self.watch_changes.get_or_insert_default();
            }
            let now = Instant::now();
            wanted.retain(|path, _| !self.missing.waits(path, now));
            if !self.retry && wanted == self.active {
                return Ok(true);
            }
            polylogue_store::fault::check("watch.roots", "").expect("watch root synchronization");
            self.install(wanted, config, changed)?;
            #[cfg(test)]
            if let Some(watched) = &mut self.watched {
                watched();
            }
        }
        self.retry = true;
        Ok(false)
    }

    /// Try every root even if an earlier watch failed.
    fn install(
        &mut self,
        wanted: BTreeMap<PathBuf, bool>,
        config: &Config,
        changed: &mut BTreeSet<PathBuf>,
    ) -> notify::Result<()> {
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
                let retry = config.clock.now().checked_add(RETRY_AFTER).map_or_else(
                    |_| format!("in {} s", RETRY_AFTER.as_secs()),
                    |at| format!("at {at}"),
                );
                let failure = Failure::new(
                    format!("source root {}", path.display()),
                    &crate::EngineError::from(error),
                )
                .doing(&format!("installing watch (retry {retry})"));
                self.missing.failed(
                    path.clone(),
                    failure.clone(),
                    Some(Instant::now() + RETRY_AFTER),
                );
                self.watch_changes.get_or_insert_default().push(failure);
            } else if self.missing.times(path) > 0 {
                self.missing.ended(path);
                self.watch_changes.get_or_insert_default();
                // Include the gap in this pass. A notification of the
                // same directory and a recovery require just one look.
                changed.insert(path.clone());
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
        self.active = wanted;
        for path in self.missing.keys() {
            self.active.remove(path);
        }
        self.retry = false;
        Ok(())
    }

    /// The watcher can cover a whole source area, a specific directory
    /// inside it, or a parent while the source directory is absent.
    pub(super) fn coverage(&self, roots: &mut [polylogue_model::capture::RootFileCounts]) -> bool {
        use std::os::unix::ffi::OsStrExt as _;
        let mut changed = false;
        for root in roots {
            let area = Path::new(std::ffi::OsStr::from_bytes(&root.path_bytes));
            let errors: Vec<_> = self
                .missing
                .keyed_failures()
                .filter(|(path, _)| {
                    path.starts_with(area)
                        || (area.starts_with(path) && !self.active.contains_key(area))
                })
                .map(|(_, failure)| failure.to_string())
                .collect();
            if root.watch_errors != errors {
                root.watch_errors = errors;
                changed = true;
            }
        }
        changed
    }
}

/// How many times one refresh looks for the directories to watch.
const LOOKS: usize = 8;

#[cfg(test)]
mod tests;
