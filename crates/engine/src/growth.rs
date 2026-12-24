//! Whether capture keeps up with the files that grow, judged beside its
//! loop: the watcher's thread notes that a file changed, and a thread of its
//! own compares the size it had with what the archive has committed. Neither
//! waits for the loop or for a writer, so a loop that stands still is seen.
use crate::{Config, SharedLoopStatus, collect};
use polylogue_model::LockExt;
use polylogue_store::{ReadPool, cancellation::Cancellation};
use std::collections::{BTreeMap, BTreeSet};
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// How long bytes a watched file has gained may wait to be committed.
pub const STALLED_AFTER: Duration = Duration::from_secs(10 * 60);

/// How often the sizes are compared.
const COMPARED_EVERY: Duration = Duration::from_secs(60);

/// Capture that stands still, as `status` and the notice say it.
#[derive(
    Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema,
)]
pub struct CaptureStall {
    /// When the first of the files not stored since had grown.
    pub since: polylogue_model::Timestamp,
    /// Files that have waited longer than capture may take.
    pub files: u64,
    /// The one that has waited longest.
    pub path: PathBuf,
}

#[derive(Debug, Clone)]
struct Grown {
    at: Instant,
    since: polylogue_model::Timestamp,
    size: u64,
}

/// The files seen to change and not yet seen committed at that size.
#[derive(Default)]
pub(crate) struct Growth {
    noted: Mutex<BTreeMap<PathBuf, Grown>>,
    /// The serving index's readers, which keep its files: a new index's
    /// take their place when it is selected.
    reads: Mutex<Option<Arc<ReadPool>>>,
}

impl Growth {
    /// Compares through `reads` from now on.
    pub(crate) fn serve(&self, reads: Arc<ReadPool>) {
        *self.reads.locked() = Some(reads);
    }

    /// Notes the size of a changed file, unless an earlier one still waits.
    pub(crate) fn changed(&self, path: &std::path::Path, now: polylogue_model::Timestamp) {
        if self.noted.locked().contains_key(path) {
            return;
        }
        let Some(size) = size(path) else { return };
        self.noted.locked().entry(path.to_owned()).or_insert(Grown {
            at: Instant::now(),
            since: now,
            size,
        });
    }

    /// Forgets the files committed at the size noted, those gone and those
    /// capture does not store. A file that has grown on is noted afresh.
    /// Tool databases are copied by rows, so their size says nothing.
    fn compare(&self, config: &Config) -> Result<(), polylogue_store::StoreError> {
        let noted = self.noted.locked().clone();
        if noted.is_empty() {
            return Ok(());
        }
        let Some(reads) = self.reads.locked().clone() else {
            return Ok(());
        };
        let (found, _) = collect::scan_paths(config, &noted.keys().cloned().collect());
        let captured: BTreeSet<PathBuf> = found
            .into_iter()
            .filter(|file| !file.origin.is_row_dump(&file.path) && collect::recognize(file))
            .map(|file| file.path)
            .collect();
        let reader = reads.reader()?;
        for (path, grown) in noted {
            let size = size(&path).filter(|size| *size >= grown.size && captured.contains(&path));
            let Some(size) = size else {
                self.noted.locked().remove(&path);
                continue;
            };
            let known =
                reader.known_watched_input_at(&config.machine, path.as_os_str().as_bytes())?;
            let committed = known.map_or(0, |known| {
                known.facts.map_or(0, |facts| facts.size).max(known.stored)
            });
            if committed >= grown.size {
                self.noted.locked().remove(&path);
                if size > committed {
                    self.changed(&path, config.clock.now().into());
                }
            }
        }
        Ok(())
    }

    /// The files that have waited longer than `after`, if any.
    fn stall(&self, after: Duration) -> Option<CaptureStall> {
        let noted = self.noted.locked();
        let waiting = || {
            noted
                .iter()
                .filter(|(_, grown)| grown.at.elapsed() >= after)
        };
        let (path, first) = waiting().min_by_key(|(_, grown)| grown.at)?;
        Some(CaptureStall {
            since: first.since,
            files: waiting().count() as u64,
            path: path.clone(),
        })
    }
}

fn size(path: &std::path::Path) -> Option<u64> {
    std::fs::metadata(path)
        .ok()
        .filter(std::fs::Metadata::is_file)
        .map(|meta| meta.len())
}

/// The comparing thread; dropping it ends and joins it.
pub(crate) struct Comparing {
    stop: Cancellation,
    wake: std::sync::mpsc::SyncSender<()>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Comparing {
    pub(crate) fn start(
        growth: Arc<Growth>,
        config: Config,
        reads: Arc<ReadPool>,
        status: Arc<SharedLoopStatus>,
        stop: &Cancellation,
    ) -> std::io::Result<Self> {
        Self::every(
            COMPARED_EVERY,
            STALLED_AFTER,
            growth,
            config,
            reads,
            status,
            stop,
        )
    }

    pub(crate) fn every(
        every: Duration,
        after: Duration,
        growth: Arc<Growth>,
        config: Config,
        reads: Arc<ReadPool>,
        status: Arc<SharedLoopStatus>,
        stop: &Cancellation,
    ) -> std::io::Result<Self> {
        growth.serve(reads);
        let stop = stop.child();
        let (wake, ended) = std::sync::mpsc::sync_channel(1);
        let stopped = stop.clone();
        let thread = polylogue_model::spawn_named("polylogue-capture-check", move || {
            let mut failing = false;
            while matches!(
                ended.recv_timeout(every),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            ) && !stopped.is_cancelled()
            {
                let compared =
                    polylogue_store::cancellation::under(&stopped, || growth.compare(&config));
                // Without the archive's sizes nothing new is known.
                if let Err(error) = compared {
                    if !failing && !stopped.is_cancelled() {
                        polylogue_store::log!(
                            warning,
                            "comparing grown files with the archive: {error}"
                        );
                    }
                    failing = true;
                    continue;
                }
                failing = false;
                tell(&status, growth.stall(after));
            }
        })?;
        Ok(Self {
            stop,
            wake,
            thread: Some(thread),
        })
    }
}

/// Tells `status`. One stall keeps its start while other files take the
/// place of its first.
fn tell(status: &SharedLoopStatus, mut stall: Option<CaptureStall>) {
    let before = status.get().capture_stalled;
    if let (Some(before), Some(now)) = (&before, &mut stall) {
        now.since = before.since;
    }
    if stall == before {
        return;
    }
    match (&before, &stall) {
        (None, Some(stall)) => polylogue_store::log!(
            error,
            "capture has stalled since {}: {} files have grown and are not stored, {} the longest",
            stall.since,
            stall.files,
            stall.path.display()
        ),
        (Some(_), None) => polylogue_store::log!(info, "capture goes on again"),
        _ => {}
    }
    status.update(|status| status.capture_stalled = stall);
}

impl Drop for Comparing {
    fn drop(&mut self) {
        self.stop.cancel();
        // A full queue wakes it too, and an ended thread is only joined.
        self.wake.try_send(()).ok();
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            polylogue_store::log!(error, "the capture check panicked");
        }
    }
}

#[cfg(test)]
mod tests;
