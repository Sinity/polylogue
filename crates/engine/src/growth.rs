//! Whether capture keeps up with the files that grow, judged beside its
//! loop: the watcher's thread notes that a file changed, and a thread of its
//! own compares the size it had with what the archive has committed. Neither
//! waits for the loop or for a writer, so a loop that stands still is seen.
use crate::{Config, SharedLoopStatus, collect};
use polylogue_model::LockExt;
use polylogue_store::{ReadPool, cancellation::Cancellation};
use std::collections::BTreeMap;
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// How long bytes a watched file has gained may wait to be committed.
pub const STALLED_AFTER: Duration = Duration::from_secs(10 * 60);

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
    latest: u64,
    stalled: bool,
}

/// The files seen to change and not yet seen committed at that size.
#[derive(Default)]
pub(crate) struct Growth {
    noted: Mutex<BTreeMap<PathBuf, Grown>>,
    /// When a deadline is armed, a later arrival cannot bring it forward.
    armed: AtomicBool,
    wake: std::sync::OnceLock<std::sync::mpsc::SyncSender<()>>,
    /// The serving index's readers, which keep its files: a new index's
    /// take their place when it is selected.
    reads: Mutex<Option<Arc<ReadPool>>>,
}

impl Growth {
    /// Compares through `reads` from now on.
    pub(crate) fn serve(&self, reads: Arc<ReadPool>) {
        *self.reads.locked() = Some(reads);
    }

    fn wake(&self) {
        if let Some(wake) = self.wake.get() {
            wake.try_send(()).ok();
        }
    }

    /// Repeated appends must not move the first outstanding deadline.
    pub(crate) fn changed(&self, path: &std::path::Path, now: polylogue_model::Timestamp) {
        let size = size(path);
        let mut noted = self.noted.locked();
        let Some(size) = size.filter(|n| *n > 0) else {
            if noted.remove(path).is_some_and(|g| g.stalled) {
                self.wake();
            }
            return;
        };
        if let Some(grown) = noted.get_mut(path)
            && size >= grown.size
        {
            grown.latest = size;
            return;
        }
        let replacing_stall = noted.get(path).is_some_and(|g| g.stalled);
        noted.insert(
            path.to_owned(),
            Grown {
                at: Instant::now(),
                since: now,
                size,
                latest: size,
                stalled: false,
            },
        );
        if replacing_stall || !self.armed.load(Ordering::Relaxed) {
            self.wake();
        }
    }

    /// The capture worker has received the archive's answer. Retain a
    /// later append even if its watch event raced this answer.
    pub(crate) fn committed(
        &self,
        path: &std::path::Path,
        length: u64,
        now: polylogue_model::Timestamp,
    ) {
        let mut noted = self.noted.locked();
        if let Some(grown) = noted.get_mut(path)
            && length >= grown.size
        {
            if length >= grown.latest {
                if grown.stalled {
                    self.wake();
                }
                noted.remove(path);
            } else {
                grown.size = grown.latest;
                grown.at = Instant::now();
                grown.since = now;
                grown.stalled = false;
                self.wake();
            }
        }
    }

    // Only read the archive for files whose deadline actually elapsed.
    // The watcher and the capture loop can both advance during the read.
    fn compare(&self, config: &Config, after: Duration) -> Result<(), polylogue_store::StoreError> {
        let due: BTreeMap<_, _> = self
            .noted
            .locked()
            .iter()
            .filter(|(_, g)| !g.stalled && g.at.elapsed() >= after)
            .map(|(path, g)| (path.clone(), g.at))
            .collect();
        if due.is_empty() {
            return Ok(());
        }
        let Some(reads) = self.reads.locked().clone() else {
            return Ok(());
        };
        let (found, _) = collect::scan_paths(config, &due.keys().cloned().collect());
        let captured: BTreeMap<_, _> = found
            .into_iter()
            .filter(|file| !file.origin.is_row_dump(&file.path) && collect::recognize(file))
            .map(|file| (file.path.clone(), crate::compressed::is_compressed(&file)))
            .collect();
        let reader = reads.reader()?;
        for (path, at) in due {
            let committed = if let Some(compressed) = captured.get(&path) {
                reader
                    .known_watched_input_at(&config.machine, path.as_os_str().as_bytes())?
                    .map_or(0, |known| {
                        if *compressed {
                            // Only the container length describes bytes on disk.
                            known.facts.map_or(0, |facts| facts.size)
                        } else {
                            known.stored
                        }
                    })
            } else {
                u64::MAX
            };
            let mut noted = self.noted.locked();
            if let Some(grown) = noted.get_mut(&path)
                && grown.at == at
            {
                if committed < grown.size {
                    grown.stalled = true;
                } else if grown.latest > committed {
                    grown.size = grown.latest;
                    grown.at = Instant::now();
                    grown.since = config.clock.now().into();
                } else {
                    noted.remove(&path);
                }
            }
        }
        Ok(())
    }

    fn next(&self, after: Duration) -> (Option<CaptureStall>, Option<Instant>) {
        let noted = self.noted.locked();
        let waiting = noted.iter().filter(|(_, g)| g.stalled);
        let stall = waiting
            .clone()
            .min_by_key(|(_, g)| g.at)
            .map(|(path, first)| CaptureStall {
                since: first.since,
                files: waiting.count() as u64,
                path: path.clone(),
            });
        let deadline = noted
            .values()
            .filter(|g| !g.stalled)
            .map(|g| g.at + after)
            .min();
        self.armed.store(deadline.is_some(), Ordering::Relaxed);
        (stall, deadline)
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
        #[cfg(any(test, feature = "fixture"))]
        let after = config.capture_stall_after;
        #[cfg(not(any(test, feature = "fixture")))]
        let after = STALLED_AFTER;
        growth.serve(reads);
        let stop = stop.child();
        let (wake, ended) = std::sync::mpsc::sync_channel(1);
        growth
            .wake
            .set(wake.clone())
            .expect("one monitor per watcher");
        let stopped = stop.clone();
        let thread = polylogue_model::spawn_named("polylogue-capture-check", move || {
            let mut failing = false;
            while !stopped.is_cancelled() {
                let (stall, deadline) = growth.next(after);
                tell(&status, stall);
                if failing {
                    ended.recv_timeout(crate::retry::RETRY_AFTER).ok();
                } else if let Some(deadline) = deadline {
                    if deadline > Instant::now()
                        && ended
                            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                            .is_ok()
                    {
                        continue;
                    }
                } else {
                    ended.recv().ok();
                    continue;
                }
                if stopped.is_cancelled() {
                    break;
                }
                let compared = polylogue_store::cancellation::under(&stopped, || {
                    growth.compare(&config, after)
                });
                if let Err(error) = compared {
                    if !failing && !stopped.is_cancelled() {
                        polylogue_store::log!(
                            warning,
                            "comparing grown files with the archive: {error}"
                        );
                    }
                    failing = true;
                } else {
                    failing = false;
                }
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
            "capture has stalled since {}: {} files have grown and are not stored",
            stall.since,
            stall.files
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
