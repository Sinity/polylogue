//! Collectors fetch a spool origin's files from outside the machine's
//! files (a provider's API, a running vendor program) into its spool, where
//! capture finds them. Their workers belong to the engine and finish before
//! it closes. What they fetch is parsed by the origin's parser in the
//! sources crate.
use polylogue_model::{Cause, Code, Failure};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;

pub mod antigravity_server;
pub mod drive;

/// The collector that fills `origin`'s spool, for the origins that have one.
pub(crate) fn of(origin: &str) -> Option<&'static Collector> {
    match origin {
        "antigravity-exports" => Some(&antigravity_server::COLLECTOR),
        polylogue_sources::ai_studio::ORIGIN => Some(&drive::COLLECTOR),
        _ => None,
    }
}

/// Fetches an origin's files into its spool on an engine worker.
pub struct Collector {
    /// Advances past inputs the archive has accepted before fetching more.
    /// The callback verifies bytes, not parser completion or provider presence.
    pub advance: Option<AdvanceCollector>,
    /// Writes new inputs into the spool and returns the errors for the pass.
    /// Collectors check the stop flag between files; the Antigravity server
    /// collector also checks it while a request waits.
    pub sync: fn(&CollectorPaths, &AtomicBool) -> Vec<String>,
}

/// Whether the complete input bytes have reached the archive. In primary
/// mode this means Sinex confirmed them, not only that the producer prepared them.
pub(crate) type CollectorAcceptance<'a> =
    dyn Fn(&Path, polylogue_model::BlobHash, u64) -> Result<bool, String> + 'a;

pub(crate) type AdvanceCollector =
    fn(&CollectorPaths, &CollectorAcceptance<'_>) -> Result<(), String>;

/// Configured directories a collector reads from and writes to.
pub struct CollectorPaths {
    pub home: PathBuf,
    /// Polylogue's state directory (`$XDG_STATE_HOME/polylogue`).
    pub state: PathBuf,
    pub spool: PathBuf,
}

impl Collector {
    /// One run for `origin`, and what failed in it.
    pub(crate) fn run(
        &self,
        origin: &str,
        paths: &CollectorPaths,
        archive: &CollectorArchive,
        stop: &AtomicBool,
    ) -> Vec<Failure> {
        let subject = format!("{origin} collector");
        if let Err(error) = archive.advance(origin, self, paths) {
            return vec![Failure::new(&subject, &error)];
        }
        (self.sync)(paths, stop)
            .into_iter()
            .map(|error| Failure::stated(&subject, Cause::Environment, Code::Io, error))
            .collect()
    }
}

/// What ended: the step and what failed in it.
type Ended = (String, Vec<Failure>);

/// Steps that wait for something outside the archive (a provider, a slow
/// filesystem), each on a thread of its own and one run of it at a time. The
/// loop hears of a run when it ends, so a step that still runs is neither
/// working nor failed.
pub(crate) struct Background {
    stop: Arc<AtomicBool>,
    running: HashMap<String, JoinHandle<()>>,
    ended: (Sender<Ended>, Receiver<Ended>),
}

impl Default for Background {
    fn default() -> Self {
        Self {
            stop: Default::default(),
            running: HashMap::new(),
            ended: channel(),
        }
    }
}

impl Background {
    /// Starts `step` unless its last run has not been taken yet
    /// ([`Self::ended`]), and wakes the loop when it ends.
    pub fn start(
        &mut self,
        step: &str,
        wake: Option<crossbeam_channel::Sender<crate::LoopMsg>>,
        work: impl FnOnce(&AtomicBool) -> Vec<Failure> + Send + 'static,
    ) -> std::io::Result<()> {
        if self.running(step) {
            return Ok(());
        }
        let stop = Arc::clone(&self.stop);
        let ended = self.ended.0.clone();
        let name = step.to_owned();
        let thread = polylogue_model::spawn_named(step, move || {
            let failures = polylogue_model::caught(|| work(&stop))
                .unwrap_or_else(|panic| vec![Failure::new(&name, &panic)]);
            // A loop that has ended takes no result and needs no wake.
            ended.send((name, failures)).ok();
            if let Some(wake) = wake {
                wake.send(crate::LoopMsg::Changed).ok();
            }
        })?;
        self.running.insert(step.to_owned(), thread);
        Ok(())
    }

    pub fn running(&self, step: &str) -> bool {
        self.running.contains_key(step)
    }

    /// The runs that ended since the last call.
    pub fn ended(&mut self) -> Vec<Ended> {
        let ended: Vec<Ended> = self.ended.1.try_iter().collect();
        for (step, _) in &ended {
            if let Some(thread) = self.running.remove(step) {
                // Its panic, if any, is among its failures.
                thread.join().ok();
            }
        }
        ended
    }
}

impl Drop for Background {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        for (_, thread) in self.running.drain() {
            // Join even during unwinding: no result is taken any more.
            thread.join().ok();
        }
    }
}

pub(crate) struct CollectorArchive {
    pub machine: String,
    pub reads: Arc<polylogue_store::ReadPool>,
    pub blobs: Arc<polylogue_store::blobs::Blobs>,
    /// Its commit positions, published only after each commit's sync.
    pub writer: polylogue_store::WriterSender,
}

impl crate::capture::Capture {
    pub(crate) fn collector_archive(&self) -> CollectorArchive {
        CollectorArchive {
            machine: self.config.machine.clone(),
            reads: Arc::clone(&self.reads),
            blobs: Arc::clone(&self.blobs),
            writer: self.writer.clone(),
        }
    }
}

impl CollectorArchive {
    /// The collector cursor follows archived bytes, independently of parsing.
    /// Primary reads expose confirmed chains, so a saved prepared write alone
    /// cannot release the collector's pending revision.
    fn advance(
        &self,
        origin: &str,
        collector: &Collector,
        paths: &CollectorPaths,
    ) -> Result<(), crate::EngineError> {
        let Some(advance) = collector.advance else {
            return Ok(());
        };
        // The collector's callback carries errors as text: the first one is
        // kept typed beside it.
        let failed = std::cell::RefCell::new(None::<crate::EngineError>);
        let keep = |error: crate::EngineError| {
            let text = error.to_string();
            failed.borrow_mut().get_or_insert(error);
            text
        };
        let advanced = advance(paths, &|path, hash, length| {
            // A commit is visible to readers before its sync ends. Only what
            // the writer published after its sync is on disk, and only that
            // may release the spool's copy, the one other copy of the bytes.
            let durable = self.writer.archive().committed_position().inputs;
            let reader = self.reads.reader().map_err(|e| keep(e.into()))?;
            let known = reader
                .known_watched_input_at(&self.machine, path.as_os_str().as_encoded_bytes())
                .map_err(|e| keep(e.into()))?;
            let Some(known) = known else { return Ok(false) };
            let owned_side_file = polylogue_sources::origin::by_name(&known.format)
                .and_then(|spec| spec.side_file)
                .and_then(|side_file| side_file(path))
                .is_some_and(|side| side.tool == origin);
            if (known.format != origin && !owned_side_file)
                || known.stored != length
                || known.chain.is_none()
                || known.committed_at > durable
            {
                return Ok(false);
            }
            let facts = match std::fs::metadata(path) {
                Ok(metadata) => polylogue_store::FileFacts::of(&metadata),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
                Err(error) => return Err(keep(error.into())),
            };
            if !known
                .facts
                .is_some_and(|stored| stored.unchanged_as(&facts))
                || facts.size != length
            {
                return Ok(false);
            }
            let chain = reader
                .stored_chain(
                    &known.input_id,
                    known.chain.expect("confirmed chain"),
                    length,
                )
                .map_err(|e| keep(e.into()))?;
            drop(reader);
            let mut bytes = chain.reader(Arc::clone(&self.blobs));
            let mut actual = blake3::Hasher::new();
            let read = std::io::copy(&mut bytes, &mut actual).map_err(|e| keep(e.into()))?;
            Ok(read == length && polylogue_model::BlobHash(*actual.finalize().as_bytes()) == hash)
        });
        match (advanced, failed.into_inner()) {
            (Ok(()), _) => Ok(()),
            (Err(_), Some(error)) => Err(error),
            (Err(error), None) => Err(polylogue_store::StoreError::Failed(
                polylogue_model::Failure::stated(
                    "",
                    polylogue_model::Cause::Environment,
                    polylogue_model::Code::Io,
                    error,
                ),
            )
            .into()),
        }
    }
}

#[cfg(test)]
mod tests;
