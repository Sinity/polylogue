//! Collectors fetch a spool origin's files from outside the machine's
//! files (a provider's API, a running vendor program) into its spool, where
//! capture finds them. Their workers belong to the engine and finish before
//! it closes. What they fetch is parsed by the origin's parser in the
//! sources crate.
use std::path::Path;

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
    pub sync: fn(&CollectorPaths<'_>, &std::sync::atomic::AtomicBool) -> Vec<String>,
}

/// Whether the complete input bytes have reached the archive. In primary
/// mode this means Sinex confirmed them, not only that the producer prepared them.
pub(crate) type CollectorAcceptance<'a> =
    dyn Fn(&Path, polylogue_model::BlobHash, u64) -> Result<bool, String> + 'a;

pub(crate) type AdvanceCollector =
    fn(&CollectorPaths<'_>, &CollectorAcceptance<'_>) -> Result<(), String>;

/// Configured directories a collector reads from and writes to.
pub struct CollectorPaths<'a> {
    pub home: &'a Path,
    /// Polylogue's state directory (`$XDG_STATE_HOME/polylogue`).
    pub state: &'a Path,
    pub spool: &'a Path,
}

use std::collections::HashMap;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::thread::JoinHandle;

#[derive(Default)]
pub(crate) struct Collectors {
    stop: Arc<AtomicBool>,
    tasks: HashMap<&'static str, JoinHandle<Vec<polylogue_model::Failure>>>,
}

impl Collectors {
    pub fn run(
        &mut self,
        name: &'static str,
        collector: &'static Collector,
        paths: &CollectorPaths<'_>,
        archive: CollectorArchive,
    ) -> Vec<polylogue_model::Failure> {
        use polylogue_model::{Cause, Code, Failure};
        let subject = format!("{name} collector");
        let mut errors = Vec::new();
        if let Some(task) = self.tasks.get(name) {
            if !task.is_finished() {
                return errors;
            }
            let task = self.tasks.remove(name).expect("known collector");
            match task.join() {
                Ok(reported) => errors.extend(reported),
                Err(panic) => errors.push(Failure::new(
                    &subject,
                    &polylogue_model::CaughtPanic {
                        message: polylogue_model::cause::panic_message(panic.as_ref()),
                        location: None,
                    },
                )),
            }
        }
        let home = paths.home.to_path_buf();
        let state = paths.state.to_path_buf();
        let spool = paths.spool.to_path_buf();
        let stop = Arc::clone(&self.stop);
        let task = polylogue_model::spawn_named(format!("collect-{name}"), move || {
            let paths = CollectorPaths {
                home: &home,
                state: &state,
                spool: &spool,
            };
            if let Err(error) = archive.advance(name, collector, &paths) {
                return vec![Failure::new(&subject, &error)];
            }
            (collector.sync)(&paths, &stop)
                .into_iter()
                .map(|error| Failure::stated(&subject, Cause::Environment, Code::Io, error))
                .collect()
        });
        match task {
            Ok(task) => {
                self.tasks.insert(name, task);
            }
            Err(error) => errors.push(Failure::new(
                format_args!("{name} collector"),
                &crate::EngineError::Io(error),
            )),
        }
        errors
    }
}

impl Drop for Collectors {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        for (_, task) in self.tasks.drain() {
            // Drop has no next pass to receive collector errors. Join even during unwinding.
            task.join().ok();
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
        paths: &CollectorPaths<'_>,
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
