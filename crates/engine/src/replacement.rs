//! A private run of the normal catch-up loop, followed by a switch at a
//! serving turn boundary. Only the index and its workers change owners.

use super::{Engine, EngineError, LoopMsg, Pass};
use polylogue_store::archive::{MemoryBudget, writer::Position};
use polylogue_store::{StoreError, WriterSender, activity};
use std::sync::{Arc, RwLock, mpsc::SyncSender};
use std::thread::JoinHandle;

type Reply = SyncSender<Result<Position, EngineError>>;
type ServingWriter = Arc<RwLock<WriterSender>>;

pub(super) struct Replay {
    worker: JoinHandle<Result<(Engine, Position), EngineError>>,
    serving: ServingWriter,
    reply: Reply,
}

impl Replay {
    pub(super) fn join(self) {
        let _ = self.worker.join();
        let _ = self.reply.send(Err(EngineError::Stopped));
    }
}

struct WakeOnExit(crossbeam_channel::Sender<LoopMsg>);
impl Drop for WakeOnExit {
    fn drop(&mut self) {
        let _ = self.0.send(LoopMsg::ReplacementReady);
    }
}

impl Engine {
    /// Starts the writers on a prepared index, replays intervening commits
    /// and selects it before the daemon starts accepting requests.
    pub fn open_prepared_index(
        mut config: super::Config,
        archive: polylogue_store::Archive,
        prepared: polylogue_store::archive::index_build::PreparedReplacement,
    ) -> Result<Self, EngineError> {
        let reads_sources = config.reads_sources;
        config.reads_sources = false;
        let writer = polylogue_store::Writer::start_prepared(&archive, prepared)?;
        let mut engine = Self::with_writer(config, archive, writer)?;
        engine.resume_bundle_imports(&mut Pass::default())?;
        loop {
            let (mut candidate, replayed) = engine.replay_index()?;
            if candidate.writer.publish_prepared(replayed)? {
                candidate.config.reads_sources = reads_sources;
                candidate.collect_indexes = true;
                return Ok(candidate);
            }
            engine = candidate;
        }
    }

    pub(super) fn replacement_ready(&self) -> bool {
        self.replacement
            .as_ref()
            .is_some_and(|replay| replay.worker.is_finished())
    }

    pub(super) fn replace_index(&mut self, serving: ServingWriter, reply: Reply) {
        if self.replacement.is_some() {
            let _ = reply.send(Err(StoreError::Invalid(
                "an index rebuild is already running".into(),
            )
            .into()));
            return;
        }
        let config = self.config.clone();
        let archive = self.archive.clone();
        let writer = self.writer.sender();
        self.spawn_replay(serving, reply, move || {
            Self::for_replay(config, archive, writer)
        });
    }

    pub(super) fn for_replay(
        config: super::Config,
        archive: polylogue_store::Archive,
        writer: WriterSender,
    ) -> Result<Self, EngineError> {
        // Leave parse capacity for the serving loop. The candidate writer's
        // cache allocation is the ordinary one it will use once installed.
        let budget = MemoryBudget::from_allowance(config.memory_budget.total() / 3);
        let mut config = config.with_memory_budget(budget);
        config.reads_sources = false;
        Self::with_writer(config, archive, writer.start_replacement()?)
    }

    fn spawn_replay(
        &mut self,
        serving: ServingWriter,
        reply: Reply,
        build: impl FnOnce() -> Result<Engine, EngineError> + Send + 'static,
    ) {
        let wake = self.wake.clone().expect("the running loop's inbox");
        let spawned = polylogue_model::spawn_named("polylogue-index-replay", move || {
            let _wake = WakeOnExit(wake);
            let stage = activity::StageHandle::start("rebuilding the index");
            let result = build().and_then(Engine::replay_index);
            stage.finish();
            result
        });
        match spawned {
            Ok(worker) => {
                self.replacement = Some(Replay {
                    worker,
                    serving,
                    reply,
                })
            }
            Err(error) => {
                let _ = reply.send(Err(error.into()));
            }
        }
    }

    fn replay_index(mut self) -> Result<(Self, Position), EngineError> {
        let replay_through = self.writer.archive_position();
        self.writer.followed(replay_through, None)?;
        polylogue_store::fault::check(
            "index.replay.before_reading",
            &self.archive.root.to_string_lossy(),
        )?;
        self.catch_up.sweep_again();
        let mut pass = Pass::default();
        let stop = self.archive.stop().clone();
        polylogue_store::cancellation::under(&stop, || -> Result<(), EngineError> {
            if self.config.workers > 1 {
                self.parse_workers = Some(self.parse_workers()?);
            }
            self.refresh_import_assets(&mut pass)?;
            self.catch_up(&mut pass)?;
            self.recompute_groups(&mut pass)?;
            self.writer.derive()?;
            Ok(())
        })?;
        stop.check()?;
        if let Some(failure) = pass
            .errors
            .iter()
            .find(|failure| failure.cause != polylogue_model::Cause::Content)
        {
            return Err(StoreError::Invalid(format!(
                "index replay failed at {}: {}",
                failure.subject, failure.message
            ))
            .into());
        }
        if !self.catch_up.covers(replay_through.inputs) {
            return Err(
                StoreError::Invalid("index replay ended with unfinished work".into()).into(),
            );
        }
        let current = self.writer.archive_position();
        if current.index_covers(&replay_through) && replay_through.index_covers(&current) {
            self.writer.sync_index()?;
        }
        Ok((self, replay_through))
    }

    pub(super) fn finish_replacement(&mut self) {
        if self.captures.pending() {
            return;
        }
        let Some(Replay {
            worker,
            serving,
            reply,
        }) = self.replacement.take()
        else {
            return;
        };
        let result = worker.join().unwrap_or_else(|_| {
            Err(std::io::Error::other("the index rebuild worker panicked").into())
        });
        let (mut candidate, replayed) = match result {
            Ok(ready) => ready,
            Err(error) => {
                let _ = reply.send(Err(error));
                return;
            }
        };

        // A pass may have yielded to the private worker's completion. Its
        // parse plans and pending rows still belong to the old index.
        let mut selected = false;
        let result = self
            .writer
            .publish_replacement(&mut candidate.writer, replayed, |writer| {
                *serving
                    .write()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = writer;
                selected = true;
            });
        if selected {
            self.parse_workers.take();
            candidate.parse_workers.take();
            std::mem::swap(&mut self.reads, &mut candidate.reads);
            std::mem::swap(&mut self.import_reads, &mut candidate.import_reads);
            std::mem::swap(&mut self.catch_up, &mut candidate.catch_up);
            self.discard_confirmed_progress();
            self.last_source_walk =
                std::time::Instant::now().checked_sub(super::pass::SOURCE_RECONCILE_EVERY);
            drop(candidate);
            self.collect_indexes = result.is_ok();
            let _ = reply.send(result.map(|_| replayed).map_err(EngineError::from));
            return;
        }
        if let Ok(false) = result {
            self.spawn_replay(serving, reply, move || Ok(candidate));
        } else {
            let _ = reply.send(result.map(|_| replayed).map_err(EngineError::from));
        }
    }
}
