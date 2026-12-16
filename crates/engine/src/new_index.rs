//! Prepared startup and online replacement settle the same private index.
//! Only the latter has a serving generation to retire. Capturing originals
//! belongs to the archive throughout.

use crate::catch_up::CatchUp;
use crate::run::Phases;
use crate::{Engine, EngineError, Report};
use polylogue_store::archive::index_build::{ReadyIndex, Selection};
use polylogue_store::archive::writer::Position;
use polylogue_store::{StoreError, Writer, WriterSender, activity};
use std::sync::{
    Arc, RwLock,
    mpsc::{self, SyncSender},
};

type Reply = SyncSender<Result<Position, EngineError>>;
type ServingWriter = Arc<RwLock<WriterSender>>;
type Parent = Option<Arc<polylogue_store::writer::ParentLifetime>>;
type Pending<T> = mpsc::Receiver<Result<T, EngineError>>;

/// Publish the result before sending the coalescing wake. The loop never
/// joins a still-running thread, even if the requester goes away.
fn background<T: Send + 'static>(
    wake: crossbeam_channel::Sender<()>,
    work: impl FnOnce() -> Result<T, EngineError> + Send + 'static,
) -> Result<Pending<T>, EngineError> {
    let (reply, ready) = mpsc::sync_channel(1);
    polylogue_model::spawn_named("polylogue-new-index", move || {
        let result =
            polylogue_model::caught(work).unwrap_or_else(|panic| Err(EngineError::internal(panic)));
        if reply.send(result).is_ok() {
            // One queue entry wakes every pending rebuild. Shutdown closes the channel.
            wake.try_send(()).ok();
        }
    })?;
    Ok(ready)
}

fn take<T>(pending: &Pending<T>) -> Result<Option<T>, EngineError> {
    match pending.try_recv() {
        Ok(result) => result.map(Some),
        Err(mpsc::TryRecvError::Empty) => Ok(None),
        Err(mpsc::TryRecvError::Disconnected) => Err(EngineError::Stopped),
    }
}

pub(super) struct NewIndex {
    parent: Parent,
    reply: Option<Reply>,
    _stage: activity::StageHandle,
    state: State,
    /// No candidate dispatch, including retries at the same archive cut,
    /// between starting final derivation and the selector's decision.
    settling: Option<Pending<Option<ReadyIndex>>>,
}

enum State {
    /// The engine itself owns the candidate. No other index is serving.
    Prepared,
    Starting(Pending<Writer>, ServingWriter),
    Online(Box<Online>),
}

struct Online {
    writer: Writer,
    catch_up: CatchUp,
    import_reads: polylogue_store::ReadPool,
    serving: ServingWriter,
}

impl NewIndex {
    pub(super) fn prepared(&self) -> bool {
        matches!(self.state, State::Prepared)
    }

    pub(super) fn failing(&self) -> impl Iterator<Item = polylogue_model::Failure> + '_ {
        let State::Online(index) = &self.state else {
            return None.into_iter().flatten();
        };
        Some(
            index
                .catch_up
                .retries
                .failures()
                .map(|failure| failure.clone().doing("in the index being built")),
        )
        .into_iter()
        .flatten()
    }

    fn answer(&mut self, result: Result<Position, EngineError>) {
        if let Some(reply) = self.reply.take() {
            // The requester can disconnect while the rebuild is settling.
            reply.send(result).ok();
        }
    }

    /// A moved cut releases the dispatch freeze. The next step observes
    /// the delta through ordinary catch-up before choosing a fresh target.
    fn step(&mut self, engine: &mut Engine) -> Result<Option<Position>, EngineError> {
        if let Some(parent) = &self.parent {
            parent.check()?;
        }
        if let State::Starting(starting, serving) = &self.state {
            let Some(writer) = take(starting)? else {
                return Ok(None);
            };
            let memory = engine.config.reader_memory_per_connection()?;
            let catch_up = CatchUp::new(
                writer.sender(),
                memory,
                engine.config.chunk,
                engine.catch_up.wake.clone(),
            )?;
            engine.pool.lend_to(&catch_up.writer);
            self.state = State::Online(Box::new(Online {
                import_reads: writer.read_pool(1, memory)?,
                writer,
                catch_up,
                serving: Arc::clone(serving),
            }));
        }

        let Some(pending) = &self.settling else {
            let catch_up = match &mut self.state {
                State::Prepared => &mut engine.catch_up,
                State::Online(index) => &mut index.catch_up,
                State::Starting(..) => unreachable!(),
            };
            catch_up.step(
                &engine.pool,
                false,
                false,
                &mut Report::default(),
                &mut Phases::unseen(),
            )?;
            let through = engine.writer.archive_position();
            if catch_up.caught_up(through.inputs)
                && catch_up.writer.followed_position().index_covers(&through)
            {
                let writer = catch_up.writer.clone();
                self.settling = Some(background(catch_up.wake.clone(), move || {
                    let ready =
                        writer.prepare_selection(through, crate::run::RECOMPUTE_STEP_ROWS)?;
                    if ready.is_some() {
                        polylogue_store::fault::check("index.new.finished", "")?;
                    }
                    Ok(ready)
                })?);
            }
            return Ok(None);
        };
        let Some(result) = take(pending)? else {
            return Ok(None);
        };
        self.settling = None;
        let Some(ready) = result else {
            return Ok(None);
        };
        let through = ready.position();
        let selected = match &mut self.state {
            State::Prepared => engine.writer.publish_prepared(ready)?,
            State::Online(index) => engine.writer.publish_replacement(
                &mut index.writer,
                ready,
                self.parent.as_deref(),
                |writer| {
                    *index
                        .serving
                        .write()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = writer;
                },
            )?,
            State::Starting(..) => unreachable!(),
        };
        let Selection::Selected(sync) = selected else {
            return Ok(None);
        };
        // The rename is irreversible even when its directory sync failed.
        // Switch every reader and the retry state before answering.
        engine.collect_indexes = sync.is_ok();
        if let State::Online(index) = &mut self.state {
            std::mem::swap(&mut engine.catch_up, &mut index.catch_up);
            engine.catch_up.serve(engine.writer.sender());
            engine.reads = Arc::clone(&engine.catch_up.reads);
            engine
                .capture
                .serve(engine.writer.sender(), Arc::clone(&engine.reads));
            std::mem::swap(&mut engine.import_reads, &mut index.import_reads);
            engine.recompute_stage = None;
        }
        engine.recomputing = false;
        sync?;
        Ok(Some(through))
    }
}

impl Drop for NewIndex {
    fn drop(&mut self) {
        self.answer(Err(EngineError::Stopped));
    }
}

impl Engine {
    /// The daemon accepts requests only after this generation serves.
    pub fn open_prepared_index(
        config: super::Config,
        archive: polylogue_store::Archive,
        prepared: polylogue_store::archive::index_build::PreparedReplacement,
    ) -> Result<Self, EngineError> {
        let writer = Writer::start_prepared(&archive, prepared)?;
        let mut engine = Self::with_writer(config, archive, writer)?;
        let stop = engine.archive.stop().clone();
        polylogue_store::cancellation::under(&stop, || {
            let mut report = Report::default();
            engine.resume_bundle_imports(&mut report)?;
            polylogue_store::fault::check(
                "index.new.before_reading",
                &engine.archive.root.to_string_lossy(),
            )?;
            engine.new_index = Some(NewIndex {
                parent: None,
                reply: None,
                _stage: activity::StageHandle::start("rebuilding the index"),
                state: State::Prepared,
                settling: None,
            });
            engine.drive_catch_up(&mut report, None, |engine| Ok(engine.new_index.is_none()))
        })?;
        Ok(engine)
    }

    pub(super) fn build_new_index(&mut self, serving: ServingWriter, parent: Parent, reply: Reply) {
        if self.new_index.is_some() {
            // A disconnected requester no longer needs the refusal.
            reply
                .send(Err(StoreError::Invalid(
                    "an index rebuild is already running".into(),
                )
                .into()))
                .ok();
            return;
        }
        let sender = self.writer.sender();
        let root = self.archive.root.clone();
        let started = background(self.catch_up.wake.clone(), move || {
            let writer = sender.start_replacement()?;
            polylogue_store::fault::check("index.new.before_reading", &root.to_string_lossy())?;
            Ok(writer)
        });
        match started {
            Ok(starting) => {
                // A cancelled or failed candidate also leaves private files.
                self.collect_indexes = true;
                self.new_index = Some(NewIndex {
                    parent,
                    reply: Some(reply),
                    _stage: activity::StageHandle::start("rebuilding the index"),
                    state: State::Starting(starting, serving),
                    settling: None,
                });
            }
            Err(error) => {
                // Only the original requester can receive this startup failure.
                reply.send(Err(error)).ok();
            }
        }
    }

    pub(super) fn step_new_index(&mut self) -> Result<(), EngineError> {
        let Some(mut index) = self.new_index.take() else {
            return Ok(());
        };
        match index.step(self) {
            Ok(None) => self.new_index = Some(index),
            Ok(Some(through)) => index.answer(Ok(through)),
            Err(error) if index.prepared() => return Err(error),
            Err(error) => {
                index.answer(Err(error));
            }
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "faults"))]
mod tests;
