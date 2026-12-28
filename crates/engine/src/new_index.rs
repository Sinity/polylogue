//! Prepared startup and online replacement settle the same private index.
//! Only the latter has a serving generation to retire. Capturing originals
//! belongs to the archive throughout.
//!
//! The loop builds a replacement by itself where most of the archive has no
//! parse in the serving index, as after a change of its tables. The
//! replacement is filled with everything from the originals, without
//! composing and indexing row by row. Meanwhile the serving index takes in
//! what readers wait for, new commits, and the newest of the backlog up to
//! [`SERVING_SHARE`] of its bytes, which is the work done twice. A stop leaves the replacement's directory, and the
//! next start goes on with it.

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

/// Of the bytes not parsed when a replacement is begun, the serving index
/// parses one in this many itself.
const SERVING_SHARE: u64 = 20;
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
    stage: activity::StageHandle,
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

    fn give_up(&self) {
        if let State::Online(index) = &self.state
            && let Err(error) = index.writer.sender().give_up_replacement()
        {
            polylogue_store::log!(warning, "index: giving up a replacement: {error}");
        }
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
            engine.catch_up.follows(&index.catch_up);
            engine.catch_up.serve(engine.writer.sender());
            engine.reads = Arc::clone(&engine.catch_up.reads);
            engine
                .capture
                .serve(engine.writer.sender(), Arc::clone(&engine.reads));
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
            polylogue_store::fault::check(
                "index.new.before_reading",
                &engine.archive.root.to_string_lossy(),
            )?;
            engine.new_index = Some(NewIndex {
                parent: None,
                reply: None,
                stage: activity::StageHandle::start("rebuilding the index"),
                state: State::Prepared,
                settling: None,
            });
            let mut report = Report::default();
            engine.drive_catch_up(&mut report, None, |engine| Ok(engine.new_index.is_none()))
        })?;
        Ok(engine)
    }

    /// The handle of the index that serves, which a replacement takes over.
    pub fn serving_writer(&self) -> ServingWriter {
        Arc::clone(&self.serving)
    }

    /// The readers of the index being filled: the replacement's while there
    /// is one.
    pub(super) fn filled_reads(&self) -> Arc<polylogue_store::read::ReadPool> {
        Arc::clone(match &self.new_index {
            Some(NewIndex {
                state: State::Online(index),
                ..
            }) => &index.catch_up.reads,
            _ => &self.reads,
        })
    }

    /// Begins a replacement where filling the serving index would take
    /// longer: most of what the archive stores is not parsed in it. An
    /// unfinished one is gone on with at once.
    pub(super) fn replace_large_backlog(&mut self) -> Result<(), EngineError> {
        if self.new_index.is_some() || self.backlog_judged {
            return Ok(());
        }
        let writer = self.writer.sender();
        if !writer.has_unfinished_replacement()? {
            if self.catch_up.walked() {
                self.backlog_judged = true;
                return Ok(());
            }
            if !self.catch_up.listed() {
                return Ok(());
            }
            self.backlog_judged = true;
            let (stored, unparsed) = self.reads.reader()?.unparsed_bytes()?;
            if unparsed < self.config.replace_above || unparsed < stored / 2 {
                return Ok(());
            }
            // A full index with its logs and scratch peaked at 0.49 of the
            // originals' bytes (270 GB, December 2026).
            // The files of the index before this one go first.
            self.collect_unused_indexes();
            let (needed, free) = (stored / 2, writer.index_space()?);
            if free < needed {
                polylogue_store::log!(
                    warning,
                    "index: filling the serving index in place, which takes longer: an index beside it needs about {needed} bytes and {free} are free"
                );
                return Ok(());
            }
        }
        self.backlog_judged = true;
        self.start_new_index(None, None);
        Ok(())
    }

    pub(super) fn build_new_index(&mut self, parent: Parent, reply: Reply) {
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
        self.start_new_index(parent, Some(reply));
    }

    fn start_new_index(&mut self, parent: Parent, reply: Option<Reply>) {
        let serving = self.serving_writer();
        let sender = self.writer.sender();
        let root = self.archive.root.clone();
        // Unknown totals give the serving index no share; the list waits.
        let unparsed = self
            .reads
            .reader()
            .and_then(|reader| reader.unparsed_bytes())
            .map_or(0, |(_, unparsed)| unparsed);
        let started = background(self.catch_up.wake.clone(), move || {
            let writer = sender.start_replacement()?;
            polylogue_store::fault::check("index.new.before_reading", &root.to_string_lossy())?;
            Ok(writer)
        });
        match started {
            Ok(starting) => {
                // A cancelled or failed candidate also leaves private files.
                self.collect_indexes = true;
                self.catch_up.share_list(Some(unparsed / SERVING_SHARE));
                self.new_index = Some(NewIndex {
                    parent,
                    reply,
                    stage: activity::StageHandle::start("rebuilding the index"),
                    state: State::Starting(starting, serving),
                    settling: None,
                });
            }
            Err(error) => match reply {
                Some(reply) => {
                    reply.send(Err(error)).ok();
                }
                None => polylogue_store::log!(
                    warning,
                    "index: could not begin an index beside the serving one: {error}"
                ),
            },
        }
    }

    pub(super) fn step_new_index(&mut self) -> Result<(), EngineError> {
        let Some(mut index) = self.new_index.take() else {
            return Ok(());
        };
        match index.step(self) {
            Ok(None) => self.new_index = Some(index),
            Ok(Some(through)) => index.answer(Ok(through)),
            Err(error) => {
                // A daemon's stop leaves the index to its next start; a
                // request's own end or a failure gives it up.
                if !self.archive.stop().is_cancelled() {
                    index.give_up();
                }
                self.catch_up.share_list(None);
                if polylogue_model::HasCause::cause(&error) != polylogue_model::Cause::Stopping {
                    index.stage.fail(&error.to_string());
                    if index.reply.is_none() {
                        polylogue_store::log!(
                            error,
                            "index: gave up the index beside the serving one: {error}"
                        );
                    }
                }
                if index.prepared() {
                    return Err(error);
                }
                index.answer(Err(error));
            }
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "faults"))]
mod tests;
