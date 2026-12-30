//! An index built beside the serving one, which it replaces once it has
//! taken in the whole archive. Capturing originals belongs to the archive
//! throughout.
//!
//! The loop builds a replacement by itself where most of the archive has no
//! parse in the serving index, as after a change of its tables. The
//! replacement is filled with everything from the originals, without
//! composing and indexing row by row. Meanwhile the serving index takes in
//! what readers wait for, new commits, and the newest of the backlog up to
//! [`SERVING_SHARE`] of its bytes, which is the work done twice. A stop
//! leaves the replacement's directory, and the next start goes on with it.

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

/// The pointer was replaced. A directory sync error affects crash
/// durability, never which index the running service must use.
#[derive(Debug)]
pub struct SelectedIndex {
    pub through: Position,
    pub sync: polylogue_store::Result<()>,
}

type Reply = SyncSender<Result<SelectedIndex, EngineError>>;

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
    Starting(Pending<Writer>),
    Online(Box<Online>),
}

struct Online {
    writer: Writer,
    catch_up: CatchUp,
}

impl NewIndex {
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

    fn answer(&mut self, result: Result<SelectedIndex, EngineError>) {
        if let Some(reply) = self.reply.take() {
            // The requester can disconnect while the rebuild is settling.
            reply.send(result).ok();
        }
    }

    /// A moved cut releases the dispatch freeze. The next step observes
    /// the delta through ordinary catch-up before choosing a fresh target.
    fn step(&mut self, engine: &mut Engine) -> Result<Option<SelectedIndex>, EngineError> {
        if let Some(parent) = &self.parent {
            parent.check()?;
        }
        if let State::Starting(starting) = &self.state {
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
            self.state = State::Online(Box::new(Online { writer, catch_up }));
        }

        let State::Online(index) = &mut self.state else {
            unreachable!("the replacement's writer was taken above")
        };
        let Some(pending) = &self.settling else {
            let catch_up = &mut index.catch_up;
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
        let selected = engine.writer.publish_replacement(
            &mut index.writer,
            ready,
            self.parent.as_deref(),
            |writer| {
                *engine
                    .serving
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = writer;
            },
        )?;
        let Selection::Selected(sync) = selected else {
            return Ok(None);
        };
        // The rename is irreversible even when its directory sync failed.
        // Switch every reader and the retry state before answering.
        engine.collect_indexes = sync.is_ok();
        std::mem::swap(&mut engine.catch_up, &mut index.catch_up);
        engine.catch_up.serve(engine.writer.sender());
        engine.reads = Arc::clone(&engine.catch_up.reads);
        engine
            .capture
            .serve(engine.writer.sender(), Arc::clone(&engine.reads));
        engine.recompute_stage = None;
        engine.recomputing = false;
        Ok(Some(SelectedIndex { through, sync }))
    }
}

impl Drop for NewIndex {
    fn drop(&mut self) {
        self.answer(Err(EngineError::Stopped));
    }
}

impl Engine {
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
        let unparsed = if writer.has_unfinished_replacement()? {
            self.unparsed_for_share()
        } else {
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
            unparsed
        };
        self.backlog_judged = true;
        self.start_new_index(None, None, unparsed);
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
        self.start_new_index(parent, Some(reply), self.unparsed_for_share());
    }

    fn unparsed_for_share(&self) -> u64 {
        // Unknown totals give the serving index no share; the list waits.
        self.reads
            .reader()
            .and_then(|reader| reader.unparsed_bytes())
            .map_or(0, |(_, unparsed)| unparsed)
    }

    fn start_new_index(&mut self, parent: Parent, reply: Option<Reply>, unparsed: u64) {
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
                self.catch_up.share_list(Some(unparsed / SERVING_SHARE));
                self.new_index = Some(NewIndex {
                    parent,
                    reply,
                    stage: activity::StageHandle::start("rebuilding the index"),
                    state: State::Starting(starting),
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

    pub(super) fn step_new_index(&mut self) {
        let Some(mut index) = self.new_index.take() else {
            return;
        };
        match index.step(self) {
            Ok(None) => self.new_index = Some(index),
            Ok(Some(selected)) => {
                if let Err(error) = &selected.sync {
                    polylogue_store::log!(
                        warning,
                        "index: serving the new index, but directory sync failed: {error}"
                    );
                }
                index.answer(Ok(selected));
            }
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
                index.answer(Err(error));
            }
        }
    }
}

#[cfg(all(test, feature = "faults"))]
mod tests;
