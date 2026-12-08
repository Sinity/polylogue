//! A new index: an empty index catching up with the same archive beside
//! the serving one, through the same catch-up and the same workers, which
//! serves once it holds the archive. It has its own writer and its own
//! results, so nothing parsed for one index can reach the other. Capture,
//! the archive writers and the pool stay as they are.

use crate::catch_up::CatchUp;
use crate::run::Phases;
use crate::{Engine, EngineError, Report};
use polylogue_store::archive::writer::Position;
use polylogue_store::{StoreError, Writer, WriterSender, activity};
use std::sync::{Arc, RwLock, mpsc::SyncSender};
use std::thread::JoinHandle;

type Reply = SyncSender<Result<Position, EngineError>>;
type ServingWriter = Arc<RwLock<WriterSender>>;

type Parent = Option<Arc<polylogue_store::writer::ParentLifetime>>;

pub(super) struct NewIndex {
    serving: ServingWriter,
    /// The request that asked for it.
    parent: Parent,
    reply: Option<Reply>,
    _stage: activity::StageHandle,
    state: State,
}

enum State {
    /// The empty index's files and writer are being made, off the loop.
    Starting(JoinHandle<Result<Writer, EngineError>>),
    CatchingUp {
        writer: Box<Writer>,
        catch_up: Box<CatchUp>,
        /// The archive position the index must hold to serve.
        through: Position,
        /// Summaries and search of what was parsed finish, off the loop.
        finishing: Option<JoinHandle<Result<(), EngineError>>>,
        /// How many times the index was finished and the archive had moved
        /// meanwhile. After the first, capture is held until it serves:
        /// what is left is small, and live commits could otherwise keep
        /// the index from ever holding the archive.
        moved: u32,
    },
    /// Answered: it serves, or was given up.
    Ended,
}

impl NewIndex {
    /// The chains whose parse into this index is failing, for `status`:
    /// the index would serve without them.
    pub(crate) fn failing(&self) -> impl Iterator<Item = polylogue_model::Failure> + '_ {
        let State::CatchingUp { catch_up, .. } = &self.state else {
            return None.into_iter().flatten();
        };
        Some(
            catch_up
                .retries
                .failures()
                .map(|failure| failure.clone().doing("in the index being built")),
        )
        .into_iter()
        .flatten()
    }

    fn answer(&mut self, result: Result<Position, EngineError>) {
        if let Some(reply) = self.reply.take() {
            let _ = reply.send(result);
        }
    }
}

impl Drop for NewIndex {
    fn drop(&mut self) {
        self.answer(Err(EngineError::Stopped));
    }
}

/// Recomputes, summarizes and indexes for search what `writer`'s index
/// holds, so it serves complete.
fn finish(writer: &WriterSender) -> Result<(), EngineError> {
    writer.flush_rows()?;
    while writer
        .recompute_step(crate::run::RECOMPUTE_STEP_ROWS)?
        .is_some()
    {}
    writer.summarize()?;
    Ok(())
}

impl Engine {
    /// Starts the writers on an index prepared before the daemon opened
    /// the archive, brings it to the archive and selects it, before the
    /// daemon accepts requests or captures.
    pub fn open_prepared_index(
        config: super::Config,
        archive: polylogue_store::Archive,
        prepared: polylogue_store::archive::index_build::PreparedReplacement,
    ) -> Result<Self, EngineError> {
        let writer = Writer::start_prepared(&archive, prepared)?;
        let mut engine = Self::with_writer(config, archive, writer)?;
        let captures = std::mem::replace(&mut engine.config.captures, false);
        let stop = engine.archive.stop().clone();
        polylogue_store::cancellation::under(&stop, || {
            let mut report = Report::default();
            engine.resume_bundle_imports(&mut report)?;
            loop {
                let through = engine.writer.archive_position();
                polylogue_store::fault::check(
                    "index.new.before_reading",
                    &engine.archive.root.to_string_lossy(),
                )?;
                engine.drive(&mut report, None, |engine| {
                    engine.catch_up.caught_up(through.inputs)
                })?;
                finish(&engine.catch_up.writer)?;
                let current = engine.writer.archive_position();
                if current.index_covers(&through) && through.index_covers(&current) {
                    engine.writer.sync_index()?;
                }
                if engine.writer.publish_prepared(through)? {
                    return Ok::<(), EngineError>(());
                }
            }
        })?;
        engine.phases = Phases::default();
        engine.config.captures = captures;
        engine.collect_indexes = true;
        Ok(engine)
    }

    /// Whether capture starts nothing now ([`State::CatchingUp::moved`]).
    pub(super) fn new_index_holds_capture(&self) -> bool {
        self.new_index.as_ref().is_some_and(
            |new_index| matches!(new_index.state, State::CatchingUp { moved, .. } if moved > 0),
        )
    }

    pub(super) fn build_new_index(&mut self, serving: ServingWriter, parent: Parent, reply: Reply) {
        if self.new_index.is_some() {
            let _ = reply.send(Err(StoreError::Invalid(
                "an index rebuild is already running".into(),
            )
            .into()));
            return;
        }
        let sender = self.writer.sender();
        let root = self.archive.root.clone();
        let started = polylogue_model::spawn_named("polylogue-new-index", move || {
            let writer = sender.start_replacement()?;
            polylogue_store::fault::check("index.new.before_reading", &root.to_string_lossy())?;
            Ok(writer)
        });
        match started {
            Ok(starting) => {
                self.new_index = Some(NewIndex {
                    serving,
                    parent,
                    reply: Some(reply),
                    _stage: activity::StageHandle::start("rebuilding the index"),
                    state: State::Starting(starting),
                });
            }
            Err(error) => {
                let _ = reply.send(Err(error.into()));
            }
        }
    }

    /// Steps the new index: its catch-up reads what is pending, and once
    /// it holds the archive it is selected and serves.
    pub(super) fn step_new_index(
        &mut self,
        stopping: bool,
        went_idle: bool,
    ) -> Result<(), EngineError> {
        let Some(new_index) = &mut self.new_index else {
            return Ok(());
        };
        // The request that asked is gone: nobody waits for this index. Its
        // files are collected with the other unused ones.
        if let Some(gone) = new_index
            .parent
            .as_ref()
            .and_then(|parent| parent.check().err())
        {
            if let Some(mut new_index) = self.new_index.take() {
                polylogue_store::log!(info, "index rebuild given up: {gone}");
                new_index.answer(Err(gone.into()));
            }
            self.collect_indexes = true;
            return Ok(());
        }
        let worker_died =
            || EngineError::from(std::io::Error::other("the index rebuild worker panicked"));
        let stepped = match &mut new_index.state {
            State::Starting(starting) if !starting.is_finished() => return Ok(()),
            State::Starting(_) => {
                let State::Starting(starting) =
                    std::mem::replace(&mut new_index.state, State::Ended)
                else {
                    unreachable!("matched above");
                };
                starting
                    .join()
                    .unwrap_or_else(|_| Err(worker_died()))
                    .and_then(|writer| {
                        let catch_up = CatchUp::new(
                            writer.sender(),
                            Arc::clone(&self.blobs),
                            self.config.reader_memory_per_connection()?,
                            self.config.chunk,
                        )?;
                        self.pool.lend_to(&catch_up.writer);
                        new_index.state = State::CatchingUp {
                            through: self.writer.archive_position(),
                            writer: Box::new(writer),
                            catch_up: Box::new(catch_up),
                            finishing: None,
                            moved: 0,
                        };
                        Ok(false)
                    })
            }
            State::CatchingUp {
                writer,
                catch_up,
                through,
                finishing,
                moved,
            } => (|| {
                let capture = &self.capture;
                catch_up.step(
                    &self.pool,
                    false,
                    stopping,
                    went_idle,
                    &mut Report::default(),
                    &mut Phases::unseen(),
                )?;
                // At a stop its tasks end where they stand, so it may look
                // caught up without being so: nothing is finished or
                // selected then.
                // A tool database being read commits again: the index is
                // selected between two reads.
                if stopping || !catch_up.caught_up(through.inputs) || capture.captures.pending() {
                    return Ok(false);
                }
                match finishing.take() {
                    None => {
                        let sender = writer.sender();
                        *finishing = Some(polylogue_model::spawn_named(
                            "polylogue-new-index",
                            move || finish(&sender),
                        )?);
                        Ok(false)
                    }
                    Some(running) if !running.is_finished() => {
                        *finishing = Some(running);
                        Ok(false)
                    }
                    Some(finished) => {
                        finished.join().unwrap_or_else(|_| Err(worker_died()))?;
                        polylogue_store::fault::check("index.new.finished", "")?;
                        // The archive may have moved meanwhile: the index
                        // serves only holding all of it. A capture in
                        // flight may have taken the serving writer and may
                        // yet commit through it: the index serves once it
                        // has ended, and capture starts nothing meanwhile.
                        let current = self.writer.archive_position();
                        if !(current.index_covers(through) && through.index_covers(&current))
                            || !capture.in_flight.is_empty()
                        {
                            *through = current;
                            *moved += 1;
                            return Ok(false);
                        }
                        writer.sync_index()?;
                        Ok(true)
                    }
                }
            })(),
            State::Ended => Ok(false),
        };
        match stepped {
            Ok(false) => Ok(()),
            Ok(true) => self.select_new_index(),
            Err(error) => {
                if let Some(mut new_index) = self.new_index.take() {
                    new_index.answer(Err(error));
                }
                Ok(())
            }
        }
    }

    /// Selects the new index. Its catch-up becomes the serving one and
    /// capture reads through its files; the earlier index's writer stops.
    fn select_new_index(&mut self) -> Result<(), EngineError> {
        let Some(mut new_index) = self.new_index.take() else {
            return Ok(());
        };
        let serving = Arc::clone(&new_index.serving);
        let State::CatchingUp {
            writer, through, ..
        } = &mut new_index.state
        else {
            return Ok(());
        };
        let through = *through;
        let mut selected = false;
        // What the workers' tasks take their writer from is set in the
        // selection itself, before the earlier index's writer stops: a
        // capture under way goes on through the index that serves now.
        let tasks_serving = &self.pool.context().serving;
        let published = self.writer.publish_replacement(writer, through, |writer| {
            *tasks_serving
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = writer.clone();
            *serving
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = writer;
            selected = true;
        });
        if !selected {
            match published {
                // The archive moved between the check and the selection.
                Ok(_) => {
                    if let State::CatchingUp { through, moved, .. } = &mut new_index.state {
                        *through = self.writer.archive_position();
                        *moved += 1;
                    }
                    self.new_index = Some(new_index);
                }
                Err(error) => new_index.answer(Err(error.into())),
            }
            return Ok(());
        }
        let State::CatchingUp { mut catch_up, .. } =
            std::mem::replace(&mut new_index.state, State::Ended)
        else {
            unreachable!("matched above");
        };
        catch_up.serve(self.writer.sender());
        self.catch_up = *catch_up;
        self.reads = Arc::clone(&self.catch_up.reads);
        self.import_reads = self
            .writer
            .read_pool(1, self.config.reader_memory_per_connection()?)?;
        self.capture
            .serve(self.writer.sender(), Arc::clone(&self.reads));
        self.recomputing = true;
        self.collect_indexes = published.is_ok();
        new_index.answer(published.map(|_| through).map_err(EngineError::from));
        Ok(())
    }
}
