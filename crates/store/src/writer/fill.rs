//! The end of an index's first fill from empty: composing what a fill
//! nobody reads only stored ([`crate::summary::unread_fill`]), and the
//! transaction after which the index is an ordinary one.

use super::session_rows::fill;
use super::*;
use crate::summary::parallel::{FoldWorkers, InOrder};
use crate::summary::unread_fill::{self, Stage};
use crate::write_failure::{StepFailed, Steps};

/// Statements whose rows one transaction writes. Workers resolve the next
/// ones meanwhile, and a stop loses at most this much.
const STATEMENTS_PER_STEP: i64 = if cfg!(test) { 7 } else { 65_536 };

impl IndexWriterThread {
    /// Ends the first fill, if one runs. `rx` is read between two
    /// transactions of a long end: what it brings waits in `held_back`.
    pub(super) fn end_fill(
        &mut self,
        rx: &Receiver<IndexWriterMessage>,
        held_back: &mut std::collections::VecDeque<IndexWriterMessage>,
    ) {
        let workers =
            self.queue
                .fold_workers(&self.files, &self.stop, summary_thread::after_fill_slots);
        let ended = self
            .compose_fill(workers.as_ref(), rx, held_back)
            .and_then(|()| self.finish_fill(workers.as_ref()));
        match ended {
            Ok(true) => {
                let unread = std::mem::take(&mut self.unread_fill);
                if unread {
                    self.log_limit = self.location.index_log_limit();
                }
                self.serve_with_smaller_cache();
                self.commits
                    .locked()
                    .committed(crate::completion::CommittedParts::CONTENT);
                // Every session marked during the fill folds once now.
                self.summaries.request(if unread {
                    summary_thread::SummaryWaiter::AfterFill
                } else {
                    summary_thread::SummaryWaiter::Nobody
                });
            }
            Ok(false) => {}
            // The next start goes on from the last committed step.
            Err(_) if self.stop.is_cancelled() => {}
            Err(failed) => {
                self.after_lost_unit("index start", &failed.error, &[]);
                // The fill's end is tried again when catch-up next
                // finds nothing pending.
                self.report.errors.push(polylogue_model::Failure::new(
                    format_args!("index start: {}", failed.step),
                    &failed.error,
                ));
                crate::log!(warning, "writer: index start: {failed}");
            }
        }
    }

    /// Composes every session of a fill that only stored statements, from
    /// where an earlier end of it stopped.
    fn compose_fill(
        &mut self,
        workers: Option<&FoldWorkers>,
        rx: &Receiver<IndexWriterMessage>,
        held_back: &mut std::collections::VecDeque<IndexWriterMessage>,
    ) -> std::result::Result<(), StepFailed> {
        let started = std::time::Instant::now();
        let stage = |writer: &Self| {
            Steps::new(&writer.index, INDEX_WRITER, "index start")
                .step("stage", unread_fill::stage(&writer.index))
        };
        let Some(begun) = stage(self)? else {
            return Ok(());
        };
        if begun == Stage::Storing {
            self.fill_step(Stage::Messages(0), |context| {
                fill::name_events(context)?;
                Ok(Default::default())
            })?;
        }
        if let Some(Stage::Messages(after)) = stage(self)? {
            self.compose_ranges(
                ("message_parse", after),
                workers,
                (rx, held_back),
                fill::resolve_messages,
                |step, range| step.messages(range),
                Stage::Messages,
            )?;
            self.fill_step(Stage::Events(0), |_| Ok(Default::default()))?;
        }
        if let Some(Stage::Events(after)) = stage(self)? {
            self.compose_ranges(
                ("event_parse", after),
                workers,
                (rx, held_back),
                fill::resolve_events,
                |step, range| step.events(range),
                Stage::Events,
            )?;
            self.fill_step(Stage::Composed, |context| {
                let mut step = fill::FillStep::new(context);
                step.sessions()?;
                step.finish()
            })?;
        }
        crate::log!(
            info,
            "writer: composed the filled index in {:.3} s",
            started.elapsed().as_secs_f64()
        );
        Ok(())
    }

    /// Composes the statements of a table after a key, resolved in ranges
    /// on the workers and written here, a bounded number per transaction.
    fn compose_ranges<T: Send + 'static>(
        &mut self,
        (table, mut after): (&str, i64),
        workers: Option<&FoldWorkers>,
        (rx, held_back): (
            &Receiver<IndexWriterMessage>,
            &mut std::collections::VecDeque<IndexWriterMessage>,
        ),
        resolve: fn(&Connection, (i64, i64)) -> Result<fill::Resolved<T>>,
        write: fn(&mut fill::FillStep<'_, '_>, fill::Resolved<T>) -> Result<()>,
        reached: fn(i64) -> Stage,
    ) -> std::result::Result<(), StepFailed> {
        let ranges = Steps::new(&self.index, INDEX_WRITER, "index start")
            .step("ranges", fill::ranges(&self.index, table, after))?;
        let mut resolved = InOrder::new(workers, ranges, resolve);
        loop {
            let from = after;
            let mut next = Steps::new(&self.index, INDEX_WRITER, "index start")
                .step("resolve", resolved.next(&self.index))?;
            if next.is_none() {
                return Ok(());
            }
            self.fill_step_to(|context| {
                let mut step = fill::FillStep::new(context);
                while let Some(range) = next.take() {
                    after = range.last;
                    write(&mut step, range)?;
                    if after - from >= STATEMENTS_PER_STEP {
                        break;
                    }
                    next = resolved.next(context.tx)?;
                }
                Ok((reached(after), step.finish()?))
            })?;
            self.between_fill_steps(rx, held_back);
        }
    }

    fn fill_step(
        &mut self,
        stage: Stage,
        write: impl FnOnce(&session_rows::Context<'_>) -> Result<record::MessageWork>,
    ) -> std::result::Result<(), StepFailed> {
        self.fill_step_to(|context| Ok((stage, write(context)?)))
    }

    /// One transaction of the fill's composition, with the stage it reaches.
    fn fill_step_to(
        &mut self,
        write: impl FnOnce(&session_rows::Context<'_>) -> Result<(Stage, record::MessageWork)>,
    ) -> std::result::Result<(), StepFailed> {
        let steps = Steps::new(&self.index, INDEX_WRITER, "index start");
        steps.step("stop", self.stop.check())?;
        let mut meter = record::WorkMeter::compose(&self.index);
        let tx = steps.step("begin", crate::unit::Unit::begin(&self.index))?;
        let written = (|| {
            let changes = crate::change_summary::ChangeSummary::of(&tx)?;
            let counter = bump_counter(&tx)?;
            let (stage, work) = write(&session_rows::Context {
                tx: &tx,
                counter,
                changes: &changes,
            })?;
            unread_fill::set_stage(&tx, stage)?;
            crate::fault::check("write.fill_step", "")?;
            Ok(work)
        })();
        meter.messages = steps.step("composition", written)?;
        meter.composed();
        let committing = std::time::Instant::now();
        steps.step("commit", tx.commit())?;
        let messages = meter.messages.written_messages;
        drop(meter);
        self.after_commit(AfterCommit {
            units: 1,
            messages,
            commit_time: committing.elapsed(),
            ..AfterCommit::default()
        });
        Ok(())
    }

    /// Merges row keys and has the log copied, as between two batches.
    /// Messages wait until the fill has ended, except a finished copy's.
    fn between_fill_steps(
        &mut self,
        rx: &Receiver<IndexWriterMessage>,
        held_back: &mut std::collections::VecDeque<IndexWriterMessage>,
    ) {
        self.merge_row_keys();
        self.copy_index_log();
        while !self.stop.is_cancelled() {
            let message = if self.holds_back() {
                rx.recv_timeout(BATCH_IDLE).ok()
            } else {
                rx.try_recv().ok()
            };
            match message {
                Some(IndexWriterMessage::LogCopied(done, _)) => {
                    self.copying = None;
                    self.after_log_copy(done);
                }
                Some(message) => held_back.push_back(message),
                None if self.holds_back() => {}
                None => return,
            }
        }
    }

    /// The transaction after which the index is an ordinary one: it starts
    /// keeping each statement's `apart`, which the fill left unset, and
    /// does what a fill nobody reads left to it. Whether a fill ran.
    fn finish_fill(
        &mut self,
        workers: Option<&FoldWorkers>,
    ) -> std::result::Result<bool, StepFailed> {
        let index = &self.index;
        let steps = Steps::new(index, INDEX_WRITER, "index start");
        // Every batch has committed and only this thread writes, so what
        // the workers read holds below.
        let started = std::time::Instant::now();
        let apart = steps.step(
            "apart read",
            crate::index::file::IndexStart::recorded(index).and_then(|start| {
                start
                    .map(|_| session_rows::messages::statements_apart(index, workers))
                    .transpose()
            }),
        )?;
        if let Some(workers) = workers {
            steps.step("read ahead", unread_fill::read_ahead(index, workers))?;
        }
        let tx = steps.step("begin", crate::unit::Unit::begin(index))?;
        let cleared = steps.step("clear start", crate::index::file::clear_start(&tx))?;
        if let Some(apart) = apart {
            steps.step(
                "apart update",
                session_rows::messages::mark_apart(&tx, &apart),
            )?;
            crate::log!(
                info,
                "writer: the filled index marks {} statements apart in {:.3} s",
                apart.len(),
                started.elapsed().as_secs_f64()
            );
        }
        steps.step("unread fill", unread_fill::finish(&tx))?;
        steps.step("commit", tx.commit())?;
        Ok(cleared)
    }
}
