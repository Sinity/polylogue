//! The end of an index's first fill from empty: composing what a fill
//! nobody reads only stored ([`crate::summary::unread_fill`]), and the
//! transaction after which the index is an ordinary one.

use super::session_rows::fill;
use super::*;
use crate::summary::parallel::{FoldWorkers, InOrder};
use crate::summary::unread_fill;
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
        held_back: &mut turn::HeldBack,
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
            // The next start composes again; what is right stays unwritten.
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

    /// Composes every session of a fill that only stored statements: all
    /// messages, then the events, which are placed by them, then the rest.
    fn compose_fill(
        &mut self,
        workers: Option<&FoldWorkers>,
        rx: &Receiver<IndexWriterMessage>,
        held_back: &mut turn::HeldBack,
    ) -> std::result::Result<(), StepFailed> {
        let started = std::time::Instant::now();
        let steps = Steps::new(&self.index, INDEX_WRITER, "index start");
        if !steps.step("fill", unread_fill::running(&self.index))? {
            return Ok(());
        }
        if steps.step("fill", unread_fill::storing(&self.index))? {
            let mut after = steps.step("names", unread_fill::naming_after(&self.index))?;
            while let Some(last) = after {
                self.fill_step(|context| {
                    after = fill::name_events_without_id(context, last)?;
                    unread_fill::named(context.tx, context.counter, after)?;
                    Ok(0)
                })?;
                self.between_fill_steps(rx, held_back);
            }
            self.fill_step(|context| {
                fill::name_events(context)?;
                unread_fill::begin_composing(context.tx)?;
                Ok(0)
            })?;
        }
        let mut after = Steps::new(&self.index, INDEX_WRITER, "index start").step(
            "settlement",
            crate::meta_get(&self.index, unread_fill::SETTLED),
        )?;
        // A settlement key is written only after both statement passes.
        // Changes since then have already composed their own statements.
        if after.is_none() {
            self.compose_ranges(
                "message_parse",
                workers,
                (rx, held_back),
                fill::resolve_messages,
                |step, range| step.messages(range),
            )?;
            // Each shown ID belongs to exactly one range. Only a resumed
            // composition can have projections to compare before this pass.
            let existing = Steps::new(&self.index, INDEX_WRITER, "index start").step(
                "event rows",
                self.index.exists("SELECT EXISTS(SELECT 1 FROM event)", []),
            )?;
            self.compose_ranges(
                "event_parse",
                workers,
                (rx, held_back),
                fill::resolve_events,
                |step, range| step.events(range, existing),
            )?;
        }
        if after.as_deref() != Some("") {
            Steps::new(&self.index, INDEX_WRITER, "index start")
                .step("composition", fill::freeze_names(&self.index))?;
            loop {
                self.fill_step(|context| {
                    let mut step = fill::FillStep::new(context);
                    after = step.settle(after.as_deref().unwrap_or_default())?;
                    crate::meta_set(
                        context.tx,
                        unread_fill::SETTLED,
                        after.as_deref().unwrap_or_default(),
                    )?;
                    step.finish()
                })?;
                if after.is_none() {
                    break;
                }
                self.between_fill_steps(rx, held_back);
            }
            Steps::new(&self.index, INDEX_WRITER, "index start").step(
                "composition",
                self.index
                    .execute_batch("DROP TABLE temp.fill_names")
                    .map_err(StoreError::from),
            )?;
        }
        Steps::new(&self.index, INDEX_WRITER, "index start")
            .step("settlement", crate::fault::check("write.fill_settled", ""))?;
        crate::log!(
            info,
            "writer: composed the filled index in {:.3} s",
            started.elapsed().as_secs_f64()
        );
        Ok(())
    }

    /// Composes the statements of a table, resolved in ranges on the workers and written here, a bounded number per transaction.
    fn compose_ranges<T: Send + 'static>(
        &mut self,
        table: &str,
        workers: Option<&FoldWorkers>,
        (rx, held_back): (&Receiver<IndexWriterMessage>, &mut turn::HeldBack),
        resolve: fn(&Connection, (i64, i64)) -> Result<fill::Resolved<T>>,
        write: impl Fn(&mut fill::FillStep<'_, '_>, fill::Resolved<T>) -> Result<()>,
    ) -> std::result::Result<(), StepFailed> {
        let steps = Steps::new(&self.index, INDEX_WRITER, "index start");
        let mut composed =
            steps.step("ranges", unread_fill::composed_through(&self.index, table))?;
        let ranges = steps.step("ranges", fill::ranges(&self.index, table, composed))?;
        let mut resolved = InOrder::new(workers, ranges, resolve);
        loop {
            let mut next = Steps::new(&self.index, INDEX_WRITER, "index start")
                .step("resolve", resolved.next(&self.index))?;
            if next.is_none() {
                return Ok(());
            }
            self.fill_step(|context| {
                let mut step = fill::FillStep::new(context);
                let mut statements = 0;
                while let Some(range) = next.take() {
                    statements += range.statements;
                    write(&mut step, range)?;
                    if statements >= STATEMENTS_PER_STEP {
                        break;
                    }
                    next = resolved.next(context.tx)?;
                }
                // Ranges follow one another without a gap.
                composed += statements;
                unread_fill::set_composed_through(context.tx, table, composed)?;
                step.finish()
            })?;
            self.between_fill_steps(rx, held_back);
        }
    }

    /// One transaction of the fill's composition.
    fn fill_step(
        &mut self,
        write: impl FnOnce(&session_rows::Context<'_>) -> Result<u64>,
    ) -> std::result::Result<(), StepFailed> {
        let steps = Steps::new(&self.index, INDEX_WRITER, "index start");
        steps.step("stop", self.stop.check())?;
        let tx = steps.step("begin", crate::unit::Unit::begin(&self.index))?;
        let written = (|| {
            let changes = crate::change_summary::ChangeSummary::of(&tx)?;
            let counter = bump_counter(&tx)?;
            let messages = write(&session_rows::Context {
                tx: &tx,
                counter,
                changes: &changes,
            })?;
            crate::fault::check("write.fill_step", "")?;
            Ok(messages)
        })();
        let messages = steps.step("composition", written)?;
        steps.step("commit", tx.commit())?;
        self.after_commit(AfterCommit {
            units: 1,
            messages,
            ..AfterCommit::default()
        });
        Ok(())
    }

    /// Merges row keys and has the log copied, as between two batches.
    /// Messages wait until the fill has ended, except a finished copy's.
    fn between_fill_steps(
        &mut self,
        rx: &Receiver<IndexWriterMessage>,
        held_back: &mut turn::HeldBack,
    ) {
        self.merge_row_keys();
        self.copy_index_log();
        while !self.stop.is_cancelled() {
            let message = if self.holds_back() != turn::Hold::Nothing {
                rx.recv_timeout(BATCH_IDLE).ok()
            } else {
                rx.try_recv().ok()
            };
            match message {
                Some(IndexWriterMessage::LogCopied(done)) => {
                    self.copying = None;
                    self.after_log_copy(done);
                    if std::mem::take(&mut self.overtaken) {
                        self.copy_overtaken_log();
                    }
                }
                Some(message) => held_back.push_back(message),
                None if self.holds_back() != turn::Hold::Nothing => {}
                None => return,
            }
        }
    }

    /// The transaction after which the index is an ordinary one. It does
    /// what a fill nobody reads left to it. Whether a fill ran.
    fn finish_fill(
        &mut self,
        workers: Option<&FoldWorkers>,
    ) -> std::result::Result<bool, StepFailed> {
        let index = &self.index;
        let steps = Steps::new(index, INDEX_WRITER, "index start");
        // Every batch has committed and only this thread writes, so what
        // the workers read holds below.
        if let Some(workers) = workers {
            steps.step("read ahead", unread_fill::read_ahead(index, workers))?;
        }
        let tx = steps.step("begin", crate::unit::Unit::begin(index))?;
        let cleared = steps.step("clear start", crate::index::file::clear_start(&tx))?;
        steps.step("unread fill", unread_fill::finish(&tx))?;
        steps.step("commit", tx.commit())?;
        Ok(cleared)
    }
}
