//! The catch-up sweep: stored chains whose parse state is pending, parsed
//! newest first by each input's activity time (`catch_up_order`), an
//! input's older chains right after its current one. One sweep walks the
//! order once, bounded by the inputs commit the index had taken in when it
//! began. A sweep runs with each walk of every source (at the start, after
//! a missed event and every few minutes), when the parser versions differ
//! from the last sweep's, when an import leaves chains to it, and when a
//! sweep that met a failure not of a chain's own bytes is pending to be tried
//! again. A turn whose file work met such a failure runs no sweep: the
//! chains it left pending are tried again in a later turn, not at once. Files that change while the loop runs are parsed by the
//! live path, not by a new sweep; errors of other work never make the
//! archive be planned again.

use crate::*;
use polylogue_store::read::OrderKey;

/// Inputs whose pending chains one page plans, per parse worker. A watched
/// change is taken up between pages, so a page is kept to a few tasks per
/// worker: a live change waits for about that much catch-up work.
const PAGE_INPUTS_PER_WORKER: usize = 4;
/// How long a sweep that met a failure of something other than a chain's
/// bytes waits before the next one.
const RETRY_AFTER: Duration = Duration::from_secs(60);

/// Where the sweep stands. Kept in memory only: a restarted daemon begins a
/// new sweep at the newest input, and the index's parse states make every
/// chain parsed already cost one read.
#[derive(Debug, Default)]
pub(crate) struct CatchUp {
    /// The sweep in progress: its bound, the parser versions it plans for,
    /// and the key of the last input it planned.
    running: Option<Sweep>,
    /// The parser versions of the last sweep that reached the end of the
    /// order.
    finished: Option<Vec<(String, String)>>,
    /// When a sweep that met a failure not of a chain's bytes may run again.
    retry_at: Option<Instant>,
    /// Chains were left pending after the running sweep took its bound:
    /// another sweep follows it.
    again: bool,
}

#[derive(Debug)]
struct Sweep {
    through: u64,
    versions: Vec<(String, String)>,
    after: Option<OrderKey>,
    failed: bool,
}

impl CatchUp {
    /// Forget the sweep: the next one starts at the newest input.
    pub(crate) fn restart(&mut self) {
        *self = Self::default();
    }

    /// A sweep is under way and has not reached the end of the order.
    pub(crate) fn running(&self) -> bool {
        self.running.is_some()
    }

    /// Another sweep is pending once the running one ends: chains were left
    /// pending that no live plan reads (an import's, past its wait).
    pub(crate) fn sweep_again(&mut self) {
        self.finished = None;
        self.again = self.running.is_some();
    }

    fn has_pending(&self, versions: &[(String, String)]) -> bool {
        self.running.is_some()
            || self.retry_at.is_some_and(|at| Instant::now() >= at)
            || self
                .finished
                .as_ref()
                .is_none_or(|done| done.as_slice() != versions)
    }
}

/// The inputs.db commit the index has taken in: a sweep's bound.
fn inputs_commit(reader: &polylogue_store::Reader<'_>) -> Result<u64, EngineError> {
    u64::try_from(reader.read_position()?.inputs)
        .map_err(|_| EngineError::internal("the inputs commit is negative"))
}

impl Engine {
    /// Whether the catch-up sweep has work to look at.
    pub(crate) fn catch_up_pending(&self) -> Result<bool, EngineError> {
        Ok(self.catch_up.has_pending(&crate::parser_versions()))
    }

    /// Parses pending stored chains, a page of inputs at a time, newest
    /// first. True when it stopped because a watched source changed: the
    /// pass ends so the change is captured first, and the sweep goes on
    /// after the last page it finished.
    pub(crate) fn catch_up(&mut self, pass: &mut Pass) -> Result<bool, EngineError> {
        let versions = crate::parser_versions();
        if !self.catch_up.has_pending(&versions) {
            return Ok(false);
        }
        if self.catch_up.running.is_none() {
            let through = inputs_commit(&self.reads.reader()?)?;
            self.catch_up.retry_at = None;
            self.catch_up.running = Some(Sweep {
                through,
                versions: versions.clone(),
                after: None,
                failed: false,
            });
        }
        let stage = polylogue_store::activity::StageHandle::start(
            polylogue_model::missing::stages::PARSING,
        )
        .unit(polylogue_store::activity::Unit::Files)
        .newest_first();
        loop {
            if self.archive.stop().is_cancelled() || self.poll_request() {
                return Ok(false);
            }
            let sweep = self.catch_up.running.as_ref().expect("a sweep runs");
            let sweep_versions = sweep.versions.clone();
            let page = self.reads.reader()?.pending_chains(
                &sweep.versions,
                sweep.after.as_ref(),
                sweep.through,
                (self.config.workers * PAGE_INPUTS_PER_WORKER).max(PAGE_INPUTS_PER_WORKER),
            )?;
            let errors_before = pass.errors.len();
            let reached = page
                .chains
                .last()
                .and_then(|chain| chain.observed_at)
                .and_then(polylogue_model::Timestamp::from_unix_ms);
            stage.add(page.chains.len() as u64);
            // The page names the chains the sweep's bound admits; each is
            // planned from its state now. A chain the live path read further
            // meanwhile is planned from there, or not at all once it is
            // parsed, so catch-up never replaces a newer parse with a
            // shorter one.
            let chains = {
                let reader = self.reads.reader()?;
                let mut chains = Vec::with_capacity(page.chains.len());
                for chain in page.chains {
                    chains.extend(reader.pending_chain(
                        &chain.input,
                        chain.chain,
                        &sweep_versions,
                    )?);
                }
                chains
            };
            self.reparse_chains(chains, pass)?;
            if let Some(reached) = reached {
                stage.reached(reached);
            }
            let failed = pass.errors[errors_before..]
                .iter()
                .any(|failure| failure.cause != polylogue_model::Cause::Content);
            self.catch_up.running.as_mut().expect("a sweep runs").failed |= failed;
            if self.yielding() || self.archive.stop().is_cancelled() {
                return Ok(false);
            }
            match page.next {
                Some(next) => {
                    self.catch_up.running.as_mut().expect("a sweep runs").after = Some(next);
                }
                None => {
                    let sweep = self.catch_up.running.take().expect("a sweep runs");
                    if sweep.failed {
                        self.catch_up.retry_at = Some(Instant::now() + RETRY_AFTER);
                    }
                    self.catch_up.finished =
                        (!std::mem::take(&mut self.catch_up.again)).then_some(sweep.versions);
                    return Ok(false);
                }
            }
            if self.source_changes_waiting() {
                return Ok(true);
            }
        }
    }
}
