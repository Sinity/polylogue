//! The catch-up sweep: stored chains whose parse state is pending, parsed
//! newest first by each input's activity time (`catch_up_order`), with a
//! short turn across recent formats when an index starts empty. An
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
use std::collections::VecDeque;

/// Inputs whose pending chains one page plans, per parse worker. A watched
/// change is taken up between pages, so a page is kept to a few tasks per
/// worker: a live change waits for about that much catch-up work.
const PAGE_INPUTS_PER_WORKER: usize = 4;
/// How long a sweep that met a failure of something other than a chain's
/// bytes waits before the next one.
const RETRY_AFTER: Duration = Duration::from_secs(60);

/// Where the sweep stands. Kept in memory only: a restarted daemon begins a
/// new sweep at the newest input, and the index's parse states make every
/// chain parsed already cost one read. Once a sweep finishes cleanly through
/// an inputs commit, later checks inspect only inputs committed after it
/// unless parser versions change or a full restart is requested.
#[derive(Debug, Default)]
pub(crate) struct CatchUp {
    /// The index was empty when the engine opened, before it took live files.
    first_turn_due: bool,
    /// The sweep in progress: its bound, the parser versions it plans for,
    /// and its progress cursor.
    running: Option<Sweep>,
    /// The bound and parser versions of the last sweep that finished cleanly.
    finished: Option<FinishedSweep>,
    /// When a sweep that met a failure not of a chain's bytes may run again.
    retry_at: Option<Instant>,
    /// Another check is requested once the running sweep ends (or now if none
    /// runs): inspects inputs committed after `finished.through`.
    again: bool,
}

#[derive(Debug)]
struct FinishedSweep {
    through: u64,
    index_instance: String,
    parsing_position: i64,
    versions: Vec<(String, String)>,
}

#[derive(Debug)]
struct Sweep {
    through: u64,
    versions: Vec<(String, String)>,
    kind: SweepKind,
    failed: bool,
}

#[derive(Debug)]
enum SweepKind {
    /// Walk every input in `catch_up_order`, newest first.
    Full { after: Option<OrderKey> },
    /// On an empty index, let recent formats publish their first inputs.
    First { remaining: VecDeque<String> },
    /// Check only inputs whose revisions or observations committed after the
    /// last clean sweep's bound.
    Since { remaining: VecDeque<String> },
}

impl CatchUp {
    pub(crate) fn new(index_empty: bool) -> Self {
        Self {
            first_turn_due: index_empty,
            ..Self::default()
        }
    }

    /// Forget the sweep: the next one starts at the newest input and walks the
    /// whole archive.
    pub(crate) fn restart(&mut self) {
        *self = Self::new(self.first_turn_due);
    }

    /// A sweep is under way and has not reached the end of its scope.
    pub(crate) fn running(&self) -> bool {
        self.running.is_some()
    }

    /// Another sweep is pending once the running one ends: checks inputs
    /// committed since the last clean sweep without re-walking older ones.
    pub(crate) fn sweep_again(&mut self) {
        self.again = true;
    }

    fn has_pending(&self, versions: &[(String, String)]) -> bool {
        self.running.is_some()
            || self.again
            || self.retry_at.is_some_and(|at| Instant::now() >= at)
            || self
                .finished
                .as_ref()
                .is_none_or(|done| done.versions.as_slice() != versions)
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
            let reader = self.reads.reader()?;
            let through = inputs_commit(&reader)?;
            let (index_instance, parsing_position) = reader.parsing_position_mark()?;
            self.catch_up.retry_at = None;
            self.catch_up.again = false;
            let incremental = self
                .catch_up
                .finished
                .as_ref()
                .filter(|done| {
                    done.versions == versions
                        && done.index_instance == index_instance
                        && done.through <= through
                        && (done.through < through || done.parsing_position == parsing_position)
                })
                .map(|done| done.through);
            let kind = match incremental {
                Some(after) if after == through => {
                    return Ok(false);
                }
                Some(after) => {
                    let remaining = reader.captured_inputs_between(after, through)?;
                    if remaining.is_empty() {
                        if let Some(done) = self.catch_up.finished.as_mut() {
                            done.through = through;
                            done.parsing_position = parsing_position;
                        }
                        return Ok(false);
                    }
                    SweepKind::Since {
                        remaining: remaining.into(),
                    }
                }
                None if self.catch_up.first_turn_due || parsing_position == 0 => SweepKind::First {
                    remaining: reader.first_inputs_by_format(&versions)?.into(),
                },
                None => SweepKind::Full { after: None },
            };
            drop(reader);
            self.catch_up.first_turn_due = false;
            self.catch_up.running = Some(Sweep {
                through,
                versions: versions.clone(),
                kind,
                failed: false,
            });
        }
        let stage = polylogue_store::activity::StageHandle::start(
            polylogue_model::missing::stages::PARSING,
        )
        .unit(polylogue_store::activity::Unit::Files)
        .newest_first();
        let page_inputs =
            (self.config.workers * PAGE_INPUTS_PER_WORKER).max(PAGE_INPUTS_PER_WORKER);
        loop {
            if self.archive.stop().is_cancelled() || self.poll_request() {
                return Ok(false);
            }
            let (page_chains, done_after_page, next_full_after, taken) = {
                let sweep = self.catch_up.running.as_mut().expect("a sweep runs");
                let reader = self.reads.reader()?;
                match &mut sweep.kind {
                    SweepKind::Full { after } => {
                        let page = reader.pending_chains(
                            &sweep.versions,
                            after.as_ref(),
                            sweep.through,
                            page_inputs,
                        )?;
                        let done = page.next.is_none();
                        (page.chains, done, page.next, 0)
                    }
                    SweepKind::Since { remaining } | SweepKind::First { remaining } => {
                        let take = remaining.len().min(page_inputs);
                        let refs: Vec<&str> =
                            remaining.iter().take(take).map(String::as_str).collect();
                        let chains =
                            reader.pending_chains_for(&refs, &sweep.versions, sweep.through)?;
                        let done = remaining.len() == take;
                        (chains, done, None, take)
                    }
                }
            };
            let sweep = self.catch_up.running.as_ref().expect("a sweep runs");
            let errors_before = pass.errors.len();
            let reached = if matches!(sweep.kind, SweepKind::First { .. }) {
                // The first turn leaves gaps between the inputs it visits.
                None
            } else {
                page_chains
                    .last()
                    .and_then(|chain| chain.observed_at)
                    .and_then(polylogue_model::Timestamp::from_unix_ms)
            };
            stage.add(page_chains.len() as u64);
            // The page names the chains the sweep's bound admits; each is
            // planned from its state now. A chain the live path read further
            // meanwhile is planned from there, or not at all once it is
            // parsed, so catch-up never replaces a newer parse with a
            // shorter one.
            let chains = self
                .reads
                .reader()?
                .refresh_pending_chains(&page_chains, &sweep.versions)?;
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
            let sweep = self.catch_up.running.as_mut().expect("a sweep runs");
            if let SweepKind::Since { remaining } | SweepKind::First { remaining } = &mut sweep.kind
            {
                remaining.drain(..taken);
            }
            if done_after_page && matches!(sweep.kind, SweepKind::First { .. }) {
                sweep.kind = SweepKind::Full { after: None };
            } else if !done_after_page {
                if let Some(next) = next_full_after
                    && let SweepKind::Full { after } = &mut sweep.kind
                {
                    *after = Some(next);
                }
            } else {
                let sweep = self.catch_up.running.take().expect("a sweep runs");
                if sweep.failed {
                    self.catch_up.retry_at = Some(Instant::now() + RETRY_AFTER);
                } else {
                    let (index_instance, parsing_position) =
                        self.reads.reader()?.parsing_position_mark()?;
                    self.catch_up.finished = Some(FinishedSweep {
                        through: sweep.through,
                        index_instance,
                        parsing_position,
                        versions: sweep.versions,
                    });
                }
                return Ok(false);
            }
            if self.source_changes_waiting() {
                return Ok(true);
            }
        }
    }
}
