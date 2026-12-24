//! Catch-up: brings one index to its archive. What is pending is the
//! difference between the archive's chains and this index's chain states,
//! read by the store's pending-chain query and judged by
//! [`polylogue_model::chain::parse_need`]; nothing here records it, and a
//! restart reads the difference again.
//!
//! Pending chains are found two ways: the inputs the archive committed
//! after the commit number catch-up has looked through, and one walk of
//! every input, newest activity first. Capture tells catch-up nothing but
//! that the archive committed; a file that grew, a first start, a new
//! parser version and an index being rebuilt differ only in what the
//! comparison finds.
//!
//! Pending chains wait in worker rank order: new commits before the walk,
//! newest activity first within each. Only one chain of an input is
//! parsed at a time. Catch-up holds only what
//! schedules that, all of it rebuildable: the chains read and not yet
//! handed to a worker, the inputs with a parse in flight or not yet
//! committed, where the walk stands, and the chains that failed for a
//! cause other than their bytes, with when they are tried again.

use crate::parse::{End, Outcome, Parsed, Pending};
use crate::pool::{Pool, Rank};
use crate::retry::Retries;
use crate::run::Phases;
use crate::{EngineError, Report, parser_versions};
use polylogue_model::Failure;
use polylogue_store::archive::writer::Position;
use polylogue_store::read::OrderKey;
use polylogue_store::writer::PublicationOutcome;
use polylogue_store::{ReadPool, WriterSender};
use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

/// Inputs one page of the walk reads, per worker: the walk reads ahead of
/// the workers by about this much.
const PAGE_INPUTS_PER_WORKER: usize = 4;
/// How long a chain whose parse failed for a cause other than its bytes
/// waits before it is read again.
use crate::retry::RETRY_AFTER;

/// Only one chain of an input is eligible at once. The discovery
/// query orders its siblings, current first, then newest chain first.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Place {
    rank: Rank,
    input: Reverse<String>,
}

fn place(chain: &Pending) -> Place {
    Place {
        rank: chain.rank(),
        input: Reverse(chain.input.id.clone()),
    }
}

/// Only the front of an idle input's plan may appear in the ready order.
/// An archive change while leased supersedes the plan on release.
#[derive(Default)]
struct InputWork {
    plan: VecDeque<Pending>,
    lease: Lease,
    /// True if only the walk requested a new plan.
    after: Option<bool>,
}

#[derive(Default)]
enum Lease {
    #[default]
    Idle,
    Parsing,
    /// The final commit may arrive before or after the worker's reply.
    /// Both it and the outer publication are part of this input's lease.
    Publishing(Box<Parsed>),
}

pub(crate) struct CatchUp {
    pub(crate) writer: WriterSender,
    pub(crate) markers_through: Option<(String, i64)>,
    pub(crate) reads: Arc<ReadPool>,
    pub(crate) wake: crossbeam_channel::Sender<()>,
    chunk: u64,
    ready: BTreeSet<Place>,
    inputs: HashMap<String, InputWork>,
    stopping: bool,
    walk: Walk,
    /// The inputs commit number whose inputs have all been looked at.
    looked_through: u64,
    /// Chains whose parse failed for a cause other than their bytes.
    pub(crate) retries: Retries<(String, i64, Option<polylogue_store::assets::Sidecar>)>,
    results: (
        crossbeam_channel::Sender<Outcome>,
        crossbeam_channel::Receiver<Outcome>,
    ),
}

enum Walk {
    /// Waiting for the index to reach the archive position when the walk was
    /// requested. Later captures take the commit path even if they reach the
    /// index before the walk starts.
    Wanted(Position),
    Reading {
        /// Chains in existence at this inputs commit are the walk's.
        through: u64,
        after: Option<OrderKey>,
        /// The last page has been read.
        read: bool,
        stage: polylogue_store::activity::StageHandle,
    },
    Done,
}

impl CatchUp {
    pub(crate) fn new(
        writer: WriterSender,
        read_memory: u64,
        chunk: u64,
        wake: crossbeam_channel::Sender<()>,
    ) -> Result<Self, EngineError> {
        writer.wake_catch_up(wake.clone());
        let through = writer.archive().committed_position();
        Ok(Self {
            reads: Arc::new(writer.read_pool(1, read_memory)?),
            markers_through: None,
            writer,
            chunk,
            wake,
            ready: BTreeSet::new(),
            inputs: HashMap::new(),
            stopping: false,
            walk: Walk::Wanted(through),
            looked_through: 0,
            retries: Retries::default(),
            results: crossbeam_channel::unbounded(),
        })
    }

    /// This catch-up's index serves now: `writer` is the serving handle of
    /// the same index.
    pub(crate) fn serve(&mut self, writer: WriterSender) {
        self.writer = writer;
    }

    /// Walks every input again: chain states were changed outside the
    /// loop (`dev reparse`, a test's fixture).
    pub(crate) fn walk_again(&mut self) {
        self.walk = Walk::Wanted(self.writer.archive().committed_position());
    }

    /// Judges the chains of `inputs` at the next step, whatever the
    /// archive committed: an import waits to know whether they are pending.
    pub(crate) fn judge(&mut self, inputs: impl IntoIterator<Item = String>) {
        for input in inputs {
            self.read_later(input, false);
        }
    }

    /// Judges the chains of `input` at a later step, as the walk's when
    /// `walked` and nothing else asked for it.
    fn read_later(&mut self, input: String, walked: bool) {
        let work = self.inputs.entry(input).or_default();
        let mut walked = walked && work.after.unwrap_or(true);
        if let Some(front) = work.plan.front() {
            walked &= front.walked;
            self.ready.remove(&place(front));
        }
        work.after = Some(walked);
        work.plan.clear();
    }

    /// Reads now the chains that wait to be tried again.
    #[cfg(any(test, feature = "fixture"))]
    pub(crate) fn retry_now(&mut self) {
        for (input, ..) in self.retries.due(Instant::now() + RETRY_AFTER) {
            self.read_later(input, false);
        }
    }

    /// When catch-up next has something to look at with no event.
    pub(crate) fn wakes_at(&self) -> Option<Instant> {
        self.retries.next()
    }

    /// Whether no chain is read as pending or being parsed, and every
    /// archive commit has been looked at. The walk may still have pages to
    /// read ([`Self::walked`]).
    pub(crate) fn quiet(&self) -> bool {
        self.inputs.is_empty()
            && (matches!(self.walk, Walk::Wanted(_))
                || self.looked_through >= self.writer.archive().committed_position().inputs)
    }

    /// Whether the walk has reached the oldest input.
    pub(crate) fn walked(&self) -> bool {
        matches!(self.walk, Walk::Done)
    }

    /// Whether the index holds every chain the archive committed through
    /// `inputs` that can be parsed now. A chain whose parse failed for a
    /// cause other than its bytes stays pending and is tried again; it
    /// does not keep the index from being used.
    pub(crate) fn caught_up(&self, inputs: u64) -> bool {
        self.walked() && self.quiet() && self.looked_through >= inputs
    }

    /// The archive frontier accepted for discovery. Read the actual chain
    /// states to establish visibility of any particular import.
    #[cfg(any(test, feature = "fixture"))]
    pub(crate) fn looked_through(&self) -> u64 {
        self.looked_through
    }

    /// Commits what the writer has taken, so a read sees it.
    pub(crate) fn commit(&mut self, report: &mut Report) -> Result<(), EngineError> {
        let _doing: polylogue_store::activity::ActivityGuard =
            polylogue_store::activity::doing("waiting for the writer");
        let written = self.writer.flush_rows()?;
        report.record_writes(written);
        self.take_results(self.stopping, report)?;
        Ok(())
    }

    /// Takes the parses that ended, reads what is pending and hands it to
    /// free workers. Publication is observed without waiting on a writer.
    /// With `hold_walk`, chains the walk found wait and the walk reads no
    /// further: a new index is being built that will hold their parses, so
    /// parsing them into this one would be work thrown away.
    pub(crate) fn step(
        &mut self,
        pool: &Pool,
        hold_walk: bool,
        stopping: bool,
        report: &mut Report,
        phases: &mut Phases,
    ) -> Result<(), EngineError> {
        self.stopping = stopping;
        let finished = self.take_results(stopping, report)?;
        if stopping {
            return Ok(());
        }
        for (input, ..) in self.retries.due(Instant::now()) {
            self.read_later(input, false);
        }
        self.begin_walk()?;
        self.read_committed()?;
        self.read_set_aside()?;
        if !hold_walk {
            self.read_walk(pool.workers(), phases)?;
        }
        self.dispatch(pool, hold_walk)?;
        if finished && self.ready.is_empty() {
            self.finish_batch();
        }
        if matches!(self.walk, Walk::Reading { read: true, .. }) && self.quiet() {
            self.walk = Walk::Done;
            // Every input walked with nothing pending: an index filling
            // from empty has finished its first fill.
            self.writer.index_filled();
        }
        Ok(())
    }

    /// A worker queue can drain between pages. Check this index's
    /// leases after dispatch: even a parse waiting for room can send
    /// another part. A yielded parser, however, needs the writer to
    /// publish its checkpoint before it can resume.
    fn finish_batch(&self) {
        let mut resumes = false;
        for work in self.inputs.values() {
            match &work.lease {
                Lease::Idle | Lease::Parsing => return,
                Lease::Publishing(parsed) => resumes |= matches!(parsed.end, End::Yielded),
            }
        }
        self.writer.parses_drained(resumes);
    }

    /// Starts the walk once the index has taken in the commits through its
    /// cutoff: the order it walks in is the index's.
    fn begin_walk(&mut self) -> Result<(), EngineError> {
        let Walk::Wanted(through) = self.walk else {
            return Ok(());
        };
        if !self.writer.followed_position().index_covers(&through) {
            return Ok(());
        }
        let through = through.inputs;
        self.looked_through = self.looked_through.max(through);
        self.walk = Walk::Reading {
            through,
            after: None,
            read: false,
            stage: polylogue_store::activity::StageHandle::start(
                polylogue_model::missing::stages::PARSING,
            )
            .unit(polylogue_store::activity::Unit::Files)
            .newest_first(),
        };
        Ok(())
    }

    /// The archive commit the index has taken in: its inputs are in the
    /// index's order of activity.
    fn taken_in(&self) -> u64 {
        self.writer.followed_position().inputs
    }

    /// The inputs the archive committed since the last look, once the
    /// index has taken those commits in.
    fn read_committed(&mut self) -> Result<(), EngineError> {
        if matches!(self.walk, Walk::Wanted(_)) {
            return Ok(());
        }
        let committed = self.taken_in();
        if committed <= self.looked_through {
            return Ok(());
        }
        let inputs = self
            .reads
            .reader()?
            .captured_inputs_between(self.looked_through, committed)?;
        self.judge(inputs);
        self.looked_through = committed;
        Ok(())
    }

    /// Refresh only invalidated plans. An input in flight keeps its
    /// request, including its priority, until the outcome is known.
    fn read_set_aside(&mut self) -> Result<(), EngineError> {
        let requested: Vec<_> = self
            .inputs
            .iter()
            .filter(|(_, work)| matches!(work.lease, Lease::Idle) && work.after.is_some())
            .map(|(input, _)| input.clone())
            .collect();
        for ids in requested.chunks(128) {
            let reader = self.reads.reader()?;
            let keys: Vec<_> = ids.iter().map(String::as_str).collect();
            let pending = reader.pending_chains_for(&keys, parser_versions(), i64::MAX as u64)?;
            let mut plans = HashMap::<String, VecDeque<Pending>>::new();
            let now = Instant::now();
            let mut due = HashSet::new();
            for chain in pending {
                let key = (chain.input.clone(), chain.chain, chain.sidecar.clone());
                let waiting = self.retries.waits(&key, now);
                due.insert(key);
                let walked = self.inputs[&chain.input].after.expect("requested");
                if !waiting && let Some(mut chain) = Pending::of(chain, walked, self.chunk) {
                    chain.plan(&reader)?;
                    plans
                        .entry(chain.input.id.clone())
                        .or_default()
                        .push_back(chain);
                }
            }
            drop(reader);
            let cleared: Vec<_> = self
                .retries
                .keys()
                .filter(|key| ids.contains(&key.0) && !due.contains(*key))
                .cloned()
                .collect();
            for key in cleared {
                self.retries.ended(&key);
            }
            for input in ids {
                let work = self.inputs.get_mut(input).expect("requested");
                work.after = None;
                work.plan = plans.remove(input).unwrap_or_default();
                self.release(input);
            }
        }
        Ok(())
    }

    fn release(&mut self, input: &str) {
        let work = self.inputs.get_mut(input).expect("leased input");
        work.lease = Lease::Idle;
        if work.after.is_none() {
            if let Some(next) = work.plan.front() {
                self.ready.insert(place(next));
            } else {
                self.inputs.remove(input);
            }
        }
    }

    /// Reads the walk's next page when the workers could take more. A walk
    /// that finds little pending is as long as the archive is large, so
    /// each page is a step of its own and capture goes on in between.
    fn read_walk(&mut self, workers: usize, phases: &mut Phases) -> Result<(), EngineError> {
        let page = (workers * PAGE_INPUTS_PER_WORKER).max(PAGE_INPUTS_PER_WORKER);
        if self.ready.len() < page {
            let Walk::Reading {
                through,
                after,
                read,
                stage,
            } = &mut self.walk
            else {
                return Ok(());
            };
            if *read {
                return Ok(());
            }
            polylogue_store::activity::progressed();
            phases.enter("parsing stored files");
            polylogue_store::fault::check("catch_up.walk_page", "")?;
            let reader = self.reads.reader()?;
            let page = reader.pending_chains(parser_versions(), after.as_ref(), *through, page)?;
            if let Some(reached) = page
                .chains
                .last()
                .and_then(|chain| chain.observed_at)
                .and_then(polylogue_model::Timestamp::from_unix_ms)
            {
                stage.reached(reached);
            }
            let mut plans = HashMap::<String, VecDeque<Pending>>::new();
            let now = Instant::now();
            for chain in page.chains {
                if let Some(work) = self.inputs.get_mut(&chain.input) {
                    // A live plan covers the entire history. A new walk
                    // racing a lease must reconsider it once it publishes.
                    if !matches!(work.lease, Lease::Idle) {
                        work.after.get_or_insert(true);
                    }
                    continue;
                }
                if !self.retries.waits(
                    &(chain.input.clone(), chain.chain, chain.sidecar.clone()),
                    now,
                ) && let Some(mut chain) = Pending::of(chain, true, self.chunk)
                {
                    chain.plan(&reader)?;
                    plans
                        .entry(chain.input.id.clone())
                        .or_default()
                        .push_back(chain);
                }
            }
            for (input, plan) in plans {
                stage.add(plan.len() as u64);
                self.ready.insert(place(&plan[0]));
                self.inputs.insert(
                    input,
                    InputWork {
                        plan,
                        ..Default::default()
                    },
                );
            }
            *read = page.next.is_none();
            *after = page.next;
            if !*read {
                // One pending wake covers every page. A closed loop needs none.
                self.wake.try_send(()).ok();
            }
        }
        Ok(())
    }

    fn dispatch(&mut self, pool: &Pool, hold_walk: bool) -> Result<(), EngineError> {
        let mut cursor = None;
        loop {
            use std::ops::Bound::{Excluded, Unbounded};
            let next = match &cursor {
                None => self.ready.first(),
                Some(previous) => self
                    .ready
                    .range::<Place, _>((Excluded(previous), Unbounded))
                    .next(),
            };
            let Some(key) = next.cloned() else { break };
            let input = &key.input.0;
            let work = self.inputs.get_mut(input).expect("ready input");
            let chain = work.plan.front_mut().expect("ready chain");
            if hold_walk && chain.walked {
                break;
            }
            if !pool.has_room(chain.kind(), chain.rank())? {
                cursor = Some(key);
                continue;
            }
            // Leave the ready key intact on a read error.
            let current = chain.go_on_from(&self.reads)?;
            self.ready.remove(&key);
            if !current {
                work.after = Some(chain.walked);
                work.plan.clear();
                // One pending wake covers every chain. A closed loop needs none.
                self.wake.try_send(()).ok();
                continue;
            }
            let chain = work.plan.pop_front().expect("ready chain");
            work.lease = Lease::Parsing;
            pool.submit(chain.task(self.writer.clone(), self.results.0.clone()));
        }
        Ok(())
    }

    /// Whether any parse returned on this turn.
    fn take_results(&mut self, stopping: bool, report: &mut Report) -> Result<bool, EngineError> {
        let mut finished = false;
        while let Ok(outcome) = self.results.1.try_recv() {
            finished = true;
            match outcome {
                Outcome::Parsed(parsed) => {
                    report.bytes_read += parsed.bytes_read;
                    let work = self
                        .inputs
                        .get_mut(&parsed.chain.input.id)
                        .expect("leased input");
                    work.lease = Lease::Publishing(parsed);
                }
                Outcome::Lost {
                    input,
                    chain,
                    sidecar,
                    subject,
                    panic,
                } => {
                    let failure =
                        Failure::bug(subject, format!("ending its parse panicked: {panic}"));
                    report.errors.push(failure.clone());
                    self.retries.failed(
                        (input.clone(), chain, sidecar),
                        failure,
                        Some(Instant::now() + RETRY_AFTER),
                    );
                    self.release(&input);
                }
            }
        }
        let mut resolved = Vec::new();
        for (input, work) in &mut self.inputs {
            if let Lease::Publishing(parsed) = &mut work.lease
                && parsed.advance(false)
                && parsed
                    .chain
                    .receipt()
                    .is_none_or(|receipt| receipt.outcome().is_some())
            {
                resolved.push(input.clone());
            }
        }
        for input in resolved {
            let work = self.inputs.get_mut(&input).expect("publishing input");
            let Lease::Publishing(done) = std::mem::take(&mut work.lease) else {
                unreachable!("selected a resolved lease");
            };
            match done.chain.receipt().and_then(|receipt| receipt.outcome()) {
                None | Some(PublicationOutcome::Visible) => {
                    self.ended(&input, *done, stopping, report)
                }
                // Rolled back with a unit the writer refused: nothing of
                // this chain failed, so it is read again at once.
                Some(PublicationOutcome::RolledBack(failure))
                    if failure.code == polylogue_model::Code::Stale =>
                {
                    if !stopping {
                        self.read_later(input.clone(), done.chain.walked);
                    }
                    self.release(&input);
                }
                Some(PublicationOutcome::RolledBack(failure)) => {
                    if !stopping {
                        self.retries.failed(
                            (input.clone(), done.chain.chain, done.chain.sidecar.clone()),
                            failure.clone().doing(&done.chain.subject()),
                            Some(Instant::now() + RETRY_AFTER),
                        );
                    }
                    self.release(&input);
                }
                Some(PublicationOutcome::Unknown) => {
                    self.read_later(input, done.chain.walked);
                    return Err(polylogue_store::StoreError::WriterGone.into());
                }
            }
        }
        Ok(finished)
    }

    fn ended(&mut self, input: &str, done: Parsed, stopping: bool, report: &mut Report) {
        report.messages_written += done.messages;
        let failing = (
            input.to_owned(),
            done.chain.chain,
            done.chain.sidecar.clone(),
        );
        match done.end {
            End::Done => self.retries.ended(&failing),
            End::Stopped | End::Refused | End::Yielded => {
                if !stopping {
                    self.read_later(input.to_owned(), done.chain.walked);
                }
            }
            End::Content { failure, recorded } => {
                let failure = Failure::new(done.chain.subject(), &failure);
                report.errors.push(failure.clone());
                if recorded {
                    self.retries.ended(&failing);
                } else {
                    self.retries
                        .failed(failing, failure, Some(Instant::now() + RETRY_AFTER));
                }
            }
            End::Failed(error) => {
                let failure = Failure::new(done.chain.subject(), &error);
                report.errors.push(failure.clone());
                self.retries
                    .failed(failing, failure, Some(Instant::now() + RETRY_AFTER));
            }
        }
        self.release(input);
    }
}

#[cfg(test)]
mod tests;
