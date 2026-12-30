//! Catch-up: brings one index to its archive. What is pending is the
//! difference between the archive's chains and this index's chain states,
//! read by the store's pending-chain query and judged by
//! [`polylogue_model::chain::parse_need`]; nothing here records it, and a
//! restart reads the difference again.
//!
//! Inputs with pending chains are found three ways: those a reader waits
//! for ([`crate::want`]), those the archive committed after the commit number
//! catch-up has looked through, and one list at the start of those that lag,
//! newest activity first. Capture tells catch-up nothing but that the archive
//! committed; a file that grew, a first start, a new
//! parser version and an index being rebuilt differ only in what the
//! comparison finds.
//!
//! Pending chains wait in worker rank order ([`Found`]): what a reader waits
//! for, then new commits, then the list. The pool gives the task that waited
//! longest its share, and the list gives the inputs at its end theirs, so no
//! input waits for all others. Only one chain of an input is parsed at a
//! time. Catch-up holds only what
//! schedules that, all of it rebuildable: the chains read and not yet
//! handed to a worker, the inputs with a parse in flight or not yet
//! committed, what is left of the list, and the chains that failed for a
//! cause other than their bytes, with when they are tried again.

use crate::parse::{End, Outcome, Parsed, Pending};
use crate::pool::{Found, Pool, Rank, Turn};
use crate::retry::Retries;
use crate::run::Phases;
use crate::want::Want;
use crate::{EngineError, Report, parser_versions};
use polylogue_model::Failure;
use polylogue_store::archive::writer::Position;
use polylogue_store::writer::PublicationOutcome;
use polylogue_store::{ReadPool, WriterSender};
use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::{Arc, Weak};
use std::time::Instant;

fn wait_reason(found: Found) -> &'static str {
    match found {
        Found::Wanted(_) => "reader",
        Found::Committed(_) => "new",
        Found::Listed(_) => "backlog",
    }
}

/// Listed inputs whose chains are read ahead of the workers, per worker.
const READ_AHEAD_PER_WORKER: usize = 4;
/// Of this many listed inputs taken, one is the last of the list and not the
/// next: those without a known time, else the oldest.
const LAST_ONE_IN: u64 = 5;
/// How long a chain whose parse failed for a cause other than its bytes
/// waits before it is read again.
use crate::retry::RETRY_AFTER;

/// Committed inputs are ranked by their activity once it is read.
const COMMITTED: Found = Found::Committed(Reverse(None));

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
/// An archive change during a parse supersedes the plan once publication ends.
#[derive(Default)]
struct InputWork {
    plan: VecDeque<Pending>,
    state: InputState,
    /// Why a new plan was requested; the most urgent of the reasons.
    after: Option<Found>,
    /// Since when what is not handed to a worker waits.
    since: Option<Instant>,
    /// The same of the chain a worker or the writer has.
    parsing: Option<(Instant, Found)>,
}

impl InputWork {
    fn requested(&self) -> Option<Found> {
        self.after
            .or_else(|| self.plan.front().map(|chain| chain.found))
    }
}

#[derive(Default)]
enum InputState {
    #[default]
    Idle,
    /// The pool has it, under this subject.
    Parsing(String),
    /// The final commit may arrive before or after the worker's reply.
    /// Wait for the writer’s reply and any outer publication outcome.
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
    /// The bytes of listed chains this index still parses while another
    /// is built that will hold them; `None` for all of them.
    listed_left: Option<u64>,
    /// Listed inputs were held back on the last step.
    holding: bool,
    /// Listed inputs taken so far.
    turns: u64,
    /// What readers wait for, in the order they asked.
    wants: Vec<Wanted>,
    wanted: u64,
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

/// What readers of one session wait for.
struct Wanted {
    want: Weak<Want>,
    inputs: Vec<String>,
}

enum Walk {
    /// Waiting for the index to reach the archive position when the list was
    /// requested. Later captures take the commit path even if they reach the
    /// index before the list is read.
    Wanted(Position),
    /// The listed inputs whose chains are not read yet, newest activity first.
    Listed {
        left: VecDeque<String>,
        /// When the list was read.
        since: Instant,
        stage: polylogue_store::activity::StageHandle,
        /// The oldest activity of the inputs read so far.
        reached: Option<polylogue_model::Timestamp>,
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
            reads: Arc::new(writer.read_pool(crate::Config::LOOP_READERS as usize, read_memory)?),
            markers_through: None,
            writer,
            chunk,
            wake,
            ready: BTreeSet::new(),
            inputs: HashMap::new(),
            stopping: false,
            listed_left: None,
            holding: false,
            turns: 0,
            wants: Vec::new(),
            wanted: 0,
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

    /// Lists the lagging inputs again: chain states were changed outside the
    /// loop (`dev reparse`, a test's fixture).
    pub(crate) fn walk_again(&mut self) {
        self.walk = Walk::Wanted(self.writer.archive().committed_position());
    }

    /// Judges the chains of `inputs` at the next step, whatever the
    /// archive committed: an import waits to know whether they are pending.
    pub(crate) fn judge(&mut self, inputs: impl IntoIterator<Item = String>) {
        for input in inputs {
            self.read_later(input, COMMITTED);
        }
    }

    /// Readers wait for a session these `inputs` name: they are parsed
    /// before anything else while one still waits.
    pub(crate) fn want(&mut self, want: Weak<Want>, inputs: Vec<String>) {
        self.wanted += 1;
        for input in &inputs {
            self.read_later(input.clone(), Found::Wanted(self.wanted));
        }
        self.wants.push(Wanted { want, inputs });
        self.take_requested();
    }

    /// The request and the list can arrive in either order. Transfer an
    /// unplanned file to the reader once, preserving its earliest wait.
    /// Leaving it on the list would report a wait even after publication.
    fn take_requested(&mut self) {
        let Walk::Listed {
            left, since, stage, ..
        } = &mut self.walk
        else {
            return;
        };
        if self.wants.is_empty() {
            return;
        }
        let before = left.len();
        left.retain(|input| {
            let Some(work) = self.inputs.get_mut(input) else {
                return true;
            };
            if !matches!(work.after, Some(Found::Wanted(_))) {
                return true;
            }
            work.since = Some(work.since.map_or(*since, |at| at.min(*since)));
            false
        });
        if left.len() < before {
            stage.add((before - left.len()) as u64);
        }
    }

    /// Answers the readers whose inputs are parsed. Inputs nobody waits for
    /// any more go on as committed ones: a list held back must not hold one
    /// back that grew meanwhile.
    fn answer_wants(&mut self) {
        let mut left = Vec::new();
        for wanted in std::mem::take(&mut self.wants) {
            let Some(want) = wanted.want.upgrade() else {
                left.extend(wanted.inputs);
                continue;
            };
            if wanted
                .inputs
                .iter()
                .any(|input| self.inputs.contains_key(input))
            {
                self.wants.push(wanted);
            } else {
                want.answer();
            }
        }
        left.retain(|input| {
            !self
                .wants
                .iter()
                .any(|wanted| wanted.inputs.contains(input))
        });
        for input in left {
            let Some(work) = self.inputs.get_mut(&input) else {
                continue;
            };
            if !matches!(work.requested(), Some(Found::Wanted(_))) {
                continue;
            }
            if let Some(front) = work.plan.front() {
                self.ready.remove(&place(front));
            }
            work.after = Some(COMMITTED);
            work.plan.clear();
        }
    }

    /// Another index is built that will hold every listed input: this one
    /// parses `bytes` more of them. `None` once there is no other.
    pub(crate) fn share_list(&mut self, bytes: Option<u64>) {
        self.listed_left = bytes;
    }

    /// Judges the chains of `input` at a later step, for the most urgent of
    /// the reasons there are.
    fn read_later(&mut self, input: String, found: Found) {
        let since = match &self.walk {
            Walk::Listed { since, .. } if found.listed() => *since,
            _ => Instant::now(),
        };
        let work = self.inputs.entry(input).or_default();
        work.since.get_or_insert(since);
        let mut found = work.after.map_or(found, |after| after.min(found));
        if let Some(front) = work.plan.front() {
            found = found.min(front.found);
            self.ready.remove(&place(front));
        }
        work.after = Some(found);
        work.plan.clear();
    }

    /// A partial or rolled-back parse keeps its original wait start,
    /// even if another change arrived while the worker had it.
    fn parse_again(&mut self, input: String, found: Found) {
        let work = self.inputs.get_mut(&input).expect("active input");
        if let Some((since, _)) = work.parsing.take() {
            work.since = Some(work.since.map_or(since, |other| other.min(since)));
        }
        self.read_later(input, found);
    }

    /// Count from discovery until publication, including inputs still on
    /// the list and chains already handed to a worker or the writer.
    fn waits_longest(&self) -> Option<(Instant, &'static str)> {
        let listed = match &self.walk {
            Walk::Listed { left, since, .. } if !left.is_empty() => Some((*since, "backlog")),
            _ => None,
        };
        self.inputs
            .values()
            .flat_map(|work| [work.parsing, work.since.zip(work.requested())])
            .flatten()
            .min()
            .map(|(since, found)| (since, wait_reason(found)))
            .into_iter()
            .chain(listed)
            .min_by_key(|(since, _)| *since)
    }

    pub(crate) fn parse_wait(&self, now_ms: i64) -> Option<crate::ParseWait> {
        let (since, reason) = self.waits_longest()?;
        let ago = i64::try_from(since.elapsed().as_millis()).ok()?;
        Some(crate::ParseWait {
            reason: reason.into(),
            since: polylogue_model::Timestamp::from_unix_ms(now_ms.saturating_sub(ago))?,
        })
    }

    /// Reads now the chains that wait to be tried again.
    #[cfg(any(test, feature = "fixture"))]
    pub(crate) fn retry_now(&mut self) {
        for (input, ..) in self.retries.due(Instant::now() + RETRY_AFTER) {
            self.read_later(input, COMMITTED);
        }
    }

    /// When catch-up next has something to look at with no event.
    pub(crate) fn wakes_at(&self) -> Option<Instant> {
        self.retries.next()
    }

    /// Whether no chain is read as pending or being parsed, and every
    /// archive commit has been looked at. Listed inputs may still be left
    /// ([`Self::walked`]).
    pub(crate) fn quiet(&self) -> bool {
        self.inputs.is_empty()
            && (matches!(self.walk, Walk::Wanted(_))
                || self.looked_through >= self.writer.archive().committed_position().inputs)
    }

    /// Whether every input listed at the start is parsed.
    pub(crate) fn walked(&self) -> bool {
        matches!(self.walk, Walk::Done)
    }

    /// Whether the lagging inputs are listed and not all parsed.
    pub(crate) fn listed(&self) -> bool {
        matches!(self.walk, Walk::Listed { .. })
    }

    /// Whether the list waits for the index's table of stored chains to be
    /// filled again: that recompute comes before everything it lists.
    pub(crate) fn waits_for_tables(&self) -> bool {
        matches!(&self.walk, Walk::Wanted(through) if self.looked_through >= through.inputs)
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
    /// Once this index has had its share of the list ([`Self::share_list`]),
    /// the rest waits for the index being built, which parses all of it.
    pub(crate) fn step(
        &mut self,
        pool: &Pool,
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
            self.read_later(input, COMMITTED);
        }
        self.begin_walk()?;
        self.read_committed()?;
        if self.listed_left != Some(0) {
            self.read_listed(pool.workers(), phases);
        }
        self.read_set_aside()?;
        self.dispatch(pool)?;
        self.answer_wants();
        let hold_walk = self.listed_left == Some(0);
        if finished || hold_walk && !self.holding {
            self.finish_batch(hold_walk);
        }
        self.holding = hold_walk;
        if matches!(&self.walk, Walk::Listed { left, .. } if left.is_empty()) && self.quiet() {
            self.walk = Walk::Done;
            // Every listed input is parsed: an index filling from empty has
            // finished its first fill.
            self.writer.index_filled();
        }
        Ok(())
    }

    /// A worker queue can drain between pages. Check this index's
    /// inputs after dispatch: even a parse waiting for room can send
    /// another part. A yielded parser, however, needs the writer to
    /// publish its checkpoint before it can resume. Listed inputs that are
    /// held back bring the batch nothing more.
    fn finish_batch(&self, hold_walk: bool) {
        let ended = |work: &InputWork| match work.state {
            InputState::Publishing(_) => true,
            InputState::Parsing(_) => false,
            InputState::Idle => {
                hold_walk && work.plan.front().is_some_and(|chain| chain.found.listed())
            }
        };
        if self.inputs.values().all(ended) {
            self.writer.parses_drained();
        }
    }

    /// Lists the lagging inputs once the index has taken in the commits
    /// through the position the list was requested at: its table of stored
    /// chains and its order of activity are the index's.
    fn begin_walk(&mut self) -> Result<(), EngineError> {
        let Walk::Wanted(through) = self.walk else {
            return Ok(());
        };
        if !self.writer.followed_position().index_covers(&through) {
            return Ok(());
        }
        polylogue_store::fault::check("catch_up.list", "")?;
        let listed = self.reads.reader()?.pending_at_start(parser_versions())?;
        self.looked_through = self.looked_through.max(through.inputs);
        let Some(left) = listed else {
            return Ok(());
        };
        let stage = polylogue_store::activity::StageHandle::start(
            polylogue_model::missing::stages::PARSING,
        )
        .unit(polylogue_store::activity::Unit::Files)
        .newest_first();
        stage.total(left.len() as u64);
        self.walk = Walk::Listed {
            left: left.into(),
            since: Instant::now(),
            stage,
            reached: None,
        };
        self.take_requested();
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
        // The list covers the commits through the position it was requested at.
        if matches!(&self.walk, Walk::Wanted(through) if self.looked_through < through.inputs) {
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
            .filter(|(_, work)| matches!(work.state, InputState::Idle) && work.after.is_some())
            .map(|(input, _)| input.clone())
            .collect();
        for ids in requested.chunks(128) {
            let reader = self.reads.reader()?;
            let keys: Vec<_> = ids.iter().map(String::as_str).collect();
            let pending = reader.pending_chains_for(&keys, parser_versions())?;
            let mut plans = HashMap::<String, VecDeque<Pending>>::new();
            let now = Instant::now();
            let mut due = HashSet::new();
            for chain in pending {
                let key = (chain.input.clone(), chain.chain, chain.sidecar.clone());
                let waiting = self.retries.waits(&key, now);
                due.insert(key);
                let found = match self.inputs[&chain.input].after.expect("requested") {
                    Found::Committed(_) => Found::Committed(Reverse(chain.observed_at)),
                    found => found,
                };
                // An input taken early says nothing of those before it.
                if matches!(found, Found::Listed(turn) if !turn.early)
                    && let Walk::Listed {
                        stage,
                        reached: oldest,
                        ..
                    } = &mut self.walk
                    && let Some(reached) = chain
                        .observed_at
                        .and_then(polylogue_model::Timestamp::from_unix_ms)
                {
                    stage.reached(reached);
                    *oldest = Some(oldest.map_or(reached, |oldest| oldest.min(reached)));
                }
                if !waiting && let Some(mut chain) = Pending::of(chain, found, self.chunk) {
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
        let work = self.inputs.get_mut(input).expect("active input");
        work.state = InputState::Idle;
        work.parsing = None;
        if work.after.is_none() {
            if let Some(next) = work.plan.front() {
                self.ready.insert(place(next));
            } else {
                self.inputs.remove(input);
            }
        }
    }

    /// Has the next listed inputs planned when the workers could take more.
    /// Planning reads each input's whole history, so each step plans a few
    /// and capture goes on in between.
    fn read_listed(&mut self, workers: usize, phases: &mut Phases) {
        let ahead = workers.max(1) * READ_AHEAD_PER_WORKER;
        // Listed parses sort last. A flood of live inputs must not keep
        // the walk out of the pool's longest-waiting rotation.
        if self
            .ready
            .iter()
            .rev()
            .nth(ahead - 1)
            .is_some_and(|place| matches!(place.rank, Rank::Parse(Found::Listed(_))))
        {
            return;
        }
        let Walk::Listed { left, stage, .. } = &mut self.walk else {
            return;
        };
        let mut next = Vec::new();
        for turn in self.turns + 1..=self.turns + ahead as u64 {
            let early = turn % LAST_ONE_IN == 0;
            let input = if early {
                left.pop_back()
            } else {
                left.pop_front()
            };
            let Some(input) = input else { break };
            next.push((input, Found::Listed(Turn { at: turn, early })));
        }
        self.turns += next.len() as u64;
        if next.is_empty() {
            return;
        }
        phases.enter("parsing stored files");
        stage.add(next.len() as u64);
        for (input, found) in next {
            self.read_later(input, found);
        }
        // One pending wake covers every step. A closed loop needs none.
        self.wake.try_send(()).ok();
    }

    fn dispatch(&mut self, pool: &Pool) -> Result<(), EngineError> {
        // What a reader asked for may already wait in the pool as history.
        for work in self.inputs.values() {
            if let (InputState::Parsing(subject), Some(found @ Found::Wanted(_))) =
                (&work.state, work.after)
            {
                pool.raise(subject, Rank::Parse(found));
            }
        }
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
            let listed = chain.found.listed();
            if listed && let Some(left) = &mut self.listed_left {
                // The first that does not fit ends the share, so that the
                // work done twice stays within it.
                if chain.stored - chain.from > *left {
                    *left = 0;
                }
                if *left == 0 {
                    break;
                }
            }
            if !pool.has_room(chain.kind(), chain.rank())? {
                cursor = Some(key);
                continue;
            }
            // Leave the ready key intact on a read error.
            let current = chain.go_on_from(&self.reads)?;
            self.ready.remove(&key);
            if !current {
                work.after = Some(chain.found);
                work.plan.clear();
                // One pending wake covers every chain. A closed loop needs none.
                self.wake.try_send(()).ok();
                continue;
            }
            let chain = work.plan.pop_front().expect("ready chain");
            if listed && let Some(left) = &mut self.listed_left {
                *left = left.saturating_sub(chain.stored - chain.from);
            }
            work.parsing = work.since.map(|since| (since, chain.found));
            // Its siblings wait on; without any, only a new request waits.
            if work.plan.is_empty() {
                work.since = None;
            }
            work.state = InputState::Parsing(chain.subject().into_owned());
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
                        .expect("active input");
                    work.state = InputState::Publishing(parsed);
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
            if let InputState::Publishing(parsed) = &mut work.state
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
            let InputState::Publishing(done) = std::mem::take(&mut work.state) else {
                unreachable!("selected a finished publication");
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
                        self.parse_again(input.clone(), done.chain.found);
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
                    self.parse_again(input, done.chain.found);
                    return Err(polylogue_store::StoreError::WriterGone.into());
                }
            }
        }
        Ok(finished)
    }

    fn ended(&mut self, input: &str, done: Parsed, stopping: bool, report: &mut Report) {
        let failing = (
            input.to_owned(),
            done.chain.chain,
            done.chain.sidecar.clone(),
        );
        match done.end {
            End::Done => {
                if let Some((since, found)) = self.inputs[input].parsing
                    && let Ok(ms) = u64::try_from(since.elapsed().as_millis())
                {
                    report.record_parse_wait(ms, Some(wait_reason(found)));
                }
                self.retries.ended(&failing);
            }
            End::Stopped | End::Refused | End::Yielded => {
                if !stopping {
                    self.parse_again(input.to_owned(), done.chain.found);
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
