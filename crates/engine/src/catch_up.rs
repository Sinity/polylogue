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
//! Chains read as pending wait in one order, newest activity first, and
//! one chain of an input is parsed at a time. Catch-up holds only what
//! schedules that, all of it rebuildable: the chains read and not yet
//! handed to a worker, the inputs with a parse in flight or not yet
//! committed, where the walk stands, and the chains that failed for a
//! cause other than their bytes, with when they are tried again.

use crate::parse::{End, Outcome, Parsed, Pending};
use crate::pool::Pool;
use crate::retry::Retries;
use crate::run::Phases;
use crate::{EngineError, Report, parser_versions};
use polylogue_model::Failure;
use polylogue_store::read::OrderKey;
use polylogue_store::{ReadPool, WriterSender};
use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

/// Inputs one page of the walk reads, per worker: the walk reads ahead of
/// the workers by about this much.
const PAGE_INPUTS_PER_WORKER: usize = 4;
/// How long a chain whose parse failed for a cause other than its bytes
/// waits before it is read again.
use crate::retry::RETRY_AFTER;

/// Where a pending chain stands among the others: one the archive
/// committed while catch-up ran before any the walk found (somebody may
/// wait for it); then its input's activity, newest first and an unknown
/// time last, then its input, then the input's latest chain before its
/// older ones.
type Place = (
    bool,
    Reverse<Option<i64>>,
    Reverse<String>,
    bool,
    Reverse<i64>,
);

fn place(chain: &Pending) -> Place {
    (
        chain.walked,
        Reverse(chain.active_at),
        Reverse(chain.input.id.clone()),
        !chain.current,
        Reverse(chain.chain),
    )
}

pub(crate) struct CatchUp {
    pub(crate) writer: WriterSender,
    pub(crate) reads: Arc<ReadPool>,
    blobs: Arc<polylogue_store::blobs::Blobs>,
    chunk: u64,
    /// Chains read as pending and not yet handed to a worker.
    ready: BTreeMap<Place, Pending>,
    /// Inputs a parse is in flight for.
    in_flight: HashSet<String>,
    /// Inputs the archive committed again while their parse was in flight:
    /// their chains are judged when it ends, from the state it leaves. True
    /// for one that only the walk found, whose chains stay the walk's.
    read_after: HashMap<String, bool>,
    /// Inputs whose last parse the writer has taken and may not have
    /// committed: their chains are judged after a commit.
    uncommitted: HashSet<String>,
    walk: Walk,
    /// The inputs commit number whose inputs have all been looked at.
    looked_through: u64,
    /// Import membership changed since the last asset refresh.
    pub(crate) import_assets_pending: bool,
    /// Chains whose parse failed for a cause other than their bytes.
    pub(crate) retries: Retries<(String, i64)>,
    results: (
        crossbeam_channel::Sender<Outcome>,
        crossbeam_channel::Receiver<Outcome>,
    ),
}

enum Walk {
    /// Not begun, or asked for again.
    Wanted,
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
        blobs: Arc<polylogue_store::blobs::Blobs>,
        read_memory: u64,
        chunk: u64,
    ) -> Result<Self, EngineError> {
        Ok(Self {
            reads: Arc::new(writer.read_pool(1, read_memory)?),
            writer,
            blobs,
            chunk,
            ready: BTreeMap::new(),
            in_flight: HashSet::new(),
            read_after: HashMap::new(),
            uncommitted: HashSet::new(),
            walk: Walk::Wanted,
            looked_through: 0,
            import_assets_pending: false,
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
        self.walk = Walk::Wanted;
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
        self.read_after
            .entry(input)
            .and_modify(|later| *later &= walked)
            .or_insert(walked);
    }

    /// Reads now the chains that wait to be tried again.
    pub(crate) fn retry_now(&mut self) {
        for (input, _) in self.retries.due(Instant::now() + RETRY_AFTER) {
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
        self.ready.is_empty()
            && self.in_flight.is_empty()
            && self.read_after.is_empty()
            && (matches!(self.walk, Walk::Wanted)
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

    /// Whether a chain of one of `inputs`, committed through `position`,
    /// may still be pending: not looked at yet, read as pending or being
    /// parsed.
    pub(crate) fn behind(&self, inputs: &HashSet<String>, position: u64) -> bool {
        matches!(self.walk, Walk::Wanted)
            || self.looked_through < position
            || inputs
                .iter()
                .any(|input| self.in_flight.contains(input) || self.read_after.contains_key(input))
            || self
                .ready
                .values()
                .any(|chain| inputs.contains(&chain.input.id))
    }

    /// Commits what the writer has taken, so a read sees it.
    pub(crate) fn commit(&mut self, report: &mut Report) -> Result<(), EngineError> {
        let _doing = polylogue_store::activity::doing("waiting for the writer");
        let written = self.writer.flush_rows()?;
        self.uncommitted.clear();
        report.record_writes(written);
        Ok(())
    }

    /// Takes the parses that ended, reads what is pending and hands it to
    /// free workers. Never waits for a worker; a read of the index's state
    /// waits for the writer only when that state may not be committed.
    /// With `hold_walk`, chains the walk found wait and the walk reads no
    /// further: a new index is being built that will hold their parses, so
    /// parsing them into this one would be work thrown away. `went_idle`
    /// when the pool has just become idle.
    pub(crate) fn step(
        &mut self,
        pool: &Pool,
        hold_walk: bool,
        stopping: bool,
        went_idle: bool,
        report: &mut Report,
        phases: &mut Phases,
    ) -> Result<(), EngineError> {
        while let Ok(outcome) = self.results.1.try_recv() {
            match outcome {
                Outcome::Parsed(parsed) => self.ended(*parsed, stopping, report),
                Outcome::Lost {
                    input,
                    chain,
                    subject,
                    panic,
                } => {
                    // Nothing is known of what the parse did: the chain is
                    // judged again, and what failed is shown meanwhile.
                    self.in_flight.remove(&input);
                    self.uncommitted.insert(input.clone());
                    let failure =
                        Failure::bug(subject, format!("ending its parse panicked: {panic}"));
                    report.errors.push(failure.clone());
                    self.retries.failed(
                        (input, chain),
                        failure,
                        Some(Instant::now() + RETRY_AFTER),
                    );
                }
            }
        }
        for (input, _) in self.retries.due(Instant::now()) {
            self.read_later(input, false);
        }
        self.begin_walk(report)?;
        if self.import_assets_pending && !matches!(self.walk, Walk::Wanted) {
            self.refresh_import_assets(report)?;
        }
        self.read_set_aside(report)?;
        self.read_committed(report)?;
        if !hold_walk {
            self.read_walk(pool.workers(), report, phases)?;
        }
        // Nothing more is coming to the writer: its open batch commits now
        // rather than after its idle wait. A task waiting for room is not
        // such a case: the writer makes room by taking in what it holds,
        // which needs no commit, and ending its batch there would compose
        // the sessions it names again at every part.
        if went_idle {
            self.writer.nothing_coming();
        }
        // At a stop nothing is handed to the workers: a chain taken out
        // of the ready ones would be in nobody's hands.
        if !stopping {
            self.dispatch(pool, hold_walk)?;
        }
        if matches!(self.walk, Walk::Reading { read: true, .. }) && self.quiet() {
            self.walk = Walk::Done;
            // Every input walked with nothing pending: an index filling
            // from empty has finished its first fill.
            self.writer.index_filled();
        }
        Ok(())
    }

    /// Starts the walk once the index has taken in the archive's commits:
    /// the order it walks in is the index's.
    fn begin_walk(&mut self, report: &mut Report) -> Result<(), EngineError> {
        if !matches!(self.walk, Walk::Wanted) {
            return Ok(());
        }
        let committed = self.writer.archive().committed_position();
        if !self.writer.followed_position().index_covers(&committed) {
            return Ok(());
        }
        // Export associations come from stored observations and sidecars:
        // the index has them before it parses a message that names one.
        self.refresh_import_assets(report)?;
        let reader = self.reads.reader()?;
        let through = reader.projected_archive_position()?.inputs;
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

    fn refresh_import_assets(&mut self, report: &mut Report) -> Result<(), EngineError> {
        crate::import::assets::refresh(&self.reads, &self.writer, &self.blobs, &mut report.errors)?;
        self.import_assets_pending = false;
        Ok(())
    }

    /// The archive commit the index has taken in: its inputs are in the
    /// index's order of activity.
    fn taken_in(&self) -> u64 {
        self.writer.followed_position().inputs
    }

    /// The inputs the archive committed since the last look, once the
    /// index has taken those commits in.
    fn read_committed(&mut self, report: &mut Report) -> Result<(), EngineError> {
        if matches!(self.walk, Walk::Wanted) {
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
        self.looked_through = committed;
        self.read_inputs(inputs, false, report)
    }

    /// The inputs set aside while a parse of theirs was in flight, once it
    /// is not, and those whose retry is due.
    fn read_set_aside(&mut self, report: &mut Report) -> Result<(), EngineError> {
        if self.read_after.is_empty() {
            return Ok(());
        }
        let (inputs, later): (Vec<_>, Vec<_>) = std::mem::take(&mut self.read_after)
            .into_iter()
            .partition(|(input, _)| !self.in_flight.contains(input));
        self.read_after.extend(later);
        let (walked, committed): (Vec<_>, Vec<_>) =
            inputs.into_iter().partition(|(_, walked)| *walked);
        self.read_inputs(
            committed.into_iter().map(|(input, _)| input).collect(),
            false,
            report,
        )?;
        self.read_inputs(
            walked.into_iter().map(|(input, _)| input).collect(),
            true,
            report,
        )
    }

    /// Judges the chains of `inputs` from one read. An input a parse is in
    /// flight for is read when that parse has ended, and one whose last
    /// parse may not be committed after a commit: a chain is never read as
    /// pending from a state that is about to change.
    fn read_inputs(
        &mut self,
        mut inputs: Vec<String>,
        walked: bool,
        report: &mut Report,
    ) -> Result<(), EngineError> {
        inputs.retain(|input| {
            let in_flight = self.in_flight.contains(input);
            if in_flight {
                self.read_after
                    .entry(input.clone())
                    .and_modify(|later| *later &= walked)
                    .or_insert(walked);
            }
            !in_flight
        });
        if inputs.is_empty() {
            return Ok(());
        }
        if inputs.iter().any(|input| self.uncommitted.contains(input)) {
            self.commit(report)?;
        }
        let ids: Vec<&str> = inputs.iter().map(String::as_str).collect();
        let reader = self.reads.reader()?;
        let mut pending = Vec::new();
        for ids in ids.chunks(128) {
            pending.extend(reader.pending_chains_for(ids, parser_versions(), u64::MAX >> 1)?);
        }
        drop(reader);
        let read: HashSet<&str> = inputs.iter().map(String::as_str).collect();
        // A chain read again replaces what was read of it before, and one
        // no longer pending is no longer failing.
        self.ready
            .retain(|_, chain| !read.contains(chain.input.id.as_str()));
        let failing: Vec<_> = self
            .retries
            .keys()
            .filter(|(input, chain)| {
                read.contains(input.as_str())
                    && !pending
                        .iter()
                        .any(|pending| pending.input == *input && pending.chain == *chain)
            })
            .cloned()
            .collect();
        for chain in failing {
            self.retries.ended(&chain);
        }
        let now = Instant::now();
        for chain in pending {
            // A chain that failed waits for its time, whatever names it.
            if self.retries.waits(&(chain.input.clone(), chain.chain), now) {
                continue;
            }
            if let Some(chain) = Pending::of(chain, walked, self.chunk) {
                self.ready.insert(place(&chain), chain);
            }
        }
        Ok(())
    }

    /// Reads the walk's next pages while the workers could take more.
    fn read_walk(
        &mut self,
        workers: usize,
        report: &mut Report,
        phases: &mut Phases,
    ) -> Result<(), EngineError> {
        let page = (workers * PAGE_INPUTS_PER_WORKER).max(PAGE_INPUTS_PER_WORKER);
        while self.ready.len() < page {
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
            let reader = self.reads.reader()?;
            let page = reader.pending_chains(parser_versions(), after.as_ref(), *through, page)?;
            *read = page.next.is_none();
            *after = page.next;
            if let Some(reached) = page
                .chains
                .last()
                .and_then(|chain| chain.observed_at)
                .and_then(polylogue_model::Timestamp::from_unix_ms)
            {
                stage.reached(reached);
            }
            let chains = page.chains;
            drop(reader);
            let mut again = HashSet::new();
            for chain in chains {
                if self.in_flight.contains(&chain.input) || self.uncommitted.contains(&chain.input)
                {
                    // Its state is about to change: it is read again.
                    again.insert(chain.input);
                } else if let Some(chain) = Pending::of(chain, true, self.chunk) {
                    // A chain the archive committed meanwhile keeps its
                    // place before the walk's.
                    let known = self.ready.values().any(|ready| {
                        ready.input.id == chain.input.id && ready.chain == chain.chain
                    });
                    if !known {
                        stage.add(1);
                        self.ready.insert(place(&chain), chain);
                    }
                }
            }
            self.read_inputs(again.into_iter().collect(), true, report)?;
        }
        Ok(())
    }

    /// Hands pending chains to the pool in their order, one chain of an
    /// input at a time, while a worker will reach them soon.
    fn dispatch(&mut self, pool: &Pool, hold_walk: bool) -> Result<(), EngineError> {
        let free: Vec<Place> = self
            .ready
            .iter()
            .filter(|(_, chain)| !(hold_walk && chain.walked))
            .filter(|(_, chain)| !self.in_flight.contains(&chain.input.id))
            .map(|(place, _)| place.clone())
            .collect();
        for place in free {
            let chain = &self.ready[&place];
            if self.in_flight.contains(&chain.input.id) {
                continue;
            }
            if !pool.has_room(chain.kind(), chain.rank())? {
                // A chain of another kind may still be queued.
                continue;
            }
            let mut chain = self.ready.remove(&place).expect("a ready chain");
            let input = chain.input.id.clone();
            if !chain.go_on_from(&self.reads)? {
                // The chain's state is not the one it was read as pending
                // from: it is judged again.
                self.read_later(input, chain.walked);
                continue;
            }
            // Dropped only at a stop, where the chain stays pending by its
            // state for the next start.
            pool.submit(chain.task(self.writer.clone(), self.results.0.clone()));
            self.in_flight.insert(input);
        }
        Ok(())
    }

    /// A parse ended.
    fn ended(&mut self, parsed: Parsed, stopping: bool, report: &mut Report) {
        let Parsed {
            chain,
            end,
            bytes_read,
            messages,
            ..
        } = parsed;
        let input = chain.input.id.clone();
        self.in_flight.remove(&input);
        report.bytes_read += bytes_read;
        report.messages_written += messages;
        let failing = (input.clone(), chain.chain);
        // An append the walk handed over may still be in an open batch.
        // A replacement answers only after its own transaction commits.
        if chain.walked && !chain.reparse {
            self.uncommitted.insert(input.clone());
        }
        match end {
            End::Done => self.retries.ended(&failing),
            End::Stopped | End::Refused => {
                self.uncommitted.insert(input.clone());
                if !stopping {
                    // A chain the walk found stays the walk's: its parts
                    // go on into the writer's open batch.
                    self.read_later(input, chain.walked);
                }
            }
            End::Content { failure, recorded } => {
                let failure = Failure::new(chain.subject(), &failure);
                report.errors.push(failure.clone());
                if recorded {
                    self.retries.ended(&failing);
                } else {
                    // The failure could not be made the chain's state (the
                    // write of it failed, or a re-parse was refused): the
                    // parse the chain has stands, and the chain is tried
                    // again, since what kept it from being recorded may
                    // pass.
                    self.retries
                        .failed(failing, failure, Some(Instant::now() + RETRY_AFTER));
                }
            }
            End::Failed(error) => {
                let failure = Failure::new(chain.subject(), &error);
                report.errors.push(failure.clone());
                self.retries
                    .failed(failing, failure, Some(Instant::now() + RETRY_AFTER));
            }
        }
    }

    /// Queues a chain a test read as pending itself.
    #[cfg(test)]
    pub(crate) fn queue(&mut self, chain: Pending) {
        self.ready.insert(place(&chain), chain);
    }
}
