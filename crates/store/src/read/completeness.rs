//! What a reply is missing, read from the index snapshot of the read:
//! every chain's status as the model judges it, sessions pending their
//! details and texts pending search.
use super::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::sync::RwLock;

use super::pending_chains::ChainCount;

pub(crate) fn parsing_commit(conn: &Connection) -> Result<i64> {
    conn.scalar(
        "SELECT COALESCE((SELECT CAST(value AS INTEGER) FROM main.meta WHERE key='parsing_position'), 0)",
        [],
    )
}

#[derive(PartialEq, Eq)]
pub(super) struct ParsingPosition {
    pub(super) index_instance: String,
    pub(super) commit: i64,
}

#[derive(PartialEq, Eq)]
struct CountsPosition {
    parsing: ParsingPosition,
    capture: u64,
}

struct CountsKey {
    scope: scope::ReadScopeToken,
    position: CountsPosition,
    contracts: Vec<ParserContract>,
}

impl CountsKey {
    fn matches(
        &self,
        scope: &scope::ReadScopeToken,
        position: &CountsPosition,
        contracts: &[ParserContract],
    ) -> bool {
        self.scope.same(scope)
            && &self.position == position
            && self.contracts.as_slice() == contracts
    }

    fn supersedes(&self, other: &Self) -> bool {
        self.scope.same(&other.scope)
            && self.position.parsing.index_instance == other.position.parsing.index_instance
            && (self.position.capture > other.position.capture
                || self.position.parsing.commit > other.position.parsing.commit)
    }

    fn can_advance_to(&self, next: &Self) -> bool {
        self.scope.same(&next.scope)
            && self.position.parsing.index_instance == next.position.parsing.index_instance
            && self.position.capture <= next.position.capture
            && self.position.parsing.commit <= next.position.parsing.commit
            && self.contracts == next.contracts
    }
}

#[derive(Default)]
pub(crate) struct CountsCache {
    state: RwLock<CountsCacheState>,
    parse_changes: Mutex<ParseChanges>,
}

#[derive(Default)]
struct CountsCacheState {
    latest: Option<MeasuredCoverage>,
    measuring: Vec<Arc<CountsMeasurement>>,
}

/// Inputs a parse unit changed between two index positions.
pub(crate) struct ParsedInputs {
    pub scope: scope::ReadScopeToken,
    pub before: i64,
    pub through: i64,
    pub inputs: Vec<String>,
}

#[derive(Default)]
struct ParseChanges {
    scope: Option<scope::ReadScopeToken>,
    index_instance: String,
    from: i64,
    through: i64,
    /// Each affected input's most recent parse commit since `from`.
    inputs: HashMap<String, i64>,
}

impl ParseChanges {
    fn append<'a>(
        &mut self,
        base: &CountsKey,
        measured_inputs: Option<usize>,
        before: i64,
        through: i64,
        inputs: impl IntoIterator<Item = &'a str>,
    ) {
        if self.through != before || !self.for_key(base) {
            self.from = before;
            self.inputs.clear();
            self.scope = Some(base.scope.clone());
            self.index_instance
                .clone_from(&base.position.parsing.index_instance);
        }
        self.through = through;
        let measured = base.position.parsing.commit;
        if through > measured {
            for input in inputs {
                self.inputs.insert(input.to_owned(), through);
                if measured_inputs.is_some_and(|count| self.inputs.len() >= count) {
                    // Once as many inputs are affected as in the measured
                    // archive, one full walk costs no more than the delta.
                    self.inputs.clear();
                    self.from = through;
                    break;
                }
            }
        }
        self.discard_measured(measured);
    }

    fn for_key(&self, key: &CountsKey) -> bool {
        self.scope
            .as_ref()
            .is_some_and(|held| held.same(&key.scope))
            && self.index_instance == key.position.parsing.index_instance
    }

    fn discard_measured(&mut self, measured: i64) {
        if measured > self.from {
            self.inputs.retain(|_, changed| *changed > measured);
            self.from = measured.min(self.through);
        }
    }

    fn affected(&self, key: &CountsKey, from: i64, through: i64) -> Option<Vec<String>> {
        if from == through {
            return Some(Vec::new());
        }
        if !self.for_key(key) || from < self.from || through > self.through {
            return None;
        }
        // A writer can already be ahead of the reader. Including later
        // changes is safe because the reader rechecks its own pinned rows.
        Some(
            self.inputs
                .iter()
                .filter(|(_, changed)| **changed > from)
                .map(|(input, _)| input.clone())
                .collect(),
        )
    }
}

struct MeasuredCoverage {
    key: Arc<CountsKey>,
    counts: Arc<ChainCounts>,
    inputs: HashMap<String, InputCoverage>,
}

#[derive(Clone)]
struct InputCoverage {
    origin: Arc<str>,
    first: ChainCount,
    rest: Vec<ChainCount>,
}

impl InputCoverage {
    fn for_each(&self, mut visit: impl FnMut(ChainCount, &str)) {
        for count in std::iter::once(self.first).chain(self.rest.iter().copied()) {
            visit(count, &self.origin);
        }
    }
}

struct Measured {
    counts: Arc<ChainCounts>,
    inputs: HashMap<String, InputCoverage>,
    /// A scoped update replaces only the named inputs of this exact cache entry.
    base: Option<(Arc<CountsKey>, Vec<String>)>,
}

impl CountsCache {
    /// A reader that sees the new SQLite position can use the same commit's
    /// input set. A failed commit leaves the previous set intact.
    pub(crate) fn commit_parsing(
        &self,
        parsed: &[ParsedInputs],
        commit: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        if parsed.is_empty() {
            return commit();
        }
        let state = self.state.locked();
        let mut changes = self.parse_changes.locked();
        commit()?;
        for unit in parsed {
            if let Some((base, measured_inputs)) = state.parsing_base(&unit.scope) {
                changes.append(
                    base,
                    measured_inputs,
                    unit.before,
                    unit.through,
                    unit.inputs.iter().map(String::as_str),
                );
            }
        }
        Ok(())
    }

    fn measure(&self, reader: &Reader<'_>, next: &CountsKey) -> Result<Measured> {
        let base = self
            .state
            .locked()
            .latest
            .as_ref()
            .filter(|latest| latest.key.can_advance_to(next))
            .map(|latest| Arc::clone(&latest.key));
        if let Some(base) = base
            && let Some(measured) = self.advance(reader, base, next)?
        {
            return Ok(measured);
        }
        let mut counts = ChainCounts::default();
        let inputs = reader.input_coverage(&next.contracts, None, |chain, origin| {
            chain.add(&mut counts, origin);
        })?;
        Ok(Measured {
            counts: Arc::new(counts),
            inputs,
            base: None,
        })
    }

    fn advance(
        &self,
        reader: &Reader<'_>,
        base: Arc<CountsKey>,
        next: &CountsKey,
    ) -> Result<Option<Measured>> {
        let affected = self.parse_changes.locked().affected(
            next,
            base.position.parsing.commit,
            next.position.parsing.commit,
        );
        let Some(affected) = affected else {
            return Ok(None);
        };
        let mut affected = affected.into_iter().collect::<BTreeSet<_>>();
        affected
            .extend(reader.captured_inputs_between(base.position.capture, next.position.capture)?);
        let mut counts = {
            let state = self.state.locked();
            let Some(latest) = state
                .latest
                .as_ref()
                .filter(|latest| Arc::ptr_eq(&latest.key, &base))
            else {
                return Ok(None);
            };
            let mut counts = (*latest.counts).clone();
            for input in &affected {
                if let Some(old) = latest.inputs.get(input) {
                    old.for_each(|chain, origin| chain.remove(&mut counts, origin));
                }
            }
            counts
        };
        let affected = affected.into_iter().collect::<Vec<_>>();
        let inputs = reader.input_coverage(&next.contracts, Some(&affected), |chain, origin| {
            chain.add(&mut counts, origin);
        })?;
        Ok(Some(Measured {
            counts: Arc::new(counts),
            inputs,
            base: Some((base, affected)),
        }))
    }

    /// The counts at `position` when they are cached, or when a count of
    /// that position already running ends before `until`, the time the
    /// reply's optional work has. Without `until` nothing is waited for.
    /// The lock is taken, not tried: its holders only swap results in
    /// memory.
    fn cached_within(
        &self,
        reader: &Reader<'_>,
        position: &CountsPosition,
        contracts: &[ParserContract],
        until: Option<std::time::Instant>,
    ) -> Result<Option<Arc<ChainCounts>>> {
        let running = {
            let state = polylogue_model::unpoisoned(self.state.read());
            if let Some(counts) = state.cached(&reader.scope, position, contracts) {
                return Ok(Some(counts));
            }
            state
                .measuring
                .iter()
                .find(|active| active.key.matches(&reader.scope, position, contracts))
                .cloned()
        };
        match (running, until) {
            (Some(measurement), Some(until)) => measurement.wait(reader, Some(until)),
            _ => Ok(None),
        }
    }
}

impl CountsCacheState {
    /// A cold count needs changes committed while its snapshot is being
    /// counted. Its input count is unknown until it publishes; keep only
    /// each input's latest change until then.
    fn parsing_base(&self, scope: &scope::ReadScopeToken) -> Option<(&CountsKey, Option<usize>)> {
        scope.check().ok()?;
        if let Some(latest) = self
            .latest
            .as_ref()
            .filter(|latest| latest.key.scope.same(scope))
        {
            return Some((&latest.key, Some(latest.inputs.len())));
        }
        self.measuring
            .iter()
            .filter(|active| active.key.scope.same(scope))
            .min_by_key(|active| active.key.position.parsing.commit)
            .map(|active| (active.key.as_ref(), None))
    }

    fn cached(
        &self,
        scope: &scope::ReadScopeToken,
        position: &CountsPosition,
        contracts: &[ParserContract],
    ) -> Option<Arc<ChainCounts>> {
        self.latest.as_ref().and_then(|latest| {
            latest
                .key
                .matches(scope, position, contracts)
                .then(|| Arc::clone(&latest.counts))
        })
    }
}

struct CountsMeasurement {
    key: Arc<CountsKey>,
    result: Mutex<MeasurementResult>,
    ready: Condvar,
}

enum MeasurementResult {
    Measuring,
    Measured(Arc<ChainCounts>),
    Abandoned,
}

impl CountsMeasurement {
    /// Waits for the measurement's result, within the reader's limit and,
    /// when `until` is given, no later than it (then `None`).
    fn wait(
        self: &Arc<Self>,
        reader: &Reader<'_>,
        until: Option<std::time::Instant>,
    ) -> Result<Option<Arc<ChainCounts>>> {
        // Take the result lock in each wake so cancellation or a scope change
        // cannot fall between the waiter checking its state and parking.
        let wake = |measurement: Arc<Self>| {
            move || {
                let _result: std::sync::MutexGuard<'_, MeasurementResult> =
                    measurement.result.locked();
                measurement.ready.notify_all();
            }
        };
        let scope_wake: Arc<scope::ResetWake> = Arc::new(wake(Arc::clone(self)));
        reader.pool.archive.state.scope.on_reset(&scope_wake);
        let _stop: crate::cancellation::CancellationWake =
            reader.pool.archive.stop().on_cancel(wake(Arc::clone(self)));
        let thread_stop = crate::cancellation::thread_stop();
        let _thread_stop: Option<crate::cancellation::CancellationWake> = thread_stop
            .as_ref()
            .map(|stop| stop.on_cancel(wake(Arc::clone(self))));
        let _cancel: Option<crate::cancellation::CancellationWake> = reader
            .limit
            .as_ref()
            .map(|limit| limit.cancellation.on_cancel(wake(Arc::clone(self))));
        let mut result = self.result.locked();
        loop {
            reader.check()?;
            if let Some(stop) = &thread_stop {
                stop.check()?;
            }
            match &*result {
                MeasurementResult::Measured(counts) => return Ok(Some(Arc::clone(counts))),
                MeasurementResult::Abandoned => return Ok(None),
                MeasurementResult::Measuring => {}
            }
            let until_left =
                until.map(|until| until.saturating_duration_since(std::time::Instant::now()));
            if until_left.is_some_and(|left| left.is_zero()) {
                return Ok(None);
            }
            let left = match (
                reader.limit.as_ref().and_then(limit::ReadLimit::remaining),
                until_left,
            ) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            result = match left {
                Some(left) => polylogue_model::unpoisoned(self.ready.wait_timeout(result, left)).0,
                None => polylogue_model::unpoisoned(self.ready.wait(result)),
            };
        }
    }
}

/// A caller's deadline or failure must release the measurement for other readers.
struct CountingChains<'a> {
    cache: &'a CountsCache,
    measurement: Arc<CountsMeasurement>,
    result: Option<Measured>,
}

impl Drop for CountingChains<'_> {
    fn drop(&mut self) {
        let measurement = &self.measurement;
        let mut state = polylogue_model::unpoisoned(self.cache.state.write());
        state
            .measuring
            .retain(|active| !Arc::ptr_eq(active, measurement));
        let result = if let Some(measured) = self.result.take() {
            let counts = Arc::clone(&measured.counts);
            if measurement.key.scope.check().is_ok() {
                self.publish(&mut state, measured);
            }
            MeasurementResult::Measured(counts)
        } else {
            MeasurementResult::Abandoned
        };
        let mut changes = self.cache.parse_changes.locked();
        match changes
            .scope
            .as_ref()
            .and_then(|scope| state.parsing_base(scope))
            .filter(|(key, _)| changes.for_key(key))
        {
            Some((key, _)) => changes.discard_measured(key.position.parsing.commit),
            None => *changes = ParseChanges::default(),
        }
        drop(changes);
        *measurement.result.locked() = result;
        measurement.ready.notify_all();
    }
}

impl CountingChains<'_> {
    fn publish(&self, state: &mut CountsCacheState, measured: Measured) {
        let key = &self.measurement.key;
        if let Some((base, affected)) = measured.base {
            let Some(latest) = state
                .latest
                .as_mut()
                .filter(|latest| Arc::ptr_eq(&latest.key, &base))
            else {
                return;
            };
            for input in affected {
                latest.inputs.remove(&input);
            }
            latest.inputs.extend(measured.inputs);
            latest.key = Arc::clone(key);
            latest.counts = measured.counts;
        } else if state
            .latest
            .as_ref()
            .is_none_or(|latest| !latest.key.supersedes(key))
        {
            state.latest = Some(MeasuredCoverage {
                key: Arc::clone(key),
                counts: measured.counts,
                inputs: measured.inputs,
            });
        }
    }
}

/// Supplied by the origin registry, never inferred from a stored cursor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ParserContract {
    Expected {
        origin: String,
        version: String,
    },
    Kept {
        origin: String,
    },
    /// Captured provider bytes whose declaration intentionally has no parser.
    RawOnly {
        origin: String,
    },
}
impl ParserContract {
    pub fn origin(&self) -> &str {
        match self {
            Self::Expected { origin, .. } | Self::Kept { origin } | Self::RawOnly { origin } => {
                origin
            }
        }
    }
}

use polylogue_model::missing::{Missing, MissingKind};

/// Texts or sessions counted before a reply stops counting and says "more
/// than"; the bound keeps the count's cost fixed.
pub const COUNT_BOUND: u64 = 10_000;

polylogue_model::stored_names! {
    /// What happened to a stored file, as status counts it.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum FileState {
        /// Read into sessions.
        Read => "read",
        /// Stored, never read; being read now.
        NotRead => "not_read",
        /// Being read again by an updated reader.
        ReadAgain => "read_again",
        /// Grew; the new part is not read yet.
        NewLines => "new_lines",
        /// A record is still being written past the last whole one.
        Growing => "growing",
        /// A side file a tool writes beside its sessions, stored as it is.
        Side => "side",
        /// Of a tool Polylogue has no reader for yet.
        NoReader => "no_reader",
        /// Its content does not match its origin's format.
        Refused => "refused",
        /// Its reader failed on it.
        Failed => "failed",
        /// Of an origin this version does not know.
        UnknownOrigin => "unknown_origin",
    }
}

impl FileState {
    /// The missing work it stands for, if waiting ends it.
    pub fn missing(self) -> Option<MissingKind> {
        match self {
            Self::NotRead => Some(MissingKind::FilesNotRead),
            Self::ReadAgain => Some(MissingKind::FilesReadAgain),
            Self::NewLines => Some(MissingKind::NewLinesNotRead),
            _ => None,
        }
    }
}

/// How many stored files of one origin are in one state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FileCount {
    pub origin: String,
    pub state: FileState,
    pub count: u64,
    /// Their stored bytes; for files that grew, the part not read yet.
    /// Zero when not measured (counts stored before a restart).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub bytes: u64,
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

/// The file counts of a count, and whether they are from before the
/// restart (read back from the run state) because this run has not counted
/// yet.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FileCounts {
    pub counts: Vec<FileCount>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub from_previous_run: bool,
}

impl FileCounts {
    /// The files waiting ends: not read, read again, new lines, per origin.
    pub fn missing(&self) -> Vec<Missing> {
        self.counts
            .iter()
            .filter(|count| count.count > 0)
            .filter_map(|count| {
                Some(Missing::files(
                    count.state.missing()?,
                    &count.origin,
                    count.count,
                ))
            })
            .collect()
    }

    pub fn total(&self, state: FileState) -> u64 {
        self.counts
            .iter()
            .filter(|count| count.state == state)
            .map(|count| count.count)
            .sum()
    }
}

/// The counts judged against the origin table: each chain's state by origin.
fn judge(chains: &ChainCounts, contracts: &[ParserContract]) -> FileCounts {
    use polylogue_model::chain::ChainStatusName as Status;
    let declared: BTreeMap<&str, &ParserContract> = contracts
        .iter()
        .map(|contract| (contract.origin(), contract))
        .collect();
    let mut counts: BTreeMap<(String, FileState), (u64, u64)> = BTreeMap::new();
    let mut add = |origin: &str, state, (n, bytes): (u64, u64)| {
        let entry = counts.entry((origin.to_owned(), state)).or_default();
        entry.0 += n;
        entry.1 += bytes;
    };
    for ((origin, status), n) in &chains.chains {
        let n = (
            *n,
            chains
                .bytes
                .get(&(origin.clone(), *status))
                .copied()
                .unwrap_or(0),
        );
        match declared.get(origin.as_str()).copied() {
            None => add(origin, FileState::UnknownOrigin, n),
            Some(ParserContract::Kept { .. }) => add(origin, FileState::Side, n),
            Some(ParserContract::RawOnly { origin: name }) => add(
                origin,
                if polylogue_model::missing::is_side_file_origin(name) {
                    FileState::Side
                } else {
                    FileState::NoReader
                },
                n,
            ),
            Some(ParserContract::Expected { .. }) => match status {
                Status::Done => add(origin, FileState::Read, n),
                Status::Waiting => add(origin, FileState::Growing, n),
                Status::NoParser if polylogue_model::missing::is_side_file_origin(origin) => {
                    add(origin, FileState::Side, n)
                }
                Status::NoParser => add(origin, FileState::NoReader, n),
                Status::Refused => add(origin, FileState::Refused, n),
                Status::Failed => add(origin, FileState::Failed, n),
                Status::Parsing => {
                    for (kind, n) in chains.pending.get(origin).into_iter().flatten() {
                        let state = match kind {
                            MissingKind::FilesReadAgain => FileState::ReadAgain,
                            MissingKind::NewLinesNotRead => FileState::NewLines,
                            _ => FileState::NotRead,
                        };
                        let bytes = chains
                            .pending_bytes
                            .get(origin)
                            .and_then(|sums| sums.get(kind))
                            .copied()
                            .unwrap_or(0);
                        add(origin, state, (*n, bytes));
                    }
                }
            },
        }
    }
    FileCounts {
        counts: counts
            .into_iter()
            .map(|((origin, state), (count, bytes))| FileCount {
                origin,
                state,
                count,
                bytes,
            })
            .collect(),
        from_previous_run: false,
    }
}

impl Reader<'_> {
    fn input_coverage(
        &self,
        contracts: &[ParserContract],
        selected: Option<&[String]>,
        mut count: impl FnMut(ChainCount, &str),
    ) -> Result<HashMap<String, InputCoverage>> {
        let mut inputs = HashMap::<String, InputCoverage>::new();
        let mut origins = HashMap::<String, Arc<str>>::new();
        if selected.is_none_or(|inputs| !inputs.is_empty()) {
            self.visit_counts(contracts, selected, |input, origin, chain| {
                count(chain, &origin);
                match inputs.entry(input) {
                    std::collections::hash_map::Entry::Occupied(mut input) => {
                        input.get_mut().rest.push(chain);
                    }
                    std::collections::hash_map::Entry::Vacant(input) => {
                        let origin = origins
                            .entry(origin)
                            .or_insert_with_key(|origin| Arc::from(origin.as_str()));
                        input.insert(InputCoverage {
                            origin: Arc::clone(origin),
                            first: chain,
                            rest: Vec::new(),
                        });
                    }
                }
            })?;
        }
        Ok(inputs)
    }

    pub(super) fn parsing_position(&self) -> Result<ParsingPosition> {
        let conn = self.conn()?;
        let position = conn.query_row(
            "SELECT
                 (SELECT value FROM main.meta WHERE key='index_instance'),
                 COALESCE((SELECT CAST(value AS INTEGER) FROM main.meta WHERE key='parsing_position'), 0)",
            [],
            |row| {
                Ok(ParsingPosition {
                    index_instance: row.get(0)?,
                    commit: row.get(1)?,
                })
            },
        )?;
        Ok(position)
    }

    fn counts_position(&self) -> Result<CountsPosition> {
        Ok(CountsPosition {
            parsing: self.parsing_position()?,
            capture: self.conn()?.scalar(
                "SELECT COALESCE((SELECT CAST(value AS INTEGER) FROM inputs.meta
                                  WHERE key='capture_commit'), 0)",
                [],
            )?,
        })
    }

    /// Exact parsing coverage for the capture and parser state in this read.
    pub(crate) fn chain_counts_at_position(
        &self,
        contracts: &[ParserContract],
    ) -> Result<std::sync::Arc<ChainCounts>> {
        let position = self.counts_position()?;
        let cache = &self.index_files()?.counts;
        loop {
            self.check()?;
            if let Some(counts) = cache
                .state
                .locked()
                .cached(&self.scope, &position, contracts)
            {
                return Ok(counts);
            }
            // Another exact reader may have published while we moved from
            // the shared lock to the exclusive lock.
            let mut state = polylogue_model::unpoisoned(cache.state.write());
            if let Some(counts) = state.cached(&self.scope, &position, contracts) {
                return Ok(counts);
            }
            if let Some(measurement) = state
                .measuring
                .iter()
                .find(|active| active.key.matches(&self.scope, &position, contracts))
                .cloned()
            {
                drop(state);
                if let Some(counts) = measurement.wait(self, None)? {
                    return Ok(counts);
                }
                continue;
            }

            let measurement = Arc::new(CountsMeasurement {
                key: Arc::new(CountsKey {
                    scope: self.scope_token(),
                    position,
                    contracts: contracts.to_vec(),
                }),
                result: Mutex::new(MeasurementResult::Measuring),
                ready: Condvar::new(),
            });
            state.measuring.push(Arc::clone(&measurement));
            drop(state);
            let mut measuring = CountingChains {
                cache,
                measurement,
                result: None,
            };
            let measured = cache.measure(self, &measuring.measurement.key)?;
            let counts = Arc::clone(&measured.counts);
            measuring.result = Some(measured);
            self.check()?;
            return Ok(counts);
        }
    }

    /// What a reply is missing, from a count of this read's snapshot,
    /// measured now when no reader has measured it yet.
    pub fn missing(&self, contracts: &[ParserContract]) -> Result<Vec<Missing>> {
        Ok(self.read_missing(contracts, true, None)?.missing)
    }

    /// [`Self::missing`] with when each pending summary not counted yet,
    /// because its session is still being written, becomes due: what a
    /// later reply over the same snapshot counts as missing once that time
    /// has passed.
    pub fn missing_and_summaries_due(&self, contracts: &[ParserContract]) -> Result<MissingNow> {
        self.read_missing(contracts, true, None)
    }

    /// [`Self::missing_and_summaries_due`] without measuring, as
    /// [`Self::missing_during_catch_up`].
    pub fn missing_and_summaries_due_before_counting(
        &self,
        contracts: &[ParserContract],
    ) -> Result<MissingNow> {
        self.read_missing(contracts, false, None)
    }

    /// [`Self::missing`] without measuring: when no counts of this snapshot
    /// is measured yet, the counts stored by the last count (before a
    /// restart too) stand in, with a note saying so.
    pub fn missing_during_catch_up(&self, contracts: &[ParserContract]) -> Result<Vec<Missing>> {
        Ok(self.read_missing(contracts, false, None)?.missing)
    }

    /// [`Self::missing_during_catch_up`] for a reply to `session` itself,
    /// which is being written as it asks: its own pending summary is not
    /// work it waits on.
    pub fn missing_during_catch_up_leaving_out(
        &self,
        contracts: &[ParserContract],
        session: &polylogue_model::SessionId,
    ) -> Result<Vec<Missing>> {
        let own = self.session_pk(session)?;
        Ok(self.read_missing(contracts, false, own)?.missing)
    }

    /// Whether this index is still being filled from empty: it records why
    /// it started empty until its first fill has finished.
    pub fn index_filling(&self) -> Result<bool> {
        Ok(crate::index::file::IndexStart::recorded(self.conn()?)?.is_some())
    }

    /// Every stored file's state by origin, measured now: what status
    /// counts and what the writer stores in the run state.
    pub fn file_counts(&self, contracts: &[ParserContract]) -> Result<FileCounts> {
        check_contracts(contracts)?;
        let counts = self.chain_counts_at_position(contracts)?;
        Ok(judge(&counts, contracts))
    }

    fn read_missing(
        &self,
        contracts: &[ParserContract],
        count: bool,
        own: Option<SessionPk>,
    ) -> Result<MissingNow> {
        check_contracts(contracts)?;
        let token = self.scope_token();
        let conn = self.conn()?;
        let counts = if count {
            Some(self.chain_counts_at_position(contracts)?)
        } else {
            // A count being published, or measured for this position, is
            // waited for within the reply's optional work; past it the
            // counts stored by the previous run stand in, marked as such.
            self.index_files()?.counts.cached_within(
                self,
                &self.counts_position()?,
                contracts,
                self.limit
                    .as_ref()
                    .and_then(limit::ReadLimit::optional_until),
            )?
        };
        let files = match &counts {
            Some(counts) => judge(counts, contracts),
            None => self.stored_file_counts()?,
        };
        let mut missing = files.missing();
        if files.from_previous_run {
            missing.push(Missing::new(MissingKind::CountFromPreviousRun));
        }
        // Bounded counts: this runs for every reply.
        // A pending summary
        // counts once its session has had no new activity for the quiet
        // interval: an agent writing continuously keeps re-marking its
        // session, and that session is current as far as it is written.
        let due_before = polylogue_model::Timestamp::from(jiff::Timestamp::now()).unix_ms()
            - crate::summary::QUIET_FOR.as_millis() as i64;
        let (sessions, more) = bounded_with(
            conn,
            &format!(
                "SELECT 1 FROM main.summary_pending WHERE {MARKED_AT} <= ?1 AND session_pk IS NOT ?2"
            ),
            rusqlite::params![due_before, own],
        )?;
        if sessions > 0 {
            missing.push(Missing::counted(
                MissingKind::SessionDetails,
                sessions,
                more,
            ));
        }
        let quiet = crate::summary::QUIET_FOR.as_millis() as i64;
        let summaries_due = conn
            .prepare_cached(&format!(
                "SELECT {MARKED_AT} + ?2 AS due FROM main.summary_pending
                 WHERE {MARKED_AT} > ?1 AND session_pk IS NOT ?3
                 ORDER BY due LIMIT {COUNT_BOUND}"
            ))?
            .query_map(rusqlite::params![due_before, quiet, own], |row| row.get(0))?
            .collect::<rusqlite::Result<Vec<i64>>>()?;
        let (texts, more) = bounded(
            conn,
            "SELECT 1 FROM main.output_pending UNION ALL SELECT 1 FROM main.prose_pending",
        )?;
        if texts > 0 {
            missing.push(Missing::counted(MissingKind::SearchText, texts, more));
        }
        token.check()?;
        Ok(MissingNow {
            missing,
            summaries_due,
        })
    }

    /// The file counts the last run stored ([`crate::run_state`]), marked as
    /// from before this run's count.
    pub fn stored_file_counts(&self) -> Result<FileCounts> {
        crate::run_state::stored_counts(&self.archive().paths.run_state())
    }
}

/// When a pending summary's session last changed: the newest activity time
/// of the chains that marked it, or the last background write that started
/// its quiet interval again, whichever is later.
const MARKED_AT: &str = "max(coalesce(waiting_since, 0), coalesce(observed_at, 0))";

/// What a reply is missing, and when each pending summary not counted yet
/// because its session is still changing becomes due (Unix ms, soonest
/// first, at most [`COUNT_BOUND`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingNow {
    pub missing: Vec<Missing>,
    pub summaries_due: Vec<i64>,
}

/// The rows of `sql` counted up to [`COUNT_BOUND`], and whether it stopped there.
fn bounded(conn: &Connection, sql: &str) -> Result<(u64, bool)> {
    bounded_with(conn, sql, [])
}

fn bounded_with(
    conn: &Connection,
    sql: &str,
    params: impl rusqlite::Params,
) -> Result<(u64, bool)> {
    let n: i64 = conn.scalar(
        &format!("SELECT count(*) FROM ({sql} LIMIT {})", COUNT_BOUND + 1),
        params,
    )?;
    let n = u64::try_from(n).unwrap_or(0);
    Ok((n.min(COUNT_BOUND), n > COUNT_BOUND))
}

fn check_contracts(contracts: &[ParserContract]) -> Result<()> {
    let mut declared = BTreeSet::new();
    for contract in contracts {
        if contract.origin().is_empty() || !declared.insert(contract.origin()) {
            return Err(StoreError::internal(
                "parser contract need unique nonempty origins",
            ));
        }
        if let ParserContract::Expected { version, .. } = contract
            && version.is_empty()
        {
            return Err(StoreError::internal(
                "an expected reading needs its declared version",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
