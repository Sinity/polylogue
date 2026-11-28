//! Completeness is read from the index snapshot of the read: every chain's
//! status as the model judges it, the derivation marks, search's pending
//! entries (the applied stream position of primary mode is not applicable
//! here).
use super::*;
use serde::{Deserialize, Serialize};
use std::sync::{OnceLock, RwLock, TryLockError, Weak};

#[derive(PartialEq, Eq)]
pub(super) struct ParsingPosition {
    index_instance: String,
    commit: i64,
}

#[derive(PartialEq, Eq)]
struct CensusPosition {
    parsing: ParsingPosition,
    capture: i64,
}

struct CensusKey {
    scope: scope::ReadScopeToken,
    position: CensusPosition,
    contracts: Vec<ReadingContract>,
}

impl CensusKey {
    fn matches(
        &self,
        scope: &scope::ReadScopeToken,
        position: &CensusPosition,
        contracts: &[ReadingContract],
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
}

#[derive(Default)]
pub(super) struct CensusCache {
    state: RwLock<CensusCacheState>,
}

#[derive(Default)]
struct CensusCacheState {
    latest: Option<(Arc<CensusKey>, Arc<ChainCensus>)>,
    measuring: Vec<Arc<CensusMeasurement>>,
}

impl CensusCache {
    pub(super) fn for_archive(root: &Path) -> Arc<Self> {
        static ARCHIVES: OnceLock<Mutex<HashMap<PathBuf, Weak<CensusCache>>>> = OnceLock::new();
        let root = scope::root_key(root);
        let mut archives = ARCHIVES.get_or_init(Default::default).locked();
        archives.retain(|_, cache| cache.strong_count() > 0);
        if let Some(cache) = archives.get(&root).and_then(Weak::upgrade) {
            return cache;
        }
        let cache = Arc::new(Self::default());
        archives.insert(root, Arc::downgrade(&cache));
        cache
    }

    fn cached(
        &self,
        scope: &scope::ReadScopeToken,
        position: &CensusPosition,
        contracts: &[ReadingContract],
    ) -> Option<Arc<ChainCensus>> {
        let state = match self.state.try_read() {
            Ok(state) => state,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return None,
        };
        state.cached(scope, position, contracts)
    }
}

impl CensusCacheState {
    fn cached(
        &self,
        scope: &scope::ReadScopeToken,
        position: &CensusPosition,
        contracts: &[ReadingContract],
    ) -> Option<Arc<ChainCensus>> {
        self.latest.as_ref().and_then(|(key, census)| {
            key.matches(scope, position, contracts)
                .then(|| Arc::clone(census))
        })
    }
}

struct CensusMeasurement {
    key: Arc<CensusKey>,
    result: Mutex<MeasurementResult>,
    ready: Condvar,
}

enum MeasurementResult {
    Measuring,
    Measured(Arc<ChainCensus>),
    Abandoned,
}

impl CensusMeasurement {
    fn wait(self: &Arc<Self>, reader: &Reader<'_>) -> Result<Option<Arc<ChainCensus>>> {
        // Take the result lock in each wake so cancellation or a scope change
        // cannot fall between the waiter checking its state and parking.
        let wake = |measurement: Arc<Self>| {
            move || {
                let _result = measurement.result.locked();
                measurement.ready.notify_all();
            }
        };
        let scope_wake: Arc<scope::ResetWake> = Arc::new(wake(Arc::clone(self)));
        reader.pool.archive.read_scope.on_reset(&scope_wake);
        let _stop = reader.pool.archive.stop().on_cancel(wake(Arc::clone(self)));
        let thread_stop = crate::cancellation::thread_stop();
        let _thread_stop = thread_stop
            .as_ref()
            .map(|stop| stop.on_cancel(wake(Arc::clone(self))));
        let _cancel = reader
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
                MeasurementResult::Measured(census) => return Ok(Some(Arc::clone(census))),
                MeasurementResult::Abandoned => return Ok(None),
                MeasurementResult::Measuring => {}
            }
            result = match reader.limit.as_ref().and_then(limit::ReadLimit::remaining) {
                Some(left) => polylogue_model::unpoisoned(self.ready.wait_timeout(result, left)).0,
                None => polylogue_model::unpoisoned(self.ready.wait(result)),
            };
        }
    }
}

/// A caller's deadline or failure must release the measurement for other readers.
struct MeasuringCensus<'a> {
    cache: &'a CensusCache,
    measurement: Arc<CensusMeasurement>,
    census: Option<Arc<ChainCensus>>,
}

impl Drop for MeasuringCensus<'_> {
    fn drop(&mut self) {
        let measurement = &self.measurement;
        let mut state = polylogue_model::unpoisoned(self.cache.state.write());
        state
            .measuring
            .retain(|active| !Arc::ptr_eq(active, measurement));
        let result = if let Some(census) = self.census.take() {
            if measurement.key.scope.check().is_ok()
                && !state
                    .latest
                    .as_ref()
                    .is_some_and(|(at, _)| at.supersedes(&measurement.key))
            {
                state.latest = Some((Arc::clone(&measurement.key), Arc::clone(&census)));
            }
            MeasurementResult::Measured(census)
        } else {
            MeasurementResult::Abandoned
        };
        *measurement.result.locked() = result;
        measurement.ready.notify_all();
    }
}

/// Supplied by the origin registry, never inferred from a stored cursor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ReadingContract {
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
impl ReadingContract {
    pub fn origin(&self) -> &str {
        match self {
            Self::Expected { origin, .. } | Self::Kept { origin } | Self::RawOnly { origin } => {
                origin
            }
        }
    }
}

use polylogue_model::freshness::{
    CompletenessDimension, CompletenessReason, CountedReason, ReadCompleteness,
};

impl Reader<'_> {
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

    fn census_position(&self) -> Result<CensusPosition> {
        Ok(CensusPosition {
            parsing: self.parsing_position()?,
            capture: self.conn()?.scalar(
                "SELECT COALESCE((SELECT CAST(value AS INTEGER) FROM source_meta
                                  WHERE key='capture_position'), 0)",
                [],
            )?,
        })
    }

    /// Exact parsing coverage for the capture and parser state in this read.
    pub(crate) fn chain_census_at_position(
        &self,
        contracts: &[ReadingContract],
    ) -> Result<std::sync::Arc<ChainCensus>> {
        // The private build loader imports tables in bulk. Its partial
        // readings have no incremental parsing position to reuse.
        if self.pool.reads_build() {
            return self.chain_census(contracts).map(Arc::new);
        }
        let position = self.census_position()?;
        let cache = &self.pool.census;
        loop {
            self.check()?;
            if let Some(census) = cache
                .state
                .locked()
                .cached(&self.scope, &position, contracts)
            {
                return Ok(census);
            }
            // Another exact reader may have published while we moved from
            // the shared lock to the exclusive lock.
            let mut state = polylogue_model::unpoisoned(cache.state.write());
            if let Some(census) = state.cached(&self.scope, &position, contracts) {
                return Ok(census);
            }
            if let Some(measurement) = state
                .measuring
                .iter()
                .find(|active| active.key.matches(&self.scope, &position, contracts))
                .cloned()
            {
                drop(state);
                if let Some(census) = measurement.wait(self)? {
                    return Ok(census);
                }
                continue;
            }

            let measurement = Arc::new(CensusMeasurement {
                key: Arc::new(CensusKey {
                    scope: self.scope_token(),
                    position,
                    contracts: contracts.to_vec(),
                }),
                result: Mutex::new(MeasurementResult::Measuring),
                ready: Condvar::new(),
            });
            state.measuring.push(Arc::clone(&measurement));
            drop(state);
            let mut measuring = MeasuringCensus {
                cache,
                measurement,
                census: None,
            };
            let census = Arc::new(self.chain_census(contracts)?);
            measuring.census = Some(Arc::clone(&census));
            self.check()?;
            return Ok(census);
        }
    }

    pub fn completeness(&self, contracts: &[ReadingContract]) -> Result<ReadCompleteness> {
        self.read_completeness(contracts, true)
    }

    /// Reports parsing counts only when another read has already measured
    /// this snapshot's capture and parsing state.
    pub fn completeness_during_catch_up(
        &self,
        contracts: &[ReadingContract],
    ) -> Result<ReadCompleteness> {
        self.read_completeness(contracts, false)
    }

    fn read_completeness(
        &self,
        contracts: &[ReadingContract],
        count: bool,
    ) -> Result<ReadCompleteness> {
        let token = self.scope_token();
        let conn = self.conn()?;
        let mut declared = BTreeMap::new();
        for contract in contracts {
            if contract.origin().is_empty()
                || declared.insert(contract.origin(), contract).is_some()
            {
                return Err(StoreError::internal(
                    "reading contracts need unique nonempty origins",
                ));
            }
            if let ReadingContract::Expected { version, .. } = contract
                && version.is_empty()
            {
                return Err(StoreError::internal(
                    "an expected reading needs its declared version",
                ));
            }
        }
        // Every chain judged by the model's `status`, from its state and the
        // archive's facts; reuse the counts across unrelated writes.
        let census = if count {
            Some(self.chain_census_at_position(contracts)?)
        } else if !self.pool.reads_build() {
            self.pool
                .census
                .cached(&self.scope, &self.census_position()?, contracts)
        } else {
            None
        };
        // Chains by why they are behind and by origin; and those whose
        // parse failed or was refused, which waiting does not end and which
        // therefore leave parsing complete.
        let mut missing: BTreeMap<(CompletenessReason, &str), u64> = BTreeMap::new();
        let mut stopped: BTreeMap<(CompletenessReason, &str), u64> = BTreeMap::new();
        let mut unknown = false;
        let mut kept_chains = 0_u64;
        let mut raw_only_chains = 0_u64;
        if let Some(census) = &census {
            for ((origin, status), n) in &census.chains {
                use polylogue_model::chain::ChainStatusName as Status;
                let n = *n;
                let add = |into: &mut BTreeMap<_, u64>, reason, n| {
                    *into.entry((reason, origin.as_str())).or_default() += n;
                };
                match declared.get(origin.as_str()).copied() {
                    None => {
                        unknown = true;
                        add(&mut missing, CompletenessReason::MissingDeclaration, n);
                    }
                    Some(ReadingContract::Kept { .. }) => kept_chains += n,
                    // Bytes kept with no parser are as far as they can be: they
                    // are counted, and leave the index complete.
                    Some(ReadingContract::RawOnly { .. }) => raw_only_chains += n,
                    Some(ReadingContract::Expected { .. }) => match status {
                        Status::Done | Status::Waiting | Status::Repeated => {}
                        Status::NoParser => raw_only_chains += n,
                        Status::Refused => add(&mut stopped, CompletenessReason::Refused, n),
                        Status::Failed => add(&mut stopped, CompletenessReason::ParseFailed, n),
                        Status::Parsing => {
                            for (reason, n) in census.behind.get(origin).into_iter().flatten() {
                                add(&mut missing, *reason, *n);
                            }
                        }
                    },
                }
            }
        }
        let counted = |reasons: BTreeMap<(CompletenessReason, &str), u64>| -> Vec<CountedReason> {
            reasons
                .into_iter()
                .map(|((reason, origin), n)| CountedReason::inputs(reason, origin, n))
                .collect()
        };
        let parsing = if census.is_none() {
            CompletenessDimension::Unknown(vec![CountedReason::new(
                CompletenessReason::ParsingCoveragePending,
            )])
        } else if missing.is_empty() {
            CompletenessDimension::Complete
        } else if unknown {
            CompletenessDimension::Unknown(counted(missing))
        } else {
            CompletenessDimension::Incomplete(counted(missing))
        };
        // The marks the derive step works from, and the versions it last
        // derived at; read in constant time.
        let derivation = if crate::summary::caught_up(conn)? {
            CompletenessDimension::Complete
        } else {
            CompletenessDimension::Incomplete(vec![CountedReason::new(
                CompletenessReason::DerivationBehind,
            )])
        };
        let mut search_missing = Vec::new();
        if self.pool.reads_build() {
            search_missing.push(CountedReason::new(CompletenessReason::IndexBuilding));
        }
        // Only whether texts wait: counting them is status's, which bounds
        // its scan; this runs for every reply.
        if conn.exists("SELECT EXISTS(SELECT 1 FROM search_pending)", [])? {
            search_missing.push(CountedReason::new(CompletenessReason::SearchPending));
        }
        let search = if search_missing.is_empty() {
            CompletenessDimension::Complete
        } else {
            CompletenessDimension::Incomplete(search_missing)
        };
        token.check()?;
        Ok(ReadCompleteness {
            parsing,
            derivation,
            search,
            confirmed_stream: CompletenessDimension::NotApplicable,
            kept_chains: census.as_ref().map(|_| kept_chains),
            raw_only_chains: census.as_ref().map(|_| raw_only_chains),
            failed_parses: counted(stopped),
        })
    }
}

#[cfg(test)]
mod tests;
