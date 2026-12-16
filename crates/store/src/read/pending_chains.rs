//! Revision chains whose index lags their stored bytes: what catch-up
//! parses again from the archive, for watched and imported inputs alike,
//! page by page in `catch_up_order` (newest activity first). One query
//! joins the archive's chains with their `parse_state` rows, and the
//! model's [`parse_need`] judges each; nothing here decides by itself whether a
//! chain is caught up.
use super::*;
use crate::archive::writer::{HookInterpretation, hook_version};
use polylogue_model::chain::{
    ChainFacts, ChainState, ChainStatusName, ParseNeed, parse_need, status,
};
use polylogue_model::missing::MissingKind;
use std::os::unix::ffi::OsStringExt as _;
use std::path::PathBuf;

/// One chain whose state in the index is failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FailedChain {
    pub input: String,
    /// The path the input was last observed at, when it has one.
    pub path: Option<PathBuf>,
    /// The reason the state holds.
    pub detail: String,
}

/// One revision chain the index has not parsed to its stored length or
/// under its parser's version, in catch-up order.
#[derive(Debug, Clone, PartialEq)]
pub struct PendingChain {
    pub input: String,
    /// The chain holds the input's latest revision.
    pub current: bool,
    pub format: String,
    /// The recorded path selects a parser for the archived bytes.
    pub path: Option<PathBuf>,
    pub chain: i64,
    /// The chain's bytes came in through `polylogue import`.
    pub imported: bool,
    /// The chain's stored length.
    pub stored: u64,
    /// Its state; a kept parser state is read as present only
    /// ([`Reader::chain_state`] reads it whole).
    pub state: ChainState<()>,
    /// The byte to resume at, or 0 for a whole parse.
    pub parse_from: u64,
    /// The input's latest activity (Unix ms) that orders catch-up; `None`
    /// when unknown, which sorts after every known time. It is never
    /// later than when Polylogue last read bytes of the input, by its own
    /// clock: a file time or message time in the future counts as that
    /// moment, so work observed after it goes first.
    pub observed_at: Option<i64>,
    /// Evidence-selected interpretation of an immutable historical hook input.
    pub hook: HookInterpretation,
    /// An additional role declared by a receiving observation of these bytes.
    pub sidecar: Option<crate::assets::Sidecar>,
}

/// Where a page of [`Reader::pending_chains`] ended: the last input it read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrderKey {
    pub observed_at: Option<i64>,
    pub input: String,
}

/// One page of pending chains, and where the next page starts; `next` is
/// `None` once the catch-up order is exhausted.
#[derive(Debug, Clone, PartialEq)]
pub struct Page {
    pub chains: Vec<PendingChain>,
    pub next: Option<OrderKey>,
}

/// Every chain of the archive by origin and by how it is shown, and the
/// chains pending with their stored bytes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChainCounts {
    pub chains: BTreeMap<(String, ChainStatusName), u64>,
    /// Why the chains shown as `parsing` are pending, counted by origin: never
    /// parsed, parsed under another parser version, or stored further.
    pub pending: BTreeMap<String, BTreeMap<MissingKind, u64>>,
    /// The stored bytes of those chains, by origin and how they are shown;
    /// for a chain that grew, only the part not read yet.
    pub bytes: BTreeMap<(String, ChainStatusName), u64>,
    /// The bytes of the pending chains by origin and why they are pending.
    pub pending_bytes: BTreeMap<String, BTreeMap<MissingKind, u64>>,
}

impl ChainCounts {
    /// Chains by how they are shown, over every origin.
    pub fn by_status(&self) -> BTreeMap<String, u64> {
        let mut counts = BTreeMap::new();
        for ((_, name), n) in &self.chains {
            *counts.entry(name.as_str().to_owned()).or_default() += n;
        }
        counts
    }
}

/// A chain's contribution to the archive's parsed and pending counts.
#[derive(Clone, Copy)]
pub(super) struct ChainCount {
    name: ChainStatusName,
    pending: Option<MissingKind>,
    /// Its stored bytes; for a chain that grew, the part not read yet.
    bytes: u64,
}

impl ChainCount {
    pub(super) fn add(self, counts: &mut ChainCounts, origin: &str) {
        *counts
            .chains
            .entry((origin.to_owned(), self.name))
            .or_default() += 1;
        // Only bytes above zero have entries, so a walk and an update agree.
        if self.bytes > 0 {
            *counts
                .bytes
                .entry((origin.to_owned(), self.name))
                .or_default() += self.bytes;
        }
        if let Some(why) = self.pending {
            *counts
                .pending
                .entry(origin.to_owned())
                .or_default()
                .entry(why)
                .or_default() += 1;
            if self.bytes > 0 {
                *counts
                    .pending_bytes
                    .entry(origin.to_owned())
                    .or_default()
                    .entry(why)
                    .or_default() += self.bytes;
            }
        }
    }

    pub(super) fn remove(self, counts: &mut ChainCounts, origin: &str) {
        fn remove<K: Ord>(counts: &mut BTreeMap<K, u64>, key: &K) {
            let count = counts
                .get_mut(key)
                .expect("each input contributed to the chain counts");
            *count -= 1;
            if *count == 0 {
                counts.remove(key);
            }
        }
        remove(&mut counts.chains, &(origin.to_owned(), self.name));
        // Bytes are a sum, so a removal subtracts and drops zero entries.
        fn subtract<K: Ord>(sums: &mut BTreeMap<K, u64>, key: &K, bytes: u64) {
            if let Some(sum) = sums.get_mut(key) {
                *sum = sum.saturating_sub(bytes);
                if *sum == 0 {
                    sums.remove(key);
                }
            }
        }
        subtract(
            &mut counts.bytes,
            &(origin.to_owned(), self.name),
            self.bytes,
        );
        if let Some(why) = self.pending {
            if let Some(sums) = counts.pending_bytes.get_mut(origin) {
                subtract(sums, &why, self.bytes);
                if sums.is_empty() {
                    counts.pending_bytes.remove(origin);
                }
            }
            let reasons = counts
                .pending
                .get_mut(origin)
                .expect("pending chains have a reason");
            remove(reasons, &why);
            if reasons.is_empty() {
                counts.pending.remove(origin);
            }
        }
    }
}

/// The facts of a chain of `stored` bytes whose origin's parser version is
/// `parser` (`None`: it has no parser).
fn chain_facts(
    stored: u64,
    base: Option<&str>,
    imported: bool,
    original: bool,
    carrier_commit: Option<i64>,
) -> ChainFacts {
    let version = base.map(|base| hook_version(base, original, carrier_commit));
    facts(stored, version.as_deref(), imported)
}

fn facts(stored: u64, parser: Option<&str>, imported: bool) -> ChainFacts {
    ChainFacts {
        not_expanded: None,
        stored,
        parser: parser.map(str::to_owned),
        finished: imported,
    }
}

/// Pure side-file origins still keep non-document inputs without a parser.
fn reads_path(origin: &str, path: Option<&std::path::Path>) -> bool {
    polylogue_sources::origin::by_name(origin).is_none_or(|spec| {
        !spec.documents_only() || path.is_some_and(|path| spec.native_document(path).is_some())
    })
}

fn parser<'a>(versions: &'a [(String, String)], origin: &str) -> Option<&'a str> {
    versions
        .iter()
        .find(|(name, _)| name == origin)
        .map(|(_, version)| version.as_str())
}

/// Read the rest of the cursor's activity time, then seek to each earlier
/// time. At one time the activity index can walk input IDs backwards,
/// including within the final group of inputs with no recorded time.
fn ordered_inputs(
    conn: &Connection,
    after: Option<&OrderKey>,
    inputs: usize,
) -> Result<Vec<(String, Option<i64>)>> {
    let mut page = Vec::new();
    if inputs == 0 {
        return Ok(page);
    }
    let mut observed_at = match after {
        Some(key) => key.observed_at,
        None => conn.value(
            "SELECT observed_at FROM catch_up_order WHERE observed_at IS NOT NULL
             ORDER BY observed_at DESC LIMIT 1",
            [],
        )?,
    };
    let mut after_input = after.map(|key| key.input.as_str());
    while page.len() < inputs {
        let remaining = (inputs - page.len()) as u64;
        let ids: Vec<String> = if let Some(input) = after_input.take() {
            conn.values(
                "SELECT input FROM catch_up_order WHERE observed_at IS ?1 AND input < ?2
                 ORDER BY input DESC LIMIT ?3",
                params![observed_at, input, remaining],
            )?
        } else {
            conn.values(
                "SELECT input FROM catch_up_order WHERE observed_at IS ?1
                 ORDER BY input DESC LIMIT ?2",
                params![observed_at, remaining],
            )?
        };
        page.extend(ids.into_iter().map(|input| (input, observed_at)));
        if page.len() == inputs || observed_at.is_none() {
            break;
        }
        observed_at = conn.value(
            "SELECT observed_at FROM catch_up_order WHERE observed_at < ?1
             ORDER BY observed_at DESC LIMIT 1",
            [observed_at],
        )?;
    }
    Ok(page)
}

impl Reader<'_> {
    /// The exact interpretation applied to a hook chain in this read.
    /// A second import sighting does not change the chosen interpretation.
    pub fn hook_parse_version(&self, input: &str, chain: i64, base: &str) -> Result<String> {
        if chain != 1 {
            return Ok(base.to_owned());
        }
        let (original, carrier): (bool, Option<i64>) = self.conn()?.query_row(
            "SELECT
               EXISTS(SELECT 1 FROM inputs.hook_original_admission WHERE input=?1),
               (SELECT commit_number FROM inputs.hook_carrier_selection WHERE input=?1)",
            [input],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        Ok(hook_version(base, original, carrier).into_owned())
    }

    /// The next `inputs` inputs in catch-up order after `after` (newest
    /// activity first, then input, both descending), with every chain of
    /// theirs that is pending under the parser `versions`: an input's
    /// current chain first, then its older chains. `through` accepts chains
    /// in existence at that inputs commit. The work for those chains uses
    /// their latest facts and parse state in this read. An input with nothing
    /// pending still moves the page on.
    pub fn pending_chains(
        &self,
        versions: &[(String, String)],
        after: Option<&OrderKey>,
        through: u64,
        inputs: usize,
    ) -> Result<Page> {
        let token = self.scope_token();
        let page = ordered_inputs(self.conn()?, after, inputs)?;
        let next = (page.len() == inputs)
            .then(|| page.last().cloned())
            .flatten()
            .map(|(input, observed_at)| OrderKey { observed_at, input });
        let selected: Vec<&str> = page.iter().map(|(input, _)| input.as_str()).collect();
        let chains = self.pending_chains_for(&selected, versions, through)?;
        token.check()?;
        Ok(Page { chains, next })
    }

    /// Inputs whose revisions, extents or observations committed in `(after, through]`,
    /// ordered newest first by `catch_up_order`. Catch-up and the chain counts
    /// use this range to refresh only inputs whose stored facts changed.
    pub fn captured_inputs_between(&self, after: u64, through: u64) -> Result<Vec<String>> {
        if after >= through {
            return Ok(Vec::new());
        }
        let after = i64::try_from(after)
            .map_err(|_| StoreError::internal("inputs commit exceeds SQLite's integer range"))?;
        let through = i64::try_from(through)
            .map_err(|_| StoreError::internal("inputs commit exceeds SQLite's integer range"))?;
        let token = self.scope_token();
        let inputs = self.conn()?.values(
            "WITH touched AS (
                 SELECT r.input FROM inputs.revision r WHERE r.commit_number > ?1 AND r.commit_number <= ?2
                 UNION
                 SELECT e.input FROM inputs.extent e WHERE e.commit_number > ?1 AND e.commit_number <= ?2
                 UNION
                 SELECT o.input FROM inputs.observation o WHERE o.commit_number > ?1 AND o.commit_number <= ?2
                 UNION
                 SELECT h.input FROM inputs.hook_original_admission h WHERE h.commit_number > ?1 AND h.commit_number <= ?2
                 UNION
                 SELECT h.input FROM inputs.hook_carrier_selection h WHERE h.commit_number > ?1 AND h.commit_number <= ?2
             )
             SELECT t.input FROM touched t
             LEFT JOIN catch_up_order w ON w.input = t.input
             ORDER BY w.observed_at DESC, t.input DESC",
            params![after, through],
        )?;
        token.check()?;
        Ok(inputs)
    }

    /// Up to `limit` failed parses and current import refusals, each with
    /// its recorded reason, in no particular order. A failed chain
    /// whose bytes or parser changed since is pending, and is listed until
    /// its new parse replaces the state.
    pub fn failed_chains(&self, limit: usize) -> Result<Vec<FailedChain>> {
        let token = self.scope_token();
        let conn = self.conn()?;
        let failed = conn
            .prepare_cached(
                "SELECT k.id, p.failure_detail,
                    (SELECT o.path_bytes FROM inputs.observation o
                     WHERE o.input = k.id AND o.path_bytes IS NOT NULL
                     ORDER BY o.id DESC LIMIT 1)
                 FROM parse_state p JOIN input_key k ON k.pk = p.input_pk
                 WHERE p.state = 'failed'
                 UNION ALL
                 SELECT r.id, r.not_expanded, r.path_bytes
                 FROM inputs.observation o INDEXED BY observation_not_expanded
                 CROSS JOIN inputs.input_reading r ON r.id = o.input AND r.observation = o.id
                 WHERE o.kind = 'imported' AND json_valid(o.details_json)
                   AND json_extract(o.details_json, '$.import.not_expanded') IS NOT NULL
                 LIMIT ?1",
            )?
            .query_map([limit as i64], |row| {
                Ok(FailedChain {
                    input: row.get(0)?,
                    detail: row.get(1)?,
                    path: row
                        .get::<_, Option<Vec<u8>>>(2)?
                        .map(|bytes| PathBuf::from(std::ffi::OsString::from_vec(bytes))),
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        token.check()?;
        Ok(failed)
    }

    /// The committed bytes of imported bundles, in their original
    /// capture order. Their authored records can be restored without
    /// consulting any particular index's parse state.
    pub fn authored_bundles(&self) -> Result<Vec<(String, i64, u64)>> {
        let token = self.scope_token();
        let conn = self.conn()?;
        let bundles = conn
            .prepare_cached(
                "SELECT i.id, r.chain, r.length FROM inputs.input i
             JOIN inputs.revision r ON r.input=i.id
                AND r.number=(SELECT max(n.number) FROM inputs.revision n WHERE n.input=i.id)
             WHERE i.origin='polylogue-bundle'
             ORDER BY r.commit_number, i.id",
            )?
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        token.check()?;
        Ok(bundles)
    }

    /// Like [`Self::pending_chains`] for a page of known inputs.
    pub fn pending_chains_for(
        &self,
        selected: &[&str],
        versions: &[(String, String)],
        through: u64,
    ) -> Result<Vec<PendingChain>> {
        if selected.is_empty() {
            return Ok(Vec::new());
        }
        let token = self.scope_token();
        let through = i64::try_from(through)
            .map_err(|_| StoreError::internal("inputs commit exceeds SQLite's integer range"))?;
        let mut chains = self
            .chain_rows(selected, through)?
            .into_iter()
            .map(|row| row.into_pending(versions))
            .filter_map(Result::transpose)
            .collect::<Result<Vec<_>>>()?;
        // A later result can add a role to an input whose ordinary
        // interpretation is already complete. Seek only this page of inputs.
        let mut roles = self.conn()?.prepare_cached(
            "SELECT m.input,m.revision,m.sidecar,m.chain,m.length,w.observed_at,w.format
             FROM json_each(?1) ids CROSS JOIN import_member m ON m.input=ids.value
             JOIN inputs.observation o ON o.id=m.observation
             JOIN catch_up_order w ON w.input=m.input
             WHERE m.sidecar IS NOT NULL AND m.body_hash IS NOT NULL AND o.commit_number<=?2
               AND NOT EXISTS(SELECT 1 FROM import_asset_sidecar s
                  WHERE s.input=m.input AND s.revision=m.revision AND s.sidecar=m.sidecar AND s.version=?3)
             GROUP BY m.input,m.revision,m.sidecar
             ORDER BY w.observed_at DESC,m.input DESC,m.revision DESC,m.sidecar"
        )?;
        let mut rows = roles.query(params![
            serde_json::to_string(selected)?,
            through,
            crate::assets::RULES
        ])?;
        while let Some(row) = rows.next()? {
            token.check()?;
            chains.push(PendingChain {
                input: row.get(0)?,
                current: true,
                format: row.get(6)?,
                path: None,
                chain: row.get(3)?,
                imported: true,
                stored: row.get(4)?,
                state: ChainState::Unparsed,
                parse_from: 0,
                observed_at: row.get(5)?,
                hook: HookInterpretation::Ordinary,
                sidecar: Some(crate::assets::Sidecar {
                    revision: row.get(1)?,
                    kind: row.get(2)?,
                }),
            });
        }
        token.check()?;
        Ok(chains)
    }

    /// Current facts and parse state of each accepted chain, in catch-up order.
    fn chain_rows(&self, selected: &[&str], through: i64) -> Result<Vec<ChainRow>> {
        if selected.is_empty() {
            return Ok(Vec::new());
        }
        let token = self.scope_token();
        let state = crate::parse_state::PLANNED_COLUMNS;
        let sql = format!(
            "WITH chosen AS MATERIALIZED (SELECT value AS input FROM json_each(?1)),
             revisions AS MATERIALIZED (
                 SELECT r.input, r.chain, r.number, r.length, r.kind, r.commit_number, r.seen_at
                 FROM chosen CROSS JOIN inputs.revision r ON r.input = chosen.input
             ),
             observations AS MATERIALIZED (
                 SELECT o.input, o.path_bytes, o.id,
                     o.seen_at
                 FROM chosen CROSS JOIN inputs.observation o ON o.input = chosen.input
             ),
             -- When the input was last read or looked at.
             seen AS MATERIALIZED (
                 SELECT input, max(seen_at) AS seen_at FROM (
                     SELECT input, seen_at FROM revisions
                     UNION ALL SELECT input, seen_at FROM observations
                 ) GROUP BY input
             ),
             -- SQLite takes bare columns from the row holding the one max().
             latest AS MATERIALIZED (
                 SELECT input, chain AS current_chain, max(number) AS number,
                     count(*) FILTER (WHERE kind = 'imported') > 0 AS imported
                 FROM revisions GROUP BY input
             ),
             chains AS (
                 SELECT input, chain, length, commit_number, max(number) AS number
                 FROM revisions GROUP BY input, chain
                 HAVING count(*) FILTER (WHERE commit_number <= ?2) > 0
             ),
             first_paths AS MATERIALIZED (
                 SELECT input, path_bytes, min(id) AS observation FROM observations GROUP BY input
             )
             SELECT c.input, c.chain, c.length, s.current_chain = c.chain, s.imported,
                 i.format,
                 CASE WHEN h.input IS NOT NULL OR carrier.input IS NOT NULL THEN (
                     SELECT o.path_bytes FROM inputs.observation o
                     WHERE o.input=c.input AND o.commit_number<=c.commit_number
                     ORDER BY o.commit_number DESC, o.id DESC LIMIT 1
                 ) ELSE COALESCE(i.path_bytes, fp.path_bytes) END,
                 CASE WHEN w.observed_at > se.seen_at THEN se.seen_at ELSE w.observed_at END,
                 h.input IS NOT NULL, carrier.commit_number, carrier.excluded_ranges,
                 {state}
             FROM chains c JOIN inputs.input_reading i ON i.id = c.input
             JOIN latest s ON s.input = c.input
             LEFT JOIN catch_up_order w ON w.input = c.input
             LEFT JOIN seen se ON se.input = c.input
             LEFT JOIN first_paths fp ON fp.input = c.input
             LEFT JOIN inputs.hook_original_admission h ON h.input=c.input AND c.chain=1 AND h.commit_number<=?2
             LEFT JOIN inputs.hook_carrier_selection carrier ON carrier.input=c.input AND c.chain=1 AND carrier.commit_number<=?2
             LEFT JOIN input_key ir ON ir.id = c.input
             LEFT JOIN parse_state p ON p.input_pk = ir.pk AND p.chain = c.chain
             WHERE c.length > 0
             ORDER BY w.observed_at DESC, c.input DESC, s.current_chain = c.chain DESC, c.chain DESC"
        );
        let conn = self.conn()?;
        let mut statement = conn.prepare_cached(&sql)?;
        let selected = serde_json::to_string(selected)?;
        let mut rows = statement.query(params![selected, through])?;
        let mut found = Vec::new();
        while let Some(row) = rows.next()? {
            token.check()?;
            let path_bytes: Option<Vec<u8>> = row.get(6)?;
            found.push(ChainRow {
                input: row.get(0)?,
                chain: row.get(1)?,
                stored: row.get(2)?,
                current: row.get(3)?,
                imported: row.get(4)?,
                format: row.get(5)?,
                path: path_bytes.map(|bytes| std::ffi::OsString::from_vec(bytes).into()),
                observed_at: row.get(7)?,
                historical_original: row.get(8)?,
                carrier_commit: row.get(9)?,
                excluded_ranges: row.get(10)?,
                state: crate::parse_state::ParseStateRow::planned(row, 11)?,
            });
        }
        token.check()?;
        Ok(found)
    }

    /// Every chain of the archive counted by origin and status, judged
    /// against the origins' parser versions in `contracts`.
    pub fn chain_counts(&self, contracts: &[ParserContract]) -> Result<ChainCounts> {
        let mut counts = ChainCounts::default();
        self.visit_counts(contracts, None, |_, origin, count| {
            count.add(&mut counts, &origin)
        })?;
        Ok(counts)
    }

    pub(super) fn visit_counts(
        &self,
        contracts: &[ParserContract],
        inputs: Option<&[String]>,
        mut found: impl FnMut(String, String, ChainCount),
    ) -> Result<()> {
        let token = self.scope_token();
        let mut parsers = HashMap::new();
        for contract in contracts {
            parsers.entry(contract.origin()).or_insert(match contract {
                ParserContract::Expected { version, .. } => Some(version.as_str()),
                _ => None,
            });
        }

        // Keeping revisions in
        // number order lets one input's chains take their latest lengths
        // without sorting every chain in the archive. CROSS JOIN keeps the
        // selected-input walk on revision's (input, number) primary key.
        let selected = inputs.map(serde_json::to_string).transpose()?;
        let revisions_where = if selected.is_some() {
            "WHERE r.input IN (SELECT value FROM json_each(?1))"
        } else {
            ""
        };
        let state = crate::parse_state::PLANNED_COLUMNS;
        let selective = serde_json::to_string(
            &contracts
                .iter()
                .map(ParserContract::origin)
                .filter(|name| {
                    polylogue_sources::origin::by_name(name)
                        .is_some_and(|spec| spec.documents_only())
                })
                .collect::<Vec<_>>(),
        )?;
        let revisions_sql = format!(
            "SELECT r.input, r.chain, r.length, i.format, h.input IS NOT NULL,
                    hcs.commit_number, r.kind = 'imported', i.not_expanded,
                    CASE WHEN i.format IN (SELECT value FROM json_each(?2))
                     THEN COALESCE(i.path_bytes,(SELECT o.path_bytes FROM inputs.observation o
                          WHERE o.input=r.input ORDER BY o.id LIMIT 1)) END,
                    {state}
             FROM inputs.revision r
             CROSS JOIN inputs.input_reading i ON i.id = r.input
             LEFT JOIN inputs.hook_original_admission h ON h.input=r.input AND r.chain=1
             LEFT JOIN inputs.hook_carrier_selection hcs ON hcs.input=r.input AND r.chain=1
             LEFT JOIN input_key ir ON ir.id = r.input
             LEFT JOIN parse_state p ON p.input_pk = ir.pk AND p.chain = r.chain
             {revisions_where}
             ORDER BY r.input, r.number"
        );
        let conn = self.conn()?;
        let mut revisions = conn.prepare_cached(&revisions_sql)?;
        let mut rows = revisions.query(rusqlite::params![selected, selective])?;
        let mut current: Option<CountedInput> = None;
        while let Some(row) = rows.next()? {
            token.check()?;
            let input: String = row.get(0)?;
            if current.as_ref().is_none_or(|current| current.id != input) {
                if let Some(previous) = current.take() {
                    previous.count(&parsers, &mut found);
                }
                let origin: String = row.get(3)?;
                let path = row
                    .get::<_, Option<Vec<u8>>>(8)?
                    .map(|bytes| PathBuf::from(std::ffi::OsString::from_vec(bytes)));
                let reads = reads_path(&origin, path.as_deref());
                current = Some(CountedInput {
                    id: input,
                    reads,
                    origin,
                    not_expanded: row.get(7)?,
                    imported: false,
                    chains: BTreeMap::new(),
                });
            }
            let current = current.as_mut().expect("a revision has an input");
            current.imported |= row.get::<_, bool>(6)?;
            let chain = row.get(1)?;
            let stored = row.get(2)?;
            match current.chains.entry(chain) {
                std::collections::btree_map::Entry::Occupied(mut chain) => {
                    // Revision numbers, not lengths or chain numbers, decide
                    // which stored length a later rewrite leaves behind.
                    chain.get_mut().stored = stored;
                }
                std::collections::btree_map::Entry::Vacant(chain) => {
                    chain.insert(CountedChain {
                        stored,
                        original: row.get(4)?,
                        carrier_commit: row.get(5)?,
                        state: crate::parse_state::ParseStateRow::planned(row, 9)?,
                    });
                }
            }
        }
        if let Some(current) = current {
            current.count(&parsers, &mut found);
        }
        token.check()
    }
}

/// One input's latest chain lengths and their states in the reader's snapshot.
struct CountedInput {
    reads: bool,
    id: String,
    not_expanded: Option<String>,
    origin: String,
    imported: bool,
    chains: BTreeMap<i64, CountedChain>,
}

struct CountedChain {
    stored: u64,
    original: bool,
    carrier_commit: Option<i64>,
    state: ChainState<()>,
}

impl CountedInput {
    fn count(
        self,
        parsers: &HashMap<&str, Option<&str>>,
        found: &mut impl FnMut(String, String, ChainCount),
    ) {
        let base = parsers
            .get(self.origin.as_str())
            .copied()
            .flatten()
            .filter(|_| self.reads);
        for CountedChain {
            stored,
            original,
            carrier_commit,
            state,
        } in self.chains.into_values()
        {
            let mut facts = chain_facts(stored, base, self.imported, original, carrier_commit);
            facts.not_expanded = self.not_expanded.clone();
            let parser = facts.parser.as_deref();
            let name = status(&state, &facts).name();
            let pending = (name == ChainStatusName::Parsing).then(|| match state.version() {
                None => MissingKind::FilesNotRead,
                Some(version) if parser != Some(version) => MissingKind::FilesReadAgain,
                Some(_) => MissingKind::NewLinesNotRead,
            });
            let bytes = if pending == Some(MissingKind::NewLinesNotRead) {
                stored.saturating_sub(state.parsed_to())
            } else {
                stored
            };
            found(
                self.id.clone(),
                self.origin.clone(),
                ChainCount {
                    name,
                    pending,
                    bytes,
                },
            );
        }
    }
}

/// One chain as [`Reader::chain_rows`] reads it.
struct ChainRow {
    input: String,
    chain: i64,
    stored: u64,
    current: bool,
    imported: bool,
    format: String,
    path: Option<PathBuf>,
    observed_at: Option<i64>,
    state: ChainState<()>,
    historical_original: bool,
    carrier_commit: Option<i64>,
    excluded_ranges: Option<String>,
}

impl ChainRow {
    fn into_pending(self, versions: &[(String, String)]) -> Result<Option<PendingChain>> {
        let facts = chain_facts(
            self.stored,
            parser(versions, &self.format)
                .filter(|_| reads_path(&self.format, self.path.as_deref())),
            self.imported,
            self.historical_original,
            self.carrier_commit,
        );
        let parse_from = match parse_need(&self.state, &facts) {
            ParseNeed::Extend { from } => from,
            ParseNeed::Whole => 0,
            ParseNeed::No => return Ok(None),
        };
        let hook = match (
            self.historical_original,
            self.carrier_commit,
            self.excluded_ranges,
        ) {
            (true, None, None) => HookInterpretation::Original,
            (false, Some(commit), Some(ranges)) => HookInterpretation::Carrier {
                commit,
                excluded: serde_json::from_str::<Vec<[u64; 2]>>(&ranges)?.into(),
            },
            (false, None, None) => HookInterpretation::Ordinary,
            _ => return Err(StoreError::stored_data("conflicting hook interpretations")),
        };
        Ok(Some(PendingChain {
            input: self.input,
            current: self.current,
            format: self.format,
            path: self.path,
            chain: self.chain,
            imported: self.imported,
            stored: self.stored,
            state: self.state,
            parse_from,
            observed_at: self.observed_at,
            hook,
            sidecar: None,
        }))
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod chain_counts_tests;
