//! Revision chains whose index lags their stored bytes: what catch-up
//! parses again from the archive, for watched and imported inputs alike,
//! page by page in `catch_up_order` (newest activity first). One query
//! joins the archive's chains with their `parse_state` rows, and the
//! model's [`due`] judges each; nothing here decides by itself whether a
//! chain is caught up.
use super::*;
use polylogue_model::chain::{
    ChainFacts, ChainState, ChainStatusName, ParseNeed, parse_need, status,
};
use polylogue_model::missing::MissingKind;

/// One revision chain the index has not parsed to its stored length or
/// under its parser's version, in catch-up order.
#[derive(Debug, Clone, PartialEq)]
pub struct PendingChain {
    pub input: String,
    /// The chain holds the input's latest revision.
    pub current: bool,
    /// The selected parser format and recorded path, independent of local discovery.
    pub source: StoredSource,
    pub chain: i64,
    /// The chain's bytes came in through `polylogue import`.
    pub imported: bool,
    /// The chain's stored length.
    pub stored: u64,
    /// Its state; a kept parser state is read as present only
    /// ([`Reader::chain_state`] reads it whole).
    pub state: ChainState,
    /// What the chain needs ([`due`]); never [`Due::No`].
    pub pending: ParseNeed,
    /// The input's latest activity (Unix ms) that orders catch-up; `None`
    /// when unknown, which sorts after every known time.
    pub observed_at: Option<i64>,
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredSource {
    pub format: String,
    /// The path the parser reads the bytes as, never a file to open.
    pub path: Option<String>,
    /// The path's raw bytes from the same observation, when recorded.
    /// This is a parser hint, never permission to reopen a source file.
    pub path_bytes: Option<Vec<u8>>,
}

/// Every chain of the archive by origin and by how it is shown, and the
/// chains pending with their stored bytes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChainCensus {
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

impl ChainCensus {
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
    pub(super) fn add(self, census: &mut ChainCensus, origin: &str) {
        *census
            .chains
            .entry((origin.to_owned(), self.name))
            .or_default() += 1;
        // Only bytes above zero have entries, so a walk and an update agree.
        if self.bytes > 0 {
            *census
                .bytes
                .entry((origin.to_owned(), self.name))
                .or_default() += self.bytes;
        }
        if let Some(why) = self.pending {
            *census
                .pending
                .entry(origin.to_owned())
                .or_default()
                .entry(why)
                .or_default() += 1;
            if self.bytes > 0 {
                *census
                    .pending_bytes
                    .entry(origin.to_owned())
                    .or_default()
                    .entry(why)
                    .or_default() += self.bytes;
            }
        }
    }

    pub(super) fn remove(self, census: &mut ChainCensus, origin: &str) {
        fn remove<K: Ord>(counts: &mut BTreeMap<K, u64>, key: &K) {
            let count = counts
                .get_mut(key)
                .expect("each input contributed to the census");
            *count -= 1;
            if *count == 0 {
                counts.remove(key);
            }
        }
        remove(&mut census.chains, &(origin.to_owned(), self.name));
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
            &mut census.bytes,
            &(origin.to_owned(), self.name),
            self.bytes,
        );
        if let Some(why) = self.pending {
            if let Some(sums) = census.pending_bytes.get_mut(origin) {
                subtract(sums, &why, self.bytes);
                if sums.is_empty() {
                    census.pending_bytes.remove(origin);
                }
            }
            let reasons = census
                .pending
                .get_mut(origin)
                .expect("pending chains have a reason");
            remove(reasons, &why);
            if reasons.is_empty() {
                census.pending.remove(origin);
            }
        }
    }
}

/// The facts of a chain of `stored` bytes whose origin's parser version is
/// `parser` (`None`: it has no parser).
fn facts(stored: u64, parser: Option<&str>, imported: bool) -> ChainFacts {
    ChainFacts {
        stored,
        repeated_by: None,
        own_from: 0,
        parser: parser.map(str::to_owned),
        finished: imported,
    }
}

fn parser<'a>(versions: &'a [(String, String)], origin: &str) -> Option<&'a str> {
    versions
        .iter()
        .find(|(name, _)| name == origin)
        .map(|(_, version)| version.as_str())
}

/// Each chain of the revisions `revisions` (a table or subquery) with its
/// length: that of its latest revision among them, the rule of
/// [`crate::source::chain_length`] over a set of revisions (a sweep's are
/// bounded by its inputs commit). SQLite reads a bare column from the row
/// that holds `max(number)`.
fn latest_lengths(revisions: &str) -> String {
    format!(
        "SELECT input, chain, length FROM
         (SELECT input, chain, length, max(number) FROM {revisions} GROUP BY input, chain)"
    )
}

fn import_formats(observations: &str) -> String {
    use crate::source::{IMPORT_FORMAT, IMPORT_FORMAT_ORDER, STATES_IMPORT_FORMAT};
    format!(
        "SELECT o.input, o.path_bytes, {IMPORT_FORMAT} AS format,
            row_number() OVER (PARTITION BY o.input ORDER BY {IMPORT_FORMAT_ORDER}) AS choice
        FROM {observations} o WHERE {STATES_IMPORT_FORMAT}"
    )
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
    /// The next `inputs` inputs in catch-up order after `after` (newest
    /// activity first, then input, both descending), with every chain of
    /// theirs that is pending under the parser `versions`: an input's
    /// current chain first, then its older chains. Only archive rows
    /// committed through inputs commit `through` count, so one sweep sees
    /// one population. An input with nothing pending still moves the page
    /// on (docs/architecture.md, catch-up).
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
        let through = i64::try_from(through)
            .map_err(|_| StoreError::internal("inputs commit exceeds SQLite's integer range"))?;
        let chains = self
            .chain_rows(&selected, Some(through))?
            .into_iter()
            .filter_map(|row| row.into_pending(versions))
            .collect();
        token.check()?;
        Ok(Page { chains, next })
    }

    /// Up to two recent inputs per supported stored format, one turn per
    /// format before its second. This precedes the ordinary ordered sweep
    /// on an empty index. The sweep still checks every pending chain.
    pub fn first_inputs_by_format(&self, versions: &[(String, String)]) -> Result<Vec<String>> {
        let conn = self.conn()?;
        let Some(newest) =
            conn.scalar::<Option<i64>>("SELECT max(observed_at) FROM catch_up_order", [])?
        else {
            return Ok(Vec::new());
        };
        let mut inputs = Vec::new();
        let mut statement = conn.prepare_cached(
            "SELECT input, observed_at FROM catch_up_order
             WHERE format=?1 AND observed_at >= ?2
             ORDER BY observed_at DESC, input LIMIT 2",
        )?;
        let cutoff = newest.saturating_sub(7 * 86_400_000);
        for (format, _) in versions {
            let rows = statement.query_map(params![format, cutoff], |row| {
                <(String, i64)>::try_from(row)
            })?;
            for (turn, row) in rows.enumerate() {
                let (input, at) = row?;
                inputs.push((turn, std::cmp::Reverse(at), input));
            }
        }
        inputs.sort_unstable();
        Ok(inputs.into_iter().map(|(_, _, input)| input).collect())
    }

    /// One chain, if it is pending under the parser `versions`: the live
    /// queue and import members ask for the chain they just stored.
    pub fn pending_chain(
        &self,
        input: &str,
        chain: i64,
        versions: &[(String, String)],
    ) -> Result<Option<PendingChain>> {
        Ok(self
            .chain_rows(&[input], None)?
            .into_iter()
            .find(|row| row.chain == chain)
            .and_then(|row| row.into_pending(versions)))
    }

    /// Refresh the admitted chains of a catch-up page at this reader's position.
    /// Keep the page's order and membership even when newer inputs or chains
    /// have arrived. Chains that have since caught up drop out.
    pub fn refresh_pending_chains(
        &self,
        admitted: &[PendingChain],
        versions: &[(String, String)],
    ) -> Result<Vec<PendingChain>> {
        let mut selected = admitted
            .iter()
            .map(|chain| chain.input.as_str())
            .collect::<Vec<_>>();
        selected.sort_unstable();
        selected.dedup();
        let mut current = HashMap::<String, HashMap<i64, PendingChain>>::new();
        for row in self.chain_rows(&selected, None)? {
            if let Some(chain) = row.into_pending(versions) {
                current
                    .entry(chain.input.clone())
                    .or_default()
                    .insert(chain.chain, chain);
            }
        }
        Ok(admitted
            .iter()
            .filter_map(|chain| current.get_mut(&chain.input)?.remove(&chain.chain))
            .collect())
    }

    /// Inputs whose revisions or observations committed in `(after, through]`,
    /// ordered newest first by `catch_up_order`. An incremental catch-up sweep
    /// checks only these inputs instead of walking the whole archive.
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
                 SELECT o.input FROM inputs.observation o WHERE o.commit_number > ?1 AND o.commit_number <= ?2
             )
             SELECT t.input FROM touched t
             LEFT JOIN catch_up_order w ON w.input = t.input
             ORDER BY w.observed_at DESC, t.input DESC",
            params![after, through],
        )?;
        token.check()?;
        Ok(inputs)
    }

    /// Pending chains of `selected` inputs through `through`, under `versions`,
    /// in catch-up order.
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
        let chains = self
            .chain_rows(selected, Some(through))?
            .into_iter()
            .filter_map(|row| row.into_pending(versions))
            .collect();
        token.check()?;
        Ok(chains)
    }

    /// Every chain of `selected` with its parse state, in catch-up order;
    /// with `through`, only archive rows committed through that inputs
    /// commit.
    fn chain_rows(&self, selected: &[&str], through: Option<i64>) -> Result<Vec<ChainRow>> {
        if selected.is_empty() {
            return Ok(Vec::new());
        }
        let token = self.scope_token();
        let bound = |column: &str| match through {
            Some(_) => format!(" AND {column} <= ?2"),
            None => String::new(),
        };
        let (revisions, extents, observations) = (
            bound("r.commit_number"),
            bound("e.commit_number"),
            bound("o.commit_number"),
        );
        let formats = import_formats("observations");
        let latest = latest_lengths("revisions");
        let state = crate::parse_state::PLANNED_COLUMNS;
        let sql = format!(
            "WITH chosen AS MATERIALIZED (SELECT value AS input FROM json_each(?1)),
             revisions AS MATERIALIZED (
                 SELECT r.* FROM chosen CROSS JOIN inputs.revision r ON r.input = chosen.input
                 WHERE 1{revisions}
             ),
             observations AS MATERIALIZED (
                 SELECT o.* FROM chosen CROSS JOIN inputs.observation o ON o.input = chosen.input
                 WHERE 1{observations}
             ),
             -- One row per input each, so every chain row below joins them
             -- by input without scanning the input's history again. A bare
             -- column comes from the row holding the one max().
             latest AS MATERIALIZED (
                 SELECT input, chain AS current_chain, max(number) AS number
                 FROM revisions GROUP BY input
             ),
             imports AS MATERIALIZED (
                 SELECT input, max(kind = 'imported') AS imported FROM revisions GROUP BY input
             ),
             -- Another chunk of the same read extends a revision in place
             -- without moving its commit: a chain is as long as the extents
             -- committed through the bound.
             extents AS (
                 SELECT e.input, e.chain, max(e.chain_offset + e.length) AS length
                 FROM chosen CROSS JOIN inputs.extent e ON e.input = chosen.input
                 WHERE 1{extents} GROUP BY e.input, e.chain
             ),
             chains AS (
                 SELECT c.input, c.chain, min(c.length, coalesce(x.length, c.length)) AS length
                 FROM ({latest}) c
                 LEFT JOIN extents x USING (input, chain)
             ),
             first_paths AS MATERIALIZED (
                 SELECT input, path_bytes, min(id) AS observation FROM observations GROUP BY input
             ),
             formats AS MATERIALIZED (
                 SELECT input, format, path_bytes FROM ({formats}) WHERE choice = 1
             )
             SELECT c.input, c.chain, c.length, s.current_chain = c.chain, m.imported,
                 COALESCE(f.format, i.origin), COALESCE(f.path_bytes, fp.path_bytes), w.observed_at,
                 {state}
             FROM chains c JOIN inputs.input i ON i.id = c.input
             JOIN latest s ON s.input = c.input
             JOIN imports m ON m.input = c.input
             LEFT JOIN catch_up_order w ON w.input = c.input
             LEFT JOIN formats f ON f.input = c.input
             LEFT JOIN first_paths fp ON fp.input = c.input
             LEFT JOIN input_key ir ON ir.id = c.input
             LEFT JOIN parse_state p ON p.input_pk = ir.pk AND p.chain = c.chain
             WHERE c.length > 0
             ORDER BY w.observed_at DESC, c.input DESC, s.current_chain = c.chain DESC, c.chain DESC"
        );
        let conn = self.conn()?;
        let mut statement = conn.prepare_cached(&sql)?;
        let selected = serde_json::to_string(selected)?;
        let mut rows = match through {
            Some(through) => statement.query(params![selected, through])?,
            None => statement.query(params![selected])?,
        };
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
                source: StoredSource {
                    format: row.get(5)?,
                    path: path_bytes
                        .as_deref()
                        .map(|bytes| String::from_utf8_lossy(bytes).into_owned()),
                    path_bytes,
                },
                observed_at: row.get(7)?,
                state: crate::parse_state::ParseStateRow::planned(row, 8)?,
            });
        }
        token.check()?;
        Ok(found)
    }

    /// Every chain of the archive counted by origin and status, judged
    /// against the origins' parser versions in `contracts`.
    pub fn chain_census(&self, contracts: &[ParserContract]) -> Result<ChainCensus> {
        let mut census = ChainCensus::default();
        self.visit_census(contracts, None, |_, origin, count| {
            count.add(&mut census, &origin)
        })?;
        Ok(census)
    }

    /// Captures change chain lengths and can replace the parser declaration
    /// chosen for an input. A SQLite export's row stream changes the original
    /// container's declaration as well as its own. Both links and observations
    /// are committed together with the child's newly assigned observation ID.
    pub(super) fn captured_inputs(&self, after: i64, through: i64) -> Result<Vec<String>> {
        if after == through {
            return Ok(Vec::new());
        }
        self.conn()?.values(
            "SELECT r.input FROM inputs.revision r WHERE r.commit_number > ?1 AND r.commit_number <= ?2
             UNION SELECT o.input FROM inputs.observation o WHERE o.commit_number > ?1 AND o.commit_number <= ?2",
            params![after, through],
        )
    }

    pub(super) fn visit_census(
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

        // Both walks follow existing input indexes. Keeping revisions in
        // number order lets one input's chains take their latest lengths
        // without sorting every chain in the archive. CROSS JOIN keeps the
        // selected-input walk on revision's (input, number) primary key.
        let selected = inputs.map(serde_json::to_string).transpose()?;
        let revisions_where = if selected.is_some() {
            "WHERE r.input IN (SELECT value FROM json_each(?1))"
        } else {
            ""
        };
        let formats_where = if selected.is_some() {
            "AND o.input IN (SELECT value FROM json_each(?1))"
        } else {
            ""
        };
        let state = crate::parse_state::PLANNED_COLUMNS;
        let revisions_sql = format!(
            "SELECT r.input, r.chain, r.length, i.origin, {state}
             FROM inputs.revision r
             CROSS JOIN inputs.input i ON i.id = r.input
             LEFT JOIN input_key ir ON ir.id = r.input
             LEFT JOIN parse_state p ON p.input_pk = ir.pk AND p.chain = r.chain
             {revisions_where}
             ORDER BY r.input, r.number"
        );
        let formats_sql = format!(
            "SELECT o.input, {}, o.commit_number, o.id
             FROM inputs.observation o
             WHERE {} {formats_where}
             ORDER BY o.input",
            crate::source::IMPORT_FORMAT,
            crate::source::STATES_IMPORT_FORMAT,
        );
        let conn = self.conn()?;
        let mut revisions = conn.prepare_cached(&revisions_sql)?;
        let mut formats = conn.prepare_cached(&formats_sql)?;
        let mut rows = match &selected {
            Some(ids) => revisions.query([ids])?,
            None => revisions.query([])?,
        };
        let mut format_rows = match &selected {
            Some(ids) => formats.query([ids])?,
            None => formats.query([])?,
        };
        let mut next_format = format_rows.next()?.map(CensusFormat::read).transpose()?;
        let mut current: Option<CensusInput> = None;
        while let Some(row) = rows.next()? {
            token.check()?;
            let input: String = row.get(0)?;
            if current.as_ref().is_none_or(|current| current.id != input) {
                if let Some(previous) = current.take() {
                    previous.count(&parsers, &mut found);
                }
                // Only the winning format is held. An input with a long
                // observation history does not need a sort or a history map.
                let mut preferred: Option<CensusFormat> = None;
                while next_format
                    .as_ref()
                    .is_some_and(|format| format.input.as_str() <= input.as_str())
                {
                    token.check()?;
                    let format = next_format.take().expect("format was present");
                    if format.input == input
                        && preferred.as_ref().is_none_or(|held| format.precedes(held))
                    {
                        preferred = Some(format);
                    }
                    next_format = format_rows.next()?.map(CensusFormat::read).transpose()?;
                }
                let own: String = row.get(3)?;
                current = Some(CensusInput {
                    id: input,
                    origin: preferred.map_or(own, |format| format.origin),
                    chains: BTreeMap::new(),
                });
            }
            let current = current.as_mut().expect("a revision has an input");
            let chain = row.get(1)?;
            let stored = row.get(2)?;
            match current.chains.entry(chain) {
                std::collections::btree_map::Entry::Occupied(mut chain) => {
                    // Revision numbers, not lengths or chain numbers, decide
                    // which stored length a later rewrite leaves behind.
                    chain.get_mut().0 = stored;
                }
                std::collections::btree_map::Entry::Vacant(chain) => {
                    chain.insert((stored, crate::parse_state::ParseStateRow::planned(row, 4)?));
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
struct CensusInput {
    id: String,
    origin: String,
    chains: BTreeMap<i64, (u64, ChainState)>,
}

impl CensusInput {
    fn count(
        self,
        parsers: &HashMap<&str, Option<&str>>,
        found: &mut impl FnMut(String, String, ChainCount),
    ) {
        let parser = parsers.get(self.origin.as_str()).copied().flatten();
        for (stored, state) in self.chains.into_values() {
            let name = status(&state, &facts(stored, parser, false)).name();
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

/// A declared import format, read in input order from observation_imported.
struct CensusFormat {
    input: String,
    origin: String,
    commit: i64,
    id: String,
}

impl CensusFormat {
    fn read(row: &rusqlite::Row<'_>) -> Result<Self> {
        Ok(Self {
            input: row.get(0)?,
            origin: row.get(1)?,
            commit: row.get(2)?,
            id: row.get(3)?,
        })
    }

    /// The same precedence as source::IMPORT_FORMAT_ORDER: a parser format
    /// before the kept export file, then the latest commit and observation.
    fn precedes(&self, other: &Self) -> bool {
        (self.origin != "export-file", self.commit, &self.id)
            > (other.origin != "export-file", other.commit, &other.id)
    }
}

/// One chain as [`Reader::chain_rows`] reads it.
struct ChainRow {
    input: String,
    chain: i64,
    stored: u64,
    current: bool,
    imported: bool,
    source: StoredSource,
    observed_at: Option<i64>,
    state: ChainState,
}

impl ChainRow {
    fn into_pending(self, versions: &[(String, String)]) -> Option<PendingChain> {
        let pending = parse_need(
            &self.state,
            &facts(
                self.stored,
                parser(versions, &self.source.format),
                self.imported,
            ),
        );
        (pending != ParseNeed::No).then_some(PendingChain {
            input: self.input,
            current: self.current,
            source: self.source,
            chain: self.chain,
            imported: self.imported,
            stored: self.stored,
            state: self.state,
            pending,
            observed_at: self.observed_at,
        })
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod census_tests;
