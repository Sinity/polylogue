//! Revision chains whose index lags their stored bytes: what catch-up
//! parses again from the archive, for watched and imported inputs alike,
//! page by page in `catch_up_order` (newest activity first). One query
//! joins the archive's chains with their `parse_state` rows, and the
//! model's [`due`] judges each; nothing here decides by itself whether a
//! chain is caught up.
use super::*;
use polylogue_model::chain::{ChainFacts, ChainState, ChainStatusName, Due, due, status};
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
    pub pending: Due,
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
/// chains due with their stored bytes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChainCensus {
    pub chains: BTreeMap<(String, ChainStatusName), u64>,
    /// Why the chains shown as `parsing` are due, counted by origin: never
    /// parsed, parsed under another parser version, or stored further.
    pub behind: BTreeMap<String, BTreeMap<MissingKind, u64>>,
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
    behind: Option<MissingKind>,
}

impl ChainCount {
    pub(super) fn add(self, census: &mut ChainCensus, origin: &str) {
        *census
            .chains
            .entry((origin.to_owned(), self.name))
            .or_default() += 1;
        if let Some(why) = self.behind {
            *census
                .behind
                .entry(origin.to_owned())
                .or_default()
                .entry(why)
                .or_default() += 1;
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
        if let Some(why) = self.behind {
            let reasons = census
                .behind
                .get_mut(origin)
                .expect("pending chains have a reason");
            remove(reasons, &why);
            if reasons.is_empty() {
                census.behind.remove(origin);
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

fn import_formats(observations: &str) -> String {
    use crate::source::{IMPORT_FORMAT, IMPORT_FORMAT_ORDER, STATES_IMPORT_FORMAT};
    format!(
        "SELECT o.input, o.path_bytes, {IMPORT_FORMAT} AS format,
            row_number() OVER (PARTITION BY o.input ORDER BY {IMPORT_FORMAT_ORDER}) AS choice
        FROM {observations} o WHERE {STATES_IMPORT_FORMAT}"
    )
}

impl Reader<'_> {
    /// Bytes the newest readable chains hold and their committed parser positions.
    pub fn newest_parse_bytes(&self, versions: &[(String, String)]) -> Result<(u64, u64)> {
        let token = self.scope_token();
        let database = crate::source::database_original("c.input");
        let format = crate::source::parse_format("i.id", "i.origin");
        let progress = self.conn()?.query_row(
            &format!(
                "WITH latest AS (
                 SELECT input,max(number) AS number FROM inputs.revision GROUP BY input
             ), newest AS (
                 SELECT r.input,r.chain,
                     (SELECT max(s.length) FROM inputs.revision s
                      WHERE s.input=r.input AND s.chain=r.chain) AS length
                 FROM latest l JOIN inputs.revision r ON r.input=l.input AND r.number=l.number
             ), formats AS (
                 SELECT i.id,{format} AS format FROM inputs.input i
             )
             SELECT coalesce(sum(c.length),0),coalesce(sum(
                 CASE WHEN p.parser_version=json_extract(e.value,'$[1]')
                      THEN min(c.length,p.parsed_length) ELSE 0 END),0)
             FROM newest c JOIN formats f ON f.id=c.input
             JOIN json_each(?1) e ON json_extract(e.value,'$[0]')=f.format
             LEFT JOIN input_key i ON i.id=c.input
             LEFT JOIN parse_state p ON p.input_pk=i.pk AND p.chain=c.chain
             WHERE NOT {database}"
            ),
            [serde_json::to_string(versions)?],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        token.check()?;
        Ok(progress)
    }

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
        // A NULL activity sorts after every known one; the keyset is
        // spelled out so the order's index can seek to it.
        let position = match after {
            None => "1",
            Some(OrderKey {
                observed_at: Some(_),
                ..
            }) => "(observed_at < ?1 OR (observed_at = ?1 AND input < ?2) OR observed_at IS NULL)",
            Some(OrderKey {
                observed_at: None, ..
            }) => "observed_at IS NULL AND input < ?2",
        };
        let page: Vec<(String, Option<i64>)> = self
            .conn()?
            .prepare_cached(&format!(
                "SELECT input, observed_at FROM catch_up_order WHERE {position}
                 ORDER BY observed_at DESC, input DESC LIMIT ?3"
            ))?
            .query_map(
                params![
                    after.and_then(|key| key.observed_at),
                    after.map(|key| key.input.as_str()),
                    inputs as u64
                ],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?
            .collect::<rusqlite::Result<_>>()?;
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
        let database = match through {
            Some(_) => crate::source::database_original_from(
                "c.input",
                "(SELECT * FROM inputs.observation WHERE commit_number <= ?2)",
            ),
            None => crate::source::database_original("c.input"),
        };
        let formats = import_formats("observations");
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
             latest AS (
                 SELECT input, max(number) AS number, max(kind = 'imported') AS imported
                 FROM revisions GROUP BY input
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
                 FROM (SELECT input, chain, max(length) AS length FROM revisions GROUP BY input, chain) c
                 LEFT JOIN extents x USING (input, chain)
             ),
             first_paths AS (SELECT input, min(id) AS observation FROM observations GROUP BY input),
             formats AS ({formats})
             SELECT c.input, c.chain, c.length, l.chain = c.chain, s.imported,
                 COALESCE(f.format, i.origin), COALESCE(f.path_bytes, o.path_bytes), w.observed_at,
                 {state}
             FROM chains c JOIN inputs.input i ON i.id = c.input
             JOIN latest s ON s.input = c.input
             JOIN revisions l ON l.input = c.input AND l.number = s.number
             LEFT JOIN catch_up_order w ON w.input = c.input
             LEFT JOIN formats f ON f.input = c.input AND f.choice = 1
             LEFT JOIN first_paths fp ON fp.input = c.input
             LEFT JOIN observations o ON o.id = fp.observation
             LEFT JOIN input_key ir ON ir.id = c.input
             LEFT JOIN parse_state p ON p.input_pk = ir.pk AND p.chain = c.chain
             WHERE c.length > 0 AND NOT {database}
             ORDER BY w.observed_at DESC, c.input DESC, l.chain = c.chain DESC, c.chain DESC"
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
    pub fn chain_census(&self, contracts: &[ReadingContract]) -> Result<ChainCensus> {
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
        let database_rows = crate::source::database_rows("member");
        self.conn()?.values(
            &format!(
                "SELECT r.input FROM inputs.revision r WHERE r.commit_number > ?1 AND r.commit_number <= ?2
                 UNION SELECT o.input FROM inputs.observation o WHERE o.commit_number > ?1 AND o.commit_number <= ?2
                 UNION SELECT member.container_input FROM inputs.observation o
                     CROSS JOIN inputs.container_member member ON member.observation=o.id
                     WHERE o.commit_number > ?1 AND o.commit_number <= ?2 AND {database_rows}"
            ),
            params![after, through],
        )
    }

    pub(super) fn visit_census(
        &self,
        contracts: &[ReadingContract],
        inputs: Option<&[String]>,
        mut found: impl FnMut(String, String, ChainCount),
    ) -> Result<()> {
        let token = self.scope_token();
        let state = crate::parse_state::PLANNED_COLUMNS;
        let (sources, lengths) = if inputs.is_some() {
            // Use point lookups before aggregation. A one-input change does
            // not materialize the archive's other revisions or observations.
            let database = crate::source::database_original("i.id");
            let format = crate::source::parse_format("i.id", "i.origin");
            (
                format!(
                    "chosen AS MATERIALIZED (SELECT value AS input FROM json_each(?1)),
                         formats AS MATERIALIZED (
                             SELECT i.id AS input, CASE WHEN {database} THEN 'export-file'
                                                      ELSE {format} END AS format
                             FROM chosen CROSS JOIN inputs.input i ON i.id=chosen.input
                         )"
                ),
                "SELECT r.input, r.chain, max(r.length) AS length
                 FROM chosen CROSS JOIN inputs.revision r ON r.input=chosen.input
                 GROUP BY r.input,r.chain",
            )
        } else {
            // A cold read resolves format precedence once for the whole
            // archive, avoiding repeated searches of each observation history.
            let formats = import_formats("inputs.observation");
            let database = crate::source::database_links_from("inputs.observation");
            (
                format!("database_inputs(input) AS MATERIALIZED (SELECT DISTINCT container_input FROM ({database})),
                         imported AS MATERIALIZED ({formats}),
                         formats AS (
                             SELECT i.id AS input, CASE WHEN db.input IS NOT NULL THEN 'export-file'
                                                       ELSE coalesce(f.format,i.origin) END AS format
                             FROM inputs.input i
                             LEFT JOIN database_inputs db ON db.input=i.id
                             LEFT JOIN imported f ON f.input=i.id AND f.choice=1
                         )"),
                "SELECT input,chain,max(length) AS length FROM inputs.revision GROUP BY input,chain",
            )
        };
        let sql = format!(
            "WITH {sources}
             SELECT c.input, c.length, f.format, {state}
             FROM ({lengths}) c JOIN formats f ON f.input=c.input
             LEFT JOIN input_key ir ON ir.id=c.input
             LEFT JOIN parse_state p ON p.input_pk=ir.pk AND p.chain=c.chain"
        );
        let conn = self.conn()?;
        let mut statement = conn.prepare_cached(&sql)?;
        let selected = inputs.map(serde_json::to_string).transpose()?;
        let mut rows = match &selected {
            Some(ids) => statement.query([ids])?,
            None => statement.query([])?,
        };
        while let Some(row) = rows.next()? {
            token.check()?;
            let input = row.get(0)?;
            let stored: u64 = row.get(1)?;
            let origin: String = row.get(2)?;
            let state = crate::parse_state::ParseStateRow::planned(row, 3)?;
            let parser = contracts
                .iter()
                .find(|c| c.origin() == origin)
                .and_then(|contract| match contract {
                    ReadingContract::Expected { version, .. } => Some(version.as_str()),
                    _ => None,
                });
            let name = status(&state, &facts(stored, parser, false)).name();
            let behind = (name == ChainStatusName::Parsing).then(|| match state.version() {
                None => MissingKind::FilesNotRead,
                Some(version) if parser != Some(version) => MissingKind::FilesReadAgain,
                Some(_) => MissingKind::NewLinesNotRead,
            });
            found(input, origin, ChainCount { name, behind });
        }
        token.check()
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
        let pending = due(
            &self.state,
            &facts(
                self.stored,
                parser(versions, &self.source.format),
                self.imported,
            ),
        );
        (pending != Due::No).then_some(PendingChain {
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
