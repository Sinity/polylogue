//! Revision chains whose index lags their stored bytes: what the loop
//! parses again from the archive, for watched and imported inputs alike.
//! One query joins the archive's chains with their `parse_state` rows, and
//! the model's [`due`] judges each; nothing here decides by itself whether
//! a chain is caught up.
use super::*;
use polylogue_model::chain::{ChainFacts, ChainState, ChainStatusName, Due, due, status};
use polylogue_model::freshness::CompletenessReason;

/// One revision chain the index has not parsed to its stored length or
/// under its parser's version.
#[derive(Debug, Clone, PartialEq)]
pub struct BehindChain {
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
    /// Its state; a kept resume state is read as present only
    /// ([`Reader::chain_state`] reads it whole).
    pub state: ChainState,
    /// What the chain needs ([`due`]); never [`Due::No`].
    pub due: Due,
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

/// Which chains of each input participate in planning, before reading parser state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RevisionChains {
    All,
    /// The chain containing the greatest revision number, even if an older chain resumes.
    Newest,
    Older,
}

/// Every chain of the archive by origin and by how it is shown, and the
/// chains due with their stored bytes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChainCensus {
    pub chains: BTreeMap<(String, ChainStatusName), u64>,
    /// Why the chains shown as `parsing` are due, counted by origin: never
    /// parsed, parsed under another parser version, or stored further.
    pub behind: BTreeMap<String, BTreeMap<CompletenessReason, u64>>,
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
    behind: Option<CompletenessReason>,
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

fn chain_rows(recent: bool) -> String {
    let formats = import_formats("observations");
    let state = crate::parse_state::PLANNED_COLUMNS;
    let (observed, replay_order) = if recent {
        (
            ", ro.observed_at",
            "JOIN source_replay_order ro ON ro.input = c.input",
        )
    } else {
        ("", "")
    };
    format!(
        r#"first_paths AS MATERIALIZED (
                SELECT input, min(id) AS observation
                FROM observations GROUP BY input
            ), formats AS ({formats})
            SELECT c.input, c.chain, c.length, l.chain = c.chain,
                s.imported,
                COALESCE(f.format, i.origin) AS format,
                COALESCE(f.path_bytes, o.path_bytes),
                {state}{observed}
            FROM chains c JOIN source_input i ON i.id = c.input
            JOIN inputs s ON s.input = c.input
            JOIN revisions l ON l.input = c.input AND l.number = s.number
            {replay_order}
            LEFT JOIN formats f ON f.input = c.input AND f.choice = 1
            LEFT JOIN first_paths fp ON fp.input = c.input
            LEFT JOIN observations o ON o.id = fp.observation
            LEFT JOIN input_ref ir ON ir.id = c.input
            LEFT JOIN parse_state p ON p.input_pk = ir.pk AND p.chain = c.chain
            WHERE c.length > 0
            "#
    )
}

fn recent_candidate_sql() -> String {
    let database = crate::source::database_original("r.input");
    format!(
        "SELECT r.input FROM source_replay_order r
         WHERE r.format = ?1 AND r.input <= ?2
           AND NOT EXISTS (
               SELECT 1 FROM input_ref i
               JOIN parse_state p ON p.input_pk = i.pk AND p.chain = r.chain
               WHERE i.id = r.input
           )
           AND EXISTS (
               SELECT 1 FROM source_revision v
               WHERE v.input = r.input AND v.chain = r.chain AND v.length > 0
           )
           AND NOT {database}
         ORDER BY r.observed_at DESC, r.input LIMIT ?3"
    )
}

fn planning_sql(selected: bool, chains: RevisionChains, at_cut: bool) -> String {
    format!(
        "{} ORDER BY 5,(SELECT max(o.seen_at) FROM observations o WHERE o.input=c.input) DESC,c.input,c.chain DESC",
        behind_sql(selected, chains, at_cut, false)
    )
}

/// The chains of the selected inputs with their parse states, in no order.
fn behind_sql(selected: bool, chains: RevisionChains, at_cut: bool, recent: bool) -> String {
    // Restrict histories before aggregating them. All-input planning
    // keeps its existing source-view access.
    let (revisions, observations) = if selected {
        (
            "SELECT r.* FROM chosen CROSS JOIN source_revision r ON r.input=chosen.input",
            "SELECT o.* FROM chosen CROSS JOIN source_observation o ON o.input=chosen.input",
        )
    } else {
        (
            "SELECT r.* FROM source_revision r",
            "SELECT o.* FROM source_observation o",
        )
    };
    // Keep the selected chain lengths once: flattening the current-chain MAX
    // would evaluate it again for each progress predicate and result column.
    let chain_lengths = match chains {
        RevisionChains::All => "SELECT input,chain,max(length) AS length FROM revisions GROUP BY input,chain",
        // Kept histories may resume an earlier chain with a shorter revision.
        // Its planned length remains the maximum, not the latest revision length.
        RevisionChains::Newest => "SELECT s.input,l.chain,
            (SELECT max(r.length) FROM revisions r WHERE r.input=s.input AND r.chain=l.chain) AS length
            FROM inputs s JOIN revisions l ON l.input=s.input AND l.number=s.number",
        RevisionChains::Older => "SELECT r.input,r.chain,max(r.length) AS length
            FROM inputs s JOIN revisions l ON l.input=s.input AND l.number=s.number
            CROSS JOIN revisions r ON r.input=s.input WHERE r.chain<>l.chain
            GROUP BY r.input,r.chain",
    };
    let (revisions, observations, database, chain_lengths) = if at_cut {
        let extents = if selected {
            "FROM chosen CROSS JOIN source_extent e ON e.input=chosen.input"
        } else {
            "FROM source_extent e"
        };
        // Another chunk of the same read extends a revision in place. Its
        // original commit stays put, so cap that revision's chain at the
        // last extent committed through this cut.
        let cut_lengths = format!(
            "SELECT c.input,c.chain,min(c.length,coalesce(e.length,c.length)) AS length
             FROM ({chain_lengths}) c LEFT JOIN (
                 SELECT e.input,e.chain,max(e.offset + e.length) AS length
                 {extents} WHERE e.commit_seq <= ?2 GROUP BY e.input,e.chain
             ) e USING (input,chain)"
        );
        (
            format!("{revisions} WHERE r.commit_seq <= ?2"),
            format!("{observations} WHERE o.commit_seq <= ?2"),
            crate::source::database_original_from(
                "c.input",
                "(SELECT * FROM source_observation WHERE commit_seq <= ?2)",
            ),
            cut_lengths,
        )
    } else {
        (
            revisions.into(),
            observations.into(),
            crate::source::database_original("c.input"),
            chain_lengths.into(),
        )
    };
    let chain_rows = chain_rows(recent);
    format!(
        "WITH chosen AS MATERIALIZED (SELECT DISTINCT value AS input FROM json_each(?1)),
         revisions AS NOT MATERIALIZED ({revisions}),
         observations AS NOT MATERIALIZED ({observations}),
         inputs AS MATERIALIZED (
             SELECT input,max(number) AS number,max(produced='imported') AS imported
             FROM revisions GROUP BY input
         ), chains AS MATERIALIZED ({chain_lengths}), {chain_rows}
         AND NOT {database}"
    )
}

impl Reader<'_> {
    /// The upper input key of a bounded catch-up pass, from this read snapshot.
    pub fn last_input_id(&self) -> Result<Option<String>> {
        let token = self.scope_token();
        let last = self
            .conn()?
            .scalar_optional("SELECT id FROM source_input ORDER BY id DESC LIMIT 1", [])?;
        token.check()?;
        Ok(last)
    }

    /// One page of stored input identities, independent of their parsing progress.
    pub fn input_ids_after(&self, after: Option<&str>, limit: usize) -> Result<Vec<String>> {
        let token = self.scope_token();
        let conn = self.conn()?;
        let condition = if after.is_some() { " WHERE id>?1" } else { "" };
        let mut query = conn.prepare_cached(&format!(
            "SELECT id FROM source_input{condition} ORDER BY id LIMIT ?2",
        ))?;
        let ids = query
            .query_map(params![after, limit as u64], |row| row.get(0))?
            .collect::<std::result::Result<Vec<String>, _>>()?;
        token.check()?;
        Ok(ids)
    }

    /// One page of the finite input population of a rebuild.
    pub fn input_ids_after_at(
        &self,
        after: Option<&str>,
        limit: usize,
        cut: Position,
    ) -> Result<Vec<String>> {
        let token = self.scope_token();
        let conn = self.conn()?;
        let after_clause = if after.is_some() {
            "i.id > ?1 AND "
        } else {
            ""
        };
        let mut query = conn.prepare_cached(&format!(
            "SELECT i.id FROM source_input i WHERE {after_clause}EXISTS (
                SELECT 1 FROM source_revision r WHERE r.input=i.id AND r.commit_seq<=?3
             ) ORDER BY i.id LIMIT ?2",
        ))?;
        let ids = query
            .query_map(params![after, limit as u64, cut.0], |row| row.get(0))?
            .collect::<rusqlite::Result<Vec<String>>>()?;
        token.check()?;
        Ok(ids)
    }

    /// A page of inputs whose stored contents or observations changed in
    /// (after, through]. A continued read can change only the extents in
    /// this range. A database row stream's observation can also change
    /// whether its original database needs a reading.
    pub fn changed_input_ids(
        &self,
        after: Position,
        through: Position,
        after_input: Option<&str>,
        limit: usize,
    ) -> Result<Vec<String>> {
        let token = self.scope_token();
        let database_rows = crate::source::database_rows("member");
        let conn = self.conn()?;
        let mut query = conn.prepare_cached(&format!(
            "WITH changes AS MATERIALIZED (
                SELECT input, id FROM source_observation WHERE commit_seq > ?1 AND commit_seq <= ?2
             )
             SELECT input FROM (
                SELECT input FROM source_revision WHERE commit_seq > ?1 AND commit_seq <= ?2
                UNION SELECT input FROM source_extent WHERE commit_seq > ?1 AND commit_seq <= ?2
                UNION SELECT input FROM changes
                UNION SELECT member.container_input FROM changes o
                JOIN source_observation_container member ON member.observation_id = o.id
                WHERE {database_rows}
             )
             WHERE ?3 IS NULL OR input > ?3 ORDER BY input LIMIT ?4"
        ))?;
        let ids = query
            .query_map(
                params![after.0, through.0, after_input, limit as u64],
                |row| row.get(0),
            )?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        token.check()?;
        Ok(ids)
    }

    /// Bytes the newest readable chains hold and their committed parser positions.
    pub fn newest_parse_bytes(&self, versions: &[(String, String)]) -> Result<(u64, u64)> {
        let token = self.scope_token();
        let database = crate::source::database_original("c.input");
        let format = crate::source::parse_format("i.id", "i.origin");
        let progress = self.conn()?.query_row(
            &format!(
                "WITH latest AS (
                 SELECT input,max(number) AS number FROM source_revision GROUP BY input
             ), newest AS (
                 SELECT r.input,r.chain,
                     (SELECT max(s.length) FROM source_revision s
                      WHERE s.input=r.input AND s.chain=r.chain) AS length
                 FROM latest l JOIN source_revision r ON r.input=l.input AND r.number=l.number
             ), formats AS (
                 SELECT i.id,{format} AS format FROM source_input i
             )
             SELECT coalesce(sum(c.length),0),coalesce(sum(
                 CASE WHEN p.parser_version=json_extract(e.value,'$[1]')
                      THEN min(c.length,p.parsed_to) ELSE 0 END),0)
             FROM newest c JOIN formats f ON f.id=c.input
             JOIN json_each(?1) e ON json_extract(e.value,'$[0]')=f.format
             LEFT JOIN input_ref i ON i.id=c.input
             LEFT JOIN parse_state p ON p.input_pk=i.pk AND p.chain=c.chain
             WHERE NOT {database}"
            ),
            [serde_json::to_string(versions)?],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        token.check()?;
        Ok(progress)
    }

    /// How many chains of the inputs up to `through` with a parser in
    /// `versions` are due, and their stored bytes.
    pub fn count_chains_behind_index(
        &self,
        versions: &[(String, String)],
        through: &str,
    ) -> Result<(u64, u64)> {
        self.count_chains_behind_index_at(versions, through, None)
    }

    /// Counts only archive rows committed through the supplied position.
    pub fn count_chains_behind_index_at(
        &self,
        versions: &[(String, String)],
        through: &str,
        cut: Option<Position>,
    ) -> Result<(u64, u64)> {
        let (mut chains, mut bytes) = (0, 0);
        self.visit_chain_rows(None, RevisionChains::All, cut, false, &mut |row| {
            if row.input.as_str() <= through
                && parser(versions, &row.source.format).is_some()
                && row.due(versions) != Due::No
            {
                chains += 1;
                bytes += row.stored;
            }
            Ok(std::ops::ControlFlow::Continue(()))
        })?;
        Ok((chains, bytes))
    }

    /// Every chain of the selected inputs that is due. `selected=None`
    /// visits all inputs; an empty selection visits none.
    pub fn chains_behind_index(
        &self,
        versions: &[(String, String)],
        chains: RevisionChains,
        selected: Option<&[String]>,
    ) -> Result<Vec<BehindChain>> {
        self.chains_behind_index_at(versions, chains, selected, None)
    }

    /// Like [Self::chains_behind_index], with revision lengths and parser
    /// hints determined by rows committed through the supplied position.
    pub fn chains_behind_index_at(
        &self,
        versions: &[(String, String)],
        chains: RevisionChains,
        selected: Option<&[String]>,
        cut: Option<Position>,
    ) -> Result<Vec<BehindChain>> {
        let mut found = Vec::new();
        self.visit_chain_rows(selected, chains, cut, false, &mut |row| {
            found.extend(row.into_behind(versions));
            Ok(std::ops::ControlFlow::Continue(()))
        })?;
        Ok(found)
    }

    /// Give recent current chains with no checkpoint a bounded head start.
    /// Take each origin's first eligible chain before its second.
    /// Checkpointed chains do not consume an origin's quota.
    /// Normal catch-up still reads every due chain, including partial reads.
    pub fn recent_unread_chains(
        &self,
        versions: &[(String, String)],
        through: &str,
        per_origin: usize,
    ) -> Result<Vec<BehindChain>> {
        if per_origin == 0 || versions.is_empty() {
            return Ok(Vec::new());
        }
        let ids = self.recent_candidates(versions, through, per_origin)?;
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut counts = BTreeMap::new();
        let mut rounds: Vec<Vec<BehindChain>> = (0..per_origin).map(|_| Vec::new()).collect();
        self.visit_chain_rows(Some(&ids), RevisionChains::Newest, None, true, &mut |row| {
            let round = counts.entry(row.source.format.clone()).or_insert(0);
            if let Some(batch) = rounds.get_mut(*round)
                && let Some(chain) = row.into_behind(versions)
            {
                batch.push(chain);
                *round += 1;
            }
            Ok(std::ops::ControlFlow::Continue(()))
        })?;
        Ok(rounds.into_iter().flatten().collect())
    }

    fn recent_candidates(
        &self,
        versions: &[(String, String)],
        through: &str,
        per_origin: usize,
    ) -> Result<Vec<String>> {
        let conn = self.conn()?;
        let token = self.scope_token();
        let mut statement = conn.prepare_cached(&recent_candidate_sql())?;
        let mut ids = Vec::new();
        for (origin, _) in versions {
            let rows = statement.query_map(params![origin, through, per_origin as u64], |row| {
                row.get(0)
            })?;
            for id in rows {
                token.check()?;
                ids.push(id?);
            }
        }
        token.check()?;
        Ok(ids)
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
        self.conn()?.values(
            "SELECT r.input FROM source_revision r WHERE r.commit_seq > ?1 AND r.commit_seq <= ?2
             UNION SELECT o.input FROM source_observation o WHERE o.commit_seq > ?1 AND o.commit_seq <= ?2
             UNION SELECT member.container_input FROM source_observation o
                 CROSS JOIN source_observation_container member ON member.observation_id=o.id
                 WHERE o.commit_seq > ?1 AND o.commit_seq <= ?2
                   AND member.kind='sqlite' AND member.member_position=0
                   AND member.path_bytes=CAST('rows.jsonl' AS BLOB)",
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
                             FROM chosen CROSS JOIN source_input i ON i.id=chosen.input
                         )"
                ),
                "SELECT r.input, r.chain, max(r.length) AS length
                 FROM chosen CROSS JOIN source_revision r ON r.input=chosen.input
                 GROUP BY r.input,r.chain",
            )
        } else {
            // A cold read resolves format precedence once for the whole
            // archive, avoiding repeated searches of each observation history.
            let formats = import_formats("source_observation");
            let database = crate::source::database_links_from("source_observation");
            (
                format!("database_inputs(input) AS MATERIALIZED (SELECT DISTINCT container_input FROM ({database})),
                         imported AS MATERIALIZED ({formats}),
                         formats AS (
                             SELECT i.id AS input, CASE WHEN db.input IS NOT NULL THEN 'export-file'
                                                       ELSE coalesce(f.format,i.origin) END AS format
                             FROM source_input i
                             LEFT JOIN database_inputs db ON db.input=i.id
                             LEFT JOIN imported f ON f.input=i.id AND f.choice=1
                         )"),
                "SELECT input,chain,max(length) AS length FROM source_revision GROUP BY input,chain",
            )
        };
        let sql = format!(
            "WITH {sources}
             SELECT c.input, c.length, f.format, {state}
             FROM ({lengths}) c JOIN formats f ON f.input=c.input
             LEFT JOIN input_ref ir ON ir.id=c.input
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
                None => CompletenessReason::MissingCheckpoint,
                Some(version) if parser != Some(version) => CompletenessReason::ParseVersionChanged,
                Some(_) => CompletenessReason::ParserBehind,
            });
            found(input, origin, ChainCount { name, behind });
        }
        token.check()
    }

    /// Hands each chain of the selected inputs, with its parse state, to
    /// `visit`, in planning order.
    fn visit_chain_rows(
        &self,
        selected: Option<&[String]>,
        chains: RevisionChains,
        cut: Option<Position>,
        recent: bool,
        visit: &mut dyn FnMut(ChainRow) -> Result<std::ops::ControlFlow<()>>,
    ) -> Result<()> {
        let token = self.scope_token();
        let selected_json = selected.map(serde_json::to_string).transpose()?;
        #[cfg(feature = "faults")]
        if !recent {
            crate::fault::check(
                "read.chains_behind_index",
                &format!(
                    "{chains:?}:{}",
                    selected_json.as_deref().unwrap_or("all inputs")
                ),
            )?;
        }
        let connection = self.conn()?;
        let sql = if recent {
            format!(
                "{} AND p.input_pk IS NULL ORDER BY observed_at DESC, c.input",
                behind_sql(true, RevisionChains::Newest, false, true)
            )
        } else {
            planning_sql(selected.is_some(), chains, cut.is_some())
        };
        let mut statement = connection.prepare(&sql)?;
        let mut rows = match cut {
            Some(cut) => statement.query(params![selected_json, cut.0])?,
            None => statement.query(params![selected_json])?,
        };
        while let Some(row) = rows.next()? {
            token.check()?;
            let path_bytes: Option<Vec<u8>> = row.get(6)?;
            let chain = ChainRow {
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
                state: crate::parse_state::ParseStateRow::planned(row, 7)?,
            };
            if visit(chain)?.is_break() {
                break;
            }
        }
        token.check()
    }
}

/// One chain as the planning query reads it.
struct ChainRow {
    input: String,
    chain: i64,
    stored: u64,
    current: bool,
    imported: bool,
    source: StoredSource,
    state: ChainState,
}

impl ChainRow {
    fn into_behind(self, versions: &[(String, String)]) -> Option<BehindChain> {
        let due = self.due(versions);
        (due != Due::No).then_some(BehindChain {
            input: self.input,
            current: self.current,
            source: self.source,
            chain: self.chain,
            imported: self.imported,
            stored: self.stored,
            state: self.state,
            due,
        })
    }

    fn due(&self, versions: &[(String, String)]) -> Due {
        due(
            &self.state,
            &facts(
                self.stored,
                parser(versions, &self.source.format),
                self.imported,
            ),
        )
    }
}

#[cfg(test)]
mod tests;
