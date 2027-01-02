//! Revision chains whose index lags their stored bytes: what catch-up
//! parses again from the archive, for watched and imported inputs alike,
//! newest activity first (`catch_up_order`). A start lists the inputs with
//! such a chain from `stored_chain`. For the inputs it is given, one query
//! joins the archive's chains with their `parse_state` rows, and the model's
//! [`parse_need`] judges each; nothing here decides by itself whether a chain
//! is caught up.
use super::*;
use crate::stored_chains::DUE_SIDECAR;
use polylogue_model::chain::{ChainFacts, ChainState, ParseNeed, parse_need};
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
    /// An additional role declared by a receiving observation of these bytes.
    pub sidecar: Option<crate::assets::Sidecar>,
}

/// The facts of a chain of `stored` bytes whose origin's parser version is
/// `parser` (`None`: it has no parser).
fn chain_facts(stored: u64, parser: Option<&str>, imported: bool) -> ChainFacts {
    ChainFacts {
        not_expanded: None,
        stored,
        parser: parser.map(str::to_owned),
        finished: imported,
    }
}

/// Pure side-file origins still keep non-document inputs without a parser.
pub(crate) fn reads_path(origin: &str, path: Option<&std::path::Path>) -> bool {
    polylogue_sources::origin::by_name(origin)
        .is_none_or(|spec| !spec.documents_only() || path.is_some_and(|path| spec.reads(path)))
}

fn parser<'a>(versions: &'a [(String, String)], origin: &str) -> Option<&'a str> {
    versions
        .iter()
        .find(|(name, _)| name == origin)
        .map(|(_, version)| version.as_str())
}

impl Reader<'_> {
    /// The inputs with something to parse under the parser `versions` (a
    /// chain, or a role a later import declared for its bytes), newest
    /// activity first, then input, both descending. `None` while the index
    /// is still taking in which chains the archive holds.
    pub fn pending_at_start(&self, versions: &[(String, String)]) -> Result<Option<Vec<String>>> {
        let token = self.scope_token();
        let inputs = crate::stored_chains::pending_inputs(self.conn()?, versions)?;
        token.check()?;
        Ok(inputs)
    }

    /// The pending inputs of named sessions and those they inherit
    /// from, each with whether the reading lacks bytes no parser has read. Only
    /// an input that holds messages of a session identifies it: a catalog
    /// (the Codex thread database) names sessions whose files are still
    /// unread, and until one is read its name is the only hint. Attachment
    /// metadata of the same import can still be due after the transcript.
    pub fn pending_for_sessions<'s>(
        &self,
        contracts: &[ParserContract],
        sessions: impl IntoIterator<Item = &'s SessionId>,
    ) -> Result<BTreeMap<String, bool>> {
        let named: HashSet<_> = sessions.into_iter().collect();
        if named.is_empty() {
            return Ok(BTreeMap::new());
        }
        let conn = self.conn()?;
        let lagging = crate::stored_chains::lagging(conn, contracts)?;
        let mut frontier: Vec<_> = named.iter().map(|&id| id.clone()).collect();
        let mut visited: HashSet<_> = frontier.iter().cloned().collect();
        let mut inputs = BTreeMap::<String, bool>::new();
        let mut unknown = BTreeMap::<String, Vec<String>>::new();
        while !frontier.is_empty() {
            self.check()?;
            let keys = serde_json::to_string(
                &frontier.iter().map(ToString::to_string).collect::<Vec<_>>(),
            )?;
            let mut found = vec![false; frontier.len()];
            let mut known = conn.prepare_cached(
                "SELECT DISTINCT i.key, k.id FROM json_each(?1) i
                 CROSS JOIN session_parse s ON s.session_id=i.value
                 JOIN input_key k ON k.pk = s.input_pk
                 WHERE EXISTS (SELECT 1 FROM message_parse m
                     WHERE m.session_id = s.session_id AND m.input_pk = s.input_pk)",
            )?;
            let mut rows = known.query([&keys])?;
            while let Some(row) = rows.next()? {
                let index: usize = row.get(0)?;
                found[index] = true;
                // Later lines in a parent follow the inherited prefix. A
                // named session in the same file still needs those lines.
                *inputs.entry(row.get(1)?).or_default() |= named.contains(&frontier[index]);
            }
            if lagging.is_some() {
                for (id, known) in frontier.drain(..).zip(found) {
                    if !known {
                        unknown
                            .entry(id.origin().as_str().to_owned())
                            .or_default()
                            .push(id.native().as_str().to_owned());
                    }
                }
            } else {
                frontier.clear();
            }
            let parents: Vec<String> = conn.values(
                "SELECT DISTINCT parent_id FROM session_prefix
                 WHERE child_id IN (SELECT value FROM json_each(?1))",
                [&keys],
            )?;
            for parent in parents {
                if let Ok(id) = SessionId::parse(&parent)
                    && visited.insert(id.clone())
                {
                    frontier.push(id);
                }
            }
        }
        let mut files = BTreeMap::new();
        // Only a known transcript identifies the import whose assets it needs.
        if !inputs.is_empty() {
            let assets: Vec<String> = conn.values(
                &format!(
                    "SELECT DISTINCT m.input FROM import_member m
                     WHERE m.import_id IN (
                        SELECT source.import_id FROM json_each(?1) i
                        CROSS JOIN import_member source ON source.input = i.value)
                       AND {DUE_SIDECAR}"
                ),
                params![
                    serde_json::to_string(&inputs.keys().collect::<Vec<_>>())?,
                    crate::assets::RULES
                ],
            )?;
            files.extend(assets.into_iter().map(|input| (input, false)));
        }
        if let Some(lagging) = lagging {
            for (origin, ids) in unknown {
                self.check()?;
                for input in crate::stored_chains::unparsed_naming(conn, &lagging, &origin, &ids)? {
                    inputs.insert(input, true);
                }
            }
            let mut pending = conn.prepare_cached(&format!(
                "SELECT c.input, max(i.value AND (c.grew OR NOT c.parsed)) FROM json_each(?2) i
                 CROSS JOIN stored_chain c ON c.input = i.key
                 WHERE {} GROUP BY c.input",
                crate::stored_chains::ALIKE
            ))?;
            let mut rows = pending.query(params![lagging.keys, serde_json::to_string(&inputs)?])?;
            while let Some(row) = rows.next()? {
                files.insert(row.get(0)?, row.get(1)?);
            }
        }
        Ok(files)
    }

    /// The stored bytes of the chains an origin's parser reads, and of those
    /// the bytes this index holds no parse of.
    pub fn unparsed_bytes(&self) -> Result<(u64, u64)> {
        let token = self.scope_token();
        let bytes = self.conn()?.query_row(
            "SELECT coalesce(sum(stored), 0), coalesce(sum(stored) FILTER (WHERE NOT parsed), 0)
             FROM main.chain_total WHERE reads AND NOT refused",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        token.check()?;
        Ok(bytes)
    }

    /// Inputs whose revisions, extents or observations committed in `(after, through]`,
    /// ordered newest first by `catch_up_order`. Catch-up reads
    /// only these after it has read the archive once.
    pub fn captured_inputs_between(&self, after: u64, through: u64) -> Result<Vec<String>> {
        if after >= through {
            return Ok(Vec::new());
        }
        let after = crate::to_i64(after, "inputs commit exceeds SQLite's integer range")?;
        let through = crate::to_i64(through, "inputs commit exceeds SQLite's integer range")?;
        let token = self.scope_token();
        let inputs = self.conn()?.values(
            "WITH touched AS (
                 SELECT r.input FROM inputs.revision r WHERE r.commit_number > ?1 AND r.commit_number <= ?2
                 UNION
                 SELECT e.input FROM inputs.extent e WHERE e.commit_number > ?1 AND e.commit_number <= ?2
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

    /// Up to `limit` failed parses and current import refusals, each with
    /// its recorded reason, the last observed first. A failed chain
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
                     ORDER BY o.id DESC LIMIT 1),
                    (SELECT max(o.id) FROM inputs.observation o WHERE o.input = k.id) AS observed
                 FROM parse_state p JOIN input_key k ON k.pk = p.input_pk
                 WHERE p.state = 'failed'
                 UNION ALL
                 SELECT r.id, r.not_expanded, r.path_bytes, o.id
                 FROM inputs.observation o INDEXED BY observation_not_expanded
                 CROSS JOIN inputs.input_reading r ON r.id = o.input AND r.observation = o.id
                 WHERE o.kind = 'imported' AND json_valid(o.details_json)
                   AND json_extract(o.details_json, '$.import.not_expanded') IS NOT NULL
                 ORDER BY observed DESC LIMIT ?1",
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

    /// Whether an input is parsed as `origin`, under the path its chains are
    /// read by.
    pub fn reads_input(&self, input: &str, origin: &str) -> Result<bool> {
        let token = self.scope_token();
        let path = self
            .conn()?
            .prepare_cached(
                "SELECT COALESCE(i.path_bytes, (SELECT o.path_bytes FROM inputs.observation o
                     WHERE o.input = i.id ORDER BY o.id LIMIT 1))
                 FROM inputs.input_reading i WHERE i.id = ?1 AND i.format = ?2",
            )?
            .query_row(params![input, origin], |row| {
                row.get::<_, Option<Vec<u8>>>(0)
            })
            .optional()?;
        token.check()?;
        Ok(path.is_some_and(|path| {
            let path = path.map(|bytes| PathBuf::from(std::ffi::OsString::from_vec(bytes)));
            reads_path(origin, path.as_deref())
        }))
    }

    /// Every chain of the `selected` inputs that is pending under the parser
    /// `versions`, in the order of [`Self::pending_at_start`]; an input's
    /// current chain first, then its older chains, then the roles later
    /// imports declared for its bytes.
    pub fn pending_chains_for(
        &self,
        selected: &[&str],
        versions: &[(String, String)],
    ) -> Result<Vec<PendingChain>> {
        if selected.is_empty() {
            return Ok(Vec::new());
        }
        let token = self.scope_token();
        let mut chains = self
            .chain_rows(selected)?
            .into_iter()
            .map(|row| row.into_pending(versions))
            .filter_map(Result::transpose)
            .collect::<Result<Vec<_>>>()?;
        // A later result can add a role to an input whose ordinary
        // interpretation is already complete. Seek only this page of inputs.
        let mut roles = self.conn()?.prepare_cached(&format!(
            "SELECT m.input,m.revision,m.sidecar,m.chain,m.length,w.observed_at,w.format
             FROM json_each(?1) ids CROSS JOIN import_member m ON m.input=ids.value
             JOIN catch_up_order w ON w.input=m.input
             WHERE {DUE_SIDECAR}
             GROUP BY m.input,m.revision,m.sidecar
             ORDER BY w.observed_at DESC,m.input DESC,m.revision DESC,m.sidecar"
        ))?;
        let mut rows = roles.query(params![
            serde_json::to_string(selected)?,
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
                sidecar: Some(crate::assets::Sidecar {
                    revision: row.get(1)?,
                    kind: row.get(2)?,
                }),
            });
        }
        token.check()?;
        Ok(chains)
    }

    /// Current facts and parse state of each chain, in catch-up order.
    fn chain_rows(&self, selected: &[&str]) -> Result<Vec<ChainRow>> {
        if selected.is_empty() {
            return Ok(Vec::new());
        }
        let token = self.scope_token();
        let state = crate::parse_state::PLANNED_COLUMNS;
        let conn = self.conn()?;
        let cut = crate::stored_chains::unfollowed(conn)?.filter(|(after, last)| after <= last);
        let tail = cut.filter(|(after, last)| after < last);
        let chains = if cut.is_some() {
            // An append can be visible one commit before the index follows
            // it. Only those later revisions can add a chain, extend it or
            // finish an input. An observation can change the reading below.
            let (extra, source) = if tail.is_some() {
                (
                    "updated AS MATERIALIZED (
                         SELECT input, chain, max(stored) AS stored, max(finished) AS finished
                         FROM (
                             SELECT c.input, c.chain, c.stored, c.finished
                             FROM chosen x CROSS JOIN stored_chain c ON c.input=x.input
                             UNION ALL
                             SELECT input, chain, length, kind='imported'
                             FROM inputs.revision INDEXED BY revision_commit_number
                             WHERE commit_number > ?2 AND commit_number <= ?3
                               AND input IN (SELECT input FROM chosen)
                         ) GROUP BY input, chain
                     ),",
                    "updated",
                )
            } else {
                ("", "stored_chain")
            };
            // The last revision identifies the head even on a return to
            // an older chain. If its clock cannot prove the activity cap
            // unchanged, compare against the maximum over the history.
            format!(
                "{extra} chains AS MATERIALIZED (
                     SELECT x.slot, c.chain, c.stored AS length, c.chain AS head
                     FROM chosen x CROSS JOIN {source} c ON c.input = x.input
                 ),
                 latest AS (
                     SELECT x.slot, r.chain AS head,
                         EXISTS (SELECT 1 FROM {source} c WHERE c.input=x.input AND c.finished) AS imported,
                         CASE WHEN w.observed_at IS NULL OR w.observed_at <= r.seen_at THEN r.seen_at
                              ELSE (SELECT max(seen_at) FROM inputs.revision WHERE input=x.input) END AS seen_at
                     FROM chosen x CROSS JOIN inputs.revision r ON r.input=x.input
                         AND r.number=(SELECT number FROM inputs.revision
                                       WHERE input=x.input ORDER BY number DESC LIMIT 1)
                     LEFT JOIN catch_up_order w ON w.input=x.input
                 )"
            )
        } else {
            // Without a complete prefix, group the original revisions.
            // The largest revision number marks the current chain.
            "chains AS MATERIALIZED (
                 SELECT x.slot, r.chain, max(r.length) AS length, max(r.number) AS head,
                     max(r.kind = 'imported') AS imported, max(r.seen_at) AS seen_at
                 FROM chosen x CROSS JOIN inputs.revision r ON r.input = x.input
                 GROUP BY x.slot, r.chain
             ),
             latest AS (
                 SELECT slot, max(head) AS head, max(imported) AS imported,
                     max(seen_at) AS seen_at
                 FROM chains GROUP BY slot
             )"
            .to_owned()
        };
        let sql = format!(
            "WITH chosen AS MATERIALIZED (
                 SELECT min(key) AS slot, value AS input FROM json_each(?1) GROUP BY value
             ),
             {chains},
             facts AS MATERIALIZED (
                 SELECT x.slot, x.input, s.head, s.imported, i.format,
                     COALESCE(i.path_bytes, (SELECT o.path_bytes FROM inputs.observation o
                         WHERE o.input = x.input ORDER BY o.id LIMIT 1)) AS path_bytes,
                     (SELECT max(seen_at) FROM (
                         SELECT s.seen_at AS seen_at
                         UNION ALL SELECT max(o.seen_at) FROM inputs.observation o
                             WHERE o.input = x.input
                     )) AS seen_at
                 FROM chosen x JOIN latest s ON s.slot = x.slot
                 CROSS JOIN inputs.input_reading i ON i.id = x.input
             )
             SELECT f.input, c.chain, c.length, f.head = c.head, f.imported,
                 f.format, f.path_bytes,
                 CASE WHEN w.observed_at > f.seen_at THEN f.seen_at ELSE w.observed_at END,
                 {state}
             FROM chains c JOIN facts f ON f.slot = c.slot
             LEFT JOIN catch_up_order w ON w.input = f.input
             LEFT JOIN input_key ir ON ir.id = f.input
             LEFT JOIN parse_state p ON p.input_pk = ir.pk AND p.chain = c.chain
             WHERE c.length > 0
             ORDER BY w.observed_at DESC, f.input DESC, f.head = c.head DESC, c.chain DESC"
        );
        let mut statement = conn.prepare_cached(&sql)?;
        let selected = serde_json::to_string(selected)?;
        let mut rows = match tail {
            Some((after, last)) => statement.query(params![selected, after, last])?,
            None => statement.query([selected])?,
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
                format: row.get(5)?,
                path: path_bytes.map(|bytes| std::ffi::OsString::from_vec(bytes).into()),
                observed_at: row.get(7)?,
                state: crate::parse_state::ParseStateRow::planned(row, 8)?,
            });
        }
        token.check()?;
        Ok(found)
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
}

impl ChainRow {
    fn into_pending(self, versions: &[(String, String)]) -> Result<Option<PendingChain>> {
        let facts = chain_facts(
            self.stored,
            parser(versions, &self.format)
                .filter(|_| reads_path(&self.format, self.path.as_deref())),
            self.imported,
        );
        let parse_from = match parse_need(&self.state, &facts) {
            ParseNeed::Extend { from } => from,
            ParseNeed::Whole => 0,
            ParseNeed::No => return Ok(None),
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
            sidecar: None,
        }))
    }
}

#[cfg(test)]
mod tests;
