//! The archive's revision chains as the index keeps them for counting
//! (`stored_chain`, and `chain_total` over it): the archive's side of a
//! chain, taken in as the index follows inputs.db. The parse's side and the
//! totals are kept by the triggers beside the tables
//! (`schema/index/capture_facts/`), in the transaction that changed them.

use crate::Result;
use crate::helpers::ConnExt as _;
use crate::read::{FileCount, FileCounts, FileState, ParserContract};
use crate::row::{Rows as _, Statement, row};
use polylogue_model::chain::{ChainFacts, ChainState, ChainStatusName, status};
use polylogue_model::{ChainFailure, ChainFailureKind};
use rusqlite::Connection;
use std::collections::BTreeMap;

row! {
    /// The chains alike in everything that decides how they are shown.
    pub(crate) struct ChainTotal {
        pub format: String,
        pub reads: bool,
        pub refused: bool,
        pub finished: bool,
        pub parsed: bool,
        pub parser_version: String,
        pub failure: String,
        pub grew: bool,
        pub waits: bool,
        pub chains: u64,
        pub stored: u64,
        pub unread: u64,
    }
    statements {
        pub(crate) const ALL = "SELECT format, reads, refused, finished, parsed, parser_version,
            failure, grew, waits, chains, stored, unread FROM main.chain_total";
    }
}

impl ChainTotal {
    /// What happened to these chains' files under `contract`, their
    /// origin's. The model's rule is asked about one chain that stands for
    /// all of them: it needs which lengths differ, not by how much.
    pub(crate) fn state(&self, contract: Option<&ParserContract>) -> Result<FileState> {
        let side = |origin: &str| {
            if polylogue_model::missing::is_side_file_origin(origin) {
                FileState::Side
            } else {
                FileState::NoReader
            }
        };
        let version = match contract {
            None => return Ok(FileState::UnknownOrigin),
            Some(ParserContract::Kept { .. }) => return Ok(FileState::Side),
            Some(ParserContract::RawOnly { origin }) => return Ok(side(origin)),
            Some(ParserContract::Expected { version, .. }) => version,
        };
        let seen_to = u64::from(self.waits);
        let facts = ChainFacts {
            stored: seen_to + u64::from(self.grew),
            parser: self.reads.then(|| version.clone()),
            finished: self.finished,
            not_expanded: self.refused.then(String::new),
        };
        let parsed_version = self.parser_version.clone();
        let chain: ChainState<()> = if !self.parsed {
            ChainState::Unparsed
        } else if self.failure.is_empty() {
            ChainState::Parsed {
                version: parsed_version,
                parsed_to: 0,
                seen_to,
                resume: None,
                counts: Default::default(),
            }
        } else {
            let kind = ChainFailureKind::from_name(&self.failure).ok_or_else(|| {
                crate::StoreError::stored_data(format!(
                    "an unknown failure kind {:?}",
                    self.failure
                ))
            })?;
            ChainState::Failed {
                version: parsed_version,
                parsed_to: 0,
                seen_to,
                failure: ChainFailure {
                    kind,
                    detail: String::new(),
                },
                counts: Default::default(),
            }
        };
        Ok(match status(&chain, &facts).name() {
            ChainStatusName::Parsing => match chain.version() {
                None => FileState::NotRead,
                Some(read) if read != version => FileState::ReadAgain,
                Some(_) => FileState::NewLines,
            },
            ChainStatusName::NoParser => side(&self.format),
            ChainStatusName::Done => FileState::Read,
            ChainStatusName::Waiting => FileState::Growing,
            ChainStatusName::Refused => FileState::Refused,
            ChainStatusName::Failed => FileState::Failed,
        })
    }

    /// The bytes counted for these chains in `state`: of chains that grew,
    /// the part not read yet.
    pub(crate) fn bytes(&self, state: FileState) -> u64 {
        if state == FileState::NewLines {
            self.unread
        } else {
            self.stored
        }
    }
}

/// Whether the origin reads an input, as SQL over `reading`, a row
/// of `inputs.input_reading`. The input's first path is sought only for an
/// origin that reads some paths and keeps the rest.
const READS: &str = "CASE WHEN pl_reads(reading.format, NULL) THEN 1
     ELSE pl_reads(reading.format, coalesce(reading.path_bytes,
         (SELECT o.path_bytes FROM inputs.observation o WHERE o.input = reading.id ORDER BY o.id LIMIT 1))) END";

/// The rows of `stored_chain` for every chain that inputs.db commits after
/// `?1` through `?2` changed: chains added or made longer, and those of an
/// input the commits observed or imported again, which can change how all of
/// its chains are read.
fn chains_of_commits() -> String {
    format!(
        "WITH changed AS MATERIALIZED (
             SELECT input, chain, max(stored) AS stored,
                 max(max(imported)) OVER (PARTITION BY input) AS imported
             FROM (
                 SELECT input, chain, length AS stored, kind = 'imported' AS imported
                 FROM inputs.revision WHERE commit_number > ?1 AND commit_number <= ?2
                 UNION ALL
                 SELECT known.input, known.chain, known.stored, 0 FROM (
                     SELECT input FROM inputs.observation WHERE commit_number > ?1 AND commit_number <= ?2
                     UNION
                     SELECT input FROM inputs.revision
                     WHERE commit_number > ?1 AND commit_number <= ?2 AND kind = 'imported') again
                 CROSS JOIN main.stored_chain known ON known.input = again.input)
             GROUP BY input, chain)
         SELECT c.input, c.chain, reading.format, {READS} AS reads,
             reading.not_expanded IS NOT NULL AS refused,
             c.imported OR EXISTS (SELECT 1 FROM main.stored_chain other
                 WHERE other.input = c.input AND other.finished = 1) AS finished,
             max(c.stored, coalesce(p.parsed_length + p.waiting, 0)) AS stored,
             p.chain IS NOT NULL AS parsed, coalesce({version}, '') AS parser_version,
             coalesce(p.failure_kind, '') AS failure, coalesce(p.parsed_length, 0) AS parsed_to,
             coalesce(p.parsed_length + p.waiting, 0) AS seen_to
         FROM changed c CROSS JOIN inputs.input_reading reading ON reading.id = c.input
         LEFT JOIN main.input_key k ON k.id = c.input
         LEFT JOIN main.parse_state p ON p.input_pk = k.pk AND p.chain = c.chain",
        version = crate::parse_state::checkpoint_version!(),
    )
}

/// Takes in what inputs.db commits after `after` through `through` say of the
/// archive's chains. The ranges of an archive may be taken in in any order:
/// a chain only grows, an imported input stays one, and how an input is read
/// is looked up in the whole archive each time.
pub(crate) fn take_in(tx: &Connection, after: i64, through: i64) -> Result<()> {
    tx.prepare_cached(&format!(
        "INSERT INTO stored_chain(input, chain, format, reads, refused, finished, stored,
             parsed, parser_version, failure, parsed_to, seen_to)
         SELECT * FROM ({}) WHERE true
         ON CONFLICT(input, chain) DO UPDATE SET format = excluded.format, reads = excluded.reads,
             refused = excluded.refused, finished = excluded.finished,
             stored = max(stored, excluded.stored)
         WHERE (excluded.format, excluded.reads, excluded.refused, excluded.finished)
                 <> (format, reads, refused, finished)
             OR excluded.stored > stored",
        chains_of_commits()
    ))?
    .execute([after, through])?;
    Ok(())
}

/// How many archive commits a count reads itself when the index has not
/// taken them in yet; with more waiting it says it is still counting.
const UNFOLLOWED_COMMITS: u64 = 1_000;

/// During a refill or newest-first catch-up the totals can omit entire
/// chains, including ones which already have a parse.
fn followed(conn: &Connection) -> Result<Option<u64>> {
    if crate::schema::groups::recompute_queued(conn, "capture_facts")?
        || crate::writer::taking_in(conn)?.is_some()
    {
        return Ok(None);
    }
    Ok(Some(crate::index::file::index_position(conn)?.inputs))
}

/// A parser upgrade may skip a predecessor only if the totals include
/// every input. An earlier parse can have committed before its chain.
pub(crate) fn parser_versions_at(
    conn: &Connection,
    inputs: u64,
) -> Result<Option<std::collections::HashSet<String>>> {
    if followed(conn)? != Some(inputs) {
        return Ok(None);
    }
    Ok(Some(
        conn.all(&ChainTotal::ALL, [])?
            .into_iter()
            .map(|total| total.parser_version)
            .collect(),
    ))
}

/// The commits whose chains a count over `conn` adds to the totals: those
/// after the index's position. `None` while the totals leave more out than
/// that: the index is taking in the archive's commits from the newest, or
/// refilling the group these tables belong to.
fn unfollowed(conn: &Connection) -> Result<Option<(u64, u64)>> {
    let Some(after) = followed(conn)? else {
        return Ok(None);
    };
    let last = conn.scalar::<u64>(
        "SELECT coalesce((SELECT CAST(value AS INTEGER) FROM inputs.meta WHERE key = 'capture_commit'), 0)",
        [],
    )?;
    Ok((last.saturating_sub(after) <= UNFOLLOWED_COMMITS).then_some((after, last)))
}

/// Visit imported inputs, possibly more than once. For a point lookup,
/// restrict the chain scan to the path's inputs. The bounded tail can also
/// name imports elsewhere. During a refill or a large backlog, visit none
/// and let discovery use archive history.
pub(crate) fn visit_imports(
    conn: &Connection,
    at: Option<(&str, &[u8])>,
    mut visit: impl FnMut(String),
) -> Result<bool> {
    let Some((after, last)) = unfollowed(conn)? else {
        return Ok(false);
    };
    let filter = if at.is_some() {
        "AND input IN (SELECT input FROM inputs.observation WHERE machine=?3 AND path_bytes=?4)"
    } else {
        ""
    };
    let mut statement = conn.prepare_cached(&format!(
        "SELECT input FROM stored_chain WHERE finished {filter}
         UNION ALL
         SELECT input FROM inputs.revision
         WHERE commit_number > ?1 AND commit_number <= ?2 AND kind = 'imported'",
    ))?;
    let mut rows = match at {
        Some((machine, path)) => statement.query(rusqlite::params![after, last, machine, path])?,
        None => statement.query([after, last])?,
    };
    while let Some(row) = rows.next()? {
        visit(row.get(0)?);
    }
    Ok(true)
}

/// Whether stored_chain covers all capture commits visible in this read.
pub(crate) fn current(conn: &Connection) -> Result<bool> {
    Ok(unfollowed(conn)?.is_some_and(|(after, last)| after >= last))
}

/// A stored input always has a revision. With no unfinished chains,
/// every input belongs to an import. Only use the totals when they
/// include the entire capture history visible to the reader.
pub(crate) fn imports_only(conn: &Connection) -> Result<bool> {
    Ok(conn.scalar::<bool>(
        "SELECT NOT EXISTS(SELECT 1 FROM chain_total WHERE finished=0 AND chains>0)",
        [],
    )? && current(conn)?)
}

/// Every stored file's state by origin, judged against `contracts`, in
/// `conn`'s snapshot: the totals, with the chains of the last commits the
/// index has not taken in yet in place of what the totals hold of them.
pub(crate) fn file_counts(conn: &Connection, contracts: &[ParserContract]) -> Result<FileCounts> {
    let mut counts = BTreeMap::<(String, FileState), (u64, u64)>::new();
    let mut count = |totals: Vec<ChainTotal>, add: fn(u64, u64) -> u64| -> Result<()> {
        for total in totals {
            let contract = contracts
                .iter()
                .find(|contract| contract.origin() == total.format);
            let state = total.state(contract)?;
            let bytes = total.bytes(state);
            let sum = counts.entry((total.format, state)).or_default();
            *sum = (add(sum.0, total.chains), add(sum.1, bytes));
        }
        Ok(())
    };
    count(conn.all(&ChainTotal::ALL, [])?, u64::saturating_add)?;
    let unfollowed = unfollowed(conn)?;
    if let Some((after, through)) = unfollowed
        && after < through
    {
        let as_totals = |chains: &str| {
            Statement::<ChainTotal>::built(format!(
                "SELECT format, reads, refused, finished, parsed, parser_version, failure,
                    seen_to < stored AS grew, parsed_to < seen_to AS waits, 1 AS chains, stored,
                    stored - parsed_to AS unread FROM ({chains})"
            ))
        };
        let now = chains_of_commits();
        let before = format!(
            "SELECT c.* FROM ({now}) t CROSS JOIN main.stored_chain c
             ON c.input = t.input AND c.chain = t.chain"
        );
        let range = [after as i64, through as i64];
        count(conn.all(&as_totals(&now), range)?, u64::saturating_add)?;
        count(conn.all(&as_totals(&before), range)?, u64::saturating_sub)?;
    }
    Ok(FileCounts {
        counts: counts
            .into_iter()
            .filter(|(_, (count, _))| *count > 0)
            .map(|((origin, state), (count, bytes))| FileCount {
                origin,
                state,
                count,
                bytes,
            })
            .collect(),
        counting: unfollowed.is_none(),
    })
}

/// The rows of `stored_chain` alike with one of the totals that `?1` names.
pub(crate) const ALIKE: &str =
    "(c.format, c.reads, c.refused, c.finished, c.parsed, c.parser_version,
         c.failure, c.grew, c.waits) IN (
         SELECT value ->> 0, value ->> 1, value ->> 2, value ->> 3, value ->> 4,
             value ->> 5, value ->> 6, value ->> 7, value ->> 8 FROM json_each(?1))";

pub(crate) struct MatchingChains {
    pub(crate) keys: String,
    all_grew: bool,
}

impl MatchingChains {
    /// Only restrict a walk to stored_chain_unread when the totals prove
    /// that every matching chain has unseen bytes. A new parser or a newly
    /// finished import can require work at the same byte position.
    fn walk(&self) -> String {
        if self.all_grew {
            format!("c.seen_to < c.stored AND {ALIKE}")
        } else {
            ALIKE.to_owned()
        }
    }
}

/// The keys of the totals whose chains `contracts` puts in a state that
/// `wanted` accepts, for [`ALIKE`]; `None` when there are none.
fn alike(
    conn: &Connection,
    contracts: &[ParserContract],
    wanted: impl Fn(FileState) -> bool,
) -> Result<Option<MatchingChains>> {
    let mut keys = Vec::new();
    let mut all_grew = true;
    for total in conn.all(&ChainTotal::ALL, [])? {
        let contract = contracts
            .iter()
            .find(|contract| contract.origin() == total.format);
        if wanted(total.state(contract)?) {
            all_grew &= total.grew;
            keys.push(serde_json::json!([
                total.format,
                i64::from(total.reads),
                i64::from(total.refused),
                i64::from(total.finished),
                i64::from(total.parsed),
                total.parser_version,
                total.failure,
                i64::from(total.grew),
                i64::from(total.waits),
            ]));
        }
    }
    Ok(if keys.is_empty() {
        None
    } else {
        Some(MatchingChains {
            keys: serde_json::to_string(&keys)?,
            all_grew,
        })
    })
}

/// The receiving role on import member m needs parsing under rules ?2.
/// All three paths (startup, reader priority and dispatch) use this test.
pub(crate) const DUE_SIDECAR: &str = "m.sidecar IS NOT NULL AND m.body_hash IS NOT NULL
     AND NOT EXISTS (SELECT 1 FROM main.import_asset_sidecar s
        WHERE s.input = m.input AND s.revision = m.revision
          AND s.sidecar = m.sidecar AND s.version = ?2)";

/// The inputs with a chain to parse under the parser `versions`, or with a
/// role a later import declared for bytes already parsed, newest activity
/// first. `None` while the table leaves chains out ([`unfollowed`]).
pub(crate) fn pending_inputs(
    conn: &Connection,
    versions: &[(String, String)],
) -> Result<Option<Vec<String>>> {
    if unfollowed(conn)?.is_none() {
        return Ok(None);
    }
    let contracts: Vec<ParserContract> = versions
        .iter()
        .map(|(origin, version)| ParserContract::Expected {
            origin: origin.clone(),
            version: version.clone(),
        })
        .collect();
    let lagging = lagging(conn, &contracts)?;
    let chains = if let Some(matching) = &lagging {
        format!(
            "SELECT c.input FROM main.stored_chain c WHERE {} UNION",
            matching.walk()
        )
    } else {
        String::new()
    };
    let inputs = conn.values(
        &format!(
            "SELECT p.input FROM ({chains}
                 SELECT m.input FROM main.import_member m
                 WHERE {DUE_SIDECAR}) p
             LEFT JOIN main.catch_up_order w ON w.input = p.input
             ORDER BY w.observed_at DESC, p.input DESC"
        ),
        rusqlite::params![lagging.map(|matching| matching.keys), crate::assets::RULES],
    )?;
    Ok(Some(inputs))
}

/// The same pending states for the walk and for a foreground request.
pub(crate) fn lagging(
    conn: &Connection,
    contracts: &[ParserContract],
) -> Result<Option<MatchingChains>> {
    alike(conn, contracts, |state| state.missing().is_some())
}

/// Path hints for an identity with no parse yet. Prefer its own file
/// to the files of subagents in the directory named after it.
pub(crate) fn unparsed_naming(
    conn: &Connection,
    lagging: &MatchingChains,
    origin: &str,
    ids: &[String],
) -> Result<Vec<String>> {
    use std::os::unix::ffi::OsStrExt as _;
    let mut statement = conn.prepare_cached(&format!(
        "SELECT i.key, c.input, c.path FROM (
             SELECT c.input, (SELECT o.path_bytes FROM inputs.observation o
                 WHERE o.input = c.input AND o.path_bytes IS NOT NULL
                 ORDER BY o.number DESC LIMIT 1) AS path
             FROM (SELECT DISTINCT c.input FROM main.stored_chain c WHERE c.format = ?3 AND {}) c
             LIMIT -1
         ) c CROSS JOIN json_each(?2) i
         WHERE instr(c.input, i.value) > 0 OR instr(c.path, CAST(i.value AS BLOB)) > 0",
        lagging.walk()
    ))?;
    let mut rows = statement.query(rusqlite::params![
        lagging.keys,
        serde_json::to_string(ids)?,
        origin
    ])?;
    // A direct filename for one session must not hide another session's
    // only hint, which can be a directory name.
    let mut matches = vec![(false, Vec::new()); ids.len()];
    while let Some(row) = rows.next()? {
        let slot: usize = row.get(0)?;
        let id = ids[slot].as_str();
        let input: String = row.get(1)?;
        let path: Option<Vec<u8>> = row.get(2)?;
        let direct = input.contains(id)
            || path.is_some_and(|path| {
                std::path::Path::new(std::ffi::OsStr::from_bytes(&path))
                    .file_name()
                    .is_some_and(|name| name.to_string_lossy().contains(id))
            });
        let (has_direct, files) = &mut matches[slot];
        if direct && !*has_direct {
            files.clear();
            *has_direct = true;
        }
        if direct || !*has_direct {
            files.push(input);
        }
    }
    Ok(matches.into_iter().flat_map(|(_, files)| files).collect())
}

/// Whether everything inputs.db commits through `through` is parsed: no
/// chain still to parse has a byte that was committed by then. A chain read
/// again by an updated reader holds nothing back, since what the earlier
/// reader found of it is there.
pub(crate) fn parsed_through(
    conn: &Connection,
    contracts: &[ParserContract],
    through: u64,
) -> Result<bool> {
    let Some(behind) = alike(conn, contracts, |state| {
        matches!(state, FileState::NotRead | FileState::NewLines)
    })?
    else {
        return Ok(true);
    };
    let through = crate::to_i64(through, "inputs commit exceeds SQLite's integer range")?;
    let waiting: bool = conn.scalar(
        &format!(
            "SELECT EXISTS (SELECT 1 FROM main.stored_chain c
                 WHERE c.seen_to < c.stored AND {ALIKE}
                   AND EXISTS (SELECT 1 FROM inputs.extent e
                       WHERE e.input = c.input AND e.chain = c.chain
                         AND e.chain_offset + e.length > c.seen_to AND e.commit_number <= ?2))"
        ),
        rusqlite::params![behind.keys, through],
    )?;
    Ok(!waiting)
}

/// The rows this module declares statements for, for the every-statement test.
#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<ChainTotal>();
}

#[cfg(test)]
mod tests;
