//! What a reply is missing, read from the index snapshot of the read:
//! every chain's status as the model judges it, sessions pending their
//! details and texts pending search.
use super::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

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
    #[serde(default, skip_serializing_if = "is_zero")]
    pub bytes: u64,
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

/// How many tool results have an output file that a search does not read
/// whole.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UnreadOutputs {
    /// The archive does not hold the file.
    pub absent: u64,
    /// Only its beginning is read.
    pub part: u64,
    /// It is not text.
    pub binary: u64,
}

/// Every stored file's state by origin.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FileCounts {
    pub counts: Vec<FileCount>,
    /// The index is still taking in which files are stored, so the counts
    /// leave some out: after an upgrade that takes them in again, or with
    /// many commits waiting.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub counting: bool,
}

impl FileCounts {
    /// The files waiting ends: not read, read again, new lines, per origin,
    /// and while the counts leave files out, that they do.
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
            .chain(
                self.counting
                    .then(|| Missing::new(MissingKind::FilesBeingCounted)),
            )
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

impl Reader<'_> {
    /// What a reply over this read's snapshot is missing. `own` is the
    /// session a reply goes to, which is being written as it asks: its own
    /// pending summary is not work it waits on.
    pub fn missing(
        &self,
        contracts: &[ParserContract],
        own: Option<&polylogue_model::SessionId>,
    ) -> Result<Vec<Missing>> {
        self.gaps(&self.file_counts(contracts)?, own, None)
    }

    /// Use the same snapshot's file counts and (when available) the total
    /// queue size, which includes active sessions.
    pub fn status_missing(&self, files: &FileCounts, pending: Option<u64>) -> Result<Vec<Missing>> {
        self.gaps(files, None, pending)
    }

    fn gaps(
        &self,
        files: &FileCounts,
        own: Option<&polylogue_model::SessionId>,
        pending: Option<u64>,
    ) -> Result<Vec<Missing>> {
        let token = self.scope_token();
        let own = match own {
            Some(session) => self.session_pk(session)?,
            None => None,
        };
        let conn = self.conn()?;
        let mut missing = files.missing();
        if let Some(pending) = pending {
            if pending > 0 {
                missing.push(Missing::counted(
                    MissingKind::SessionDetails,
                    pending,
                    false,
                ));
            }
        } else {
            // Bounded counts: this runs for every reply. A pending summary
            // counts once its session has had no new activity for the quiet
            // interval: an agent writing continuously keeps re-marking its
            // session, and that session is current as far as it is written.
            let (sessions, more) = bounded(
                conn,
                &format!(
                    "SELECT 1 FROM main.summary_pending WHERE {MARKED_AT} <= ?1 AND session_pk IS NOT ?2"
                ),
                rusqlite::params![quiet_since(), own],
            )?;
            if sessions > 0 {
                let behind = conn.scalar::<bool>(
                    &format!(
                        "SELECT EXISTS (SELECT 1 FROM main.summary_pending p
                         WHERE {MARKED_AT} <= ?2 AND session_pk IS NOT ?3 AND {})",
                        crate::summary::behind("p.session_pk")
                    ),
                    rusqlite::params![
                        serde_json::to_string(&*crate::summary::VERSIONS)?,
                        quiet_since(),
                        own
                    ],
                )?;
                missing.push(Missing {
                    only_new_lines: !behind,
                    ..Missing::counted(MissingKind::SessionDetails, sessions, more)
                });
            }
        }
        let (texts, more) = bounded(
            conn,
            "SELECT 1 FROM main.output_pending UNION ALL SELECT 1 FROM main.prose_pending",
            [],
        )?;
        if texts > 0 {
            // A queue past the bound is not looked through in every reply.
            let gap = more
                || crate::search::files::refilling(conn)?
                || crate::search::files::new_session_waits(conn)?;
            missing.push(Missing {
                only_new_lines: !gap,
                ..Missing::counted(MissingKind::SearchText, texts, more)
            });
        }
        // These groups stand empty from the upgrade until their step commits.
        for (group, kind) in [
            ("summary", MissingKind::SessionDetails),
            ("search", MissingKind::SearchText),
            ("places", MissingKind::Places),
            ("live", MissingKind::LiveStates),
        ] {
            if crate::schema::groups::recompute_queued(conn, group)? {
                missing.push(Missing::new(kind));
            }
        }
        token.check()?;
        Ok(missing)
    }

    /// How many tool results have an output file that a search does not read
    /// whole, of the sessions `named` finds or else of all.
    pub fn unread_outputs(
        &self,
        named: Option<&crate::query::compile::IdCheck>,
    ) -> Result<UnreadOutputs> {
        let conn = self.conn()?;
        // `s.id IN` finds the sessions; of all sessions one row counts.
        let (sessions, params) = match named {
            Some(named) => (
                format!("SELECT pk FROM main.session WHERE id IN ({})", named.sql),
                crate::selection::values(&named.params),
            ),
            None => ("SELECT 0".to_owned(), Vec::new()),
        };
        let mut statement = conn.prepare(&format!(
            "SELECT coalesce(sum(results) FILTER (WHERE state = 'absent'), 0),
                    coalesce(sum(results) FILTER (WHERE state = 'part'), 0),
                    coalesce(sum(results) FILTER (WHERE state = 'binary'), 0)
             FROM main.output_unread WHERE session_pk IN ({sessions})"
        ))?;
        Ok(
            statement.query_row(rusqlite::params_from_iter(params), |row| {
                let count = |column| row.get::<_, i64>(column).map(i64::unsigned_abs);
                Ok(UnreadOutputs {
                    absent: count(0)?,
                    part: count(1)?,
                    binary: count(2)?,
                })
            })?,
        )
    }

    /// Whether this index is still being filled from empty: it records why
    /// it started empty until its first fill has finished.
    pub fn index_filling(&self) -> Result<bool> {
        Ok(crate::index::file::IndexStart::recorded(self.conn()?)?.is_some())
    }

    /// Whether no stored file still to parse can hold a row at or after
    /// `since`, in milliseconds. While the index is filled from empty, a
    /// file read in part counts as still to parse.
    pub fn parsed_since(&self, contracts: &[ParserContract], since: i64) -> Result<bool> {
        check_contracts(contracts)?;
        let filling = self.index_filling()?;
        crate::stored_chains::parsed_since(self.conn()?, contracts, since, filling)
    }

    /// Whether this read's snapshot holds everything the archive held at
    /// `position`: the index has taken in its commits, and every byte
    /// committed by then is parsed.
    pub fn holds(
        &self,
        contracts: &[ParserContract],
        position: &crate::archive::writer::Position,
    ) -> Result<bool> {
        check_contracts(contracts)?;
        let conn = self.conn()?;
        Ok(
            crate::index::file::index_position(conn)?.index_covers(position)
                && crate::stored_chains::parsed_through(conn, contracts, position.inputs)?,
        )
    }

    /// Every stored file's state by origin, in this read's snapshot.
    pub fn file_counts(&self, contracts: &[ParserContract]) -> Result<FileCounts> {
        check_contracts(contracts)?;
        crate::stored_chains::file_counts(self.conn()?, contracts)
    }
}

/// The time (Unix ms) before which a session last changed for its pending
/// summary to be due.
fn quiet_since() -> i64 {
    polylogue_model::Timestamp::from(jiff::Timestamp::now()).unix_ms()
        - crate::summary::QUIET_FOR.as_millis() as i64
}

/// When a pending summary's session last changed: the newest activity time
/// of the chains that marked it, or the last background write that started
/// its quiet interval again, whichever is later.
const MARKED_AT: &str = "max(coalesce(waiting_since, 0), coalesce(observed_at, 0))";

/// The rows of `sql` counted up to [`COUNT_BOUND`], and whether it stopped there.
fn bounded(conn: &Connection, sql: &str, params: impl rusqlite::Params) -> Result<(u64, bool)> {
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
