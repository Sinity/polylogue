//! Rows committed after a position, read back in commit order: what a
//! follower of the archive takes in.
use super::Position;
use crate::row::{Rows as _, row};
use crate::{Reader, Result, StoreError};
use std::ops::ControlFlow;

/// The kinds of rows [`Reader::after`] reads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FollowedRows {
    pub revisions: bool,
    pub observations: bool,
    pub alternates: bool,
}

impl FollowedRows {
    pub const ALL: Self = Self {
        revisions: true,
        observations: true,
        alternates: true,
    };
}

/// One row of the record, at the position of the commit that wrote it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArchiveRow {
    Revision {
        position: Position,
        input: String,
        number: i64,
        chain: i64,
        length: u64,
    },
    Observation {
        position: Position,
        id: String,
        input: String,
        class: String,
    },
    Alternate {
        position: Position,
        id: String,
    },
}

impl ArchiveRow {
    pub fn position(&self) -> Position {
        match self {
            Self::Revision { position, .. }
            | Self::Observation { position, .. }
            | Self::Alternate { position, .. } => *position,
        }
    }
}

row! {
    struct RevisionSince {
        commit_number: i64,
        input: String,
        number: i64,
        chain: i64,
        length: i64,
    }
    statements {
        const AFTER = "SELECT commit_number AS commit_number, input, number, chain, length
            FROM inputs.revision WHERE commit_number > ?1 ORDER BY commit_number, input, number";
    }
}

row! {
    struct ObservationSince {
        commit_number: i64,
        id: String,
        input: String,
        class: String,
    }
    statements {
        const AFTER = "SELECT commit_number AS commit_number, id, input, kind AS class
            FROM inputs.observation WHERE commit_number > ?1 ORDER BY commit_number, id";
    }
}

row! {
    struct AlternateSince {
        commit_number: i64,
        id: String,
    }
    statements {
        const AFTER = "SELECT commit_number AS commit_number, id FROM authored.alternate
            WHERE commit_number > ?1 ORDER BY commit_number, id";
    }
}

fn commit(value: i64) -> rusqlite::Result<u64> {
    u64::try_from(value).map_err(|error| {
        rusqlite::Error::FromSqlConversionFailure(
            0,
            rusqlite::types::Type::Integer,
            Box::new(error),
        )
    })
}

impl Reader<'_> {
    /// Rows committed after `after`, of the kinds asked for: revisions and
    /// observations of `inputs.db` in its commit order (within one commit,
    /// revisions first, each in its natural key's order), then alternates
    /// of `authored.db` in its commit order. Each row's position is `after`
    /// with its own file's commit number.
    pub fn after(&self, after: Position, kinds: FollowedRows) -> Result<Vec<ArchiveRow>> {
        let conn = self.conn()?;
        let number = |value: u64| {
            i64::try_from(value)
                .map_err(|_| StoreError::Invalid("position exceeds the archive's range".into()))
        };
        let (inputs, authored) = (number(after.inputs)?, number(after.authored)?);
        let mut rows = Vec::new();
        if kinds.revisions {
            let _ = conn.each(&RevisionSince::AFTER, [inputs], |row| {
                rows.push((
                    0,
                    ArchiveRow::Revision {
                        position: Position {
                            inputs: commit(row.commit_number)?,
                            ..after
                        },
                        input: row.input,
                        number: row.number,
                        chain: row.chain,
                        length: u64::try_from(row.length).unwrap_or_default(),
                    },
                ));
                Ok(ControlFlow::Continue(()))
            })?;
        }
        if kinds.observations {
            let _ = conn.each(&ObservationSince::AFTER, [inputs], |row| {
                rows.push((
                    1,
                    ArchiveRow::Observation {
                        position: Position {
                            inputs: commit(row.commit_number)?,
                            ..after
                        },
                        id: row.id,
                        input: row.input,
                        class: row.class,
                    },
                ));
                Ok(ControlFlow::Continue(()))
            })?;
        }
        if kinds.alternates {
            let _ = conn.each(&AlternateSince::AFTER, [authored], |row| {
                rows.push((
                    2,
                    ArchiveRow::Alternate {
                        position: Position {
                            authored: commit(row.commit_number)?,
                            ..after
                        },
                        id: row.id,
                    },
                ));
                Ok(ControlFlow::Continue(()))
            })?;
        }
        // Each kind is read in its file's commit order; a stable sort keeps
        // that order within a commit, and the authored rows after.
        rows.sort_by_key(|(kind, row)| match row {
            ArchiveRow::Alternate { position, .. } => (1, position.authored, *kind),
            _ => (0, row.position().inputs, *kind),
        });
        Ok(rows.into_iter().map(|(_, row)| row).collect())
    }
}

#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<RevisionSince>();
    check.row::<ObservationSince>();
    check.row::<AlternateSince>();
}
