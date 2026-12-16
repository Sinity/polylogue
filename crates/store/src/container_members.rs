//! Checks a container membership before it is stored: positions and
//! lengths fit, the kind and format are named, and no container holds itself.
//! Records a membership, with every container it is nested in, in
//! `inputs.container` and `inputs.container_member`.
use crate::{Batch, InContainer, Result, StoreError};
use rusqlite::{Connection, params};
pub(crate) fn container_of(batch: &Batch) -> Option<&InContainer> {
    batch.observation.as_ref()?.container.as_ref()
}

/// The membership's shape, through every container it is nested in.
pub(crate) fn check_shape(container: &InContainer) -> Result<InContainer> {
    let mut level = Some(container);
    let mut seen = Vec::new();
    while let Some(container) = level {
        for value in [
            container.position,
            container.container_length,
            container.member_count,
        ]
        .into_iter()
        .chain(container.stored_length)
        .chain(
            container
                .directories
                .iter()
                .map(|directory| directory.position),
        ) {
            i64::try_from(value).map_err(|_cause| {
                StoreError::Internal("a container position or length exceeds SQLite's range".into())
            })?;
        }
        if container.kind.is_empty() || container.format.is_empty() {
            return Err(StoreError::Internal(
                "a container member's kind or format is empty".into(),
            ));
        }
        if seen.contains(&container.container) {
            return Err(StoreError::Internal("a container holds itself".into()));
        }
        seen.push(container.container);
        level = container.within.as_deref();
    }
    Ok(container.clone())
}

/// Records `container` and each container it is nested in, each once: a
/// repeated import adds no row. The innermost member is `input` with its
/// decoded `length`; a refused member or a directory has no input. A member
/// refused before and stored now gains its input. Returns
/// whether the innermost container's row and its member's row were new.
pub(crate) fn record(
    tx: &Connection,
    container: Option<&InContainer>,
    input: Option<&str>,
    length: Option<i64>,
    seq: i64,
) -> Result<(bool, bool)> {
    let mut first = None;
    let mut member = container.map(|c| (c, input, None, length));
    while let Some((c, input, nested, member_length)) = member {
        let new_container = tx
            .prepare_cached(
                "INSERT OR IGNORE INTO inputs.container(hash, format, length, member_count,
                     commit_number)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
            )?
            .execute(params![
                c.container.0.as_slice(),
                c.format,
                c.container_length as i64,
                c.member_count as i64,
                seq,
            ])?;
        let new_member = tx
            .prepare_cached(
                "INSERT INTO inputs.container_member(container, position, path_bytes,
                     kind, length, stored_length, checksum, modified_at, input, nested,
                     commit_number)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
                 ON CONFLICT(container, position) DO UPDATE SET input = excluded.input
                 WHERE container_member.input IS NULL AND excluded.input IS NOT NULL
                   AND container_member.kind = 'file' AND excluded.kind = 'file'",
            )?
            .execute(params![
                c.container.0.as_slice(),
                c.position as i64,
                c.path_bytes,
                c.kind,
                member_length,
                c.stored_length.map(|length| length as i64),
                c.checksum,
                c.modified_at,
                input,
                nested,
                seq,
            ])?;
        first.get_or_insert((new_container == 1, new_member == 1));
        for directory in &c.directories {
            tx.prepare_cached(
                "INSERT OR IGNORE INTO inputs.container_member(container, position,
                     path_bytes, kind, modified_at, commit_number)
                 VALUES (?1, ?2, ?3, 'directory', ?4, ?5)",
            )?
            .execute(params![
                c.container.0.as_slice(),
                directory.position as i64,
                directory.path_bytes,
                directory.modified_at,
                seq,
            ])?;
        }
        member = c.within.as_deref().map(|within| {
            (
                within,
                None,
                Some(c.container.0.to_vec()),
                Some(c.container_length as i64),
            )
        });
    }
    Ok(first.unwrap_or((false, false)))
}

/// A container entry no stored input carries: a refused member (a file,
/// with its decoded length) or a directory of a container none of whose
/// members was stored. Recording it keeps the container's listing whole.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnstoredMember {
    pub place: InContainer,
    pub length: Option<u64>,
}

impl UnstoredMember {
    pub(crate) fn record(&self, tx: &Connection, seq: i64) -> Result<()> {
        let place = check_shape(&self.place)?;
        let length = match (place.kind.as_str(), self.length) {
            ("file", Some(length)) => Some(i64::try_from(length).map_err(|_cause| {
                StoreError::Internal("a member length exceeds SQLite's range".into())
            })?),
            ("directory", None) => None,
            _ => {
                return Err(StoreError::Internal(
                    "an unstored member is a file with its length or a directory".into(),
                ));
            }
        };
        record(tx, Some(&place), None, length, seq)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
