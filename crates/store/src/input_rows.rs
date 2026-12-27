//! The archive rows one stored step of an input writes: its revision, the
//! extents its new bytes fill and the observation that found them, each at
//! the commit number `seq` in `inputs.db` (attached as `inputs`).
use crate::read::RevisionPoint;
use crate::staging::PreparedBytes;
use crate::{ConnExt as _, Observation, Result, StoreError};
use rusqlite::{Connection, params};

polylogue_model::stored_names! {
    /// What made a revision: a location's first bytes, an imported file,
    /// bytes appended to its chain, or a rewrite that starts a chain.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
    pub enum RevisionKind {
        First => "first",
        Imported => "imported",
        Appended => "appended",
        Rewritten => "rewritten",
    }
}

polylogue_model::stored_names! {
    /// What an observation found at a location.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
    pub enum ObservationClass {
        First => "first",
        Appended => "appended",
        Rewritten => "rewritten",
        Deleted => "deleted",
        Back => "back",
        Imported => "imported",
    }
}

/// What one observation found, with the revision or the chain it names and
/// the length of that.
pub(crate) enum Found {
    /// A revision this step stored, or an import's bytes stored before.
    Stored(RevisionKind, RevisionPoint),
    /// Exactly a stored revision again.
    Back(RevisionPoint),
    /// Only the first `length` bytes of a chain.
    Prefix { chain: i64, length: u64 },
    /// Gone from its location.
    Deleted,
}

pub(crate) fn input(tx: &Connection, id: &str, origin: &str) -> Result<()> {
    tx.prepare_cached("INSERT OR IGNORE INTO inputs.input(id, origin) VALUES (?1, ?2)")?
        .execute(params![id, origin])?;
    Ok(())
}

/// A new revision, or a later range of the read that stored it, which gives
/// it its new length. It carries when its bytes were read and the file's
/// times then: what the next look at an unchanged location compares with,
/// since an append there writes no observation. `compared_length` is given
/// when only the end of the bytes before it was compared with the file.
pub(crate) fn revision(
    tx: &Connection,
    input: &str,
    kind: RevisionKind,
    point: RevisionPoint,
    compared_length: Option<u64>,
    seen: Option<&Observation>,
    seq: i64,
) -> Result<()> {
    let facts = seen.and_then(|seen| seen.facts);
    tx.prepare_cached(
        "INSERT INTO inputs.revision(input, number, kind, chain, length, seen_at,
             file_mtime_ns, file_ctime_ns, commit_number, compared_length)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
         ON CONFLICT(input, number) DO UPDATE SET length = excluded.length",
    )?
    .execute(params![
        input,
        point.number,
        kind.as_str(),
        point.chain,
        crate::to_i64(point.length, "input exceeds archive address space")?,
        seen.map(|seen| seen.seen_at_ms),
        facts.map(|facts| facts.mtime_ns as i64),
        facts.map(|facts| facts.ctime_ns as i64),
        seq,
        compared_length.map(|length| length as i64),
    ])?;
    Ok(())
}

/// A file was read whole and holds exactly revision `number`.
pub(crate) fn compared(tx: &Connection, input: &str, number: i64) -> Result<()> {
    tx.prepare_cached(
        "UPDATE inputs.revision SET compared_length = length
         WHERE input = ?1 AND number = ?2 AND compared_length < length",
    )?
    .execute(params![input, number])?;
    Ok(())
}

/// The chain revision `number` starts.
pub(crate) fn chain(tx: &Connection, input: &str, number: i64, seq: i64) -> Result<()> {
    tx.prepare_cached(
        "INSERT INTO inputs.chain(input, number, commit_number) VALUES (?1, ?2, ?3)",
    )?
    .execute(params![input, number, seq])?;
    Ok(())
}

/// Where a step's bytes sit in their chain from `offset` on, one extent per
/// blob. Empty bytes have none. A stored extent never changes.
pub(crate) fn extents(
    tx: &Connection,
    input: &str,
    chain: i64,
    mut offset: u64,
    parts: &[PreparedBytes],
    seq: i64,
) -> Result<()> {
    // Bytes at a wrong place would read back as text that looks right.
    let end: i64 = tx.scalar(
        "SELECT coalesce((SELECT chain_offset + length FROM inputs.extent
             WHERE input = ?1 AND chain = ?2 ORDER BY chain_offset DESC LIMIT 1), 0)",
        params![input, chain],
    )?;
    if end as u64 != offset {
        return Err(StoreError::internal(
            "new bytes must begin where the chain's stored bytes end",
        ));
    }
    for part in parts.iter().filter(|part| !part.is_empty()) {
        let written = tx
            .prepare_cached(
                "INSERT INTO inputs.extent(input, chain, chain_offset, length, blob, blob_offset,
                     commit_number)
                 VALUES (?1, ?2, ?3, ?4, ?5, 0, ?6) ON CONFLICT DO NOTHING",
            )?
            .execute(params![
                input,
                chain,
                offset as i64,
                part.len() as i64,
                &part.hash().0[..],
                seq
            ])?;
        if written == 0 {
            return Err(StoreError::internal("a stored extent cannot be replaced"));
        }
        offset += part.len();
    }
    Ok(())
}

/// One look at a location that found something, and the containers the
/// bytes were read from.
pub(crate) fn observation(
    tx: &Connection,
    input: &str,
    id: &str,
    o: &Observation,
    found: &Found,
    details: Option<&str>,
    seq: i64,
) -> Result<()> {
    let container = o
        .container
        .as_ref()
        .map(crate::container_members::check_shape)
        .transpose()?;
    let (class, revision, chain, length) = match *found {
        Found::Stored(kind, point) => {
            let class = match kind {
                RevisionKind::First => ObservationClass::First,
                RevisionKind::Imported => ObservationClass::Imported,
                RevisionKind::Appended => ObservationClass::Appended,
                RevisionKind::Rewritten => ObservationClass::Rewritten,
            };
            (class, Some(point.number), None, Some(point.length))
        }
        Found::Back(point) => (
            ObservationClass::Back,
            Some(point.number),
            None,
            Some(point.length),
        ),
        Found::Prefix { chain, length } => {
            if crate::source::chain_length(tx, input, chain)?.is_none_or(|stored| stored <= length)
            {
                return Err(StoreError::internal(
                    "a file seen holding a prefix names a chain no longer than it",
                ));
            }
            (ObservationClass::Back, None, Some(chain), Some(length))
        }
        Found::Deleted => (ObservationClass::Deleted, None, None, None),
    };
    let length = length
        .map(|length| crate::to_i64(length, "input exceeds archive address space"))
        .transpose()?;
    tx.prepare_cached(
        "INSERT OR IGNORE INTO inputs.machine(id, host, first_seen_at) VALUES (?1, ?2, ?3)",
    )?
    .execute(params![o.machine, o.host, o.seen_at_ms])?;
    let facts = o.facts;
    tx.prepare_cached(
        "INSERT INTO inputs.observation(id, input, machine, kind, revision, length,
             file_device, file_inode, file_length, file_mtime_ns, file_ctime_ns,
             polylogue_version, seen_at, commit_number, details_json, chain, path_bytes,
             host)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17,
             ?18)",
    )?
    .execute(params![
        id,
        input,
        o.machine,
        class.as_str(),
        revision,
        length,
        facts.map(|facts| facts.device as i64),
        facts.map(|facts| facts.inode as i64),
        facts.map(|facts| facts.size as i64),
        facts.map(|facts| facts.mtime_ns as i64),
        facts.map(|facts| facts.ctime_ns as i64),
        env!("CARGO_PKG_VERSION"),
        o.seen_at_ms,
        seq,
        details,
        chain,
        o.path_bytes,
        o.host,
    ])?;
    // The member's container and every container it is nested in, each
    // recorded once: a repeated import adds no row.
    let (new_container, new_member) =
        crate::container_members::record(tx, container.as_ref(), Some(input), length, seq)?;
    // A native encoding can be sighted at another path or by another input.
    // Only the framing and lengths are intrinsic.
    if let Some(c) = &container
        && c.format == "zstd"
        && class != ObservationClass::Imported
    {
        let same = c.within.is_none()
            && c.position == 0
            && c.member_count == 1
            && c.kind == "file"
            && c.stored_length == Some(c.container_length)
            && c.directories.is_empty()
            && ((new_container && new_member)
                || tx.scalar::<bool>(
                    "SELECT EXISTS(SELECT 1 FROM inputs.container c
                     JOIN inputs.container_member m ON m.container=c.hash
                     WHERE c.hash=?1 AND c.format='zstd' AND c.length=?2 AND c.member_count=1
                       AND m.position=0 AND m.kind='file' AND m.length=?3 AND m.stored_length=?2)",
                    params![c.container.0.as_slice(), c.container_length as i64, length],
                )?);
        if !same {
            return Err(StoreError::Conflict(
                "inconsistent native zstd member".into(),
            ));
        }
    }
    Ok(())
}
