//! The archive rows one stored step of an input writes: its revision, the
//! extents its new bytes fill and the observation that found them, each at
//! the commit number `seq` in `inputs.db` (attached as `inputs`).
use crate::read::RevisionPoint;
use crate::row::{Rows as _, row};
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

/// This archive among the recorders of its entries.
const HERE: i64 = 1;

/// What names one entry: who recorded it, its sequence number there and the
/// number of the revision and observation it makes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EntryNumber {
    pub recorder: i64,
    pub sequence: i64,
    pub number: i64,
}

impl EntryNumber {
    /// The next entry this archive records, of `input` and seen at
    /// `seen_at_ms`.
    pub fn next(conn: &Connection, input: &str, seen_at_ms: Option<i64>) -> Result<Self> {
        let sequence: i64 =
            conn.scalar("SELECT sequence FROM inputs.recorder WHERE pk = ?1", [HERE])?;
        Ok(Self {
            recorder: HERE,
            sequence: sequence + 1,
            number: Self::number(Self::newest(conn, input)?, seen_at_ms, Self::digits(conn)?),
        })
    }

    /// The last three digits of every number this archive gives. `None` only
    /// in a test archive that counts ([`COUNTING`]).
    pub fn digits(conn: &Connection) -> Result<Option<i64>> {
        let id: String = conn.scalar("SELECT id FROM inputs.recorder WHERE pk = ?1", [HERE])?;
        #[cfg(any(test, feature = "fixture"))]
        if id.starts_with(COUNTING) {
            return Ok(None);
        }
        Ok(Some(digits_of(&id)))
    }

    /// The number of the newest entry of `input`; 0 before the first.
    pub fn newest(conn: &Connection, input: &str) -> Result<i64> {
        conn.scalar(
            "SELECT max(
                 ifnull((SELECT number FROM inputs.revision WHERE input = ?1
                         ORDER BY number DESC LIMIT 1), 0),
                 ifnull((SELECT number FROM inputs.observation WHERE input = ?1
                         ORDER BY id DESC LIMIT 1), 0))",
            [input],
        )
    }

    /// The number of an entry whose input's newest is `newest`: its time in
    /// milliseconds followed by the archive's three `digits`, raised above
    /// that by whole milliseconds so it orders them even when the clock went
    /// back. Two archives that share the newest entry then number their next
    /// ones apart. Other inputs have no part in it, so a file captured alone
    /// or among others is numbered alike.
    pub fn number(newest: i64, seen_at_ms: Option<i64>, digits: Option<i64>) -> i64 {
        let time = seen_at_ms.unwrap_or(0).saturating_mul(1000);
        let Some(digits) = digits else {
            return time.max(newest + 1);
        };
        let time = time.saturating_add(digits);
        if time > newest {
            time
        } else {
            newest + 1 + (digits - (newest + 1)).rem_euclid(1000)
        }
    }

    /// Makes this the last entry this archive recorded.
    pub fn record(self, tx: &Connection) -> Result<()> {
        tx.prepare_cached("UPDATE inputs.recorder SET sequence = ?2 WHERE pk = ?1")?
            .execute(params![self.recorder, self.sequence])?;
        Ok(())
    }
}

/// How the ID of a test archive starts that ends its numbers with no digits
/// of its own: without times its entries are 1, 2, 3.
#[cfg(any(test, feature = "fixture"))]
pub(crate) const COUNTING: &str = "c0c0c0c0";

/// The three digits that end the numbers the archive `id` gives.
pub(crate) fn digits_of(id: &str) -> i64 {
    let hash = polylogue_model::BlobHash::of(id.as_bytes()).0;
    i64::from(u32::from_be_bytes([hash[0], hash[1], hash[2], hash[3]]) % 1000)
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
    /// Gone from its location, where this revision was the newest.
    Deleted(RevisionPoint),
}

pub(crate) fn input(tx: &Connection, id: &str, origin: &str) -> Result<()> {
    tx.prepare_cached("INSERT OR IGNORE INTO inputs.input(id, origin) VALUES (?1, ?2)")?
        .execute(params![id, origin])?;
    Ok(())
}

row! {
    /// One revision as inputs.db keeps it.
    pub(crate) struct RevisionRow {
        pub input: String,
        pub number: i64,
        pub kind: RevisionKind,
        pub chain: i64,
        pub length: i64,
        pub seen_at: Option<i64>,
        pub file_mtime_ns: Option<i64>,
        pub file_ctime_ns: Option<i64>,
        pub compared_length: Option<i64>,
        pub recorder: i64,
        pub sequence: i64,
        pub commit_number: i64,
    }
    statements {
        pub(crate) const INSERT = "INSERT INTO inputs.revision(input, number, kind, chain, length,
                seen_at, file_mtime_ns, file_ctime_ns, compared_length, recorder, sequence,
                commit_number)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)";
        pub(crate) const OF_ENTRY = "SELECT input, number, kind, chain, length, seen_at,
                file_mtime_ns, file_ctime_ns, compared_length, recorder, sequence, commit_number
            FROM inputs.revision WHERE recorder = ?1 AND sequence = ?2";
    }
}

row! {
    /// One observation as inputs.db keeps it.
    pub(crate) struct ObservationRow {
        pub id: String,
        pub number: i64,
        pub recorder: i64,
        pub sequence: i64,
        pub input: String,
        pub machine: String,
        pub host: Option<String>,
        pub kind: ObservationClass,
        pub revision: Option<i64>,
        pub chain: Option<i64>,
        pub length: Option<i64>,
        pub file_device: Option<i64>,
        pub file_inode: Option<i64>,
        pub file_length: Option<i64>,
        pub file_mtime_ns: Option<i64>,
        pub file_ctime_ns: Option<i64>,
        pub details_json: Option<String>,
        pub seen_at: i64,
        pub commit_number: i64,
        pub path_bytes: Vec<u8>,
    }
    statements {
        pub(crate) const INSERT = "INSERT INTO inputs.observation(id, number, recorder, sequence,
                input, machine, host, kind, revision, chain, length, file_device, file_inode,
                file_length, file_mtime_ns, file_ctime_ns, details_json, seen_at, commit_number,
                path_bytes)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17,
                ?18, ?19, ?20)";
        pub(crate) const OF_ENTRY = "SELECT id, number, recorder, sequence, input, machine, host,
                kind, revision, chain, length, file_device, file_inode, file_length,
                file_mtime_ns, file_ctime_ns, details_json, seen_at, commit_number, path_bytes
            FROM inputs.observation WHERE recorder = ?1 AND sequence = ?2";
        // An append that found the file still in its place writes no
        // observation: the one before it says where that is.
        pub(crate) const BEFORE = "SELECT id, number, recorder, sequence, input, machine, host,
                kind, revision, chain, length, file_device, file_inode, file_length,
                file_mtime_ns, file_ctime_ns, details_json, seen_at, commit_number, path_bytes
            FROM inputs.observation INDEXED BY observation_input
            WHERE input = ?1 AND recorder = ?2 AND id < ?3 ORDER BY id DESC LIMIT 1";
    }
}

#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<RevisionRow>();
    check.row::<ObservationRow>();
}

impl ObservationRow {
    /// The last observation of `input` by `recorder` before entry `number`.
    pub fn before(
        conn: &Connection,
        input: &str,
        recorder: i64,
        number: i64,
    ) -> Result<Option<Self>> {
        conn.maybe(
            &Self::BEFORE,
            params![input, recorder, observation_id(number, input)],
        )
    }

    /// Whether the file was there, and `other` finds the same one.
    pub fn still_there(&self, other: &Location<'_>) -> bool {
        self.kind != ObservationClass::Deleted
            && self.machine == other.machine
            && self.path_bytes == other.path_bytes
            && self.file_device.is_some()
            && (self.file_device, self.file_inode) == (other.device, other.inode)
    }
}

/// A file as an observation identifies it.
pub(crate) struct Location<'a> {
    pub machine: &'a str,
    pub path_bytes: &'a [u8],
    pub device: Option<i64>,
    pub inode: Option<i64>,
}

/// What a step stores as a new revision.
pub(crate) struct NewRevision {
    pub kind: RevisionKind,
    pub point: RevisionPoint,
    pub compared_length: Option<u64>,
}

/// A new revision. It carries when its bytes were read and the file's
/// times then: what the next look at an unchanged location compares with,
/// since an append there writes no observation. `compared_length` is given
/// when only the end of the bytes before it was compared with the file.
pub(crate) fn revision(
    tx: &Connection,
    input: &str,
    new: NewRevision,
    seen: Option<&Observation>,
    entry: EntryNumber,
    seq: i64,
) -> Result<()> {
    let facts = seen.and_then(|seen| seen.facts);
    tx.insert(
        &RevisionRow::INSERT,
        &RevisionRow {
            input: input.into(),
            number: new.point.number,
            kind: new.kind,
            chain: new.point.chain,
            length: crate::to_i64(new.point.length, "input exceeds archive address space")?,
            seen_at: seen.map(|seen| seen.seen_at_ms),
            file_mtime_ns: facts.map(|facts| facts.mtime_ns as i64),
            file_ctime_ns: facts.map(|facts| facts.ctime_ns as i64),
            compared_length: new.compared_length.map(|length| length as i64),
            recorder: entry.recorder,
            sequence: entry.sequence,
            commit_number: seq,
        },
    )
}

/// A file was read whole and holds exactly revision `number`, of which only
/// the end was compared when it was stored.
pub(crate) fn compared(tx: &Connection, input: &str, number: i64) -> Result<()> {
    tx.prepare_cached(
        "UPDATE inputs.revision SET agreed = 1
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

/// An observation's ID sorts by its entry's number, in fixed-width hex, and
/// is the same in every archive that holds the entry.
pub(crate) fn observation_id(number: i64, input: &str) -> String {
    format!("{number:016x}-{input}")
}

/// Read the entry number and input from an observation index key.
pub(crate) fn observation_key(id: &str) -> Result<(i64, &str)> {
    let (number, input) = id
        .split_once('-')
        .filter(|(number, _)| number.len() == 16)
        .ok_or_else(|| StoreError::stored_data("invalid observation ID"))?;
    let number = i64::from_str_radix(number, 16)
        .map_err(|error| StoreError::stored_data(format!("invalid observation number: {error}")))?;
    Ok((number, input))
}

/// One look at a location that found something, and the containers the
/// bytes were read from.
pub(crate) fn observation(
    tx: &Connection,
    input: &str,
    entry: EntryNumber,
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
        Found::Deleted(point) => (ObservationClass::Deleted, Some(point.number), None, None),
    };
    let length = length
        .map(|length| crate::to_i64(length, "input exceeds archive address space"))
        .transpose()?;
    tx.prepare_cached(
        "INSERT OR IGNORE INTO inputs.machine(id, host, first_seen_at) VALUES (?1, ?2, ?3)",
    )?
    .execute(params![o.machine, o.host, o.seen_at_ms])?;
    let facts = o.facts;
    tx.insert(
        &ObservationRow::INSERT,
        &ObservationRow {
            id: observation_id(entry.number, input),
            number: entry.number,
            recorder: entry.recorder,
            sequence: entry.sequence,
            input: input.into(),
            machine: o.machine.clone(),
            host: Some(o.host.clone()),
            kind: class,
            revision,
            chain,
            length,
            file_device: facts.map(|facts| facts.device as i64),
            file_inode: facts.map(|facts| facts.inode as i64),
            file_length: facts.map(|facts| facts.size as i64),
            file_mtime_ns: facts.map(|facts| facts.mtime_ns as i64),
            file_ctime_ns: facts.map(|facts| facts.ctime_ns as i64),
            details_json: details.map(str::to_owned),
            seen_at: o.seen_at_ms,
            commit_number: seq,
            path_bytes: o.path_bytes.clone(),
        },
    )?;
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
