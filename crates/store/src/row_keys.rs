//! Finding a row by a hash or an ID without an index ordered by it. Hashes
//! and IDs arrive in no order, so every new entry of such an index lands on
//! a leaf of its own: with a transaction's worth of entries spread over
//! thousands of leaves, each entry costs a whole page written to the log
//! and copied into the index, hundreds of times its own size.
//!
//! Instead the rows themselves are the record of what was added last. A
//! table's row keys only grow, and `row_key_state.through` names the last
//! row merged. Rows after it are held in memory, by the first eight bytes
//! of their hash (or of the hash of their ID); rows up to it are in the
//! table's key table, which maps those eight bytes to the row. Once the
//! rows held in memory are an eighth of the merged ones (and at least
//! [`ROUND_MIN`]), a round merges them in the order of their keys, a slice
//! per step, each step a transaction of its own between two of the
//! writer's batches: every leaf of the key table is then written once per
//! round, and an entry costs about its own sixteen bytes eight times over
//! the life of the index.
//!
//! Between rounds the same writer saves complete blocks of unmerged pairs
//! in row order. After a restart only the suffix after the last block needs
//! a scan of the wide source table. No block is needed for correctness:
//! an index gaining this table starts with the same scan as before, and
//! advancing the merge position retires the covered blocks atomically.
//!
//! A lookup takes the candidates of both and reads their rows: a candidate
//! counts only when its row holds the wanted hash or ID. So an entry left
//! by a row since removed, or by a transaction that did not commit, is
//! ignored, and nothing here needs undoing when a transaction is rolled
//! back. The rows held in memory are shared by every connection of the
//! process: the connection that writes brings them up to its own
//! transaction, a reader up to its own snapshot, and a reader whose
//! snapshot is older than what they cover reads the rows after its
//! `through` from the table instead.

use crate::unit::Unit;
use crate::{ConnExt as _, Result};
use polylogue_model::LockExt as _;
use rusqlite::{Connection, OptionalExtension as _, params};
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

/// A table whose rows are found by a hash or an ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Keyed {
    Text,
    Group,
    Event,
    EventParse,
}

impl Keyed {
    const ALL: [Self; 4] = [Self::Text, Self::Group, Self::Event, Self::EventParse];

    fn table(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Group => "content_group",
            Self::Event => "event",
            Self::EventParse => "event_parse",
        }
    }

    fn of_table(table: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.table() == table)
    }

    /// The table mapping keys to this table's rows.
    fn keys(self) -> &'static str {
        match self {
            Self::Text => "text_key",
            Self::Group => "content_group_key",
            Self::Event => "event_key",
            Self::EventParse => "event_parse_key",
        }
    }

    /// The table that says how far each key table is filled. It is in the
    /// keyed tables' group, so a group made again starts its key tables
    /// again.
    fn state(self) -> &'static str {
        "row_key_state"
    }

    /// The column that is the row's key.
    fn row(self) -> &'static str {
        match self {
            Self::Text | Self::Group => "id",
            Self::Event | Self::EventParse => "pk",
        }
    }

    /// The column rows are found by.
    fn found_by(self) -> &'static str {
        match self {
            Self::Text | Self::Group => "hash",
            Self::Event => "id",
            Self::EventParse => "event_id",
        }
    }

    /// The first eight bytes of a hash, or of the hash of an ID, as the key
    /// tables hold them.
    fn key(self, found_by: &[u8]) -> i64 {
        let bytes: [u8; 8] = match self {
            Self::Text | Self::Group if found_by.len() >= 8 => {
                found_by[..8].try_into().expect("eight bytes")
            }
            _ => blake3::hash(found_by).as_bytes()[..8]
                .try_into()
                .expect("eight bytes"),
        };
        i64::from_be_bytes(bytes)
    }
}

/// Rows held in memory before the first round merges them. Tests merge
/// often, so every test that stores rows walks through rounds.
const ROUND_MIN: usize = if cfg!(test) { 48 } else { 16_384 };
/// A round starts once the rows held in memory are this share of the
/// merged ones.
const ROUND_SHARE: usize = 8;
/// Entries one step of a round merges.
const STEP_ENTRIES: usize = if cfg!(test) { 20 } else { 32_768 };
/// Pairs in one sequential 128 KiB write between batches.
const BLOCK: usize = 8192;
/// Keys or rows one statement names.
const PER_STATEMENT: usize = 500;

/// Entries by key: each key's row, and the further rows of keys that have
/// more than one.
#[derive(Default)]
struct Entries {
    first: HashMap<i64, i64>,
    more: HashMap<i64, Vec<i64>>,
    additional: usize,
}

impl Entries {
    fn add(&mut self, key: i64, row: i64) {
        match self.first.entry(key) {
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(row);
            }
            std::collections::hash_map::Entry::Occupied(slot) if *slot.get() == row => {}
            std::collections::hash_map::Entry::Occupied(_) => {
                let rows = self.more.entry(key).or_default();
                if !rows.contains(&row) {
                    rows.push(row);
                    self.additional += 1;
                }
            }
        }
    }

    fn rows_of(&self, key: i64, into: &mut Vec<i64>) {
        if let Some(row) = self.first.get(&key) {
            into.push(*row);
            if let Some(rows) = self.more.get(&key) {
                into.extend_from_slice(rows);
            }
        }
    }

    fn len(&self) -> usize {
        self.first.len() + self.additional
    }

    fn pairs(&self) -> impl Iterator<Item = (i64, i64)> + '_ {
        self.first.iter().map(|(&key, &row)| (key, row)).chain(
            self.more
                .iter()
                .flat_map(|(&key, rows)| rows.iter().map(move |&row| (key, row))),
        )
    }
}

/// The rows of one table not merged yet, as the process holds them.
#[derive(Default)]
struct Unmerged {
    /// The index file these are of: an index built again is another file.
    inode: u64,
    /// The last row merged, as the connection that merges left it.
    through: i64,
    /// Entries merged, for judging when a round is due.
    merged: usize,
    /// Every row after `through` up to this one is held, or was removed.
    seen: i64,
    entries: Entries,
    /// Last row covered by the merge or a verified prefix of saved blocks.
    saved: i64,
    /// (row, key) in row order since the last saved block or merge.
    pending: VecDeque<(i64, i64)>,
    /// The rows the last round merged, and the last row merged before it:
    /// a reader whose snapshot is from before that round's end still finds
    /// them here.
    before: Entries,
    covers_from: i64,
    round: Option<Round>,
}

impl Unmerged {
    fn retire(&mut self, through: i64) {
        self.saved = through;
        while self.pending.front().is_some_and(|&(id, _)| id <= through) {
            self.pending.pop_front();
        }
        // A first upgrade can load a large suffix all at once.
        if self.pending.len() < BLOCK && self.pending.capacity() > 2 * BLOCK {
            self.pending.shrink_to(BLOCK);
        }
    }
}

/// One merge of the rows held in memory into the key table.
struct Round {
    /// The entries to merge, ordered by key.
    entries: Vec<(i64, i64)>,
    merged: usize,
    /// The highest row among them: what `through` becomes.
    through: i64,
}

/// The unmerged rows of each index this process has open, by the index
/// file's path.
static UNMERGED: Mutex<Option<HashMap<(String, Keyed), Unmerged>>> = Mutex::new(None);

fn with_all<T>(work: impl FnOnce(&mut HashMap<(String, Keyed), Unmerged>) -> T) -> T {
    work(UNMERGED.locked().get_or_insert_with(HashMap::new))
}

/// Makes `conn`, a connection that writes an index, tell when it inserts a
/// row under a number the rows held in memory already passed. A row number
/// from a rolled-back transaction can be reused and must be read again.
pub(crate) fn watch_inserts(conn: &mut Connection) -> rusqlite::Result<()> {
    let Some(path) = conn.path().filter(|path| !path.is_empty()) else {
        return Ok(());
    };
    let path = path.to_owned();
    conn.update_hook(Some(
        move |action: rusqlite::hooks::Action, _: &str, table: &str, row: i64| {
            if action != rusqlite::hooks::Action::SQLITE_INSERT {
                return;
            }
            let Some(kind) = Keyed::of_table(table) else {
                return;
            };
            with_all(|all| {
                if let Some(state) = all.get_mut(&(path.clone(), kind))
                    && row <= state.seen
                {
                    state.seen = row - 1;
                    while state.pending.back().is_some_and(|&(id, _)| id >= row) {
                        state.pending.pop_back();
                    }
                }
            });
        },
    ))
}

/// What `row_key_state` holds of one table: the last row merged and the
/// entries merged.
fn merged_state(conn: &Connection, kind: Keyed) -> Result<(i64, usize)> {
    Ok(conn
        .prepare_cached(&format!(
            "SELECT through, entries FROM {} WHERE kind = ?1",
            kind.state()
        ))?
        .query_row([kind.table()], |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)? as usize))
        })
        .optional()?
        .unwrap_or((0, 0)))
}

fn highest_row(conn: &Connection, kind: Keyed) -> Result<i64> {
    conn.scalar(
        &format!(
            "SELECT coalesce(max({}), 0) FROM {}",
            kind.row(),
            kind.table()
        ),
        [],
    )
}

/// Read the compact prefix visible in this snapshot. Only the transaction
/// advancing the merge position removes blocks, so a reader can always start
/// at its own position, including while a later round is in progress.
fn blocks(
    conn: &Connection,
    kind: Keyed,
    mut through: i64,
    mut visit: impl FnMut(i64, i64),
) -> Result<i64> {
    let mut statement = conn.prepare_cached(
        "SELECT through, pairs, after_row FROM row_key_block WHERE kind=?1 AND through>?2 ORDER BY through",
    )?;
    let mut rows = statement.query(params![kind.table(), through])?;
    while let Some(row) = rows.next()? {
        let pairs = row.get_ref(1)?.as_blob().expect("strict blob column");
        // Row numbers can have gaps. Require a chain from the merge
        // position and validate each end before skipping any source rows.
        let end: i64 = row.get(0)?;
        let (pairs, remainder) = pairs.as_chunks::<16>();
        let id_of =
            |pair: &[u8; 16]| i64::from_le_bytes(pair[..8].try_into().expect("eight bytes"));
        let mut last = through;
        if row.get::<_, i64>(2)? != through
            || !remainder.is_empty()
            || pairs.len() != BLOCK
            || !pairs.iter().all(|pair| {
                let id = id_of(pair);
                let ordered = id > last;
                last = id;
                ordered
            })
            || last != end
        {
            break;
        }
        for pair in pairs {
            let id = id_of(pair);
            let key = i64::from_le_bytes(pair[8..].try_into().expect("eight bytes"));
            visit(id, key);
        }
        through = end;
    }
    Ok(through)
}

/// The unmerged rows `conn` sees whose keys are among `keys`, as
/// candidates. The rows held in memory are brought up to what `conn` sees;
/// `None` when they do not cover it (an index in memory, or a snapshot
/// older than the round before last) and the caller reads the table.
fn unmerged_rows(
    conn: &Connection,
    kind: Keyed,
    keys: &[i64],
    writes: bool,
) -> Result<Option<Vec<i64>>> {
    use std::os::unix::fs::MetadataExt as _;
    let Some(path) = conn.path().filter(|path| !path.is_empty()) else {
        return Ok(None);
    };
    let inode = std::fs::metadata(path).map_or(0, |file| file.ino());
    let (through, merged) = merged_state(conn, kind)?;
    let highest = highest_row(conn, kind)?;
    with_all(|all| {
        if !writes && !all.contains_key(&(path.to_owned(), kind)) {
            // No connection of this process has written this index.
            return Ok(None);
        }
        let state = all.entry((path.to_owned(), kind)).or_default();
        if state.inode != inode && !writes {
            return Ok(None);
        }
        if state.inode != inode || state.through != through && writes {
            // Another file, or another connection merged: start from what
            // the index says.
            *state = Unmerged {
                inode,
                through,
                merged,
                seen: through,
                saved: through,
                covers_from: through,
                ..Unmerged::default()
            };
        }
        if through < state.covers_from {
            return Ok(None);
        }
        let mut candidates = Vec::new();
        if writes && state.seen == through && highest > through {
            state.seen = blocks(conn, kind, through, |row, key| state.entries.add(key, row))?;
            state.saved = state.seen;
        }
        if highest > state.seen {
            // Rows the process does not hold yet. The connection that
            // writes takes them in; a reader, whose snapshot may hold rows
            // the writer has since replaced, only looks through them.
            let mut rows = conn.prepare_cached(&format!(
                "SELECT {row}, {found_by} FROM {table} WHERE {row} > ?1 ORDER BY {row}",
                row = kind.row(),
                found_by = kind.found_by(),
                table = kind.table()
            ))?;
            let mut rows = rows.query([state.seen])?;
            while let Some(row) = rows.next()? {
                let found_by = row.get_ref(1)?;
                let bytes = match found_by {
                    rusqlite::types::ValueRef::Text(bytes)
                    | rusqlite::types::ValueRef::Blob(bytes) => bytes,
                    _ => continue,
                };
                let key = kind.key(bytes);
                if writes {
                    let id = row.get(0)?;
                    state.entries.add(key, id);
                    state.pending.push_back((id, key));
                    state.seen = id;
                } else if keys.binary_search(&key).is_ok() {
                    candidates.push(row.get(0)?);
                }
            }
            if writes {
                state.seen = highest;
            }
        }
        for key in keys {
            state.entries.rows_of(*key, &mut candidates);
            state.before.rows_of(*key, &mut candidates);
        }
        Ok(Some(candidates))
    })
}

/// A JSON array of integers, for `json_each`.
fn integers(values: &[i64]) -> String {
    let mut out = String::with_capacity(values.len() * 12 + 2);
    out.push('[');
    for (n, value) in values.iter().enumerate() {
        if n > 0 {
            out.push(',');
        }
        out.push_str(&value.to_string());
    }
    out.push(']');
    out
}

/// The merged rows whose keys are among `keys`.
fn merged_rows(conn: &Connection, kind: Keyed, keys: &[i64], into: &mut Vec<i64>) -> Result<()> {
    let mut statement = conn.prepare_cached(&format!(
        "SELECT k.id FROM json_each(?1) wanted JOIN {} k ON k.key = wanted.value",
        kind.keys()
    ))?;
    for chunk in keys.chunks(PER_STATEMENT) {
        let mut rows = statement.query([integers(chunk)])?;
        while let Some(row) = rows.next()? {
            into.push(row.get(0)?);
        }
    }
    Ok(())
}

/// Of the candidate rows, those that hold one of the wanted values, by
/// value.
fn holding(
    conn: &Connection,
    kind: Keyed,
    wanted: &[&[u8]],
    mut candidates: Vec<i64>,
) -> Result<HashMap<Vec<u8>, Vec<i64>>> {
    let mut found = HashMap::<Vec<u8>, Vec<i64>>::new();
    if candidates.is_empty() {
        return Ok(found);
    }
    candidates.sort_unstable();
    candidates.dedup();
    let wanted: std::collections::HashSet<&[u8]> = wanted.iter().copied().collect();
    let mut statement = conn.prepare_cached(&format!(
        "SELECT t.{row}, t.{found_by} FROM json_each(?1) wanted JOIN {table} t ON t.{row} = wanted.value",
        row = kind.row(),
        found_by = kind.found_by(),
        table = kind.table()
    ))?;
    for chunk in candidates.chunks(PER_STATEMENT) {
        let mut rows = statement.query([integers(chunk)])?;
        while let Some(row) = rows.next()? {
            let bytes = match row.get_ref(1)? {
                rusqlite::types::ValueRef::Text(bytes) | rusqlite::types::ValueRef::Blob(bytes) => {
                    bytes
                }
                _ => continue,
            };
            if wanted.contains(bytes) {
                found.entry(bytes.to_vec()).or_default().push(row.get(0)?);
            }
        }
    }
    Ok(found)
}

fn sorted_keys(kind: Keyed, wanted: &[&[u8]]) -> Vec<i64> {
    let mut keys: Vec<i64> = wanted.iter().map(|value| kind.key(value)).collect();
    keys.sort_unstable();
    keys.dedup();
    keys
}

fn candidate_rows(
    conn: &Connection,
    kind: Keyed,
    wanted: &[&[u8]],
    writes: bool,
) -> Result<Vec<i64>> {
    if wanted.is_empty() {
        return Ok(Vec::new());
    }
    keyed_rows(conn, kind, &sorted_keys(kind, wanted), writes)
}

/// The rows that may have one of these ordered keys.
fn keyed_rows(conn: &Connection, kind: Keyed, keys: &[i64], writes: bool) -> Result<Vec<i64>> {
    let mut candidates = match unmerged_rows(conn, kind, keys, writes)? {
        Some(candidates) => candidates,
        None => {
            // Not covered by what the process holds: the rows after the
            // last one merged are read from the table.
            let (through, _) = merged_state(conn, kind)?;
            let mut candidates = Vec::new();
            let through = blocks(conn, kind, through, |row, key| {
                if keys.binary_search(&key).is_ok() {
                    candidates.push(row);
                }
            })?;
            let mut rows = conn.prepare_cached(&format!(
                "SELECT {row}, {found_by} FROM {table} WHERE {row} > ?1",
                row = kind.row(),
                found_by = kind.found_by(),
                table = kind.table()
            ))?;
            let mut rows = rows.query([through])?;
            while let Some(row) = rows.next()? {
                let holds = match row.get_ref(1)? {
                    rusqlite::types::ValueRef::Text(bytes)
                    | rusqlite::types::ValueRef::Blob(bytes) => {
                        keys.binary_search(&kind.key(bytes)).is_ok()
                    }
                    _ => false,
                };
                if holds {
                    candidates.push(row.get(0)?);
                }
            }
            candidates
        }
    };
    merged_rows(conn, kind, keys, &mut candidates)?;
    Ok(candidates)
}

/// The key an event ID has in `event_parse_key`.
pub(crate) fn event_parse_key(event_id: &str) -> i64 {
    Keyed::EventParse.key(event_id.as_bytes())
}

/// Statements whose event ID may have one of these ordered keys, found as
/// the connection that writes.
pub(crate) fn event_parses_with_keys(conn: &Connection, keys: &[i64]) -> Result<Vec<i64>> {
    if keys.is_empty() {
        return Ok(Vec::new());
    }
    keyed_rows(conn, Keyed::EventParse, keys, true)
}

/// Possible statements of these events. A caller reading the statements
/// themselves must check the full ID and ignore absent or repeated keys.
/// This lets a range reader exclude the rows it already has before doing
/// any table lookups.
pub(crate) fn event_parse_candidates(conn: &Connection, wanted: &[&[u8]]) -> Result<Vec<i64>> {
    candidate_rows(conn, Keyed::EventParse, wanted, false)
}

fn rows_found(
    conn: &Connection,
    kind: Keyed,
    wanted: &[&[u8]],
    writes: bool,
) -> Result<HashMap<Vec<u8>, Vec<i64>>> {
    holding(
        conn,
        kind,
        wanted,
        candidate_rows(conn, kind, wanted, writes)?,
    )
}

/// The rows of `kind` holding each of these hashes or IDs, on the
/// connection that writes the index: every row, the open transaction's
/// included.
pub(crate) fn written(
    conn: &Connection,
    kind: Keyed,
    wanted: &[&[u8]],
) -> Result<HashMap<Vec<u8>, Vec<i64>>> {
    rows_found(conn, kind, wanted, true)
}

/// The rows of `kind` holding each of these hashes or IDs that `conn`
/// sees, on any connection.
pub(crate) fn read(
    conn: &Connection,
    kind: Keyed,
    wanted: &[&[u8]],
) -> Result<HashMap<Vec<u8>, Vec<i64>>> {
    rows_found(conn, kind, wanted, false)
}

/// As [`read`], as a JSON array.
pub(crate) fn read_rows(conn: &Connection, kind: Keyed, found_by: &str) -> Result<String> {
    let rows = read(conn, kind, &[found_by.as_bytes()])?
        .remove(found_by.as_bytes())
        .unwrap_or_default();
    Ok(integers(&rows))
}

/// The one row of a text or content group holding each of these hashes,
/// on the connection that writes the index.
pub(crate) fn find(
    conn: &Connection,
    kind: Keyed,
    hashes: &[[u8; 32]],
) -> Result<HashMap<[u8; 32], i64>> {
    let wanted: Vec<&[u8]> = hashes.iter().map(<[u8; 32]>::as_slice).collect();
    Ok(one_each(written(conn, kind, &wanted)?))
}

/// The row of a text or content group holding `hash`, as [`find`].
pub(crate) fn find_one(conn: &Connection, kind: Keyed, hash: &[u8; 32]) -> Result<Option<i64>> {
    Ok(find(conn, kind, std::slice::from_ref(hash))?.remove(hash))
}

fn one_each(found: HashMap<Vec<u8>, Vec<i64>>) -> HashMap<[u8; 32], i64> {
    found
        .into_iter()
        .filter_map(|(hash, rows)| Some((<[u8; 32]>::try_from(hash).ok()?, *rows.first()?)))
        .collect()
}

/// Takes the rows the connection that writes has added into what the
/// process holds, so a reader finds them there. Called before a commit.
pub(crate) fn take_in_written(conn: &Connection) -> Result<()> {
    for kind in Keyed::ALL {
        unmerged_rows(conn, kind, &[], true)?;
    }
    Ok(())
}

/// Registers `pl_rows_found(table, value)` on `conn`: the rows of `table`
/// holding the ID `value`, as a JSON array, for SQL that finds a row by its
/// ID (`... WHERE pk IN (SELECT value FROM json_each(pl_rows_found('event', ?1)))`).
#[allow(unsafe_code)]
pub(crate) fn register_rows_found(conn: &Connection) -> rusqlite::Result<()> {
    conn.create_scalar_function(
        "pl_rows_found",
        2,
        rusqlite::functions::FunctionFlags::SQLITE_UTF8,
        |ctx| {
            let table: String = ctx.get(0)?;
            let Some(value) = ctx.get::<Option<String>>(1)? else {
                return Ok(None);
            };
            let kind = Keyed::of_table(&table).ok_or_else(|| {
                rusqlite::Error::UserFunctionError(
                    format!("rows of {table} are not found by a key").into(),
                )
            })?;
            // SAFETY: the connection is the one running this function, on
            // this thread; the reference does not outlive the call, and the
            // statements it runs only read.
            let conn = unsafe { ctx.get_connection()? };
            read_rows(&conn, kind, &value)
                .map(Some)
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))
        },
    )
}

/// One step of merging the unmerged rows of `conn`'s index into the key
/// tables, in a transaction of its own; whether a round is under way after
/// it. The thread that writes the index calls it between two batches.
pub(crate) fn merge_step(conn: &Connection) -> Result<bool> {
    let mut under_way = false;
    for kind in Keyed::ALL {
        under_way |= merge_step_of(conn, kind)?;
    }
    Ok(under_way)
}

fn merge_step_of(conn: &Connection, kind: Keyed) -> Result<bool> {
    let Some(path) = conn.path().filter(|path| !path.is_empty()) else {
        return Ok(false);
    };
    let at = (path.to_owned(), kind);
    // The slice this step merges, when a round is due or under way.
    let slice = with_all(|all| -> Result<_> {
        let Some(state) = all.get_mut(&at) else {
            return Ok(None);
        };
        if state.round.is_none() {
            if state.entries.len() < ROUND_MIN.max(state.merged / ROUND_SHARE) {
                return Ok(None);
            }
            // A failed transaction can leave candidates above the last
            // committed row. A round must not advance past that row because
            // SQLite can give those numbers out again.
            let through = state.seen.min(highest_row(conn, kind)?);
            if through <= state.through {
                return Ok(None);
            }
            let mut entries: Vec<(i64, i64)> = state
                .entries
                .pairs()
                .filter(|(_, row)| *row <= through)
                .collect();
            entries.sort_unstable();
            state.round = Some(Round {
                entries,
                merged: 0,
                through,
            });
        }
        let round = state.round.as_ref().expect("round started above");
        let end = (round.merged + STEP_ENTRIES).min(round.entries.len());
        Ok(Some((
            round.entries[round.merged..end].to_vec(),
            end == round.entries.len(),
            round.through,
            round.entries.len(),
        )))
    })?;
    let Some((slice, last, through, entries)) = slice else {
        return save_block(conn, &at);
    };
    let merged = (|| -> Result<()> {
        let unit = Unit::begin(conn)?;
        let mut insert = unit.prepare_cached(&format!(
            "INSERT OR IGNORE INTO {}(key, id) VALUES (?1, ?2)",
            kind.keys()
        ))?;
        for (key, row) in &slice {
            insert.execute(params![key, row])?;
        }
        drop(insert);
        if last {
            unit.execute(
                "DELETE FROM row_key_block WHERE kind=?1 AND through<=?2",
                params![kind.table(), through],
            )?;
            unit.prepare_cached(&format!(
                "INSERT INTO {state}(kind, through, entries) VALUES (?1, ?2, ?3)
                 ON CONFLICT(kind) DO UPDATE SET through = excluded.through,
                     entries = {state}.entries + excluded.entries",
                state = kind.state()
            ))?
            .execute(params![kind.table(), through, entries as i64])?;
        }
        unit.commit()
    })();
    with_all(|all| {
        let Some(state) = all.get_mut(&at) else {
            return;
        };
        match (&merged, last) {
            // The round starts again from what the index holds.
            (Err(_), _) => state.round = None,
            (Ok(()), false) => {
                if let Some(round) = &mut state.round {
                    round.merged += slice.len();
                }
            }
            (Ok(()), true) => {
                state.round = None;
                state.covers_from = state.through;
                state.through = through;
                state.merged += entries;
                state.retire(through);
                let mut kept = Entries::default();
                let mut before = Entries::default();
                for (key, row) in state.entries.pairs() {
                    if row > through {
                        kept.add(key, row);
                    } else {
                        before.add(key, row);
                    }
                }
                state.entries = kept;
                state.before = before;
            }
        }
    });
    merged.map(|()| !last)
}

/// Save at most one complete block per turn. Leave the incomplete suffix in
/// memory. A failed transaction can leave candidates above the committed
/// maximum, whose numbers SQLite can give out again.
fn save_block(conn: &Connection, at: &(String, Keyed)) -> Result<bool> {
    let Some((after, through, pairs)) = with_all(|all| {
        let state = all.get(at)?;
        let pending = &state.pending;
        let through = pending.get(BLOCK - 1)?.0;
        let mut pairs = Vec::with_capacity(BLOCK * 16);
        for (row, key) in pending.iter().take(BLOCK) {
            pairs.extend_from_slice(&row.to_le_bytes());
            pairs.extend_from_slice(&key.to_le_bytes());
        }
        Some((state.saved, through, pairs))
    }) else {
        return Ok(false);
    };
    if through > highest_row(conn, at.1)? {
        return Ok(false);
    }
    let unit = Unit::begin(conn)?;
    // Normally empty. If a reader found a gap, replace only the untrusted
    // suffix, in the same commit that saves its first complete block.
    unit.execute(
        "DELETE FROM row_key_block WHERE kind=?1 AND through>?2",
        params![at.1.table(), after],
    )?;
    unit.execute(
        "INSERT INTO row_key_block(kind,through,pairs,after_row) VALUES (?1,?2,?3,?4)",
        params![at.1.table(), through, pairs, after],
    )?;
    unit.commit()?;
    Ok(with_all(|all| {
        let Some(state) = all.get_mut(at) else {
            return false;
        };
        state.retire(through);
        state.pending.len() >= BLOCK
    }))
}

#[cfg(test)]
mod tests;
