//! Finding a text or a content group by its hash without an index ordered
//! by the hash. Hashes arrive in no order, so every new entry of such an
//! index lands on a leaf of its own: with a transaction's worth of entries
//! spread over thousands of leaves, each entry costs a whole page written
//! to the log and copied into the index, hundreds of times its own size.
//!
//! Instead the rows themselves are the record of what was added last: a
//! row's key (`text.id`, `content_group.id`) only grows, and
//! `hash_key_state.through` names the last key merged. Rows after it are
//! held in memory by the thread that writes the index, by the first eight
//! bytes of their hash; rows up to it are in `text_key` or
//! `content_group_key`, which map those eight bytes to the row. Once the
//! rows held in memory are an eighth of the merged ones (and at least
//! [`ROUND_MIN`]), a round merges them in the order of their keys, a slice
//! per step, each step a transaction of its own between two of the writer's
//! batches: every leaf of the key table is then written once per round,
//! and an entry costs about its own sixteen bytes eight times over the
//! life of the index.
//!
//! A lookup takes the candidates of both and reads their rows: a candidate
//! counts only when its row holds the wanted hash. So an entry left by a
//! row since removed, or by a transaction that did not commit, is ignored,
//! and nothing here needs undoing when a transaction is rolled back.
//! Threads that only read (the planning threads) see the merged rows
//! alone; what they miss the writer finds when it writes the part.

use crate::unit::Unit;
use crate::{ConnExt as _, Result};
use rusqlite::{Connection, OptionalExtension as _, params};
use std::cell::RefCell;
use std::collections::HashMap;

/// A table whose rows are found by a hash.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Hashed {
    Text,
    Group,
}

impl Hashed {
    const ALL: [Self; 2] = [Self::Text, Self::Group];

    fn table(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Group => "content_group",
        }
    }

    fn keys(self) -> &'static str {
        match self {
            Self::Text => "text_key",
            Self::Group => "content_group_key",
        }
    }
}

/// Rows held in memory before the first round merges them. Tests merge
/// often, so every test that stores texts walks through rounds.
const ROUND_MIN: usize = if cfg!(test) { 48 } else { 16_384 };
/// A round starts once the rows held in memory are this share of the
/// merged ones.
const ROUND_SHARE: usize = 8;
/// Entries one step of a round merges.
const STEP_ENTRIES: usize = if cfg!(test) { 20 } else { 32_768 };
/// Keys or rows one statement names.
const PER_STATEMENT: usize = 500;

/// The first eight bytes of a hash, as the key tables hold them.
fn key(hash: &[u8; 32]) -> i64 {
    i64::from_be_bytes(hash[..8].try_into().expect("eight bytes"))
}

/// The rows of one table not merged yet, as the writing thread holds them.
#[derive(Default)]
struct Unmerged {
    /// The content file's identity is not needed here: the index file's is.
    inode: u64,
    /// The last row merged when these were loaded.
    through: i64,
    /// Entries merged, for judging when a round is due.
    merged: usize,
    /// The highest row loaded.
    seen: i64,
    /// Each key's row, and the further rows of keys that have more than one.
    first: HashMap<i64, i64>,
    more: Vec<(i64, i64)>,
    round: Option<Round>,
}

/// One merge of the rows held in memory into the key table.
struct Round {
    /// The entries to merge, ordered by key.
    entries: Vec<(i64, i64)>,
    merged: usize,
    /// The highest row among them: what `through` becomes.
    through: i64,
}

impl Unmerged {
    fn add(&mut self, key: i64, id: i64) {
        match self.first.entry(key) {
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(id);
            }
            std::collections::hash_map::Entry::Occupied(slot) if *slot.get() == id => {}
            std::collections::hash_map::Entry::Occupied(_) => {
                if !self.more.contains(&(key, id)) {
                    self.more.push((key, id));
                }
            }
        }
        self.seen = self.seen.max(id);
    }

    fn rows_of(&self, key: i64, into: &mut Vec<i64>) {
        if let Some(id) = self.first.get(&key) {
            into.push(*id);
            into.extend(
                self.more
                    .iter()
                    .filter(|(k, _)| *k == key)
                    .map(|(_, id)| *id),
            );
        }
    }

    fn count(&self) -> usize {
        self.first.len() + self.more.len()
    }
}

thread_local! {
    /// The unmerged rows of each index this thread writes, by the index
    /// file's path.
    static UNMERGED: RefCell<HashMap<(String, Hashed), Unmerged>> = RefCell::new(HashMap::new());
}

/// What `hash_key_state` holds of one table: the last row merged and the
/// entries merged.
fn merged_state(conn: &Connection, kind: Hashed) -> Result<(i64, usize)> {
    Ok(conn
        .prepare_cached("SELECT through, entries FROM hash_key_state WHERE kind = ?1")?
        .query_row([kind.table()], |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)? as usize))
        })
        .optional()?
        .unwrap_or((0, 0)))
}

/// Runs `work` on this thread's unmerged rows of `kind` in `conn`'s index,
/// brought to what the index holds now.
fn with_unmerged<T>(
    conn: &Connection,
    kind: Hashed,
    work: impl FnOnce(&mut Unmerged) -> Result<T>,
) -> Result<T> {
    use std::os::unix::fs::MetadataExt as _;
    let path = conn.path().unwrap_or_default().to_owned();
    let inode = std::fs::metadata(&path).map_or(0, |file| file.ino());
    let (through, merged) = merged_state(conn, kind)?;
    let highest: i64 = conn.scalar(
        &format!("SELECT coalesce(max(id), 0) FROM {}", kind.table()),
        [],
    )?;
    UNMERGED.with(|held| {
        let mut held = held.borrow_mut();
        let state = held.entry((path.clone(), kind)).or_default();
        // An index in memory is not told apart from the one before it at
        // the same address, and is small: its rows are read every time.
        // Otherwise the rows held stand unless the index is another file,
        // another connection merged, or rows this thread saw are gone.
        let stands = !path.is_empty()
            && state.inode == inode
            && state.through == through
            && highest >= state.seen;
        if !stands {
            *state = Unmerged {
                inode,
                through,
                merged,
                seen: through,
                ..Unmerged::default()
            };
        }
        if highest > state.seen {
            let mut rows = conn.prepare_cached(&format!(
                "SELECT id, hash FROM {} WHERE id > ?1 ORDER BY id",
                kind.table()
            ))?;
            let mut rows = rows.query([state.seen])?;
            while let Some(row) = rows.next()? {
                let hash: [u8; 32] = row.get(1)?;
                state.add(key(&hash), row.get(0)?);
            }
        }
        work(state)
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
fn merged_rows(conn: &Connection, kind: Hashed, keys: &[i64], into: &mut Vec<i64>) -> Result<()> {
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

/// Of the candidate rows, those that hold one of the wanted hashes.
fn holding(
    conn: &Connection,
    kind: Hashed,
    hashes: &[[u8; 32]],
    mut candidates: Vec<i64>,
) -> Result<HashMap<[u8; 32], i64>> {
    let mut found = HashMap::new();
    if candidates.is_empty() {
        return Ok(found);
    }
    candidates.sort_unstable();
    candidates.dedup();
    let wanted: std::collections::HashSet<&[u8; 32]> = hashes.iter().collect();
    let mut statement = conn.prepare_cached(&format!(
        "SELECT t.id, t.hash FROM json_each(?1) wanted JOIN {} t ON t.id = wanted.value",
        kind.table()
    ))?;
    for chunk in candidates.chunks(PER_STATEMENT) {
        let mut rows = statement.query([integers(chunk)])?;
        while let Some(row) = rows.next()? {
            let hash: [u8; 32] = row.get(1)?;
            if wanted.contains(&hash) {
                found.insert(hash, row.get(0)?);
            }
        }
    }
    Ok(found)
}

fn sorted_keys(hashes: &[[u8; 32]]) -> Vec<i64> {
    let mut keys: Vec<i64> = hashes.iter().map(key).collect();
    keys.sort_unstable();
    keys.dedup();
    keys
}

/// The rows of `kind` holding these hashes, on the connection that writes
/// the index: every row, merged or not, the open transaction's included.
pub(crate) fn find(
    conn: &Connection,
    kind: Hashed,
    hashes: &[[u8; 32]],
) -> Result<HashMap<[u8; 32], i64>> {
    if hashes.is_empty() {
        return Ok(HashMap::new());
    }
    let keys = sorted_keys(hashes);
    let mut candidates = with_unmerged(conn, kind, |unmerged| {
        let mut candidates = Vec::new();
        for key in &keys {
            unmerged.rows_of(*key, &mut candidates);
        }
        Ok(candidates)
    })?;
    merged_rows(conn, kind, &keys, &mut candidates)?;
    holding(conn, kind, hashes, candidates)
}

/// The row of `kind` holding `hash`, as [`find`].
pub(crate) fn find_one(conn: &Connection, kind: Hashed, hash: &[u8; 32]) -> Result<Option<i64>> {
    Ok(find(conn, kind, std::slice::from_ref(hash))?.remove(hash))
}

/// The merged rows of `kind` holding these hashes, on any connection. A row
/// not merged yet is not found: the writer finds it when it writes.
pub(crate) fn find_merged(
    conn: &Connection,
    kind: Hashed,
    hashes: &[[u8; 32]],
) -> Result<HashMap<[u8; 32], i64>> {
    if hashes.is_empty() {
        return Ok(HashMap::new());
    }
    let mut candidates = Vec::new();
    merged_rows(conn, kind, &sorted_keys(hashes), &mut candidates)?;
    holding(conn, kind, hashes, candidates)
}

/// Remembers the row `id` of `kind` this thread has just inserted with
/// `hash`, if it holds the unmerged rows of `conn`'s index; otherwise the
/// next lookup reads it from the table.
pub(crate) fn added(conn: &Connection, kind: Hashed, hash: &[u8; 32], id: i64) {
    let Some(path) = conn.path().filter(|path| !path.is_empty()) else {
        return;
    };
    UNMERGED.with(|held| {
        if let Some(state) = held.borrow_mut().get_mut(&(path.to_owned(), kind)) {
            match id.cmp(&(state.seen + 1)) {
                std::cmp::Ordering::Equal => state.add(key(hash), id),
                // A row beyond the next one: the rows between are another
                // connection's, and the next lookup reads them all from the
                // table.
                std::cmp::Ordering::Greater => {}
                // A key given out again: the rows this thread saw were
                // rolled back. The next lookup reads the table afresh.
                std::cmp::Ordering::Less => state.inode = u64::MAX,
            }
        }
    });
}

/// One step of merging the unmerged rows of `conn`'s index into the key
/// tables, in a transaction of its own; whether a round is under way after
/// it. The thread that writes the index calls it between two batches.
pub(crate) fn merge_step(conn: &Connection) -> Result<bool> {
    let mut under_way = false;
    for kind in Hashed::ALL {
        under_way |= merge_step_of(conn, kind)?;
    }
    Ok(under_way)
}

fn merge_step_of(conn: &Connection, kind: Hashed) -> Result<bool> {
    let Some(path) = conn.path().filter(|path| !path.is_empty()) else {
        return Ok(false);
    };
    // The slice this step merges, when a round is due or under way.
    let slice = UNMERGED.with(|held| {
        let mut held = held.borrow_mut();
        let state = held.get_mut(&(path.to_owned(), kind))?;
        if state.round.is_none() {
            if state.count() < ROUND_MIN.max(state.merged / ROUND_SHARE) {
                return None;
            }
            let mut entries: Vec<(i64, i64)> = state
                .first
                .iter()
                .map(|(key, id)| (*key, *id))
                .chain(state.more.iter().copied())
                .collect();
            entries.sort_unstable();
            state.round = Some(Round {
                entries,
                merged: 0,
                through: state.seen,
            });
        }
        let round = state.round.as_ref()?;
        let end = (round.merged + STEP_ENTRIES).min(round.entries.len());
        Some((
            round.entries[round.merged..end].to_vec(),
            end == round.entries.len(),
            round.through,
            round.entries.len(),
        ))
    });
    let Some((slice, last, through, entries)) = slice else {
        return Ok(false);
    };
    let merged = (|| -> Result<()> {
        let unit = Unit::begin(conn)?;
        let mut insert = unit.prepare_cached(&format!(
            "INSERT OR IGNORE INTO {}(key, id) VALUES (?1, ?2)",
            kind.keys()
        ))?;
        for (key, id) in &slice {
            insert.execute(params![key, id])?;
        }
        drop(insert);
        if last {
            unit.prepare_cached(
                "INSERT INTO hash_key_state(kind, through, entries) VALUES (?1, ?2, ?3)
                 ON CONFLICT(kind) DO UPDATE SET through = excluded.through,
                     entries = hash_key_state.entries + excluded.entries",
            )?
            .execute(params![kind.table(), through, entries as i64])?;
        }
        unit.commit()
    })();
    UNMERGED.with(|held| {
        let mut held = held.borrow_mut();
        let Some(state) = held.get_mut(&(path.to_owned(), kind)) else {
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
                state.through = through;
                state.merged += entries;
                state.first.retain(|_, id| *id > through);
                state.more.retain(|(_, id)| *id > through);
            }
        }
    });
    merged.map(|()| !last)
}

#[cfg(test)]
mod tests;
