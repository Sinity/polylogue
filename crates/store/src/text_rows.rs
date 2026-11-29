//! Stored texts and their deferred full-text entries. A text row is found
//! by its hash, or inserted under the next key AUTOINCREMENT gives, so a key a
//! removed text had is never given to another text while an entry may still
//! name it. Which search indexes a text belongs to follows the blocks that
//! hold it, through the index schema's triggers (`schema/index/search.sql`);
//! after the writer commits, one search thread per full-text file computes
//! the queued changes to its file's entries and writes them there on its own
//! connection, and the writer settles the queue rows they answer
//! ([`settle_entries`]).

use crate::keys_by_hash::KeysByHash;
use crate::{Result, StoreError};
mod groups;
use crate::row::{Rows as _, row};
pub(crate) use groups::{PreparedTexts, column, joined, read};
use rusqlite::{Connection, TransactionBehavior, params};

/// The row of a complete text hash: the stored one, which the writer's
/// keys name, or a new row holding the prepared body.
pub(crate) fn resolve(
    conn: &Connection,
    keys: &mut KeysByHash,
    hash: &[u8; 32],
    prepared: Option<groups::PreparedTextInGroup<'_>>,
) -> Result<i64> {
    if let Some(id) = keys.text(hash) {
        return Ok(id);
    }
    let prepared =
        prepared.ok_or_else(|| StoreError::Invalid("a new text has no prepared bytes".into()))?;
    groups::insert(conn, keys, hash, prepared)
}

/// The text row for `body`, stored once per distinct content. Test
/// archives write beside the writer, so the keys are read afresh.
#[cfg(any(test, feature = "fixture"))]
pub(crate) fn intern(conn: &Connection, body: &str) -> Result<i64> {
    let hash = blake3::hash(body.as_bytes());
    let prepared = PreparedTexts::pack([body])?;
    resolve(
        conn,
        &mut KeysByHash::load(conn)?,
        hash.as_bytes(),
        prepared.get(hash.as_bytes()),
    )
}

/// Makes text `id` a member of the search index `bit` names and queues its
/// entry, as a block of that kind holding it would.
#[cfg(any(test, feature = "fixture"))]
pub(crate) fn mark_searched(conn: &Connection, id: i64, bit: i64) -> Result<()> {
    let changed = conn.execute(
        "UPDATE text SET indexed = indexed | ?2 WHERE id = ?1 AND indexed & ?2 = 0",
        params![id, bit],
    )?;
    if changed != 0 {
        conn.execute(
            "INSERT OR IGNORE INTO search_pending(text_id, fts_table) VALUES (?1, ?2)",
            params![id, bit],
        )?;
    }
    Ok(())
}

// Limit each batch of search entries independently of compressed row sizes.
// A single oversized text is still decoded whole and ends its batch.
const SEARCH_ROWS: i64 = 2_000;
pub(crate) const SEARCH_BYTES: usize = 16 * 1024 * 1024;

/// Search entries computed from committed rows on a read connection, for
/// the index writer to apply ([`apply_entries`]).
#[derive(Debug, Default)]
pub(crate) struct SearchEntries {
    entries: Vec<SearchEntry>,
}

pub(crate) type SearchKey = (i64, i64);
pub(crate) const FIRST_SEARCH_KEY: SearchKey = (i64::MIN, i64::MIN);
pub(crate) const LAST_SEARCH_KEY: SearchKey = (i64::MAX, i64::MAX);

#[derive(Debug)]
struct SearchEntry {
    text_id: i64,
    fts_table: i64,
    /// What the entry becomes: `None` when the text is no longer a member
    /// of the index (or no longer exists), so its entry leaves.
    text: Option<EntryText>,
}

#[derive(Debug)]
struct EntryText {
    /// The text's content hash when it was read: an entry applies only to
    /// the same content.
    hash: Vec<u8>,
    folded: String,
}

impl SearchEntries {
    /// Nothing to apply: the queue was empty when it was read.
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The last key read by this batch.
    pub(crate) fn last_key(&self) -> Option<SearchKey> {
        self.entries
            .last()
            .map(|last| (last.text_id, last.fts_table))
    }
}

row! {
    /// A queued change to a text's full-text entry.
    struct PendingEntry {
        text_id: i64,
        fts_table: i64,
    }
    statements {
        const NEXT = "SELECT text_id, fts_table FROM search_pending
            WHERE (text_id, fts_table) > (?1, ?2) AND (text_id, fts_table) <= (?3, ?4)
              AND (?6 IS NULL OR ((text_id % ?7) + ?7) % ?7 = ?6)
            ORDER BY text_id, fts_table LIMIT ?5";
    }
}

/// Reads the next queued changes to search entries (of full-text file
/// `file` only, when given) and the folded text of those that enter, up to
/// `byte_limit` of text, in one read transaction. Writes nothing.
pub(crate) fn pending_entries(
    conn: &Connection,
    byte_limit: usize,
    after: SearchKey,
    through: SearchKey,
    file: Option<usize>,
) -> Result<SearchEntries> {
    let tx = conn.unchecked_transaction()?;
    // Read the ordered queue first; a join can instead scan all historical
    // texts and sort on every batch. Finish the cursor before reading
    // bodies, which are fetched individually, so the row limit does not
    // multiply text held.
    let pending = tx.all(
        &PendingEntry::NEXT,
        params![
            after.0,
            after.1,
            through.0,
            through.1,
            SEARCH_ROWS,
            file.map(|file| file as i64),
            crate::search::files::FILES as i64
        ],
    )?;
    let mut entries = Vec::new();
    let mut bytes = 0;
    for PendingEntry { text_id, fts_table } in pending {
        let member: Option<Vec<u8>> = tx.value(
            "SELECT hash FROM text WHERE id = ?1 AND indexed & ?2 <> 0",
            [text_id, fts_table],
        )?;
        let text = match member {
            Some(hash) => {
                let (folded, length) = folded_text(read(&tx, text_id)?);
                bytes += length;
                Some(EntryText { hash, folded })
            }
            None => None,
        };
        entries.push(SearchEntry {
            text_id,
            fts_table,
            text,
        });
        if bytes >= byte_limit {
            break;
        }
    }
    tx.finish()?;
    Ok(SearchEntries { entries })
}

/// Whether a computed change still answers its queue row: the row is there
/// and the text's membership and content are what the change was computed
/// from. A change overtaken by a later write is left for the next read.
fn current(conn: &Connection, text_id: i64, fts_table: i64, hash: Option<&[u8]>) -> Result<bool> {
    let current = match hash {
        Some(hash) => conn.value(
            "SELECT EXISTS(SELECT 1 FROM search_pending WHERE text_id = ?1 AND fts_table = ?2)
             AND EXISTS(SELECT 1 FROM text WHERE id = ?1 AND indexed & ?2 <> 0 AND hash = ?3)",
            params![text_id, fts_table, hash],
        )?,
        None => conn.value(
            "SELECT EXISTS(SELECT 1 FROM search_pending WHERE text_id = ?1 AND fts_table = ?2)
             AND NOT EXISTS(SELECT 1 FROM text WHERE id = ?1 AND indexed & ?2 <> 0)",
            params![text_id, fts_table],
        )?,
    };
    Ok(current == Some(true))
}

/// The entries a search thread wrote into its full-text file, for the index
/// writer to settle ([`settle_entries`]): each text, index and the content
/// hash its entry was written from (`None` for a removed entry).
#[derive(Debug, Default)]
pub(crate) struct WrittenEntries {
    entries: Vec<(i64, i64, Option<Vec<u8>>)>,
}

impl WrittenEntries {
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Writes computed changes into the full-text file `conn` has open as
/// `main`, in one transaction of that file; the index is not written. The
/// changes were read from an earlier snapshot of the index: those a later
/// write has overtaken, as a fresh read of `index` shows, are not written
/// and stay queued, so a superseded entry is not brought back. One
/// overtaken between that read and the file's commit is settled by no one
/// ([`settle_entries`]) and is read and written again. Writing an entry
/// twice leaves one.
pub(crate) fn write_file_entries(
    conn: &Connection,
    index: &Connection,
    computed: SearchEntries,
) -> Result<WrittenEntries> {
    if computed.is_empty() {
        return Ok(WrittenEntries::default());
    }
    let snapshot = index.unchecked_transaction()?;
    let mut entries = Vec::with_capacity(computed.entries.len());
    for entry in computed.entries {
        let hash = entry.text.as_ref().map(|text| text.hash.as_slice());
        if current(&snapshot, entry.text_id, entry.fts_table, hash)? {
            entries.push(entry);
        }
    }
    snapshot.finish()?;
    if entries.is_empty() {
        return Ok(WrittenEntries::default());
    }
    let tx = rusqlite::Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
    let mut written = Vec::with_capacity(entries.len());
    for entry in entries {
        write_entry(
            &tx,
            "main",
            crate::search::table_of_bit(entry.fts_table),
            entry.text_id,
            entry.text.as_ref().map(|text| text.folded.as_str()),
        )?;
        written.push((
            entry.text_id,
            entry.fts_table,
            entry.text.map(|text| text.hash),
        ));
    }
    tx.commit()?;
    Ok(WrittenEntries { entries: written })
}

/// Removes the queue rows the written entries answer, those still current
/// ([`current`]), in one index transaction; returns how many. The full-text
/// file committed first, so a crash between the two leaves the rows, and
/// writing them again writes the same entries.
pub(crate) fn settle_entries(conn: &Connection, written: &WrittenEntries) -> Result<u64> {
    if written.is_empty() {
        return Ok(0);
    }
    crate::fault::check("search.before_queue", conn.path().unwrap_or_default())?;
    // Immediate: a deferred reader cannot wait to upgrade its writer lock.
    let tx = rusqlite::Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
    let mut settled = 0;
    for (text_id, fts_table, hash) in &written.entries {
        if current(&tx, *text_id, *fts_table, hash.as_deref())? {
            tx.prepare_cached("DELETE FROM search_pending WHERE text_id = ?1 AND fts_table = ?2")?
                .execute(params![text_id, fts_table])?;
            settled += 1;
        }
    }
    if settled > 0 {
        crate::archive::bump_counter(&tx)?;
    }
    tx.commit()?;
    Ok(settled)
}

/// Applies computed changes on one connection with the full-text files
/// attached, as a fixture without a running writer does: the current ones
/// are written into their files, then their queue rows leave. Returns how
/// many.
#[cfg(any(test, feature = "fixture"))]
pub(crate) fn apply_entries(conn: &Connection, computed: &SearchEntries) -> Result<u64> {
    if computed.is_empty() || !crate::search::files::attached(conn)? {
        return Ok(0);
    }
    let tx = rusqlite::Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
    let mut applied = Vec::new();
    for entry in &computed.entries {
        let hash = entry.text.as_ref().map(|text| text.hash.as_slice());
        if current(&tx, entry.text_id, entry.fts_table, hash)? {
            set_entry(
                &tx,
                entry.text_id,
                entry.fts_table,
                entry.text.as_ref().map(|text| text.folded.as_str()),
            )?;
            applied.push((entry.text_id, entry.fts_table, hash.map(<[u8]>::to_vec)));
        }
    }
    tx.commit()?;
    settle_entries(conn, &WrittenEntries { entries: applied })
}

/// Drains a fixture's committed search work without a running writer.
#[cfg(any(test, feature = "fixture"))]
pub(crate) fn index_pending(conn: &Connection) -> Result<u64> {
    let mut written = 0;
    loop {
        let count = pending_batch(conn, SEARCH_BYTES)?;
        written += count;
        if count == 0 {
            return Ok(written);
        }
    }
}

#[cfg(any(test, feature = "fixture"))]
fn pending_batch(conn: &Connection, byte_limit: usize) -> Result<u64> {
    let entries = pending_entries(conn, byte_limit, FIRST_SEARCH_KEY, LAST_SEARCH_KEY, None)?;
    apply_entries(conn, &entries)
}

/// A stored text as the search indexes hold it, and its length in bytes.
fn folded_text(text: String) -> (String, usize) {
    let length = text.len();
    let folded = if text.is_ascii() {
        text
    } else {
        polylogue_model::text::fold(&text)
    };
    (folded, length)
}

/// Makes text `id`'s entry in the index `bit` names hold `folded`, or
/// removes it, in the file that holds the text's entries. Writing the same
/// entry twice leaves one.
#[cfg(any(test, feature = "fixture"))]
fn set_entry(conn: &Connection, id: i64, bit: i64, folded: Option<&str>) -> Result<()> {
    let file = crate::search::files::schema(crate::search::files::file_of(id));
    let table = crate::search::table_of_bit(bit);
    write_entry(conn, &file, table, id, folded)
}

/// [`set_entry`] in the file attached as `file` (`main` for a file opened
/// alone), keeping the file's totals ([`crate::search::files`]): an entry
/// removed takes its tokens, read from FTS5's record of each entry's length,
/// out of them, and one written adds its own.
pub(crate) fn write_entry(
    conn: &Connection,
    file: &str,
    table: &str,
    id: i64,
    folded: Option<&str>,
) -> Result<()> {
    let length = |conn: &Connection| -> Result<Option<i64>> {
        let size: Option<Vec<u8>> = conn.value(
            &format!("SELECT sz FROM {file}.{table}_docsize WHERE id = ?1"),
            [id],
        )?;
        size.map(|size| {
            entry_length(&size)
                .ok_or_else(|| StoreError::stored(0, "a full-text entry has no length"))
        })
        .transpose()
    };
    let total = |conn: &Connection, entries: i64, tokens: i64| -> Result<()> {
        conn.prepare_cached(&format!(
            "UPDATE {file}.totals SET entries = entries + ?2, tokens = tokens + ?3 WHERE name = ?1"
        ))?
        .execute(params![table, entries, tokens])?;
        Ok(())
    };
    if let Some(tokens) = length(conn)? {
        conn.prepare_cached(&format!("DELETE FROM {file}.{table} WHERE rowid = ?1"))?
            .execute([id])?;
        total(conn, -1, -tokens)?;
    }
    if let Some(folded) = folded {
        conn.prepare_cached(&format!(
            "INSERT INTO {file}.{table}(rowid, body) VALUES (?1, ?2)"
        ))?
        .execute(params![id, folded])?;
        let tokens = length(conn)?
            .ok_or_else(|| StoreError::internal("a written full-text entry has no length"))?;
        total(conn, 1, tokens)?;
    }
    Ok(())
}

/// An entry's token count from its FTS5 size record: one SQLite varint for
/// the one column.
fn entry_length(size: &[u8]) -> Option<i64> {
    let mut value: u64 = 0;
    for (n, &byte) in size.iter().enumerate() {
        if n == 8 {
            return Some(((value << 8) | u64::from(byte)) as i64);
        }
        value = (value << 7) | u64::from(byte & 0x7f);
        if byte & 0x80 == 0 {
            return Some(value as i64);
        }
    }
    None
}

/// Removes a text row and queues the removal of its search entries; its
/// group leaves once nothing names it.
pub(crate) fn remove(i: &Connection, keys: &mut KeysByHash, id: i64) -> Result<()> {
    i.execute(
        "INSERT OR IGNORE INTO search_pending(text_id, fts_table)
         SELECT ?1, bit FROM (SELECT 1 AS bit UNION ALL SELECT 2)
         WHERE (SELECT indexed FROM text WHERE id = ?1) & bit <> 0",
        [id],
    )?;
    groups::delete(i, keys, id)
}

/// The rows this module declares statements for, for the every-statement test.
#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<PendingEntry>();
    groups::declared_rows(check);
}

#[cfg(test)]
pub(crate) mod tests;
