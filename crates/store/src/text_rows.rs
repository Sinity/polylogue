//! Stored texts and their deferred full-text entries. A text row is found
//! by its hash, or inserted under the next key AUTOINCREMENT gives, so a key a
//! removed text had is never given to another text while an entry may still
//! name it. Which search indexes a text belongs to follows the blocks that
//! hold it, through the index schema's triggers (`schema/index/search.sql`);
//! after the writer commits, one search thread per full-text file computes
//! the queued changes to its file's entries and writes them there on its own
//! connection, and the writer settles the queue rows they answer
//! ([`settle_entries`]).

use crate::{Result, StoreError};
mod groups;
use crate::row::{Rows as _, row};
pub(crate) use groups::{PreparedTexts, column, joined, read};
use rusqlite::{Connection, OptionalExtension as _, TransactionBehavior, params};

/// The row of a complete text hash: the stored one, or a new row holding
/// the prepared body.
pub(crate) fn resolve(
    conn: &Connection,
    hash: &[u8; 32],
    prepared: Option<groups::PreparedTextInGroup<'_>>,
) -> Result<i64> {
    if let Some(id) = crate::row_keys::find_one(conn, crate::row_keys::Keyed::Text, hash)? {
        return Ok(id);
    }
    let prepared =
        prepared.ok_or_else(|| StoreError::Invalid("a new text has no prepared bytes".into()))?;
    groups::insert(conn, hash, prepared)
}

/// The text row for `body`, stored once per distinct content.
#[cfg(test)]
pub(crate) fn intern(conn: &Connection, body: &str) -> Result<i64> {
    let hash = blake3::hash(body.as_bytes());
    let prepared = PreparedTexts::pack([body])?;
    resolve(conn, hash.as_bytes(), prepared.get(hash.as_bytes()))
}

/// Makes text `id` a member of the search index `bit` names and queues its
/// entry, as a block of that kind holding it would.
#[cfg(test)]
pub(crate) fn mark_searched(conn: &Connection, id: i64, bit: i64) -> Result<()> {
    let changed = conn.execute(
        "UPDATE text SET indexed = indexed | ?2 WHERE id = ?1 AND indexed & ?2 = 0",
        params![id, bit],
    )?;
    if changed != 0 {
        conn.execute(
            "INSERT OR IGNORE INTO search_pending(entry_key, fts_table) VALUES (?1, ?2)",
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

/// The queue's index number of the trigram index on tool calls; 1 and 2
/// are the bits of `text.indexed`.
pub(crate) const TOOL_CALL_TRIGRAM: i64 = 3;

#[derive(Debug)]
struct SearchEntry {
    /// A text's ID, or a tool call's key for [`TOOL_CALL_TRIGRAM`].
    entry_key: i64,
    fts_table: i64,
    /// What the entry becomes: `None` when the text is no longer a member
    /// of the index (or no longer exists), or the tool call is gone, so its
    /// entry leaves.
    content: Option<EntryContent>,
}

#[derive(Debug)]
enum EntryContent {
    Text {
        /// The text's content hash when it was read: an entry applies only
        /// to the same content.
        hash: Vec<u8>,
        folded: String,
    },
    /// A tool call's command and path as read; an entry applies only while
    /// the call holds the same.
    ToolCall {
        command: Option<String>,
        path: Option<String>,
    },
}

/// What an entry was written from, compared with the index before its queue
/// row is settled ([`current`]).
#[derive(Debug, Clone, PartialEq, Eq)]
enum WrittenFrom {
    Text(Vec<u8>),
    ToolCall {
        command: Option<String>,
        path: Option<String>,
    },
}

impl EntryContent {
    fn written_from(&self) -> WrittenFrom {
        match self {
            Self::Text { hash, .. } => WrittenFrom::Text(hash.clone()),
            Self::ToolCall { command, path } => WrittenFrom::ToolCall {
                command: command.clone(),
                path: path.clone(),
            },
        }
    }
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
            .map(|last| (last.entry_key, last.fts_table))
    }
}

row! {
    /// A queued change to an entry in the full-text files.
    struct PendingEntry {
        entry_key: i64,
        fts_table: i64,
    }
    statements {
        const NEXT = "SELECT entry_key, fts_table FROM search_pending
            WHERE (entry_key, fts_table) > (?1, ?2) AND (entry_key, fts_table) <= (?3, ?4)
              AND (?6 IS NULL OR ((entry_key % ?7) + ?7) % ?7 = ?6)
            ORDER BY entry_key, fts_table LIMIT ?5";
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
    for PendingEntry {
        entry_key,
        fts_table,
    } in pending
    {
        let content = if fts_table == TOOL_CALL_TRIGRAM {
            let call: Option<(Option<String>, Option<String>)> = tx
                .prepare_cached("SELECT command, path FROM tool_call WHERE pk = ?1")?
                .query_row([entry_key], |row| Ok((row.get(0)?, row.get(1)?)))
                .optional()?;
            call.map(|(command, path)| {
                bytes +=
                    command.as_ref().map_or(0, String::len) + path.as_ref().map_or(0, String::len);
                EntryContent::ToolCall { command, path }
            })
        } else {
            let member: Option<Vec<u8>> = tx.value(
                "SELECT hash FROM text WHERE id = ?1 AND indexed & ?2 <> 0",
                [entry_key, fts_table],
            )?;
            match member {
                Some(hash) => {
                    let (folded, length) = folded_text(read(&tx, entry_key)?);
                    bytes += length;
                    Some(EntryContent::Text { hash, folded })
                }
                None => None,
            }
        };
        entries.push(SearchEntry {
            entry_key,
            fts_table,
            content,
        });
        if bytes >= byte_limit {
            break;
        }
    }
    tx.finish()?;
    Ok(SearchEntries { entries })
}

/// Whether a computed change still answers its queue row: the row is there
/// and the text's membership and content, or the tool call's command and
/// path, are what the change was computed from (`None`: the text is no
/// member, or the call is gone). A change overtaken by a later write is left
/// for the next read.
fn current(
    conn: &Connection,
    entry_key: i64,
    fts_table: i64,
    from: Option<&WrittenFrom>,
) -> Result<bool> {
    macro_rules! queued_and {
        ($condition:literal) => {
            concat!(
                "SELECT EXISTS(SELECT 1 FROM search_pending WHERE entry_key = ?1 AND fts_table = ?2) AND ",
                $condition
            )
        };
    }
    let current = match from {
        Some(WrittenFrom::Text(hash)) => conn.value(
            queued_and!(
                "EXISTS(SELECT 1 FROM text WHERE id = ?1 AND indexed & ?2 <> 0 AND hash = ?3)"
            ),
            params![entry_key, fts_table, hash],
        )?,
        Some(WrittenFrom::ToolCall { command, path }) => conn.value(
            queued_and!(
                "EXISTS(SELECT 1 FROM tool_call WHERE pk = ?1 AND command IS ?3 AND path IS ?4)"
            ),
            params![entry_key, fts_table, command, path],
        )?,
        None if fts_table == TOOL_CALL_TRIGRAM => conn.value(
            queued_and!("NOT EXISTS(SELECT 1 FROM tool_call WHERE pk = ?1)"),
            params![entry_key, fts_table],
        )?,
        None => conn.value(
            queued_and!("NOT EXISTS(SELECT 1 FROM text WHERE id = ?1 AND indexed & ?2 <> 0)"),
            params![entry_key, fts_table],
        )?,
    };
    Ok(current == Some(true))
}

/// The entries a search thread wrote into its full-text file, for the index
/// writer to settle ([`settle_entries`]): each entry's key, index and what
/// it was written from (`None` for a removed entry).
#[derive(Debug, Default)]
pub(crate) struct WrittenEntries {
    entries: Vec<(i64, i64, Option<WrittenFrom>)>,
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
        let from = entry.content.as_ref().map(EntryContent::written_from);
        if current(&snapshot, entry.entry_key, entry.fts_table, from.as_ref())? {
            entries.push((entry, from));
        }
    }
    snapshot.finish()?;
    if entries.is_empty() {
        return Ok(WrittenEntries::default());
    }
    let tx = rusqlite::Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
    let mut written = Vec::with_capacity(entries.len());
    for (entry, from) in entries {
        write_any_entry(&tx, "main", &entry)?;
        written.push((entry.entry_key, entry.fts_table, from));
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
    let tx = crate::unit::Unit::begin(conn)?;
    let mut settled = 0;
    for (entry_key, fts_table, from) in &written.entries {
        if current(&tx, *entry_key, *fts_table, from.as_ref())? {
            tx.prepare_cached(
                "DELETE FROM search_pending WHERE entry_key = ?1 AND fts_table = ?2",
            )?
            .execute(params![entry_key, fts_table])?;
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
#[cfg(test)]
pub(crate) fn apply_entries(conn: &Connection, computed: &SearchEntries) -> Result<u64> {
    if computed.is_empty() || !crate::search::files::attached(conn)? {
        return Ok(0);
    }
    let tx = rusqlite::Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
    let mut applied = Vec::new();
    for entry in &computed.entries {
        let from = entry.content.as_ref().map(EntryContent::written_from);
        if current(&tx, entry.entry_key, entry.fts_table, from.as_ref())? {
            let file = crate::search::files::schema(crate::search::files::file_of(entry.entry_key));
            write_any_entry(&tx, &file, entry)?;
            applied.push((entry.entry_key, entry.fts_table, from));
        }
    }
    tx.commit()?;
    settle_entries(conn, &WrittenEntries { entries: applied })
}

/// The tool calls whose trigram entries, in any full-text file attached to
/// `conn`, hold every three-character sequence of `value`, in key order.
#[cfg(test)]
pub(crate) fn tool_calls_holding(conn: &Connection, value: &str) -> Vec<i64> {
    let union = (0..crate::search::files::FILES)
        .map(|n| {
            let file = crate::search::files::schema(n);
            format!(
                "SELECT f.rowid FROM {file}.tool_call_trigram f WHERE f.tool_call_trigram MATCH ?1"
            )
        })
        .collect::<Vec<_>>()
        .join(" UNION ALL ");
    let mut calls: Vec<i64> = conn
        .prepare(&union)
        .unwrap()
        .query_map([crate::search::holds_every_sequence(value)], |row| {
            row.get(0)
        })
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    calls.sort_unstable();
    calls
}

/// Drains a test archive's committed search work without a running writer.
#[cfg(test)]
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

#[cfg(test)]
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

/// Writes or removes `entry` in the file attached as `file`.
fn write_any_entry(conn: &Connection, file: &str, entry: &SearchEntry) -> Result<()> {
    match &entry.content {
        Some(EntryContent::ToolCall { command, path }) => write_tool_call_entry(
            conn,
            file,
            entry.entry_key,
            Some((command.as_deref(), path.as_deref())),
        ),
        None if entry.fts_table == TOOL_CALL_TRIGRAM => {
            write_tool_call_entry(conn, file, entry.entry_key, None)
        }
        Some(EntryContent::Text { folded, .. }) => write_entry(
            conn,
            file,
            crate::search::table_of_bit(entry.fts_table),
            entry.entry_key,
            Some(folded),
        ),
        None => write_entry(
            conn,
            file,
            crate::search::table_of_bit(entry.fts_table),
            entry.entry_key,
            None,
        ),
    }
}

/// Makes tool call `pk`'s trigram entry in the file attached as `file` hold
/// its command and path, or removes it. The table keeps no content, so an
/// entry leaves by its key alone (`contentless_delete`); writing the same
/// entry twice leaves one.
fn write_tool_call_entry(
    conn: &Connection,
    file: &str,
    pk: i64,
    call: Option<(Option<&str>, Option<&str>)>,
) -> Result<()> {
    conn.prepare_cached(&format!(
        "DELETE FROM {file}.tool_call_trigram WHERE rowid = ?1"
    ))?
    .execute([pk])?;
    if let Some((command, path)) = call {
        conn.prepare_cached(&format!(
            "INSERT INTO {file}.tool_call_trigram(rowid, command, path) VALUES (?1, ?2, ?3)"
        ))?
        .execute(params![pk, command, path])?;
    }
    Ok(())
}

/// Makes text `id`'s entry in the ranked index `table` hold `folded`, or
/// removes it, in the file attached as `file` (`main` for a file opened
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
pub(crate) fn remove(i: &Connection, id: i64) -> Result<()> {
    i.execute(
        "INSERT OR IGNORE INTO search_pending(entry_key, fts_table)
         SELECT ?1, bit FROM (SELECT 1 AS bit UNION ALL SELECT 2)
         WHERE (SELECT indexed FROM text WHERE id = ?1) & bit <> 0",
        [id],
    )?;
    groups::delete(i, id)
}

/// The rows this module declares statements for, for the every-statement test.
#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<PendingEntry>();
    groups::declared_rows(check);
}

#[cfg(test)]
pub(crate) mod tests;
