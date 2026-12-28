//! Stored texts and their deferred full-text entries. A text row is found
//! by its hash, or inserted under the next key AUTOINCREMENT gives, so a key a
//! removed text had is never given to another text while an entry may still
//! name it. Whether a text has an entry among tool output follows the blocks
//! that name it (`block.role`): the index schema's triggers
//! (`schema/index/search/0001.sql`) queue the wanted membership when the first
//! such block arrives or the last one leaves. After the writer
//! commits, one search thread per full-text file computes the queued changes
//! to its file's entries and writes them there on its own connection, and
//! the writer settles the queue rows they answer ([`settle_entries`]). The
//! prose index has its own queue ([`crate::search::prose::queue`]). A
//! text's statement holds (`parse_holds`) keep its row, not its entries.

use crate::output_files::FileState;
use crate::{Result, StoreError};
mod groups;
use crate::row::{Rows as _, row};
pub(crate) use groups::{PreparedText, PreparedTexts, joined, read};
use rusqlite::{Connection, TransactionBehavior, params};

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
        prepared.ok_or_else(|| StoreError::Internal("a new text has no prepared bytes".into()))?;
    groups::insert(conn, hash, prepared)
}

/// The text row for `body`, stored once per distinct content.
#[cfg(test)]
pub(crate) fn intern(conn: &Connection, body: &str) -> Result<i64> {
    let hash = blake3::hash(body.as_bytes());
    let prepared = PreparedTexts::pack([body])?;
    resolve(conn, hash.as_bytes(), prepared.get(hash.as_bytes()))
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

/// The key of a search queue row: a text's here, an owner's in the queue of
/// prose ([`crate::search::prose::queue::Key`]).
pub(crate) type SearchKey = i64;
pub(crate) const FIRST_SEARCH_KEY: SearchKey = i64::MIN;
pub(crate) const LAST_SEARCH_KEY: SearchKey = i64::MAX;

#[derive(Debug)]
struct SearchEntry {
    text_id: i64,
    /// What the entry becomes: `None` when the queue wants it removed.
    text: Option<EntryText>,
}

#[derive(Debug)]
struct EntryText {
    /// What was read: an entry applies only to the same content.
    written: WrittenOutput,
    folded: String,
}

/// What a text's entry was made from.
#[derive(Debug)]
pub(crate) struct WrittenOutput {
    source: EntrySource,
    /// How much of the source's file it holds, when it has one.
    file: Option<FileState>,
}

row! {
    /// The content of a text's entry: the text's hash, and the revision of
    /// the file that keeps the whole output of a result with that text.
    pub(crate) struct EntrySource {
        hash: Vec<u8>,
        input: Option<String>,
        revision: Option<i64>,
    }
    statements {
        const OF_TEXT = "SELECT t.hash, f.input, f.revision FROM text t
            LEFT JOIN side_file f ON f.input = (
                SELECT s.input FROM output_file o JOIN side_file s ON s.file = o.file
                WHERE o.text_id = t.id AND s.revision IS NOT NULL
                ORDER BY s.file, s.input LIMIT 1)
            WHERE t.id = ?1";
    }
}

impl EntrySource {
    pub(crate) fn has_file(&self) -> bool {
        self.input.is_some()
    }
}

/// The text of `source` as searched, `part` being the stored text, and how
/// much of its file that holds. Without an archive, as in a fixture of bare
/// tables, it is the stored text alone.
pub(crate) fn whole_output(
    archive: Option<&crate::Archive>,
    source: &EntrySource,
    part: String,
) -> Result<(String, Option<FileState>)> {
    let (Some(archive), Some(input)) = (archive, &source.input) else {
        return Ok((part, None));
    };
    Ok(match crate::output_files::read(archive, input)? {
        Some((_, state @ FileState::Binary)) => (part, Some(state)),
        Some((file, state)) => (crate::output_files::joined(&part, &file), Some(state)),
        None => (part, None),
    })
}

/// What the entry of `text_id` is made of; `None` when the text is gone.
pub(crate) fn entry_source(conn: &Connection, text_id: i64) -> Result<Option<EntrySource>> {
    conn.maybe(&EntrySource::OF_TEXT, [text_id])
}

impl SearchEntries {
    /// Nothing to apply: the queue was empty when it was read.
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The last key read by this batch.
    pub(crate) fn last_key(&self) -> Option<SearchKey> {
        self.entries.last().map(|last| last.text_id)
    }
}

row! {
    /// A queued change to a text's full-text entry.
    struct PendingEntry {
        text_id: i64,
        wanted: bool,
    }
    statements {
        const NEXT = "SELECT text_id, wanted FROM output_pending
            WHERE text_id > ?1 AND text_id <= ?2
              AND (?4 IS NULL OR ((text_id % ?5) + ?5) % ?5 = ?4)
            ORDER BY text_id LIMIT ?3";
    }
}

/// Reads the next queued changes to search entries (of full-text file
/// `file` only, when given) and the folded text of those that enter, up to
/// `byte_limit` of text, in one read transaction. Writes nothing. The file
/// a result names is read from `archive`.
pub(crate) fn pending_entries(
    conn: &Connection,
    archive: Option<&crate::Archive>,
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
            after,
            through,
            SEARCH_ROWS,
            file.map(|file| file as i64),
            crate::search::files::FILES as i64
        ],
    )?;
    let mut entries = Vec::new();
    let mut bytes = 0;
    for PendingEntry { text_id, wanted } in pending {
        // A block naming the text keeps its row, so a wanted entry whose
        // text is gone was overtaken by the text's release. It is settled as
        // a removal ([`current`]) rather than stopping the search queue.
        let source = if wanted {
            entry_source(&tx, text_id)?
        } else {
            None
        };
        if wanted && source.is_none() {
            crate::log!(
                warning,
                "search entry {text_id} was wanted for a text that no longer exists; removing it"
            );
        }
        let text = match source {
            Some(source) => {
                let (text, file) = whole_output(archive, &source, read(&tx, text_id)?)?;
                let (folded, length) = folded_text(text);
                bytes += length;
                let written = WrittenOutput { source, file };
                Some(EntryText { written, folded })
            }
            None => None,
        };
        entries.push(SearchEntry { text_id, text });
        if bytes >= byte_limit {
            break;
        }
    }
    tx.finish()?;
    Ok(SearchEntries { entries })
}

/// Whether a computed change still answers its queue row: the row for the
/// text still wants what the change made of it, and an entry
/// written holds the text's current content. A change overtaken by a later
/// write is left for the next read.
fn current(conn: &Connection, text_id: i64, source: Option<&EntrySource>) -> Result<bool> {
    let current: Option<bool> = match source {
        Some(source) => {
            let wanted: Option<bool> = conn.value(
                "SELECT EXISTS(SELECT 1 FROM output_pending WHERE text_id = ?1 AND wanted)",
                [text_id],
            )?;
            return Ok(
                wanted == Some(true) && entry_source(conn, text_id)?.as_ref() == Some(source)
            );
        }
        // A removal answers a row that wants none, and also a wanted row
        // whose text no longer exists.
        None => conn.value(
            "SELECT EXISTS(SELECT 1 FROM output_pending WHERE text_id = ?1
               AND (NOT wanted OR NOT EXISTS(SELECT 1 FROM text WHERE id = ?1)))",
            [text_id],
        )?,
    };
    Ok(current == Some(true))
}

/// The entries a search thread has written and committed, for the index
/// writer to settle ([`settle_entries`]).
#[derive(Debug)]
pub(crate) enum WrittenEntries {
    /// Tool output: each text and what its entry was written from (`None`
    /// for a removed entry).
    Output(Vec<(i64, Option<WrittenOutput>)>),
    /// Prose: the queue rows as they were read.
    Prose(Vec<(crate::search::prose::queue::Key, i64)>),
}

impl WrittenEntries {
    pub(crate) fn is_empty(&self) -> bool {
        match self {
            Self::Output(entries) => entries.is_empty(),
            Self::Prose(rows) => rows.is_empty(),
        }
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
    paths: &crate::paths::HomePaths,
    computed: SearchEntries,
) -> Result<WrittenEntries> {
    if computed.is_empty() {
        return Ok(WrittenEntries::Output(vec![]));
    }
    let snapshot = index.unchecked_transaction()?;
    let mut entries = Vec::with_capacity(computed.entries.len());
    for entry in computed.entries {
        let source = entry.text.as_ref().map(|text| &text.written.source);
        if current(&snapshot, entry.text_id, source)? {
            entries.push(entry);
        }
    }
    snapshot.finish()?;
    if entries.is_empty() {
        return Ok(WrittenEntries::Output(vec![]));
    }
    let tx = rusqlite::Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
    write_entries(
        &tx,
        "main",
        entries.iter().map(|entry| {
            (
                entry.text_id,
                entry.text.as_ref().map(|text| text.folded.as_str()),
            )
        }),
    )?;
    let written = entries
        .into_iter()
        .map(|entry| (entry.text_id, entry.text.map(|text| text.written)))
        .collect();
    crate::search::publication::commit(tx, paths)?;
    if let Some(file) = conn.path().filter(|path| !path.is_empty()) {
        crate::snapshot_lock::sync_full_text(std::path::Path::new(file))?;
    }
    Ok(WrittenEntries::Output(written))
}

/// Removes the queue rows the written entries answer, those still current
/// ([`current`]), in one index transaction; returns how many. The entries
/// were committed and synced first, so a crash or power cut between the two
/// leaves the rows, and writing them again writes the same entries.
pub(crate) fn settle_entries(conn: &Connection, written: &WrittenEntries) -> Result<u64> {
    if written.is_empty() {
        return Ok(0);
    }
    crate::fault::check("search.before_queue", conn.path().unwrap_or_default())?;
    let tx = crate::unit::Unit::begin(conn)?;
    let settled = match written {
        WrittenEntries::Prose(rows) => crate::search::prose::queue::settle(&tx, rows)?,
        WrittenEntries::Output(entries) => {
            let mut settled = 0;
            for (text_id, written) in entries {
                let source = written.as_ref().map(|written| &written.source);
                if current(&tx, *text_id, source)? {
                    if let Some(WrittenOutput {
                        source,
                        file: Some(state),
                    }) = written
                    {
                        tx.prepare_cached(
                            "UPDATE output_file SET state = CASE WHEN file =
                               (SELECT file FROM side_file WHERE input = ?2) THEN ?3 ELSE ?4 END
                             WHERE text_id = ?1 AND state <> 'absent'",
                        )?
                        .execute(params![
                            text_id,
                            source.input,
                            state.as_str(),
                            FileState::Part.as_str()
                        ])?;
                    }
                    tx.prepare_cached("DELETE FROM output_pending WHERE text_id = ?1")?
                        .execute([text_id])?;
                    settled += 1;
                }
            }
            settled
        }
    };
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
pub(crate) fn apply_entries(conn: &Connection, computed: SearchEntries) -> Result<u64> {
    if computed.is_empty() || !crate::search::files::attached(conn)? {
        return Ok(0);
    }
    let tx = rusqlite::Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
    let mut applied = Vec::new();
    for entry in computed.entries {
        let source = entry.text.as_ref().map(|text| &text.written.source);
        if current(&tx, entry.text_id, source)? {
            set_entry(
                &tx,
                entry.text_id,
                entry.text.as_ref().map(|text| text.folded.as_str()),
            )?;
            applied.push((entry.text_id, entry.text.map(|text| text.written)));
        }
    }
    tx.commit()?;
    settle_entries(conn, &WrittenEntries::Output(applied))
}

/// Drains a test archive's committed search work without a running writer.
#[cfg(test)]
pub(crate) fn index_pending(conn: &Connection) -> Result<u64> {
    let mut written = crate::search::prose::queue::index_pending(conn)?;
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
    let entries = pending_entries(
        conn,
        None,
        byte_limit,
        FIRST_SEARCH_KEY,
        LAST_SEARCH_KEY,
        None,
    )?;
    apply_entries(conn, entries)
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

/// Makes text `id`'s entry hold `folded`, or
/// removes it, in the file that holds the text's entries. Writing the same
/// entry twice leaves one.
#[cfg(test)]
fn set_entry(conn: &Connection, id: i64, folded: Option<&str>) -> Result<()> {
    let file = crate::search::files::schema(crate::search::files::file_of(id));
    write_entries(conn, &file, [(id, folded)])
}

/// Apply one file's changes in order, reading the actual FTS lengths
/// before removal and after insertion. Only the net change to ranking
/// statistics is observable at publication.
pub(crate) fn write_entries<'a>(
    conn: &Connection,
    file: &str,
    entries: impl IntoIterator<Item = (i64, Option<&'a str>)>,
) -> Result<()> {
    use rusqlite::OptionalExtension as _;
    let table = crate::search::OUTPUT_TABLE;
    let mut sizes = conn.prepare_cached(&format!(
        "SELECT sz FROM {file}.{table}_docsize WHERE id = ?1"
    ))?;
    let mut length = |id: i64| -> Result<Option<i64>> {
        let size: Option<Vec<u8>> = sizes.query_row([id], |r| r.get(0)).optional()?;
        size.map(|size| {
            entry_length(&size)
                .ok_or_else(|| StoreError::stored(0, "a full-text entry has no length"))
        })
        .transpose()
    };
    let mut remove =
        conn.prepare_cached(&format!("DELETE FROM {file}.{table} WHERE rowid = ?1"))?;
    let mut insert = conn.prepare_cached(&format!(
        "INSERT INTO {file}.{table}(rowid, body) VALUES (?1, ?2)"
    ))?;
    let (mut count, mut tokens) = (0_i64, 0_i64);
    for (id, folded) in entries {
        if let Some(old) = length(id)? {
            remove.execute([id])?;
            count -= 1;
            tokens -= old;
        }
        if let Some(folded) = folded {
            insert.execute(params![id, folded])?;
            count += 1;
            tokens += length(id)?
                .ok_or_else(|| StoreError::internal("a written full-text entry has no length"))?;
        }
    }
    if count != 0 || tokens != 0 {
        conn.prepare_cached(&format!(
            "UPDATE {file}.totals SET entries = entries + ?2, tokens = tokens + ?3 WHERE name = ?1"
        ))?
        .execute(params![table, count, tokens])?;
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

/// Removes a text row no block names; its group leaves once nothing names
/// it. The removal of its search entries was queued when its last block
/// left, and that queue row outlives the text.
pub(crate) fn remove(i: &Connection, id: i64) -> Result<()> {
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
