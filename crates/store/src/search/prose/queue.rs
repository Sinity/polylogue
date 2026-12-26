//! The changes waiting to enter the prose index (`prose_pending`): one row
//! per block or document whose entries are to be written again, queued by
//! the index schema's triggers when its text or a fact its entries hold
//! changes. A row says only that something changed. Whoever takes it reads
//! the block as it then is, so entries written twice, late or after a crash
//! are those of the current rows.

use super::{Entry, Kind, Owner, Prose};
use crate::{Result, StoreError};
use rusqlite::{Connection, OptionalExtension as _, params};

/// The key of a queue row: `prose_pending.owner`.
pub(crate) type Key = i64;

/// The most rows and text one read of the queue takes.
const ROWS: i64 = 2_000;

/// A queue row that was read, and what its owner's entries are to be.
#[derive(Debug)]
pub(crate) struct Change {
    pub key: Key,
    /// How often the row was queued when it was read: one queued again
    /// since is not settled by the entries this read gave.
    pub change: i64,
    pub entries: Vec<Entry>,
}

#[derive(Debug, Default)]
pub(crate) struct Changes {
    pub changes: Vec<Change>,
    /// The index commit they were read at.
    pub index: u64,
    /// No later row waited within the bounds of the read.
    pub last: bool,
}

/// The owner a queue key names, as the triggers write it: twice `block.pk`,
/// or twice `document.pk` and one.
fn owner(key: Key) -> Owner {
    if key & 1 == 0 {
        Owner::Block(key >> 1)
    } else {
        Owner::Document(key >> 1)
    }
}

/// The number of the last commit of the index `conn` has open.
fn index_commit(conn: &Connection) -> Result<u64> {
    crate::meta_get(conn, "commit_number")?.map_or(Ok(0), |number| {
        number.parse().map_err(|error| {
            StoreError::stored_data(format!(
                "the index's commit number is not a number: {error}"
            ))
        })
    })
}

/// Reads the next queue rows after `after` and up to `through`, with the
/// entries of each owner as the same snapshot has them, up to about `bytes`
/// of text.
pub(crate) fn pending(
    conn: &Connection,
    bytes: usize,
    after: Key,
    through: Key,
) -> Result<Changes> {
    let tx = conn.unchecked_transaction()?;
    let rows: Vec<(Key, i64)> = tx
        .prepare_cached(
            "SELECT owner, change FROM prose_pending WHERE owner > ?1 AND owner <= ?2
             ORDER BY owner LIMIT ?3",
        )?
        .query_map(params![after, through, ROWS], |row| {
            Ok((row.get(0)?, row.get(1)?))
        })?
        .collect::<rusqlite::Result<_>>()?;
    let mut read = Changes {
        index: index_commit(&tx)?,
        last: (rows.len() as i64) < ROWS,
        ..Changes::default()
    };
    let mut length = 0;
    let count = rows.len();
    for (at, (key, change)) in rows.into_iter().enumerate() {
        let entries = match owner(key) {
            Owner::Block(pk) => block(&tx, pk)?.into_iter().collect(),
            Owner::Document(pk) => document(&tx, pk)?,
        };
        length += entries
            .iter()
            .map(|entry| entry.folded.len())
            .sum::<usize>();
        read.changes.push(Change {
            key,
            change,
            entries,
        });
        if length >= bytes {
            read.last &= at + 1 == count;
            break;
        }
    }
    tx.finish()?;
    Ok(read)
}

/// Whether plain words find the message `m`: harness prompts are left out
/// except summaries, and unknown authorship stays searchable.
pub(crate) fn eligible(m: &str) -> String {
    format!(
        "({m}.written_by IN ('human','model','unknown') OR {m}.prompt_kind IS 'compaction_summary')"
    )
}

pub(super) fn block(conn: &Connection, pk: i64) -> Result<Option<Entry>> {
    static SQL: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let sql = SQL.get_or_init(|| {
        format!(
            "SELECT b.kind, b.text_id, m.pk, m.session_pk, m.at, m.at_until, {}, {}
             FROM block b JOIN message m ON m.pk = b.message_pk
             WHERE b.pk = ?1 AND b.text_id IS NOT NULL AND b.kind IN ('text', 'thinking')",
            crate::session_sql::own_messages("m", None),
            eligible("m")
        )
    });
    let found = conn
        .prepare_cached(sql)?
        .query_row([pk], |row| {
            let kind: String = row.get(0)?;
            Ok((
                row.get::<_, i64>(1)?,
                Entry {
                    kind: if kind == "text" {
                        Kind::Text
                    } else {
                        Kind::Thinking
                    },
                    block: pk,
                    message: row.get(2)?,
                    session: row.get(3)?,
                    at: row.get(4)?,
                    at_until: row.get(5)?,
                    own: row.get(6)?,
                    eligible: row.get(7)?,
                    folded: String::new(),
                },
            ))
        })
        .optional()?;
    found
        .map(|(text, mut entry)| {
            entry.folded = polylogue_model::text::fold(&crate::text_rows::read(conn, text)?);
            Ok(entry)
        })
        .transpose()
}

fn document(conn: &Connection, pk: i64) -> Result<Vec<Entry>> {
    let mut entries = conn
        .prepare_cached(
            "SELECT b.text_id, b.position, d.at, d.at_until
             FROM document_block b JOIN document d ON d.pk = b.document_pk
             WHERE b.document_pk = ?1 AND b.kind = 'text' AND b.text_id IS NOT NULL
             ORDER BY b.position",
        )?
        .query_map([pk], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                Entry {
                    kind: Kind::Document,
                    block: row.get(1)?,
                    message: pk,
                    session: 0,
                    at: row.get(2)?,
                    at_until: row.get(3)?,
                    own: true,
                    eligible: true,
                    folded: String::new(),
                },
            ))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    for (text, entry) in &mut entries {
        entry.folded = polylogue_model::text::fold(&crate::text_rows::read(conn, *text)?);
    }
    Ok(entries.into_iter().map(|(_, entry)| entry).collect())
}

/// Entries written and not yet committed, by the queue rows they answer.
#[derive(Debug, Default)]
pub(crate) struct Written {
    pub rows: Vec<(Key, i64)>,
    index: u64,
}

/// Writes the entries of `changes`, which [`commit`] makes visible.
pub(crate) fn write(
    writer: &mut super::Writer,
    changes: Changes,
    written: &mut Written,
) -> Result<()> {
    written.index = written.index.max(changes.index);
    for change in changes.changes {
        writer.replace(owner(change.key), &change.entries)?;
        written.rows.push((change.key, change.change));
    }
    Ok(())
}

/// Commits what was written and returns the queue rows it answers.
pub(crate) fn commit(
    writer: &mut super::Writer,
    written: &mut Written,
    paths: Option<&crate::paths::HomePaths>,
) -> Result<Vec<(Key, i64)>> {
    let answered = std::mem::take(written);
    writer.commit(answered.index, paths)?;
    Ok(answered.rows)
}

/// Removes the queue rows whose entries are committed, in the caller's
/// transaction; returns how many. One queued again since stays.
pub(crate) fn settle(tx: &Connection, rows: &[(Key, i64)]) -> Result<u64> {
    let mut statement =
        tx.prepare_cached("DELETE FROM prose_pending WHERE owner = ?1 AND change = ?2")?;
    let mut settled = 0;
    for (key, change) in rows {
        settled += statement.execute(params![key, change])? as u64;
    }
    Ok(settled)
}

/// Queues every block and document that has prose, for an index that holds
/// no entry of an earlier text; returns how many.
pub(crate) fn refill(conn: &Connection) -> Result<u64> {
    let queued = conn.execute(
        "INSERT INTO prose_pending(owner, change, replaced)
         SELECT pk * 2, 1, 0 FROM block WHERE kind IN ('text', 'thinking') AND text_id IS NOT NULL
         UNION ALL
         SELECT DISTINCT document_pk * 2 + 1, 1, 0 FROM document_block
         WHERE kind = 'text' AND text_id IS NOT NULL
         ON CONFLICT (owner) DO UPDATE SET change = change + 1",
        [],
    )?;
    Ok(queued as u64)
}

/// Refuses entries read from a later commit than the index has: the index
/// lost that commit, in a power cut or to an older copy, and nothing in its
/// queue says which entries it no longer has.
pub(crate) fn verify(conn: &Connection, prose: &Prose) -> Result<()> {
    if prose.snapshot()?.commit().index > index_commit(conn)? {
        return Err(StoreError::stored_data(
            "the prose index is ahead of the index it belongs to",
        ));
    }
    Ok(())
}

/// Writes every waiting change on a connection without a running writer.
#[cfg(test)]
pub(crate) fn index_pending(conn: &Connection) -> Result<u64> {
    let Some(prose) = crate::search::files::prose(conn)? else {
        return Ok(0);
    };
    let mut writer = super::Writer::new(prose)?;
    let mut settled = 0;
    loop {
        let changes = pending(conn, crate::text_rows::SEARCH_BYTES, Key::MIN, Key::MAX)?;
        if changes.changes.is_empty() {
            return Ok(settled);
        }
        let mut written = Written::default();
        write(&mut writer, changes, &mut written)?;
        let rows = commit(&mut writer, &mut written, None)?;
        let tx = crate::unit::Unit::begin(conn)?;
        settled += settle(&tx, &rows)?;
        crate::archive::bump_counter(&tx)?;
        tx.commit()?;
    }
}
