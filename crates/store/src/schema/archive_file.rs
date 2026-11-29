//! Opening one archive file at this build's format. The connection has the
//! file attached writable under its schema name
//! ([`crate::source::attach_unopened`]); the file is switched to WAL only
//! after its format is accepted, so a refused file is left as it was.
use super::{
    ArchiveFile, FORMAT_ID, declared_rows, format_id, nearest_difference, qualified, schema_rows,
    user_version,
};
use crate::index::file::ArchiveId;
use crate::{Result, StoreError};
use rusqlite::Connection;

/// Creates the file's tables when it has none, applies the additions after
/// the format it is at, and refuses a newer format, a schema that is neither a
/// declared format nor reachable by additions, and a file of another archive.
/// `recorded` is the format `archive.json` names for the file (`None` or 0
/// when it names none). Returns the format the file is now at; the caller
/// records it in `archive.json`. Rows are never rewritten.
pub fn open(
    conn: &Connection,
    file: &ArchiveFile,
    recorded: Option<u32>,
    archive_id: &ArchiveId,
) -> Result<u32> {
    let schema = file.schema.name();
    let current = file.format();
    let recorded = recorded.filter(|format| *format > 0);
    let stored = schema_rows(conn, schema)?;
    let tx = rusqlite::Transaction::new_unchecked(conn, rusqlite::TransactionBehavior::Immediate)?;
    if stored.is_empty() {
        if let Some(format) = recorded {
            return Err(StoreError::stored_data(format!(
                "archive.json names {schema}.db at format {format}, but the file holds no tables"
            )));
        }
        tx.execute_batch(&qualified(file.base, schema))?;
        for addition in file.additions {
            tx.execute_batch(&qualified(addition, schema))?;
        }
        tx.execute(
            &format!(
                "INSERT INTO {schema}.meta(key, value) VALUES ('archive_id', ?1), ('commit_number', '0')"
            ),
            [&archive_id.0],
        )?;
        tx.pragma_update(Some(schema), "application_id", FORMAT_ID)?;
        tx.pragma_update(Some(schema), "user_version", current)?;
        tx.commit()?;
        crate::source::use_log(conn, schema)?;
        return Ok(current);
    }
    let found = user_version(&tx, schema)?;
    if format_id(&tx, schema)? != FORMAT_ID || found == 0 {
        return Err(StoreError::OtherFormat {
            database: schema,
            found,
        });
    }
    if found > current {
        return Err(StoreError::NewerSchema {
            database: schema,
            found,
            current,
        });
    }
    if recorded.is_some_and(|format| format != found) {
        return Err(StoreError::stored_data(format!(
            "archive.json names {schema}.db at format {}, but the file is at {found}",
            recorded.unwrap_or_default()
        )));
    }
    let formats = formats_of(file)?;
    if stored != formats[found as usize - 1] {
        return Err(StoreError::SchemaDiffers {
            database: schema,
            difference: nearest_difference(&stored, &formats),
        });
    }
    let id: Option<String> = tx
        .query_row(
            &format!("SELECT value FROM {schema}.meta WHERE key = 'archive_id'"),
            [],
            |row| row.get(0),
        )
        .ok();
    if id.as_deref() != Some(archive_id.0.as_str()) {
        return Err(StoreError::OtherArchive { database: schema });
    }
    for addition in &file.additions[found as usize - 1..] {
        tx.execute_batch(&qualified(addition, schema))?;
    }
    tx.pragma_update(Some(schema), "user_version", current)?;
    tx.commit()?;
    crate::source::use_log(conn, schema)?;
    Ok(current)
}

/// The schema after the base and each prefix of the additions: index `n - 1`
/// is format `n`.
fn formats_of(file: &ArchiveFile) -> Result<Vec<Vec<(String, String, String)>>> {
    let mut parts = vec![file.base];
    let mut formats = vec![declared_rows(&parts)?];
    for addition in file.additions {
        parts.push(addition);
        formats.push(declared_rows(&parts)?);
    }
    Ok(formats)
}
