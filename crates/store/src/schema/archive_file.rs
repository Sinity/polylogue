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
/// records it in `archive.json`. An addition fills only the columns it adds;
/// a [`super::Conversion`] after it may also rewrite the stored copies of
/// those facts. Every addition and conversion runs in one transaction with
/// the format bump, so a refusal leaves the file at its format, unchanged.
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
    if stored.is_empty() && recorded.is_none() {
        reserve_page_bytes(conn, schema)?;
    }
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
    // The database commits before archive.json is written. Resume a verified
    // addition after an interrupted open, and refuse a file older than recorded.
    if let Some(format) = recorded.filter(|format| *format > found) {
        return Err(StoreError::stored_data(format!(
            "archive.json names {schema}.db at format {format}, but the file is at {found}"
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
    // A file at this build's format is only read: opening a serving archive
    // writes nothing into its log.
    if found < current {
        for (n, addition) in file.additions.iter().enumerate().skip(found as usize - 1) {
            tx.execute_batch(&qualified(addition, schema))?;
            let format = n as u32 + 2;
            for conversion in file.conversions.iter().filter(|c| c.format == format) {
                (conversion.run)(&tx, schema)?;
            }
        }
        tx.pragma_update(Some(schema), "user_version", current)?;
    }
    tx.commit()?;
    crate::source::use_log(conn, schema)?;
    Ok(current)
}

/// What is wrong with the schema of the archive file attached as
/// `file.schema` (read-only is enough), or `None` when it is the declared
/// schema of the format its `user_version` names. `status --verify` reports
/// it; nothing is changed.
pub fn check(conn: &Connection, file: &ArchiveFile) -> Result<Option<String>> {
    let schema = file.schema.name();
    let found = user_version(conn, schema)?;
    if format_id(conn, schema)? != FORMAT_ID || found == 0 {
        return Ok(Some(format!(
            "{schema}.db does not carry Polylogue's format id and a format number"
        )));
    }
    let current = file.format();
    if found > current {
        return Ok(Some(format!(
            "{schema}.db is at format {found}, newer than this build's {current}"
        )));
    }
    let formats = formats_of(file)?;
    let stored = schema_rows(conn, schema)?;
    Ok((stored != formats[found as usize - 1]).then(|| nearest_difference(&stored, &formats)))
}

/// Bytes left free at the end of every page of an archive file, for a page
/// checksum (SQLite's checksum VFS stores 8). They can be set only before a
/// file's first page is written, so every archive file is created with them.
pub(crate) const RESERVED_PAGE_BYTES: i32 = 8;

/// Asks SQLite to create the empty file attached as `schema` with
/// [`RESERVED_PAGE_BYTES`] free in each page.
#[allow(unsafe_code)]
fn reserve_page_bytes(conn: &Connection, schema: &str) -> Result<()> {
    let name = std::ffi::CString::new(schema).map_err(|error| {
        StoreError::internal(format!("a schema name holds a NUL byte: {error}"))
    })?;
    let mut reserve: std::ffi::c_int = RESERVED_PAGE_BYTES;
    // SAFETY: the handle is this live connection's; the file control reads
    // and writes one int through the pointer, which outlives the call.
    let rc = unsafe {
        rusqlite::ffi::sqlite3_file_control(
            conn.handle(),
            name.as_ptr(),
            rusqlite::ffi::SQLITE_FCNTL_RESERVE_BYTES,
            (&mut reserve as *mut std::ffi::c_int).cast(),
        )
    };
    if rc != rusqlite::ffi::SQLITE_OK {
        return Err(StoreError::internal(format!(
            "SQLite refused to reserve page bytes in {schema}.db (code {rc})"
        )));
    }
    Ok(())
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
