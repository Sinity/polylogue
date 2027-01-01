//! Opening one archive file at this build's version. [`inspect`] reads the
//! file and refuses what this build cannot open, changing nothing; the
//! archive's open inspects all of them before [`Inspected::finish`] creates
//! or advances any.
use super::{ArchiveFile, application_id, declared_rows, difference, schema_rows, user_version};
use crate::index::file::ArchiveId;
use crate::{Result, StoreError};
use rusqlite::{Connection, OpenFlags};
use std::path::{Path, PathBuf};

/// A query accelerator, never an evidence format step. A release must
/// accept both layouts before a later writer can install the index.
const LONG_EXTENT: &str = include_str!("long_extent.sql");

fn query_index(file: &ArchiveFile) -> Option<&'static str> {
    (file.schema == crate::source::ArchiveSchema::Inputs).then_some(LONG_EXTENT)
}

/// Both writer and verifier inspect the same declaration. Only a writer
/// uses the returned SQL, and only after all files have passed.
fn layout(
    file: &ArchiveFile,
    version: u32,
    mut stored: Vec<(String, String, String)>,
) -> Result<(String, Option<&'static str>)> {
    let mut missing = query_index(file);
    if version >= 2
        && let Some(expected) = missing
    {
        // A different predicate, a uniqueness constraint or a namesake
        // stays in the inventory and fails the normal comparison.
        if let Some(at) = stored.iter().position(|(kind, name, sql)| {
            kind == "index" && name == "extent_long_end" && *sql == super::statement(expected)
        }) {
            stored.swap_remove(at);
            missing = None;
        }
    }
    let declared = declared_rows(&file.steps[..version as usize])?;
    Ok((difference(&stored, &declared), missing))
}

/// An archive file this build opens, or one still to be created.
pub struct Inspected<'a> {
    file: &'a ArchiveFile,
    path: PathBuf,
    /// The file as its own main database; `None` when there is none yet.
    conn: Option<Connection>,
    /// How many of the file's steps it has; 0 for a new file.
    version: u32,
    /// Optional query index for the archive writer to install after all
    /// files pass inspection. Never needed by a verifier or a pack reader.
    pub(crate) missing_index: Option<&'static str>,
}

/// Reads the file at `path`. `listed` says that `archive.json` names it: such
/// a file exists and has tables, and making it again empty would hide a loss.
/// One it does not name is new, or was created by an open that stopped before
/// it was named.
pub fn inspect<'a>(
    path: &Path,
    file: &'a ArchiveFile,
    listed: bool,
    archive_id: &ArchiveId,
) -> Result<Inspected<'a>> {
    let database = file.schema.name();
    let lost = |what: &str| {
        StoreError::stored_data(format!(
            "archive.json names {database}.db, but the file {what}; \
             put archive/ back from the backup it was taken with"
        ))
    };
    let new = |conn| Inspected {
        file,
        path: path.to_path_buf(),
        conn,
        version: 0,
        missing_index: query_index(file),
    };
    if !path.try_exists()? {
        return if listed {
            Err(lost("is missing"))
        } else {
            Ok(new(None))
        };
    }
    let conn = connect(path, OpenFlags::empty())?;
    let stored = schema_rows(&conn, "main")?;
    let (id, version) = (application_id(&conn, "main")?, user_version(&conn, "main")?);
    if stored.is_empty() && id == 0 && version == 0 {
        return if listed {
            Err(lost("holds no tables"))
        } else {
            Ok(new(Some(conn)))
        };
    }
    if id != file.application_id || version == 0 {
        return Err(StoreError::OtherFormat {
            database,
            found: version,
        });
    }
    if version > file.version() {
        return Err(StoreError::NewerSchema {
            database,
            found: version,
            current: file.version(),
        });
    }
    let (difference, missing_index) = layout(file, version, stored)?;
    if !difference.is_empty() {
        return Err(StoreError::SchemaDiffers {
            database,
            found: version,
            difference,
        });
    }
    if crate::meta_get(&conn, "archive_id")?.as_deref() != Some(archive_id.0.as_str()) {
        return Err(StoreError::OtherArchive { database });
    }
    Ok(Inspected {
        file,
        path: path.to_path_buf(),
        conn: Some(conn),
        version,
        missing_index,
    })
}

impl Inspected<'_> {
    #[cfg(test)]
    pub(super) fn connection(&self) -> &Connection {
        self.conn.as_ref().unwrap()
    }

    /// Whether the file lacks steps this build has.
    pub fn is_older(&self) -> bool {
        self.version > 0 && self.version < self.file.version()
    }

    /// Runs the steps the file does not have, in one transaction with its new
    /// version: a stop leaves it as it was, and the next open does the same
    /// again. A file at this build's version is only read, so opening a
    /// serving archive writes nothing into its log.
    pub fn finish(self, archive_id: &ArchiveId) -> Result<Connection> {
        let database = self.file.schema.name();
        let conn = match self.conn {
            Some(conn) => conn,
            None => connect(&self.path, OpenFlags::SQLITE_OPEN_CREATE)?,
        };
        if self.version < self.file.version() {
            if self.version == 0 {
                reserve_page_bytes(&conn, database)?;
            }
            // Only an authored step reads another file: inputs.db, which has
            // this build's steps by then. A new file has nothing to look up.
            let reads_inputs = self.file.schema == crate::source::ArchiveSchema::Authored;
            if reads_inputs && self.version == 0 {
                attach_no_inputs(&conn)?;
            } else if reads_inputs {
                let inputs = self.path.with_file_name("inputs.db");
                conn.execute("ATTACH ?1 AS inputs", [inputs.to_string_lossy()])?;
            }
            let tx = rusqlite::Transaction::new_unchecked(
                &conn,
                rusqlite::TransactionBehavior::Immediate,
            )?;
            for step in &self.file.steps[self.version as usize..] {
                tx.execute_batch(step)?;
                crate::fault::check("archive.step", database)?;
            }
            if self.version == 0 {
                tx.execute(
                    "INSERT INTO meta(key, value) VALUES ('archive_id', ?1), ('commit_number', '0')",
                    [&archive_id.0],
                )?;
                if self.file.schema == crate::source::ArchiveSchema::Inputs {
                    tx.execute(
                        "INSERT INTO recorder(pk, id, sequence) VALUES (1, ?1, 0)",
                        [&archive_id.0],
                    )?;
                }
                tx.pragma_update(None, "application_id", self.file.application_id)?;
            }
            tx.pragma_update(None, "user_version", self.file.version())?;
            tx.commit()?;
            if reads_inputs {
                conn.execute_batch("DETACH inputs")?;
            }
            crate::fault::check("archive.file_ready", database)?;
        }
        crate::source::use_log(&conn, "main")?;
        Ok(conn)
    }
}

/// Stands in for inputs.db where there is none to read: what the steps of
/// authored.db name of it, with no rows.
pub(super) fn attach_no_inputs(conn: &Connection) -> Result<()> {
    Ok(conn.execute_batch(
        "ATTACH ':memory:' AS inputs;
         CREATE TABLE inputs.revision (input TEXT, number INTEGER) STRICT;",
    )?)
}

/// Opens an archive file writable as a database of its own.
fn connect(path: &Path, create: OpenFlags) -> Result<Connection> {
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX | create,
    )?;
    // Closing this connection must not copy a serving archive's committed log
    // into its file; the writers checkpoint between turns.
    conn.set_db_config(
        rusqlite::config::DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE,
        true,
    )?;
    crate::source::flush_devices(&conn)?;
    conn.pragma_update(None, "foreign_keys", true)?;
    Ok(conn)
}

/// What is wrong with the archive file attached as `file.schema` (read-only
/// is enough), or `None` when it has exactly the tables its version declares.
/// `status --verify` reports it; nothing is changed.
pub fn check(conn: &Connection, file: &ArchiveFile) -> Result<Option<String>> {
    let schema = file.schema.name();
    let found = user_version(conn, schema)?;
    if application_id(conn, schema)? != file.application_id || found == 0 {
        return Ok(Some(format!(
            "{schema}.db does not carry its application ID and a version"
        )));
    }
    if found > file.version() {
        return Ok(Some(format!(
            "{schema}.db is at version {found}, newer than this build's {}",
            file.version()
        )));
    }
    let (difference, _) = layout(file, found, schema_rows(conn, schema)?)?;
    Ok((!difference.is_empty()).then_some(difference))
}

/// Bytes left free at the end of every page of an archive file, for a page
/// checksum (SQLite's checksum VFS stores 8). They can be set only before a
/// file's first page is written, so every archive file is created with them.
pub(crate) const RESERVED_PAGE_BYTES: i32 = 8;

/// Asks SQLite to create the empty main database of `conn` with
/// [`RESERVED_PAGE_BYTES`] free in each page.
#[allow(unsafe_code)]
fn reserve_page_bytes(conn: &Connection, database: &str) -> Result<()> {
    let mut reserve: std::ffi::c_int = RESERVED_PAGE_BYTES;
    // SAFETY: the handle is this live connection's; the file control reads
    // and writes one int through the pointer, which outlives the call.
    let rc = unsafe {
        rusqlite::ffi::sqlite3_file_control(
            conn.handle(),
            c"main".as_ptr(),
            rusqlite::ffi::SQLITE_FCNTL_RESERVE_BYTES,
            (&mut reserve as *mut std::ffi::c_int).cast(),
        )
    };
    if rc != rusqlite::ffi::SQLITE_OK {
        return Err(StoreError::internal(format!(
            "SQLite refused to reserve page bytes in {database}.db (code {rc})"
        )));
    }
    Ok(())
}
