//! What each tool-database input's newest stored dump states, kept as a
//! disposable cache beside the run state (`tool-database-comparison.db`).
//! The archive's stored dump is the truth: the cache carries a stamp (the
//! archive, and the revision, chain and length of the input's newest
//! revision it was built from), is used only while that stamp equals the
//! archive's newest revision, and is otherwise rebuilt by replaying the
//! stored chain once. A read changes it only after the writer acknowledged
//! the read's bytes, and only when the archive then holds exactly the old
//! stamp's chain grown by those bytes; any other outcome drops the input's
//! entry. Deleting the file costs one replay per database at its next read
//! and never changes what a read stores.
use super::*;
use polylogue_model::JsonExt;

/// The layout of the cache file; a file of another layout is started empty.
/// Raise it when what the file holds would compare differently, not only
/// when its tables change: when `row_hash` or the encoding of a row's key
/// changes, every stored hash or key is stale.
const LAYOUT: i64 = 1;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS dump (
  input              TEXT PRIMARY KEY,
  archive_id         TEXT NOT NULL,
  revision           INTEGER NOT NULL,
  chain              INTEGER NOT NULL,
  length             INTEGER NOT NULL,
  ends_inside_record INTEGER NOT NULL,
  header             TEXT
) STRICT;
CREATE TABLE IF NOT EXISTS dump_row (
  input       TEXT NOT NULL,
  table_name  TEXT NOT NULL,
  key         TEXT NOT NULL,
  hash        BLOB NOT NULL,
  PRIMARY KEY (input, table_name, key)
) STRICT, WITHOUT ROWID;";

/// Where an input's newest stored revision stands in one archive.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Stamp {
    archive_id: String,
    revision: i64,
    chain: i64,
    length: u64,
}

/// The comparison state of one input for one read: the newest stored dump's
/// header and row hashes, and what the read found changed or gone, which
/// [`Catalog::acknowledged`] makes the new state once the writer committed it.
pub(super) struct Catalog {
    conn: Connection,
    /// The cache file, deleted when found damaged during a read.
    path: PathBuf,
    input: String,
    /// The archive's newest revision the state was built from; `None` while
    /// the input has no stored revision.
    stamp: Option<Stamp>,
    pub schema: Option<Value>,
    /// The stored chain ends inside a record: the next appended bytes begin
    /// with a newline, so that record stays its own line.
    pub ends_inside_record: bool,
    /// Stored bytes replayed to build the state; 0 when the cache was current.
    pub replayed: u64,
    /// The header this read wrote, if it wrote one.
    pub written_schema: Option<Value>,
    /// Bytes this read appended to the chain.
    pub appended: u64,
}

/// Whether `error` says the cache file is damaged: a page or a value it
/// holds cannot be read.
fn damaged(error: &crate::StoreError) -> bool {
    matches!(
        polylogue_model::HasCause::cause(error),
        polylogue_model::Cause::StoredData
    )
}

/// Deletes the cache file. A damaged file is deleted whole rather than
/// the one input's entry, since deleting rows from a damaged page can fail
/// the same way; every input then replays once.
fn discard(path: &Path, error: &crate::StoreError) -> crate::Result<()> {
    crate::log!(
        warning,
        "tool databases: the comparison cache {} is damaged ({error}); deleting it, each database replays its stored dump at its next read",
        path.display()
    );
    for suffix in ["", "-journal", "-wal", "-shm"] {
        let mut name = path.as_os_str().to_owned();
        name.push(suffix);
        match fs::remove_file(PathBuf::from(name)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
            _ => {}
        }
    }
    Ok(())
}

/// `error` from the cache, after deleting a damaged cache file, so the
/// next read replays instead of failing on the same damage.
fn healed(path: &Path, error: crate::StoreError) -> crate::StoreError {
    if damaged(&error)
        && let Err(removal) = discard(path, &error)
    {
        return removal;
    }
    error
}

/// Opens the cache file of `archive`, with inputs.db attached read-only as
/// `inputs`. A file that is not a cache of this layout is replaced by an
/// empty one: it holds nothing a replay does not bring back.
fn open_file(archive: &Archive) -> crate::Result<Connection> {
    let path = archive.paths.tool_database_comparison();
    let open = || -> crate::Result<Connection> {
        let conn = Connection::open(&path)?;
        conn.busy_timeout(Duration::from_secs(10))?;
        let layout: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        if layout != LAYOUT {
            let empty: bool =
                conn.query_row("SELECT count(*)=0 FROM sqlite_master", [], |r| r.get(0))?;
            if !empty {
                return Err(crate::StoreError::stored_data(format!(
                    "comparison cache layout {layout}, expected {LAYOUT}"
                )));
            }
        }
        // A rollback journal, so the cache is one file besides a journal
        // that exists only during a write: deleting the file deletes it all.
        conn.pragma_update(None, "journal_mode", "DELETE")?;
        conn.pragma_update(None, "synchronous", "FULL")?;
        conn.pragma_update(None, "temp_store", "FILE")?;
        conn.pragma_update(None, "cache_size", -4096)?;
        conn.execute_batch(SCHEMA)?;
        conn.pragma_update(None, "user_version", LAYOUT)?;
        crate::source::attach(
            &conn,
            &archive.paths,
            &[crate::source::ArchiveSchema::Inputs],
        )?;
        Ok(conn)
    };
    match open() {
        Err(error) if damaged(&error) => {
            discard(&path, &error)?;
            open()
        }
        result => result,
    }
}

/// The archive's newest stored revision of `input`.
fn newest(conn: &Connection, input: &str) -> crate::Result<Option<Stamp>> {
    Ok(conn
        .query_row(
            "SELECT m.value, r.number, r.chain, r.length FROM inputs.revision r, inputs.meta m
             WHERE r.input=?1 AND m.key='archive_id' ORDER BY r.number DESC LIMIT 1",
            [input],
            |row| {
                Ok(Stamp {
                    archive_id: row.get(0)?,
                    revision: row.get(1)?,
                    chain: row.get(2)?,
                    length: row.get::<_, i64>(3)? as u64,
                })
            },
        )
        .optional()?)
}

/// The cached stamp of `input`, whether its chain ends inside a record, and
/// its header.
fn cached(conn: &Connection, input: &str) -> crate::Result<Option<(Stamp, bool, Option<Value>)>> {
    let row = conn
        .query_row(
            "SELECT archive_id, revision, chain, length, ends_inside_record, header FROM dump WHERE input=?1",
            [input],
            |row| {
                Ok((
                    Stamp {
                        archive_id: row.get(0)?,
                        revision: row.get(1)?,
                        chain: row.get(2)?,
                        length: row.get::<_, i64>(3)? as u64,
                    },
                    row.get::<_, bool>(4)?,
                    row.get::<_, Option<String>>(5)?,
                ))
            },
        )
        .optional()?;
    row.map(|(stamp, ends, header)| {
        Ok((
            stamp,
            ends,
            header
                .map(|h| serde_json::from_str(&h))
                .transpose()
                .map_err(crate::StoreError::stored_data)?,
        ))
    })
    .transpose()
}

/// The header of `input`'s newest stored dump, when the cache holds it for
/// the archive's newest revision; `None` when it does not (missing, behind
/// or for another archive). Reads no stored bytes.
/// A damaged cache is deleted and reads as missing.
pub(super) fn current_header(
    archive: &Archive,
    input: &str,
) -> crate::Result<Option<Option<Value>>> {
    let conn = open_file(archive)?;
    let Some(newest) = newest(&conn, input)? else {
        return Ok(Some(None));
    };
    match cached(&conn, input) {
        Ok(held) => Ok(held
            .filter(|(stamp, _, _)| *stamp == newest)
            .map(|(_, _, header)| header)),
        Err(error) if damaged(&error) => {
            discard(&archive.paths.tool_database_comparison(), &error)?;
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

impl Catalog {
    /// The comparison state of `input`'s newest stored dump, from the cache
    /// when its stamp is the archive's newest revision, else replayed from
    /// the stored chain into the cache first. A cache found damaged here is
    /// deleted and the state replayed into a new one.
    pub fn open(archive: &Archive, input: &str) -> crate::Result<Self> {
        match Self::open_once(archive, input) {
            Err(error) if damaged(&error) => {
                discard(&archive.paths.tool_database_comparison(), &error)?;
                Self::open_once(archive, input)
            }
            result => result,
        }
    }

    fn open_once(archive: &Archive, input: &str) -> crate::Result<Self> {
        let conn = open_file(archive)?;
        let stamp = newest(&conn, input)?;
        let mut catalog = Self {
            conn,
            path: archive.paths.tool_database_comparison(),
            input: input.to_owned(),
            stamp: stamp.clone(),
            schema: None,
            ends_inside_record: false,
            replayed: 0,
            written_schema: None,
            appended: 0,
        };
        match (stamp, cached(&catalog.conn, input)?) {
            (Some(stamp), Some((held, ends, header))) if held == stamp => {
                catalog.schema = header;
                catalog.ends_inside_record = ends;
            }
            (Some(stamp), _) => catalog.replay(archive, &stamp)?,
            (None, _) => catalog.forget()?,
        }
        catalog.conn.execute_batch(
            "CREATE TEMP TABLE seen(table_name TEXT,key TEXT,PRIMARY KEY(table_name,key)) WITHOUT ROWID;
             CREATE TEMP TABLE changed(table_name TEXT,key TEXT,hash BLOB,PRIMARY KEY(table_name,key)) WITHOUT ROWID;
             CREATE TEMP TABLE gone(table_name TEXT,key TEXT,PRIMARY KEY(table_name,key)) WITHOUT ROWID;",
        )?;
        Ok(catalog)
    }

    /// Drops the cached state of this input.
    fn forget(&self) -> crate::Result<()> {
        self.conn
            .execute("DELETE FROM dump_row WHERE input=?1", [&self.input])?;
        self.conn
            .execute("DELETE FROM dump WHERE input=?1", [&self.input])?;
        Ok(())
    }

    /// Rebuilds the cached state from the stored chain `stamp` names.
    fn replay(&mut self, archive: &Archive, stamp: &Stamp) -> crate::Result<()> {
        crate::fault::check("tool_database.replay", &self.input)?;
        let stored = archive.stored_chain(&self.input, stamp.chain, stamp.length)?;
        let blobs = std::sync::Arc::new(archive.blobs()?);
        self.conn.execute_batch("BEGIN IMMEDIATE")?;
        let result = (|| -> crate::Result<u64> {
            self.forget()?;
            let mut reader = std::io::BufReader::new(stored.reader(blobs));
            let mut line = Vec::new();
            let mut unreadable = 0;
            while std::io::BufRead::read_until(&mut reader, b'\n', &mut line)? > 0 {
                self.replayed += line.len() as u64;
                self.ends_inside_record = line.last() != Some(&b'\n');
                if !self.apply(&line)? {
                    unreadable += 1;
                }
                line.clear();
            }
            self.write_stamp(stamp)?;
            Ok(unreadable)
        })();
        match result {
            Ok(unreadable) => {
                self.conn.execute_batch("COMMIT")?;
                crate::log!(
                    info,
                    "tool databases: rebuilt the comparison state of {} from {} stored bytes{}",
                    self.input,
                    self.replayed,
                    if unreadable > 0 {
                        format!(", {unreadable} unreadable lines stating nothing")
                    } else {
                        String::new()
                    }
                );
                Ok(())
            }
            Err(error) => {
                if let Err(error) = self.conn.execute_batch("ROLLBACK") {
                    crate::log!(error, "rollback: {error}");
                }
                Err(error)
            }
        }
    }

    fn write_stamp(&self, stamp: &Stamp) -> crate::Result<()> {
        let header = self
            .schema
            .as_ref()
            .map(serde_json::to_string)
            .transpose()?;
        self.conn.execute(
            "INSERT OR REPLACE INTO dump(input,archive_id,revision,chain,length,ends_inside_record,header)
             VALUES(?1,?2,?3,?4,?5,?6,?7)",
            params![
                self.input,
                stamp.archive_id,
                stamp.revision,
                stamp.chain,
                stamp.length as i64,
                self.ends_inside_record,
                header
            ],
        )?;
        Ok(())
    }

    /// Takes one stored row-dump record: a header, a row or a row gone.
    /// A line that is not a readable record (only a record cut where a write
    /// stopped, kept as its own line) states nothing, as the parser counts
    /// it unreadable; returns whether the line was readable.
    fn apply(&mut self, line: &[u8]) -> crate::Result<bool> {
        let line = line.trim_ascii();
        if line.is_empty() {
            return Ok(true);
        }
        let Ok(value) = serde_json::from_slice::<Value>(line) else {
            return Ok(false);
        };
        if let Some(schema) = value.get("schema") {
            self.schema =
                Some(json!({"schema":schema,"table_metadata":value.get("table_metadata")}));
            return Ok(true);
        }
        let (Some(table), Some(key)) = (value.str("t"), value.get("k")) else {
            return Ok(false);
        };
        let key = key.to_string();
        if value.get("gone") == Some(&Value::Bool(true)) {
            self.conn
                .prepare_cached("DELETE FROM dump_row WHERE input=?1 AND table_name=?2 AND key=?3")?
                .execute(params![self.input, table, key])?;
        } else {
            let Some(row) = value.get("r").filter(|r| r.is_object()) else {
                return Ok(false);
            };
            self.conn
                .prepare_cached(
                    "INSERT OR REPLACE INTO dump_row(input,table_name,key,hash) VALUES(?1,?2,?3,?4)",
                )?
                .execute(params![
                    self.input,
                    table,
                    key,
                    row_hash(row).as_bytes().to_vec()
                ])?;
        }
        Ok(true)
    }

    /// Whether a row differs from the one last stated. Damage found in the
    /// cache fails this read and deletes the file, so the next read replays.
    pub fn changed(&self, table: &str, key: &Value, row: &Value) -> crate::Result<bool> {
        self.compare(table, key, row)
            .map_err(|error| healed(&self.path, error))
    }

    fn compare(&self, table: &str, key: &Value, row: &Value) -> crate::Result<bool> {
        let key = key.to_string();
        self.conn
            .prepare_cached("INSERT INTO temp.seen VALUES(?1,?2)")?
            .execute(params![table, key])?;
        let old: Option<Vec<u8>> = self
            .conn
            .prepare_cached(
                "SELECT hash FROM dump_row WHERE input=?1 AND table_name=?2 AND key=?3",
            )?
            .query_row(params![self.input, table, key], |r| r.get(0))
            .optional()?;
        let hash = row_hash(row);
        let changed = old.as_deref() != Some(hash.as_bytes());
        if changed {
            self.conn
                .prepare_cached("INSERT OR REPLACE INTO temp.changed VALUES(?1,?2,?3)")?
                .execute(params![table, key, hash.as_bytes().to_vec()])?;
        }
        Ok(changed)
    }

    pub fn gone(
        &self,
        table: &str,
        visit: &mut dyn FnMut(Value) -> Result<(), DatabaseError>,
    ) -> Result<(), DatabaseError> {
        let cache = |error: rusqlite::Error| healed(&self.path, error.into());
        let mut stmt = self.conn.prepare("SELECT key FROM dump_row k WHERE input=?1 AND table_name=?2 AND NOT EXISTS(SELECT 1 FROM temp.seen s WHERE s.table_name=k.table_name AND s.key=k.key) ORDER BY key").map_err(cache)?;
        let mut note = self
            .conn
            .prepare("INSERT OR REPLACE INTO temp.gone VALUES(?1,?2)")
            .map_err(cache)?;
        let mut rows = stmt.query(params![self.input, table]).map_err(cache)?;
        while let Some(row) = rows.next().map_err(cache)? {
            let key: String = row.get(0).map_err(cache)?;
            note.execute(params![table, key]).map_err(cache)?;
            let key = serde_json::from_str(&key)
                .map_err(|error| healed(&self.path, crate::StoreError::stored_data(error)))?;
            visit(key)?;
        }
        Ok(())
    }

    pub fn dropped(
        &self,
        tables: &[&str],
        visit: &mut dyn FnMut(&str, Value) -> Result<(), DatabaseError>,
    ) -> Result<(), DatabaseError> {
        let cache = |error: rusqlite::Error| healed(&self.path, error.into());
        let mut stmt = self
            .conn
            .prepare("SELECT DISTINCT table_name FROM dump_row WHERE input=?1 ORDER BY table_name")
            .map_err(cache)?;
        let names = stmt
            .query_map([&self.input], |r| r.get::<_, String>(0))
            .map_err(cache)?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(cache)?;
        for table in names.iter().filter(|t| !tables.contains(&t.as_str())) {
            self.gone(table, &mut |key| visit(table, key))?;
        }
        Ok(())
    }

    /// Makes what this read found the cached state, once the writer has
    /// acknowledged its bytes: only when the archive's newest revision is
    /// the chain the state was built from, grown by exactly those bytes (or
    /// the first chain of exactly those bytes), and the cache still holds
    /// the stamp the read began from. Otherwise the input's entry is
    /// dropped and its next read replays the archive. A damaged cache is
    /// deleted.
    pub fn acknowledged(self) -> crate::Result<()> {
        let path = self.path.clone();
        self.commit().map_err(|error| healed(&path, error))
    }

    fn commit(self) -> crate::Result<()> {
        self.conn.execute_batch("BEGIN IMMEDIATE")?;
        let result = (|| -> crate::Result<()> {
            let now = newest(&self.conn, &self.input)?;
            let held = cached(&self.conn, &self.input)?.map(|(stamp, _, _)| stamp);
            let follows = match (&self.stamp, &now) {
                (Some(before), Some(now)) => {
                    held.as_ref() == Some(before)
                        && now.archive_id == before.archive_id
                        && now.chain == before.chain
                        && now.length == before.length + self.appended
                }
                (None, Some(now)) => held.is_none() && now.length == self.appended,
                _ => false,
            };
            let Some(now) = now.filter(|_| follows) else {
                return self.forget();
            };
            self.conn.execute(
                "DELETE FROM dump_row WHERE input=?1 AND (table_name,key) IN (SELECT table_name,key FROM temp.gone)",
                [&self.input],
            )?;
            self.conn.execute(
                "INSERT OR REPLACE INTO dump_row(input,table_name,key,hash) SELECT ?1,table_name,key,hash FROM temp.changed",
                [&self.input],
            )?;
            let header = self
                .written_schema
                .as_ref()
                .or(self.schema.as_ref())
                .map(serde_json::to_string)
                .transpose()?;
            self.conn.execute(
                "INSERT OR REPLACE INTO dump(input,archive_id,revision,chain,length,ends_inside_record,header)
                 VALUES(?1,?2,?3,?4,?5,?6,?7)",
                params![
                    self.input,
                    now.archive_id,
                    now.revision,
                    now.chain,
                    now.length as i64,
                    self.ends_inside_record && self.appended == 0,
                    header
                ],
            )?;
            Ok(())
        })();
        match result {
            Ok(()) => Ok(self.conn.execute_batch("COMMIT")?),
            Err(error) => {
                if let Err(error) = self.conn.execute_batch("ROLLBACK") {
                    crate::log!(error, "rollback: {error}");
                }
                Err(error)
            }
        }
    }
}
