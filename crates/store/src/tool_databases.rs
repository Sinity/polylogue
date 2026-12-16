//! Tool databases read in one SQLite transaction and emitted as row-dump
//! records. The writer stores these bytes as an input like any other. A read
//! writes only the rows that differ from what the input's newest stored dump
//! last stated, kept in a disposable cache stamped with the stored revision
//! it was built from ([`catalog`]). Every completed read
//! records an observation with the database's and its log's file facts, so
//! a database left as it was when the process restarts is not read again.
use crate::row::{Row as _, Rows as _, row};
use crate::{Archive, FileFacts, InputKey, Observation};
use base64::Engine as _;
use rusqlite::types::ValueRef;
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use serde_json::{Map, Value, json};
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

mod catalog;

const BUSY_READ: Duration = Duration::from_secs(3600);
/// A batching threshold, never a record-size limit.
pub const APPEND_BYTES: usize = 8 << 20;

#[derive(Debug, thiserror::Error)]
pub enum DatabaseError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Store(#[from] crate::StoreError),
    #[error("{0}: {1}")]
    Sqlite(PathBuf, rusqlite::Error),
    #[error("database read stopped")]
    Stopped,
}

impl polylogue_model::HasCause for DatabaseError {
    fn cause(&self) -> polylogue_model::Cause {
        match self {
            Self::Io(error) => crate::StoreError::io_cause(error),
            Self::Store(error) => error.cause(),
            Self::Sqlite(_, error) => crate::sqlite_cause(error),
            Self::Stopped => polylogue_model::Cause::Stopping,
        }
    }

    fn code(&self) -> polylogue_model::Code {
        use polylogue_model::Code;
        match self {
            Self::Io(_) => Code::Io,
            Self::Store(error) => error.code(),
            Self::Sqlite(..) => match self.cause() {
                polylogue_model::Cause::Transient => Code::Busy,
                _ => Code::Store,
            },
            Self::Stopped => Code::ShuttingDown,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DbFacts {
    db: Option<FileFacts>,
    wal: Option<FileFacts>,
}
impl DbFacts {
    /// The same database: both files unchanged, and the log present in both
    /// or in neither.
    fn unchanged_as(&self, other: &Self) -> bool {
        let same = |a: &Option<FileFacts>, b: &Option<FileFacts>| match (a, b) {
            (Some(a), Some(b)) => a.unchanged_as(b),
            (None, None) => true,
            _ => false,
        };
        same(&self.db, &other.db) && same(&self.wal, &other.wal)
    }
    fn of(db: &Path) -> Self {
        let facts = |p: &Path| fs::metadata(p).ok().map(|m| FileFacts::of(&m));
        let mut wal = db.as_os_str().to_owned();
        wal.push("-wal");
        Self {
            db: facts(db),
            wal: facts(Path::new(&wal)),
        }
    }
}
#[derive(Default)]
struct DbState {
    last_seen: Option<DbFacts>,
    read: Option<DbFacts>,
    read_at: Option<Instant>,
}
#[derive(Default)]
pub struct DatabaseReader {
    dbs: HashMap<PathBuf, DbState>,
    /// Each read's comparison state, until the writer acknowledges its bytes.
    unacknowledged: HashMap<PathBuf, catalog::Catalog>,
    stop: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ReadReport {
    /// Created only inside the consistent provider read. It records where the
    /// bytes came from, never a resumable database revision or data_version.
    pub snapshot: Option<crate::source_read::DatabaseSnapshotToken>,
    /// Rows written as changed since the last read.
    pub changed: u64,
    pub gone: u64,
    pub visited: u64,
    /// Stored bytes replayed to rebuild the comparison state; 0 when its
    /// cache held the newest stored revision.
    pub replayed: u64,
}
impl DatabaseReader {
    pub fn forget(&mut self, path: &Path) {
        self.dbs.remove(path);
        self.unacknowledged.remove(path);
    }
    /// The writer committed the bytes of the last read of `db`: what that
    /// read found becomes the cached comparison state.
    pub fn acknowledged(&mut self, db: &Path) -> Result<(), DatabaseError> {
        match self.unacknowledged.remove(db) {
            Some(catalog) => Ok(catalog.acknowledged()?),
            None => Ok(()),
        }
    }
    pub fn stop_when(&mut self, stop: std::sync::Arc<std::sync::atomic::AtomicBool>) {
        self.stop = Some(stop);
    }
    /// Whether `db` (or its write-ahead log) has not been captured at its
    /// current file facts: true for an unread, changed, settling, or
    /// forgotten database, and false once captured at the current facts.
    pub fn needs_check(&self, db: &Path) -> bool {
        let facts = DbFacts::of(db);
        if facts.db.is_none() {
            return false;
        }
        self.dbs
            .get(db)
            .and_then(|st| st.read)
            .is_none_or(|read| !read.unchanged_as(&facts))
    }
    /// File facts decide whether any source or archive read is needed.
    pub fn observe(&mut self, db: &Path) -> Option<DatabaseRead> {
        let facts = DbFacts::of(db);
        let st = self.dbs.entry(db.to_owned()).or_default();
        if facts.db.is_none() {
            *st = DbState::default();
            return None;
        }
        let quiet = st.last_seen == Some(facts);
        st.last_seen = Some(facts);
        let read = st.read.is_some_and(|read| read.unchanged_as(&facts));
        let due = st.read.is_none()
            || (!read && (quiet || st.read_at.is_some_and(|at| at.elapsed() >= BUSY_READ)));
        due.then_some(DatabaseRead { facts })
    }

    /// Takes, for a database this reader has not read, the facts of the
    /// last read whose observation the archive holds for this input at this
    /// machine and path. An unchanged database is then not read again
    /// after a restart; anything else leaves it to be read.
    pub fn recall(
        &mut self,
        db: &Path,
        archive: &Archive,
        input: &InputKey,
        observation: &Observation,
    ) -> Result<(), DatabaseError> {
        if self
            .stop
            .as_deref()
            .is_some_and(|stop| stop.load(std::sync::atomic::Ordering::Relaxed))
        {
            return Err(DatabaseError::Stopped);
        }
        if self.dbs.get(db).is_some_and(|st| st.read.is_some()) || DbFacts::of(db).db.is_none() {
            return Ok(());
        }
        let Some(facts) = recorded(archive, input, observation)? else {
            return Ok(());
        };
        // A header this build states differently is written by a full read.
        // Without a current comparison cache the header is compared at the
        // next read: a start never replays stored dumps.
        if let Some(header) = catalog::current_header(archive, &input.id)? {
            let (_source, tables) = open_read(db, &input.format, self.stop.as_deref())?;
            if header.as_ref() != Some(&signature(&tables)) {
                return Ok(());
            }
        }
        let st = self.dbs.entry(db.to_owned()).or_default();
        st.read = Some(facts);
        st.read_at = Some(Instant::now());
        // A database changed since that read is read at once, as by a
        // reader that never read it, not after it goes quiet.
        st.last_seen = Some(DbFacts::of(db));
        Ok(())
    }

    /// Queue complete groups while earlier groups commit. The caller
    /// waits for acknowledgment before reading the same input again. Each
    /// group is sent with the observation it records: `observation` with
    /// the file facts this read was decided on. A read that finds no changed
    /// row sends one empty group, so its observation is recorded too.
    pub fn read(
        &mut self,
        db: &Path,
        archive: &Archive,
        input: &InputKey,
        observation: &Observation,
        due: DatabaseRead,
        mut send: impl FnMut(Vec<u8>, &Observation) -> Result<(), DatabaseError>,
    ) -> Result<ReadReport, DatabaseError> {
        let observation = Observation {
            facts: due.facts.db,
            database: Some(crate::DatabaseLog { wal: due.facts.wal }),
            ..observation.clone()
        };
        let mut sent = false;
        let (done, catalog) = read_rows(
            db,
            (archive, input),
            json!({"machine": observation.machine, "path": observation.path}),
            Some(observation.seen_at_ms),
            self.stop.as_deref(),
            &mut |bytes| {
                sent = true;
                send(bytes, &observation)
            },
        )?;
        if !sent {
            send(Vec::new(), &observation)?;
        }
        self.unacknowledged.insert(db.to_owned(), catalog);
        let st = self.dbs.entry(db.to_owned()).or_default();
        st.read = Some(due.facts);
        st.read_at = Some(Instant::now());
        Ok(done)
    }
}

pub struct DatabaseRead {
    facts: DbFacts,
}

/// File facts as an observation's details record them.
pub(crate) fn facts_json(facts: FileFacts) -> Value {
    json!({
        "device": facts.device,
        "inode": facts.inode,
        "size": facts.size,
        "mtime_ns": i64::try_from(facts.mtime_ns).ok(),
        "ctime_ns": i64::try_from(facts.ctime_ns).ok(),
    })
}

fn facts_of(value: &Value) -> Option<FileFacts> {
    Some(FileFacts {
        device: value.get("device")?.as_u64()?,
        inode: value.get("inode")?.as_u64()?,
        size: value.get("size")?.as_u64()?,
        mtime_ns: value.get("mtime_ns")?.as_i64()?.into(),
        ctime_ns: value.get("ctime_ns")?.as_i64()?.into(),
    })
}

row! {
    struct DatabaseObservation {
        device: Option<i64>,
        inode: Option<i64>,
        size: Option<i64>,
        mtime_ns: Option<i64>,
        ctime_ns: Option<i64>,
        details_json: Option<String>,
    }
    statements {
        const LATEST = "SELECT file_device AS device, file_inode AS inode, file_length AS size,
                 file_mtime_ns AS mtime_ns, file_ctime_ns AS ctime_ns, details_json
             FROM inputs.observation
             WHERE input=?1 AND machine=?2 AND path_bytes=?3
             ORDER BY commit_number DESC, id DESC LIMIT 1";
    }
}

row! {
    struct TableDefinition {
        name: String,
        sql: Option<String>,
    }
    statements {
        const ALL = "SELECT name, sql FROM sqlite_master
         WHERE type = 'table' AND name NOT GLOB 'sqlite_*' ORDER BY name";
    }
}

row! {
    struct TableColumn {
        cid: i64,
        name: String,
        declared_type: String,
        not_null: bool,
        primary_key: i64,
        hidden: i64,
    }
    statements {
        const OF_TABLE = "SELECT cid, name, type AS declared_type, \"notnull\" AS not_null, pk AS primary_key, hidden
            FROM temp.pragma_table_xinfo(?1) ORDER BY cid";
    }
}

row! {
    struct TableRowId {
        wr: bool,
    }
    statements {
        const OF_TABLE = "SELECT wr FROM pragma_table_list WHERE schema='main' AND name=?1";
    }
}

/// The database and log facts of the last completed read of `input` at this
/// observation's machine and path: the newest such observation the
/// archive holds, committed with that read's rows.
fn recorded(
    archive: &Archive,
    input: &InputKey,
    observation: &Observation,
) -> crate::Result<Option<DbFacts>> {
    // Only inputs.db holds observations; no index is read.
    let conn = Connection::open_in_memory()?;
    crate::source::attach(
        &conn,
        &archive.paths,
        &[crate::source::ArchiveSchema::Inputs],
    )?;
    let Some(DatabaseObservation {
        device: Some(device),
        inode: Some(inode),
        size: Some(size),
        mtime_ns: Some(mtime),
        ctime_ns: Some(ctime),
        details_json: Some(details),
    }) = conn.maybe(
        &DatabaseObservation::LATEST,
        params![input.id, observation.machine, observation.path_bytes],
    )?
    else {
        return Ok(None);
    };
    let db = FileFacts {
        device: device as u64,
        inode: inode as u64,
        size: size as u64,
        mtime_ns: mtime.into(),
        ctime_ns: ctime.into(),
    };
    let details: Value = serde_json::from_str(&details)?;
    let Some(wal) = details.get("database_wal") else {
        return Ok(None);
    };
    let wal = match wal {
        Value::Null => None,
        wal => match facts_of(wal) {
            Some(facts) => Some(facts),
            None => return Ok(None),
        },
    };
    Ok(Some(DbFacts { db: Some(db), wal }))
}

fn row_hash(row: &Value) -> blake3::Hash {
    // SQLite values are scalars or one-key blob objects. Column order is
    // schema metadata, not a change to the row's named values.
    let fields: std::collections::BTreeMap<_, _> =
        row.as_object().expect("row object").iter().collect();
    blake3::hash(&serde_json::to_vec(&fields).expect("JSON row values serialize"))
}

fn value(v: ValueRef<'_>) -> Value {
    match v {
        ValueRef::Null => Value::Null,
        ValueRef::Integer(i) => i.into(),
        ValueRef::Real(f) => serde_json::Number::from_f64(f)
            .map(Value::Number)
            .unwrap_or_else(|| json!({"real_bits": format!("{:016x}", f.to_bits())})),
        ValueRef::Text(t) => match std::str::from_utf8(t) {
            Ok(text) => text.into(),
            Err(_) => json!({"text_base64": base64::engine::general_purpose::STANDARD.encode(t)}),
        },
        ValueRef::Blob(b) => {
            json!({ "base64": base64::engine::general_purpose::STANDARD.encode(b) })
        }
    }
}

struct Table {
    name: String,
    sql: String,
    columns: Vec<String>,
    metadata: Value,
    /// Primary-key column positions; empty when the rowid is the key.
    key: Vec<usize>,
    rowid: Option<String>,
    membership: Option<&'static str>,
}

fn tables(conn: &Connection) -> rusqlite::Result<Vec<Table>> {
    let mut out = Vec::new();
    let mut statement = conn.prepare(TableDefinition::ALL.sql())?;
    let names = statement
        .query_map([], TableDefinition::from_row)?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let mut info = conn.prepare(TableColumn::OF_TABLE.sql())?;
    let mut rowid = conn.prepare(TableRowId::OF_TABLE.sql())?;
    for TableDefinition { name, sql } in names {
        let metadata_columns: Vec<Value> = info
            .query_map([&name], TableColumn::from_row)?
            .map(|row| {
                let row = row?;
                Ok(
                    json!({"cid":row.cid,"name":row.name,"declared_type":row.declared_type,
                    "not_null":row.not_null,"primary_key":row.primary_key,"hidden":row.hidden}),
                )
            })
            .collect::<rusqlite::Result<_>>()?;
        let cols: Vec<(String, i64)> = metadata_columns
            .iter()
            .filter(|column| column["hidden"] != 1)
            .map(|column| {
                (
                    column["name"].as_str().expect("column name").to_owned(),
                    column["primary_key"].as_i64().expect("primary key ordinal"),
                )
            })
            .collect();
        let mut key: Vec<(i64, usize)> = cols
            .iter()
            .enumerate()
            .filter(|(_, (_, pk))| *pk > 0)
            .map(|(i, (_, pk))| (*pk, i))
            .collect();
        key.sort_unstable();
        let without_rowid = rowid.query_row([&name], TableRowId::from_row)?.wr;
        let rowid = (!without_rowid)
            .then(|| {
                ["rowid", "_rowid_", "oid"]
                    .into_iter()
                    .find(|name| !cols.iter().any(|c| c.0.eq_ignore_ascii_case(name)))
                    .map(str::to_owned)
            })
            .flatten();
        out.push(Table {
            name,
            sql: sql.unwrap_or_default(),
            metadata: json!({"columns":metadata_columns,"without_rowid":without_rowid}),
            columns: cols.into_iter().map(|(c, _)| c).collect(),
            key: key.into_iter().map(|(_, i)| i).collect(),
            rowid,
            membership: None,
        });
    }
    Ok(out)
}

/// The tables' SQL and SQLite metadata, as a row-dump header states them. A
/// change to either writes a new header.
fn signature(tables: &[Table]) -> Value {
    let schema: Map<String, Value> = tables
        .iter()
        .map(|t| (t.name.clone(), t.sql.clone().into()))
        .collect();
    let table_metadata: Map<String, Value> = tables
        .iter()
        .map(|table| (table.name.clone(), table.metadata.clone()))
        .collect();
    json!({"schema":schema,"table_metadata":table_metadata})
}

/// How long a read waits for a tool that holds its database's lock.
const BUSY_WAIT: Duration = Duration::from_secs(10);
/// One wait for the lock inside SQLite, between checks of the stop request.
const BUSY_STEP: Duration = Duration::from_millis(50);

/// Opens a tool database read-only in one read transaction, with its tables.
/// While the tool holds the database's lock the read waits up to
/// [`BUSY_WAIT`], and a stop request ends that wait.
fn open_read(
    db: &Path,
    format: &str,
    stop: Option<&std::sync::atomic::AtomicBool>,
) -> Result<(Connection, Vec<Table>), DatabaseError> {
    let sql_err = |e| DatabaseError::Sqlite(db.to_owned(), e);
    let source = Connection::open_with_flags(
        db,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .map_err(sql_err)?;
    source.busy_timeout(BUSY_STEP).map_err(sql_err)?;
    source.execute_batch("BEGIN").map_err(sql_err)?;
    let started = Instant::now();
    // The first read takes the read lock; the transaction keeps it, so
    // later reads of this snapshot do not wait for the tool again.
    let mut tables = loop {
        match tables(&source) {
            Err(rusqlite::Error::SqliteFailure(error, _))
                if error.code == rusqlite::ErrorCode::DatabaseBusy
                    && started.elapsed() < BUSY_WAIT =>
            {
                if stop.is_some_and(|stop| stop.load(std::sync::atomic::Ordering::Relaxed)) {
                    return Err(DatabaseError::Stopped);
                }
            }
            tables => break tables.map_err(sql_err)?,
        }
    };
    use polylogue_sources::origin::{self, Capture, DatabaseRows};
    if let Some(origin) = origin::by_name(format)
        && let Capture::RowDump { rows, .. } = origin.capture
        && let DatabaseRows::Membership {
            tables: names,
            column,
        } = rows(db)
    {
        tables.retain(|table| names.contains(&table.name.as_str()));
        for table in &mut tables {
            if !table.columns.iter().any(|c| c == column) {
                return Err(sql_err(rusqlite::Error::InvalidColumnName(format!(
                    "{}.{column}",
                    table.name
                ))));
            }
            table.metadata = json!({"membership":column});
            table.columns = vec![column.to_owned()];
            table.key = vec![0];
            table.rowid = None;
            table.membership = Some(column);
        }
    }
    Ok((source, tables))
}

/// Appends one row-dump record as a JSON line.
fn push_record(bytes: &mut Vec<u8>, record: &Value) -> Result<(), DatabaseError> {
    serde_json::to_writer(&mut *bytes, record).map_err(std::io::Error::from)?;
    bytes.push(b'\n');
    Ok(())
}

fn read_rows(
    db: &Path,
    (archive, input): (&Archive, &InputKey),
    source_identity: Value,
    at_ms: Option<i64>,
    stop: Option<&std::sync::atomic::AtomicBool>,
    send: &mut dyn FnMut(Vec<u8>) -> Result<(), DatabaseError>,
) -> Result<(ReadReport, catalog::Catalog), DatabaseError> {
    let stopped = || {
        if stop.is_some_and(|stop| stop.load(std::sync::atomic::Ordering::Relaxed)) {
            Err(DatabaseError::Stopped)
        } else {
            Ok(())
        }
    };
    stopped()?;
    let _busy: crate::timing::TimedStageTimer =
        crate::timing::start_stage(crate::timing::TimedStage::Database);
    let sql_err = |e| DatabaseError::Sqlite(db.to_owned(), e);
    let (source, tables) = open_read(db, &input.format, stop)?;
    let input = input.id.as_str();
    let mut catalog = catalog::Catalog::open(archive, input)?;
    let mut appended = 0_u64;
    let send = &mut |bytes: Vec<u8>| {
        appended += bytes.len() as u64;
        send(bytes)
    };
    let signature = signature(&tables);
    let (schema, table_metadata) = (&signature["schema"], &signature["table_metadata"]);
    let changed_schema = catalog.schema.as_ref() != Some(&signature);
    // A stored chain that ends inside a record (a write cut short) is
    // closed first, so that record stays its own unreadable line and the
    // next record is never joined to it.
    let mut bytes = if catalog.ends_inside_record {
        vec![b'\n']
    } else {
        Vec::new()
    };
    if changed_schema {
        push_record(
            &mut bytes,
            &json!({"db":db.file_name().map(|n| n.to_string_lossy()), "at_ms":at_ms, "schema":schema, "table_metadata":table_metadata, "source":source_identity}),
        )?;
    }
    let mut done = ReadReport {
        snapshot: Some(crate::source_read::DatabaseSnapshotToken {
            nonce: uuid::Uuid::now_v7().to_string(),
        }),
        replayed: catalog.replayed,
        ..Default::default()
    };
    for table in &tables {
        let quoted = table.name.replace('"', "\"\"");
        let select = if let Some(column) = table.membership {
            let column = column.replace('"', "\"\"");
            format!(r#"SELECT DISTINCT NULL, "{column}" FROM "{quoted}" ORDER BY 2"#)
        } else if let Some(rowid) = &table.rowid {
            format!(r#"SELECT {rowid}, * FROM "{quoted}""#)
        } else {
            format!(r#"SELECT NULL, * FROM "{quoted}""#)
        };
        let mut statement = source.prepare(&select).map_err(sql_err)?;
        let mut rows = statement.query([]).map_err(sql_err)?;
        let mut position = 0_u64;
        while let Some(row) = rows.next().map_err(sql_err)? {
            position += 1;
            stopped()?;
            done.visited += 1;
            let mut values = Map::new();
            for (i, column) in table.columns.iter().enumerate() {
                values.insert(column.clone(), value(row.get_ref(i + 1).map_err(sql_err)?));
            }
            // Non-null primary keys keep their declared identities. A NULL
            // key is not unique in SQLite, so that row names its rowid.
            let key = if !table.key.is_empty()
                && table
                    .key
                    .iter()
                    .all(|&i| !values[&table.columns[i]].is_null())
            {
                Value::Array(
                    table
                        .key
                        .iter()
                        .map(|&i| values[&table.columns[i]].clone())
                        .collect(),
                )
            } else if table.rowid.is_some() {
                let rowid = value(row.get_ref(0).map_err(sql_err)?);
                if table.key.is_empty() {
                    json!([rowid])
                } else {
                    json!({"rowid":rowid})
                }
            } else {
                json!({"position":position})
            };
            let encoded = Value::Object(values);
            if catalog.changed(&table.name, &key, &encoded)? {
                push_record(
                    &mut bytes,
                    &json!({"t":table.name,"k":key,"r":encoded,"at_ms":at_ms,"encoding":"sqlite"}),
                )?;
                done.changed += 1;
                crate::fault::check("database.after_row", &table.name)?;
            }
            if bytes.len() >= APPEND_BYTES {
                send(std::mem::take(&mut bytes))?;
            }
        }
        catalog.gone(&table.name, &mut |key| {
            stopped()?;
            push_record(
                &mut bytes,
                &json!({"t":table.name,"k":key,"gone":true,"at_ms":at_ms}),
            )?;
            done.gone += 1;
            crate::fault::check("database.after_gone", &table.name)?;
            if bytes.len() >= APPEND_BYTES {
                send(std::mem::take(&mut bytes))?;
            }
            Ok(())
        })?;
    }
    catalog.dropped(
        &tables.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(),
        &mut |table, key| {
            stopped()?;
            push_record(
                &mut bytes,
                &json!({"t":table,"k":key,"gone":true,"at_ms":at_ms}),
            )?;
            done.gone += 1;
            if bytes.len() >= APPEND_BYTES {
                send(std::mem::take(&mut bytes))?;
            }
            Ok(())
        },
    )?;
    stopped()?;
    if !bytes.is_empty() {
        send(bytes)?;
    }
    catalog.written_schema = changed_schema.then_some(signature);
    catalog.appended = appended;
    Ok((done, catalog))
}

#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<DatabaseObservation>();
    check.row::<TableDefinition>();
    check.row::<TableColumn>();
    check.row::<TableRowId>();
}

#[cfg(test)]
mod tests;
