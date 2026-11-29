//! A rebuild's sessions assembled on several threads (docs/architecture.md,
//! one path). The stream's reader groups whole sessions into batches; each
//! assembler composes a batch with the composition an incremental update
//! uses, into an index of its own held in memory. It computes the
//! sessions' summaries there and hands the batch's rows
//! back with keys that count from one. The rebuild only appends them, in
//! stream order, adding to each key the keys its table already gave, and
//! the assembler's index is rolled back for the next batch.
use super::Piece;
use crate::change_summary::ChangeSummary;
use crate::writer::shown::{Composer, Context};
use crate::{Result, StoreError};
use rusqlite::types::{ToSqlOutput, Value};
use rusqlite::{Connection, Transaction};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};

/// The newest parsed chain of input `i`, as an SQL expression: the chain
/// that decides which content-named messages its input holds
/// (`held_message_parse`).
const NEWEST_READ_CHAIN: &str = "(SELECT max(p.chain) FROM parse_state p
    WHERE p.input_pk=i.pk AND p.state='parsed')";

/// Messages a batch gathers before it is handed to a composer, at session
/// ends.
pub(super) const BATCH_MESSAGES: usize = 1_000;

/// The composer consumes due marks. The build's own triggers fill
/// `session_cwd_member` from the completed session rows.
const NOT_APPENDED: &[&str] = &["summary_due", "session_cwd_member"];

/// Whole sessions of the stream, in stream order, numbered from zero.
#[derive(Default)]
pub(super) struct Batch {
    pub seq: u64,
    pub pieces: Vec<Piece>,
    /// What the pieces were decoded from (see `ReadAhead`).
    pub bytes: usize,
    pub messages: usize,
}

/// A batch composed: each table's rows, keyed from one, the events left
/// for the index to compose, and the sessions composed.
pub(super) struct Composed {
    pub seq: u64,
    pub bytes: usize,
    pub rows: Vec<(usize, Vec<Vec<Value>>)>,
    pub late: Vec<(Option<String>, String)>,
    pub sessions: u64,
    pub last_session: String,
}

/// What every composer starts from: the build file's inputs (each one's
/// key and newest chain read to its end or waiting), names, links and the
/// write counter the batches are composed under.
pub(super) struct Shared {
    pub inputs: HashMap<String, (i64, Option<i64>)>,
    pub aliases: Arc<crate::writer::identity::Aliases>,
    pub shared_events: Arc<HashSet<String>>,
    /// The build file whose immutable rows the composers read.
    pub build: std::path::PathBuf,
    pub counter: i64,
    measurements: Arc<crate::archive::build_progress::RebuildMeasurements>,
    /// The build's links and repository lookups, loaded before composition.
    records: Vec<(String, Vec<Vec<Value>>)>,
}

impl Shared {
    /// What the composers of the build file `index` start from.
    pub(super) fn read(
        index: &Connection,
        aliases: Arc<crate::writer::identity::Aliases>,
        shared_events: Arc<HashSet<String>>,
        counter: i64,
        measurements: Arc<crate::archive::build_progress::RebuildMeasurements>,
    ) -> Result<Self> {
        let build = index
            .path()
            .filter(|path| !path.is_empty())
            .map(std::path::PathBuf::from)
            .ok_or_else(|| StoreError::Invalid("a build file has no path".into()))?;
        let inputs = index
            .prepare(&format!(
                "SELECT i.id,i.pk,{} FROM input_ref i",
                NEWEST_READ_CHAIN
            ))?
            .query_map([], |r| Ok((r.get(0)?, (r.get(1)?, r.get(2)?))))?
            .collect::<rusqlite::Result<_>>()?;
        let mut records = Vec::new();
        for table in [
            "link_statement",
            "session_link",
            "shared_prefix",
            "repo_lookup",
        ] {
            let mut statement = index.prepare(&format!("SELECT * FROM {table}"))?;
            let columns = statement.column_count();
            let rows = statement
                .query_map([], |r| {
                    (0..columns)
                        .map(|n| r.get::<_, Value>(n))
                        .collect::<rusqlite::Result<Vec<_>>>()
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            records.push((table.to_owned(), rows));
        }
        Ok(Self {
            inputs,
            aliases,
            shared_events,
            build,
            counter,
            measurements,
            records,
        })
    }

    fn input(&self, id: &str) -> Result<(i64, Option<i64>)> {
        self.inputs
            .get(id)
            .copied()
            .ok_or_else(|| StoreError::Invalid("a reading names an input the build lacks".into()))
    }
}

/// How a column's value is carried from a composer's index into the build
/// file.
#[derive(Clone, Copy)]
enum Key {
    /// As it is.
    Kept,
    /// The table's own row key.
    Own,
    /// A key of the table at this place in [`Tables`].
    Of(usize),
    /// A fold checkpoint contains references to messages and calls.
    Resume { message: usize, call: usize },
}

/// One table the composers' rows are taken from.
pub(super) struct Table {
    name: String,
    keys: Vec<Key>,
    /// Whether its row key is `pk`.
    keyed: bool,
    select: String,
    insert: String,
}

/// The tables composition writes, with how their keys are carried: those
/// holding a session's rows (with a session, message, event or block key),
/// the session table first.
pub(super) struct Tables(Vec<Table>);

impl Tables {
    pub(super) fn of(conn: &Connection) -> Result<Self> {
        let mut names: Vec<String> = conn
            .prepare(
                "SELECT name FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%'
                 AND sql NOT LIKE 'CREATE VIRTUAL TABLE%' ORDER BY name<>'session',name",
            )?
            .query_map([], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        names.retain(|name| !NOT_APPENDED.contains(&name.as_str()));
        let columns = |name: &str| -> Result<Vec<String>> {
            Ok(conn
                .prepare(&format!(
                    "SELECT name FROM pragma_table_info('{name}') ORDER BY cid"
                ))?
                .query_map([], |r| r.get(0))?
                .collect::<rusqlite::Result<_>>()?)
        };
        let mut found: Vec<(String, Vec<String>)> = Vec::new();
        for name in names {
            let columns = columns(&name)?;
            let holds_session = name == "session"
                || columns
                    .iter()
                    .any(|c| c == "session_pk" || c == "message_pk");
            if holds_session {
                found.push((name, columns));
            }
        }
        let place = |table: &str| found.iter().position(|(name, _)| name == table);
        let mut tables = Vec::new();
        for (name, columns) in &found {
            let keys = columns
                .iter()
                .map(|column| {
                    let of = match column.as_str() {
                        "pk" => return Ok(Key::Own),
                        "state" if name == "summary_resume" => {
                            return match (place("message"), place("tool_call")) {
                                (Some(message), Some(call)) => Ok(Key::Resume { message, call }),
                                _ => Err(StoreError::internal(
                                    "a fold checkpoint names a table no composer fills",
                                )),
                            };
                        }
                        "session_pk" => "session",
                        "message_pk" => "message",
                        "event_pk" => "event",
                        "call_block_pk" | "evidence_block_pk" | "result_block_pk" => "block",
                        _ if column.ends_with("_pk") && column != "input_pk" => {
                            return Err(StoreError::internal(format!(
                                "composition writes {name}.{column}, whose keys no composer carries"
                            )));
                        }
                        _ => return Ok(Key::Kept),
                    };
                    place(of).map(Key::Of).ok_or_else(|| {
                        StoreError::internal(format!(
                            "{name}.{column} names a table no composer fills"
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let quoted = columns
                .iter()
                .map(|c| format!("\"{c}\""))
                .collect::<Vec<_>>()
                .join(",");
            let marks = (1..=columns.len())
                .map(|n| format!("?{n}"))
                .collect::<Vec<_>>()
                .join(",");
            let keyed = columns.iter().any(|c| c == "pk");
            tables.push(Table {
                name: name.clone(),
                keys,
                keyed,
                select: format!("SELECT {quoted} FROM main.\"{name}\""),
                insert: format!("INSERT INTO main.\"{name}\"({quoted}) VALUES ({marks})"),
            });
        }
        Ok(Self(tables))
    }
}

/// One composer thread's index, held in memory, and its connection to the
/// build file, from which it copies the content groups a batch's readings
/// lie in before composing it (each read a statement of its own, so the
/// writer's commits wait for no composer's batch).
struct Composing {
    conn: Connection,
    build: Connection,
    shared: Arc<Shared>,
    tables: Arc<Tables>,
}

impl Composing {
    fn open(
        shared: Arc<Shared>,
        tables: Arc<Tables>,
        stop: &crate::cancellation::Cancellation,
    ) -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        let cancelled = stop.clone();
        crate::cancellation::interrupt_on(&conn, move || cancelled.check())?;
        crate::schema::ensure_build_index(&conn)?;
        conn.pragma_update(None, "foreign_keys", false)?;
        crate::meta_set(&conn, "write_counter", shared.counter.to_string())?;
        for (table, rows) in &shared.records {
            let Some(first) = rows.first() else {
                continue;
            };
            let marks = (1..=first.len())
                .map(|n| format!("?{n}"))
                .collect::<Vec<_>>()
                .join(",");
            let mut insert = conn.prepare(&format!("INSERT INTO {table} VALUES ({marks})"))?;
            for row in rows {
                insert.execute(rusqlite::params_from_iter(row))?;
            }
        }
        // Read-write only so SQLite may recover the build file's journal,
        // as the build's other readers may; it writes nothing.
        let build = Connection::open_with_flags(
            &shared.build,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_WRITE | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        build.pragma_update(None, "query_only", true)?;
        build.busy_timeout(std::time::Duration::from_secs(3600))?;
        let cancelled = stop.clone();
        crate::cancellation::interrupt_on(&build, move || cancelled.check())?;
        Ok(Self {
            conn,
            build,
            shared,
            tables,
        })
    }

    /// Copies the selected immutable rows into the batch. Each query holds
    /// a read lock on the file only while transferring its rows.
    fn copy_rows(
        &self,
        tx: &Transaction<'_>,
        table: &str,
        select: &str,
        keys: &impl serde::Serialize,
        stop: &crate::cancellation::Cancellation,
    ) -> Result<()> {
        let mut read = self.build.prepare_cached(select)?;
        let width = read.column_count();
        let marks = vec!["?"; width].join(",");
        let mut write = tx.prepare_cached(&format!("INSERT INTO {table} VALUES ({marks})"))?;
        let mut rows = read.query([serde_json::to_string(keys)?])?;
        while let Some(row) = rows.next()? {
            stop.check()?;
            let values = (0..width)
                .map(|n| row.get_ref(n).map(ToSqlOutput::Borrowed))
                .collect::<rusqlite::Result<Vec<_>>>()?;
            write.execute(rusqlite::params_from_iter(values))?;
        }
        Ok(())
    }

    /// Composes `batch` in one transaction it then rolls back, and takes
    /// its rows.
    fn compose(
        &mut self,
        batch: Batch,
        stop: &crate::cancellation::Cancellation,
    ) -> Result<Composed> {
        let shared = Arc::clone(&self.shared);
        let tx = Transaction::new_unchecked(&self.conn, rusqlite::TransactionBehavior::Immediate)?;
        // Composition needs the message and event bodies. The summary pass
        // then reads their provenance, session facts, and the shown text.
        let mut groups = BTreeSet::new();
        let mut inputs = BTreeSet::new();
        let mut names = Vec::new();
        for piece in &batch.pieces {
            stop.check()?;
            match piece {
                Piece::Facts { input, .. } => {
                    inputs.insert(shared.input(input)?.0);
                }
                Piece::Message { readings, .. } => {
                    for r in readings {
                        groups.insert(r.stored.group);
                        inputs.insert(shared.input(&r.input)?.0);
                    }
                }
                Piece::Event(event) => {
                    groups.insert(event.piece.group);
                    inputs.insert(shared.input(&event.input)?.0);
                }
                Piece::End(session) => names.push(session),
                _ => {}
            }
        }
        self.copy_rows(
            &tx,
            "content_group",
            "SELECT g.* FROM json_each(?1) k CROSS JOIN content_group g ON g.id=k.value",
            &groups,
            stop,
        )?;
        self.copy_rows(
            &tx,
            "input_ref",
            "SELECT i.* FROM json_each(?1) k CROSS JOIN input_ref i ON i.pk=k.value",
            &inputs,
            stop,
        )?;
        self.copy_rows(
            &tx,
            "session_parse",
            "SELECT p.* FROM json_each(?1) k CROSS JOIN session_parse p ON p.session_id=k.value",
            &names,
            stop,
        )?;
        self.copy_rows(
            &tx,
            "message_parse",
            "SELECT p.* FROM json_each(?1) k CROSS JOIN message_parse p ON p.session_id=k.value",
            &names,
            stop,
        )?;
        let changes = ChangeSummary::start(&tx)?;
        let context = Context {
            tx: &tx,
            counter: shared.counter,
            changes: &changes,
        };
        let mut composer = Composer::new(
            &context,
            Arc::clone(&shared.aliases),
            Arc::clone(&shared.shared_events),
        )?;
        let mut kinds = HashMap::new();
        let mut sessions = 0;
        let mut last_session = String::new();
        for piece in batch.pieces {
            stop.check()?;
            match piece {
                Piece::Begin => {
                    composer.begin();
                    kinds.clear();
                }
                Piece::Facts { input, chain, kind } => {
                    composer.facts();
                    kinds.insert((shared.input(&input)?.0, chain), kind);
                }
                Piece::Message { id, mut readings } => {
                    for reading in &mut readings {
                        let (pk, finished) = shared.input(&reading.input)?;
                        reading.input_pk = pk;
                        if let Some(given) = &mut reading.given {
                            given.kind = kinds.get(&(pk, reading.chain)).copied().flatten();
                            given.superseded =
                                finished.is_some_and(|newest| newest > reading.chain);
                        }
                    }
                    composer.message(&id, readings)?;
                }
                Piece::Event(mut event) => {
                    event.input_pk = shared.input(&event.input)?.0;
                    composer.event(event);
                }
                Piece::Outcome(mut outcome) => {
                    outcome.input_pk = shared.input(&outcome.input)?.0;
                    composer.outcome(outcome);
                }
                Piece::End(session) => {
                    composer.end(&session)?;
                    last_session = session;
                    sessions += 1;
                }
            }
        }
        let (_, late) = composer.finish();
        crate::writer::rows::finish_summaries(&tx, &changes, shared.counter)?;
        let texts = tx
            .prepare_cached(
                "SELECT DISTINCT text_id FROM block WHERE text_id IS NOT NULL ORDER BY text_id",
            )?
            .query_map([], |row| row.get::<_, i64>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        self.copy_rows(
            &tx,
            "text",
            "SELECT t.* FROM json_each(?1) k CROSS JOIN text t ON t.id=k.value",
            &texts,
            stop,
        )?;
        let text_groups = tx
            .prepare_cached(
                "SELECT group_id FROM text EXCEPT SELECT id FROM content_group ORDER BY 1",
            )?
            .query_map([], |row| row.get::<_, i64>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        self.copy_rows(
            &tx,
            "content_group",
            "SELECT g.* FROM json_each(?1) k CROSS JOIN content_group g ON g.id=k.value",
            &text_groups,
            stop,
        )?;
        shared
            .measurements
            .derive(|| crate::summary::build_batch(&tx, shared.counter, stop))?;
        let mut rows = Vec::new();
        for (n, table) in self.tables.0.iter().enumerate() {
            let mut statement = tx.prepare_cached(&table.select)?;
            let width = statement.column_count();
            let found = statement
                .query_map([], |r| {
                    (0..width)
                        .map(|n| r.get::<_, Value>(n))
                        .collect::<rusqlite::Result<Vec<_>>>()
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            if !found.is_empty() {
                rows.push((n, found));
            }
        }
        tx.rollback()?;
        // The batch's pages go back, so a composer holds one batch at most.
        self.conn.execute_batch("PRAGMA shrink_memory")?;
        Ok(Composed {
            seq: batch.seq,
            bytes: batch.bytes,
            rows,
            late,
            sessions,
            last_session,
        })
    }
}

/// The composer threads and what they hand back.
pub(super) struct Pool {
    results: Receiver<Result<Composed>>,
    /// Batches composed ahead of the one the writer appends next.
    waiting: BTreeMap<u64, Composed>,
    next: u64,
    tables: Arc<Tables>,
    /// The next row key of each keyed table in the build file.
    keys: Vec<i64>,
}

impl Pool {
    /// Starts `count` composers taking batches from `batches`, to append to
    /// the build file `index`.
    pub(super) fn start<'scope>(
        scope: &'scope std::thread::Scope<'scope, '_>,
        count: usize,
        shared: Shared,
        batches: Receiver<Result<Batch>>,
        index: &Connection,
        stop: &crate::cancellation::Cancellation,
    ) -> Result<Self> {
        let template = Connection::open_in_memory()?;
        crate::schema::ensure_build_index(&template)?;
        let tables = Arc::new(Tables::of(&template)?);
        let keys = tables
            .0
            .iter()
            .map(|table| -> Result<i64> {
                if table.keyed {
                    Ok(index.query_row(
                        &format!("SELECT coalesce(max(pk),0) FROM main.\"{}\"", table.name),
                        [],
                        |r| r.get(0),
                    )?)
                } else {
                    Ok(0)
                }
            })
            .collect::<Result<_>>()?;
        let shared = Arc::new(shared);
        let batches = Arc::new(Mutex::new(batches));
        let (sender, results) = std::sync::mpsc::channel();
        for n in 0..count.max(1) {
            let (shared, tables, batches, sender): (_, _, _, Sender<Result<Composed>>) = (
                Arc::clone(&shared),
                Arc::clone(&tables),
                Arc::clone(&batches),
                sender.clone(),
            );
            let stop = stop.clone();
            std::thread::Builder::new()
                .name(format!("polylogue-assemble-{n}"))
                .spawn_scoped(scope, move || {
                    let mut composing = match Composing::open(shared, tables, &stop) {
                        Ok(composing) => composing,
                        Err(error) => {
                            let _ = sender.send(Err(error));
                            return;
                        }
                    };
                    loop {
                        if stop.is_cancelled() {
                            return;
                        }
                        let batch = match batches.lock() {
                            Ok(batches) => batches.recv(),
                            Err(_) => return,
                        };
                        let Ok(batch) = batch else { return };
                        let composed = batch.and_then(|batch| {
                            let _doing = crate::activity::doing("assembling sessions");
                            composing.compose(batch, &stop)
                        });
                        let failed = composed.is_err();
                        if sender.send(composed).is_err() || failed {
                            return;
                        }
                    }
                })?;
        }
        Ok(Self {
            results,
            waiting: BTreeMap::new(),
            next: 0,
            tables,
            keys,
        })
    }

    /// The next batch in stream order, once composed; `None` once every
    /// batch is.
    pub(super) fn next(
        &mut self,
        queue: &crate::archive::build_progress::WorkTime,
    ) -> Result<Option<Composed>> {
        loop {
            if let Some(composed) = self.waiting.remove(&self.next) {
                self.next += 1;
                return Ok(Some(composed));
            }
            match queue.time(|| self.results.recv()) {
                Ok(composed) => {
                    let composed = composed?;
                    self.waiting.insert(composed.seq, composed);
                }
                Err(_) if self.waiting.is_empty() => return Ok(None),
                Err(_) => {
                    return Err(StoreError::internal(
                        "a composer ended before its batch was composed",
                    ));
                }
            }
        }
    }

    /// Appends a composed batch to the build file, each key carried past
    /// the keys its table already holds.
    pub(super) fn append(
        &mut self,
        tx: &Transaction<'_>,
        rows: Vec<(usize, Vec<Vec<Value>>)>,
    ) -> Result<()> {
        let offsets = self.keys.clone();
        for (n, mut rows) in rows {
            let table = &self.tables.0[n];
            let mut insert = tx.prepare_cached(&table.insert)?;
            let mut most = 0;
            for row in &mut rows {
                for (value, key) in row.iter_mut().zip(&table.keys) {
                    match (value, key) {
                        (Value::Integer(local), Key::Own) => {
                            most = most.max(*local);
                            *local += offsets[n];
                        }
                        (Value::Integer(local), Key::Of(of)) => *local += offsets[*of],
                        (Value::Blob(state), Key::Resume { message, call }) => {
                            crate::summary::fold::offset_keys(
                                state,
                                offsets[*message],
                                offsets[*call],
                            )?;
                        }
                        (_, Key::Resume { .. }) => {
                            return Err(StoreError::internal("a fold checkpoint has no state"));
                        }
                        _ => {}
                    }
                }
                insert.execute(rusqlite::params_from_iter(row.iter()))?;
            }
            if table.keyed {
                self.keys[n] = offsets[n] + most;
            }
        }
        Ok(())
    }
}
