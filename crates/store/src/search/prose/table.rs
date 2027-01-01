//! The table function `prose(EXPRESSION)`: the entries matching a match
//! expression, for the statements the query compiler writes, or every entry
//! for NULL. Comparisons of its columns with values, and whether they are
//! among a set of values, are applied here rather than row by row in SQL.
//! Ordered reads select a bounded prefix. SQLite can ask for more as it
//! applies visibility, groups parents and checks the score boundary.
#![allow(unsafe_code)]

use super::matches::{Condition, Match, Stream, Test, column, find};
use super::{Prose, Snapshot};
use crate::{Result, StoreError};
use polylogue_model::LockExt as _;
use rusqlite::Connection;
use rusqlite::fallible_streaming_iterator::FallibleStreamingIterator;
use rusqlite::ffi;
use rusqlite::types::ValueRef;
use rusqlite::vtab::{
    Context, Filters, IndexConstraintOp, IndexInfo, Module, VTab, VTabConfig, VTabConnection,
    VTabCursor,
};
use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::ffi::{CStr, c_int};
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

/// The function's name in SQL.
pub(crate) const NAME: &str = "prose";
const NAME_C: &CStr = c"prose";
const DECLARED: &CStr = c"CREATE TABLE prose(kind INTEGER, block INTEGER, message INTEGER,
    session INTEGER, at INTEGER, at_until INTEGER, own INTEGER, eligible INTEGER, length INTEGER, rank REAL,
    expression TEXT HIDDEN)";
const COLUMNS: [&str; 9] = super::COLUMNS;
const BLOCK: c_int = 1;
const AT: c_int = 4;
const RANK: c_int = COLUMNS.len() as c_int;
const EXPRESSION: c_int = RANK + 1;

/// The entries a connection searches: those pinned for its open read, else
/// the newest.
#[derive(Clone)]
struct Attached(Arc<(Arc<Prose>, Mutex<Pinned>)>);

#[derive(Default)]
struct Pinned {
    snapshot: Option<Snapshot>,
    /// The last search of the pinned entries: a read asks the same again
    /// for its count, its next batch and its snippets.
    last: Option<(Search, Arc<Vec<Match>>)>,
}

/// What a search finds depends on, besides the entries.
struct Search {
    expression: Option<String>,
    conditions: Vec<Condition>,
    ranked: bool,
}

impl Attached {
    fn snapshot(&self) -> Result<Snapshot> {
        match &self.0.1.locked().snapshot {
            Some(pinned) => Ok(pinned.clone()),
            None => self.0.0.snapshot(),
        }
    }

    /// Holds the newest entries for the read that starts now.
    fn pin(&self) -> Result<()> {
        let snapshot = self.0.0.snapshot()?;
        *self.0.1.locked() = Pinned {
            snapshot: Some(snapshot),
            last: None,
        };
        Ok(())
    }

    fn release(&self) {
        *self.0.1.locked() = Pinned::default();
    }

    fn find(
        &self,
        snapshot: &Snapshot,
        search: Search,
        read: impl Fn(i64, i64, i64) -> Result<Option<String>>,
    ) -> Result<Arc<Vec<Match>>> {
        if let Some((last, found)) = &self.0.1.locked().last
            && last.expression == search.expression
            && last.conditions == search.conditions
            && (last.ranked || !search.ranked)
        {
            return Ok(Arc::clone(found));
        }
        let found = Arc::new(find(
            snapshot,
            search.expression.as_deref(),
            &search.conditions,
            search.ranked,
            read,
        )?);
        let mut pinned = self.0.1.locked();
        if pinned.snapshot.is_some() {
            pinned.last = Some((search, Arc::clone(&found)));
        }
        Ok(found)
    }
}

/// Makes `prose` search `index` on `conn`, with the functions that hold its
/// entries for one read: `pl_prose_pin()` takes the newest,
/// `pl_prose_release()` lets them go, and `pl_prose_revision()` names those
/// the connection reads.
pub(crate) fn attach(conn: &Connection, index: Arc<Prose>) -> Result<()> {
    use rusqlite::functions::FunctionFlags;
    const MODULE: Module<Table> = Module::eponymous_only_module();
    let attached = Attached(Arc::new((index, Mutex::default())));
    conn.create_module(NAME_C, &MODULE, Some(attached.clone()))?;
    let flags = FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DIRECTONLY;
    let pinned = attached.clone();
    conn.create_scalar_function("pl_prose_pin", 0, flags, move |_| {
        pinned.pin().map(|()| true).map_err(sql_error)
    })?;
    let released = attached.clone();
    conn.create_scalar_function("pl_prose_release", 0, flags, move |_| {
        released.release();
        Ok(true)
    })?;
    conn.create_scalar_function("pl_prose_revision", 0, flags, move |_| {
        let snapshot = attached.snapshot().map_err(sql_error)?;
        Ok(snapshot.commit().revision as i64)
    })?;
    Ok(())
}

fn sql_error(error: StoreError) -> rusqlite::Error {
    rusqlite::Error::ModuleError(error.to_string())
}

#[repr(C)]
struct Table {
    /// SQLite reads the table through this base, which must come first.
    base: ffi::sqlite3_vtab,
    attached: Attached,
    db: *mut ffi::sqlite3,
}

// SAFETY: SQLite owns the table and moves it only with its connection.
// The raw handle is that same connection, used only inside its callbacks.
// All shared search state is behind Arc and the pinned state is locked.
unsafe impl Send for Table {}

// Connecting only clones the attachment. It cannot leave a partial change
// to the shared index or pinned read if the callback unwinds.
impl std::panic::RefUnwindSafe for Attached {}

// SAFETY: `Table` is `repr(C)` and starts with its base.
unsafe impl VTab for Table {
    type Aux = Attached;
    type Cursor<'a> = Cursor<'a>;

    fn connect(
        db: &mut VTabConnection,
        aux: Option<&Attached>,
        _module: &str,
        _database: &str,
        _table: &str,
        _arguments: &[&str],
    ) -> rusqlite::Result<(Cow<'static, CStr>, Self)> {
        db.config(VTabConfig::Innocuous)?;
        let attached = aux
            .cloned()
            .ok_or_else(|| rusqlite::Error::ModuleError("no prose index is attached".into()))?;
        Ok((
            Cow::Borrowed(DECLARED),
            Self {
                base: ffi::sqlite3_vtab::default(),
                attached,
                // SAFETY: used only during filter callbacks on this table.
                db: unsafe { db.handle() },
            },
        ))
    }

    /// The plan is a list of `column operator` pairs, one for each value
    /// after the expression, `@` standing for a set of values.
    fn best_index(&self, info: &mut IndexInfo) -> rusqlite::Result<bool> {
        let mut plan = String::new();
        let mut taken = Vec::new();
        let mut sets = Vec::new();
        let mut expression = None;
        for (at, constraint) in info.constraints().enumerate() {
            let column = constraint.column();
            let equal = constraint.operator() == IndexConstraintOp::SQLITE_INDEX_CONSTRAINT_EQ;
            let usable = constraint.is_usable();
            if column == EXPRESSION && equal {
                if !usable {
                    return Ok(false);
                }
                expression = Some(at);
                continue;
            }
            if !usable || !(0..RANK).contains(&column) {
                continue;
            }
            let operator = match constraint.operator() {
                IndexConstraintOp::SQLITE_INDEX_CONSTRAINT_EQ => {
                    if info.is_in_constraint(at)? {
                        sets.push(at);
                        '@'
                    } else {
                        '='
                    }
                }
                IndexConstraintOp::SQLITE_INDEX_CONSTRAINT_LT => '<',
                IndexConstraintOp::SQLITE_INDEX_CONSTRAINT_LE => '{',
                IndexConstraintOp::SQLITE_INDEX_CONSTRAINT_GT => '>',
                IndexConstraintOp::SQLITE_INDEX_CONSTRAINT_GE => '}',
                _ => continue,
            };
            plan.push((b'a' + column as u8) as char);
            plan.push(operator);
            taken.push(at);
        }
        let Some(expression) = expression else {
            return Err(rusqlite::Error::ModuleError(
                "prose needs a match expression".into(),
            ));
        };
        for at in sets {
            // The whole set at once, not one search for each of its values.
            info.set_in_constraint(at, true)?;
        }
        let mut order = info
            .order_bys()
            .map(|by| (by.column(), by.is_order_by_desc()));
        let by_rank = order.next() == Some((RANK, false));
        let second = order.next();
        let recent = second == Some((AT, true));
        let tie = if recent { order.next() } else { second };
        let ordered =
            by_rank && matches!(tie, None | Some((BLOCK, false))) && order.next().is_none();
        info.set_order_by_consumed(ordered);
        let narrowed = taken.len() as i32;
        for (argument, at) in std::iter::once(expression).chain(taken).enumerate() {
            let mut usage = info.constraint_usage(at);
            usage.set_argv_index(argument as c_int + 1);
            // SQLite tests the comparisons again: it compares a value that
            // is not an integer by its own rules.
            usage.set_omit(argument == 0);
        }
        info.set_idx_str(&plan)?;
        let ranked = ordered || info.col_used() & (1 << RANK) != 0;
        info.set_idx_num(
            c_int::from(ranked)
                | (c_int::from(ordered) << 1)
                | (c_int::from(ordered && recent) << 2),
        );
        // Every search reads the postings again, so it is cheaper to read
        // them once and look each row up than to search once for each row.
        info.set_estimated_cost(100_000.0);
        info.set_estimated_rows((10_000 >> (2 * narrowed).min(10)).max(1));
        Ok(true)
    }

    fn open(&self) -> rusqlite::Result<Cursor<'_>> {
        Ok(Cursor {
            base: ffi::sqlite3_vtab_cursor::default(),
            attached: self.attached.clone(),
            db: self.db,
            snapshot: None,
            columns: Vec::new(),
            rows: Rows::Listed(Arc::default(), 0),
            passed: 0,
            table: PhantomData,
        })
    }
}

type Column = tantivy::columnar::Column<i64>;

/// The rows a cursor has left, the one it stands at first.
enum Rows {
    Listed(Arc<Vec<Match>>, usize),
    Ordered(Box<Ordered>),
    Streaming(Box<Stream>, Option<Match>),
}

impl Rows {
    fn first(&self) -> Option<&Match> {
        match self {
            Self::Listed(rows, at) => rows.get(*at),
            Self::Ordered(page) => page.rows.last().map(|item| &item.found),
            Self::Streaming(_, row) => row.as_ref(),
        }
    }
}

// A block can repeat across owners. Keep a strict tie key within this
// pinned snapshot so seeking past a batch loses no occurrences.
#[derive(Clone, Copy)]
struct Hit {
    found: Match,
    at: Option<i64>,
    block: i64,
}

impl Ord for Hit {
    fn cmp(&self, other: &Self) -> Ordering {
        self.found
            .rank
            .total_cmp(&other.found.rank)
            .then_with(|| other.at.cmp(&self.at))
            .then_with(|| {
                (self.block, self.found.segment, self.found.doc).cmp(&(
                    other.block,
                    other.found.segment,
                    other.found.doc,
                ))
            })
    }
}
impl PartialOrd for Hit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Hit {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Hit {}

// Residual SQL predicates can reject any prefix. Refill only when the
// caller actually exhausts it. Larger requests amortize the repeated scan
// by growing the batch, without preallocating from an untrusted LIMIT.
struct Ordered {
    rows: Vec<Hit>,
    more: Option<Stream>,
    blocks: Vec<Column>,
    times: Vec<Column>,
    width: usize,
}

impl Ordered {
    fn new(snapshot: &Snapshot, stream: Option<Stream>, recent: bool) -> rusqlite::Result<Self> {
        let columns = |name| {
            snapshot
                .searcher
                .segment_readers()
                .iter()
                .map(|s| column(s, name).map_err(sql_error))
                .collect::<rusqlite::Result<Vec<_>>>()
        };
        Ok(Self {
            rows: vec![],
            more: stream,
            blocks: columns("block")?,
            times: if recent { columns("at")? } else { vec![] },
            // A brief asks for 100 hits plus the page and ranking boundaries.
            width: 128,
        })
    }

    fn hit(&self, found: Match) -> Hit {
        Hit {
            found,
            at: self
                .times
                .get(found.segment as usize)
                .and_then(|column| column.first(found.doc)),
            block: self.blocks[found.segment as usize]
                .first(found.doc)
                .unwrap_or(0),
        }
    }

    fn refill(&mut self, snapshot: &Snapshot, after: Option<Hit>) -> Result<()> {
        let Some(mut stream) = self.more.clone() else {
            return Ok(());
        };
        let mut heap = BinaryHeap::<Hit>::new();
        let mut overflow = false;
        while let Some(found) = stream.advance(snapshot)? {
            // Rank comes first. Read the time and block only for contenders
            // and ties. Even a strict loser can be needed on the next refill.
            if after.is_some_and(|last| found.rank.total_cmp(&last.found.rank).is_lt()) {
                continue;
            }
            if heap.len() == self.width
                && heap
                    .peek()
                    .is_some_and(|worst| found.rank.total_cmp(&worst.found.rank).is_gt())
            {
                overflow = true;
                continue;
            }
            let item = self.hit(found);
            if after.is_some_and(|last| item <= last) {
                continue;
            }
            if heap.len() < self.width {
                heap.push(item);
            } else {
                overflow = true;
                if let Some(mut worst) = heap.peek_mut()
                    && item < *worst
                {
                    *worst = item;
                }
            }
        }
        self.rows = heap.into_vec();
        self.rows.sort_unstable_by(|a, b| b.cmp(a));
        if !overflow {
            self.more = None;
        }
        self.width = self.width.saturating_mul(4);
        Ok(())
    }
}

#[repr(C)]
struct Cursor<'vtab> {
    /// SQLite reads the cursor through this base, which must come first.
    base: ffi::sqlite3_vtab_cursor,
    attached: Attached,
    db: *mut ffi::sqlite3,
    /// Holds the segments the columns read.
    snapshot: Option<Snapshot>,
    /// Each segment's columns, opened when a row of it is first read.
    columns: Vec<[std::cell::OnceCell<Column>; COLUMNS.len()]>,
    rows: Rows,
    /// How many rows it has gone past.
    passed: i64,
    table: PhantomData<&'vtab Table>,
}

// SAFETY: `Cursor` is `repr(C)` and starts with its base.
unsafe impl VTabCursor for Cursor<'_> {
    fn filter(
        &mut self,
        reads: c_int,
        plan: Option<&CStr>,
        arguments: &Filters<'_>,
    ) -> rusqlite::Result<()> {
        self.rows = Rows::Listed(Arc::default(), 0);
        let mut conditions = Vec::new();
        let mut sets = Vec::new();
        for (at, pair) in plan.unwrap_or_default().to_bytes().chunks(2).enumerate() {
            let name = COLUMNS[usize::from(pair[0] - b'a')];
            if pair[1] == b'@' {
                let mut values = HashSet::new();
                let mut listed = arguments.in_values(at + 1)?;
                while let Some(value) = listed.next()? {
                    // SQLite compares again, and no column holds the others.
                    if let ValueRef::Integer(value) = value.get_raw() {
                        values.insert(value);
                    }
                }
                sets.push((name, values));
                continue;
            }
            let value = match arguments.get::<rusqlite::types::Value>(at + 1)? {
                rusqlite::types::Value::Integer(value) => value,
                // No comparison with NULL holds.
                rusqlite::types::Value::Null => return Ok(()),
                // SQLite applies the others itself.
                _ => continue,
            };
            conditions.push(Condition {
                column: name,
                test: match pair[1] {
                    b'=' => Test::Equal(value),
                    b'<' => Test::Less(value),
                    b'{' => Test::AtMost(value),
                    b'>' => Test::More(value),
                    _ => Test::AtLeast(value),
                },
            });
        }
        let expression = arguments.get::<Option<String>>(0)?;
        let snapshot = self.attached.snapshot().map_err(sql_error)?;
        let search = Search {
            expression,
            conditions,
            ranked: reads != 0,
        };
        let read = |kind, message, block| {
            use rusqlite::OptionalExtension as _;
            // SAFETY: SQLite owns the connection throughout this callback.
            // Borrow it solely for nested reads in the same snapshot. No
            // statement or non-owning wrapper escapes the callback.
            let conn = unsafe { Connection::from_handle(self.db)? };
            let sql = if kind == super::Kind::Document as i64 {
                "SELECT text_id FROM main.document_block
                 WHERE document_pk=?1 AND position=?2 AND text_id IS NOT NULL"
            } else {
                "SELECT text_id FROM main.block
                 WHERE message_pk=?1 AND pk=?2 AND text_id IS NOT NULL"
            };
            // A queued removal may already have lost its block.
            let text: Option<i64> = conn
                .query_row(sql, [message, block], |r| r.get(0))
                .optional()?;
            text.map(|id| crate::text_rows::read(&conn, id)).transpose()
        };
        self.columns = snapshot
            .searcher
            .segment_readers()
            .iter()
            .map(|_| Default::default())
            .collect();
        if let Some(mut stream) = Stream::open(
            &snapshot,
            search.expression.as_deref(),
            &search.conditions,
            &mut sets,
            search.ranked,
        )
        .map_err(sql_error)?
        {
            self.rows = if reads & 2 != 0 {
                let mut page = Ordered::new(&snapshot, Some(stream), reads & 4 != 0)?;
                page.refill(&snapshot, None).map_err(sql_error)?;
                Rows::Ordered(Box::new(page))
            } else {
                let first = stream.advance(&snapshot).map_err(sql_error)?;
                Rows::Streaming(Box::new(stream), first)
            };
            self.snapshot = Some(snapshot);
            return Ok(());
        }
        let mut found = self
            .attached
            .find(&snapshot, search, read)
            .map_err(sql_error)?;
        let segments = snapshot.searcher.segment_readers();
        let of_each = |name| -> rusqlite::Result<Vec<Column>> {
            segments
                .iter()
                .map(|segment| column(segment, name).map_err(sql_error))
                .collect()
        };
        for (name, values) in sets {
            let columns = of_each(name)?;
            let kept = found.iter().copied().filter(|found| {
                columns[found.segment as usize]
                    .first(found.doc)
                    .is_some_and(|value| values.contains(&value))
            });
            found = Arc::new(kept.collect());
        }
        self.rows = if reads & 2 != 0 {
            let mut page = Ordered::new(&snapshot, None, reads & 4 != 0)?;
            page.rows = found.iter().map(|&m| page.hit(m)).collect();
            page.rows.sort_unstable_by(|a, b| b.cmp(a));
            Rows::Ordered(Box::new(page))
        } else {
            Rows::Listed(found, 0)
        };
        self.snapshot = Some(snapshot);
        Ok(())
    }

    fn next(&mut self) -> rusqlite::Result<()> {
        self.passed += 1;
        match &mut self.rows {
            Rows::Listed(_, at) => *at += 1,
            Rows::Ordered(page) => {
                let last = page.rows.pop();
                if page.rows.is_empty() && page.more.is_some() {
                    page.refill(
                        self.snapshot
                            .as_ref()
                            .expect("an ordered search pins its segments"),
                        last,
                    )
                    .map_err(sql_error)?;
                }
            }
            Rows::Streaming(stream, row) => {
                *row = stream
                    .advance(
                        self.snapshot
                            .as_ref()
                            .expect("an open stream pins its segments"),
                    )
                    .map_err(sql_error)?;
            }
        }
        Ok(())
    }

    fn eof(&self) -> bool {
        self.rows.first().is_none()
    }

    fn column(&self, context: &mut Context, at: c_int) -> rusqlite::Result<()> {
        let Some(found) = self.rows.first() else {
            return context.set_result(rusqlite::types::Null);
        };
        if at == RANK {
            return context.set_result(found.rank);
        }
        let (Some(name), Some(snapshot)) = (COLUMNS.get(at as usize), &self.snapshot) else {
            return context.set_result(rusqlite::types::Null);
        };
        let cell = &self.columns[found.segment as usize][at as usize];
        let values = match cell.get() {
            Some(values) => values,
            None => {
                let segment = snapshot.searcher.segment_reader(found.segment);
                let opened = column(segment, name).map_err(sql_error)?;
                cell.get_or_init(|| opened)
            }
        };
        context.set_result(values.first(found.doc))
    }

    fn rowid(&self) -> rusqlite::Result<i64> {
        Ok(self.passed)
    }
}
