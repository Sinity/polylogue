//! Pending rows live in the writer's memory until its shard commits.
//! SQLite keeps only their indexed keys and positions in that buffer. A
//! savepoint rolls its keys back, then the writer drops the later rows.

use super::{COLUMNS, Change, WIDTH, shard_of};
use crate::{Result, StoreError};
use polylogue_model::LockExt as _;
use rusqlite::{Connection, ffi, functions::FunctionFlags, types::Value};
use std::sync::{Arc, Mutex};

type Rows = Arc<Mutex<Vec<Option<Vec<Value>>>>>;
const CLIENT_DATA: &std::ffi::CStr = c"polylogue message claims";
const KEYS: &[usize] = &[0, 1, 2, 3, 17];
const LOCATORS: &str = "input_pk,chain,message_id,session_id,content_group,slot,removed";

/// The SQLite connection owns one copy for the full life of its statements.
#[allow(unsafe_code)]
fn rows(conn: &Connection) -> Option<&Rows> {
    // SAFETY: this key is private and install stores exactly a boxed Rows
    // under it. The connection outlives the borrow and never replaces that key.
    unsafe {
        ffi::sqlite3_get_clientdata(conn.handle(), CLIENT_DATA.as_ptr())
            .cast::<Rows>()
            .as_ref()
    }
}

#[allow(unsafe_code)]
fn install(conn: &Connection) -> Result<Rows> {
    if let Some(existing) = rows(conn) {
        return Ok(existing.clone());
    }
    let rows = Rows::default();
    let data = Box::into_raw(Box::new(rows.clone())).cast();
    unsafe extern "C" fn drop_rows(data: *mut std::ffi::c_void) {
        // SAFETY: SQLite invokes this once for the box given to it by install.
        drop(unsafe { Box::from_raw(data.cast::<Rows>()) });
    }
    // SAFETY: SQLite takes ownership of the box and will invoke drop_rows,
    // including on allocation failure. The name is static.
    let status = unsafe {
        ffi::sqlite3_set_clientdata(conn.handle(), CLIENT_DATA.as_ptr(), data, Some(drop_rows))
    };
    if status != ffi::SQLITE_OK {
        return Err(rusqlite::Error::SqliteFailure(ffi::Error::new(status), None).into());
    }
    Ok(rows)
}

pub(super) fn present(conn: &Connection) -> bool {
    rows(conn).is_some()
}

fn refuse(reason: &str) -> rusqlite::Error {
    rusqlite::Error::UserFunctionError(Box::new(StoreError::internal(reason)))
}

fn keep(buffer: &mut Vec<Option<Vec<Value>>>, row: Vec<Value>) -> i64 {
    let slot = buffer.len() as i64;
    buffer.push(Some(row));
    slot
}

/// The narrow table covers the hot overlay lookups by message, chain,
/// session and content group. Other columns are read from memory when used.
pub(super) fn create(conn: &Connection) -> Result<()> {
    let rows = install(conn)?;
    rows.locked().clear();
    let flags = FunctionFlags::SQLITE_UTF8;
    let values = rows.clone();
    conn.create_scalar_function("pl_claim_field", 2, flags, move |ctx| {
        let position: usize = ctx.get(0)?;
        let field: usize = ctx.get(1)?;
        values
            .locked()
            .get(position)
            .and_then(Option::as_ref)
            .and_then(|row| row.get(field))
            .cloned()
            .ok_or_else(|| refuse("pending message claim has no such field"))
    })?;
    conn.create_scalar_function("pl_stage_claim", WIDTH as i32, flags, move |ctx| {
        let row = (0..WIDTH)
            .map(|field| ctx.get(field))
            .collect::<rusqlite::Result<Vec<Value>>>()?;
        Ok(keep(&mut rows.locked(), row))
    })?;
    let field_list = COLUMNS
        .split(',')
        .enumerate()
        .map(|(at, name)| {
            let name = name.trim();
            if KEYS.contains(&at) {
                name.to_owned()
            } else {
                format!("pl_claim_field(slot,{at}) AS {name}")
            }
        })
        .collect::<Vec<_>>()
        .join(",");
    let fields = |selected: &str| {
        selected
            .split(',')
            .map(|column| format!("NEW.{}", column.trim()))
            .collect::<Vec<_>>()
            .join(",")
    };
    let new_keys = fields("input_pk,chain,message_id,session_id,content_group");
    let old_keys = new_keys.replace("NEW.", "OLD.");
    let new = fields(COLUMNS);
    conn.execute_batch(&format!(
        "CREATE TEMP TABLE message_claim_slots (
             input_pk INTEGER NOT NULL, chain INTEGER NOT NULL, message_id TEXT NOT NULL,
             session_id TEXT NOT NULL, content_group INTEGER NOT NULL,
             slot INTEGER, removed INTEGER NOT NULL,
             PRIMARY KEY (input_pk,chain,message_id)
         ) STRICT, WITHOUT ROWID;
         CREATE INDEX temp.pending_claim_id ON message_claim_slots(message_id);
         CREATE INDEX temp.pending_claim_session ON message_claim_slots(session_id);
         CREATE INDEX temp.pending_claim_group ON message_claim_slots(content_group);
         CREATE TEMP VIEW message_parse_pending AS
             SELECT {field_list} FROM temp.message_claim_slots WHERE removed=0;
         CREATE TEMP TRIGGER message_parse_add INSTEAD OF INSERT ON message_parse_pending BEGIN
             INSERT OR REPLACE INTO message_claim_slots({LOCATORS})
             VALUES ({new_keys},pl_stage_claim({new}),0);
         END;"
    ))?;
    conn.execute_batch(&format!(
        "CREATE TEMP TRIGGER message_parse_change INSTEAD OF UPDATE ON message_parse BEGIN
             INSERT OR REPLACE INTO message_claim_slots({LOCATORS})
             VALUES ({new_keys},pl_stage_claim({new}),0);
         END;
         CREATE TEMP TRIGGER message_parse_delete INSTEAD OF DELETE ON message_parse BEGIN
             INSERT OR REPLACE INTO message_claim_slots({LOCATORS})
             VALUES ({old_keys},NULL,1);
         END;"
    ))?;
    Ok(())
}

/// The common append path has already built the full rows. Give those
/// rows to the arena and write their keys through the current transaction.
pub(crate) fn stage(conn: &Connection, changed: Vec<Vec<Value>>) -> Result<()> {
    let mut pending = rows(conn)
        .ok_or_else(|| StoreError::internal("the index has no pending message claims"))?
        .locked();
    let keys = changed
        .into_iter()
        .map(|row| {
            let mut keys = KEYS.iter().map(|&at| row[at].clone()).collect::<Vec<_>>();
            keys.push(Value::Integer(keep(&mut pending, row)));
            keys.push(Value::Integer(0));
            keys
        })
        .collect::<Vec<_>>();
    drop(pending);
    crate::writer::parses::insert_rows(
        conn,
        &format!("INSERT OR REPLACE INTO temp.message_claim_slots({LOCATORS})"),
        7,
        &keys,
    )
}

pub(super) fn take(conn: &Connection) -> Result<Vec<Vec<Change>>> {
    let mut statement = conn.prepare_cached(
        "SELECT input_pk,chain,message_id,slot,removed FROM temp.message_claim_slots",
    )?;
    let mut locators = statement.query([])?;
    let mut pending = rows(conn)
        .ok_or_else(|| StoreError::internal("the index has no pending message claims"))?
        .locked();
    let mut changes: Vec<Vec<Change>> = (0..super::FILES).map(|_| Vec::new()).collect();
    while let Some(row) = locators.next()? {
        let id = row.get_ref(2)?.as_str().map_err(StoreError::stored_data)?;
        let owner = shard_of(id);
        let removed = row.get(4)?;
        let values = if removed {
            vec![row.get(0)?, row.get(1)?, row.get(2)?]
        } else {
            let at: usize = row.get(3)?;
            pending
                .get_mut(at)
                .and_then(Option::take)
                .ok_or_else(|| StoreError::internal("a pending message claim has no slot"))?
        };
        changes[owner].push(Change {
            row: values,
            removed,
        });
    }
    pending.clear();
    Ok(changes)
}

pub(crate) fn clear(conn: &Connection) {
    if let Some(pending) = rows(conn) {
        pending.locked().clear();
    }
}

/// A failed parse rolls back locator updates in SQLite. Its private rows
/// can then be discarded without retaining failed units across retries.
pub(crate) struct Unit<'a> {
    pending: &'a Rows,
    start: usize,
    committed: bool,
}

impl<'a> Unit<'a> {
    pub(crate) fn begin(conn: &'a Connection) -> Result<Self> {
        let pending = rows(conn)
            .ok_or_else(|| StoreError::internal("the index has no pending message claims"))?;
        let start = pending.locked().len();
        Ok(Self {
            pending,
            start,
            committed: false,
        })
    }

    pub(crate) fn committed(mut self) {
        self.committed = true;
    }
}

impl Drop for Unit<'_> {
    fn drop(&mut self) {
        if !self.committed {
            self.pending.locked().truncate(self.start);
        }
    }
}
