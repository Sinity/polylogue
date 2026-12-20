//! Keep one small page of payloads in memory. Larger components use
//! private SQLite pages on the index disk, with the same column bindings
//! as apply. The source snapshot never changes and the writer receives
//! the finished pages only after the reader has released it.
use super::*;

#[derive(Debug, Default)]
pub(in crate::writer) struct Messages {
    rows: BTreeMap<String, Location>,
    pages: Option<Connection>,
    bytes: usize,
    pub(super) pairings: BTreeMap<(String, String), Pairing>,
}

#[derive(Debug)]
enum Location {
    Resident(Box<ShownMessage>),
    Staged(i64),
}

fn payload(columns: &[Value]) -> usize {
    std::mem::size_of_val(columns)
        + columns
            .iter()
            .map(|v| match v {
                Value::Text(t) => t.capacity(),
                Value::Blob(b) => b.capacity(),
                _ => 0,
            })
            .sum::<usize>()
}

impl Messages {
    pub(in crate::writer) fn len(&self) -> usize {
        self.rows.len()
    }

    pub(in crate::writer) fn keys(&self) -> impl Iterator<Item = &String> {
        self.rows.keys()
    }

    pub(in crate::writer) fn contains_key(&self, id: &str) -> bool {
        self.rows.contains_key(id)
    }

    pub(in crate::writer) fn insert(
        &mut self,
        index: &Connection,
        id: String,
        row: ShownMessage,
    ) -> Result<()> {
        self.bytes += size_of::<ShownMessage>()
            + payload(&row.columns)
            + row
                .markers
                .iter()
                .map(|m| {
                    size_of::<insert::MarkerLocation>()
                        + m.id.len()
                        + m.problem.as_ref().map_or(0, String::len)
                })
                .sum::<usize>()
            + row
                .blocks
                .iter()
                .map(|b| {
                    size_of::<ShownBlock>()
                        + payload(&b.columns)
                        + b.call.as_deref().map_or(0, payload)
                })
                .sum::<usize>();
        if self.bytes > 1 << 20 && self.pages.is_none() {
            let pages = open(index)?;
            for location in self.rows.values_mut() {
                if let Location::Resident(message) = location {
                    *location = Location::Staged(stage(&pages, message)?);
                }
            }
            self.pages = Some(pages);
        }
        let location = match &self.pages {
            Some(db) => Location::Staged(stage(db, &row)?),
            None => Location::Resident(Box::new(row)),
        };
        self.rows.insert(id, location);
        Ok(())
    }

    pub(in crate::writer) fn get(&self, id: &str) -> Result<ShownMessage> {
        let mut row = match &self.rows[id] {
            Location::Resident(row) => (**row).clone(),
            Location::Staged(pk) => read_message(
                self.pages
                    .as_ref()
                    .ok_or_else(|| StoreError::internal("missing composition pages"))?,
                *pk,
            )?,
        };
        for block in &mut row.blocks {
            if let Some(columns) = &mut block.call
                && let Value::Text(call) = &columns[0]
                && let Some(pairing) = self.pairings.get(&(id.to_owned(), call.clone()))
            {
                columns.truncate(PAIRING_COLUMNS);
                columns.extend(pairing_columns(pairing));
            }
        }
        Ok(row)
    }
}

fn open(index: &Connection) -> Result<Connection> {
    let dir = index
        .path()
        .and_then(|path| std::path::Path::new(path).parent())
        .ok_or_else(|| StoreError::internal("composition needs a file-backed index"))?;
    let file = tempfile::NamedTempFile::new_in(dir)?;
    let db = Connection::open(file.path())?;
    // No recovery or sharing: the open transaction owns an anonymous
    // scratch file. Any error discards the component and leaves its marks.
    db.execute_batch(&format!(
        "PRAGMA journal_mode=OFF;
         PRAGMA synchronous=OFF;
         PRAGMA cache_size=-1024;
         BEGIN;
         CREATE TABLE session(pk INTEGER PRIMARY KEY,id UNIQUE);
         CREATE TABLE message(pk INTEGER PRIMARY KEY,copy_of,{});
         CREATE TABLE block(pk INTEGER PRIMARY KEY,message_pk,session_pk,{BLOCK_COLUMNS});
         CREATE INDEX by_message ON block(message_pk,position);
         CREATE TABLE tool_call(session_pk,call_block_pk INTEGER PRIMARY KEY,{CALL_COLUMNS});
         CREATE TABLE message_marker(message_pk,block,offset,id,problem,PRIMARY KEY(message_pk,block,offset)) WITHOUT ROWID;
         CREATE TABLE message_route(message_pk,field_group,statement_pk,
            PRIMARY KEY(message_pk,field_group,statement_pk)) WITHOUT ROWID;",
        MESSAGE_COLUMNS.join(",")
    ))?;
    file.close()?;
    Ok(db)
}

fn stage(db: &Connection, row: &ShownMessage) -> Result<i64> {
    db.prepare_cached("INSERT INTO session(id) VALUES (?1) ON CONFLICT(id) DO NOTHING")?
        .execute([&row.session])?;
    let session: i64 = db
        .prepare_cached("SELECT pk FROM session WHERE id=?1")?
        .query_row([&row.session], |r| r.get(0))?;
    let sql = format!(
        "INSERT INTO message(copy_of,{}) VALUES ({}) RETURNING pk",
        MESSAGE_COLUMNS.join(","),
        vec!["?"; MESSAGE_COLUMNS.len() + 1].join(",")
    );
    let pk = db.prepare_cached(&sql)?.query_row(
        rusqlite::params_from_iter(
            [text(row.copy_of.as_deref()), Value::Integer(session)]
                .iter()
                .chain(&row.columns),
        ),
        |r| r.get(0),
    )?;
    insert_blocks(db, pk, session, &row.blocks)?;
    for marker in &row.markers {
        insert::insert_marker(db, pk, marker)?;
    }
    write_routes(db, pk, &row.routes)?;
    Ok(pk)
}
