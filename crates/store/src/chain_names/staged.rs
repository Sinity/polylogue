//! A replacement cannot look names up in the parse it will replace. An
//! export can need a name from its first item even while skipping items
//! already delivered. Borrow the export ordering database or open a temporary
//! one for a replacement. No checkpoint ever refers to these lookups.
use crate::{ConnExt as _, Result, StoreError};
use polylogue_model::{MessageId, MessageRow, Output, SessionId};
use polylogue_sources::chain_names::{EarlierRows, RenumberedMessage, SettleError, settle_from};
use rusqlite::{Connection, params};
use std::borrow::Borrow;

pub struct StagedNames<C = Connection> {
    db: C,
}

impl StagedNames {
    pub fn new() -> Result<Self> {
        let db = Connection::open("")?;
        db.execute_batch(
            "PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA cache_size=-1024;
             PRAGMA mmap_size=0; BEGIN",
        )?;
        Self::create(&db)?;
        Ok(Self { db })
    }

    pub(crate) fn create(db: &Connection) -> Result<()> {
        db.execute_batch(
            "CREATE TABLE response(session, key, body, PRIMARY KEY(session,key)) WITHOUT ROWID;
             CREATE TABLE alias(name PRIMARY KEY, target) WITHOUT ROWID;
             CREATE TABLE content(name, number, written, start, PRIMARY KEY(name,number)) WITHOUT ROWID;
             CREATE INDEX by_position ON content(name,written);
             CREATE INDEX by_start ON content(name,start);
             CREATE TABLE opened(session PRIMARY KEY, start, message) WITHOUT ROWID;
             CREATE TABLE owner(message PRIMARY KEY, session) WITHOUT ROWID;",
        )?;
        Ok(())
    }

    pub(crate) fn on(db: &Connection) -> StagedNames<&Connection> {
        StagedNames { db }
    }
}

impl<C: Borrow<Connection>> StagedNames<C> {
    fn db(&self) -> &Connection {
        self.db.borrow()
    }

    pub fn settle_from(
        &mut self,
        out: &mut Output,
        start: u64,
    ) -> std::result::Result<(), SettleError<StoreError>> {
        let numbers = settle_from(out, self, start)?;
        self.remember(out, numbers).map_err(SettleError::Lookup)
    }

    fn remember(&self, out: &Output, numbers: Vec<RenumberedMessage>) -> Result<()> {
        for row in &out.messages {
            let session = row.session().to_string();
            let id = row.message.id.to_string();
            self.db()
                .prepare_cached(
                    "INSERT INTO opened VALUES (?1,?2,?3)
                 ON CONFLICT(session) DO UPDATE SET start=excluded.start,message=excluded.message
                 WHERE excluded.start>=opened.start",
                )?
                .execute(params![session, row.offset, id])?;
            self.db()
                .prepare_cached("INSERT OR REPLACE INTO owner VALUES (?1,?2)")?
                .execute(params![id, session])?;
            if let Some(key) = &row.response {
                self.db()
                    .prepare_cached("INSERT OR REPLACE INTO response VALUES (?1,?2,?3)")?
                    .execute(params![session, key, crate::encoding::pack_json(row)?])?;
            }
        }
        for alias in &out.aliases {
            self.db()
                .prepare_cached("INSERT OR REPLACE INTO alias VALUES (?1,?2)")?
                .execute(params![
                    alias.name.to_string(),
                    alias.target.as_ref().map(ToString::to_string)
                ])?;
        }
        for n in numbers {
            self.db()
                .prepare_cached("INSERT INTO content VALUES (?1,?2,?3,?4)")?
                .execute(params![
                    n.name,
                    n.occurrence,
                    n.written_at.to_be_bytes(),
                    n.source_start.to_be_bytes()
                ])?;
        }
        Ok(())
    }
}

impl<C: Borrow<Connection>> EarlierRows for StagedNames<C> {
    type Error = StoreError;

    fn response(&mut self, session: &SessionId, key: &str) -> Result<Option<MessageRow>> {
        let body: Option<Vec<u8>> = self.db().scalar_optional(
            "SELECT body FROM response WHERE session=?1 AND key=?2",
            params![session.to_string(), key],
        )?;
        body.as_deref()
            .map(crate::encoding::unpack_json)
            .transpose()
    }

    fn alias(&mut self, name: &MessageId) -> Result<Option<Option<MessageId>>> {
        let target: Option<Option<String>> = self
            .db()
            .scalar_optional("SELECT target FROM alias WHERE name=?1", [name.to_string()])?;
        target
            .map(|id| {
                id.map(|id| MessageId::parse(&id).map_err(StoreError::stored_data))
                    .transpose()
            })
            .transpose()
    }

    fn content_count(&mut self, name: &str) -> Result<u64> {
        self.db().scalar(
            "SELECT coalesce(max(number)+1,0) FROM content WHERE name=?1",
            [name],
        )
    }

    fn content_before(&mut self, name: &str, position: u64) -> Result<u64> {
        self.db().scalar(
            "SELECT coalesce((SELECT max(number) FROM content WHERE name=?1 AND written=?2),
                             (SELECT count(*) FROM content WHERE name=?1 AND start<?2))",
            params![name, position.to_be_bytes()],
        )
    }

    fn latest_opened(&mut self, session: &SessionId) -> Result<Option<MessageId>> {
        let id: Option<String> = self.db().scalar_optional(
            "SELECT message FROM opened WHERE session=?1",
            [session.to_string()],
        )?;
        id.map(|id| MessageId::parse(&id).map_err(StoreError::stored_data))
            .transpose()
    }

    fn session_of(&mut self, message: &MessageId) -> Result<Option<SessionId>> {
        let id: Option<String> = self.db().scalar_optional(
            "SELECT session FROM owner WHERE message=?1",
            [message.to_string()],
        )?;
        id.map(|id| SessionId::parse(&id).map_err(StoreError::stored_data))
            .transpose()
    }
}

#[cfg(test)]
mod tests;
