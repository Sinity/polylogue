//! One cloud session from all the records retrieved of it
//! (docs/cloud-sessions.md).
//!
//! A record lists the session as it stood when it was retrieved. A later one
//! repeats most of what an earlier one lists, holds more, and can have lost
//! some of it. What several records say of one message is one message
//! already ([`polylogue_model::statement`]); this module says what follows
//! from the lists together: the order of the session, and which entries
//! stand for the same thing although their names differ.
//!
//! All of it follows from the stored statements, so it is the same in
//! whatever order the records arrived.

mod lists;
pub(crate) mod submissions;

use super::duplicates::Mark;
use super::{Key, event_order};
use crate::cloud;
use crate::{ConnExt as _, Result};
use lists::{Item, Lists};
use polylogue_model::session_order;
use polylogue_sources::cloud_snapshot::ORIGIN;
use rusqlite::{Connection, params};
use std::collections::{HashMap, HashSet};

/// A message or an event of the session, as its row stands.
struct Row {
    id: String,
    at: Option<i64>,
    order: Vec<u8>,
}

pub(super) struct Assembly {
    session_pk: i64,
    rows: HashMap<Item, Row>,
    /// The messages the session does not show, each with the one that is
    /// shown for it.
    marks: HashMap<i64, Mark>,
    /// Every message the records state, shown or not, and the events they
    /// state between them. A row with no such statement has the place its
    /// own inputs give it, so no place depends on what the session held
    /// before.
    order: Vec<Item>,
}

impl Assembly {
    /// `None` when no record of the session is read.
    pub(super) fn of(conn: &Connection, session_pk: i64) -> Result<Option<Self>> {
        let records = cloud::retrieved(conn, session_pk)?;
        if records
            .iter()
            .all(|record| record.schema().is_none() && !record.is_history())
        {
            return Ok(None);
        }
        let mut rows = HashMap::new();
        for (sql, item) in [
            (
                "SELECT pk, id, at, session_order FROM message WHERE session_pk = ?1",
                Item::Message as fn(i64) -> Item,
            ),
            (
                "SELECT pk, id, at, session_order FROM event WHERE session_pk = ?1",
                Item::Event,
            ),
        ] {
            let mut statement = conn.prepare_cached(sql)?;
            let mut found = statement.query([session_pk])?;
            while let Some(row) = found.next()? {
                let (id, at, order) = (row.get(1)?, row.get(2)?, row.get(3)?);
                rows.insert(item(row.get(0)?), Row { id, at, order });
            }
        }
        let mut assembly = Self {
            session_pk,
            marks: HashMap::new(),
            order: Vec::new(),
            rows,
        };
        let lists = Lists::of(conn, session_pk, &assembly.rows, &records)?;
        let entries = lists.entries()?;
        let submissions = submissions::of(&assembly.rows);
        assembly.order = lists.order(&entries, &submissions)?;
        assembly.marks = entries.marks(&assembly.rows);
        submissions::queued(conn, session_pk, &assembly.rows, &mut assembly.marks)?;
        lists.rendered(&assembly.order, &mut assembly.marks)?;
        if !submissions.is_empty() {
            let held = submissions::marks(conn, &assembly, &submissions)?;
            assembly.marks.extend(held);
        }
        lists.streams(&mut assembly.order, &submissions, &mut assembly.marks)?;
        Ok(Some(assembly))
    }

    /// The places of the messages in the lists: where in them each is, and
    /// the order it gets.
    ///
    /// Beside them the session can hold other messages, and events that
    /// follow none, which have only a time. So a place keeps the latest time
    /// up to it, as it does along one input.
    fn places(&self) -> impl Iterator<Item = (usize, i64, Vec<u8>)> {
        let mut latest = None;
        self.order.iter().enumerate().filter_map(move |(n, item)| {
            let Item::Message(pk) = *item else {
                return None;
            };
            latest = latest.max(self.rows[item].at);
            let order = session_order::message_order(latest, ORIGIN, n as i64, 0);
            Some((n, pk, order))
        })
    }

    pub(super) fn take_marks(&mut self) -> HashMap<i64, Mark> {
        std::mem::take(&mut self.marks)
    }

    /// Gives the messages and events their places, once the marks stand. The
    /// keys that changed, and those of other events that follow the
    /// messages, are added to `moved`.
    pub(super) fn place(&self, tx: &Connection, moved: &mut Vec<Key>) -> Result<()> {
        let messages: Vec<_> = self.places().collect();
        for (_, pk, order) in &messages {
            let row = &self.rows[&Item::Message(*pk)];
            if *order != row.order {
                tx.prepare_cached("UPDATE message SET session_order = ?2 WHERE pk = ?1")?
                    .execute(params![pk, order])?;
                moved.extend([
                    Key::message(&row.order, &row.id),
                    Key::message(order, &row.id),
                ]);
                event_order::place_following(tx, *pk, moved)?;
            }
        }
        self.place_events(tx, &messages, moved)
    }

    /// An event of the lists follows the last message shown before it.
    /// Where none is, it goes before the first.
    fn place_events(
        &self,
        tx: &Connection,
        messages: &[(usize, i64, Vec<u8>)],
        moved: &mut Vec<Key>,
    ) -> Result<()> {
        let hidden: HashSet<i64> = tx
            .prepare_cached(
                "SELECT pk FROM message INDEXED BY message_marked
                 WHERE session_pk = ?1 AND duplicate_of IS NOT NULL",
            )?
            .query_map([self.session_pk], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        let mut shown = messages
            .iter()
            .filter(|(_, pk, _)| !hidden.contains(pk))
            .peekable();
        let mut anchor = None;
        for (n, item) in self.order.iter().enumerate() {
            let Item::Event(pk) = *item else { continue };
            while let Some((_, _, order)) = shown.next_if(|(place, ..)| *place < n) {
                anchor = Some(order.as_slice());
            }
            let next = shown
                .peek()
                .and_then(|(_, _, order)| session_order::order_time(order));
            let row = &self.rows[item];
            let at = match (row.at, next) {
                (at, Some(next)) => Some(at.map_or(next - 1, |at| at.min(next - 1))),
                (at, None) => at,
            };
            let order = session_order::event_order(anchor, at, n as i64, 0);
            // The row can have moved with the message its own file names.
            let stored: Vec<u8> =
                tx.scalar("SELECT session_order FROM event WHERE pk = ?1", [pk])?;
            if order != stored {
                tx.prepare_cached("UPDATE event SET session_order = ?2 WHERE pk = ?1")?
                    .execute(params![pk, order])?;
                moved.extend([Key::event(&stored, &row.id), Key::event(&order, &row.id)]);
            }
        }
        Ok(())
    }
}
