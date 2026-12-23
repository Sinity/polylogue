//! Compares a replacement with what its chain already states, while a parse
//! worker prepares it. A new parser version reads most files as the old one
//! did; the writer, one thread for every file, then has nothing to do for
//! their messages and events and need not read the stored ones to learn so.
//!
//! The comparison is the writer's own ([`session_rows`]), on a reader's
//! snapshot. A part whose messages and events are all stored as it states
//! them goes to the writer without them; any other part goes whole, and the
//! writer compares it again as it writes. The snapshot shows the parse the
//! replacement's checkpoint names, or a later one. Whatever changes a
//! chain's statements changes its parse state in the same transaction, so
//! the writer refuses the replacement if they are no longer the ones
//! compared here ([`ParseCheckpoint`]).

use super::parses::ChainSource;
use super::statements::Restated;
use super::{InputKey, ParseCheckpoint, PreparedPart, WriterSender, session_rows};
use crate::Result;
use rusqlite::{Connection, OptionalExtension as _, params};
use std::collections::HashSet;

pub(super) struct Comparison {
    conn: Connection,
    input: InputKey,
    input_pk: i64,
    chain: i64,
    /// What the chain stated before: set once a part left to its stored
    /// rows states it again.
    stated: Restated,
    /// What the parts given whole state. The writer changes those rows, so
    /// a later part that states one of them again is given whole too.
    given: Given,
    /// The messages with stored hook fields, which are kept beside the
    /// statement and not compared.
    hook_fields: HashSet<String>,
}

#[derive(Default)]
struct Given {
    messages: HashSet<(String, String)>,
    events: HashSet<String>,
}

impl Comparison {
    /// None when there is nothing to compare with: the chain has no parse,
    /// or not the one the replacement was planned from.
    pub fn of(
        writer: &WriterSender,
        input: &InputKey,
        chain: i64,
        checkpoint: &ParseCheckpoint,
    ) -> Result<Option<Self>> {
        // An export's newest message time is read from all its messages.
        if input.route.lists_every_conversation(&input.format) {
            return Ok(None);
        }
        let Some(files) = writer.index.files.upgrade() else {
            return Ok(None);
        };
        let conn = crate::archive::open_read(&files.path)?;
        let tx = conn.unchecked_transaction()?;
        let input_pk: Option<i64> = tx
            .query_row(
                "SELECT k.pk FROM input_key k JOIN parse_state p ON p.input_pk=k.pk
                 WHERE k.id=?1 AND p.chain=?2",
                params![input.id, chain],
                |row| row.get(0),
            )
            .optional()?;
        let Some(input_pk) = input_pk else {
            return Ok(None);
        };
        if !checkpoint.names_parse_in(&tx)? {
            return Ok(None);
        }
        let stated = Restated::of(&tx, input_pk, chain)?;
        let hook_fields = tx
            .prepare(
                "SELECT DISTINCT message_id FROM message_hook_field
                 WHERE input_pk=?1 AND chain=?2",
            )?
            .query_map(params![input_pk, chain], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        drop(tx);
        Ok(Some(Self {
            conn,
            input: input.clone(),
            input_pk,
            chain,
            stated,
            given: Given::default(),
            hook_fields,
        }))
    }

    /// Takes the messages and events from `part` if all are stored as it
    /// states them.
    pub fn part(&mut self, part: &mut PreparedPart) -> Result<()> {
        if part.rows.messages.is_empty() && part.rows.events.is_empty() {
            return Ok(());
        }
        let tx = self.conn.unchecked_transaction()?;
        let source = ChainSource {
            input_pk: self.input_pk,
            input: &self.input.id,
            route: self.input.route,
            chain: self.chain,
        };
        let messages = session_rows::message_keys(part)?;
        let events = part.event_identities(&self.input.id, self.chain)?;
        let stored = !messages
            .iter()
            .any(|key| self.given.messages.contains(key) || self.hook_fields.contains(&key.0))
            && !events.iter().any(|id| self.given.events.contains(id))
            && session_rows::messages_are_stored(&tx, &source, part, &self.stated)?
            && session_rows::events_are_stored(&tx, &source, part, &events, &self.stated)?;
        drop(tx);
        if stored {
            for key in messages {
                self.stated.messages.insert(key, true);
            }
            for id in events {
                self.stated.events.insert(id, true);
            }
            part.leave_stored_rows();
        } else {
            self.given.messages.extend(messages);
            self.given.events.extend(events);
        }
        Ok(())
    }

    /// What the chain stated before, and which of it is stated again by the
    /// parts left to their stored rows.
    pub fn finish(self) -> Restated {
        self.stated
    }
}
