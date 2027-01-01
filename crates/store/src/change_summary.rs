//! What one index transaction changed in the rows sessions show. The code
//! that writes a message, event or link row records it here before it
//! changes the row. When the transaction ends, each session it touched is
//! published with its transcript and marked pending for delayed summaries
//! from the earliest row reached ([`ChangeSummary::mark_pending`]). It lives for one
//! transaction and is never stored.
use crate::summary::lines::ProjectedEntries;
use crate::summary::{Key, PathChange};
use crate::{ConnExt as _, Result};
use polylogue_model::read::IndexEntry;
use rusqlite::{Connection, OptionalExtension, params};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
pub(crate) struct ChangeSummary {
    changed: RefCell<ChangedMessages>,
    /// The activity time of the newest chain the transaction parsed
    /// (`catch_up_order.observed_at`): the sessions it marks are summarized
    /// in that order.
    observed_at: std::cell::Cell<Option<i64>>,
    /// Row by row changes are not recorded: the fill's end marks every
    /// session ([`crate::summary::unread_fill`]).
    unread: bool,
}

/// Inputs to placement and the active path, observed on both sides of a change.
struct MessagePosition {
    session: i64,
    parent: Option<String>,
    key: Key,
    statement: i64,
}

impl MessagePosition {
    const SELECT: &'static str = "SELECT session_pk,parent_id,session_order,id,statement_pk
                                   FROM message WHERE pk=?1";

    fn read(row: &rusqlite::Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            session: row.get(0)?,
            parent: row.get(1)?,
            key: Key::message(&row.get::<_, Vec<u8>>(2)?, &row.get::<_, String>(3)?),
            statement: row.get(4)?,
        })
    }

    fn parent(&self) -> (i64, Option<&str>) {
        (self.session, self.parent.as_deref())
    }
}

struct EventPosition {
    session: i64,
    key: Key,
    path_marker: bool,
}

fn event_position(conn: &Connection, pk: i64) -> Result<Option<EventPosition>> {
    Ok(conn
        .prepare_cached("SELECT session_pk, session_order, id, kind FROM event WHERE pk = ?1")?
        .query_row([pk], |row| {
            <(Option<i64>, Option<Vec<u8>>, String, String)>::try_from(row)
        })
        .optional()?
        .and_then(|(session, order, id, kind)| {
            Some(EventPosition {
                session: session?,
                key: Key::event(order.as_deref()?, &id),
                path_marker: crate::summary::is_path_marker(&kind),
            })
        }))
}

#[derive(Default)]
struct ChangedMessages {
    /// Messages whose row, blocks, place, parses or visibility changed,
    /// with the session, parent and place each had before the change (none
    /// for a new one).
    messages: BTreeMap<i64, Option<MessagePosition>>,
    /// One header and one entry per projected block in this transaction.
    /// Layout consumes them by unique shown ID. Hidden rows drop with the
    /// change set. No message bodies or unselected statements are retained.
    projected: ProjectedEntries,
    /// Events whose row changed, with the session and row key each had
    /// before.
    events: BTreeMap<i64, Option<EventPosition>>,
    /// Sessions whose rows or parses the transaction touched.
    sessions: BTreeSet<i64>,
    /// Sessions whose links as a child changed, by session ID.
    link_children: BTreeMap<String, String>,
    /// Sessions pending from their first row: a change the writer does not
    /// describe row by row.
    whole: BTreeSet<i64>,
    /// Sessions whose marks of repeated messages can change although none of
    /// the messages they show did.
    remarked: BTreeSet<i64>,
    /// Messages inserted with their place known: (session, row key).
    inserted: Vec<(i64, Key)>,
    /// Row keys a change reached besides the changed rows' own: (session,
    /// row key).
    reached: Vec<(i64, Key)>,
    /// The first message of each session that another input came to state
    /// without changing what is shown.
    repeated: BTreeMap<i64, Key>,
    /// Events inserted with their place known: (session, row key, whether
    /// the event marks the active path).
    inserted_events: Vec<(i64, Key, bool)>,
    linked_sessions_changed: bool,
}

impl ChangedMessages {
    fn repeat(&mut self, session: i64, key: Key) {
        let first = self.repeated.entry(session).or_insert_with(|| key.clone());
        if key < *first {
            *first = key;
        }
    }
}

impl ChangeSummary {
    /// The changes of a transaction of `index`.
    pub(crate) fn of(index: &Connection) -> Result<Self> {
        Ok(Self {
            unread: crate::summary::unread_fill::running(index)?,
            ..Self::default()
        })
    }

    /// Keep the first position observed before any successful unit changed
    /// a row. A later unit may already see an intermediate position.
    pub(crate) fn merge(&mut self, unit: Self) {
        self.observed(unit.observed_at.get());
        self.unread |= unit.unread;
        let into = self.changed.get_mut();
        let unit = unit.changed.into_inner();
        for (pk, before) in unit.messages {
            into.messages.entry(pk).or_insert(before);
        }
        into.projected.extend(unit.projected);
        for (pk, before) in unit.events {
            into.events.entry(pk).or_insert(before);
        }
        for (id, before) in unit.link_children {
            into.link_children.entry(id).or_insert(before);
        }
        into.sessions.extend(unit.sessions);
        into.whole.extend(unit.whole);
        into.remarked.extend(unit.remarked);
        into.inserted.extend(unit.inserted);
        into.reached.extend(unit.reached);
        for (session, key) in unit.repeated {
            into.repeat(session, key);
        }
        into.inserted_events.extend(unit.inserted_events);
        into.linked_sessions_changed |= unit.linked_sessions_changed;
    }

    /// Records a message before its row changes or is inserted, or one the
    /// transaction composed without changing its row: its parses may have
    /// changed, which its session's summaries read.
    pub(crate) fn message(&self, conn: &Connection, pk: i64) -> Result<()> {
        if self.unread {
            return Ok(());
        }
        if self.changed.borrow().messages.contains_key(&pk) {
            return Ok(());
        }
        let before = conn
            .prepare_cached(MessagePosition::SELECT)?
            .query_row([pk], MessagePosition::read)
            .optional()?;
        if let Some(before) = &before {
            self.session(before.session);
        }
        self.changed.borrow_mut().messages.insert(pk, before);
        Ok(())
    }

    /// Composition binds each destination after resolving aliases and supplying statements.
    /// A later binding replaces the first even if its row number changed.
    pub(crate) fn projected_message(&self, id: &str, entries: Vec<IndexEntry>) {
        if self.unread {
            return;
        }
        self.changed
            .borrow_mut()
            .projected
            .insert(id.to_owned(), entries.into_boxed_slice());
    }

    /// Records the activity time of a chain the transaction parsed.
    pub(crate) fn observed(&self, at: Option<i64>) {
        if let Some(at) = at {
            self.observed_at
                .set(Some(self.observed_at.get().map_or(at, |held| held.max(at))));
        }
    }

    /// Records that another input states the message shown at `key` of
    /// `session` as it is shown. Its row and lines stay as they are; the
    /// session's folds read which inputs state each message.
    pub(crate) fn repeated_message(&self, session: i64, key: Key) {
        if self.unread {
            return;
        }
        self.changed.borrow_mut().repeat(session, key);
    }

    /// Records a message new in this transaction.
    pub(crate) fn new_message(&self, pk: i64) {
        if self.unread {
            return;
        }
        self.changed.borrow_mut().messages.entry(pk).or_insert(None);
    }

    /// Records a message the transaction inserted at `key` of `session`,
    /// for a caller that knows its place: nothing is read back for it.
    pub(crate) fn inserted_message(&self, session: i64, key: Key) {
        if self.unread {
            return;
        }
        self.changed.borrow_mut().inserted.push((session, key));
    }

    /// Whether the rows a change reaches are recorded at all.
    pub(crate) fn records_rows(&self) -> bool {
        !self.unread
    }

    /// Records that a change reached `key` of `session`: a message there
    /// gained a second reply.
    pub(crate) fn reached(&self, session: i64, key: Key) {
        if self.unread {
            return;
        }
        self.changed.borrow_mut().reached.push((session, key));
    }

    /// Records an event the transaction inserted at `key` of `session`,
    /// for a caller that knows its place: nothing is read back for it.
    pub(crate) fn inserted_event(&self, session: i64, key: Key, path_marker: bool) {
        if self.unread {
            return;
        }
        self.changed
            .borrow_mut()
            .inserted_events
            .push((session, key, path_marker));
    }

    /// Records an event the transaction inserted.
    pub(crate) fn new_event(&self, pk: i64) {
        if self.unread {
            return;
        }
        self.changed.borrow_mut().events.entry(pk).or_insert(None);
    }

    /// A chosen statement can change in place. Its projection is recorded
    /// before that write, including in any earlier unit of this transaction.
    fn event_touched(&self, pk: i64) -> bool {
        self.changed.borrow().events.contains_key(&pk)
    }

    /// Records an event before its row changes or is deleted.
    pub(crate) fn event(&self, conn: &Connection, pk: i64) -> Result<()> {
        if self.unread {
            return Ok(());
        }
        if self.event_touched(pk) {
            return Ok(());
        }
        let before = event_position(conn, pk)?;
        if let Some(before) = &before {
            self.session(before.session);
        }
        self.changed.borrow_mut().events.insert(pk, before);
        Ok(())
    }

    /// Records the child of a link before the link changes or is inserted.
    pub(crate) fn link_child(&self, conn: &Connection, child: &str) -> Result<()> {
        if !self.changed.borrow().link_children.contains_key(child) {
            let before = crate::lineage::relation_identity(conn, child)?;
            self.changed
                .borrow_mut()
                .link_children
                .insert(child.to_owned(), before);
        }
        Ok(())
    }

    /// Advance once per transaction only when its visible relations or their
    /// stored order changed. Reading the same values again is a no-op.
    pub(crate) fn finish_links(&self, conn: &Connection) -> Result<()> {
        for (child, before) in &self.changed.borrow().link_children {
            if *before != crate::lineage::relation_identity(conn, child)? {
                let previous: i64 = conn.prepare_cached(
                    "SELECT coalesce((SELECT CAST(value AS INTEGER) FROM meta WHERE key='relationship_revision'),0)",
                )?.query_row([], |row| row.get(0))?;
                let next = previous.checked_add(1).ok_or_else(|| {
                    crate::StoreError::internal("relationship revision exhausted")
                })?;
                crate::meta_set(conn, "relationship_revision", next.to_string())?;
                break;
            }
        }
        Ok(())
    }

    /// Records a session composed whole: every summary of it is computed
    /// again from its first row, whatever its rows show of the change.
    pub(crate) fn whole_session(&self, pk: i64) {
        if self.unread {
            return;
        }
        self.changed.borrow_mut().whole.insert(pk);
    }

    /// Records that the transaction touched a session's rows or parses.
    pub(crate) fn session(&self, pk: i64) {
        if self.unread {
            return;
        }
        self.changed.borrow_mut().sessions.insert(pk);
    }

    /// Records that the marks of the session's repeated messages, and the
    /// order of a session that several lists give, are computed again
    /// although nothing shown need have changed
    /// ([`crate::writer::parses::ChangedNames::remarked`]).
    pub(crate) fn remarked(&self, pk: i64) {
        if self.unread {
            return;
        }
        self.changed.borrow_mut().remarked.insert(pk);
    }

    /// The session joined or left the transcript population. This affects
    /// logical grouping only if it is an endpoint of a structural link.
    pub(crate) fn transcript_membership_changed(&self, conn: &Connection, id: &str) -> Result<()> {
        let kinds = crate::query::fields::STRUCTURAL_KINDS;
        let linked = conn.exists(
            &format!(
                "SELECT EXISTS(SELECT 1 FROM session_link WHERE child_id=?1 AND kind IN ({kinds}))
                     OR EXISTS(SELECT 1 FROM session_link WHERE parent_id=?1 AND kind IN ({kinds}))"
            ),
            [id],
        )?;
        let mut changed = self.changed.borrow_mut();
        changed.linked_sessions_changed |= linked;
        Ok(())
    }

    pub(crate) fn linked_sessions_changed(&self) {
        self.changed.borrow_mut().linked_sessions_changed = true;
    }

    /// A result can change the count of a call in a different message: the
    /// messages holding the calls named `id` in `session` are recorded.
    pub(crate) fn call_result(&self, conn: &Connection, session: i64, id: &str) -> Result<()> {
        if self.unread {
            return Ok(());
        }
        let messages = conn
            .prepare_cached(
                "SELECT b.message_pk FROM tool_call t JOIN block b ON b.pk=t.call_block_pk
                 WHERE t.session_pk=?1 AND t.call_id=?2",
            )?
            .query_map(params![session, id], |row| row.get::<_, i64>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        for message in messages {
            self.message(conn, message)?;
        }
        Ok(())
    }

    /// Ends the transaction's part in the sessions' summaries: each session
    /// it touched takes `counter` as the change of its own rows and is
    /// marked pending from the earliest row key its changes reached, before or
    /// after them. A session composed whole is pending from the start. A reply
    /// that arrives, goes or moves can change whether its parent is a
    /// branch point, so the parent's key is reached too when the parent
    /// has more than one reply or the reply existed before.
    pub(crate) fn mark_pending(&self, conn: &Connection, counter: i64) -> Result<()> {
        let mut changed = self.changed.borrow_mut();
        if changed.linked_sessions_changed {
            crate::meta_set(
                conn,
                crate::read::session_counts::LINKS_REVISION,
                counter.to_string(),
            )?;
        }
        if self.unread || crate::summary::unread_fill::running(conn)? {
            return Ok(());
        }
        let mut reach: BTreeMap<i64, Key> = BTreeMap::new();
        let mut duplicates = BTreeSet::new();
        let mut active_path = BTreeMap::<i64, PathChange>::new();
        let mut walked_through = BTreeSet::<String>::new();
        let lower_bound = |bounds: &mut BTreeMap<i64, Key>, session, key| {
            let held = bounds.entry(session).or_insert_with(Key::past_every_row);
            if key < *held {
                *held = key;
            }
        };
        let mut lower = |session, key| lower_bound(&mut reach, session, key);
        for &session in changed
            .sessions
            .iter()
            .chain(&changed.whole)
            .chain(changed.repeated.keys())
        {
            lower(session, Key::past_every_row());
        }
        for &session in &changed.remarked {
            duplicates.insert(session);
            lower(session, Key::past_every_row());
        }
        for &session in &changed.whole {
            lower(session, Key::start());
        }
        let mut message_now = conn.prepare_cached(MessagePosition::SELECT)?;
        let mut parent = conn.prepare_cached(
            "SELECT p.session_order, p.id,
                    (SELECT count(*) FROM (SELECT 1 FROM message c INDEXED BY message_parent
                                           WHERE c.session_pk = ?1 AND c.parent_id = ?2
                                             AND c.duplicate_of IS NULL LIMIT 2))
             FROM message p WHERE p.id = ?2 AND p.session_pk = ?1",
        )?;
        let mut parent_of = |session: i64, id: &str, existed: bool| -> Result<Option<Key>> {
            Ok(parent
                .query_row(params![session, id], |row| {
                    <(Vec<u8>, String, i64)>::try_from(row)
                })
                .optional()?
                .filter(|(_, _, replies)| existed || *replies > 1)
                .map(|(order, id, _)| Key::message(&order, &id)))
        };
        for (&pk, before) in &changed.messages {
            let after = message_now
                .query_row([pk], MessagePosition::read)
                .optional()?;
            let old_parent = before.as_ref().map(MessagePosition::parent);
            let new_parent = after.as_ref().map(MessagePosition::parent);
            let before_id = before.as_ref().and_then(|b| b.key.message_id());
            let after_id = after.as_ref().and_then(|m| m.key.message_id());
            // A Hermes marker leaves a snapshot-only message unclassified.
            // Equal bodies and unchanged parents can still switch source.
            if old_parent != new_parent
                || before_id != after_id
                || before.as_ref().map(|m| m.statement) != after.as_ref().map(|m| m.statement)
            {
                if before.is_none() {
                    if let Some((session, _)) = new_parent {
                        active_path.entry(session).or_default().insert_message();
                    }
                } else {
                    for (session, _) in old_parent.into_iter().chain(new_parent) {
                        active_path.insert(session, PathChange::Walk);
                    }
                }
            }
            // Another session's walk reads a row by its ID: a row that
            // arrives, goes, moves, takes another parent or another name.
            if old_parent != new_parent || before_id != after_id {
                for id in before_id.into_iter().chain(after_id) {
                    walked_through.insert(id.to_owned());
                }
            }
            if let Some(before) = before {
                duplicates.insert(before.session);
                lower(before.session, before.key.clone());
                if let Some(id) = &before.parent
                    && let Some(key) = parent_of(before.session, id, true)?
                {
                    lower(before.session, key);
                }
            }
            if let Some(MessagePosition {
                session,
                parent,
                key,
                ..
            }) = after
            {
                duplicates.insert(session);
                lower(session, key);
                if let Some(parent) = parent
                    && let Some(key) = parent_of(session, &parent, before.is_some())?
                {
                    lower(session, key);
                }
            }
        }
        // An inserted message had no parent before: its session's
        // duplicates and active path are computed again, as for a message
        // found new above.
        for (session, key) in &changed.inserted {
            duplicates.insert(*session);
            active_path.entry(*session).or_default().insert_message();
            lower(*session, key.clone());
            if let Some(id) = key.message_id() {
                walked_through.insert(id.to_owned());
            }
        }
        // Another session's path that read one of these messages outside
        // its own rows, or ended where one now arrives, is walked again.
        for id in &walked_through {
            for session in crate::summary::path_read_elsewhere(conn, id)? {
                active_path.insert(session, PathChange::Walk);
                lower(session, Key::past_every_row());
            }
        }
        for (session, key) in &changed.reached {
            lower(*session, key.clone());
        }
        for (session, key, path_marker) in &changed.inserted_events {
            lower(*session, key.clone());
            if *path_marker {
                active_path
                    .entry(*session)
                    .or_default()
                    .insert_marker(key.id());
            }
        }
        for (&pk, before) in &changed.events {
            let after = event_position(conn, pk)?;
            for position in before.iter().chain(&after) {
                lower(position.session, position.key.clone());
                if position.path_marker {
                    active_path.insert(position.session, PathChange::Walk);
                }
            }
        }
        // Visibility can reach a call in an already visited session, or
        // one whose transcript did not change. Accumulate all fold bounds
        // before marking each session once.
        let mut folds = BTreeMap::new();
        let mut stamp =
            conn.prepare_cached("UPDATE session SET commit_number = ?2 WHERE pk = ?1")?;
        for (session, from) in reach {
            if stamp.execute(params![session, counter])? == 0 {
                continue; // Composition withdrew the session.
            }
            crate::summary::publish_transcript(
                conn,
                session,
                from,
                duplicates.contains(&session),
                active_path.remove(&session),
                &mut changed.projected,
                |pk, key| lower_bound(&mut folds, pk, key),
            )?;
        }
        for (session, from) in folds {
            let from = match changed.repeated.remove(&session) {
                Some(repeated) => from.min(repeated),
                None => from,
            };
            crate::summary::mark(conn, session, &from, self.observed_at.get())?;
        }
        Ok(())
    }
}
