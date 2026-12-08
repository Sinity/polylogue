//! Events. An event's row carries the statement it is shown from: the
//! input, chain, byte range, kind, time, hash and content piece on the row
//! are that statement's. Every other statement of the same event is a row
//! of `event_other_parse`. A stored statement is on exactly one of the two,
//! and which one sits on the row is what composition chooses
//! ([`compose::value`]), so it does not depend on the order the statements
//! arrived in.
//!
//! A step's event that no chain has stated goes straight onto a new row. One
//! its own chain stated before is compared with that statement where it is
//! stored and written only where it differs. Any other is put beside the
//! row, and the event is composed again from all its statements.

use super::*;
use crate::content::ContentPiece;
use crate::row_keys::Keyed;
use crate::writer::marks;

/// The shown event IDs one page of a composition reads the statements of,
/// at least: the IDs a row and its statements name are never split.
static EVENTS_PER_PAGE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1024);

/// Pages of `events` IDs, so that tests cross page boundaries.
#[cfg(test)]
pub(crate) fn set_events_per_page(events: usize) {
    EVENTS_PER_PAGE.store(events, std::sync::atomic::Ordering::Relaxed);
}

/// The IDs a statement ties together: the ID its event is shown under, its
/// stated ID and the ID of the row that carries it. A page holds every ID
/// of a group or none, so a row and every statement naming it are composed
/// together.
#[derive(Default)]
struct IdGroups {
    parent: HashMap<String, String>,
}

impl IdGroups {
    fn root(&mut self, id: &str) -> String {
        let mut at = id.to_owned();
        while let Some(up) = self.parent.get(&at).filter(|up| **up != at) {
            at = up.clone();
        }
        // Every ID on the way now points at the root.
        let mut on = id.to_owned();
        while on != at {
            let up = self.parent.insert(on, at.clone()).expect("on the way");
            on = up;
        }
        at
    }

    fn join(&mut self, ids: &[&str]) {
        for id in ids {
            self.parent
                .entry((*id).to_owned())
                .or_insert_with(|| (*id).to_owned());
        }
        let first = self.root(ids[0]);
        for id in &ids[1..] {
            let root = self.root(id);
            if root != first {
                let (low, high) = if root < first {
                    (root, first.clone())
                } else {
                    (first.clone(), root)
                };
                self.parent.insert(high, low);
            }
        }
    }

    /// The groups' IDs in pages of at least `events` IDs each, a group
    /// whole on one page.
    fn pages(mut self, events: usize) -> Vec<Vec<String>> {
        let ids: Vec<String> = self.parent.keys().cloned().collect();
        let mut groups = BTreeMap::<String, Vec<String>>::new();
        for id in ids {
            let root = self.root(&id);
            groups.entry(root).or_default().push(id);
        }
        let mut pages = Vec::new();
        let mut page = Vec::new();
        for (_, mut group) in groups {
            group.sort();
            page.append(&mut group);
            if page.len() >= events.max(1) {
                pages.push(std::mem::take(&mut page));
            }
        }
        if !page.is_empty() {
            pages.push(page);
        }
        pages
    }
}

/// What an event's row shows besides its statement.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ShownEvent {
    pub pk: i64,
    pub id: String,
    pub session_pk: Option<i64>,
    pub position: i64,
    pub after: Option<String>,
    pub order: Option<Vec<u8>>,
}

/// One chain's statement of an event, with the row that carries it when it
/// is the one the event is shown from.
#[derive(Debug, Clone)]
pub(crate) struct EventStatement {
    pub row: Option<ShownEvent>,
    pub input_pk: i64,
    pub input: String,
    pub chain: i64,
    /// The event, its session and the message it follows as the chain names
    /// them.
    pub id: String,
    pub session: Option<String>,
    pub after: Option<String>,
    pub route: Route,
    /// Its place in its input; negative when the statement gives none.
    pub position: i64,
    pub start: Option<i64>,
    pub length: Option<i64>,
    pub kind: String,
    pub at: Option<i64>,
    pub hash: Vec<u8>,
    pub imported: String,
    /// Its fields, then its data.
    pub piece: ContentPiece,
}

impl EventStatement {
    fn of(&self, input_pk: i64, chain: i64) -> bool {
        self.input_pk == input_pk && self.chain == chain
    }

    /// Whether both say the same of the event, wherever each is stored.
    /// What it says, wherever its content is stored.
    pub(crate) fn said(&self) -> super::messages::Said {
        let said = format!(
            "{:?}",
            (
                &self.session,
                &self.after,
                self.route,
                self.position,
                self.start,
                self.length,
                &self.kind,
                self.at,
                &self.hash,
                &self.imported,
            )
        );
        blake3::hash(said.as_bytes()).into()
    }

    fn says_the_same(&self, other: &Self) -> bool {
        (
            &self.session,
            &self.after,
            self.route,
            self.position,
            self.start,
            self.length,
            &self.kind,
            self.at,
            &self.hash,
            &self.imported,
            self.piece,
        ) == (
            &other.session,
            &other.after,
            other.route,
            other.position,
            other.start,
            other.length,
            &other.kind,
            other.at,
            &other.hash,
            &other.imported,
            other.piece,
        )
    }
}

/// The statement an event row carries, then what the row shows.
macro_rules! row_columns {
    () => {
        "e.input_pk,i.id,e.source_chain,coalesce(e.stated_id,e.id),
    coalesce(e.stated_session,s.id),coalesce(e.stated_after,e.after_message_id),e.route,
    coalesce(e.stated_position,e.position),e.source_start,e.source_length,e.kind,e.at,e.hash,
    coalesce(e.imported_sources,'[]'),e.content_group,e.content_start,e.content_length,e.data_length,
    e.pk,e.id,e.session_pk,e.position,e.after_message_id,e.session_order"
    };
}
macro_rules! row_tables {
    () => {
        "event e JOIN input_key i ON i.pk=e.input_pk LEFT JOIN session s ON s.pk=e.session_pk"
    };
}
/// The statements on event rows: a condition on `e` follows.
const ON_ROW: &str = concat!(row_columns!(), " FROM ", row_tables!());

/// A statement beside its event's row, in the columns of [`ON_ROW`].
const BESIDE: &str = "o.input_pk,i.id,o.chain,o.event_id,o.session_id,o.after_message_id,o.route,
    o.position,o.source_start,o.source_length,o.kind,o.at,o.hash,o.imported_sources,
    o.content_group,o.content_start,o.content_length,o.data_length,
    NULL,NULL,NULL,NULL,NULL,NULL
 FROM event_other_parse o JOIN input_key i ON i.pk=o.input_pk";

fn statement(r: &rusqlite::Row<'_>) -> rusqlite::Result<EventStatement> {
    let row = match r.get::<_, Option<i64>>(18)? {
        Some(pk) => Some(ShownEvent {
            pk,
            id: r.get(19)?,
            session_pk: r.get(20)?,
            position: r.get(21)?,
            after: r.get(22)?,
            order: r.get(23)?,
        }),
        None => None,
    };
    Ok(EventStatement {
        row,
        input_pk: r.get(0)?,
        input: r.get(1)?,
        chain: r.get(2)?,
        id: r.get(3)?,
        session: r.get(4)?,
        after: r.get(5)?,
        route: r.name(6)?,
        position: r.get(7)?,
        start: r.get(8)?,
        length: r.get(9)?,
        kind: r.get(10)?,
        at: r.get(11)?,
        hash: r.get(12)?,
        imported: r.get(13)?,
        piece: ContentPiece::of(r, 14)?,
    })
}

fn statements(
    conn: &Connection,
    sql: &str,
    params: impl rusqlite::Params,
    into: &mut Vec<EventStatement>,
) -> Result<()> {
    let mut query = conn.prepare_cached(sql)?;
    for found in query.query_map(params, statement)? {
        into.push(found?);
    }
    Ok(())
}

/// The statements made under one stated event ID, and the row of the event
/// shown under that ID when there is one (it may carry a statement made
/// under another ID).
#[derive(Default)]
pub(crate) struct Stated {
    pub statements: Vec<EventStatement>,
    pub shown: Option<i64>,
}

/// Every statement of the stated ID `id`. `writes` is set on the connection
/// that writes the index, which sees its open transaction's rows.
pub(crate) fn stated(conn: &Connection, id: &str, writes: bool) -> Result<Stated> {
    Ok(
        stated_each(conn, std::slice::from_ref(&id.to_owned()), writes)?
            .remove(id)
            .unwrap_or_default(),
    )
}

/// Every statement of each of the stated IDs `ids`, read together: an ID
/// nothing states has no entry.
/// What the writer finds event statements by: a chain, a stated session,
/// stated IDs or the keys of the rows shown under them, each for the
/// statements on rows and for those beside them.
const ROWS_OF_CHAIN: &str = "e.input_pk=?1 AND e.source_chain=?2";
const BESIDE_OF_CHAIN: &str = "o.input_pk=?1 AND o.chain=?2";
const ROWS_SHOWN_IN_THEIR_STATED_SESSION: &str =
    "e.session_pk=(SELECT pk FROM session WHERE id=?1) AND e.stated_session IS NULL";
const ROWS_STATED_IN_ANOTHER_SESSION: &str = "e.stated_session=?1";
const BESIDE_OF_SESSION: &str = "o.session_id=?1";
const ROWS_WITH_KEYS: &str = "e.pk IN (SELECT value FROM json_each(?1))";
const ROWS_STATED_UNDER: &str =
    "e.stated_id IS NOT NULL AND e.stated_id IN (SELECT value FROM json_each(?1))";
const BESIDE_STATED_UNDER: &str = "o.event_id IN (SELECT value FROM json_each(?1))";

/// Every statement the writer reads event statements with, for the test of
/// their plans.
#[cfg(test)]
pub(crate) fn statement_reads() -> Vec<String> {
    let rows = [
        ROWS_OF_CHAIN,
        ROWS_SHOWN_IN_THEIR_STATED_SESSION,
        ROWS_STATED_IN_ANOTHER_SESSION,
        ROWS_WITH_KEYS,
        ROWS_STATED_UNDER,
    ]
    .map(|found_by| format!("SELECT {ON_ROW} WHERE {found_by}"));
    let beside = [BESIDE_OF_CHAIN, BESIDE_OF_SESSION, BESIDE_STATED_UNDER]
        .map(|found_by| format!("SELECT {BESIDE} WHERE {found_by}"));
    rows.into_iter().chain(beside).collect()
}

fn stated_each(conn: &Connection, ids: &[String], writes: bool) -> Result<HashMap<String, Stated>> {
    let mut found = HashMap::<String, Stated>::new();
    if ids.is_empty() {
        return Ok(found);
    }
    let wanted: Vec<&[u8]> = ids.iter().map(String::as_bytes).collect();
    let rows = if writes {
        crate::row_keys::written(conn, Keyed::Event, &wanted)?
    } else {
        crate::row_keys::read(conn, Keyed::Event, &wanted)?
    };
    let rows: Vec<i64> = rows.into_values().flatten().collect();
    if !rows.is_empty() {
        let mut query = conn.prepare_cached(&format!(
            "SELECT {}, e.stated_id IS NULL FROM {} WHERE {ROWS_WITH_KEYS}",
            row_columns!(),
            row_tables!(),
        ))?;
        let mut rows = query.query([serde_json::to_string(&rows)?])?;
        while let Some(row) = rows.next()? {
            let shown = found.entry(row.get(19)?).or_default();
            shown.shown = Some(row.get(18)?);
            if row.get::<_, bool>(24)? {
                shown.statements.push(statement(row)?);
            }
        }
    }
    let list = serde_json::to_string(ids)?;
    let mut others = Vec::new();
    statements(
        conn,
        &format!("SELECT {ON_ROW} WHERE {ROWS_STATED_UNDER}"),
        [&list],
        &mut others,
    )?;
    statements(
        conn,
        &format!("SELECT {BESIDE} WHERE {BESIDE_STATED_UNDER}"),
        [&list],
        &mut others,
    )?;
    for statement in others {
        found
            .entry(statement.id.clone())
            .or_default()
            .statements
            .push(statement);
    }
    Ok(found)
}

/// Every event statement a chain makes.
fn of_chain(conn: &Connection, input_pk: i64, chain: i64) -> Result<Vec<EventStatement>> {
    let mut found = Vec::new();
    statements(
        conn,
        &format!("SELECT {ON_ROW} WHERE {ROWS_OF_CHAIN}"),
        params![input_pk, chain],
        &mut found,
    )?;
    statements(
        conn,
        &format!("SELECT {BESIDE} WHERE {BESIDE_OF_CHAIN}"),
        params![input_pk, chain],
        &mut found,
    )?;
    Ok(found)
}

/// Visits every event statement made under the stated session ID
/// `session`, one at a time: a session's statements are never held at once.
fn each_of_session(
    conn: &Connection,
    session: &str,
    visit: impl FnMut(EventStatement) -> Result<()>,
) -> Result<()> {
    each(
        conn,
        &[
            format!("SELECT {ON_ROW} WHERE {ROWS_SHOWN_IN_THEIR_STATED_SESSION}"),
            format!("SELECT {ON_ROW} WHERE {ROWS_STATED_IN_ANOTHER_SESSION}"),
            format!("SELECT {BESIDE} WHERE {BESIDE_OF_SESSION}"),
        ],
        session,
        visit,
    )
}

fn each(
    conn: &Connection,
    reads: &[String],
    param: impl rusqlite::ToSql,
    mut visit: impl FnMut(EventStatement) -> Result<()>,
) -> Result<()> {
    for sql in reads {
        let mut query = conn.prepare_cached(sql)?;
        let mut rows = query.query([&param])?;
        while let Some(row) = rows.next()? {
            visit(statement(row)?)?;
        }
    }
    Ok(())
}

fn put_beside(tx: &Connection, statement: &EventStatement) -> Result<()> {
    tx.prepare_cached(
        "INSERT INTO event_other_parse(input_pk,chain,event_id,session_id,route,position,source_start,
             source_length,after_message_id,kind,at,hash,imported_sources,
             content_group,content_start,content_length,data_length)
         VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17)
         ON CONFLICT(input_pk,chain,event_id) DO UPDATE SET session_id=excluded.session_id,route=excluded.route,
             position=excluded.position,source_start=excluded.source_start,source_length=excluded.source_length,
             after_message_id=excluded.after_message_id,kind=excluded.kind,at=excluded.at,hash=excluded.hash,
             imported_sources=excluded.imported_sources,
             content_group=excluded.content_group,content_start=excluded.content_start,
             content_length=excluded.content_length,data_length=excluded.data_length",
    )?
    .execute(params![
        statement.input_pk,
        statement.chain,
        statement.id,
        statement.session,
        statement.route.as_str(),
        statement.position,
        statement.start,
        statement.length,
        statement.after,
        statement.kind,
        statement.at,
        statement.hash,
        statement.imported,
        statement.piece.group,
        statement.piece.start,
        statement.piece.length,
        statement.piece.data_length,
    ])?;
    Ok(())
}

fn take_from_beside(tx: &Connection, statement: &EventStatement) -> Result<()> {
    tx.prepare_cached(
        "DELETE FROM event_other_parse WHERE input_pk=?1 AND chain=?2 AND event_id=?3",
    )?
    .execute(params![statement.input_pk, statement.chain, statement.id])?;
    Ok(())
}

/// The place of the statement a shown message shows in its input.
fn message_position(tx: &Connection, message: &str) -> Result<Option<i64>> {
    tx.scalar_optional("SELECT position FROM message WHERE id=?1", [message])
}

/// The order time a shown message's row is placed by.
fn message_order_time(tx: &Connection, message: &str) -> Result<Option<i64>> {
    let order: Option<Vec<u8>> =
        tx.scalar_optional("SELECT session_order FROM message WHERE id=?1", [message])?;
    Ok(order.and_then(|order| crate::encoding::order_time_of(&order)))
}

/// Writing event rows: by a step that states events, and by composition.
pub(crate) struct EventRows<'a, 'c> {
    pub tx: &'c Connection,
    pub changes: &'a ChangeSummary,
    pub counter: i64,
    pub ids: &'a mut Identities<'c>,
    /// Session rows by shown ID, created as needed.
    pub sessions: &'a mut BTreeMap<String, i64>,
}

/// Where a statement's event is shown.
struct Placement {
    session: Option<(String, i64)>,
    after: Option<String>,
    position: i64,
    order: Option<Vec<u8>>,
}

impl EventRows<'_, '_> {
    fn session_row(&mut self, session: &str) -> Result<i64> {
        if let Some(pk) = self.sessions.get(session) {
            return Ok(*pk);
        }
        let pk = match session_pk(self.tx, session)? {
            Some(pk) => pk,
            None => insert_session(self.tx, session, self.counter)?,
        };
        self.sessions.insert(session.to_owned(), pk);
        Ok(pk)
    }

    /// The ID a statement's event is shown under. An event of a copy, or
    /// one following a copy's message, named by its content, takes the name
    /// its content has in the session it is shown in; `event` reads it.
    fn shown_id(
        &mut self,
        statement: &EventStatement,
        event: impl FnOnce() -> Result<Event>,
    ) -> Result<String> {
        let Some(session) = &statement.session else {
            return Ok(statement.id.clone());
        };
        if self
            .ids
            .moved_event(session, statement.after.as_deref())?
            .is_none()
        {
            return Ok(statement.id.clone());
        }
        Ok(self.ids.event(&event()?, &statement.id)?.1)
    }

    fn placement(&mut self, statement: &EventStatement) -> Result<Placement> {
        let session = match &statement.session {
            Some(stated) => {
                let shown = self.ids.session(stated)?;
                let pk = self.session_row(&shown)?;
                Some((shown, pk))
            }
            None => None,
        };
        let after = match (&session, statement.after.as_deref()) {
            (Some((shown, _)), Some(after)) => Some(self.ids.named_in(shown, after)?),
            (None, after) => after.map(str::to_owned),
            (_, None) => None,
        };
        let position = if statement.position >= 0 {
            statement.position
        } else {
            match &after {
                Some(after) => message_position(self.tx, after)?.unwrap_or(0),
                None => 0,
            }
        };
        // An event without a time of its own takes the order time of the
        // message it follows, as a message without one takes the time of
        // the one before it: it stays in its place, and one appended to a
        // long session changes the session from its end, not its start.
        let order_time = match (statement.at, &after) {
            (Some(at), _) => Some(at),
            (None, Some(after)) => message_order_time(self.tx, after)?,
            (None, None) => None,
        };
        let order = session.as_ref().map(|_| {
            crate::encoding::message_order_key(
                order_time,
                &statement.input,
                position,
                statement.start.unwrap_or(0),
            )
        });
        Ok(Placement {
            session,
            after,
            position,
            order,
        })
    }

    /// Whether `row` shows `statement` where the statement places its event.
    fn shows(&mut self, row: &ShownEvent, id: &str, statement: &EventStatement) -> Result<bool> {
        let placed = self.placement(statement)?;
        Ok(row.id == id
            && row.session_pk == placed.session.as_ref().map(|(_, pk)| *pk)
            && row.position == placed.position
            && row.after == placed.after
            && row.order == placed.order)
    }

    /// Makes the event shown under `id` show `statement`: on the row `pk`
    /// when it has one, else on a new one. `time` is the statement's time
    /// with its precision.
    fn show(
        &mut self,
        pk: Option<i64>,
        id: &str,
        statement: &EventStatement,
        time: &crate::encoding::TimeColumns,
    ) -> Result<()> {
        let placed = self.placement(statement)?;
        let session_pk = placed.session.as_ref().map(|(_, pk)| *pk);
        let stated_session = match (&statement.session, &placed.session) {
            (Some(stated), Some((shown, _))) if stated != shown => Some(stated.as_str()),
            _ => None,
        };
        let key: &dyn rusqlite::ToSql = match &pk {
            Some(pk) => pk,
            None => &id,
        };
        let values = params![
            key,
            session_pk,
            placed.position,
            placed.after,
            statement.kind,
            time.at,
            time.until,
            time.precision_name(),
            statement.input_pk,
            statement.chain,
            statement.start,
            statement.length,
            statement.piece.group,
            statement.piece.start,
            statement.piece.length,
            statement.piece.data_length,
            placed.order,
            statement.route.as_str(),
            statement.hash,
            (statement.imported != "[]").then_some(statement.imported.as_str()),
            (statement.id != id).then_some(statement.id.as_str()),
            stated_session,
            (statement.position != placed.position).then_some(statement.position),
            (statement.after != placed.after)
                .then_some(statement.after.as_deref())
                .flatten(),
        ];
        match pk {
            Some(pk) => {
                self.changes.event(self.tx, pk)?;
                self.tx
                    .prepare_cached(
                        "UPDATE event SET session_pk=?2,position=?3,after_message_id=?4,kind=?5,at=?6,
                             at_until=?7,at_precision=?8,input_pk=?9,source_chain=?10,source_start=?11,
                             source_length=?12,content_group=?13,content_start=?14,content_length=?15,
                             data_length=?16,session_order=?17,route=?18,hash=?19,imported_sources=?20,
                             stated_id=?21,stated_session=?22,stated_position=?23,stated_after=?24
                         WHERE pk=?1",
                    )?
                    .execute(values)?;
            }
            None => {
                self.tx
                    .prepare_cached(
                        "INSERT INTO event(id,session_pk,position,after_message_id,kind,at,at_until,
                             at_precision,input_pk,source_chain,source_start,source_length,content_group,
                             content_start,content_length,data_length,session_order,route,hash,
                             imported_sources,stated_id,stated_session,stated_position,stated_after)
                         VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,
                             ?21,?22,?23,?24)",
                    )?
                    .execute(values)?;
                match (session_pk, &placed.order) {
                    (Some(session), Some(order)) => self.changes.inserted_event(
                        session,
                        crate::summary::Key::event(order, id),
                        crate::summary::is_path_marker(&statement.kind),
                    ),
                    _ => self.changes.new_event(self.tx.last_insert_rowid()),
                }
            }
        }
        if let Some(session) = session_pk {
            self.changes.session(session);
        }
        Ok(())
    }

    /// Whether the session `statement` states its event in is marked, or
    /// named whole by this unit: what is stated of it waits beside its rows.
    fn frozen(
        &mut self,
        marked: &mut marks::Marks,
        statement: &EventStatement,
        touched: &ChangedNames,
    ) -> Result<bool> {
        let Some(session) = &statement.session else {
            return Ok(false);
        };
        Ok(marked.of(self.tx, session, &touched.whole)?
            || marked.of(self.tx, &self.ids.session(session)?, &touched.whole)?)
    }

    /// Removes the row of an event no statement states any more.
    fn remove(&mut self, pk: i64) -> Result<()> {
        self.changes.event(self.tx, pk)?;
        self.tx
            .prepare_cached("DELETE FROM event WHERE pk=?1")?
            .execute([pk])?;
        Ok(())
    }
}

/// The whole stored piece: an event's fields, then its data.
fn whole(piece: ContentPiece) -> crate::content::ContentRange {
    crate::content::ContentRange {
        group: piece.group,
        start: piece.start,
        length: piece.length + piece.data_length.unwrap_or(0),
    }
}

/// Names an event for composition after a statement of it changed: by
/// itself when the statement is its chain's appended one, no other chain
/// states the event (`others`) and only its stated ID can name it; with
/// its whole session otherwise.
fn touch(
    ids: &mut Identities<'_>,
    statement: &EventStatement,
    others: bool,
    touched: &mut ChangedNames,
) -> Result<()> {
    touched.events.insert(statement.id.clone());
    if let Some(session) = &statement.session {
        let shown = ids.session(session)?;
        let renamed = shown != *session
            || match &statement.after {
                Some(after) => ids.named_in(&shown, after)? != *after,
                None => false,
            };
        if others || renamed || !ids.copies(&shown)?.is_empty() {
            touched.whole.insert(shown);
            touched.whole.insert(session.clone());
        }
        touched.sessions.insert(session.clone());
    }
    Ok(())
}

/// The statement `chain` of `input_pk` makes among `found`: the one beside
/// the row while a changed statement waits there, and one on a row whose ID
/// is in `withdrawn` ([`marks::withdrawn_of_chain`]) no longer.
fn own_statement<'a>(
    found: &'a Stated,
    input_pk: i64,
    chain: i64,
    withdrawn: &HashSet<String>,
) -> Option<&'a EventStatement> {
    let mut own = found
        .statements
        .iter()
        .filter(|held| held.of(input_pk, chain));
    let first = own.next()?;
    let second = own.next();
    match (first.row.is_some(), second) {
        (true, Some(second)) => Some(second),
        (true, None) if withdrawn.contains(&first.id) => None,
        _ => Some(first),
    }
}

/// Writes the events a parse step states.
pub(in crate::writer) fn write(
    tx: &Connection,
    chain: &parses::Chain<'_>,
    step: &ParsePart,
    groups: &mut crate::content::StoredGroupRows<'_>,
    touched: &mut ChangedNames,
) -> Result<()> {
    if step.output.events.is_empty() {
        return Ok(());
    }
    let stated_ids = step.event_identities(chain.input, chain.chain)?;
    // What is stored under the step's IDs, read once. An ID the step states
    // a second time, or one an earlier event of the step is now shown
    // under, is read again after that write: a copy's event named by its
    // content takes the ID it has in the session that records the copy,
    // which a later event of the step can state itself.
    let mut stored = stated_each(tx, &stated_ids, true)?;
    let mut met = std::collections::HashSet::new();
    let mut shown_here = std::collections::HashSet::<String>::new();
    let mut reader = crate::content::Reader::with_group_cache();
    let mut decoded = None;
    let mut ids = Identities::new(tx);
    let mut sessions = BTreeMap::new();
    let mut gone = marks::withdrawn_of_chain(tx, marks::Kind::Event, chain.input_pk, chain.chain)?;
    let mut marked = marks::Marks::default();
    let mut rows = EventRows {
        tx,
        changes: chain.changes,
        counter: touched.counter,
        ids: &mut ids,
        sessions: &mut sessions,
    };
    for (i, (event, prepared)) in step
        .output
        .events
        .iter()
        .zip(&step.prepared.events)
        .enumerate()
    {
        let id = &stated_ids[i];
        // The first statement of an event since its chain's replacement
        // began stands for the new parse alone.
        let replaces = touched
            .replaced
            .get(&(chain.input_pk, chain.chain))
            .is_some_and(|restated| !restated.events.contains_key(id));
        let imported = step.output.imported_events.get(&i);
        let position = step
            .order_from
            .map(|n| n as i64)
            .or(imported
                .is_none()
                .then_some(event.range)
                .flatten()
                .map(|r| r.0 as i64))
            .or(step
                .repeats_whole_conversations
                .then_some(step.start as i64))
            .unwrap_or(-1);
        let range = if imported.is_some() {
            (step.start, step.parsed_upto)
        } else {
            event.range.unwrap_or((step.start, step.parsed_upto))
        };
        let found = if met.insert(id.as_str()) && !shown_here.contains(id) {
            stored.remove(id).unwrap_or_default()
        } else {
            stated(tx, id, true)?
        };
        let own = own_statement(&found, chain.input_pk, chain.chain, &gone);
        if replaces {
            touched
                .replaced
                .get_mut(&(chain.input_pk, chain.chain))
                .expect("a replacement")
                .events
                .insert(id.clone(), own.map(EventStatement::said));
        }
        let mut sources = imported
            .map(|identity| identity.sources.clone())
            .unwrap_or_default();
        let fields_length = prepared.fields_length as i64;
        let data_length = prepared.data_length() as i64;
        // The chain's earlier statement of this value keeps its stored
        // piece when the bytes are the same. A statement the chain makes
        // again in the same parse keeps the imported sources of both when
        // the event's fields are the same.
        let mut piece = None;
        if let Some(own) = own
            && own.hash == prepared.hash
            && own.piece.length == fields_length
        {
            // The step's pieces lie in its groups in order: the group
            // decoded for the piece before serves this one.
            let place = prepared.content;
            if decoded
                .as_ref()
                .is_none_or(|(group, _): &(usize, Vec<u8>)| *group != place.group)
            {
                decoded = Some((
                    place.group,
                    crate::content::decode(&step.prepared.content.get(place.group)?.body)?,
                ));
            }
            let incoming = decoded
                .as_ref()
                .and_then(|(_, bytes)| {
                    bytes.get(place.start as usize..(place.start + place.length) as usize)
                })
                .ok_or_else(|| StoreError::internal("a prepared piece lies outside its group"))?;
            let held = reader.bytes(tx, whole(own.piece))?;
            let fields = fields_length as usize;
            if !replaces && held.get(..fields) == incoming.get(..fields) {
                sources.extend(serde_json::from_str::<
                    Vec<polylogue_model::bundle::StatedSource>,
                >(&own.imported)?);
            }
            if held == incoming {
                piece = Some(own.piece);
            }
        }
        sources.sort();
        sources.dedup();
        let piece = match piece {
            Some(piece) => piece,
            None => {
                let content = groups.place(tx, prepared.content)?;
                ContentPiece {
                    group: content.group,
                    start: content.start,
                    length: fields_length,
                    data_length: Some(data_length),
                }
            }
        };
        let statement = EventStatement {
            row: own.and_then(|own| own.row.clone()),
            input_pk: chain.input_pk,
            input: chain.input.to_owned(),
            chain: chain.chain,
            id: id.clone(),
            session: event.session.as_ref().map(ToString::to_string),
            after: event.after.as_ref().map(ToString::to_string),
            route: chain.route,
            position,
            start: Some(range.0 as i64),
            length: Some(range.1 as i64 - range.0 as i64),
            kind: event.kind.clone(),
            at: event.at.map(Timestamp::unix_ms),
            hash: prepared.hash.to_vec(),
            imported: serde_json::to_string(&sources)?,
            piece,
        };
        let time = crate::encoding::TimeColumns::of(event.at, event.time_accuracy());
        // The event as its content names it: with its data, which the step
        // keeps packed.
        let with_data = || -> Result<Event> {
            let mut event = event.clone();
            if !step.output.stored_event_fields.contains_key(&i) {
                event.data = step.prepared.event_data(i)?;
            }
            Ok(event)
        };
        match own {
            Some(own) if own.says_the_same(&statement) => {}
            Some(own) => {
                let others = found
                    .statements
                    .iter()
                    .any(|other| !other.of(chain.input_pk, chain.chain));
                touch(rows.ids, own, others, touched)?;
                touch(rows.ids, &statement, others, touched)?;
                // A chain's own restatement of an event no other chain
                // states, in a session that is not marked, is shown at
                // once; any other waits beside the row, which keeps the
                // statement it carries until composition takes it.
                let marking = rows.frozen(&mut marked, own, touched)?
                    || rows.frozen(&mut marked, &statement, touched)?;
                match &own.row {
                    Some(row) if !marking => {
                        if own.piece.group != piece.group {
                            touched.released_groups.insert(own.piece.group);
                        }
                        rows.show(Some(row.pk), &row.id, &statement, &time)?;
                    }
                    Some(_) => {
                        put_beside(tx, &statement)?;
                        marks::withdraw(
                            tx,
                            marks::Kind::Event,
                            (chain.input_pk, chain.chain),
                            id,
                            own.session.as_deref(),
                        )?;
                        gone.insert(id.clone());
                    }
                    None => {
                        if own.piece.group != piece.group {
                            touched.released_groups.insert(own.piece.group);
                        }
                        put_beside(tx, &statement)?;
                    }
                }
            }
            None => {
                let shown = rows.shown_id(&statement, with_data)?;
                let taken = if shown == *id {
                    found.shown.is_some()
                } else {
                    crate::row_keys::written_rows(tx, Keyed::Event, &shown)? != "[]"
                };
                let frozen = rows.frozen(&mut marked, &statement, touched)?;
                if frozen && !taken && found.statements.is_empty() {
                    // An append to a marked session waits beside, without
                    // naming the session again.
                    put_beside(tx, &statement)?;
                    touch(rows.ids, &statement, false, touched)?;
                } else if taken || !found.statements.is_empty() {
                    put_beside(tx, &statement)?;
                    touch(rows.ids, &statement, true, touched)?;
                } else {
                    rows.show(None, &shown, &statement, &time)?;
                    touched.sessions.extend(statement.session.clone());
                    shown_here.insert(shown);
                }
            }
        }
    }
    Ok(())
}

/// Withdraws the event statements a chain made before its replacement began
/// and has not made again: one beside its event's row is removed, one on
/// the row is left for composition to replace. Says whether its statements
/// differ from those of the parse before: one withdrawn, one new, or one
/// that says otherwise.
pub(in crate::writer) fn withdraw_unrestated(
    tx: &Connection,
    input_pk: i64,
    chain: i64,
    restated: &Restated,
    touched: &mut ChangedNames,
) -> Result<bool> {
    let mut ids = Identities::new(tx);
    let mut differ = false;
    for statement in of_chain(tx, input_pk, chain)? {
        if let Some(before) = restated.events.get(&statement.id) {
            differ |= *before != Some(statement.said());
            continue;
        }
        differ = true;
        touched.released_groups.insert(statement.piece.group);
        touch(&mut ids, &statement, true, touched)?;
        if statement.row.is_some() {
            marks::withdraw(
                tx,
                marks::Kind::Event,
                (input_pk, chain),
                &statement.id,
                statement.session.as_deref(),
            )?;
        } else {
            take_from_beside(tx, &statement)?;
        }
    }
    Ok(differ)
}

impl<'c> CompositionWork<'_, 'c> {
    fn event_rows(&mut self) -> EventRows<'_, 'c> {
        EventRows {
            tx: self.context.tx,
            changes: self.context.changes,
            counter: self.context.counter,
            ids: &mut self.ids,
            sessions: &mut self.sessions,
        }
    }

    /// Composes the events the transaction's statements name: those stated
    /// under `changed`, and every event of the sessions composed whole.
    ///
    /// The statements are read twice. The first read keeps only the IDs
    /// each statement ties together (its shown ID, its stated ID and its
    /// row's, [`IdGroups`]); the second composes pages of those groups,
    /// reading the statements and rows of a page's IDs. So a session
    /// composed whole holds its event IDs, never all its statements.
    pub(super) fn compose_events(
        &mut self,
        changed: BTreeSet<String>,
        whole: &[String],
    ) -> Result<()> {
        let tx = self.context.tx;
        // An event of a marked session waits for that session's
        // composition from marks.
        let mut kept = Vec::new();
        'changed: for id in changed {
            let statements = stated(tx, &id, true)?.statements;
            for statement in &statements {
                if self.event_marked(statement)? {
                    continue 'changed;
                }
            }
            kept.push((id, statements));
        }
        let mut groups = IdGroups::default();
        for (id, _) in &kept {
            groups.join(&[id]);
        }
        let mut note = |work: &mut Self, statement: EventStatement| -> Result<()> {
            let id = work.shown_event_id(&statement)?;
            match &statement.row {
                Some(row) => groups.join(&[&id, &statement.id, &row.id]),
                None => groups.join(&[&id, &statement.id]),
            }
            Ok(())
        };
        for (_, statements) in kept {
            for statement in statements {
                note(self, statement)?;
            }
        }
        for session in whole {
            for stated_session in self.ids.stated(session)? {
                each_of_session(tx, &stated_session, |statement| note(self, statement))?;
            }
            // The rows the session shows, whatever their statements say now.
            if let Some(shown_pk) = self.session_pk(session)? {
                each(
                    tx,
                    &[format!("SELECT {ON_ROW} WHERE e.session_pk=?1")],
                    shown_pk,
                    |statement| note(self, statement),
                )?;
            }
        }
        let mut pages = groups.pages(EVENTS_PER_PAGE.load(std::sync::atomic::Ordering::Relaxed));
        while !pages.is_empty() {
            let mut again = BTreeSet::new();
            for page in &pages {
                self.compose_event_page(page, &mut again)?;
            }
            pages = again.into_iter().map(|id| vec![id]).collect();
        }
        Ok(())
    }

    /// Whether the session an event statement states it in, or the session
    /// of the row that carries it, is marked; when it is, the other of the
    /// two waits with it ([`Self::wait_with`]).
    fn event_marked(&mut self, statement: &EventStatement) -> Result<bool> {
        let mut sessions = Vec::new();
        let mut waits = false;
        if let Some(session) = &statement.session {
            let shown = self.ids.session(session)?;
            waits |= self.marked(session)? || self.marked(&shown)?;
            sessions.push(session.clone());
            sessions.push(shown);
        }
        let row = statement.row.as_ref().and_then(|row| row.session_pk);
        if let Some(pk) = row {
            waits |= self.marks.of_row(self.context.tx, pk)?;
        }
        if waits {
            self.wait_with(sessions, row)?;
        }
        Ok(waits)
    }

    /// The ID the event a statement states is shown under.
    fn shown_event_id(&mut self, statement: &EventStatement) -> Result<String> {
        let tx = self.context.tx;
        let reader = &mut self.reader;
        EventRows {
            tx,
            changes: self.context.changes,
            counter: self.context.counter,
            ids: &mut self.ids,
            sessions: &mut self.sessions,
        }
        .shown_id(statement, || {
            parses::read_event(tx, reader, statement.piece)
        })
    }

    /// Composes the events shown under the IDs of `page` from every
    /// statement that names them. A statement on the row of an event of
    /// the page that names an event outside it comes off that row; the
    /// event it names is composed again (`again`), since it may have been
    /// composed before the statement moved.
    fn compose_event_page(&mut self, page: &[String], again: &mut BTreeSet<String>) -> Result<()> {
        let tx = self.context.tx;
        let in_page: BTreeSet<&str> = page.iter().map(String::as_str).collect();
        let mut candidates: Vec<EventStatement> = stated_each(tx, page, true)?
            .into_values()
            .flat_map(|stated| stated.statements)
            .collect();
        // The rows shown under the page's IDs, whatever ID their statements
        // were stated under.
        for id in page {
            let found = crate::row_keys::written_rows(tx, Keyed::Event, id)?;
            statements(
                tx,
                &format!("SELECT {ON_ROW} WHERE e.pk IN (SELECT value FROM json_each(?1))"),
                [&found],
                &mut candidates,
            )?;
        }
        // Events of a marked session wait for its composition from marks:
        // nothing of them is touched here.
        let mut waiting = BTreeSet::<String>::new();
        for statement in &candidates {
            if self.event_marked(statement)? {
                waiting.insert(self.shown_event_id(statement)?);
                waiting.extend(statement.row.as_ref().map(|row| row.id.clone()));
            }
        }
        // Each statement once, under the ID its event is shown with. A row
        // is composed under its own ID too: a statement that names another
        // event now comes off it, and the row goes to another statement or
        // leaves.
        let mut seen = BTreeSet::new();
        let mut shown = BTreeMap::<String, Vec<EventStatement>>::new();
        let mut rows = BTreeMap::<String, ShownEvent>::new();
        let mut looked: BTreeSet<String> = page.iter().cloned().collect();
        loop {
            for mut statement in std::mem::take(&mut candidates) {
                let key = (statement.id.clone(), statement.input_pk, statement.chain);
                // A changed statement can wait beside the row that carries
                // the chain's withdrawn one: both are seen.
                let on_row = statement.row.is_some();
                if seen.contains(&(key.clone(), on_row)) {
                    continue;
                }
                let id = self.shown_event_id(&statement)?;
                let row_in_page = statement
                    .row
                    .as_ref()
                    .is_some_and(|row| in_page.contains(row.id.as_str()));
                if !in_page.contains(id.as_str()) && !row_in_page {
                    // Another page's event, stated under an ID of this one.
                    continue;
                }
                let row_id = statement.row.as_ref().map(|row| row.id.clone());
                if waiting.contains(&id) || row_id.as_ref().is_some_and(|row| waiting.contains(row))
                {
                    continue;
                }
                if self.event_marked(&statement)? {
                    waiting.insert(id);
                    waiting.extend(row_id);
                    continue;
                }
                seen.insert((key.clone(), on_row));
                // A withdrawn statement leaves its row with this
                // composition, and what it named may leave; its record goes
                // with the composition of the page that holds its row.
                let stands = !(on_row
                    && if row_in_page {
                        marks::take(tx, marks::Kind::Event, &key)?
                    } else {
                        marks::is_withdrawn(tx, marks::Kind::Event, &key)?
                    });
                if !stands {
                    self.released_groups.insert(statement.piece.group);
                }
                if let Some(row) = &statement.row {
                    if row_in_page {
                        rows.entry(row.id.clone()).or_insert_with(|| row.clone());
                        shown.entry(row.id.clone()).or_default();
                    } else {
                        again.insert(row.id.clone());
                    }
                    if row.id != id {
                        if stands {
                            put_beside(tx, &statement)?;
                        }
                        statement.row = None;
                    }
                }
                if !in_page.contains(id.as_str()) {
                    // Beside now; its event is composed with it there.
                    again.insert(id);
                    continue;
                }
                let named = shown.entry(id).or_default();
                if stands {
                    named.push(statement);
                }
            }
            // The rows of these events that carry a statement not read yet.
            for id in shown.keys() {
                if !rows.contains_key(id) && looked.insert(id.clone()) {
                    let found = crate::row_keys::written_rows(tx, Keyed::Event, id)?;
                    statements(
                        tx,
                        &format!("SELECT {ON_ROW} WHERE e.pk IN (SELECT value FROM json_each(?1))"),
                        [&found],
                        &mut candidates,
                    )?;
                }
            }
            if candidates.is_empty() {
                break;
            }
        }
        for (id, statements) in shown {
            if waiting.contains(&id) {
                continue;
            }
            let row = rows.remove(&id);
            self.compose_event(&id, statements, row)?;
        }
        Ok(())
    }

    /// Composes the event shown under `id` from the statements that name
    /// it: by route precedence, then value hash, between each input's
    /// newest chain's statement. The chosen statement goes onto the row and
    /// the one the row carried, when it still stands, beside it.
    fn compose_event(
        &mut self,
        id: &str,
        statements: Vec<EventStatement>,
        row: Option<ShownEvent>,
    ) -> Result<()> {
        // The statement the row carries, when it is among these.
        let carried = row.as_ref().and_then(|row| {
            statements
                .iter()
                .find(|held| held.row.as_ref().is_some_and(|on| on.pk == row.pk))
                .cloned()
        });
        let mut candidates = statements;
        self.facts
            .keep_newest_chains(self.context.tx, &mut candidates, |r| (r.input_pk, r.chain))?;
        // One chain can state an event twice under two IDs (a copy's and
        // the session's own): the stated ID orders those.
        candidates.sort_by(|a, b| (&a.input, a.chain, &a.id).cmp(&(&b.input, b.chain, &b.id)));
        let winner = compose::value(
            &candidates
                .iter()
                .map(|r| (r.route, r.hash.as_slice(), r.input.as_str()))
                .collect::<Vec<_>>(),
        )
        .map(|n| candidates.swap_remove(n));
        let Some(winner) = winner else {
            if let Some(row) = row {
                self.event_rows().remove(row.pk)?;
            }
            return Ok(());
        };
        if let Some(on) = &winner.row {
            // The row already carries the chosen statement.
            if self.event_rows().shows(on, id, &winner)? {
                return Ok(());
            }
        }
        let event = parses::read_event(self.context.tx, &mut self.reader, winner.piece)?;
        let time = crate::encoding::TimeColumns::of(event.at, event.time_accuracy());
        if winner.row.is_none() {
            take_from_beside(self.tx(), &winner)?;
            if let Some(carried) = &carried {
                put_beside(self.tx(), carried)?;
            }
        }
        self.event_rows()
            .show(row.map(|row| row.pk), id, &winner, &time)
    }
}

/// One statement of a shown event, with its fields as shown.
pub(crate) struct EventParse {
    pub input: String,
    pub format: String,
    pub chain: i64,
    pub start: Option<u64>,
    pub end: Option<u64>,
    pub imported: String,
    pub hash: Vec<u8>,
    pub fields: Vec<u8>,
}

/// The statements a shown event shows: those naming its ID, and those of
/// the copies its session is shown for whose events take that ID there.
pub(crate) fn event_parses(conn: &Connection, event_pk: i64) -> Result<Vec<EventParse>> {
    let (id, session): (String, Option<String>) = conn
        .prepare_cached(
            "SELECT e.id,s.id FROM event e LEFT JOIN session s ON s.pk=e.session_pk WHERE e.pk=?1",
        )?
        .query_row([event_pk], |row| <(String, Option<String>)>::try_from(row))?;
    let mut ids = Identities::new(conn);
    let mut found = stated(conn, &id, false)?.statements;
    if let Some(session) = &session {
        for copy in ids.copies(session)? {
            each_of_session(conn, &copy, |statement| {
                found.push(statement);
                Ok(())
            })?;
        }
    }
    // The row's own statement, when it was made under another ID.
    statements(
        conn,
        &format!("SELECT {ON_ROW} WHERE e.pk=?1 AND e.stated_id IS NOT NULL"),
        [event_pk],
        &mut found,
    )?;
    let mut seen = BTreeSet::new();
    let mut parses = Vec::new();
    let mut reader = crate::content::Reader::default();
    for statement in found {
        if !seen.insert((statement.id.clone(), statement.input_pk, statement.chain)) {
            continue;
        }
        let mut event = parses::read_event(conn, &mut reader, statement.piece)?;
        let (moved, shown) = ids.event(&event, &statement.id)?;
        if shown != id {
            continue;
        }
        if let Some(moved) = moved {
            event = moved;
        }
        event.data = Json::Null;
        let format: String = conn
            .prepare_cached("SELECT origin FROM input_key WHERE pk=?1")?
            .query_row([statement.input_pk], |row| row.get(0))?;
        let coordinate = |value: Option<i64>| {
            value
                .map(u64::try_from)
                .transpose()
                .map_err(|_| StoreError::stored(3, "negative event source coordinate"))
        };
        let start = coordinate(statement.start)?;
        let end = match (start, coordinate(statement.length)?) {
            (Some(start), Some(length)) => start.checked_add(length),
            _ => None,
        };
        parses.push(EventParse {
            input: statement.input,
            format,
            chain: statement.chain,
            start,
            end,
            imported: statement.imported,
            hash: statement.hash,
            fields: serde_json::to_vec(&event)?,
        });
    }
    Ok(parses)
}
