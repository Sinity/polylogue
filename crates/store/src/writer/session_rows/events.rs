//! The event parse records what each chain states. Composition selects a
//! statement and projects its event's displayed identity and placement.

use super::*;
use crate::content::ContentPiece;
use crate::row_keys::Keyed;
use rusqlite::params_from_iter;
use rusqlite::types::ToSqlOutput;

/// Number of displayed event IDs to choose statements for together.
static EVENTS_PER_PAGE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1024);

/// Pages of `events` IDs, so that tests cross page boundaries.
#[cfg(test)]
pub(crate) fn set_events_per_page(events: usize) {
    EVENTS_PER_PAGE.store(events, std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn page_size() -> usize {
    EVENTS_PER_PAGE
        .load(std::sync::atomic::Ordering::Relaxed)
        .max(1)
}

/// An event's time as its row's columns hold it (`TimeColumns`).
#[derive(Clone, Default, PartialEq)]
struct Time {
    at: Option<i64>,
    until: Option<i64>,
    precision: Option<String>,
}

impl Time {
    /// From the three columns starting at `column`.
    fn of(row: &rusqlite::Row<'_>, column: usize) -> rusqlite::Result<Self> {
        Ok(Self {
            at: row.get(column)?,
            until: row.get(column + 1)?,
            precision: row.get(column + 2)?,
        })
    }
}

/// One chain's statement under its original event ID.
struct EventStatement {
    input_pk: i64,
    input: String,
    chain: i64,
    /// The event, its session and the message it follows as the chain names
    /// them.
    id: String,
    session: Option<String>,
    after: Option<String>,
    route: Route,
    /// Its place in its input; negative when the statement gives none.
    position: i64,
    start: Option<i64>,
    length: Option<i64>,
    kind: String,
    time: Time,
    hash: Vec<u8>,
    imported: String,
    /// The key of the name it would have without its ID.
    without_id: Option<i64>,
    /// Its fields, then its data.
    piece: ContentPiece,
}

impl EventStatement {
    /// Whether both say the same of the event.
    fn says_the_same(&self, other: &Self) -> bool {
        (
            &self.session,
            &self.after,
            self.route,
            self.position,
            self.start,
            self.length,
            &self.kind,
            &self.time,
            &self.hash,
            &self.imported,
            self.without_id,
            self.piece,
        ) == (
            &other.session,
            &other.after,
            other.route,
            other.position,
            other.start,
            other.length,
            &other.kind,
            &other.time,
            &other.hash,
            &other.imported,
            other.without_id,
            other.piece,
        )
    }
}

/// A statement and the projection that currently selects it.
struct StoredEvent {
    pk: i64,
    source: EventStatement,
    selected: Option<i64>,
    shown_as: Option<String>,
    format: String,
}

const STATEMENT: &str = "SELECT p.pk,p.input_pk,i.id,p.chain,p.event_id,p.session_id,
    p.after_message_id,p.route,p.position,p.source_start,p.source_length,p.kind,
    p.hash,p.imported_sources,p.content_group,p.content_start,p.content_length,p.data_length,
    e.pk,p.shown_as,i.origin,p.at,p.at_until,p.at_precision,p.without_id_key
 FROM event_parse p JOIN input_key i ON i.pk=p.input_pk
 LEFT JOIN event e ON e.statement_pk=p.pk";

const OWN: &str = "p.input_pk=?2 AND p.chain=?3
    AND p.event_id IN (SELECT value FROM json_each(?1))";
const AFFECTED_SESSIONS: &str = "SELECT DISTINCT session_id FROM event_parse
    WHERE pk IN (SELECT value FROM json_each(?1)) AND session_id IS NOT NULL";
const NAMES: &str = "SELECT p.pk,p.event_id,p.shown_as,p.after_message_id,
    p.content_group,p.content_start,p.content_length,p.data_length,e.pk,p.session_id,p.kind
    FROM event_parse p LEFT JOIN event e ON e.statement_pk=p.pk";
const SESSION_NAMES: &str = "p.session_id=?1 AND p.pk>?2 ORDER BY p.pk LIMIT ?3";
const SOURCE_KEYS: &str = "p.pk IN (SELECT value FROM json_each(?1))";
/// The statements that would have a name of this key without their ID.
const WITH_ID: &str = "SELECT event_id,session_id,after_message_id,
    content_group,content_start,content_length,data_length
    FROM event_parse WHERE without_id_key=?1";
/// The statements after a key that would have another name without their ID,
/// in the order their content lies.
const NAMES_WITHOUT_ID: &str = "SELECT pk,without_id_key FROM event_parse NOT INDEXED
    WHERE pk>?1 AND without_id_key IS NOT NULL ORDER BY pk LIMIT ?2";
/// The statements shown under another name than they state.
const RENAMED: &str = "SELECT pk FROM event_parse INDEXED BY event_parse_shown_as
    WHERE shown_as IN (SELECT value FROM json_each(?1))";
/// Of some statements, those shown under the name they state.
const AS_STATED: &str = "SELECT pk FROM event_parse
    WHERE pk IN (SELECT value FROM json_each(?1)) AND shown_as IS NULL";

const PROJECTIONS: &str = "SELECT pk,id,statement_pk,session_pk,position,
    after_message_id,session_order,kind,at,at_until,at_precision FROM event
    WHERE pk IN (SELECT value FROM json_each(?1))";

// Neither provenance JSON nor the source format participates in selection.
const CANDIDATES: &str = "SELECT p.pk,p.event_id,p.input_pk,p.chain,i.id,p.route,p.hash,
    p.session_id,p.after_message_id,p.position,p.source_start,p.kind,p.shown_as,
    p.at,p.at_until,p.at_precision
    FROM event_parse p JOIN input_key i ON i.pk=p.input_pk";

static CANDIDATES_BY_PK: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
    format!("{CANDIDATES} WHERE p.pk IN (SELECT value FROM json_each(?1))")
});
static CANDIDATES_IN_RANGE: std::sync::LazyLock<String> =
    std::sync::LazyLock::new(|| format!("{CANDIDATES} WHERE p.pk BETWEEN ?1 AND ?2"));

/// The chains of an input, and whether one of them states an event.
const INPUT_CHAINS: &str = "SELECT chain FROM parse_state WHERE input_pk=?1";
const CHAIN_STATES: &str =
    "SELECT 1 FROM event_parse WHERE input_pk=?1 AND chain=?2 AND event_id=?3";

#[cfg(test)]
pub(crate) fn statement_reads() -> Vec<String> {
    [OWN, SOURCE_KEYS]
        .into_iter()
        .map(|filter| format!("{STATEMENT} WHERE {filter}"))
        .chain([SESSION_NAMES, SOURCE_KEYS].map(|filter| format!("{NAMES} WHERE {filter}")))
        .chain(
            [
                AFFECTED_SESSIONS,
                WITH_ID,
                PROJECTIONS,
                RENAMED,
                AS_STATED,
                &CANDIDATES_BY_PK,
                &CANDIDATES_IN_RANGE,
                INPUT_CHAINS,
                CHAIN_STATES,
            ]
            .map(str::to_owned),
        )
        .chain(replacement_reads(StatementKind::Event))
        .collect()
}

/// The statements shown under these event IDs: those stating an ID that no
/// alias renames, and those renamed to one. `find` reads the key table as
/// the writing connection or as a reader ([`crate::row_keys`]).
fn statements_shown_as<S: AsRef<str>>(
    conn: &Connection,
    ids: &[S],
    find: impl Fn(&Connection, Keyed, &[&[u8]]) -> Result<HashMap<Vec<u8>, Vec<i64>>>,
) -> Result<Vec<i64>> {
    let wanted: Vec<&[u8]> = ids.iter().map(|id| id.as_ref().as_bytes()).collect();
    let stated: Vec<i64> = find(conn, Keyed::EventParse, &wanted)?
        .into_values()
        .flatten()
        .collect();
    let names: Vec<&str> = ids.iter().map(AsRef::as_ref).collect();
    let mut out = Vec::with_capacity(stated.len());
    for (sql, argument) in [
        (AS_STATED, serde_json::to_string(&stated)?),
        (RENAMED, serde_json::to_string(&names)?),
    ] {
        let mut query = conn.prepare_cached(sql)?;
        for pk in query.query_map([argument], |row| row.get(0))? {
            out.push(pk?);
        }
    }
    Ok(out)
}

/// The statements of each of these shown event IDs, as candidates.
fn stated_events<'i>(
    conn: &Connection,
    ids: &'i [String],
) -> Result<BTreeMap<&'i str, Vec<Candidate>>> {
    let mut stated: BTreeMap<_, Vec<Candidate>> = ids
        .iter()
        .map(|id| (id.as_str(), Vec::with_capacity(1)))
        .collect();
    let shown = statements_shown_as(conn, ids, crate::row_keys::written)?;
    let mut query = conn.prepare_cached(&CANDIDATES_BY_PK)?;
    let mut rows = query.query([serde_json::to_string(&shown)?])?;
    while let Some(r) = rows.next()? {
        let id: String = r.get(1)?;
        let alias: Option<String> = r.get(12)?;
        stated
            .get_mut(alias.as_deref().unwrap_or(&id))
            .expect("a statement is shown under an ID it was found by")
            .push(candidate(r)?);
    }
    Ok(stated)
}

fn each(
    conn: &Connection,
    filter: &str,
    params: impl rusqlite::Params,
    mut visit: impl FnMut(StoredEvent) -> Result<()>,
) -> Result<()> {
    let mut query = conn.prepare_cached(&format!("{STATEMENT} WHERE {filter}"))?;
    let mut rows = query.query(params)?;
    while let Some(r) = rows.next()? {
        visit(StoredEvent {
            pk: r.get(0)?,
            source: EventStatement {
                input_pk: r.get(1)?,
                input: r.get(2)?,
                chain: r.get(3)?,
                id: r.get(4)?,
                session: r.get(5)?,
                after: r.get(6)?,
                route: r.name(7)?,
                position: r.get(8)?,
                start: r.get(9)?,
                length: r.get(10)?,
                kind: r.get(11)?,
                hash: r.get(12)?,
                imported: r.get(13)?,
                without_id: r.get(24)?,
                piece: ContentPiece::of(r, 14)?,
                time: Time::of(r, 21)?,
            },
            selected: r.get(18)?,
            shown_as: r.get(19)?,
            format: r.get(20)?,
        })?;
    }
    Ok(())
}

const COLUMNS: usize = 20;

/// The names of the columns [`EventStatement::values`] gives.
const INSERT: &str = "INSERT INTO event_parse(input_pk,chain,event_id,session_id,route,position,
     source_start,source_length,after_message_id,kind,at,hash,imported_sources,content_group,
     content_start,content_length,data_length,at_until,at_precision,without_id_key)";

impl EventStatement {
    fn values(&self) -> [ToSqlOutput<'_>; COLUMNS] {
        fn text(value: &str) -> ToSqlOutput<'_> {
            ToSqlOutput::from(value)
        }
        fn some_text(value: Option<&String>) -> ToSqlOutput<'_> {
            value.map_or(ToSqlOutput::Owned(Value::Null), |value| text(value))
        }
        fn integer(value: impl Into<Value>) -> ToSqlOutput<'static> {
            ToSqlOutput::Owned(value.into())
        }
        [
            integer(self.input_pk),
            integer(self.chain),
            text(&self.id),
            some_text(self.session.as_ref()),
            text(self.route.as_str()),
            integer(self.position),
            integer(self.start),
            integer(self.length),
            some_text(self.after.as_ref()),
            text(&self.kind),
            integer(self.time.at),
            ToSqlOutput::from(self.hash.as_slice()),
            text(&self.imported),
            integer(self.piece.group),
            integer(self.piece.start),
            integer(self.piece.length),
            integer(self.piece.data_length),
            integer(self.time.until),
            some_text(self.time.precision.as_ref()),
            integer(self.without_id),
        ]
    }
}

/// Writes a statement its chain may have made before.
fn store(tx: &Connection, statement: &EventStatement) -> Result<i64> {
    let sql = format!(
        "{INSERT} VALUES ({})
         ON CONFLICT(input_pk,chain,event_id) DO UPDATE SET session_id=excluded.session_id,route=excluded.route,
             position=excluded.position,source_start=excluded.source_start,source_length=excluded.source_length,
             after_message_id=excluded.after_message_id,kind=excluded.kind,at=excluded.at,
             at_until=excluded.at_until,at_precision=excluded.at_precision,hash=excluded.hash,
             imported_sources=excluded.imported_sources,
             content_group=excluded.content_group,content_start=excluded.content_start,
             content_length=excluded.content_length,data_length=excluded.data_length,
             without_id_key=excluded.without_id_key
         RETURNING pk",
        vec!["?"; COLUMNS].join(",")
    );
    Ok(tx
        .prepare_cached(&sql)?
        .query_row(params_from_iter(statement.values()), |row| row.get(0))?)
}

/// Writes statements their chain makes for the first time, and hands them to
/// `touched`. One insert gives its rows consecutive keys: nothing else
/// writes the table meanwhile, and none of these rows conflicts.
fn store_first(
    tx: &Connection,
    statements: &mut Vec<EventStatement>,
    touched: &mut ChangedNames,
) -> Result<()> {
    for chunk in statements.chunks(parses::ROWS_PER_INSERT) {
        let rows: Vec<_> = chunk.iter().map(EventStatement::values).collect();
        parses::insert_rows(tx, INSERT, COLUMNS, &rows)?;
        let after_last = tx.last_insert_rowid() + 1;
        for (pk, statement) in (after_last - chunk.len() as i64..after_last).zip(chunk) {
            touch_first(statement, pk, touched);
        }
    }
    statements.clear();
    Ok(())
}

/// A first statement of the ID by this chain: selection weighs it against
/// the statement shown ([`CompositionWork::screen_event_additions`]).
fn touch_first(statement: &EventStatement, pk: i64, touched: &mut ChangedNames) {
    if touched.storing {
        return;
    }
    touched.sessions.extend(statement.session.iter().cloned());
    touch_name(statement, pk, touched);
    touched
        .event_additions
        .entry(statement.id.clone())
        .or_default()
        .push(pk);
    if statement.session.is_some() {
        touched
            .event_rows
            .entry(statement.session.clone())
            .or_default()
            .push(pk);
    }
}

/// A statement written under an ID its chain did not state before.
fn touch_name(statement: &EventStatement, pk: i64, touched: &mut ChangedNames) {
    touched.names_without_id.extend(statement.without_id);
    if statement.without_id.is_none() && crate::encoding::is_hook_kind(&statement.kind) {
        touched
            .hook_rows
            .push((crate::row_keys::event_parse_key(&statement.id), pk));
    }
}

struct ShownEvent {
    pk: i64,
    statement_pk: i64,
    place: Placement,
    kind: String,
    time: Time,
}

/// A statement and the coordinates needed to project it if it is chosen.
#[derive(Clone)]
pub(super) struct Candidate {
    pub(super) pk: i64,
    pub(super) id: String,
    input_pk: i64,
    chain: i64,
    input: String,
    route: Route,
    hash: Vec<u8>,
    pub(super) session: Option<String>,
    pub(super) after: Option<String>,
    position: i64,
    start: Option<i64>,
    pub(super) kind: String,
    time: Time,
}

/// A candidate from a row of [`CANDIDATES_BY_PK`].
pub(super) fn candidate(r: &rusqlite::Row<'_>) -> Result<Candidate> {
    Ok(Candidate {
        pk: r.get(0)?,
        id: r.get(1)?,
        input_pk: r.get(2)?,
        chain: r.get(3)?,
        input: r.get(4)?,
        route: r.name(5)?,
        hash: r.get(6)?,
        session: r.get(7)?,
        after: r.get(8)?,
        position: r.get(9)?,
        start: r.get(10)?,
        kind: r.get(11)?,
        time: Time::of(r, 13)?,
    })
}

/// Where a statement's event is shown, by its shown session's name.
struct ShownPlacement {
    session: Option<String>,
    after: Option<String>,
    position: i64,
    order: Option<Vec<u8>>,
}

/// An event as its statements and the messages shown give it, ready to write.
pub(in crate::writer) struct ResolvedEvent {
    id: String,
    statement: Candidate,
    place: ShownPlacement,
}

/// Where a statement's event is shown.
#[derive(PartialEq)]
struct Placement {
    session_pk: Option<i64>,
    after: Option<String>,
    position: i64,
    order: Option<Vec<u8>>,
}

fn insert_events(tx: &Connection, rows: &[[Value; 10]]) -> Result<()> {
    parses::insert_rows(
        tx,
        "INSERT INTO event(id,session_pk,position,after_message_id,kind,at,at_until,
             at_precision,session_order,statement_pk)",
        10,
        rows,
    )
}

impl Reducer<'_> {
    /// The event of these statements as it is shown, and where.
    fn resolve_event(&mut self, id: &str, candidates: Vec<Candidate>) -> Result<ResolvedEvent> {
        let statement = self.select_event(candidates)?;
        let place = self.shown_placement(&statement)?;
        Ok(ResolvedEvent {
            id: id.to_owned(),
            statement,
            place,
        })
    }

    /// The shown events whose first statement is among those with the keys
    /// `first..=last`, each resolved from all of its statements and the
    /// messages shown.
    pub(super) fn resolve_event_range(
        &mut self,
        (first, last): (i64, i64),
    ) -> Result<Vec<ResolvedEvent>> {
        let conn = self.conn;
        // Read the range once in table order. Drop its cursor before
        // looking up other statements or placing events on messages.
        let mut stated = BTreeMap::<String, Vec<Candidate>>::new();
        {
            let mut query = conn.prepare_cached(&CANDIDATES_IN_RANGE)?;
            let mut rows = query.query([first, last])?;
            while let Some(row) = rows.next()? {
                let item = candidate(row)?;
                let shown = row
                    .get::<_, Option<String>>(12)?
                    .unwrap_or_else(|| item.id.clone());
                stated
                    .entry(shown)
                    .or_insert_with(|| Vec::with_capacity(1))
                    .push(item);
            }
        }
        let names: Vec<_> = stated.keys().map(String::as_str).collect();
        let wanted: Vec<_> = names.iter().map(|name| name.as_bytes()).collect();
        let mut others = crate::row_keys::event_parse_candidates(conn, &wanted)?;
        others.extend(
            conn.prepare_cached(RENAMED)?
                .query_map([serde_json::to_string(&names)?], |row| row.get::<_, i64>(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?,
        );
        others.retain(|pk| !(first..=last).contains(pk));
        if !others.is_empty() {
            // IN reads each extant key once, even when both indexes name
            // it. A hash hit alone cannot establish the displayed identity.
            let mut query = conn.prepare_cached(&CANDIDATES_BY_PK)?;
            let mut rows = query.query([serde_json::to_string(&others)?])?;
            while let Some(row) = rows.next()? {
                let item = candidate(row)?;
                let alias: Option<String> = row.get(12)?;
                if let Some(group) = stated.get_mut(alias.as_deref().unwrap_or(&item.id)) {
                    group.push(item);
                }
            }
        }
        let mut resolved = Vec::with_capacity(stated.len());
        for (id, statements) in stated {
            if !statements.iter().any(|statement| statement.pk < first) {
                resolved.push(self.resolve_event(&id, statements)?);
            }
        }
        Ok(resolved)
    }

    /// Where a statement's event is shown: its session and the message it
    /// follows as shown, its place in its input, and its order.
    fn shown_placement(&mut self, statement: &Candidate) -> Result<ShownPlacement> {
        let session = match &statement.session {
            Some(stated) => Some(self.ids.session(stated)?),
            None => None,
        };
        let after = match (&session, statement.after.as_deref()) {
            (Some(shown), Some(after)) => Some(self.ids.named_in(shown, after)?),
            (None, after) => after.map(str::to_owned),
            (_, None) => None,
        };
        // The position of the statement the message shows, and its order
        // when the event's own session shows it. Marking repeats can hide or
        // reveal it afterwards (`summary::event_order`).
        let (after_position, anchor): (Option<i64>, Option<Vec<u8>>) = match &after {
            Some(after) => self
                .conn
                .prepare_cached(
                    "SELECT p.position,
                            CASE WHEN m.duplicate_of IS NULL AND s.id=?2 THEN m.session_order END
                     FROM message m JOIN message_parse p ON p.pk=m.statement_pk
                     JOIN session s ON s.pk=m.session_pk WHERE m.id=?1",
                )?
                .query_row(params![after, session], |r| <(_, _)>::try_from(r))
                .optional()?
                .unwrap_or_default(),
            None => (None, None),
        };
        let position = if statement.position >= 0 {
            statement.position
        } else {
            after_position.unwrap_or(0)
        };
        let order = session.as_ref().map(|_| {
            polylogue_model::session_order::event_order(
                anchor.as_deref(),
                statement.time.at,
                position,
                statement.start.unwrap_or(0),
            )
        });
        Ok(ShownPlacement {
            session,
            after,
            position,
            order,
        })
    }

    /// The statement shown of an event's statements: from the newest chain
    /// stating it for each input, the first by value order, then chain,
    /// then stated ID, which orders equal statements of one input on the
    /// same chain.
    fn select_event(&mut self, mut candidates: Vec<Candidate>) -> Result<Candidate> {
        let tx = self.conn;
        self.facts
            .keep_newest_chains(tx, &mut candidates, |r| (r.input_pk, r.chain))?;
        let (selected, _) = candidates
            .iter()
            .enumerate()
            .min_by_key(|(_, r)| {
                (
                    compose::value_order(r.route, &r.hash, &r.input),
                    r.chain,
                    &r.id,
                )
            })
            .expect("at least one retained statement");
        Ok(candidates.swap_remove(selected))
    }
}

impl CompositionWork<'_, '_> {
    /// Writes the page's new events together: nothing composed in a page
    /// reads another of its events.
    fn insert_new_events(&mut self) -> Result<()> {
        let rows = std::mem::take(&mut self.new_events);
        insert_events(self.tx(), &rows)
    }

    fn show_event(&mut self, row: Option<&ShownEvent>, resolved: ResolvedEvent) -> Result<()> {
        let ResolvedEvent {
            id,
            statement,
            place,
        } = resolved;
        let session_pk = match &place.session {
            Some(session) => Some(self.session_row(session)?),
            None => None,
        };
        let placed = Placement {
            session_pk,
            after: place.after,
            position: place.position,
            order: place.order,
        };
        if row.is_some_and(|row| {
            row.statement_pk == statement.pk
                && row.place == placed
                && row.kind == statement.kind
                && row.time == statement.time
        }) {
            return Ok(());
        }
        let time = &statement.time;
        if let Some(row) = row {
            self.context.changes.event(self.tx(), row.pk)?;
            self.tx()
                .prepare_cached(
                    "UPDATE event SET session_pk=?2,position=?3,after_message_id=?4,kind=?5,
                         at=?6,at_until=?7,at_precision=?8,session_order=?9,statement_pk=?10
                     WHERE pk=?1",
                )?
                .execute(params![
                    row.pk,
                    placed.session_pk,
                    placed.position,
                    placed.after,
                    statement.kind,
                    time.at,
                    time.until,
                    time.precision,
                    placed.order,
                    statement.pk,
                ])?;
        } else {
            let values: [Value; 10] = [
                id.clone().into(),
                placed.session_pk.into(),
                placed.position.into(),
                placed.after.into(),
                statement.kind.clone().into(),
                time.at.into(),
                time.until.into(),
                time.precision.clone().into(),
                placed.order.clone().into(),
                statement.pk.into(),
            ];
            match (placed.session_pk, &placed.order) {
                (Some(session), Some(order)) => {
                    self.context.changes.inserted_event(
                        session,
                        crate::summary::Key::event(order, &id),
                        crate::summary::is_path_marker(&statement.kind),
                    );
                    self.new_events.push(values);
                }
                _ => {
                    insert_events(self.tx(), &[values])?;
                    self.context
                        .changes
                        .new_event(self.tx().last_insert_rowid());
                }
            }
        }
        if let Some(session) = placed.session_pk {
            self.context.changes.session(session);
        }
        Ok(())
    }

    pub(super) fn remove_event(&self, pk: i64) -> Result<()> {
        self.context.changes.event(self.tx(), pk)?;
        self.tx()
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

/// One part's statement, before any earlier delivery of this event adds
/// its imported source references.
fn event_statement(
    chain: &parses::ChainSource<'_>,
    step: &PreparedPart,
    index: usize,
    id: &str,
    piece: ContentPiece,
    mut sources: Vec<polylogue_model::bundle::StatedSource>,
) -> Result<EventStatement> {
    let (event, prepared) = &step.rows.events[index];
    let imported = event.imported.as_ref();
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
    // The readers' shared code gives every event a range. One without cites
    // none, for the part it was read in depends on how the input was divided.
    let range = if imported.is_some() {
        Some((step.start, step.parsed_upto))
    } else {
        event.range
    };
    if let Some(imported) = imported {
        sources.extend(imported.sources.iter().cloned());
    }
    sources.sort();
    sources.dedup();
    Ok(EventStatement {
        input_pk: chain.input_pk,
        input: chain.input.to_owned(),
        chain: chain.chain,
        id: id.to_owned(),
        session: event.session.as_ref().map(ToString::to_string),
        after: event.after.as_ref().map(ToString::to_string),
        route: chain.route,
        position,
        start: range.map(|(start, _)| start as i64),
        length: range.map(|(start, end)| end as i64 - start as i64),
        kind: event.kind.clone(),
        time: Time {
            at: event.time.at,
            until: event.time.until,
            precision: event.time.precision_name().map(str::to_owned),
        },
        hash: prepared.hash.to_vec(),
        imported: serde_json::to_string(&sources)?,
        without_id: prepared.without_id,
        piece,
    })
}

/// A source's name remains its replacement key. Only a content-derived
/// name follows a copied session or message to its displayed identity.
pub(super) fn displayed_alias(
    tx: &Connection,
    reader: &mut crate::content::Reader,
    ids: &mut Identities<'_>,
    id: &str,
    session: Option<&str>,
    after: Option<&str>,
    piece: ContentPiece,
) -> Result<Option<String>> {
    if let Some((session, after)) = ids.moved_event(session, after)? {
        let mut event = parses::read_event(tx, reader, piece)?;
        if crate::encoding::event_content_id(&event)? == id {
            event.session = Some(session);
            event.after = after;
            let shown = crate::encoding::event_content_id(&event)?;
            return Ok((shown != id).then_some(shown));
        }
    }
    Ok(None)
}

fn touch(statement: &EventStatement, alias: Option<&str>, touched: &mut ChangedNames) {
    touched
        .events
        .insert(alias.unwrap_or(&statement.id).to_owned());
    touched.sessions.extend(statement.session.iter().cloned());
    touched.names_without_id.extend(statement.without_id);
}

/// Compares an event's prepared bytes with those its chain stores.
struct StoredPieces<'r> {
    reader: &'r mut crate::content::Reader,
    /// The group of the part decoded last: its pieces lie in its groups in
    /// order, so it usually serves the next one.
    decoded: Option<(usize, Vec<u8>)>,
}

impl StoredPieces<'_> {
    /// Whether the fields are the same, and whether all of the piece is.
    fn compare(
        &mut self,
        conn: &Connection,
        step: &PreparedPart,
        prepared: &crate::encoding::PreparedEvent,
        own: &EventStatement,
    ) -> Result<(bool, bool)> {
        let place = prepared.content;
        if self
            .decoded
            .as_ref()
            .is_none_or(|(group, _)| *group != place.group)
        {
            self.decoded = Some((
                place.group,
                crate::content::decode(&step.rows.content.get(place.group)?.body)?,
            ));
        }
        let incoming = self
            .decoded
            .as_ref()
            .and_then(|(_, bytes)| {
                bytes.get(place.start as usize..(place.start + place.length) as usize)
            })
            .ok_or_else(|| StoreError::internal("a prepared piece lies outside its group"))?;
        let existing = self.reader.bytes(conn, whole(own.piece))?;
        let fields = prepared.fields_length as usize;
        Ok((
            existing.get(..fields) == incoming.get(..fields),
            existing == incoming,
        ))
    }
}

/// Whether [`write`] would leave every event of a replacement's part, named
/// by `ids`, as its chain stores it. One stated twice in the parse can
/// combine what both say, which only the writer does.
pub(in crate::writer) fn are_stored(
    conn: &Connection,
    source: &parses::ChainSource<'_>,
    step: &PreparedPart,
    ids: &[String],
    stated: &Restated,
) -> Result<bool> {
    let mut unique = HashSet::new();
    if !ids
        .iter()
        .all(|id| stated.events.get(id) == Some(&false) && unique.insert(id))
    {
        return Ok(false);
    }
    let mut reader = crate::content::Reader::with_group_cache();
    let mut pieces = StoredPieces {
        reader: &mut reader,
        decoded: None,
    };
    for first in (0..ids.len()).step_by(page_size()) {
        let page = &ids[first..ids.len().min(first + page_size())];
        let mut stored = HashMap::new();
        each(
            conn,
            OWN,
            params![serde_json::to_string(page)?, source.input_pk, source.chain],
            |event| {
                stored.insert(event.source.id.clone(), event.source);
                Ok(())
            },
        )?;
        for (index, id) in (first..).zip(page) {
            let prepared = &step.rows.events[index].1;
            let Some(own) = stored.get(id) else {
                return Ok(false);
            };
            if own.hash != prepared.hash
                || own.piece.length != prepared.fields_length as i64
                || !own.says_the_same(&event_statement(
                    source,
                    step,
                    index,
                    id,
                    own.piece,
                    Vec::new(),
                )?)
                || !pieces.compare(conn, step, prepared, own)?.1
            {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Retain source statements. Placement reads the final message anchors.
pub(in crate::writer) fn write(
    tx: &Connection,
    chain: &parses::Chain<'_>,
    step: &PreparedPart,
    groups: &mut crate::content::StoredGroupRows<'_>,
    touched: &mut ChangedNames,
) -> Result<()> {
    if step.rows.events.is_empty() {
        return Ok(());
    }
    let stated_ids = step.event_identities(chain.input, chain.chain)?;
    let mut unique = HashSet::new();
    let mut repeated = HashSet::new();
    for id in &stated_ids {
        if !unique.insert(id.as_str()) {
            repeated.insert(id.as_str());
        }
    }
    let mut stored = HashMap::new();
    if !chain.new_input {
        each(
            tx,
            OWN,
            params![
                serde_json::to_string(&stated_ids)?,
                chain.input_pk,
                chain.chain
            ],
            |event| {
                stored.insert(event.source.id.clone(), event);
                Ok(())
            },
        )?;
    }
    let mut reader = crate::content::Reader::with_group_cache();
    let mut pieces = StoredPieces {
        reader: &mut reader,
        decoded: None,
    };
    let mut firsts = Vec::new();
    for (i, (_, prepared)) in step.rows.events.iter().enumerate() {
        let id = &stated_ids[i];
        let replaces = touched
            .replaced
            .get_mut(&(chain.input_pk, chain.chain))
            .is_some_and(|restated| restated.rows.events.insert(id.clone(), true) != Some(true));
        let existing = stored.remove(id);
        let restated = existing.is_some();
        let own = existing.as_ref().map(|existing| &existing.source);
        let mut earlier_sources = Vec::new();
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
            let (same_fields, same) = pieces.compare(tx, step, prepared, own)?;
            if !replaces && same_fields {
                earlier_sources = serde_json::from_str::<Vec<polylogue_model::bundle::StatedSource>>(
                    &own.imported,
                )?;
            }
            if same {
                piece = Some(own.piece);
            }
        }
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
        let statement = event_statement(chain, step, i, id, piece, earlier_sources)?;
        if existing
            .as_ref()
            .is_some_and(|previous| previous.source.says_the_same(&statement))
        {
            if repeated.contains(id.as_str())
                && let Some(previous) = existing
            {
                stored.insert(id.clone(), previous);
            }
            continue;
        }
        // Keep the old membership until publication. A replacement can
        // withdraw and restate the same alias in different parts.
        let mut selected = None;
        let mut shown_as = None;
        if let Some(old) = existing {
            if old.source.piece.group != piece.group {
                touched.released_groups.insert(old.source.piece.group);
            }
            touch(&old.source, old.shown_as.as_deref(), touched);
            if let Some(pk) = old.selected {
                chain.changes.event(tx, pk)?;
            }
            selected = old.selected;
            shown_as = old.shown_as;
        }
        let first = !replaces && !restated;
        if first && !repeated.contains(id.as_str()) {
            firsts.push(statement);
            continue;
        }
        let pk = store(tx, &statement)?;
        if first {
            touch_first(&statement, pk, touched);
        } else {
            touch(&statement, shown_as.as_deref(), touched);
            if !restated {
                touch_name(&statement, pk, touched);
            }
            if shown_as.is_some() {
                touched.event_rows.entry(None).or_default().push(pk);
            } else if statement.session.is_some() {
                touched
                    .event_rows
                    .entry(statement.session.clone())
                    .or_default()
                    .push(pk);
            }
        }
        if repeated.contains(id.as_str()) {
            stored.insert(
                id.clone(),
                StoredEvent {
                    pk,
                    source: statement,
                    selected,
                    shown_as,
                    format: String::new(),
                },
            );
        }
    }
    store_first(tx, &mut firsts, touched)
}

/// Withdraws only the missing source. The existing projection can be
/// reselected at composition because statement keys are never reused.
pub(in crate::writer) fn withdraw_unrestated(
    tx: &Connection,
    input_pk: i64,
    chain: i64,
    restated: &Restated,
    touched: &mut ChangedNames,
) -> Result<()> {
    let mut missing = restated
        .events
        .iter()
        .filter(|(_, seen)| !**seen)
        .map(|(id, _)| id);
    loop {
        let page: Vec<_> = missing.by_ref().take(page_size()).collect();
        if page.is_empty() {
            break;
        }
        let mut withdrawn = Vec::new();
        each(
            tx,
            OWN,
            params![serde_json::to_string(&page)?, input_pk, chain],
            |event| {
                touch(&event.source, event.shown_as.as_deref(), touched);
                touched.released_groups.insert(event.source.piece.group);
                withdrawn.push(event.pk);
                Ok(())
            },
        )?;
        tx.prepare_cached("DELETE FROM event_parse WHERE pk IN (SELECT value FROM json_each(?1))")?
            .execute([serde_json::to_string(&withdrawn)?])?;
    }
    Ok(())
}

impl CompositionWork<'_, '_> {
    /// Resolve membership against the final aliases before any selection.
    /// Each page retains both destinations when a statement moves.
    fn resolve_event_names(
        &mut self,
        filter: &str,
        params: impl rusqlite::Params,
        mut changed: Option<&mut BTreeSet<String>>,
    ) -> Result<Option<i64>> {
        let tx = self.tx();
        let mut query = tx.prepare_cached(&format!("{NAMES} WHERE {filter}"))?;
        let mut rows = query.query(params)?;
        let mut changes = Vec::new();
        let mut last = None;
        while let Some(row) = rows.next()? {
            let pk = row.get(0)?;
            last = Some(pk);
            let id: String = row.get(1)?;
            let prior: Option<String> = row.get(2)?;
            let with_id = if crate::encoding::is_hook_kind(&row.get::<_, String>(10)?) {
                self.shown_with_id(&id)?
            } else {
                None
            };
            let next = match with_id {
                Some(shown) => Some(shown),
                None => displayed_alias(
                    tx,
                    &mut self.reducer.reader,
                    &mut self.reducer.ids,
                    &id,
                    row.get::<_, Option<String>>(9)?.as_deref(),
                    row.get::<_, Option<String>>(3)?.as_deref(),
                    ContentPiece::of(row, 4)?,
                )?,
            };
            let moved = prior != next;
            if let Some(ids) = changed.as_deref_mut() {
                if moved {
                    ids.insert(prior.unwrap_or_else(|| id.clone()));
                }
                ids.insert(next.clone().unwrap_or(id));
            }
            if moved {
                changes.push((pk, next, row.get::<_, Option<i64>>(8)?));
            }
        }
        drop(rows);
        for (pk, next, selected) in changes {
            if let Some(projection) = selected {
                self.remove_event(projection)?;
            }
            tx.prepare_cached("UPDATE event_parse SET shown_as=?2 WHERE pk=?1")?
                .execute(params![pk, next])?;
        }
        Ok(last)
    }

    /// The shown name of the event that would be named `id` without its own
    /// ID: the first by name when several would, for nothing tells which of
    /// them the statement of `id` records.
    fn shown_with_id(&mut self, id: &str) -> Result<Option<String>> {
        let tx = self.tx();
        let mut query = tx.prepare_cached(WITH_ID)?;
        let mut rows = query.query([crate::row_keys::event_parse_key(id)])?;
        let mut first: Option<String> = None;
        while let Some(row) = rows.next()? {
            let piece = ContentPiece::of(row, 3)?;
            let event = parses::read_event(tx, &mut self.reducer.reader, piece)?;
            // Two names can share a key.
            if crate::encoding::name_without_id(&event)?.as_deref() != Some(id) {
                continue;
            }
            let stated: String = row.get(0)?;
            let shown = displayed_alias(
                tx,
                &mut self.reducer.reader,
                &mut self.reducer.ids,
                &stated,
                row.get::<_, Option<String>>(1)?.as_deref(),
                row.get::<_, Option<String>>(2)?.as_deref(),
                piece,
            )?
            .unwrap_or(stated);
            if first.as_ref().is_none_or(|first| shown < *first) {
                first = Some(shown);
            }
        }
        Ok(first)
    }

    /// Names again the statements without an ID that a changed statement
    /// with one can name, and those written now that one present names.
    fn name_events_without_id(&mut self, touched: &mut ChangedNames) -> Result<()> {
        let tx = self.tx();
        let keys: Vec<i64> = std::mem::take(&mut touched.names_without_id)
            .into_iter()
            .collect();
        let mut found = BTreeSet::new();
        for page in keys.chunks(page_size()) {
            found.extend(crate::row_keys::event_parses_with_keys(tx, page)?);
        }
        let mut with_id = tx.prepare_cached(WITH_ID)?;
        for (key, pk) in std::mem::take(&mut touched.hook_rows) {
            if with_id.exists([key])? {
                found.insert(pk);
            }
        }
        let found: Vec<i64> = found.into_iter().collect();
        for page in found.chunks(page_size()) {
            self.resolve_event_names(
                SOURCE_KEYS,
                [serde_json::to_string(page)?],
                Some(&mut touched.events),
            )?;
        }
        Ok(())
    }

    /// Names the statements without an ID that a page of the stored
    /// statements after `after` can name. Returns the page's last row.
    pub(super) fn name_page_without_id(&mut self, after: i64) -> Result<Option<i64>> {
        let mut touched = ChangedNames::default();
        let mut last = None;
        for row in self
            .tx()
            .prepare_cached(NAMES_WITHOUT_ID)?
            .query_map(params![after, page_size()], |row| {
                Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?))
            })?
        {
            let (pk, key) = row?;
            last = Some(pk);
            touched.names_without_id.insert(key);
        }
        self.name_events_without_id(&mut touched)?;
        Ok(last)
    }

    /// Only an incremental edit needs the destinations that changed.
    /// A fill selects every event after all the names are settled.
    pub(super) fn name_session_events(
        &mut self,
        session: &str,
        mut changed: Option<&mut BTreeSet<String>>,
    ) -> Result<()> {
        let mut last = 0i64;
        while let Some(pk) = self.resolve_event_names(
            SESSION_NAMES,
            params![session, last, page_size()],
            changed.as_deref_mut(),
        )? {
            last = pk;
        }
        Ok(())
    }

    pub(super) fn affected_event_sessions(&mut self, touched: &mut ChangedNames) -> Result<()> {
        let mut stated = BTreeSet::new();
        for session in &touched.whole {
            let shown = self.reducer.ids.session(session)?;
            stated.extend(self.reducer.ids.stated(session)?);
            stated.extend(self.reducer.ids.stated(&shown)?);
        }
        let tx = self.tx();
        for session in stated {
            touched.event_rows.remove(&Some(session.clone()));
            self.name_session_events(&session, Some(&mut touched.events))?;
        }
        for (session, rows) in std::mem::take(&mut touched.event_rows) {
            // A statement can only move with its own session or an
            // anchor belonging to a copy of that session. Only a session
            // no other session claims is sure to stay where it is: a
            // contested claim names the session itself, but withdrawing
            // either claimant moves it.
            if let Some(session) = session
                && !self.reducer.ids.claimed(&session)?
                && self.reducer.ids.copies(&session)?.is_empty()
            {
                continue;
            }
            for page in rows.chunks(page_size()) {
                self.resolve_event_names(
                    SOURCE_KEYS,
                    [serde_json::to_string(page)?],
                    Some(&mut touched.events),
                )?;
            }
        }
        self.name_events_without_id(touched)?;
        // A chosen statement can move to a different supplier's session.
        let mut ids = touched.events.iter().peekable();
        while ids.peek().is_some() {
            let page: Vec<_> = ids.by_ref().take(page_size()).collect();
            let shown = statements_shown_as(tx, &page, crate::row_keys::written)?;
            let mut query = tx.prepare_cached(AFFECTED_SESSIONS)?;
            let mut rows = query.query([serde_json::to_string(&shown)?])?;
            while let Some(row) = rows.next()? {
                touched.sessions.insert(row.get(0)?);
            }
        }
        Ok(())
    }

    /// Decides which first statements of an ID by their chain can be
    /// selected among themselves and the statement shown. The shown
    /// statement is the first of every statement of the ID in selection
    /// order; a statement from an input that stated nothing else for the
    /// ID removes no other input's statement and no older chain's, so the
    /// first of the shown statement and the newcomers is the first of all.
    /// Any other case is selected from every statement.
    pub(super) fn screen_event_additions(&mut self, touched: &mut ChangedNames) -> Result<()> {
        let mut additions = std::mem::take(&mut touched.event_additions);
        additions.retain(|id, _| !touched.events.contains(id));
        let mut ids = additions.into_iter().peekable();
        while ids.peek().is_some() {
            let page: Vec<(String, Vec<i64>)> = ids.by_ref().take(page_size()).collect();
            let names: Vec<String> = page.iter().map(|(id, _)| id.clone()).collect();
            let shown: BTreeMap<String, i64> = self
                .event_projections(&names)?
                .into_iter()
                .map(|(id, row)| (id, row.statement_pk))
                .collect();
            for (id, added) in page {
                let shown = shown.get(&id).copied();
                self.screen_event_addition(id, &added, shown, touched)?;
            }
        }
        Ok(())
    }

    fn screen_event_addition(
        &mut self,
        id: String,
        added: &[i64],
        shown: Option<i64>,
        touched: &mut ChangedNames,
    ) -> Result<()> {
        {
            let screened = match shown {
                Some(shown) => self.addition_candidates(&id, added, shown)?,
                None => None,
            };
            match screened {
                Some((shown, candidates)) => {
                    if let Some(session) = candidates
                        .iter()
                        .find(|candidate| candidate.pk == shown)
                        .and_then(|candidate| candidate.session.clone())
                    {
                        touched.sessions.insert(session);
                    }
                    self.event_additions.insert(id, (shown, candidates));
                }
                None => {
                    touched.events.insert(id);
                }
            }
        }
        Ok(())
    }

    fn addition_candidates(
        &mut self,
        id: &str,
        added: &[i64],
        shown: i64,
    ) -> Result<Option<(i64, Vec<Candidate>)>> {
        let tx = self.context.tx;
        let mut pks = added.to_vec();
        pks.push(shown);
        let mut candidates = Vec::with_capacity(pks.len());
        let mut query = tx.prepare_cached(&CANDIDATES_BY_PK)?;
        let mut rows = query.query([serde_json::to_string(&pks)?])?;
        while let Some(r) = rows.next()? {
            if r.get::<_, Option<String>>(12)?.is_some() {
                return Ok(None);
            }
            candidates.push(candidate(r)?);
        }
        drop(rows);
        let mut inputs = BTreeSet::new();
        if candidates.len() != pks.len()
            || candidates
                .iter()
                .any(|c| c.id != id || !inputs.insert(c.input_pk))
        {
            return Ok(None);
        }
        for candidate in candidates.iter().filter(|c| c.pk != shown) {
            for chain in self.input_chains(candidate.input_pk)? {
                if chain != candidate.chain
                    && tx
                        .prepare_cached(CHAIN_STATES)?
                        .query_row(params![candidate.input_pk, chain, id], |_| Ok(()))
                        .optional()?
                        .is_some()
                {
                    return Ok(None);
                }
            }
        }
        Ok(Some((shown, candidates)))
    }

    /// The chains of an input, read once per composition.
    pub(super) fn input_chains(&mut self, input_pk: i64) -> Result<Vec<i64>> {
        if let Some(chains) = self.input_chains.get(&input_pk) {
            return Ok(chains.clone());
        }
        let chains: Vec<i64> = self
            .context
            .tx
            .prepare_cached(INPUT_CHAINS)?
            .query_map([input_pk], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        self.input_chains.insert(input_pk, chains.clone());
        Ok(chains)
    }

    pub(super) fn compose_events(&mut self, mut changed: BTreeSet<String>) -> Result<()> {
        changed.append(&mut self.events);
        let mut additions = std::mem::take(&mut self.event_additions);
        additions.retain(|id, _| !changed.contains(id));
        let mut ids = changed.into_iter().peekable();
        while ids.peek().is_some() {
            let page: Vec<_> = ids.by_ref().take(page_size()).collect();
            self.compose_event_page(&page)?;
        }
        let mut ids = additions.into_iter().peekable();
        while ids.peek().is_some() {
            let page: BTreeMap<_, _> = ids.by_ref().take(page_size()).collect();
            let names: Vec<String> = page.keys().cloned().collect();
            let projections = self.event_projections(&names)?;
            let mut again = Vec::new();
            for (id, (shown, candidates)) in page {
                let row = projections.get(&id);
                if row.is_some_and(|row| row.statement_pk == shown) {
                    self.compose_event(&id, candidates, row)?;
                } else {
                    again.push(id);
                }
            }
            if !again.is_empty() {
                self.compose_event_page(&again)?;
            }
        }
        Ok(())
    }

    fn event_projections(&mut self, page: &[String]) -> Result<BTreeMap<String, ShownEvent>> {
        let tx = self.context.tx;
        let wanted: Vec<_> = page.iter().map(String::as_bytes).collect();
        let keys: Vec<i64> = crate::row_keys::written(tx, Keyed::Event, &wanted)?
            .into_values()
            .flatten()
            .collect();
        let mut rows = tx.prepare_cached(PROJECTIONS)?;
        let projections: BTreeMap<String, ShownEvent> = rows
            .query_map([serde_json::to_string(&keys)?], |row| {
                Ok((
                    row.get(1)?,
                    ShownEvent {
                        pk: row.get(0)?,
                        statement_pk: row.get(2)?,
                        place: Placement {
                            session_pk: row.get(3)?,
                            position: row.get(4)?,
                            after: row.get(5)?,
                            order: row.get(6)?,
                        },
                        kind: row.get(7)?,
                        time: Time::of(row, 8)?,
                    },
                ))
            })?
            .collect::<rusqlite::Result<_>>()?;
        Ok(projections)
    }

    fn compose_event_page(&mut self, page: &[String]) -> Result<()> {
        let tx = self.context.tx;
        let projections = self.event_projections(page)?;
        for (id, statements) in stated_events(tx, page)? {
            let row = projections.get(id);
            if !statements.is_empty() {
                self.compose_event(id, statements, row)?;
            } else if let Some(row) = row {
                self.remove_event(row.pk)?;
            }
        }
        self.insert_new_events()
    }

    /// Select from the newest chain stating this event for each input.
    /// Stated ID orders equal statements of one input on the same chain.
    fn compose_event(
        &mut self,
        id: &str,
        candidates: Vec<Candidate>,
        row: Option<&ShownEvent>,
    ) -> Result<()> {
        let resolved = self.reducer.resolve_event(id, candidates)?;
        self.show_event(row, resolved)
    }

    /// Writes events resolved together where they differ from their rows.
    pub(super) fn write_events(
        &mut self,
        resolved: Vec<ResolvedEvent>,
        existing: bool,
    ) -> Result<()> {
        let projections = if existing {
            let ids: Vec<String> = resolved.iter().map(|event| event.id.clone()).collect();
            self.event_projections(&ids)?
        } else {
            BTreeMap::new()
        };
        for event in resolved {
            let row = projections.get(&event.id);
            self.show_event(row, event)?;
        }
        self.insert_new_events()
    }
}

/// One statement of a shown event, with its fields as shown.
pub(crate) struct EventParse {
    pub pk: i64,
    pub input: String,
    pub format: String,
    pub chain: i64,
    pub start: Option<u64>,
    pub end: Option<u64>,
    pub imported: String,
    pub hash: Vec<u8>,
    pub fields: Vec<u8>,
}

/// The statements of a displayed event, including statements
/// whose stated IDs take the displayed ID through alias resolution.
pub(crate) fn event_parses(conn: &Connection, event_pk: i64) -> Result<Vec<EventParse>> {
    let id: String = conn
        .prepare_cached("SELECT id FROM event WHERE pk=?1")?
        .query_row([event_pk], |row| row.get(0))?;
    let shown = statements_shown_as(conn, &[id], crate::row_keys::read)?;
    let mut ids = Identities::new(conn);
    let mut parses = Vec::new();
    let mut reader = crate::content::Reader::default();
    each(
        conn,
        SOURCE_KEYS,
        [serde_json::to_string(&shown)?],
        |StoredEvent {
             pk,
             source: statement,
             format,
             ..
         }| {
            let mut event: Event = reader.json(conn, statement.piece.body())?;
            if let Some((session, after)) =
                ids.moved_event(statement.session.as_deref(), statement.after.as_deref())?
            {
                event.session = Some(session);
                event.after = after;
            }
            event.data = Json::Null;
            // Neither is negative (the table's rule).
            let start = statement.start.map(i64::cast_unsigned);
            let end = start
                .zip(statement.length.map(i64::cast_unsigned))
                .and_then(|(start, length)| start.checked_add(length));
            parses.push(EventParse {
                pk,
                input: statement.input,
                format,
                chain: statement.chain,
                start,
                end,
                imported: statement.imported,
                hash: statement.hash,
                fields: serde_json::to_vec(&event)?,
            });
            Ok(())
        },
    )?;
    Ok(parses)
}
