//! The event parse records what each chain states. Composition selects a
//! statement and projects its event's displayed identity and placement.

use super::*;
use crate::content::ContentPiece;
use crate::row_keys::Keyed;

/// The shown event IDs one page of a composition reads the statements of,
/// at least: the IDs a row and its statements name are never split.
static EVENTS_PER_PAGE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1024);

/// Pages of `events` IDs, so that tests cross page boundaries.
#[cfg(test)]
pub(crate) fn set_events_per_page(events: usize) {
    EVENTS_PER_PAGE.store(events, std::sync::atomic::Ordering::Relaxed);
}

/// The IDs a statement ties together: the ID its event is shown under, its
/// stated ID and the ID of its previous projection. A page holds every ID
/// of a group or none, so a row and every statement naming it are composed
/// together.
#[derive(Default)]
pub(super) struct IdGroups {
    parent: HashMap<String, String>,
    moved: BTreeSet<i64>,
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
        for id in &ids[1..] {
            let first = self.root(ids[0]);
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
    at: Option<i64>,
    hash: Vec<u8>,
    imported: String,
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

/// A retained statement and the projection that currently selects it.
struct StoredEvent {
    pk: i64,
    source: EventStatement,
    shown: Option<(i64, String)>,
    format: String,
}

const STATEMENT: &str = "SELECT p.pk,p.input_pk,i.id,p.chain,p.event_id,p.session_id,
    p.after_message_id,p.route,p.position,p.source_start,p.source_length,p.kind,p.at,
    p.hash,p.imported_sources,p.content_group,p.content_start,p.content_length,p.data_length,
    e.pk,e.id,i.origin
 FROM event_parse p JOIN input_key i ON i.pk=p.input_pk
 LEFT JOIN event e ON e.statement_pk=p.pk";

const OWN: &str = "p.input_pk=?2 AND p.chain=?3
    AND p.event_id IN (SELECT value FROM json_each(?1))";
const BY_ID: &str = "p.event_id=?1";
const BY_IDS: &str = "p.event_id IN (SELECT value FROM json_each(?1))";
const BY_SESSION: &str = "p.session_id=?1";
const SHOWN_IN_SESSION: &str = "e.session_pk=?1
    AND (p.session_id IS NULL OR p.session_id NOT IN (SELECT value FROM json_each(?2)))";
const FOR_PAGE: &str = "p.event_id IN (SELECT value FROM json_each(?1))
    OR p.pk IN (SELECT value FROM json_each(?2))";
const SHOWN_SOURCES: &str = "p.event_id=?1 OR p.pk=?2";
const OTHER_SHOWN_SOURCES: &str = "p.session_id=?1 AND p.event_id<>?2 AND p.pk<>?3";

const PROJECTIONS: &str = "SELECT pk,id,statement_pk,session_pk,position,
    after_message_id,session_order,kind,at,at_until,at_precision FROM event
    WHERE pk IN (SELECT value FROM json_each(?1))";

#[cfg(test)]
pub(crate) fn statement_reads() -> Vec<String> {
    [
        OWN,
        BY_ID,
        BY_IDS,
        BY_SESSION,
        SHOWN_IN_SESSION,
        FOR_PAGE,
        SHOWN_SOURCES,
        OTHER_SHOWN_SOURCES,
    ]
    .into_iter()
    .map(|filter| format!("{STATEMENT} WHERE {filter}"))
    .chain([PROJECTIONS.to_owned()])
    .chain(replacement_reads(StatementKind::Event))
    .collect()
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
        #[cfg(test)]
        crate::writer::record::EVENT_READS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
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
                at: r.get(12)?,
                hash: r.get(13)?,
                imported: r.get(14)?,
                piece: ContentPiece::of(r, 15)?,
            },
            shown: r
                .get::<_, Option<i64>>(19)?
                .map(|pk| Ok::<_, rusqlite::Error>((pk, r.get(20)?)))
                .transpose()?,
            format: r.get(21)?,
        })?;
    }
    Ok(())
}

fn store(tx: &Connection, statement: &EventStatement) -> Result<i64> {
    Ok(tx.prepare_cached(
        "INSERT INTO event_parse(input_pk,chain,event_id,session_id,route,position,source_start,
             source_length,after_message_id,kind,at,hash,imported_sources,
             content_group,content_start,content_length,data_length)
         VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17)
         ON CONFLICT(input_pk,chain,event_id) DO UPDATE SET session_id=excluded.session_id,route=excluded.route,
             position=excluded.position,source_start=excluded.source_start,source_length=excluded.source_length,
             after_message_id=excluded.after_message_id,kind=excluded.kind,at=excluded.at,hash=excluded.hash,
             imported_sources=excluded.imported_sources,
             content_group=excluded.content_group,content_start=excluded.content_start,
             content_length=excluded.content_length,data_length=excluded.data_length
         RETURNING pk",
    )?
    .query_row(params![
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
    ], |row| row.get(0))?)
}

struct ShownEvent {
    pk: i64,
    statement_pk: i64,
    place: Placement,
    kind: String,
    at: Option<i64>,
    until: Option<i64>,
    precision: Option<String>,
}

/// Projects retained event statements at their displayed positions.
struct EventRows<'a, 'c> {
    tx: &'c Connection,
    changes: &'a ChangeSummary,
    counter: i64,
    ids: &'a mut Identities<'c>,
    /// Session rows by shown ID, created as needed.
    sessions: &'a mut BTreeMap<String, i64>,
}

/// Where a statement's event is shown.
#[derive(PartialEq)]
struct Placement {
    session_pk: Option<i64>,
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
        let (after_position, after_order) = match &after {
            Some(after) if statement.position < 0 || statement.at.is_none() => self
                .tx
                .prepare_cached(
                    "SELECT p.position,m.session_order FROM message m
                     JOIN message_parse p ON p.pk=m.statement_pk WHERE m.id=?1",
                )?
                .query_row([after], |r| {
                    Ok((r.get::<_, Option<i64>>(0)?, r.get::<_, Option<Vec<u8>>>(1)?))
                })
                .optional()?
                .unwrap_or_default(),
            _ => (None, None),
        };
        let position = if statement.position >= 0 {
            statement.position
        } else {
            after_position.unwrap_or(0)
        };
        // An untimed event follows the order time of the message it follows.
        let order_time = statement.at.or_else(|| {
            after_order
                .as_deref()
                .and_then(crate::encoding::order_time_of)
        });
        let order = session.as_ref().map(|_| {
            crate::encoding::message_order_key(
                order_time,
                &statement.input,
                position,
                statement.start.unwrap_or(0),
            )
        });
        Ok(Placement {
            session_pk: session.map(|(_, pk)| pk),
            after,
            position,
            order,
        })
    }

    fn show(
        &mut self,
        row: Option<&ShownEvent>,
        id: &str,
        statement_pk: i64,
        statement: &EventStatement,
        time: (Option<i64>, Option<i64>, Option<&str>),
    ) -> Result<()> {
        let placed = self.placement(statement)?;
        if row.is_some_and(|row| {
            row.statement_pk == statement_pk
                && row.place == placed
                && row.kind == statement.kind
                && (row.at, row.until, row.precision.as_deref()) == time
        }) {
            return Ok(());
        }
        let pk = row.map(|row| row.pk);
        let key: &dyn rusqlite::ToSql = match &pk {
            Some(pk) => pk,
            None => &id,
        };
        let values = params![
            key,
            placed.session_pk,
            placed.position,
            placed.after,
            statement.kind,
            time.0,
            time.1,
            time.2,
            placed.order,
            statement_pk,
        ];
        match pk {
            Some(pk) => {
                self.changes.event(self.tx, pk)?;
                self.tx
                    .prepare_cached(
                        "UPDATE event SET session_pk=?2,position=?3,after_message_id=?4,kind=?5,
                             at=?6,at_until=?7,at_precision=?8,session_order=?9,statement_pk=?10
                         WHERE pk=?1",
                    )?
                    .execute(values)?;
            }
            None => {
                self.tx
                    .prepare_cached(
                        "INSERT INTO event(id,session_pk,position,after_message_id,kind,at,at_until,
                             at_precision,session_order,statement_pk)
                         VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)",
                    )?
                    .execute(values)?;
                match (placed.session_pk, &placed.order) {
                    (Some(session), Some(order)) => self.changes.inserted_event(
                        session,
                        crate::summary::Key::event(order, id),
                        crate::summary::is_path_marker(&statement.kind),
                    ),
                    _ => self.changes.new_event(self.tx.last_insert_rowid()),
                }
            }
        }
        if let Some(session) = placed.session_pk {
            self.changes.session(session);
        }
        Ok(())
    }

    fn remove(&self, pk: i64) -> Result<()> {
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

/// One part's statement, before any earlier delivery of this event adds
/// its imported source references.
fn event_statement(
    chain: &parses::Chain<'_>,
    step: &ParsePart,
    index: usize,
    id: &str,
    piece: ContentPiece,
    mut sources: Vec<polylogue_model::bundle::StatedSource>,
) -> Result<EventStatement> {
    let row = &step.output.events[index];
    let event = &row.event;
    let imported = row.imported.as_ref();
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
        start: Some(range.0 as i64),
        length: Some(range.1 as i64 - range.0 as i64),
        kind: event.kind.clone(),
        at: event.at.map(Timestamp::unix_ms),
        hash: step.prepared.events[index].hash.to_vec(),
        imported: serde_json::to_string(&sources)?,
        piece,
    })
}

/// A changed event needs its own group of statements. Read the whole
/// session's events only if an alias can give other stated IDs that same
/// shown ID.
fn touch(
    ids: &mut Identities<'_>,
    statement: &EventStatement,
    touched: &mut ChangedNames,
) -> Result<()> {
    touched.events.insert(statement.id.clone());
    affected_session(ids, statement, &mut touched.whole, &mut touched.sessions)
}

fn affected_session(
    ids: &mut Identities<'_>,
    statement: &EventStatement,
    whole: &mut BTreeSet<String>,
    sessions: &mut BTreeSet<String>,
) -> Result<()> {
    if let Some(session) = &statement.session {
        let shown = ids.session(session)?;
        let renamed = ids
            .moved_event(session, statement.after.as_deref())?
            .is_some();
        if renamed || !ids.copies(&shown)?.is_empty() {
            whole.insert(shown);
            whole.insert(session.clone());
        }
        sessions.insert(session.clone());
    }
    Ok(())
}

/// Writes every statement under its source key. An unclaimed display ID
/// can be projected immediately with the statement already in hand.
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
    let mut unique = HashSet::new();
    let mut repeated = HashSet::new();
    for id in &stated_ids {
        if !unique.insert(id.as_str()) {
            repeated.insert(id.as_str());
        }
    }
    let wanted: Vec<_> = unique.into_iter().map(str::as_bytes).collect();
    let shown = crate::row_keys::written(tx, Keyed::Event, &wanted)?;
    let mut stored = HashMap::new();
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
    let mut inserted = HashSet::new();
    let mut reader = crate::content::Reader::with_group_cache();
    let mut decoded = None;
    let mut ids = Identities::new(tx);
    let mut sessions = BTreeMap::new();
    let mut rows = EventRows {
        tx,
        changes: chain.changes,
        counter: touched.counter,
        ids: &mut ids,
        sessions: &mut sessions,
    };
    for (i, (row, prepared)) in step
        .output
        .events
        .iter()
        .zip(&step.prepared.events)
        .enumerate()
    {
        let event = &row.event;
        let id = &stated_ids[i];
        let replaces = touched
            .replaced
            .get_mut(&(chain.input_pk, chain.chain))
            .is_some_and(|restated| restated.rows.events.insert(id.clone(), true) != Some(true));
        let held = stored.remove(id);
        let own = held.as_ref().map(|held| &held.source);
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
                earlier_sources = serde_json::from_str::<Vec<polylogue_model::bundle::StatedSource>>(
                    &own.imported,
                )?;
            }
            if held == incoming {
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
        if let Some(held) = held.as_ref() {
            if held.source.says_the_same(&statement) {
                if repeated.contains(id.as_str()) {
                    stored.insert(
                        id.clone(),
                        stored_event(held.pk, statement, held.shown.clone()),
                    );
                }
                continue;
            }
            if held.source.piece.group != piece.group {
                touched.released_groups.insert(held.source.piece.group);
            }
            if let Some((pk, _)) = held.shown {
                chain.changes.event(tx, pk)?;
            }
            touch(rows.ids, &held.source, touched)?;
        }
        let pk = store(tx, &statement)?;
        let projection = if let Some(held) = held {
            touch(rows.ids, &statement, touched)?;
            held.shown
        } else {
            let shown_id = rows.shown_id(&statement, || -> Result<Event> {
                let mut event = event.clone();
                if row.stored_fields.is_empty() {
                    event.data = step.prepared.event_data(i)?;
                }
                Ok(event)
            })?;
            let taken = inserted.contains(&shown_id)
                || if shown_id == *id {
                    shown.contains_key(id.as_bytes())
                } else {
                    crate::row_keys::written_rows(tx, Keyed::Event, &shown_id)? != "[]"
                };
            if taken {
                touch(rows.ids, &statement, touched)?;
                None
            } else {
                let time = crate::encoding::TimeColumns::of(event.at, event.time_accuracy());
                rows.show(
                    None,
                    &shown_id,
                    pk,
                    &statement,
                    (time.at, time.until, time.precision_name()),
                )?;
                inserted.insert(shown_id.clone());
                touched.sessions.extend(statement.session.clone());
                Some((tx.last_insert_rowid(), shown_id))
            }
        };
        if repeated.contains(id.as_str()) {
            stored.insert(id.clone(), stored_event(pk, statement, projection));
        }
    }
    Ok(())
}

fn stored_event(pk: i64, source: EventStatement, shown: Option<(i64, String)>) -> StoredEvent {
    StoredEvent {
        pk,
        source,
        shown,
        format: String::new(),
    }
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
    let mut ids = Identities::new(tx);
    let mut missing = restated
        .events
        .iter()
        .filter(|(_, seen)| !**seen)
        .map(|(id, _)| id);
    loop {
        let page: Vec<_> = missing
            .by_ref()
            .take(
                EVENTS_PER_PAGE
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .max(1),
            )
            .collect();
        if page.is_empty() {
            break;
        }
        let mut withdrawn = Vec::new();
        each(
            tx,
            OWN,
            params![serde_json::to_string(&page)?, input_pk, chain],
            |event| {
                touch(&mut ids, &event.source, touched)?;
                if let Some((_, shown)) = event.shown {
                    touched.events.insert(shown);
                }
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

    fn note_event(&mut self, groups: &mut IdGroups, event: StoredEvent) -> Result<()> {
        let id = self.shown_event_id(&event.source)?;
        if let Some((pk, prior)) = event.shown
            && prior != id
        {
            groups.join(&[&id, &event.source.id, &prior]);
            groups.moved.insert(pk);
        } else {
            groups.join(&[&id, &event.source.id]);
        }
        Ok(())
    }

    /// A shared event can name different sessions in different inputs.
    /// Visit those sessions together before expanding whole-session work.
    pub(super) fn changed_event_groups(&mut self, touched: &mut ChangedNames) -> Result<IdGroups> {
        let tx = self.context.tx;
        let mut groups = IdGroups::default();
        let mut ids = touched.events.iter();
        let page_size = EVENTS_PER_PAGE
            .load(std::sync::atomic::Ordering::Relaxed)
            .max(1);
        loop {
            let page: Vec<_> = ids.by_ref().take(page_size).collect();
            if page.is_empty() {
                break;
            }
            for id in &page {
                groups.join(&[id]);
            }
            each(tx, BY_IDS, [serde_json::to_string(&page)?], |event| {
                affected_session(
                    &mut self.ids,
                    &event.source,
                    &mut touched.whole,
                    &mut touched.sessions,
                )?;
                self.note_event(&mut groups, event)
            })?;
        }
        Ok(groups)
    }

    /// Discover connected IDs with a streaming pass, then select from each
    /// page's retained statements. Aliases can join several stated and
    /// displayed IDs, which must stay on the same page.
    pub(super) fn compose_events(
        &mut self,
        mut groups: IdGroups,
        changed: BTreeSet<String>,
        whole: &[String],
    ) -> Result<()> {
        let tx = self.context.tx;
        for id in std::mem::take(&mut self.events) {
            if !changed.contains(&id) {
                groups.join(&[&id]);
                each(tx, BY_ID, [&id], |event| {
                    self.note_event(&mut groups, event)
                })?;
            }
        }
        let mut stated_sessions = BTreeSet::new();
        for session in whole {
            stated_sessions.extend(self.ids.stated(session)?);
        }
        for session in &stated_sessions {
            each(tx, BY_SESSION, [session], |event| {
                if !changed.contains(&event.source.id) {
                    self.note_event(&mut groups, event)?;
                }
                Ok(())
            })?;
        }
        let stated_sessions = serde_json::to_string(&stated_sessions)?;
        for session in whole {
            // A projection may remain in a session its source no longer names.
            if let Some(pk) = self.session_pk(session)? {
                each(
                    tx,
                    SHOWN_IN_SESSION,
                    params![pk, stated_sessions],
                    |event| {
                        if !changed.contains(&event.source.id) {
                            self.note_event(&mut groups, event)?;
                        }
                        Ok(())
                    },
                )?;
            }
        }
        // Release previous projections of statements whose displayed ID
        // changed before any page assigns its new winners.
        for pk in std::mem::take(&mut groups.moved) {
            self.event_rows().remove(pk)?;
        }
        for page in groups.pages(EVENTS_PER_PAGE.load(std::sync::atomic::Ordering::Relaxed)) {
            self.compose_event_page(&page, &changed)?;
        }
        Ok(())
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

    fn compose_event_page(&mut self, page: &[String], changed: &BTreeSet<String>) -> Result<()> {
        let tx = self.context.tx;
        let wanted: Vec<_> = page.iter().map(String::as_bytes).collect();
        let keys: Vec<i64> = crate::row_keys::written(tx, Keyed::Event, &wanted)?
            .into_values()
            .flatten()
            .collect();
        let mut rows = tx.prepare_cached(PROJECTIONS)?;
        let mut projections: BTreeMap<String, ShownEvent> = rows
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
                        at: row.get(8)?,
                        until: row.get(9)?,
                        precision: row.get(10)?,
                    },
                ))
            })?
            .collect::<rusqlite::Result<_>>()?;
        let in_page: BTreeSet<_> = page.iter().map(String::as_str).collect();
        let selected: Vec<_> = projections.values().map(|row| row.statement_pk).collect();
        let mut candidates = BTreeMap::<String, Vec<StoredEvent>>::new();
        each(
            tx,
            FOR_PAGE,
            params![
                serde_json::to_string(page)?,
                serde_json::to_string(&selected)?
            ],
            |event| {
                let id = self.shown_event_id(&event.source)?;
                if in_page.contains(id.as_str()) {
                    candidates.entry(id).or_default().push(event);
                }
                Ok(())
            },
        )?;
        for (id, statements) in candidates {
            self.compose_event(&id, statements, projections.remove(&id), changed)?;
        }
        for row in projections.into_values() {
            self.event_rows().remove(row.pk)?;
        }
        Ok(())
    }

    /// Chooses from each input's newest chain, by route, value hash and
    /// input. Stated ID orders two statements of the same event on one chain.
    fn compose_event(
        &mut self,
        id: &str,
        mut candidates: Vec<StoredEvent>,
        row: Option<ShownEvent>,
        changed: &BTreeSet<String>,
    ) -> Result<()> {
        let tx = self.context.tx;
        self.facts
            .keep_newest_chains(tx, &mut candidates, |r| (r.source.input_pk, r.source.chain))?;
        candidates.sort_by(|a, b| {
            let (a, b) = (&a.source, &b.source);
            (&a.input, a.chain, &a.id).cmp(&(&b.input, b.chain, &b.id))
        });
        let winner = compose::value(
            &candidates
                .iter()
                .map(|r| {
                    let r = &r.source;
                    (r.route, r.hash.as_slice(), r.input.as_str())
                })
                .collect::<Vec<_>>(),
        )
        .expect("at least one retained statement");
        let winner = &candidates[winner];
        let time = match &row {
            Some(row) if row.statement_pk == winner.pk && !changed.contains(&winner.source.id) => {
                (row.at, row.until, row.precision.as_deref())
            }
            _ => {
                let event: Event = self.reader.json(tx, winner.source.piece.body())?;
                let time = crate::encoding::TimeColumns::of(event.at, event.time_accuracy());
                (time.at, time.until, time.precision_name())
            }
        };
        self.event_rows()
            .show(row.as_ref(), id, winner.pk, &winner.source, time)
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

/// The retained statements of a displayed event, including statements
/// whose stated IDs take the displayed ID through alias resolution.
pub(crate) fn event_parses(conn: &Connection, event_pk: i64) -> Result<Vec<EventParse>> {
    let (id, session, after, selected): (String, Option<String>, Option<String>, i64) = conn
        .prepare_cached(
            "SELECT e.id,s.id,e.after_message_id,e.statement_pk FROM event e
             LEFT JOIN session s ON s.pk=e.session_pk WHERE e.pk=?1",
        )?
        .query_row([event_pk], |row| {
            <(String, Option<String>, Option<String>, i64)>::try_from(row)
        })?;
    let mut ids = Identities::new(conn);
    let stated_sessions = match session {
        Some(session) => {
            let mut sources = ids.copies(&session)?;
            // A statement in the displayed session can have a different
            // ID only when its preceding message was named through a copy.
            if let Some(after) = after
                && ids.stated_messages(&after)?.len() > 1
            {
                sources.push(session);
            }
            sources
        }
        _ => Vec::new(),
    };
    let mut parses = Vec::new();
    let mut reader = crate::content::Reader::default();
    let mut collect = |StoredEvent {
                           pk,
                           source: statement,
                           format,
                           ..
                       }| {
        let mut event = parses::read_event(conn, &mut reader, statement.piece)?;
        let (moved, shown) = ids.event(&event, &statement.id)?;
        if shown != id && pk != selected {
            return Ok(());
        }
        if let Some(moved) = moved {
            event = moved;
        }
        event.data = Json::Null;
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
    };
    each(conn, SHOWN_SOURCES, params![id, selected], &mut collect)?;
    for stated in stated_sessions {
        each(
            conn,
            OTHER_SHOWN_SOURCES,
            params![stated, id, selected],
            &mut collect,
        )?;
    }
    Ok(parses)
}
