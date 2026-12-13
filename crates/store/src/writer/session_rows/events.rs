//! The event parse records what each chain states. Composition selects a
//! statement and projects its event's displayed identity and placement.

use super::*;
use crate::content::ContentPiece;
use crate::row_keys::Keyed;

/// Number of displayed event IDs to elect together.
static EVENTS_PER_PAGE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1024);

/// Pages of `events` IDs, so that tests cross page boundaries.
#[cfg(test)]
pub(crate) fn set_events_per_page(events: usize) {
    EVENTS_PER_PAGE.store(events, std::sync::atomic::Ordering::Relaxed);
}

fn page_size() -> usize {
    EVENTS_PER_PAGE
        .load(std::sync::atomic::Ordering::Relaxed)
        .max(1)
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
const AFFECTED_SESSIONS: &str = "SELECT DISTINCT session_id FROM event_parse
    WHERE event_id IN (SELECT value FROM json_each(?1)) AND session_id IS NOT NULL";

const NAMES: &str = "SELECT p.pk,p.event_id,p.session_id,p.after_message_id,
    p.content_group,p.content_start,p.content_length,p.data_length,e.pk,e.id
    FROM event_parse p LEFT JOIN event e ON e.statement_pk=p.pk";
const BY_IDS: &str = "p.event_id IN (SELECT value FROM json_each(?1))";
const BY_SESSION: &str = "p.session_id=?1";
const SHOWN_IN_SESSION: &str = "e.session_pk=?1
    AND (p.session_id IS NULL OR p.session_id NOT IN (SELECT value FROM json_each(?2)))";

const SHOWN_SOURCES: &str = "p.event_id=?1 OR p.pk=?2";
const OTHER_SHOWN_SOURCES: &str = "p.session_id=?1 AND p.event_id<>?2 AND p.pk<>?3";

const PROJECTIONS: &str = "SELECT pk,id,statement_pk,session_pk,position,
    after_message_id,session_order,kind,at,at_until,at_precision FROM event
    WHERE pk IN (SELECT value FROM json_each(?1))";

// Neither provenance JSON nor the source format participates in election.
const CANDIDATES: &str = "SELECT p.pk,p.event_id,p.input_pk,p.chain,i.id,p.route,p.hash,
    p.session_id,p.after_message_id,p.position,p.source_start,p.kind,p.at,
    p.content_group,p.content_start,p.content_length,p.data_length
    FROM event_parse p JOIN input_key i ON i.pk=p.input_pk
    WHERE p.event_id IN (SELECT value FROM json_each(?1))
       OR p.pk IN (SELECT value FROM json_each(?2))";

#[cfg(test)]
pub(crate) fn statement_reads() -> Vec<String> {
    [OWN, SHOWN_SOURCES, OTHER_SHOWN_SOURCES]
        .into_iter()
        .map(|filter| format!("{STATEMENT} WHERE {filter}"))
        .chain(
            [BY_IDS, BY_SESSION, SHOWN_IN_SESSION].map(|filter| format!("{NAMES} WHERE {filter}")),
        )
        .chain([AFFECTED_SESSIONS, PROJECTIONS, CANDIDATES].map(str::to_owned))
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

/// A vote and the coordinates needed to project it if it wins.
struct Candidate {
    pk: i64,
    id: String,
    input_pk: i64,
    chain: i64,
    input: String,
    route: Route,
    hash: Vec<u8>,
    session: Option<String>,
    after: Option<String>,
    position: i64,
    start: Option<i64>,
    kind: String,
    at: Option<i64>,
    piece: ContentPiece,
}

/// Where a statement's event is shown.
#[derive(PartialEq)]
struct Placement {
    session_pk: Option<i64>,
    after: Option<String>,
    position: i64,
    order: Option<Vec<u8>>,
}

impl CompositionWork<'_, '_> {
    fn event_placement(&mut self, statement: &Candidate) -> Result<Placement> {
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
                .tx()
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

    fn show_event(
        &mut self,
        row: Option<&ShownEvent>,
        id: &str,
        statement: &Candidate,
        time: (Option<i64>, Option<i64>, Option<&str>),
    ) -> Result<()> {
        let placed = self.event_placement(statement)?;
        if row.is_some_and(|row| {
            row.statement_pk == statement.pk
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
            statement.pk,
        ];
        match pk {
            Some(pk) => {
                self.context.changes.event(self.tx(), pk)?;
                self.tx()
                    .prepare_cached(
                        "UPDATE event SET session_pk=?2,position=?3,after_message_id=?4,kind=?5,
                             at=?6,at_until=?7,at_precision=?8,session_order=?9,statement_pk=?10
                         WHERE pk=?1",
                    )?
                    .execute(values)?;
            }
            None => {
                self.tx()
                    .prepare_cached(
                        "INSERT INTO event(id,session_pk,position,after_message_id,kind,at,at_until,
                             at_precision,session_order,statement_pk)
                         VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)",
                    )?
                    .execute(values)?;
                match (placed.session_pk, &placed.order) {
                    (Some(session), Some(order)) => self.context.changes.inserted_event(
                        session,
                        crate::summary::Key::event(order, id),
                        crate::summary::is_path_marker(&statement.kind),
                    ),
                    _ => self
                        .context
                        .changes
                        .new_event(self.tx().last_insert_rowid()),
                }
            }
        }
        if let Some(session) = placed.session_pk {
            self.context.changes.session(session);
        }
        Ok(())
    }

    fn remove_event(&self, pk: i64) -> Result<()> {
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
    chain: &parses::Chain<'_>,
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
        hash: prepared.hash.to_vec(),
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
    if let Some(session) = &statement.session {
        affected_session(ids, session, &mut touched.whole, &mut touched.sessions)?;
    }
    Ok(())
}

fn affected_session(
    ids: &mut Identities<'_>,
    session: &str,
    whole: &mut BTreeSet<String>,
    sessions: &mut BTreeSet<String>,
) -> Result<()> {
    let shown = ids.session(session)?;
    // An anchor can be renamed in its own session only when that session
    // records a copy. The particular anchor matters at election, not here.
    if shown != session || !ids.copies(&shown)?.is_empty() {
        whole.insert(shown);
        whole.insert(session.to_owned());
    }
    sessions.insert(session.to_owned());
    Ok(())
}

/// Retain source claims. Placement reads the final message anchors.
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
    let mut reader = crate::content::Reader::with_group_cache();
    let mut decoded = None;
    let mut ids = Identities::new(tx);
    for (i, (_, prepared)) in step.rows.events.iter().enumerate() {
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
                    crate::content::decode(&step.rows.content.get(place.group)?.body)?,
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
            touch(&mut ids, &held.source, touched)?;
        }
        let pk = store(tx, &statement)?;
        touch(&mut ids, &statement, touched)?;
        let projection = held.and_then(|held| held.shown);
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

/// A claim stated under another name votes on its destination page only.
/// Keep keys across pages, never the session's statements.
#[derive(Default)]
struct EventNames {
    ids: BTreeSet<String>,
    incoming: BTreeMap<String, Vec<i64>>,
    renamed: HashSet<i64>,
    moved: BTreeSet<i64>,
}

impl CompositionWork<'_, '_> {
    /// Other suppliers of a changed event may name different sessions.
    /// Only the set of sessions matters before message composition.
    pub(super) fn affected_event_sessions(&mut self, touched: &mut ChangedNames) -> Result<()> {
        let mut ids = touched.events.iter().peekable();
        while ids.peek().is_some() {
            let page: Vec<_> = ids.by_ref().take(page_size()).collect();
            let mut query = self.tx().prepare_cached(AFFECTED_SESSIONS)?;
            let mut rows = query.query([serde_json::to_string(&page)?])?;
            while let Some(row) = rows.next()? {
                let session: String = row.get(0)?;
                affected_session(
                    &mut self.ids,
                    &session,
                    &mut touched.whole,
                    &mut touched.sessions,
                )?;
            }
        }
        Ok(())
    }

    /// Only content-derived names follow a moved session or anchor.
    fn renamed_event(
        &mut self,
        id: &str,
        session: Option<&str>,
        after: Option<&str>,
        piece: ContentPiece,
    ) -> Result<Option<String>> {
        if let Some(session) = session
            && self.ids.moved_event(session, after)?.is_some()
        {
            let event = parses::read_event(self.tx(), &mut self.reader, piece)?;
            let shown = self.ids.event(&event, id)?.1;
            return Ok((shown != id).then_some(shown));
        }
        Ok(None)
    }

    fn name_events(
        &mut self,
        names: &mut EventNames,
        filter: &str,
        params: impl rusqlite::Params,
    ) -> Result<()> {
        let tx = self.tx();
        let mut query = tx.prepare_cached(&format!("{NAMES} WHERE {filter}"))?;
        let mut rows = query.query(params)?;
        while let Some(row) = rows.next()? {
            let pk: i64 = row.get(0)?;
            let stated: String = row.get(1)?;
            let shown = self.renamed_event(
                &stated,
                row.get::<_, Option<String>>(2)?.as_deref(),
                row.get::<_, Option<String>>(3)?.as_deref(),
                ContentPiece::of(row, 4)?,
            )?;
            if let Some(projection) = row.get::<_, Option<i64>>(8)? {
                let prior: String = row.get(9)?;
                if prior != shown.as_deref().unwrap_or(&stated) {
                    names.ids.insert(prior);
                    names.moved.insert(projection);
                }
            }
            if let Some(shown) = shown
                && names.renamed.insert(pk)
            {
                names.ids.insert(shown.clone());
                names.incoming.entry(shown).or_default().push(pk);
            }
            names.ids.insert(stated);
        }
        Ok(())
    }

    pub(super) fn compose_events(
        &mut self,
        changed: BTreeSet<String>,
        whole: &[String],
    ) -> Result<()> {
        let mut names = EventNames {
            ids: changed,
            ..Default::default()
        };
        let mut stated_sessions = BTreeSet::new();
        for session in whole {
            stated_sessions.extend(self.ids.stated(session)?);
        }
        for session in &stated_sessions {
            self.name_events(&mut names, BY_SESSION, [session])?;
        }
        let stated_json = serde_json::to_string(&stated_sessions)?;
        for session in whole {
            // A projection may remain in a session its source no longer names.
            if let Some(pk) = self.session_pk(session)? {
                self.name_events(&mut names, SHOWN_IN_SESSION, params![pk, stated_json])?;
            }
        }
        let mut dependents = std::mem::take(&mut self.events).into_iter().peekable();
        while dependents.peek().is_some() {
            let page: Vec<_> = dependents
                .by_ref()
                .take(page_size())
                .filter(|id| !names.ids.contains(id))
                .collect();
            if !page.is_empty() {
                self.name_events(&mut names, BY_IDS, [serde_json::to_string(&page)?])?;
            }
        }
        // A statement can be selected only once. Release obsolete projections
        // before assigning any destination, regardless of page order.
        for pk in std::mem::take(&mut names.moved) {
            self.remove_event(pk)?;
        }
        let mut ids = std::mem::take(&mut names.ids).into_iter().peekable();
        while ids.peek().is_some() {
            let page: Vec<_> = ids.by_ref().take(page_size()).collect();
            self.compose_event_page(&page, &names, &stated_sessions)?;
        }
        Ok(())
    }

    fn compose_event_page(
        &mut self,
        page: &[String],
        names: &EventNames,
        stated_sessions: &BTreeSet<String>,
    ) -> Result<()> {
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
                        at: row.get(8)?,
                        until: row.get(9)?,
                        precision: row.get(10)?,
                    },
                ))
            })?
            .collect::<rusqlite::Result<_>>()?;
        let mut selected: HashMap<i64, &str> = projections
            .iter()
            .map(|(id, row)| (row.statement_pk, id.as_str()))
            .collect();
        for id in page {
            if let Some(keys) = names.incoming.get(id) {
                selected.extend(keys.iter().map(|&pk| (pk, id.as_str())));
            }
        }
        let mut candidates: BTreeMap<_, Vec<Candidate>> = page
            .iter()
            .map(|id| (id.as_str(), Vec::with_capacity(1)))
            .collect();
        let mut query = tx.prepare_cached(CANDIDATES)?;
        let mut rows = query.query(params![
            serde_json::to_string(page)?,
            serde_json::to_string(&selected.keys().collect::<Vec<_>>())?,
        ])?;
        while let Some(r) = rows.next()? {
            #[cfg(test)]
            crate::writer::record::EVENT_READS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let pk = r.get(0)?;
            let destination = selected.get(&pk);
            if destination.is_none() && names.renamed.contains(&pk) {
                continue;
            }
            let id: String = r.get(1)?;
            let session: Option<String> = r.get(7)?;
            let after: Option<String> = r.get(8)?;
            let piece = ContentPiece::of(r, 13)?;
            // A name discovered in one session may also be a copy's stated
            // ID outside the sessions visited above. Check that claim's own
            // identity before allowing it to compete under the stated name.
            if destination.is_none()
                && (!stated_sessions.is_empty() || !names.incoming.is_empty())
                && let Some(session) = &session
                && !stated_sessions.contains(session)
                && self
                    .renamed_event(&id, Some(session), after.as_deref(), piece)?
                    .is_some()
            {
                continue;
            }
            let shown = destination.copied().unwrap_or(&id);
            let votes = candidates.get_mut(shown).expect("destination in page");
            votes.push(Candidate {
                pk,
                id,
                input_pk: r.get(2)?,
                chain: r.get(3)?,
                input: r.get(4)?,
                route: r.name(5)?,
                hash: r.get(6)?,
                session,
                after,
                position: r.get(9)?,
                start: r.get(10)?,
                kind: r.get(11)?,
                at: r.get(12)?,
                piece,
            });
        }
        for (id, statements) in candidates {
            let row = projections.get(id);
            if !statements.is_empty() {
                self.compose_event(id, statements, row)?;
            } else if let Some(row) = row {
                self.remove_event(row.pk)?;
            }
        }
        Ok(())
    }

    /// Select from the newest chain stating this event for each input.
    /// Stated ID orders equal votes of one input on the same chain.
    fn compose_event(
        &mut self,
        id: &str,
        mut candidates: Vec<Candidate>,
        row: Option<&ShownEvent>,
    ) -> Result<()> {
        let tx = self.tx();
        self.facts
            .keep_newest_chains(tx, &mut candidates, |r| (r.input_pk, r.chain))?;
        let winner = candidates
            .iter()
            .min_by_key(|r| {
                (
                    compose::value_order(r.route, &r.hash, &r.input),
                    r.chain,
                    &r.id,
                )
            })
            .expect("at least one retained statement");
        let time = match row {
            _ if winner.at.is_none() => (None, None, None),
            Some(row)
                if row.statement_pk == winner.pk && !self.context.changes.event_touched(row.pk) =>
            {
                (row.at, row.until, row.precision.as_deref())
            }
            _ => {
                let event: Event = self.reader.json(tx, winner.piece.body())?;
                let time = crate::encoding::TimeColumns::of(event.at, event.time_accuracy());
                (time.at, time.until, time.precision_name())
            }
        };
        self.show_event(row, id, winner, time)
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
