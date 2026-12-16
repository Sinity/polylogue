//! Composition that trails the statements (docs/architecture.md,
//! composition). A transaction may commit its statements without composing
//! the session rows they change. It then marks the sessions those rows
//! belong to in `compose_pending`, and removes only the composed rows that
//! select a statement it withdrew, so every composed row still names a
//! statement present. A later composition takes every mark and composes
//! each marked session whole from the statements present then, which gives
//! the rows composing each transaction in turn would have given.
use super::*;

/// Whether a read of session `id` must report its rows pending.
pub(crate) const SESSION_COMPOSING: &str =
    "SELECT EXISTS(SELECT 1 FROM compose_pending WHERE session_id=?1)";

/// The sessions `touched` names or reaches directly: those it states, the
/// sessions stating or showing its messages and events, and the ends of
/// its links. `sessionless` gets the events no session states.
fn touched_sessions(
    tx: &Connection,
    ids: &mut Identities<'_>,
    touched: &ChangedNames,
    sessionless: &mut BTreeSet<String>,
) -> Result<BTreeSet<String>> {
    let mut stated = BTreeSet::new();
    stated.extend(touched.sessions.iter().cloned());
    stated.extend(touched.whole.iter().cloned());
    stated.extend(touched.newly_stated.iter().cloned());
    stated.extend(touched.named_sessions.iter().cloned());
    stated.extend(touched.message_facts.keys().cloned());
    stated.extend(touched.event_rows.keys().flatten().cloned());
    stated.extend(touched.calls.iter().map(|(session, _)| session.clone()));
    let messages = touched
        .messages
        .keys()
        .chain(touched.message_additions.keys());
    for id in messages {
        for name in [ids.message(id)?, id.clone()] {
            stated.extend(
                tx.prepare_cached(
                    "SELECT DISTINCT session_id FROM message_parse
                     WHERE pl_id_key(message_id)=pl_id_key(?1) AND message_id=?1
                     UNION SELECT s.id FROM message m JOIN session s ON s.pk=m.session_pk WHERE m.id=?1",
                )?
                .query_map([&name], |row| row.get::<_, String>(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?,
            );
        }
    }
    for id in touched.events.iter().chain(touched.event_additions.keys()) {
        let sessions = tx
            .prepare_cached(
                "SELECT p.session_id FROM event_parse p WHERE pl_id_key(coalesce(p.shown_as,p.event_id))=pl_id_key(?1)
                   AND coalesce(p.shown_as,p.event_id)=?1 AND p.session_id IS NOT NULL
                 UNION SELECT s.id FROM event_parse p JOIN event e ON e.statement_pk=p.pk
                   JOIN session s ON s.pk=e.session_pk
                 WHERE pl_id_key(coalesce(p.shown_as,p.event_id))=pl_id_key(?1)
                   AND coalesce(p.shown_as,p.event_id)=?1",
            )?
            .query_map([id], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        if sessions.is_empty() {
            sessionless.insert(id.clone());
        }
        stated.extend(sessions);
    }
    for statement in touched.links.iter().chain(&touched.origin_links) {
        let (parent, child, ..): (
            String,
            String,
            String,
            Option<String>,
            Option<String>,
            Option<String>,
        ) = serde_json::from_slice(statement)?;
        stated.insert(parent);
        stated.insert(child);
    }
    for &pk in &touched.withdrawn_members {
        stated.extend(
            tx.prepare_cached(
                "SELECT s.id FROM message m JOIN session s ON s.pk=m.session_pk WHERE m.pk=?1",
            )?
            .query_row([pk], |row| row.get::<_, String>(0))
            .optional()?,
        );
    }
    for &statement in &touched.withdrawn_events {
        stated.extend(
            tx.prepare_cached(
                "SELECT s.id FROM event e JOIN session s ON s.pk=e.session_pk WHERE e.statement_pk=?1",
            )?
            .query_row([statement], |row| row.get::<_, String>(0))
            .optional()?,
        );
    }
    Ok(stated)
}

/// Before `touched` composes at once: composes the marked components its
/// change reaches, whose stored rows its incremental composition would
/// read. Marked components it does not reach stay for the composition
/// thread.
pub(in crate::writer) fn compose_reached_marks(
    context: &Context<'_>,
    touched: &ChangedNames,
) -> Result<()> {
    let tx = context.tx;
    if !tx.exists("SELECT EXISTS(SELECT 1 FROM compose_pending)", [])? {
        return Ok(());
    }
    let mut ids = Identities::new(tx);
    let seeds = touched_sessions(tx, &mut ids, touched, &mut BTreeSet::new())?;
    let reached = super::component::closure(tx, &mut ids, seeds)?;
    super::component::compose_marks_among(context, &reached)
}

/// Commits `touched`'s statements with their session rows pending. Shown
/// documents and events no session states are composed now: no session
/// mark can name them.
pub(in crate::writer) fn defer(
    context: &Context<'_>,
    mut touched: ChangedNames,
) -> Result<super::super::record::MessageWork> {
    let tx = context.tx;
    let mut work = CompositionWork::new(context, Identities::new(tx));
    let mut sessionless = BTreeSet::new();
    let mut stated = touched_sessions(tx, &mut work.ids, &touched, &mut sessionless)?;
    // Rows that select a withdrawn statement leave now; the rows they
    // displace are composed with their sessions.
    for pk in std::mem::take(&mut touched.withdrawn_members) {
        let shown: Option<(i64, String, String)> = tx
            .prepare_cached(
                "SELECT m.session_pk,m.id,s.id FROM message m JOIN session s ON s.pk=m.session_pk
                 WHERE m.pk=?1",
            )?
            .query_row([pk], |row| <(i64, String, String)>::try_from(row))
            .optional()?;
        if let Some((session_pk, id, session)) = shown {
            work.remove_message(pk, session_pk, &id)?;
            stated.insert(session);
        }
    }
    for statement in std::mem::take(&mut touched.withdrawn_events) {
        let shown: Option<(i64, Option<String>)> = tx
            .prepare_cached(
                "SELECT e.pk,s.id FROM event e LEFT JOIN session s ON s.pk=e.session_pk
                 WHERE e.statement_pk=?1",
            )?
            .query_row([statement], |row| <(i64, Option<String>)>::try_from(row))
            .optional()?;
        if let Some((pk, session)) = shown {
            work.remove_event(pk)?;
            stated.extend(session);
        }
    }
    // The events that followed a removed message are placed again with
    // their sessions.
    for event in std::mem::take(&mut work.events) {
        stated.extend(
            tx.prepare_cached(
                "SELECT DISTINCT session_id FROM event_parse
                 WHERE pl_id_key(coalesce(shown_as,event_id))=pl_id_key(?1)
                   AND coalesce(shown_as,event_id)=?1 AND session_id IS NOT NULL",
            )?
            .query_map([&event], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?,
        );
    }
    work.displaced.clear();
    work.calls.clear();
    // Every session whose composition reads what changed is marked: the
    // component of the sessions the change names.
    for name in super::component::closure(tx, &mut work.ids, stated)? {
        tx.prepare_cached(
            "INSERT INTO compose_pending(session_id,from_counter,marked_at) VALUES (?1,?2,?2)
             ON CONFLICT DO UPDATE SET marked_at=excluded.marked_at",
        )?
        .execute(params![name, context.counter])?;
    }
    for group in std::mem::take(&mut touched.released_groups) {
        tx.prepare_cached(
            "INSERT INTO compose_released(content_group) VALUES (?1) ON CONFLICT DO NOTHING",
        )?
        .execute([group])?;
    }
    super::component::release_unless_pending(tx)?;
    // A block row holds the text it names, so texts nothing else holds
    // can leave whatever composition is pending.
    let mut released_texts = std::mem::take(&mut work.released_texts);
    released_texts.append(&mut touched.released_texts);
    let now = ChangedNames {
        counter: touched.counter,
        events: sessionless,
        documents: std::mem::take(&mut touched.documents),
        released_texts,
        ..ChangedNames::default()
    };
    drop(work);
    compose_now(context, now)
}
