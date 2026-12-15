//! Composition that trails the statements (docs/architecture.md,
//! composition). A transaction may commit its statements without composing
//! the session rows they change. It then marks the sessions those rows
//! belong to in `compose_pending`, and removes only the composed rows that
//! select a statement it withdrew, so every composed row still names a
//! statement present. A later composition takes every mark and composes
//! each marked session whole from the statements present then, which gives
//! the rows composing each transaction in turn would have given.
use super::*;

static DEFERRED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Commit statements without composing their session rows, so that tests
/// read a transaction's statements while its composition is pending.
#[cfg(test)]
pub(crate) fn set_composition_deferred(deferred: bool) {
    DEFERRED.store(deferred, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the writer commits statements without composing them.
pub(in crate::writer) fn composition_deferred() -> bool {
    DEFERRED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether a read of session `id` must report its rows pending.
pub(crate) const SESSION_COMPOSING: &str =
    "SELECT EXISTS(SELECT 1 FROM compose_pending WHERE session_id=?1)";

/// Joins the composition the marked sessions wait for to `touched`: each
/// marked session is composed whole, and the content its deferred
/// withdrawals released is freed once the rows no longer name it.
pub(super) fn take_marks(tx: &Connection, touched: &mut ChangedNames) -> Result<()> {
    let marked: Vec<String> = tx
        .prepare_cached("DELETE FROM compose_pending RETURNING session_id")?
        .query_map([], |row| row.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    for session in marked {
        touched.compose_whole(tx, &session)?;
        touched.sessions.insert(session);
    }
    let released = tx
        .prepare_cached("DELETE FROM compose_released RETURNING content_group")?
        .query_map([], |row| row.get::<_, i64>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    touched.released_groups.extend(released);
    Ok(())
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
    let mut stated = BTreeSet::new();
    stated.append(&mut touched.sessions);
    stated.append(&mut touched.whole);
    stated.append(&mut touched.newly_stated);
    stated.append(&mut touched.named_sessions);
    stated.extend(std::mem::take(&mut touched.message_facts).into_keys());
    stated.extend(
        std::mem::take(&mut touched.event_rows)
            .into_keys()
            .flatten(),
    );
    stated.extend(
        std::mem::take(&mut touched.calls)
            .into_iter()
            .map(|(session, _)| session),
    );
    let mut messages: BTreeSet<String> =
        std::mem::take(&mut touched.messages).into_keys().collect();
    messages.extend(std::mem::take(&mut touched.message_additions).into_keys());
    for id in messages {
        for name in [work.ids.message(&id)?, id] {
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
    let mut events: BTreeSet<String> = std::mem::take(&mut touched.events);
    events.extend(std::mem::take(&mut touched.event_additions).into_keys());
    let mut sessionless = BTreeSet::new();
    for id in events {
        let sessions = tx
            .prepare_cached(
                "SELECT p.session_id FROM event_parse p WHERE pl_id_key(coalesce(p.shown_as,p.event_id))=pl_id_key(?1)
                   AND coalesce(p.shown_as,p.event_id)=?1 AND p.session_id IS NOT NULL
                 UNION SELECT s.id FROM event_parse p JOIN event e ON e.statement_pk=p.pk
                   JOIN session s ON s.pk=e.session_pk
                 WHERE pl_id_key(coalesce(p.shown_as,p.event_id))=pl_id_key(?1)
                   AND coalesce(p.shown_as,p.event_id)=?1",
            )?
            .query_map([&id], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        if sessions.is_empty() {
            sessionless.insert(id);
        }
        stated.extend(sessions);
    }
    let links = std::mem::take(&mut touched.links);
    for statement in links
        .iter()
        .chain(&std::mem::take(&mut touched.origin_links))
    {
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
    work.displaced.clear();
    work.events.clear();
    work.calls.clear();
    for session in stated {
        let shown = work.ids.session(&session)?;
        for name in [session, shown] {
            tx.prepare_cached(
                "INSERT INTO compose_pending(session_id,from_counter,marked) VALUES (?1,?2,1)
                 ON CONFLICT DO UPDATE SET marked=marked+1",
            )?
            .execute(params![name, context.counter])?;
        }
    }
    for group in std::mem::take(&mut touched.released_groups) {
        tx.prepare_cached(
            "INSERT INTO compose_released(content_group) VALUES (?1) ON CONFLICT DO NOTHING",
        )?
        .execute([group])?;
    }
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
