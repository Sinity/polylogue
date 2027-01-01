//! Which of a branched session's messages lie on the path from its newest
//! active leaf to the root (`on_active_path` 1) and which on an abandoned
//! branch (0). An explicit empty-path marker puts every message off the path.
//! Without a valid path marker activity stays NULL: unknown, read as on the path.
//!
//! Repeated markers share an event row. Revision, capture and record order
//! choose each input's latest marker; known event time and content identity
//! resolve different inputs without depending on row insertion order.
//!
//! The walk follows each parent to the row that shows it, in whichever
//! session that is: a message two conversations state is stored in one of
//! them, and the other's path runs through it. The message IDs the walk read
//! outside the session's rows are kept (`active_path_elsewhere`), so that a
//! change of one of those rows computes the path again. The walk and the
//! marks it writes belong to the same row transaction.

use crate::Result;
use rusqlite::{Connection, OptionalExtension};

pub(crate) fn is_marker(kind: &str) -> bool {
    matches!(
        kind,
        "active_leaf" | "active_path_empty" | "active_path_unknown"
    )
}

type Mark = (i64, Option<i64>);

/// Only insertions can extend a previously published path. Replacements,
/// withdrawals and dependencies outside the session need the general walk.
pub(crate) enum PathChange {
    Inserts {
        messages: usize,
        marker: Option<String>,
    },
    Walk,
}

impl Default for PathChange {
    fn default() -> Self {
        Self::Inserts {
            messages: 0,
            marker: None,
        }
    }
}

impl PathChange {
    pub(crate) fn insert_message(&mut self) {
        if let Self::Inserts { messages, .. } = self {
            *messages += 1;
        }
    }

    pub(crate) fn insert_marker(&mut self, id: &str) {
        if let Self::Inserts { marker, .. } = self
            && marker.replace(id.to_owned()).is_some()
        {
            *self = Self::Walk;
        }
    }

    pub(super) fn publish(self, conn: &Connection, session: i64) -> Result<Vec<Mark>> {
        if let Self::Inserts {
            messages,
            marker: Some(marker),
        } = self
            && let Some(moved) = extension(conn, session, &marker, messages)?
        {
            set_marks(conn, &moved)?;
            return Ok(moved);
        }
        publish(conn, session)
    }
}

/// Prove both winners from record order. Without aliases, the two ends of
/// the marker source index bound every possible statement of this session.
/// One chain has one revision rank. Exclude Hermes, whose snapshot rows
/// can remain NULL even with a known leaf, and walks with external edges.
fn extension(
    conn: &Connection,
    session: i64,
    marker: &str,
    inserted: usize,
) -> Result<Option<Vec<Mark>>> {
    let single: bool = conn.prepare_cached(
        "SELECT NOT EXISTS(SELECT 1 FROM session_alias WHERE session_id=s.id)
         AND NOT EXISTS(SELECT 1 FROM active_path_elsewhere WHERE session_pk=s.pk)
         AND EXISTS (
           SELECT 1 FROM (
             SELECT input_pk, chain FROM event_parse INDEXED BY event_marker_source
             WHERE session_id=s.id AND kind IN ('active_leaf','active_path_empty','active_path_unknown')
             ORDER BY input_pk, chain LIMIT 1
           ) first JOIN input_key i ON i.pk=first.input_pk
           WHERE i.origin <> 'hermes' AND (first.input_pk,first.chain) = (
             SELECT input_pk, chain FROM event_parse INDEXED BY event_marker_source
             WHERE session_id=s.id AND kind IN ('active_leaf','active_path_empty','active_path_unknown')
             ORDER BY input_pk DESC, chain DESC LIMIT 1
           ))
         FROM session s WHERE s.pk=?1"
    )?.query_row([session], |r| r.get(0))?;
    if !single {
        return Ok(None);
    }
    // A tie or an intervening non-leaf needs the full selection rule.
    let mut latest = conn.prepare_cached(
        "SELECT id,position,CASE WHEN kind='active_leaf' THEN after_message_id END
         FROM event INDEXED BY event_session WHERE session_pk=?1 ORDER BY position DESC LIMIT 3",
    )?;
    let mut rows = latest.query([session])?;
    let Some(row) = rows.next()? else {
        return Ok(None);
    };
    let (id, position, leaf): (String, i64, Option<String>) = row.try_into()?;
    let Some(mut next) = leaf.filter(|_| id == marker) else {
        return Ok(None);
    };
    let Some(row) = rows.next()? else {
        return Ok(None);
    };
    let (_, old_position, previous): (String, i64, Option<String>) = row.try_into()?;
    let Some(previous) = previous else {
        return Ok(None);
    };
    if old_position >= position
        || rows.next()?.map(|r| r.get::<_, i64>(1)).transpose()? == Some(old_position)
    {
        return Ok(None);
    }

    // Every old row was classified. Reach the old leaf through only new
    // or inactive rows, and account for every insertion before writing.
    let mut read = conn.prepare_cached(
        "SELECT pk,parent_id,on_active_path FROM message WHERE session_pk=?1 AND id=?2",
    )?;
    let mut moved = Vec::new();
    let mut visited = std::collections::HashSet::new();
    let mut unmarked = 0;
    loop {
        let Some((pk, parent, mark)) = read
            .query_row(rusqlite::params![session, next], |r| {
                <(i64, Option<String>, Option<i64>)>::try_from(r)
            })
            .optional()?
        else {
            return Ok(None);
        };
        if next == previous {
            return Ok((mark == Some(1) && unmarked == inserted).then_some(moved));
        }
        if mark == Some(1) || !visited.insert(pk) {
            return Ok(None);
        }
        unmarked += usize::from(mark.is_none());
        moved.push((pk, Some(1)));
        let Some(parent) = parent else {
            return Ok(None);
        };
        next = parent;
    }
}

fn set_marks(conn: &Connection, moved: &[Mark]) -> Result<()> {
    if !moved.is_empty() {
        let mut set =
            conn.prepare_cached("UPDATE message SET on_active_path = ?2 WHERE pk = ?1")?;
        for (pk, place) in moved {
            set.execute(rusqlite::params![pk, place])?;
        }
    }
    Ok(())
}

/// The walk of one session. A session with no path marker, no message placed
/// by one and nothing read by an earlier walk, as every live session is, is
/// answered by three index probes.
pub(super) fn publish(conn: &Connection, session_pk: i64) -> Result<Vec<Mark>> {
    let placed: bool = conn
        .prepare_cached(
            "SELECT EXISTS(SELECT 1 FROM event INDEXED BY event_path_marker WHERE session_pk = ?1
                             AND kind IN ('active_leaf','active_path_empty','active_path_unknown'))
                 OR EXISTS(SELECT 1 FROM message INDEXED BY message_marked WHERE session_pk = ?1
                             AND on_active_path IS NOT NULL)
                 OR EXISTS(SELECT 1 FROM active_path_elsewhere INDEXED BY active_path_elsewhere_session
                             WHERE session_pk = ?1)",
        )?
        .query_row([session_pk], |r| r.get(0))?;
    if !placed {
        return Ok(Vec::new());
    }
    let mut moved = Vec::new();
    let mut elsewhere = Vec::new();
    let mut walk = conn.prepare_cached(
        "WITH RECURSIVE
           observations AS (
             SELECT m.id, e.kind, e.at, e.id AS event_id, r.id AS input_id, r.origin,
                    row_number() OVER (
                      PARTITION BY r.id ORDER BY
                        coalesce(p.latest_revision, p.chain) DESC,
                        e.position DESC, e.id
                    ) AS newest
             FROM event e
             JOIN event_parse s ON s.pk = e.statement_pk
             JOIN input_key r ON r.pk = s.input_pk
             LEFT JOIN parse_state p ON p.input_pk = s.input_pk AND p.chain = s.chain
             LEFT JOIN message m ON m.id = e.after_message_id
             WHERE e.session_pk = ?1
               AND e.kind IN ('active_leaf','active_path_empty','active_path_unknown')
               AND ((e.kind = 'active_leaf' AND m.pk IS NOT NULL)
                 OR (e.kind IN ('active_path_empty','active_path_unknown') AND m.pk IS NULL))),
           marker(id, kind, origin) AS (
             SELECT id, kind, origin FROM observations WHERE newest = 1
             ORDER BY at DESC, event_id, input_id LIMIT 1),
           path(id) AS (
             SELECT id FROM marker WHERE kind = 'active_leaf' AND id IS NOT NULL
             UNION
             SELECT m.parent_id FROM message m JOIN path ON m.id = path.id
             WHERE m.parent_id IS NOT NULL),
           marked(pk, was, v) AS (
             SELECT m.pk, m.on_active_path,
                    CASE WHEN EXISTS (SELECT 1 FROM marker WHERE kind <> 'active_path_unknown') THEN
                      CASE WHEN m.id IN (SELECT id FROM path) THEN 1
                           WHEN (SELECT origin FROM marker) = 'hermes'
                             AND EXISTS (
                               SELECT 1 FROM message_parse s JOIN input_key r ON r.pk = s.input_pk
                               WHERE s.pk = m.statement_pk AND r.origin = 'hermes-snapshot')
                           THEN NULL ELSE 0 END
                    END
             FROM message m WHERE m.session_pk = ?1)
         SELECT pk, v, NULL FROM marked WHERE was IS NOT v
         UNION ALL
         SELECT NULL, NULL, path.id
         FROM path LEFT JOIN message m ON m.id = path.id
         WHERE m.session_pk IS NOT ?1",
    )?;
    let rows = walk.query_map([session_pk], |row| {
        <(Option<i64>, Option<i64>, Option<String>)>::try_from(row)
    })?;
    for row in rows {
        match row? {
            (Some(pk), place, None) => moved.push((pk, place)),
            (None, None, Some(id)) => elsewhere.push(id),
            _ => unreachable!("each row is a moved mark or an ID read elsewhere"),
        }
    }
    set_marks(conn, &moved)?;
    conn.prepare_cached("DELETE FROM active_path_elsewhere WHERE session_pk = ?1")?
        .execute([session_pk])?;
    if !elsewhere.is_empty() {
        let mut add = conn.prepare_cached(
            "INSERT INTO active_path_elsewhere(message_id, session_pk) VALUES (?1, ?2)",
        )?;
        for id in elsewhere {
            add.execute(rusqlite::params![id, session_pk])?;
        }
    }
    Ok(moved)
}

/// The sessions whose active path read the message `id` outside their own
/// rows: a change of that message's row computes their paths again.
pub(crate) fn read_elsewhere(conn: &Connection, id: &str) -> Result<Vec<i64>> {
    Ok(conn
        .prepare_cached("SELECT session_pk FROM active_path_elsewhere WHERE message_id = ?1")?
        .query_map([id], |row| row.get(0))?
        .collect::<rusqlite::Result<_>>()?)
}
