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
use rusqlite::Connection;

pub(crate) fn is_marker(kind: &str) -> bool {
    matches!(
        kind,
        "active_leaf" | "active_path_empty" | "active_path_unknown"
    )
}

/// The walk of one session. A session with no path marker, no message placed
/// by one and nothing read by an earlier walk, as every live session is, is
/// answered by three index probes.
pub(super) fn publish(conn: &Connection, session_pk: i64) -> Result<Vec<(i64, Option<i64>)>> {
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
    if !moved.is_empty() {
        let mut set =
            conn.prepare_cached("UPDATE message SET on_active_path = ?2 WHERE pk = ?1")?;
        for (pk, place) in &moved {
            set.execute(rusqlite::params![pk, place])?;
        }
    }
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
