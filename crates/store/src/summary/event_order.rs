//! Events move with the visibility of the message they name: a hidden
//! message is no place to follow (docs/sessions.md, messages).

use super::ordered::Key;
use crate::Result;
use rusqlite::{Connection, params};

/// Places the events of the message's session that name it by the
/// message's order and visibility as they are now, and adds the old and the
/// new key of each that moved to `moved`.
pub(super) fn place_following(
    tx: &Connection,
    message_pk: i64,
    moved: &mut Vec<Key>,
) -> Result<()> {
    type Row = (i64, String, Vec<u8>, Option<i64>, i64, i64, Option<Vec<u8>>);
    let events: Vec<Row> = tx
        .prepare_cached(
            "SELECT e.pk, e.id, e.session_order, e.at, e.position, coalesce(s.source_start, 0),
                    CASE WHEN m.duplicate_of IS NULL THEN m.session_order END
             FROM message m
             CROSS JOIN event e INDEXED BY event_after_id ON e.after_message_id = m.id
             JOIN event_parse s ON s.pk = e.statement_pk
             WHERE m.pk = ?1 AND e.session_pk = m.session_pk",
        )?
        .query_map([message_pk], |row| <Row>::try_from(row))?
        .collect::<rusqlite::Result<_>>()?;
    for (pk, id, stored, at, position, start, anchor) in events {
        let order =
            polylogue_model::session_order::event_order(anchor.as_deref(), at, position, start);
        if order != stored {
            tx.prepare_cached("UPDATE event SET session_order = ?2 WHERE pk = ?1")?
                .execute(params![pk, order])?;
            moved.extend([Key::event(&stored, &id), Key::event(&order, &id)]);
        }
    }
    Ok(())
}
