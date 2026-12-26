use super::*;
use crate::items::entry_bytes::{EntryOf, decode};

/// Every event of the session is stored where the rows of now place it.
fn assert_events_in_place(conn: &Connection, session_pk: i64) -> Result<()> {
    type Row = (String, Vec<u8>, Option<Vec<u8>>, Option<i64>, i64, i64);
    let mut events = conn.prepare(
        "SELECT e.id, e.session_order,
                (SELECT m.session_order FROM message m WHERE m.id = e.after_message_id
                   AND m.session_pk = e.session_pk AND m.duplicate_of IS NULL),
                e.at, e.position, coalesce(s.source_start, 0)
         FROM event e JOIN event_parse s ON s.pk = e.statement_pk WHERE e.session_pk = ?1",
    )?;
    for event in events.query_map([session_pk], |row| <Row>::try_from(row))? {
        let (id, stored, anchor, at, position, start) = event?;
        let placed =
            polylogue_model::session_order::event_order(anchor.as_deref(), at, position, start);
        assert_eq!(stored, placed, "event {id}");
    }
    Ok(())
}

/// Compute the transcript without reusing any of its written units.
pub(crate) fn computed_entries(conn: &Connection, session_pk: i64) -> Result<Vec<IndexEntry>> {
    assert_events_in_place(conn, session_pk)?;
    let lines = compute(
        conn,
        session_pk,
        &Key::start(),
        None,
        &mut Default::default(),
    )?;
    let mut entries = Vec::new();
    let mut header = None;
    let mut message = conn.prepare_cached("SELECT id FROM message WHERE pk = ?1")?;
    let mut event = conn.prepare_cached("SELECT id FROM event WHERE pk = ?1")?;
    for line in lines.lines {
        let of = match &line.head {
            Some(head) => match (head.message_pk, head.event_pk) {
                (Some(pk), _) => {
                    EntryOf::Message(message.query_row([pk], |r| crate::row::Columns::id(r, 0))?)
                }
                (_, Some(pk)) => EntryOf::Event(event.query_row([pk], |r| r.get(0))?),
                _ => return Err(StoreError::internal("a line has no unit")),
            },
            None => EntryOf::Header(&entries[header.expect("message header")]),
        };
        let entry = decode(&line.entry, of, line.call_id)?;
        if line.head.is_some() {
            header = Some(entries.len());
        }
        entries.push(entry);
    }
    Ok(entries)
}
