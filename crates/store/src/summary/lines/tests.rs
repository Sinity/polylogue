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
        false,
    )?;
    let mut entries = Vec::new();
    let mut header = None;
    let mut message = conn.prepare_cached("SELECT id FROM message WHERE pk = ?1")?;
    let mut event = conn.prepare_cached("SELECT id FROM event WHERE pk = ?1")?;
    lines.lines.visit(|page| {
        for line in page {
            let of = match &line.unit {
                Some(_) => match (line.message_pk, line.event_pk) {
                    (Some(pk), _) => EntryOf::Message(
                        message.query_row([pk], |r| crate::row::Columns::id(r, 0))?,
                    ),
                    (_, Some(pk)) => EntryOf::Event(event.query_row([pk], |r| r.get(0))?),
                    _ => return Err(StoreError::internal("a line has no unit")),
                },
                None => EntryOf::Header(&entries[header.expect("message header")]),
            };
            let entry = decode(&line.entry, of, line.call_id.clone())?;
            if line.unit.is_some() {
                header = Some(entries.len());
            }
            entries.push(entry);
        }
        Ok(())
    })?;
    Ok(entries)
}

#[test]
fn tied_places_across_pages_resume_in_id_order() {
    let conn = Connection::open_in_memory().unwrap();
    conn.execute_batch(
        "CREATE TABLE e(session_pk INTEGER, session_order BLOB, id TEXT);
                        CREATE INDEX by_place ON e(session_pk,session_order)",
    )
    .unwrap();
    let mut expected = Vec::new();
    for (place, size) in [(1, 250), (2, 19), (3, 701), (4, 1)] {
        let order = polylogue_model::session_order::event_order(None, Some(place), 0, 0);
        for n in (0..size).rev() {
            let id = format!("event-{n:04}");
            conn.execute("INSERT INTO e VALUES(1,?1,?2)", params![order, id])
                .unwrap();
        }
        for n in 0..size {
            expected.push(Key::event(&order, &format!("event-{n:04}")));
        }
    }
    for (start, inclusive) in [(0, true), (252, false), (310, true), (969, false)] {
        let mut suffix = Suffix::new(1, &expected[start], inclusive);
        let mut actual = Vec::new();
        while let Some((key, ())) = suffix
            .next(
                &conn,
                "SELECT session_order,id FROM e WHERE session_pk=?1",
                "e",
                |row| {
                    Ok((
                        Key::event(&row.get::<_, Vec<u8>>(0)?, &row.get::<_, String>(1)?),
                        (),
                    ))
                },
            )
            .unwrap()
        {
            actual.push(key);
        }
        assert_eq!(actual, expected[start + usize::from(!inclusive)..]);
    }
}
