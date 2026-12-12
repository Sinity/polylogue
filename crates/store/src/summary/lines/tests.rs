use super::*;

pub(crate) fn compute(conn: &Connection, session_pk: i64, from: &Key) -> Result<Lines> {
    super::super::ordered::layout_only(
        conn,
        session_pk,
        Layout::new(conn, session_pk, from, false)?,
    )
}

/// Compute the transcript without reusing any of its written units.
pub(crate) fn computed_entries(conn: &Connection, session_pk: i64) -> Result<Vec<IndexEntry>> {
    let layout = Layout::new(conn, session_pk, &Key::start(), true)?;
    let lines = super::super::ordered::layout_only(conn, session_pk, layout)?;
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
