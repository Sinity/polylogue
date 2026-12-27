//! Selected events keep the local input they were read from. Citations in an
//! exported file name the sender's inputs and never decide local ones.
use crate::{Reader, Result, StoreError};
use polylogue_model::bundle::{ImportedEventIdentity, InputEventRecord, StatedSource};
use polylogue_model::{Event, SessionId};

/// The columns [`session_event`] reads from the shown event (`e`), its
/// chosen statement (`p`) and its displayed session (`s`).
pub(crate) const SESSION_EVENT_COLUMNS: &str =
    "p.content_group,p.content_start,p.content_length,p.data_length,s.id,e.after_message_id";

/// A shown event from the [`SESSION_EVENT_COLUMNS`] of `row` starting at `at`.
pub(crate) fn session_event(
    conn: &rusqlite::Connection,
    reader: &mut crate::content::Reader,
    row: &rusqlite::Row<'_>,
    at: usize,
) -> Result<Event> {
    use crate::row::Columns as _;
    decode_event(
        conn,
        reader,
        crate::content::ContentPiece::of(row, at)?,
        row.optional_id(at + 4)?,
        row.optional_id(at + 5)?,
    )
}

/// A shown event: its parse's stored fields and data from `piece`, with
/// its session and the message it follows as the row shows them (a copy's
/// event is shown under the names its session gives).
pub(crate) fn decode_event(
    conn: &rusqlite::Connection,
    reader: &mut crate::content::Reader,
    piece: crate::content::ContentPiece,
    session: Option<SessionId>,
    after: Option<polylogue_model::MessageId>,
) -> Result<Event> {
    let mut event = crate::writer::parses::read_event(conn, reader, piece)?;
    event.session = session;
    event.after = after;
    Ok(event)
}

struct StoredEvent {
    pk: i64,
    statement_pk: i64,
    event: Event,
    input: String,
    chain: i64,
    end: Option<i64>,
}

impl Reader<'_> {
    /// Visit one event kind, most recent first, without loading other events.
    pub fn visit_events_by_kind(
        &self,
        kind: &str,
        mut visit: impl FnMut(Event) -> std::ops::ControlFlow<()>,
    ) -> Result<()> {
        let conn = self.conn()?;
        let mut reader = crate::content::Reader::default();
        let mut statement = conn.prepare_cached(&format!(
            "SELECT {SESSION_EVENT_COLUMNS}
             FROM event e INDEXED BY event_kind JOIN event_parse p ON p.pk=e.statement_pk
             LEFT JOIN session s ON s.pk=e.session_pk
             WHERE e.kind=?1 ORDER BY e.at DESC"
        ))?;
        let mut rows = statement.query([kind])?;
        while let Some(row) = rows.next()? {
            if visit(session_event(conn, &mut reader, row, 0)?).is_break() {
                break;
            }
        }
        Ok(())
    }

    /// The one prompt submission identified by the harness. A repeated
    /// identifier with multiple event identities is ambiguous.
    pub fn submitted_prompt(
        &self,
        session: &SessionId,
        prompt: &str,
    ) -> Result<Option<InputEventRecord>> {
        let conn = self.conn()?;
        let mut reader = crate::content::Reader::default();
        let mut statement = conn.prepare_cached(&format!(
            "SELECT e.id,{SESSION_EVENT_COLUMNS}
             FROM session s JOIN event e INDEXED BY event_session ON e.session_pk=s.pk
             JOIN event_parse p ON p.pk=e.statement_pk
             WHERE s.id=?1 AND e.kind='hook_user_prompt_submit'"
        ))?;
        let mut rows = statement.query([session.to_string()])?;
        let mut found: Option<String> = None;
        while let Some(row) = rows.next()? {
            let event = session_event(conn, &mut reader, row, 1)?;
            if event
                .data
                .get("prompt_id")
                .or_else(|| event.data.get("promptId"))
                .and_then(|id| id.as_str())
                == Some(prompt)
            {
                if found.is_some() {
                    return Ok(None);
                }
                found = Some(row.get(0)?);
            }
        }
        match found {
            Some(id) => self.event_record(&id),
            None => Ok(None),
        }
    }

    /// The selected event, with every kept source citation and its local source.
    pub fn event_record(&self, id: &str) -> Result<Option<InputEventRecord>> {
        let conn = self.conn()?;
        let mut reader = crate::content::Reader::default();
        let stored: Option<StoredEvent> = conn
            .prepare_cached(&format!(
                "SELECT e.pk,e.statement_pk,i.id,p.chain,p.source_start+p.source_length,{SESSION_EVENT_COLUMNS}
                 FROM event e JOIN event_parse p ON p.pk=e.statement_pk
                 JOIN input_key i ON i.pk=p.input_pk LEFT JOIN session s ON s.pk=e.session_pk
                 WHERE e.pk IN (SELECT value FROM json_each(?1))"
            ))?
            .query_and_then([crate::row_keys::read_rows(conn, crate::row_keys::Keyed::Event, id)?], |r| {
                Ok::<_, StoreError>(StoredEvent {
                    pk: r.get(0)?,
                    statement_pk: r.get(1)?,
                    input: r.get(2)?,
                    chain: r.get(3)?,
                    end: r.get(4)?,
                    event: session_event(conn, &mut reader, r, 5)?,
                })
            })?
            .next()
            .transpose()?;
        let Some(StoredEvent {
            pk,
            statement_pk,
            mut event,
            input,
            chain,
            end,
        }) = stored
        else {
            return Ok(None);
        };
        // What the parse left in the stored bytes is shown from them; an
        // event still reads while they are not at hand (docs/archive.md,
        // content), with the value's place where the value would be.
        if let Err(error) = self.resolve_stored_value(&input, chain, &mut event.data) {
            crate::log!(
                warning,
                "event {id}: a value left in the stored bytes is not shown: {error}"
            );
        }
        let through = match end.map(u64::try_from).transpose() {
            Ok(position) => Ok(position),
            // Every i64 except a negative coordinate is a valid u64.
            Err(_) => Err(StoreError::stored(5, "negative event source coordinate")),
        }?;
        let parses = crate::writer::session_rows::event_parses(self.conn()?, pk)?;
        let selected = parses
            .iter()
            .find(|r| r.pk == statement_pk)
            .ok_or_else(|| {
                StoreError::stored(6, "selected event statement is absent from its evidence")
            })?;
        // The commit of the extents under the event's byte range.
        let commit = match through {
            Some(through) => {
                crate::source::committed_through(self.conn()?, &input, chain, through)?
            }
            None => None,
        }
        .ok_or_else(|| StoreError::stored(6, "selected event has no stored commit position"))?;
        let mut sources = Vec::new();
        let mut matching: Vec<_> = parses
            .iter()
            .filter(|r| selected.hash == r.hash && selected.fields == r.fields)
            .collect();
        matching.sort_by(|a, b| (&a.input, a.chain).cmp(&(&b.input, b.chain)));
        for r in matching {
            sources.push(StatedSource {
                input: r.input.clone(),
                source: r.format.clone(),
                source_chain: r.chain,
                source_start: r.start,
                source_end: r.end,
            });
            sources.extend(serde_json::from_str::<Vec<StatedSource>>(&r.imported)?);
        }
        let mut identity = ImportedEventIdentity {
            id: id.to_owned(),
            sources,
        };
        identity.canonicalize();
        identity
            .validate()
            .map_err(|error| StoreError::stored(2, error.to_string()))?;
        Ok(Some(InputEventRecord {
            reference: format!("event:{id}"),
            commit,
            identity,
            event,
        }))
    }

    /// Seek within the physical session's stored event order before decoding.
    pub fn visit_event_records(
        &self,
        session: &SessionId,
        ordinal: u64,
        mut visit: impl FnMut(InputEventRecord) -> std::ops::ControlFlow<()>,
    ) -> Result<()> {
        let Ok(offset) = i64::try_from(ordinal) else {
            return Ok(());
        };
        let mut statement = self.conn()?.prepare_cached(
            "SELECT e.id FROM event e JOIN session s ON s.pk=e.session_pk WHERE s.id=?1
             ORDER BY e.position,e.id LIMIT -1 OFFSET ?2",
        )?;
        let mut rows = statement.query(rusqlite::params![session.to_string(), offset])?;
        while let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            let record = self
                .event_record(&id)?
                .ok_or_else(|| StoreError::stored(0, "selected event disappeared"))?;
            if visit(record).is_break() {
                break;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
