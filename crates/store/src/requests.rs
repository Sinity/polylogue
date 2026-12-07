//! The requests a harness recorded sending the model: Claude Code writes
//! each request (`api_request`) with the hash of its system prompt and tool
//! definitions, recorded once per change (`api_request_shape`). The context
//! view shows them when they are recorded.
use crate::{Reader, Result, StoreError};
use polylogue_model::SessionId;
use polylogue_model::bundle::InputEventRecord;

/// A recorded request and the system prompt and tools it names.
#[derive(Debug, Clone)]
pub struct RecordedRequest {
    pub request: InputEventRecord,
    /// `None` when the shape the request names is not in the session.
    pub shape: Option<InputEventRecord>,
}

impl Reader<'_> {
    /// The newest request `session` recorded at or before `at` (Unix ms),
    /// with the shape it names, or `None` when the session recorded none.
    pub fn recorded_request(
        &self,
        session: &SessionId,
        at: i64,
    ) -> Result<Option<RecordedRequest>> {
        let conn = self.conn()?;
        let ids = |kind: &str, at: i64| -> Result<Vec<(String, i64)>> {
            let mut statement = conn.prepare_cached(
                "SELECT e.id, e.at FROM event e
                 WHERE e.session_pk = (SELECT pk FROM session WHERE id = ?1)
                   AND e.kind = ?2 AND e.at <= ?3
                 ORDER BY e.at DESC, e.position DESC",
            )?;
            let rows = statement
                .query_map(rusqlite::params![session.to_string(), kind, at], |row| {
                    Ok((row.get(0)?, row.get(1)?))
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(rows)
        };
        let record = |id: &str| -> Result<InputEventRecord> {
            self.event_record(id)?
                .ok_or_else(|| StoreError::stored(0, "selected event disappeared"))
        };
        let Some((request_id, request_at)) = ids("api_request", at)?.into_iter().next() else {
            return Ok(None);
        };
        let request = record(&request_id)?;
        let wanted = request
            .event
            .data
            .get("shapeHash")
            .and_then(|hash| hash.as_str());
        let mut shape = None;
        if let Some(wanted) = wanted {
            for (id, _) in ids("api_request_shape", request_at)? {
                let candidate = record(&id)?;
                if candidate
                    .event
                    .data
                    .get("shapeHash")
                    .and_then(|hash| hash.as_str())
                    == Some(wanted)
                {
                    shape = Some(candidate);
                    break;
                }
            }
        }
        Ok(Some(RecordedRequest { request, shape }))
    }
}
