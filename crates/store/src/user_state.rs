//! Lookup of an original authored request. Recorded records stream through
//! [`crate::Reader::visit_authored`] for export and copy.
use crate::ConnExt as _;
use crate::archive::writer::{Committed, Position};
use crate::user_writes::WriteResult;
use crate::{Reader, Result};
use polylogue_model::user::UserRequest;

impl Reader<'_> {
    /// One committed request, including its resolved rows, targets or revision.
    pub fn user_request(&self, id: &str) -> Result<Option<UserRequest>> {
        let packed: Option<Vec<u8>> = self
            .conn()?
            .scalar_optional("SELECT request FROM authored.request WHERE id = ?1", [id])?;
        packed
            .map(|packed| {
                Ok(serde_json::from_str(&crate::encoding::unpack_text(
                    &packed,
                )?)?)
            })
            .transpose()
    }

    /// The native outcome and authored position of a committed request.
    pub fn user_receipt(&self, id: &str) -> Result<Option<(UserRequest, Committed<WriteResult>)>> {
        let conn = self.conn()?;
        let Some(record) = crate::authored_records::stored_request(conn, id)? else {
            return Ok(None);
        };
        let authored = conn.scalar(
            "SELECT commit_number FROM authored.request WHERE id = ?1",
            [id],
        )?;
        let position = Position {
            authored,
            ..Position::default()
        };
        let mut outcome = record.outcome.clone();
        outcome.repeat = true;
        let outcome = WriteResult::recorded(&record, outcome)?;
        Ok(Some((record.request, Committed { position, outcome })))
    }
}
