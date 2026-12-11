//! Lookup of an original authored request. Recorded records stream through
//! [`crate::Reader::visit_authored`] for export and copy.
use crate::ConnExt as _;
use crate::archive::writer::{Committed, Position};
use crate::user_writes::WriteResult;
use crate::{Reader, Result};
use polylogue_model::{
    authored::{LineStep, PreparedRequest},
    authorship::Authorship,
    user::UserRequest,
};

pub struct StepReceipt {
    pub request: UserRequest,
    pub committed: Committed<WriteResult>,
    /// Older requests may only be resumed after reconstructing their intent.
    pub bound: bool,
}

pub(crate) fn committed(
    conn: &rusqlite::Connection,
    record: &PreparedRequest,
) -> Result<Committed<WriteResult>> {
    let authored = conn.scalar(
        "SELECT commit_number FROM authored.request WHERE id = ?1",
        [&record.request.id],
    )?;
    let position = Position {
        authored,
        ..Position::default()
    };
    let mut outcome = record.outcome.clone();
    outcome.repeat = true;
    let outcome = WriteResult::recorded(record, outcome)?;
    Ok(Committed { position, outcome })
}

impl Reader<'_> {
    /// Only the archive that accepted the line may continue its live actions.
    pub fn owns_line_execution(&self, line: &str) -> Result<bool> {
        Ok(crate::authored_records::lines::continues_here(self.conn()?, line)? == Some(true))
    }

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

    /// A committed child, checked against its native owner and complete
    /// accepted receipt, or an older child with no recorded association.
    pub fn line_step_receipt(
        &self,
        association: &LineStep,
        machine: &str,
        author: &Authorship,
    ) -> Result<Option<StepReceipt>> {
        use crate::authored_records::lines::Step;
        let conn = self.conn()?;
        let (record, bound) =
            match crate::authored_records::lines::step(conn, association, machine, author)? {
                Step::Missing => return Ok(None),
                Step::Bound(record) => (record, true),
                Step::Historical(record) => (record, false),
            };
        let committed = committed(conn, &record)?;
        Ok(Some(StepReceipt {
            request: record.request,
            committed,
            bound,
        }))
    }
}
