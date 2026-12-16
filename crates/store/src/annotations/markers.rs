//! Import the markers in selected message bodies through the authored writer.
//! The index holds only locations and parse failures. A request committed
//! before interruption is already present on the next ordinary catch-up.
use super::*;
use crate::{
    Reader,
    archive::writer::{ArchiveSender, CheckedRequest},
};
use polylogue_model::{
    Cause, Failure, HasCause,
    authorship::Authorship,
    markup::MarkerBody,
    user::{StepWrite, UserRequest, UserWrite},
};

/// A marker may be grammatically valid and still fail the writer's
/// reference or value checks. Both status and the message filter use the
/// absence of an accepted request, including while catch-up is incomplete.
pub(crate) const UNAPPLIED: &str = "SELECT k.message_pk FROM message_marker k
    JOIN message source ON source.pk=k.message_pk
    WHERE source.duplicate_of IS NULL AND source.copy_of IS NULL AND source.in_progress=0
        AND NOT EXISTS (SELECT 1 FROM authored.request r WHERE r.id=k.id)";

row! {
    struct Source { id:String, }
    statements {
        const WITH_MARKERS="SELECT DISTINCT m.id FROM message_marker k JOIN message m ON m.pk=k.message_pk
            WHERE m.duplicate_of IS NULL AND m.copy_of IS NULL AND m.in_progress=0
                AND NOT EXISTS (SELECT 1 FROM authored.request r WHERE r.id=k.id)
            ORDER BY m.session_order,m.id";
    }
}

impl Reader<'_> {
    pub fn apply_markers(
        &self,
        writer: &ArchiveSender,
        machine: &str,
        now: Timestamp,
    ) -> Result<Vec<Failure>> {
        let mut failures = vec![];
        let conn = self.conn()?;
        let completed = conn.each(&Source::WITH_MARKERS, [], |row| {
            self.check()?;
            let id = polylogue_model::MessageId::parse(&row.id).map_err(StoreError::stored_data)?;
            let message = self
                .message_with_block_selection(&id)?
                .ok_or_else(|| StoreError::stored_data("marker message is missing"))?
                .0;
            for marker in polylogue_model::markup::extract(&message) {
                if self.user_request(&marker.id)?.is_some() {
                    continue;
                }
                let write = match marker.body {
                    Ok(MarkerBody::Annotation(note)) => StepWrite::Ready(UserWrite::Assert {
                        annotations: vec![note],
                    }),
                    Ok(MarkerBody::Page(append)) => StepWrite::Append(append),
                    Err(problem) => {
                        failures.push(Failure::stated(
                            format!(
                                "message:{id} at block {} byte {}",
                                marker.block, marker.offset
                            ),
                            Cause::Content,
                            polylogue_model::Code::BadValue,
                            problem,
                        ));
                        continue;
                    }
                };
                let request = UserRequest {
                    id: marker.id,
                    machine: machine.to_owned(),
                    at: message.at.unwrap_or(now),
                    authorship: Authorship {
                        author: marker.author,
                        via: Channel::Markup,
                    },
                    write,
                };
                let submission = CheckedRequest {
                    request,
                    scope: Some(self.scope_token()),
                    preparation: None,
                    parent: None,
                };
                if let Err(error) = writer.submit_user(submission, None, None) {
                    if !matches!(error.cause(), Cause::Request | Cause::Content) {
                        return Err(error);
                    }
                    failures.push(Failure::new(
                        format!(
                            "message:{id} at block {} byte {}",
                            marker.block, marker.offset
                        ),
                        &error,
                    ));
                }
            }
            Ok(ControlFlow::Continue(()))
        })?;
        debug_assert!(completed.is_continue());
        Ok(failures)
    }
}
