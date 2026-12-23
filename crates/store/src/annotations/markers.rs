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
/// `CROSS JOIN` reads the few markers first: SQLite, which has no counts of
/// the index's tables, otherwise looks for a marker of every message.
pub(crate) const UNAPPLIED: &str = "SELECT k.message_pk FROM message_marker k
    CROSS JOIN message source ON source.pk=k.message_pk
    WHERE source.duplicate_of IS NULL AND source.copy_of IS NULL AND source.in_progress=0
        AND NOT EXISTS (SELECT 1 FROM authored.request r WHERE r.id=k.id)";

row! {
    struct Source { id:String, }
    statements {
        const WITH_MARKERS="SELECT DISTINCT m.id FROM message_marker k CROSS JOIN message m ON m.pk=k.message_pk
            WHERE m.duplicate_of IS NULL AND m.copy_of IS NULL AND m.in_progress=0
                AND NOT EXISTS (SELECT 1 FROM authored.request r WHERE r.id=k.id)
            ORDER BY m.session_order,m.id";
    }
}

row! {
    struct MarkedRevision { root:String, id:String, author:String, present:i64, }
    statements {
        const SELECTED="SELECT a.root,a.id,a.author,EXISTS (
                SELECT 1 FROM message_marker k WHERE k.message_pk=m.pk AND k.id=r.id
            ) AS present
            FROM authored.annotation a
            JOIN authored.annotation_link l ON l.annotation=a.id AND l.role='origin'
            JOIN authored.request r ON r.commit_number=a.commit_number
            JOIN message m ON m.id=pl_reference_message(l.ref)
            WHERE a.via='markup' AND m.duplicate_of IS NULL AND m.copy_of IS NULL AND m.in_progress=0";
    }
}

impl Reader<'_> {
    // Only a selected, complete body proves absence. A fresh index or
    // an imported annotation without its source proves nothing. Follow
    // withdrawals made by this rule alone, so a returning marker can
    // undo its disappearance without undoing an operator's withdrawal.
    fn update_presence(&self, writer: &ArchiveSender, machine: &str, now: Timestamp) -> Result<()> {
        let completed = self.conn()?.each(&MarkedRevision::SELECTED, [], |row| {
            self.check()?;
            let mut target = RevisionReference::exact(row.root, row.id);
            let mut active = true;
            loop {
                let id = BlobHash::of(format!("markup-presence\0{target}").as_bytes()).to_string();
                if self.user_request(&id)?.is_some() {
                    target = RevisionReference::exact(id.clone(), id);
                    active = !active;
                    continue;
                }
                if active != (row.present != 0) {
                    let request = UserRequest {
                        id,
                        machine: machine.to_owned(),
                        at: now,
                        authorship: Authorship {
                            author: Author::parse(&row.author).map_err(StoreError::stored_data)?,
                            via: Channel::Markup,
                        },
                        write: StepWrite::Ready(UserWrite::WithdrawAnnotations {
                            targets: vec![Reference::Annotation(target)],
                            reason: Some(
                                if active {
                                    "marker no longer present"
                                } else {
                                    "marker present again"
                                }
                                .into(),
                            ),
                        }),
                    };
                    writer.submit_user(
                        CheckedRequest {
                            request,
                            scope: Some(self.scope_token()),
                            preparation: None,
                            parent: None,
                        },
                        None,
                        None,
                    )?;
                }
                break;
            }
            Ok(ControlFlow::Continue(()))
        })?;
        debug_assert!(completed.is_continue());
        Ok(())
    }

    pub fn apply_markers(
        &self,
        writer: &ArchiveSender,
        machine: &str,
        now: Timestamp,
    ) -> Result<Vec<Failure>> {
        self.update_presence(writer, machine, now)?;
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
