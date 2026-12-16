//! Reading whole sessions back in the bundle format: the session, its own
//! messages (not inherited ones, which are bundled with the session they
//! came from), its events and the links naming it. Importing the document
//! into a fresh archive gives the same sessions and IDs.

use crate::Result;
use crate::read::Reader;
use crate::row::{GroupKey, Rows as _, SessionPk, row};
use polylogue_model::JsonExt;
use polylogue_model::{Event, Link, LinkKind, MessageId, SessionId};
use std::ops::ControlFlow;

row! {
    struct SessionDirectory {
        pk: SessionPk,
        cwd_json: Option<String>,
    }
    statements {
        const OF_ID = "SELECT pk, cwd_json FROM session WHERE id = ?1";
    }
}

row! {
    struct BundleEvent {
        content_group: GroupKey,
        content_start: i64,
        content_length: i64,
        data_length: Option<i64>,
        session_id: Option<SessionId>,
        after_message_id: Option<MessageId>,
        input: String,
        source_chain: i64,
    }
    statements {
        const OF_SESSION = "SELECT p.content_group,p.content_start,p.content_length,p.data_length,
            ?2 AS session_id,e.after_message_id,i.id AS input,p.chain AS source_chain
            FROM event e JOIN event_parse p ON p.pk=e.statement_pk JOIN input_key i ON i.pk=p.input_pk
            WHERE e.session_pk=?1 ORDER BY e.position,e.id";
        const RELOCATED = "SELECT p.content_group,p.content_start,p.content_length,p.data_length,
            ?2 AS session_id,e.after_message_id,'' AS input,0 AS source_chain
            FROM event e JOIN event_parse p ON p.pk=e.statement_pk
            WHERE e.session_pk=?1 AND e.kind='relocated' ORDER BY e.position DESC, e.id DESC LIMIT 1";
    }
}

impl BundleEvent {
    fn event(
        self,
        conn: &rusqlite::Connection,
        reader: &mut crate::content::Reader,
    ) -> Result<(Event, String, i64)> {
        let event = crate::events::decode_event(
            conn,
            reader,
            crate::content::ContentPiece {
                group: self.content_group.0,
                start: self.content_start,
                length: self.content_length,
                data_length: self.data_length,
            },
            self.session_id,
            self.after_message_id,
        )?;
        Ok((event, self.input, self.source_chain))
    }
}

row! {
    struct BundleLink {
        kind: String,
        reason: Option<String>,
        parent_id: SessionId,
        child_id: SessionId,
        branch_point: Option<MessageId>,
        spawning_call: Option<String>,
        evidence: String,
        copies_prefix: bool,
        recorded_copy: bool,
    }
    statements {
        const OF_SESSION = "SELECT kind, reason, parent_id, child_id, branch_point, spawning_call, evidence, copies_prefix, recorded_copy
             FROM effective_link l WHERE parent_id = ?1 OR child_id = ?1
             ORDER BY parent_id, child_id, kind, reason, branch_point, spawning_call, l.pk LIMIT -1 OFFSET ?2";
        const OF_SESSION_BACKWARD = "SELECT kind, reason, parent_id, child_id, branch_point, spawning_call, evidence, copies_prefix, recorded_copy
             FROM effective_link l WHERE parent_id = ?1 OR child_id = ?1
             ORDER BY parent_id DESC, child_id DESC, kind DESC, reason DESC, branch_point DESC, spawning_call DESC, l.pk DESC
             LIMIT -1 OFFSET ?2";
    }
}

#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<SessionDirectory>();
    check.row::<BundleEvent>();
    check.row::<BundleLink>();
}

impl Reader<'_> {
    /// The session's events in display order, payloads as written. A value
    /// left in stored bytes that are not at hand keeps its place
    /// (docs/archive.md, content): reading an event does not need the bytes.
    pub fn events(&self, id: &SessionId) -> Result<Vec<Event>> {
        let Some(pk) = self.session_pk(id)? else {
            return Ok(Vec::new());
        };
        let mut reader = crate::content::Reader::default();
        let conn = self.conn()?;
        let mut events = Vec::new();
        let _flow = conn.each(
            &BundleEvent::OF_SESSION,
            rusqlite::params![pk, id.to_string()],
            |row| {
                let (event, input, chain) = row.event(conn, &mut reader)?;
                events.push((event, input, chain));
                Ok(ControlFlow::Continue(()))
            },
        )?;
        // What a parse left in the stored bytes is shown from them.
        Ok(events
            .into_iter()
            .map(|(mut event, input, chain)| {
                if let Err(error) = self.resolve_stored_value(&input, chain, &mut event.data) {
                    crate::log!(
                        warning,
                        "session {id}: a {} event's value left in the stored bytes is not shown: {error}",
                        event.kind
                    );
                }
                event
            })
            .collect())
    }

    /// The directory a session resumes in: where it was launched, or where
    /// its tool says it was relocated (a Claude Code `relocated` record),
    /// never a directory it moved to while working. `None` when the session
    /// recorded no directory.
    pub fn resume_directory(&self, id: &SessionId) -> Result<Option<String>> {
        let conn = self.conn()?;
        crate::read::require_composed(conn, &id.to_string())?;
        let Some(SessionDirectory { pk, cwd_json }) =
            conn.maybe(&SessionDirectory::OF_ID, [id.to_string()])?
        else {
            return Ok(None);
        };
        let mut reader = crate::content::Reader::default();
        let relocated = conn
            .maybe(
                &BundleEvent::RELOCATED,
                rusqlite::params![pk, id.to_string()],
            )?
            .map(|row| row.event(conn, &mut reader))
            .transpose()?;
        if let Some((event, _, _)) = relocated
            && let Some(dir) = event.data.str("relocatedCwd").filter(|dir| !dir.is_empty())
        {
            return Ok(Some(dir.to_owned()));
        }
        let cwd: Vec<String> = cwd_json
            .map(|json| serde_json::from_str(&json))
            .transpose()?
            .unwrap_or_default();
        Ok(cwd.into_iter().next())
    }

    /// Links where the session is the parent or the child, in an order fixed
    /// by their content: the order inputs arrived in never changes the view.
    pub fn links(&self, id: &SessionId) -> Result<Vec<Link>> {
        let mut links = Vec::new();
        self.visit_links(id, 0, |(link, _)| {
            links.push(link);
            std::ops::ControlFlow::Continue(())
        })?;
        Ok(links)
    }

    /// Seek within the physical session's stored link order before decoding.
    /// The pair carries the effective link and its recorded copy hint.
    pub fn visit_links(
        &self,
        id: &SessionId,
        ordinal: u64,
        visit: impl FnMut((Link, bool)) -> std::ops::ControlFlow<()>,
    ) -> Result<()> {
        self.visit_links_in_order(&BundleLink::OF_SESSION, id, ordinal, visit)
    }

    /// The same order walked from its end toward its start, `skipped` of
    /// its last links passed over first.
    pub fn visit_links_backward(
        &self,
        id: &SessionId,
        skipped: u64,
        visit: impl FnMut((Link, bool)) -> std::ops::ControlFlow<()>,
    ) -> Result<()> {
        self.visit_links_in_order(&BundleLink::OF_SESSION_BACKWARD, id, skipped, visit)
    }

    fn visit_links_in_order(
        &self,
        statement: &crate::row::Statement<BundleLink>,
        id: &SessionId,
        ordinal: u64,
        mut visit: impl FnMut((Link, bool)) -> std::ops::ControlFlow<()>,
    ) -> Result<()> {
        let Ok(ordinal) = i64::try_from(ordinal) else {
            return Ok(());
        };
        let _flow = self.conn()?.each(
            statement,
            rusqlite::params![id.to_string(), ordinal],
            |BundleLink {
                 kind,
                 reason,
                 parent_id: parent,
                 child_id: child,
                 branch_point,
                 spawning_call: call_id,
                 evidence,
                 copies_prefix,
                 recorded_copy,
             }| {
                let kind = LinkKind::from_name(&kind).ok_or_else(|| {
                    crate::StoreError::stored(0, format!("unknown link kind {kind}"))
                })?;
                let reason = reason
                    .map(|reason| {
                        polylogue_model::ReferenceReason::from_name(&reason).ok_or_else(|| {
                            crate::StoreError::stored(
                                0,
                                format!("unknown reference reason {reason}"),
                            )
                        })
                    })
                    .transpose()?;
                let link = Link {
                    kind,
                    copies_prefix,
                    reason,
                    parent,
                    child,
                    branch_point,
                    call_id,
                    evidence,
                };
                link.validate()
                    .map_err(|e| crate::StoreError::stored(0, e.to_owned()))?;
                Ok(visit((link, recorded_copy)))
            },
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
