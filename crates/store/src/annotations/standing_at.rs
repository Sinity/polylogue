//! Which annotation revisions stand at a reading's position: now, from the
//! stored current-revision index, or at a past position, from the revision
//! graph over the records written by then. Annotations, pages and judgments
//! are read at a past position through this one place; nothing about a past
//! position is stored.
use super::*;

pub(crate) struct StandingAt<'a> {
    conn: &'a Connection,
    /// The records written by the position; none reads now.
    links: Option<StoredLinks<'a>>,
}

impl<'a> StandingAt<'a> {
    pub(crate) fn new(
        conn: &'a Connection,
        at: Option<polylogue_model::read::AnnotationAt>,
    ) -> Result<Self> {
        Ok(Self {
            conn,
            links: at
                .map(|at| StoredLinks::at_annotation(conn, at))
                .transpose()?,
        })
    }

    pub(crate) fn is_now(&self) -> bool {
        self.links.is_none()
    }

    /// The revisions of the family `root` that stand, in ID order.
    pub(crate) fn heads(&mut self, root: &str) -> Result<Vec<String>> {
        let Some(links) = &mut self.links else {
            return current_revisions::head_ids(self.conn, Entity::Annotation, root);
        };
        let mut heads: Vec<String> = CurrentRevisions::new(links)
            .heads(&Entity::Annotation.key(root))
            .map_err(revisions_error)?
            .iter()
            .map(|head| native(&head.rev).into_owned())
            .collect();
        heads.sort();
        Ok(heads)
    }

    pub(crate) fn is_current(&mut self, root: &str, id: &str) -> Result<bool> {
        let Some(links) = &mut self.links else {
            return Ok(self
                .conn
                .prepare_cached(
                    "SELECT 1 FROM authored.revision_standing WHERE kind='annotation' AND root=?1 AND id=?2 AND state='current'",
                )?
                .exists([root, id])?);
        };
        CurrentRevisions::new(links)
            .current(&Entity::Annotation.revision(root, id))
            .map_err(revisions_error)
    }

    /// Whether the revision had been written by the position.
    pub(crate) fn written(&self, annotation: &Annotation) -> bool {
        self.links.as_ref().is_none_or(|links| {
            links.in_view(annotation.fact.created_at.map(Timestamp::unix_ms))
                && links.committed(annotation.commit_number as i64)
        })
    }
}
