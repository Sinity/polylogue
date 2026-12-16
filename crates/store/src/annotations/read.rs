//! Typed reads of annotations in `authored.annotation` over the stored
//! current-revision index. Message annotations include spans through their
//! original typed containers.
use super::*;
use crate::ConnExt as _;
use crate::Reader;
use std::ops::ControlFlow;

impl Reader<'_> {
    /// Whether an old root-only write has exactly the one known archived base.
    /// Its own emitted revisions could never have been inputs to that write.
    pub fn historical_annotation_base_is_unique(
        &self,
        base: &RevisionReference,
        written: &[Reference],
    ) -> Result<bool> {
        let Some(base_id) = base.revision.as_deref() else {
            return Ok(false);
        };
        let mut known = vec![base_id];
        known.extend(written.iter().filter_map(|effect| match effect {
            Reference::Annotation(effect) if effect.root == base.root => effect.revision.as_deref(),
            _ => None,
        }));
        let unique = self.conn()?.scalar(
            "SELECT NOT EXISTS (
               SELECT 1 FROM authored.annotation
               WHERE root=?1 AND id NOT IN (SELECT value FROM json_each(?2))
             )",
            params![base.root, serde_json::to_string(&known)?],
        )?;
        self.check()?;
        Ok(unique)
    }

    /// Uses the write's declared uniqueness slots, so reads and acceptance
    /// agree on a tag's value and author semantics.
    pub fn tagged(
        &self,
        targets: &[Reference],
        key: &str,
        value: Option<&serde_json::Value>,
        author: &Author,
    ) -> Result<BTreeSet<Reference>> {
        let conn = self.conn()?;
        let raw = value.map(|value| serde_json::json!({"value": value}));
        let value = polylogue_model::annotation::values::decode(
            AnnotationKind::Tag,
            Some(key),
            raw.as_ref(),
        )
        .map_err(|error| polylogue_model::Reason::BadAnnotationValue {
            kind: AnnotationKind::Tag.as_str().into(),
            problem: error.to_string(),
        })?;
        let mut statement = conn.prepare_cached("SELECT EXISTS(SELECT 1 FROM authored.annotation_key s JOIN authored.revision_standing r ON r.kind='annotation' AND r.id=s.id WHERE s.key_hash=?1 AND r.state='current')")?;
        let mut found = BTreeSet::new();
        for target in targets {
            self.check()?;
            let unique = polylogue_model::annotation::uniqueness::unique(
                AnnotationKind::Tag,
                Some(key),
                &value,
                [(LinkRole::About, target)],
                author,
                None,
            )
            .map_err(|error| StoreError::stored_data(error.to_string()))?
            .ok_or_else(|| StoreError::stored_data("a tag has no uniqueness slots"))?;
            for slot in unique.slots {
                let held: bool =
                    statement.query_row([slot.digest().as_slice()], |row| row.get(0))?;
                if held {
                    found.insert(target.clone());
                    break;
                }
            }
        }
        self.check()?;
        Ok(found)
    }

    /// Current annotations About a message or a span of its original message/block text.
    /// Indexed address ranges nominate candidates; typed containers decide membership.
    /// With `at`, the same candidates and revision graph are bounded by local
    /// commit position or known authored time. Unknown authored times stay unknown.
    pub fn visit_message_annotation_references_at(
        &self,
        message: &polylogue_model::MessageId,
        at: Option<polylogue_model::read::AnnotationAt>,
        mut visit: impl FnMut(RevisionReference) -> Result<ControlFlow<()>>,
    ) -> Result<ControlFlow<()>> {
        let conn = self.conn()?;
        let reference = Reference::Message(message.clone());
        let message_prefix = format!("span:{reference}#");
        let block_prefix = format!("span:block:{message}#");
        let message_end = format!("span:{reference}$");
        let block_end = format!("span:block:{message}$");
        let (through, until) = annotation_bounds(at);
        let sql = if at.is_some() {
            "SELECT a.root,a.id,l.ref FROM authored.annotation_link l JOIN authored.annotation a ON a.id=l.annotation WHERE l.role='about' AND (?6 IS NULL OR a.commit_number<=?6) AND (?7 IS NULL OR a.created_at<=?7) AND (l.ref=?1 OR (l.ref>=?2 AND l.ref<?3) OR (l.ref>=?4 AND l.ref<?5)) ORDER BY a.root,a.id,l.ref"
        } else {
            "SELECT a.root,a.id,l.ref FROM authored.annotation_link l JOIN authored.annotation a ON a.id=l.annotation JOIN authored.revision_standing r ON r.kind='annotation' AND r.id=a.id WHERE l.role='about' AND r.state='current' AND ?6 IS NULL AND ?7 IS NULL AND (l.ref=?1 OR (l.ref>=?2 AND l.ref<?3) OR (l.ref>=?4 AND l.ref<?5)) ORDER BY a.root,a.id,l.ref"
        };
        let mut statement = conn.prepare_cached(sql)?;
        let mut links = at
            .map(|at| StoredLinks::at_annotation(conn, at))
            .transpose()?;
        let mut graph = links.as_mut().map(CurrentRevisions::new);
        let mut rows = statement.query(params![
            reference.to_string(),
            message_prefix,
            message_end,
            block_prefix,
            block_end,
            through,
            until
        ])?;
        let mut previous = None;
        while let Some(row) = rows.next()? {
            self.check()?;
            if !within(&row.get::<_, String>(2)?, &reference)? {
                continue;
            }
            let revision = RevisionReference::exact(row.get(0)?, row.get(1)?);
            if previous.as_ref() != Some(&revision) {
                previous = Some(revision.clone());
                if let Some(graph) = &mut graph
                    && !graph
                        .current(
                            &Entity::Annotation
                                .revision(&revision.root, revision.revision.as_ref().unwrap()),
                        )
                        .map_err(revisions_error)?
                {
                    continue;
                }
                if visit(revision)?.is_break() {
                    self.check()?;
                    return Ok(ControlFlow::Break(()));
                }
            }
        }
        self.check()?;
        Ok(ControlFlow::Continue(()))
    }

    fn resolved_annotation_revision(
        &self,
        reference: &RevisionReference,
    ) -> Result<Option<RevisionReference>> {
        if reference.revision.is_some() {
            return Ok(Some(reference.clone()));
        }
        let Some(state) = self.annotation_family_state(reference)? else {
            return Ok(None);
        };
        if state.conflict() {
            return Err(StoreError::Ambiguous {
                reference: Reference::Annotation(reference.clone()).to_string(),
                candidates: state.heads.iter().map(ToString::to_string).collect(),
            });
        }
        match state.heads.into_iter().next() {
            Some(Reference::Annotation(exact)) => Ok(Some(exact)),
            None => Ok(None),
            Some(_) => Err(crate::StoreError::stored_data(
                "annotation family contains another reference kind",
            )),
        }
    }

    /// The revision `reference` names as it stood at `at`: an exact
    /// revision once written, else the family's one standing head. Now
    /// without `at`, as [`Self::annotation`].
    pub fn annotation_at(
        &self,
        reference: &RevisionReference,
        at: Option<polylogue_model::read::AnnotationAt>,
    ) -> Result<Option<Annotation>> {
        if at.is_none() {
            return self.annotation(reference);
        }
        let conn = self.conn()?;
        let mut standing = super::standing_at::StandingAt::new(conn, at)?;
        let id = match &reference.revision {
            Some(id) => id.clone(),
            None => {
                let heads = standing.heads(&reference.root)?;
                if heads.len() > 1 {
                    return Err(StoreError::Ambiguous {
                        reference: Reference::Annotation(reference.clone()).to_string(),
                        candidates: heads
                            .into_iter()
                            .map(|id| {
                                Reference::Annotation(RevisionReference::exact(
                                    reference.root.clone(),
                                    id,
                                ))
                                .to_string()
                            })
                            .collect(),
                    });
                }
                match heads.into_iter().next() {
                    Some(id) => id,
                    None => return Ok(None),
                }
            }
        };
        let found =
            get(conn, &id)?.filter(|row| row.fact.root == reference.root && standing.written(row));
        self.check()?;
        Ok(found)
    }

    /// Exact revisions remain readable when superseded or withdrawn.
    pub fn annotation(&self, reference: &RevisionReference) -> Result<Option<Annotation>> {
        let conn = self.conn()?;
        let row = match self.resolved_annotation_revision(reference)? {
            Some(exact) => {
                let id = exact.revision.as_ref().ok_or_else(|| {
                    crate::StoreError::stored_data("annotation revision is not exact")
                })?;
                get(conn, id)?.filter(|row| row.fact.root == exact.root)
            }
            None => None,
        };
        self.check()?;
        Ok(row)
    }

    /// Whether an annotation is unexpired, without loading its value.
    /// A missing revision is not an unexpired annotation.
    pub fn annotation_is_unexpired(
        &self,
        reference: &RevisionReference,
        at: Timestamp,
    ) -> Result<bool> {
        crate::fault::check("read.annotation_validity", &reference.to_string())?;
        let Some(exact) = self.resolved_annotation_revision(reference)? else {
            return Ok(false);
        };
        let conn = self.conn()?;
        let value = conn.scalar("SELECT EXISTS(SELECT 1 FROM authored.annotation WHERE root=?1 AND id=?2 AND (valid_until IS NULL OR valid_until>?3))", params![exact.root, exact.revision, at.unix_ms()])?;
        self.check()?;
        Ok(value)
    }

    /// Streams current exact annotation references with a link in `roles`, including
    /// every conflicting head, without loading bodies. A revision that is not current
    /// never becomes a current reference.
    pub fn visit_annotation_references_linked(
        &self,
        reference: &Reference,
        roles: &[LinkRole],
        visit: impl FnMut(RevisionReference) -> Result<ControlFlow<()>>,
    ) -> Result<ControlFlow<()>> {
        self.visit_annotation_references_linked_at(reference, roles, None, visit)
    }

    pub fn visit_annotation_references_linked_at(
        &self,
        reference: &Reference,
        roles: &[LinkRole],
        at: Option<polylogue_model::read::AnnotationAt>,
        mut visit: impl FnMut(RevisionReference) -> Result<ControlFlow<()>>,
    ) -> Result<ControlFlow<()>> {
        let conn = self.conn()?;
        let (through, until) = annotation_bounds(at);
        let mut statement = conn.prepare_cached("SELECT DISTINCT a.root,a.id FROM authored.annotation_link l JOIN authored.annotation a ON a.id=l.annotation WHERE l.ref=?1 AND l.role IN (SELECT value FROM json_each(?2)) AND (?3 IS NULL OR a.commit_number<=?3) AND (?4 IS NULL OR a.created_at<=?4) ORDER BY a.root,a.id")?;
        let roles =
            serde_json::to_string(&roles.iter().map(|role| role.as_str()).collect::<Vec<_>>())?;
        let mut rows = statement.query(params![reference.to_string(), roles, through, until])?;
        let mut standing = super::standing_at::StandingAt::new(conn, at)?;
        while let Some(row) = rows.next()? {
            self.check()?;
            let root = row.get::<_, String>(0)?;
            let id = row.get::<_, String>(1)?;
            let current = standing.is_current(&root, &id)?;
            let revision = RevisionReference::exact(root, id);
            if current && visit(revision)?.is_break() {
                self.check()?;
                return Ok(ControlFlow::Break(()));
            }
        }
        self.check()?;
        Ok(ControlFlow::Continue(()))
    }
}

/// Whether the reference `linked` is `message` or a span or block inside it.
fn within(linked: &str, message: &Reference) -> Result<bool> {
    let mut target =
        Reference::parse(linked).map_err(|error| StoreError::stored_data(error.to_string()))?;
    while target != *message {
        let Some(container) = target.container() else {
            return Ok(false);
        };
        target = container;
    }
    Ok(true)
}

/// The commit-position and authored-time bounds of a read at `at`.
fn annotation_bounds(
    at: Option<polylogue_model::read::AnnotationAt>,
) -> (Option<i64>, Option<i64>) {
    match at {
        Some(polylogue_model::read::AnnotationAt::Position(through)) => (Some(through), None),
        Some(polylogue_model::read::AnnotationAt::Time(until)) => (None, Some(until.unix_ms())),
        None => (None, None),
    }
}

mod related;

#[cfg(test)]
mod tests;
