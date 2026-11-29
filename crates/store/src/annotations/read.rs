//! Typed reads of annotations: the authored ones in `authored.annotation`
//! over the stored current-revision index, and the markup ones the index holds
//! (`markup_annotation`, written with the parse of the message that carries
//! the marker). Message annotations include spans through their original
//! typed containers.
use super::*;
use crate::ConnExt as _;
use crate::Reader;
use rusqlite::OptionalExtension as _;
use std::ops::ControlFlow;

impl Reader<'_> {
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
        let mut statement = conn.prepare_cached("SELECT EXISTS(SELECT 1 FROM authored.annotation_key s JOIN authored.annotation_current r ON r.id=s.id WHERE s.key_hash=?1 AND r.current=1 AND r.withdrawn=0)")?;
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
            "SELECT a.root,a.id,l.ref FROM authored.annotation_link l JOIN authored.annotation a ON a.id=l.annotation JOIN authored.annotation_current r ON r.id=a.id WHERE l.role='about' AND r.current=1 AND r.withdrawn=0 AND ?6 IS NULL AND ?7 IS NULL AND (l.ref=?1 OR (l.ref>=?2 AND l.ref<?3) OR (l.ref>=?4 AND l.ref<?5)) ORDER BY a.root,a.id,l.ref"
        };
        let mut statement = conn.prepare_cached(sql)?;
        let mut links = at
            .map(|at| StoredLinks::at_annotation(conn, at))
            .transpose()?;
        let mut graph = links.as_mut().map(Currency::new);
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
                        .current(&authored::Revision::new(
                            &revision.root,
                            revision.revision.as_ref().unwrap(),
                        ))
                        .map_err(currency_error)?
                {
                    continue;
                }
                if visit(revision)?.is_break() {
                    self.check()?;
                    return Ok(ControlFlow::Break(()));
                }
            }
        }
        drop(rows);
        let mut markup = conn.prepare_cached(
            "SELECT a.id,min(a.created_at),l.ref FROM markup_annotation_link l
             JOIN markup_annotation a ON a.input_pk=l.input_pk AND a.chain=l.chain AND a.id=l.annotation
             WHERE l.role='about' AND (l.ref=?1 OR (l.ref>=?2 AND l.ref<?3) OR (l.ref>=?4 AND l.ref<?5))
             GROUP BY a.id,l.ref ORDER BY a.id,l.ref",
        )?;
        let mut rows = markup.query(params![
            reference.to_string(),
            message_prefix,
            message_end,
            block_prefix,
            block_end
        ])?;
        let mut previous = None;
        while let Some(row) = rows.next()? {
            self.check()?;
            let id: String = row.get(0)?;
            if previous.as_ref() == Some(&id)
                || !markup_visible(at, row.get(1)?)
                || !within(&row.get::<_, String>(2)?, &reference)?
            {
                continue;
            }
            previous = Some(id.clone());
            if visit(RevisionReference::exact(id.clone(), id))?.is_break() {
                self.check()?;
                return Ok(ControlFlow::Break(()));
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

    /// Exact revisions remain readable when superseded or withdrawn. A
    /// markup annotation is its own one revision.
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
        let row = match row {
            None if reference
                .revision
                .as_ref()
                .is_none_or(|id| *id == reference.root) =>
            {
                markup(conn, &reference.root)?
            }
            row => row,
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
    /// never becomes a chosen winner.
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
        let mut links = at
            .map(|at| StoredLinks::at_annotation(conn, at))
            .transpose()?;
        let mut graph = links.as_mut().map(Currency::new);
        while let Some(row) = rows.next()? {
            self.check()?;
            let root = row.get::<_, String>(0)?;
            let id = row.get::<_, String>(1)?;
            let revision = RevisionReference::exact(root, id.clone());
            let current = if let Some(graph) = &mut graph {
                graph
                    .current(&authored::Revision::new(&revision.root, &id))
                    .map_err(currency_error)?
            } else {
                self.annotation_revision_state(&revision)?
                    .is_some_and(|state| state.current)
            };
            if current && visit(revision)?.is_break() {
                self.check()?;
                return Ok(ControlFlow::Break(()));
            }
        }
        drop(rows);
        let mut markup = conn.prepare_cached(
            "SELECT a.id,min(a.created_at) FROM markup_annotation_link l
             JOIN markup_annotation a ON a.input_pk=l.input_pk AND a.chain=l.chain AND a.id=l.annotation
             WHERE l.ref=?1 AND l.role IN (SELECT value FROM json_each(?2))
             GROUP BY a.id ORDER BY a.id",
        )?;
        let mut rows = markup.query(params![reference.to_string(), roles])?;
        while let Some(row) = rows.next()? {
            self.check()?;
            let id: String = row.get(0)?;
            if markup_visible(at, row.get(1)?)
                && visit(RevisionReference::exact(id.clone(), id))?.is_break()
            {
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

/// A markup annotation has no authored commit, so a read bounded by commit
/// position leaves it out; a time bound applies to its authored time, and an
/// unknown time stays outside every bound.
fn markup_visible(
    at: Option<polylogue_model::read::AnnotationAt>,
    created_at: Option<i64>,
) -> bool {
    match at {
        None => true,
        Some(polylogue_model::read::AnnotationAt::Position(_)) => false,
        Some(polylogue_model::read::AnnotationAt::Time(until)) => {
            created_at.is_some_and(|at| at <= until.unix_ms())
        }
    }
}

/// The markup annotation `id` from the index, with its links. A marker
/// carried by several inputs is one annotation; the first input's row is read.
fn markup(conn: &Connection, id: &str) -> Result<Option<Annotation>> {
    type Row = (
        i64,
        i64,
        String,
        Option<String>,
        Option<String>,
        String,
        Option<i64>,
    );
    let found: Option<Row> = conn
        .prepare_cached(
            "SELECT input_pk,chain,kind,key,value,author,created_at FROM markup_annotation
             WHERE id=?1 ORDER BY input_pk,chain LIMIT 1",
        )?
        .query_row([id], |row| <Row>::try_from(row))
        .optional()?;
    let Some((input_pk, chain, kind, key, value, author, created_at)) = found else {
        return Ok(None);
    };
    let mut links = Vec::new();
    let mut statement = conn.prepare_cached(
        "SELECT role,ref FROM markup_annotation_link
         WHERE input_pk=?1 AND chain=?2 AND annotation=?3 ORDER BY role,ref",
    )?;
    let mut rows = statement.query(params![input_pk, chain, id])?;
    while let Some(row) = rows.next()? {
        let reference: String = row.get(1)?;
        links.push(AnnotationLink {
            role: decode_name(0, row.get(0)?)?,
            reference: Reference::parse(&reference).map_err(|error| {
                StoreError::stored(1, format!("reference {reference:?}: {error}"))
            })?,
            seen_hash: None,
            quote: None,
        });
    }
    Ok(Some(Annotation {
        fact: AnnotationFact {
            id: id.into(),
            root: id.into(),
            kind: decode_name::<AnnotationKind>(2, kind)?,
            key,
            value: value
                .map(|value| serde_json::from_str(&value))
                .transpose()?,
            author: decode_id::<Author>(5, author)?,
            via: Channel::Markup,
            // The index does not record which machine captured the marker.
            machine: String::new(),
            created_at: created_at.map(|at| decode_time(6, at)).transpose()?,
            valid_until: None,
            links,
        },
        commit_seq: 0,
    }))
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

#[cfg(test)]
mod tests;
