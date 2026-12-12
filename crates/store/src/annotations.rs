//! Annotation records in authored.db, their links and the stored
//! current-revision index. Write policy resolves selectors before this layer
//! receives immutable records; every record written here updates
//! `revision_standing` for exactly the roots it can affect, in the same
//! transaction.
use crate::row::{Rows as _, row};
use crate::row::{decode_hash, decode_id, decode_name, decode_time};
use crate::{Result, StoreError};
use authored::{Currency, CurrencyError, Holders, Links, Revision, Target, UniqueSlot};
use polylogue_model::{
    Author, BlobHash, Reference, RevisionReference, Timestamp,
    annotation::{Annotation, AnnotationFact, AnnotationKind, AnnotationLink, LinkRole, Quote},
    authorship::Channel,
};
use rusqlite::{Connection, params};
use std::collections::BTreeSet;
use std::ops::ControlFlow;

pub(crate) mod current_revisions;
mod saved;
pub(crate) mod sql;
pub(crate) use saved::{
    CurrentSavedDefinition, SavedInput, SavedPreparation, SavedResolver, named_current,
    named_revision, saved_query_snapshot, saved_revision_number, single_named_current,
};
pub(crate) mod imports;
pub(crate) mod pages;
pub use pages::StoredPage;
mod read;
pub(crate) mod seen;
pub(crate) mod settings;
mod write;
pub(crate) use write::{WriteContext, revise_preparing, write_parts_preparing, write_preparing};

row! {
    struct AnnotationRow {
        id: String,
        root: String,
        kind: String,
        key: Option<String>,
        value: Option<String>,
        author: String,
        via: String,
        machine: String,
        created_at: Option<i64>,
        valid_until: Option<i64>,
        commit_number: u64,
    }
    statements {
        const OF_ID = "SELECT id,root,kind,key,value,author,via,machine,created_at,valid_until,commit_number
            FROM authored.annotation WHERE id=?1";
        const AFTER = "SELECT id,root,kind,key,value,author,via,machine,created_at,valid_until,commit_number
            FROM authored.annotation WHERE commit_number>?1 ORDER BY commit_number,id";
        const ALL = "SELECT id,root,kind,key,value,author,via,machine,created_at,valid_until,commit_number
            FROM authored.annotation ORDER BY commit_number,id";
    }
}

row! {
    struct AnnotationLinkRow {
        role: String,
        reference: String,
        seen_hash: Option<Vec<u8>>,
        quote: Option<String>,
    }
    statements {
        const OF_ANNOTATION = "SELECT role,ref AS reference,seen_hash,quote
            FROM authored.annotation_link WHERE annotation=?1 ORDER BY role,ref";
    }
}

row! {
    struct IncomingLinkRow {
        root: String,
        id: String,
        created_at: Option<i64>,
        commit_number: i64,
    }
    statements {
        const OF_REFERENCE = "SELECT a.root,a.id,a.created_at,a.commit_number
            FROM authored.annotation_link l JOIN authored.annotation a ON a.id=l.annotation
            WHERE l.ref=?1 AND l.role=?2 ORDER BY a.root,a.id";
    }
}

row! {
    struct RevisionRow {
        id: String,
        created_at: Option<i64>,
        commit_number: i64,
    }
    statements {
        const OF_ROOT = "SELECT id,created_at,commit_number FROM authored.annotation WHERE root=?1 ORDER BY id";
        const ALTERNATES = "SELECT id,created_at,commit_number FROM authored.alternate WHERE root=?1 ORDER BY id";
        const OF_BASE = "SELECT id,created_at,commit_number FROM authored.alternate WHERE root=?1 AND base=?2 ORDER BY id";
        const BASE_OF = "SELECT base AS id,created_at,commit_number FROM authored.alternate WHERE root=?1 AND id=?2 AND base IS NOT NULL";
    }
}

row! {
    struct OutgoingLinkRow {
        reference: String,
        created_at: Option<i64>,
        commit_number: i64,
    }
    statements {
        const OF_ANNOTATION = "SELECT l.ref AS reference,a.created_at,a.commit_number
            FROM authored.annotation_link l JOIN authored.annotation a ON a.id=l.annotation
            WHERE l.annotation=?1 AND l.role=?2 AND a.root=?3 ORDER BY l.ref";
    }
}

row! {
    struct SlotHolderRow {
        root: String,
        id: String,
    }
    statements {
        const OF_KEY = "SELECT a.root,a.id FROM authored.annotation_key s
            JOIN authored.annotation a ON a.id=s.id WHERE s.key_hash=?1 ORDER BY a.root,a.id";
    }
}

fn record(row: AnnotationRow) -> Result<Annotation> {
    Ok(Annotation {
        fact: AnnotationFact {
            id: row.id,
            root: row.root,
            kind: decode_name::<AnnotationKind>(2, row.kind)?,
            key: row.key,
            value: row
                .value
                .map(|value| serde_json::from_str(&value))
                .transpose()?,
            author: decode_id::<Author>(5, row.author)?,
            via: decode_name::<Channel>(6, row.via)?,
            machine: row.machine,
            created_at: row.created_at.map(|at| decode_time(8, at)).transpose()?,
            valid_until: row.valid_until.map(|at| decode_time(9, at)).transpose()?,
            links: Vec::new(),
        },
        commit_number: row.commit_number,
    })
}
fn links(conn: &Connection, id: &str) -> Result<Vec<AnnotationLink>> {
    let mut result = Vec::new();
    let _ = conn.each(&AnnotationLinkRow::OF_ANNOTATION, [id], |row| {
        result.push(AnnotationLink {
            role: decode_name(0, row.role)?,
            reference: Reference::parse(&row.reference).map_err(|error| {
                StoreError::stored(1, format!("reference {:?}: {error}", row.reference))
            })?,
            seen_hash: row
                .seen_hash
                .map(|hash| decode_hash(2, hash))
                .transpose()?
                .map(BlobHash),
            quote: row
                .quote
                .map(|quote| serde_json::from_str::<Quote>(&quote))
                .transpose()?,
        });
        Ok(ControlFlow::Continue(()))
    })?;
    Ok(result)
}

/// One stored revision by its ID, with its links.
pub(crate) fn get(conn: &Connection, id: &str) -> Result<Option<Annotation>> {
    let Some(row) = conn.maybe(&AnnotationRow::OF_ID, [id])? else {
        return Ok(None);
    };
    let mut annotation = record(row)?;
    annotation.fact.links = links(conn, id)?;
    Ok(Some(annotation))
}

/// Whether any revision of an annotation family is stored.
pub(crate) fn family_present(conn: &Connection, root: &str) -> Result<bool> {
    Ok(conn
        .prepare_cached("SELECT 1 FROM authored.annotation WHERE root=?1 LIMIT 1")?
        .exists([root])?)
}

/// Streams stored facts, current or not, in deterministic order.
pub(crate) fn visit(
    conn: &Connection,
    after: Option<u64>,
    mut visit: impl FnMut(Annotation) -> Result<()>,
) -> Result<()> {
    let after = after.map(i64::try_from).transpose().map_err(|_| {
        crate::StoreError::internal("commit position exceeds SQLite's integer range")
    })?;
    let mut read = |row| {
        let mut annotation = record(row)?;
        annotation.fact.links = links(conn, &annotation.fact.id)?;
        visit(annotation)?;
        Ok(ControlFlow::Continue(()))
    };
    let _ = match after {
        Some(after) => conn.each(&AnnotationRow::AFTER, [after], &mut read)?,
        None => conn.each(&AnnotationRow::ALL, [], &mut read)?,
    };
    Ok(())
}

/// Families whose current revisions can change when these newly committed facts arrive.
/// Includes withdrawal/reinstatement targets through the owning link rules.
pub(crate) fn changed_roots(conn: &Connection, after: i64) -> Result<BTreeSet<String>> {
    let after = u64::try_from(after)
        .map_err(|_| crate::StoreError::stored_data("negative commit position"))?;
    let mut links = StoredLinks::new(conn)?;
    let mut roots = BTreeSet::new();
    visit(conn, Some(after), |annotation| {
        roots.extend(authored::affected_roots(
            &mut links,
            &header(&annotation.fact),
        )?);
        Ok(())
    })?;
    Ok(annotation_roots(roots))
}

pub(crate) fn canonical_fact(fact: &AnnotationFact) -> Result<AnnotationFact> {
    fact.canonicalized().map_err(crate::StoreError::internal)
}

/// The exact rubric revision an annotation was derived from: the one
/// `derived_from` link to a stored rubric.
fn rubric_of<'a>(
    conn: &Connection,
    links: impl IntoIterator<Item = (LinkRole, &'a Reference)>,
) -> Result<Option<Reference>> {
    let mut rubrics = BTreeSet::new();
    for (role, reference) in links {
        if role != LinkRole::DerivedFrom {
            continue;
        }
        let Reference::Annotation(RevisionReference {
            root,
            revision: Some(id),
        }) = reference
        else {
            continue;
        };
        if get(conn, id)?
            .is_some_and(|row| row.fact.root == *root && row.fact.kind == AnnotationKind::Rubric)
        {
            rubrics.insert(reference.clone());
        }
    }
    if rubrics.len() > 1 {
        return Err(StoreError::Ambiguous {
            reference: "annotation rubric".into(),
            candidates: rubrics.iter().map(ToString::to_string).collect(),
        });
    }
    Ok(rubrics.pop_first())
}

/// The uniqueness slots a stored fact occupies.
fn slots_of(conn: &Connection, fact: &AnnotationFact) -> Result<Vec<UniqueSlot>> {
    let rubric = if fact.kind == AnnotationKind::RubricValue {
        // A stored fact was validated when written, and its rubric may arrive
        // later (a bundle, the confirmed stream): with no stored rubric, the
        // one exact annotation it was derived from is the rubric.
        match rubric_of(
            conn,
            fact.links.iter().map(|link| (link.role, &link.reference)),
        )? {
            Some(rubric) => Some(rubric),
            None => {
                let mut derived = fact.links.iter().filter(|link| {
                    link.role == LinkRole::DerivedFrom
                        && matches!(
                            link.reference,
                            Reference::Annotation(RevisionReference {
                                revision: Some(_),
                                ..
                            })
                        )
                });
                match (derived.next(), derived.next()) {
                    (Some(link), None) => Some(link.reference.clone()),
                    _ => None,
                }
            }
        }
    } else {
        None
    };
    Ok(fact
        .unique(rubric.as_ref())
        .map_err(crate::StoreError::stored_data)?
        .map(|unique| unique.slots)
        .unwrap_or_default())
}

/// The shared graph uses string keys. Qualify both fields because Plan
/// uses a new revision ID as its family key too. The suffix is opaque:
/// splitting only the first colon preserves order and every native name.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Entity {
    Annotation,
    Alternate,
}

impl Entity {
    fn name(self) -> &'static str {
        match self {
            Self::Annotation => "annotation",
            Self::Alternate => "alternate",
        }
    }
    pub(crate) fn key(self, id: &str) -> String {
        format!("{}:{id}", self.name())
    }
    fn split(key: &str) -> (Self, &str) {
        match key.split_once(':') {
            Some(("annotation", raw)) => (Self::Annotation, raw),
            Some(("alternate", raw)) => (Self::Alternate, raw),
            _ => unreachable!("only graph keys constructed by Entity enter Currency"),
        }
    }
    fn revision(self, root: &str, id: &str) -> Revision {
        Revision::new(self.key(root), self.key(id))
    }
    fn target(self, revision: &RevisionReference) -> Target {
        match &revision.revision {
            Some(id) => Target::Revision(self.revision(&revision.root, id)),
            None => Target::Root(self.key(&revision.root)),
        }
    }
    fn reference(self, root: &str, id: Option<&str>) -> Reference {
        let revision = RevisionReference {
            root: root.into(),
            revision: id.map(String::from),
        };
        match self {
            Self::Annotation => Reference::Annotation(revision),
            Self::Alternate => Reference::Alternate {
                revision,
                part: None,
            },
        }
    }
}

fn native(key: &str) -> &str {
    Entity::split(key).1
}

fn annotation_roots(keys: BTreeSet<String>) -> BTreeSet<String> {
    keys.into_iter()
        .filter_map(|key| {
            let (entity, root) = Entity::split(&key);
            (entity == Entity::Annotation).then(|| root.to_owned())
        })
        .collect()
}

fn withdrawal_target(reference: &Reference) -> Option<Target> {
    match reference {
        Reference::Annotation(revision) => Some(Entity::Annotation.target(revision)),
        Reference::Alternate {
            revision,
            part: None,
        } => Some(Entity::Alternate.target(revision)),
        _ => None,
    }
}

fn header(fact: &AnnotationFact) -> authored::Header {
    let mut revises = BTreeSet::new();
    let mut withdraws = BTreeSet::new();
    for link in &fact.links {
        match (link.role, &link.reference) {
            (
                LinkRole::Revises,
                Reference::Annotation(RevisionReference {
                    root,
                    revision: Some(id),
                }),
            ) => {
                revises.insert(Entity::Annotation.revision(root, id));
            }
            (LinkRole::Withdraws, reference) => {
                withdraws.extend(withdrawal_target(reference));
            }
            _ => {}
        }
    }
    authored::Header {
        root: Entity::Annotation.key(&fact.root),
        rev: Entity::Annotation.key(&fact.id),
        kind: fact.kind.as_str().into(),
        key: fact.key.clone(),
        value: fact.value.clone(),
        author: fact.author.to_string(),
        via: fact.via.as_str().into(),
        at: fact.created_at.map(Timestamp::unix_ms),
        revises,
        withdraws,
    }
}

/// Stores facts with their links and slots and brings `revision_standing` up to
/// date for every root they can affect. The caller owns the transaction,
/// including its commit number. An exact repeat of a stored fact changes
/// nothing; a different fact under a stored ID is refused.
pub(crate) fn apply(conn: &Connection, annotations: &[AnnotationFact], counter: i64) -> Result<()> {
    apply_revisions(
        conn,
        annotations,
        &polylogue_model::AlternateEffect::default(),
        counter,
    )
}

/// A restored effect may contain both namespaces. Admit all its records
/// before computing standing so even reconnected families refresh once.
pub(crate) fn apply_revisions(
    conn: &Connection,
    annotations: &[AnnotationFact],
    alternates: &polylogue_model::AlternateEffect,
    counter: i64,
) -> Result<()> {
    if counter < 0 {
        return Err(crate::StoreError::stored_data("negative commit position"));
    }
    let mut roots = crate::alternates::insert_facts(conn, alternates, counter)?;
    let mut written = Vec::new();
    for annotation in annotations {
        let annotation = canonical_fact(annotation)?;
        if let Some(existing) = get(conn, &annotation.id)? {
            if existing.fact != annotation {
                return Err(StoreError::Conflict(
                    exact(&annotation.root, &annotation.id).to_string(),
                ));
            }
            continue;
        }
        let record = header(&annotation);
        let slots = slots_of(conn, &annotation)?;
        insert(conn, &annotation, &record, &slots, counter)?;
        written.push(record);
    }
    let mut stored = StoredLinks::new(conn)?;
    for record in &written {
        roots.extend(authored::affected_roots(&mut stored, record)?);
    }
    current_revisions::recompute(conn, roots)
}

/// Check each link when both ends are known, whichever end arrived last.
/// Existing revisions can already name this record after an out-of-order
/// import. Walking those links checks whether a new base closes a cycle.
fn check_revision_links(conn: &Connection, record: &authored::Header) -> Result<()> {
    use rusqlite::OptionalExtension as _;
    let wrong_family =
        |child: &Revision, target: &str, root: &str| polylogue_model::Reason::BadAnnotation {
            problem: format!(
                "revision {} names base {target} stored in family {root}",
                reference(child)
            ),
        };
    let arriving = Revision::new(&record.root, &record.rev);
    let mut identity =
        conn.prepare_cached("SELECT root,kind FROM authored.annotation WHERE id=?1")?;
    for base in &record.revises {
        if base.rev == record.rev {
            return Err(polylogue_model::Reason::BadAnnotation {
                problem: format!("revision links form a cycle at {}", reference(&arriving)),
            }
            .into());
        }
        let Some((root, kind)) = identity
            .query_row([native(&base.rev)], |row| <(String, String)>::try_from(row))
            .optional()?
        else {
            continue;
        };
        if root != native(&base.root) {
            return Err(wrong_family(&arriving, &reference(base).to_string(), &root).into());
        }
        if kind != record.kind {
            return Err(polylogue_model::Reason::RevisionChangesKind {}.into());
        }
    }
    // In an exact annotation reference the root escapes '@'. The first
    // separator and everything after it identify the edition, including any
    // further '@' in the ID. Compare the complete reference for its family.
    let target = reference(&arriving).to_string();
    let mut incoming = conn.prepare_cached(
        "SELECT a.root,a.id,a.kind,l.ref FROM authored.annotation_link l
         JOIN authored.annotation a ON a.id=l.annotation
         WHERE l.role='revises'
           AND substr(CAST(l.ref AS BLOB),instr(CAST(l.ref AS BLOB),x'40'))
             = substr(CAST(?1 AS BLOB),instr(CAST(?1 AS BLOB),x'40'))",
    )?;
    let mut pending = Vec::new();
    let mut rows = incoming.query([&target])?;
    while let Some(row) = rows.next()? {
        let (root, id, kind, claimed) = <(String, String, String, String)>::try_from(row)?;
        let child = Entity::Annotation.revision(&root, &id);
        if claimed != target {
            return Err(wrong_family(&child, &claimed, native(&record.root)).into());
        }
        if kind != record.kind {
            return Err(polylogue_model::Reason::RevisionChangesKind {}.into());
        }
        pending.push(child);
    }
    if !record.revises.is_empty() {
        let mut links = StoredLinks::new(conn)?;
        let mut visited = BTreeSet::from([arriving]);
        while let Some(child) = pending.pop() {
            if record.revises.contains(&child) {
                return Err(polylogue_model::Reason::BadAnnotation {
                    problem: format!("revision links form a cycle at {}", reference(&child)),
                }
                .into());
            }
            if visited.insert(child.clone()) {
                pending.extend(links.revisers(&child)?);
            }
        }
    }
    Ok(())
}

/// Inserts one fact, its links and its slots; the caller recomputes current revisions.
fn insert(
    conn: &Connection,
    annotation: &AnnotationFact,
    record: &authored::Header,
    slots: &[UniqueSlot],
    counter: i64,
) -> Result<()> {
    check_revision_links(conn, record)?;
    pages::check_arriving(conn, annotation)?;
    conn.execute("INSERT INTO authored.annotation(id,root,kind,key,value,author,via,machine,created_at,valid_until,commit_number) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11)", params![
        annotation.id, annotation.root, annotation.kind.as_str(), annotation.key,
        annotation.value.as_ref().map(serde_json::to_string).transpose()?,
        annotation.author.to_string(), annotation.via.as_str(), annotation.machine,
        annotation.created_at.map(Timestamp::unix_ms), annotation.valid_until.map(Timestamp::unix_ms), counter,
    ])?;
    for link in &annotation.links {
        conn.execute(
            "INSERT INTO authored.annotation_link(annotation,role,ref,seen_hash,quote) VALUES(?1,?2,?3,?4,?5)",
            params![
                annotation.id,
                link.role.as_str(),
                link.reference.to_string(),
                link.seen_hash.map(|hash| hash.0.to_vec()),
                link.quote.as_ref().map(serde_json::to_string).transpose()?,
            ],
        )?;
    }
    for slot in slots {
        conn.execute(
            "INSERT OR IGNORE INTO authored.annotation_key(key_hash,id) VALUES(?1,?2)",
            params![slot.digest().as_slice(), annotation.id],
        )?;
    }
    Ok(())
}

fn exact(root: &str, revision: &str) -> Reference {
    Reference::Annotation(RevisionReference {
        root: root.into(),
        revision: Some(revision.into()),
    })
}

fn reference(revision: &Revision) -> Reference {
    let (entity, root) = Entity::split(&revision.root);
    entity.reference(root, Some(native(&revision.rev)))
}

fn target_reference(target: &Target) -> Reference {
    match target {
        Target::Root(key) => {
            let (entity, root) = Entity::split(key);
            entity.reference(root, None)
        }
        Target::Revision(revision) => reference(revision),
    }
}

fn check_read() -> Result<()> {
    if let Some(limit) = crate::read::limit::ReadLimit::current() {
        limit.check()?;
    }
    Ok(())
}

/// The links of stored annotations, for the shared current-revision and request rules.
/// Reads go through the connection's `authored` schema; an as-of view keeps only
/// records written by a time.
pub(crate) struct StoredLinks<'a> {
    conn: &'a Connection,
    until: Option<UntilBound>,
    through: Option<i64>,
}

#[derive(Clone, Copy)]
struct UntilBound {
    millis: i64,
    inclusive: bool,
}

impl<'a> StoredLinks<'a> {
    pub(crate) fn new(conn: &'a Connection) -> Result<Self> {
        Ok(Self {
            conn,
            until: None,
            through: None,
        })
    }
    fn at_annotation(
        conn: &'a Connection,
        at: polylogue_model::read::AnnotationAt,
    ) -> Result<Self> {
        match at {
            polylogue_model::read::AnnotationAt::Position(through) => {
                Self::at_commit(conn, through)
            }
            polylogue_model::read::AnnotationAt::Time(until) => Self::as_of(conn, until),
        }
    }
    /// Facts accepted through one local archive commit number.
    pub(crate) fn at_commit(conn: &'a Connection, through: i64) -> Result<Self> {
        Ok(Self {
            through: Some(through),
            ..Self::new(conn)?
        })
    }
    fn committed(&self, commit: i64) -> bool {
        self.through.is_none_or(|through| commit <= through)
    }
    /// Records written at or before `until`, by the writer's clock.
    pub(crate) fn as_of(conn: &'a Connection, until: Timestamp) -> Result<Self> {
        Ok(Self {
            until: Some(UntilBound {
                millis: until.unix_ms(),
                inclusive: true,
            }),
            ..Self::new(conn)?
        })
    }
    /// Records written strictly before `until`.
    pub(crate) fn before(conn: &'a Connection, until: Timestamp) -> Result<Self> {
        Ok(Self {
            until: Some(UntilBound {
                millis: until.unix_ms(),
                inclusive: false,
            }),
            ..Self::new(conn)?
        })
    }
    fn in_view(&self, created_at: Option<i64>) -> bool {
        match self.until {
            None => true,
            Some(UntilBound {
                millis,
                inclusive: true,
            }) => created_at.is_some_and(|at| at <= millis),
            Some(UntilBound {
                millis,
                inclusive: false,
            }) => created_at.is_some_and(|at| at < millis),
        }
    }
    fn incoming(&self, reference: &Reference, role: LinkRole) -> Result<Vec<Revision>> {
        check_read()?;
        let mut incoming = Vec::new();
        let _ = self.conn.each(
            &IncomingLinkRow::OF_REFERENCE,
            params![reference.to_string(), role.as_str()],
            |row| {
                check_read()?;
                if self.in_view(row.created_at) && self.committed(row.commit_number) {
                    incoming.push(Entity::Annotation.revision(&row.root, &row.id));
                }
                Ok(ControlFlow::Continue(()))
            },
        )?;
        Ok(incoming)
    }

    fn outgoing(&self, record: &Revision, role: LinkRole) -> Result<Vec<Reference>> {
        check_read()?;
        let mut references = Vec::new();
        let _ = self.conn.each(
            &OutgoingLinkRow::OF_ANNOTATION,
            params![native(&record.rev), role.as_str(), native(&record.root)],
            |row| {
                let text = row.reference;
                if self.in_view(row.created_at) && self.committed(row.commit_number) {
                    references.push(Reference::parse(&text).map_err(|error| {
                        StoreError::stored(0, format!("reference {text:?}: {error}"))
                    })?);
                }
                Ok(ControlFlow::Continue(()))
            },
        )?;
        Ok(references)
    }
}

impl Links for StoredLinks<'_> {
    type Error = StoreError;
    fn revisions(&mut self, key: &str) -> Result<Vec<Revision>> {
        check_read()?;
        let (entity, root) = Entity::split(key);
        let statement = match entity {
            Entity::Annotation => &RevisionRow::OF_ROOT,
            Entity::Alternate => &RevisionRow::ALTERNATES,
        };
        let mut result = Vec::new();
        let _ = self.conn.each(statement, [root], |row| {
            if self.in_view(row.created_at) && self.committed(row.commit_number) {
                result.push(entity.revision(root, &row.id));
            }
            Ok(ControlFlow::Continue(()))
        })?;
        Ok(result)
    }
    fn revisers(&mut self, revision: &Revision) -> Result<Vec<Revision>> {
        let (entity, root) = Entity::split(&revision.root);
        match entity {
            Entity::Annotation => self.incoming(&reference(revision), LinkRole::Revises),
            Entity::Alternate => {
                check_read()?;
                Ok(self
                    .conn
                    .all(&RevisionRow::OF_BASE, params![root, native(&revision.rev)])?
                    .into_iter()
                    .filter(|row| self.in_view(row.created_at) && self.committed(row.commit_number))
                    .map(|row| entity.revision(root, &row.id))
                    .collect())
            }
        }
    }
    fn withdrawers(&mut self, target: &Target) -> Result<Vec<Revision>> {
        self.incoming(&target_reference(target), LinkRole::Withdraws)
    }
    fn revises(&mut self, record: &Revision) -> Result<Vec<Revision>> {
        let (entity, root) = Entity::split(&record.root);
        match entity {
            Entity::Annotation => Ok(self
                .outgoing(record, LinkRole::Revises)?
                .into_iter()
                .filter_map(|base| match base {
                    Reference::Annotation(RevisionReference {
                        root,
                        revision: Some(id),
                    }) => Some(entity.revision(&root, &id)),
                    _ => None,
                })
                .collect()),
            Entity::Alternate => {
                check_read()?;
                Ok(self
                    .conn
                    .all(&RevisionRow::BASE_OF, params![root, native(&record.rev)])?
                    .into_iter()
                    .filter(|row| self.in_view(row.created_at) && self.committed(row.commit_number))
                    .map(|row| entity.revision(root, &row.id))
                    .collect())
            }
        }
    }
    fn withdraws(&mut self, record: &Revision) -> Result<Vec<Target>> {
        if Entity::split(&record.root).0 == Entity::Alternate {
            return Ok(Vec::new());
        }
        Ok(self
            .outgoing(record, LinkRole::Withdraws)?
            .iter()
            .filter_map(withdrawal_target)
            .collect())
    }
}

impl Holders for StoredLinks<'_> {
    fn holders(&mut self, slot: &UniqueSlot) -> Result<Vec<Revision>> {
        check_read()?;
        Ok(self
            .conn
            .all(&SlotHolderRow::OF_KEY, [slot.digest().as_slice()])?
            .into_iter()
            .map(|row| Entity::Annotation.revision(&row.root, &row.id))
            .collect())
    }
}

pub(crate) fn currency_error(error: CurrencyError<StoreError>) -> StoreError {
    match error {
        CurrencyError::Source(error) => error,
        CurrencyError::Cycle(revision) => polylogue_model::Reason::WithdrawalCycle {
            revision: reference(&revision).to_string(),
        }
        .into(),
    }
}

/// The current revisions of an annotation or alternate root, sorted. More than
/// one is a conflict; none means every revision is withdrawn.
pub(crate) fn heads(conn: &Connection, root: &Reference) -> Result<Vec<Reference>> {
    let (entity, root) = match root {
        Reference::Annotation(RevisionReference {
            root,
            revision: None,
        }) => (Entity::Annotation, root),
        Reference::Alternate {
            revision:
                RevisionReference {
                    root,
                    revision: None,
                },
            part: None,
        } => (Entity::Alternate, root),
        _ => {
            return Err(StoreError::internal(
                "heads require an annotation or alternate root",
            ));
        }
    };
    current_revisions::stored_heads(conn, entity, root)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<AnnotationRow>();
    check.row::<AnnotationLinkRow>();
    check.row::<IncomingLinkRow>();
    check.row::<RevisionRow>();
    check.row::<OutgoingLinkRow>();
    check.row::<SlotHolderRow>();

    saved::declared_rows(check);
}
