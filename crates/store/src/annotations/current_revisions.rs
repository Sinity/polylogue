//! Derived standing for both authored namespaces. The writer publishes
//! changes with their immutable facts. Reads seek by kind and ID or family.
use super::{Entity, StoredLinks, native, revisions_error};
use crate::row::Columns as _;
use crate::{Reader, Result};
use authored::CurrentRevisions;
use polylogue_model::{Reference, RevisionReference, Timestamp};
use rusqlite::{Connection, OptionalExtension, params};
use std::collections::BTreeSet;

/// Whether an annotation family is present and which of its revisions are
/// current. No current revision means every revision is withdrawn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FamilyState {
    pub root: Reference,
    pub heads: Vec<Reference>,
}
impl FamilyState {
    pub fn withdrawn(&self) -> bool {
        self.heads.is_empty()
    }
    pub fn conflict(&self) -> bool {
        self.heads.len() > 1
    }
}

polylogue_model::stored_names! {
    /// A revision's place in its family, as `revision_standing.state` stores it.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Standing {
        /// Not withdrawn, and no later revision that is not withdrawn revises it.
        Current => "current",
        /// A later revision that is not withdrawn revises it.
        Superseded => "superseded",
        /// A withdrawal that is not itself withdrawn names it or its root.
        Withdrawn => "withdrawn",
    }
}

impl Standing {
    /// The standing of the shared rule's verdict, which never calls a
    /// withdrawn revision current.
    pub(crate) fn of(current: bool, withdrawn: bool) -> Result<Self> {
        match (current, withdrawn) {
            (true, false) => Ok(Self::Current),
            (false, false) => Ok(Self::Superseded),
            (false, true) => Ok(Self::Withdrawn),
            (true, true) => Err(crate::StoreError::internal(
                "the current-revisions rule called a withdrawn revision current",
            )),
        }
    }
}

/// One revision's state in its family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RevisionState {
    pub reference: Reference,
    pub standing: Standing,
}

impl RevisionState {
    pub fn is_current(&self) -> bool {
        self.standing == Standing::Current
    }
}

/// Visit each dirty family once. A missing predecessor can name a
/// family without any stored revisions. It contributes no standing row.
fn standings(
    conn: &Connection,
    roots: BTreeSet<String>,
    mut visit: impl FnMut(Entity, &str, &str, Standing) -> Result<()>,
) -> Result<()> {
    let mut links = StoredLinks::new(conn)?;
    let mut graph = CurrentRevisions::new(&mut links);
    for key in roots {
        let (entity, root) = Entity::split(&key);
        for state in graph.root_state(&key).map_err(revisions_error)?.revisions {
            visit(
                entity,
                &root,
                &native(&state.revision.rev),
                Standing::of(state.current, state.withdrawn)?,
            )?;
        }
    }
    Ok(())
}

/// Accepted revisions are immutable. A standing can change but its owner
/// never disappears or moves. Leave unchanged rows and their indexes alone.
pub(crate) fn recompute(conn: &Connection, roots: BTreeSet<String>) -> Result<()> {
    if roots.is_empty() {
        return Ok(());
    }
    let mut write = conn.prepare_cached(
        "INSERT INTO authored.revision_standing(kind,id,root,state) VALUES(?1,?2,?3,?4)
         ON CONFLICT(kind,id) DO UPDATE SET state=excluded.state
         WHERE revision_standing.state<>excluded.state",
    )?;
    let mut annotations = Vec::new();
    standings(conn, roots, |entity, root, id, state| {
        write.execute(params![entity.name(), id, root, state.as_str()])?;
        if entity == Entity::Annotation && annotations.last().is_none_or(|last| last != root) {
            annotations.push(root.to_owned());
        }
        Ok(())
    })?;
    super::fields::refresh(conn, &annotations)
}

/// Format 6 copied the previous annotation answers in the same transaction.
/// Prove equality in both directions before indexing the alternate families.
/// A contradiction rolls back the whole opening transaction, including DDL.
pub(crate) fn convert(conn: &Connection, _schema: &str) -> Result<()> {
    let roots = conn
        .prepare("SELECT DISTINCT root FROM authored.annotation")?
        .query_map([], |row| row.get::<_, String>(0))?
        .map(|root| root.map(|root| Entity::Annotation.key(&root)))
        .collect::<rusqlite::Result<_>>()?;
    let mut previous = conn.prepare(
        "SELECT 1 FROM authored.revision_standing
         WHERE kind='annotation' AND id=?1 AND root=?2 AND state=?3",
    )?;
    let mut remaining: i64 = conn.query_row(
        "SELECT count(*) FROM authored.revision_standing WHERE kind='annotation'",
        [],
        |row| row.get(0),
    )?;
    standings(conn, roots, |entity, root, id, state| {
        if !previous.exists(params![id, root, state.as_str()])? {
            return Err(crate::StoreError::stored_data(format!(
                "stored standing disagrees for {}",
                entity.reference(root, Some(id))
            )));
        }
        remaining -= 1;
        Ok(())
    })?;
    if remaining != 0 {
        return Err(crate::StoreError::stored_data(
            "standing without an annotation",
        ));
    }
    crate::alternates::index_existing(conn)
}

pub(crate) fn head_ids(conn: &Connection, entity: Entity, root: &str) -> Result<Vec<String>> {
    let mut heads = conn.prepare_cached(
        "SELECT id FROM authored.revision_standing WHERE kind=?1 AND root=?2 AND state='current' ORDER BY id",
    )?;
    Ok(heads
        .query_map(params![entity.name(), root], |row| row.get::<_, String>(0))?
        .collect::<rusqlite::Result<_>>()?)
}

pub(crate) fn stored_heads(
    conn: &Connection,
    entity: Entity,
    root: &str,
) -> Result<Vec<Reference>> {
    Ok(head_ids(conn, entity, root)?
        .into_iter()
        .map(|id| entity.reference(root, Some(&id)))
        .collect())
}

fn family(conn: &Connection, root: &str) -> Result<Option<FamilyState>> {
    let present = conn
        .prepare_cached(
            "SELECT 1 FROM authored.revision_standing WHERE kind='annotation' AND root=?1 LIMIT 1",
        )?
        .exists([root])?;
    if !present {
        return Ok(None);
    }
    Ok(Some(FamilyState {
        root: Reference::Annotation(RevisionReference {
            root: root.into(),
            revision: None,
        }),
        heads: stored_heads(conn, Entity::Annotation, root)?,
    }))
}

/// Fills `temp.annotation_history` with each revision's standing among the
/// records written before `cutoff` (Unix milliseconds), for as-of reads, in
/// the names `revision_standing` uses. The rows belong to the pinned read
/// transaction.
pub(crate) fn prepare_history(conn: &Connection, cutoff: i64) -> Result<()> {
    if conn.is_autocommit() {
        return Err(crate::StoreError::internal(
            "as-of annotation state requires a pinned read transaction",
        ));
    }
    conn.execute_batch(
        "CREATE TEMP TABLE IF NOT EXISTS annotation_history (
            cutoff INTEGER NOT NULL,
            id TEXT NOT NULL,
            root TEXT NOT NULL,
            state TEXT NOT NULL,
            PRIMARY KEY(cutoff,id)
        ) STRICT, WITHOUT ROWID;",
    )?;
    let until = Timestamp::from_unix_ms(cutoff).ok_or_else(|| {
        polylogue_model::Reason::OutsideCalendar {
            problem: format!("the as-of cutoff {cutoff} is out of range"),
        }
    })?;
    let roots = conn
        .prepare_cached("SELECT DISTINCT root FROM authored.annotation ORDER BY root")?
        .query_map([], |row| row.get::<_, String>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let mut links = StoredLinks::before(conn, until)?;
    let mut graph = CurrentRevisions::new(&mut links);
    let mut rows = Vec::new();
    for root in roots {
        for revision in graph
            .root_state(&Entity::Annotation.key(&root))
            .map_err(revisions_error)?
            .revisions
        {
            rows.push((
                revision.revision,
                Standing::of(revision.current, revision.withdrawn)?,
            ));
        }
    }
    drop(graph);
    for (revision, state) in rows {
        conn.execute(
            "INSERT OR REPLACE INTO temp.annotation_history(cutoff,id,root,state) VALUES(?1,?2,?3,?4)",
            params![cutoff, native(&revision.rev), native(&revision.root), state.as_str()],
        )?;
    }
    Ok(())
}

impl Reader<'_> {
    pub fn annotation_family_state(&self, root: &RevisionReference) -> Result<Option<FamilyState>> {
        if root.revision.is_some() {
            return Err(crate::StoreError::internal(
                "family state requires an annotation root",
            ));
        }
        let state = family(self.conn()?, &root.root)?;
        self.check()?;
        Ok(state)
    }
    pub fn annotation_revision_state(
        &self,
        revision: &RevisionReference,
    ) -> Result<Option<RevisionState>> {
        let Some(id) = &revision.revision else {
            return Err(crate::StoreError::internal(
                "revision state requires an exact annotation",
            ));
        };
        let conn = self.conn()?;
        let state = conn
            .query_row(
                "SELECT r.state FROM authored.revision_standing r WHERE r.kind='annotation' AND r.id=?1 AND r.root=?2",
                params![id, revision.root],
                |row| {
                    Ok(RevisionState {
                        reference: Reference::Annotation(revision.clone()),
                        standing: row.name(0)?,
                    })
                },
            )
            .optional()?;
        self.check()?;
        Ok(state)
    }
}

#[cfg(test)]
mod tests;
