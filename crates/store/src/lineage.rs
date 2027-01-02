//! One indexed ancestry walk for derived products, current reads and queries.
use crate::row::{Json, Rows as _, SessionPk, Statement, row};
use crate::{Result, query::fields::STRUCTURAL_KINDS};
use polylogue_model::{
    SessionId,
    read::{LineageIssue, SessionLineage},
};
use rusqlite::{Connection, OptionalExtension as _};

/// Marks the lineage summary due for session `id` and every session below it
/// through lineage links: what a link written, removed or retyped, or a
/// session added, removed or turned to or from a stub, can change. The code
/// that makes the change calls it in the change's transaction.
pub(crate) fn mark_pending(conn: &Connection, id: &str) -> Result<()> {
    conn.prepare_cached(&format!(
        "INSERT INTO summary_pending(session_pk,from_order,lineage,rows_changed,message_from)
         WITH RECURSIVE affected(id) AS (
           SELECT ?1
           UNION SELECT l.child_id FROM session_link l JOIN affected a ON l.parent_id=a.id
             WHERE l.kind IN ({STRUCTURAL_KINDS})
         ) SELECT s.pk,X'FF',1,0,NULL FROM affected a JOIN session s ON s.id=a.id WHERE true
         ON CONFLICT(session_pk) DO UPDATE SET lineage=1,marked=marked+1"
    ))?
    .execute([id])?;
    Ok(())
}

/// Whether a link of `kind` places sessions in a lineage.
pub(crate) fn is_lineage(kind: &str) -> bool {
    matches!(kind, "spawn" | "fork" | "continuation" | "resume")
}

/// The visible incoming relations, in the order of their identity.
/// Only the affected child's indexed edge set is read while writing.
pub(crate) fn relation_identity(conn: &Connection, child: &str) -> Result<String> {
    conn.value(
        "SELECT json_group_array(json_array(parent_id,child_id,kind,reason,branch_point,spawning_call,
                                            copies_prefix))
         FROM (SELECT * FROM effective_link WHERE child_id=?1
               ORDER BY parent_id, kind, reason, branch_point, spawning_call)",
        [child],
    )?
    .ok_or_else(|| crate::StoreError::internal("an aggregate read no row"))
}

/// How many sessions' links reads have looked up, for tests of how much of
/// a links tree a page reads.
#[cfg(any(test, feature = "fixture"))]
static LINK_READS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(any(test, feature = "fixture"))]
pub fn link_reads() -> u64 {
    LINK_READS.load(std::sync::atomic::Ordering::Relaxed)
}

/// One stored link between two sessions, as the parse needs it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionLink {
    pub parent: String,
    pub child: String,
    /// A documented provider relationship, or `reference`.
    pub kind: String,
    pub reason: Option<String>,
    pub copies_prefix: bool,
    pub branch_point: Option<String>,
    pub spawning_call: Option<String>,
}

impl SessionLink {
    /// A reference link never joins ancestry.
    pub fn is_reference(&self) -> bool {
        self.kind == polylogue_model::LinkKind::Reference.as_str()
    }
}

row! {
    /// One relation between two sessions, as stored.
    struct LinkRow {
        parent_id: String,
        child_id: String,
        kind: String,
        reason: Option<String>,
        branch_point: Option<String>,
        spawning_call: Option<String>,
        copies_prefix: bool,
    }
    statements {
        const OF_PARENT = "SELECT parent_id, child_id, kind, reason, branch_point, spawning_call, copies_prefix
            FROM effective_link WHERE parent_id = ?1
            ORDER BY parent_id, child_id, kind, reason, branch_point, spawning_call";
        const OF_CHILD = "SELECT parent_id, child_id, kind, reason, branch_point, spawning_call, copies_prefix
            FROM effective_link WHERE child_id = ?1
            ORDER BY parent_id, child_id, kind, reason, branch_point, spawning_call";
    }
}

row! {
    /// A child that can contribute to a reading, with the position of
    /// its spawning call if the transcript contains one.
    pub struct ReadingLink {
        pub child: String,
        pub kind: String,
        pub branch_point: Option<String>,
        pub position: Option<i64>,
    }
    statements {
        const WINDOW = "SELECT l.child_id AS child, l.kind, l.branch_point, c.position
            FROM (
                SELECT pk AS link, NULL AS position FROM session_link INDEXED BY other_children
                    WHERE parent_id=?1 AND kind <> 'spawn' AND kind <> 'reference'
                UNION ALL SELECT link, position FROM spawn_card INDEXED BY spawn_window
                    WHERE ?4 AND parent_id=?1 AND position IS NULL
                UNION ALL SELECT link, position FROM spawn_card INDEXED BY spawn_window
                    WHERE ?4 AND parent_id=?1 AND position>=?2 AND position<?3
            ) c CROSS JOIN session_link l WHERE l.pk=c.link
            ORDER BY l.child_id,l.kind,l.reason,l.branch_point,l.spawning_call";
    }
}

/// Which end of its links a session is.
#[derive(Clone, Copy)]
enum End {
    Parent,
    Child,
}

/// The links whose `end` (the parent or the child) is `session`, one row
/// each; a recorded prefix copy of a pair also says its prefix is copied.
fn links_where(conn: &Connection, end: End, session: &str) -> Result<Vec<SessionLink>> {
    #[cfg(any(test, feature = "fixture"))]
    LINK_READS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let stored = match end {
        End::Parent => &LinkRow::OF_PARENT,
        End::Child => &LinkRow::OF_CHILD,
    };
    Ok(conn
        .all(stored, [session])?
        .into_iter()
        .map(|link| SessionLink {
            copies_prefix: link.copies_prefix,
            parent: link.parent_id,
            child: link.child_id,
            kind: link.kind,
            reason: link.reason,
            branch_point: link.branch_point,
            spawning_call: link.spawning_call,
        })
        .collect())
}

/// One shown statement of a link, as assembly resolves it.
pub(crate) struct LinkStatement {
    pub branch_point: Option<String>,
    pub spawning_call: Option<String>,
    pub copies_prefix: bool,
    pub evidence: String,
    pub source_chain: i64,
    pub input_pk: i64,
}

/// One relation the statements of a (parent, child, kind, reason) give.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Relation {
    pub branch_point: Option<String>,
    pub spawning_call: Option<String>,
    pub copies_prefix: bool,
    pub evidence: String,
    pub source_chain: i64,
    pub input_pk: i64,
}

/// The relations of one (parent, child, kind, reason) from all its
/// statements, ordered by source input ID and chain: coordinates that agree are one relation; a
/// coordinate recorded with several values gives one relation for each;
/// when both differ, every statement stands except one that another
/// statement completes. Each relation takes its input from the first
/// statement it agrees with, its evidence from the least of them all, and
/// copies the prefix when any statement says so.
pub(crate) fn relations(statements: &[LinkStatement]) -> Vec<Relation> {
    use std::collections::{BTreeSet, HashMap, HashSet};
    let Some(evidence) = statements.iter().map(|s| s.evidence.as_str()).min() else {
        return Vec::new();
    };
    let copies_prefix = statements.iter().any(|s| s.copies_prefix);
    let known = |of: fn(&LinkStatement) -> &Option<String>| {
        statements
            .iter()
            .filter_map(|statement| of(statement).clone())
            .collect::<BTreeSet<String>>()
    };
    let branch_points = known(|statement| &statement.branch_point);
    let calls = known(|statement| &statement.spawning_call);
    let coordinates: Vec<(Option<String>, Option<String>)> =
        match (branch_points.len() > 1, calls.len() > 1) {
            (false, false) => vec![(branch_points.first().cloned(), calls.first().cloned())],
            (true, false) => branch_points
                .iter()
                .map(|point| (Some(point.clone()), calls.first().cloned()))
                .collect(),
            (false, true) => calls
                .iter()
                .map(|call| (branch_points.first().cloned(), Some(call.clone())))
                .collect(),
            (true, true) => {
                let with_call: HashSet<&str> = statements
                    .iter()
                    .filter(|s| s.spawning_call.is_some())
                    .filter_map(|s| s.branch_point.as_deref())
                    .collect();
                let with_point: HashSet<&str> = statements
                    .iter()
                    .filter(|s| s.branch_point.is_some())
                    .filter_map(|s| s.spawning_call.as_deref())
                    .collect();
                let kept: BTreeSet<(Option<String>, Option<String>)> = statements
                    .iter()
                    .filter(|s| match (&s.branch_point, &s.spawning_call) {
                        (Some(_), Some(_)) => true,
                        (Some(point), None) => !with_call.contains(point.as_str()),
                        (None, Some(call)) => !with_point.contains(call.as_str()),
                        (None, None) => false,
                    })
                    .map(|s| (s.branch_point.clone(), s.spawning_call.clone()))
                    .collect();
                kept.into_iter().collect()
            }
        };
    // Where each pair of coordinates is stated first.
    let mut stated: HashMap<(Option<&str>, Option<&str>), usize> = HashMap::new();
    for (at, s) in statements.iter().enumerate() {
        stated
            .entry((s.branch_point.as_deref(), s.spawning_call.as_deref()))
            .or_insert(at);
    }
    coordinates
        .into_iter()
        .map(|(branch_point, spawning_call)| {
            // A statement agrees with a coordinate it leaves open.
            let (point, call) = (branch_point.as_deref(), spawning_call.as_deref());
            let first = [(point, call), (point, None), (None, call), (None, None)]
                .iter()
                .filter_map(|pair| stated.get(pair))
                .min()
                .map_or(&statements[0], |at| &statements[*at]);
            Relation {
                branch_point,
                spawning_call,
                copies_prefix,
                evidence: evidence.to_owned(),
                source_chain: first.source_chain,
                input_pk: first.input_pk,
            }
        })
        .collect()
}

/// The prefixes a session inherits, as the `session_prefix` view states
/// them, in its order: each parent with a branch point and whether the
/// child's file copies the prefix. A fork, continuation or resume link
/// gives one, and so does any link or recorded copy that says the prefix is
/// copied.
pub(crate) fn inherited_prefixes(
    conn: &Connection,
    child: &str,
) -> Result<Vec<(String, Option<String>, bool)>> {
    Ok(conn
        .prepare_cached(
            "SELECT parent_id, branch_point, copies_prefix FROM session_prefix
             WHERE child_id = ?1 ORDER BY parent_id, branch_point, copies_prefix",
        )?
        .query_map([child], |row| <(_, _, _)>::try_from(row))?
        .collect::<rusqlite::Result<_>>()?)
}

/// The walk advances only when all recorded structural edges name one parent.
/// Different branch points on that parent remain recorded alternatives, but do not
/// change structural depth. No path is selected between different parents.
fn walk(session: &str) -> String {
    format!(
        "WITH RECURSIVE ancestry(pk,id,depth,path,cycle) AS (
      SELECT pk,id,0,printf('/%d/',pk),0 FROM session WHERE pk={session}
      UNION ALL
      SELECT p.pk,p.id,a.depth+1,a.path||printf('%d/',p.pk),
        instr(a.path,printf('/%d/',p.pk))>0
      FROM ancestry a JOIN session p ON p.id=(
        SELECT min(l.parent_id) FROM session_link l
        WHERE l.child_id=a.id AND l.kind IN ({STRUCTURAL_KINDS})
        HAVING count(DISTINCT l.parent_id)=1)
      WHERE a.cycle=0 AND p.has_transcript=1
    ), terminal AS (SELECT * FROM ancestry ORDER BY depth DESC LIMIT 1),
    observed AS (SELECT t.*, (SELECT json_group_array(parent_id) FROM (
      SELECT DISTINCT l.parent_id FROM session_link l
      WHERE l.child_id=t.id AND l.kind IN ({STRUCTURAL_KINDS})
      ORDER BY l.parent_id)) AS parents FROM terminal t)"
    )
}

fn observed_lineage_sql(session: &str) -> String {
    format!(
        "{} SELECT CASE WHEN cycle=0 AND parents='[]' THEN id END AS root,
      CASE WHEN cycle=0 AND parents='[]' THEN depth END AS depth,
      cycle=0 AND json_array_length(parents)=1 AS root_pending,
      CASE WHEN cycle<>0 THEN 'cycle' WHEN json_array_length(parents)>1 THEN 'conflict'
        WHEN parents<>'[]' THEN 'missing' END AS problem,
      id AS stopped_at, parents FROM observed",
        walk(session)
    )
}

/// Whether the stored lineage row `v` is current: computed under the
/// lineage summary's current version, and its session not marked by a
/// lineage cause. It differs from the rule of every other summary
/// ([`crate::session_sql::current`]) on purpose: lineage follows links,
/// which mark the sessions they reach with a lineage cause, so a mark with
/// none (rows composed) leaves it valid.
macro_rules! lineage_current {
    () => {
        "EXISTS(SELECT 1 FROM summary_state ds WHERE ds.session_pk=v.session_pk AND ds.name='lineage' AND pl_summary_current(ds.name,ds.version))
      AND NOT EXISTS(SELECT 1 FROM summary_pending dd WHERE dd.session_pk=v.session_pk AND dd.lineage=1)"
    };
}

/// Cached products are used only while their structural causes are unchanged.
/// A query during ingestion uses the very same walk, without exposing stale roots.
pub(crate) fn lineage_column_sql(session: &str, column: &str) -> String {
    lineage_value_sql(session, &format!("v.{column}"))
}

/// The logical root's ID, or this session's own ID for unresolved ancestry.
/// A current row with a NULL root already establishes that answer. Only a
/// missing or stale row needs the walk. Read the stored row once for both
/// its validity and its root.
pub fn logical_root_id(s: &str) -> String {
    format!(
        "coalesce((SELECT coalesce(v.root,{s}.id) FROM session_lineage v
          WHERE v.session_pk={s}.pk AND {}),
          (SELECT v.root FROM ({}) v), {s}.id)",
        lineage_current!(),
        observed_lineage_sql(&format!("{s}.pk"))
    )
}

/// Evaluate one expression on the current ancestry, with the same alias
/// for stored and freshly walked rows.
pub(crate) fn lineage_value_sql(session: &str, expression: &str) -> String {
    let valid = format!("v.session_pk={session} AND {}", lineage_current!());
    format!(
        "(CASE WHEN EXISTS(SELECT 1 FROM session_lineage v WHERE {valid})
      THEN (SELECT {expression} FROM session_lineage v WHERE v.session_pk={session})
      ELSE (SELECT {expression} FROM ({}) v) END)",
        observed_lineage_sql(session)
    )
}

row! {
    /// Where a session's ancestry walk stopped: the root and depth when it
    /// reached one, else the problem met and the parents recorded there.
    struct ObservedLineage {
        root: Option<String>,
        depth: Option<u64>,
        root_pending: bool,
        problem: Option<String>,
        stopped_at: String,
        parents: Json<Vec<String>>,
    }
}

row! {
    /// A session's lineage as the lineage derivation stored it.
    struct StoredLineage {
        root: Option<SessionId>,
        depth: Option<u64>,
        root_pending: bool,
        issue: Option<Json<LineageIssue>>,
    }
    statements {
        const CURRENT = concat!(
            "SELECT v.root, v.depth, v.root_pending, v.issue FROM session_lineage v WHERE v.session_pk=?1 AND ",
            lineage_current!()
        );
    }
}

/// The row key of the logical root `session`'s stored lineage names, when it
/// names one other than the session itself.
pub(crate) fn stored_root(conn: &Connection, session: i64) -> Result<Option<i64>> {
    Ok(conn
        .prepare_cached(
            "SELECT r.pk FROM session_lineage v JOIN session s ON s.pk=v.session_pk
             JOIN session r ON r.id=v.root WHERE v.session_pk=?1 AND r.pk<>s.pk",
        )?
        .query_row([session], |row| row.get(0))
        .optional()?)
}

/// Writes `session`'s logical activity from the stored lineage and activity:
/// on a logical root, the `last_active` of the latest session whose stored
/// root it is, itself included; on any other session, its own. Called in the
/// transaction that changes a session's activity or stored root, for that
/// session and for its stored roots before and after, so the value does not
/// depend on the order those changes arrive in.
pub(crate) fn refresh_logical_activity(conn: &Connection, session: i64) -> Result<()> {
    conn.prepare_cached(
        "UPDATE session AS s SET
           (logical_active_at, logical_active_until, logical_active_precision) = (
             SELECT m.last_active_at, m.last_active_until, m.last_active_precision
             FROM session m
             WHERE m.pk=s.pk OR (
               NOT EXISTS(SELECT 1 FROM session_lineage o
                          WHERE o.session_pk=s.pk AND o.root IS NOT s.id AND o.root IS NOT NULL)
               AND m.pk IN (SELECT v.session_pk FROM session_lineage v WHERE v.root=s.id))
             ORDER BY m.last_active_at IS NULL, m.last_active_at DESC,
                      m.last_active_until IS NULL, m.last_active_until DESC, m.pk
             LIMIT 1)
         WHERE s.pk=?1",
    )?
    .execute([session])?;
    Ok(())
}

pub(crate) fn compute_lineage(
    conn: &Connection,
    session: SessionPk,
) -> Result<Option<SessionLineage>> {
    let Some(ObservedLineage {
        root,
        depth,
        root_pending,
        problem,
        stopped_at,
        parents: Json(parents),
    }) = conn.maybe(&Statement::built(observed_lineage_sql("?1")), [session])?
    else {
        return Ok(None);
    };
    let parse = |id: &str| SessionId::parse(id).map_err(crate::StoreError::stored_data);
    let child = parse(&stopped_at)?;
    let issue = match problem.as_deref() {
        Some("cycle") => Some(LineageIssue::Cycle { session: child }),
        Some("conflict") => Some(LineageIssue::ConflictingParents {
            child,
            parents: parents.iter().map(|p| parse(p)).collect::<Result<_>>()?,
        }),
        Some("missing") => Some(LineageIssue::MissingParent {
            child,
            parent: parse(&parents[0])?,
        }),
        _ => None,
    };
    Ok(Some(SessionLineage {
        root: root.as_deref().map(parse).transpose()?,
        depth,
        root_pending,
        issue,
    }))
}

impl crate::read::Reader<'_> {
    /// The recorded ancestors of a session, including all branches of an ambiguous ancestry.
    pub fn session_ancestors(&self, session: &SessionId) -> Result<Vec<SessionId>> {
        let query = format!(
            "WITH RECURSIVE ancestors(id) AS (
                 SELECT ?1 UNION
                 SELECT link.parent_id FROM ancestors
                 JOIN session_link link ON link.child_id = ancestors.id
                 WHERE link.kind IN ({STRUCTURAL_KINDS})
             )
             SELECT id FROM ancestors WHERE id != ?1 ORDER BY id"
        );
        let conn = self.conn()?;
        let ids: Vec<String> = conn.values(&query, [session.to_string()])?;
        ids.into_iter()
            .map(|id| {
                SessionId::parse(&id)
                    .map_err(|error| crate::StoreError::stored_data(error.to_string()))
            })
            .collect()
    }

    /// The logical root of `session`: the stored or currently walked root
    /// the query language merges it into, or the session itself while its
    /// ancestry is unresolved.
    pub fn logical_root(&self, session: &SessionId) -> Result<SessionId> {
        let conn = self.conn()?;
        let root: Option<String> = conn.value(
            &format!(
                "SELECT {} FROM session s WHERE s.id=?1",
                logical_root_id("s")
            ),
            [session.to_string()],
        )?;
        root.map_or_else(
            || Ok(session.clone()),
            |id| SessionId::parse(&id).map_err(crate::StoreError::stored_data),
        )
    }

    /// The sessions of `session`'s logical session: its root and every
    /// session whose stored root that is, the same membership listings,
    /// counts, measures and logical activity use; `session` itself always.
    pub fn logical_sessions(&self, session: &SessionId) -> Result<Vec<SessionId>> {
        self.logical_session_ids(session, false)
    }

    /// Recorded members only. An absent recipient or missing root must not
    /// be resolved as a reference (possibly a prefix of an unrelated ID).
    pub fn recorded_logical_sessions(&self, session: &SessionId) -> Result<Vec<SessionId>> {
        self.logical_session_ids(session, true)
    }

    fn logical_session_ids(
        &self,
        session: &SessionId,
        recorded_only: bool,
    ) -> Result<Vec<SessionId>> {
        let root = self.logical_root(session)?;
        let direct = if recorded_only {
            "SELECT id FROM session WHERE id IN (?1, ?2)"
        } else {
            "SELECT ?1 UNION SELECT ?2"
        };
        let ids: Vec<String> = self.conn()?.values(
            &format!(
                "{direct} UNION
             SELECT s.id FROM session_lineage v JOIN session s ON s.pk=v.session_pk
             WHERE v.root=?1 ORDER BY 1"
            ),
            [root.to_string(), session.to_string()],
        )?;
        ids.into_iter()
            .map(|id| SessionId::parse(&id).map_err(crate::StoreError::stored_data))
            .collect()
    }

    /// The newest recorded continuation, following only resume and continuation links.
    pub fn latest_continuation(&self, id: &SessionId) -> Result<Option<SessionId>> {
        let id = id.to_string();
        let conn = self.conn()?;
        let successor: Option<String> = conn.value(
            "WITH RECURSIVE continued(id) AS (
               SELECT ?1
               UNION
               SELECT link.child_id FROM continued
               JOIN session_link link ON link.parent_id = continued.id
               WHERE link.kind IN ('continuation', 'resume')
             )
             SELECT session.id FROM continued JOIN session USING(id)
             WHERE session.id != ?1 AND session.has_transcript
             ORDER BY session.started_at DESC NULLS LAST,
                      session.last_active_at DESC NULLS LAST, session.id DESC LIMIT 1",
            [&id],
        )?;
        successor
            .map(|row| {
                SessionId::parse(&row)
                    .map_err(|error| crate::StoreError::stored_data(error.to_string()))
            })
            .transpose()
    }

    /// Links cursors bind the relationship graph, independently of body appends.
    pub fn lineage_version(&self) -> Result<polylogue_model::BlobHash> {
        let revision: String = self
            .conn()?
            .value(
                "SELECT coalesce((SELECT value FROM meta WHERE key='relationship_revision'),'0')",
                [],
            )?
            .unwrap_or_default();
        Ok(polylogue_model::BlobHash::of(
            format!("relationships:{revision}").as_bytes(),
        ))
    }

    /// Links from `id` to its children, ordered by their coordinates.
    pub fn child_links(&self, id: &SessionId) -> Result<Vec<SessionLink>> {
        let conn = self.conn()?;
        links_where(conn, End::Parent, &id.to_string())
    }

    /// Whether pricing this session's subagents would visit a spawn tree.
    pub fn has_spawns(&self, id: &SessionId) -> Result<bool> {
        use crate::ConnExt as _;
        self.conn()?.exists(
            "SELECT EXISTS(SELECT 1 FROM spawn_card WHERE parent_id=?1)",
            [id.to_string()],
        )
    }

    /// Include missing-call issues and every spawn inside the window,
    /// even if its call is hidden by the view.
    pub fn reading_links(
        &self,
        id: &SessionId,
        range: std::ops::Range<usize>,
        spawns: bool,
    ) -> Result<Vec<ReadingLink>> {
        self.conn()?.all(
            &ReadingLink::WINDOW,
            rusqlite::params![id.to_string(), range.start, range.end, spawns],
        )
    }

    /// Links from `id`'s parents to it, ordered by their coordinates.
    pub fn parent_links(&self, id: &SessionId) -> Result<Vec<SessionLink>> {
        let conn = self.conn()?;
        links_where(conn, End::Child, &id.to_string())
    }

    /// Current structural root and depth in this pinned read. Missing sessions
    /// return None; unresolved ancestry is an explicit typed issue.
    pub fn lineage_root(&self, session: &SessionId) -> Result<Option<SessionLineage>> {
        let Some(pk) = self.session_pk(session)? else {
            return Ok(None);
        };
        match self.conn()?.maybe(&StoredLineage::CURRENT, [pk])? {
            Some(stored) => Ok(Some(SessionLineage {
                root: stored.root,
                depth: stored.depth,
                root_pending: stored.root_pending,
                issue: stored.issue.map(|Json(issue)| issue),
            })),
            None => compute_lineage(self.conn()?, pk),
        }
    }
    /// Graph entry points for inspecting a session family. A known root is
    /// the only entry of a tree. Otherwise keep every known parent and
    /// a session from each cycle; these are display positions, never asserted roots.
    pub fn lineage_starting_sessions(&self, seed: &SessionId) -> Result<Vec<SessionId>> {
        if let Some(root) = self.lineage_root(seed)?.and_then(|lineage| lineage.root) {
            return Ok(vec![root]);
        }
        let mut states = std::collections::HashMap::new();
        let mut starts = Vec::new();
        let mut entered = std::collections::HashSet::new();
        let mut stack = vec![(seed.clone(), false)];
        while let Some((session, leaving)) = stack.pop() {
            self.check()?;
            if leaving {
                states.insert(session, 2);
                continue;
            }
            match states.get(&session) {
                Some(1) => {
                    if entered.insert(session.clone()) {
                        starts.push(session);
                    }
                    continue;
                }
                Some(_) => continue,
                None => {}
            }
            states.insert(session.clone(), 1);
            let mut unique = std::collections::HashSet::new();
            let parents = self
                .parent_links(&session)?
                .into_iter()
                .filter(|link| !link.is_reference())
                .map(|link| SessionId::parse(&link.parent).map_err(crate::StoreError::stored_data))
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .filter(|id| unique.insert(id.clone()))
                .collect::<Vec<_>>();
            if parents.is_empty() && entered.insert(session.clone()) {
                starts.push(session.clone());
            }
            stack.push((session, true));
            stack.extend(parents.into_iter().rev().map(|parent| (parent, false)));
        }
        Ok(starts)
    }
}

/// The rows this module declares statements for, for the every-statement test.
#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<LinkRow>();
    check.row::<ReadingLink>();
    check.row::<StoredLineage>();
}

#[cfg(test)]
mod tests;
