//! Message selection in one pinned read, with incomplete parents kept explicit.
use super::*;
mod copies;
mod navigation;
use polylogue_model::PrefixSource;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::ControlFlow;

pub use polylogue_model::read::{ParentIssue, Parents};

struct Key {
    session_pk: SessionPk,
    session: SessionId,
    message_pk: MessagePk,
    id: String,
}

row! {
    /// One of a session's own messages at its place in the reading order.
    pub(super) struct OwnKey {
        pub(super) pk: MessagePk,
        pub(super) id: String,
    }
    statements {
        const OF_SESSION = "SELECT pk, id FROM message WHERE session_pk=?1
            AND duplicate_of IS NULL ORDER BY session_order,id";
    }
}

row! {
    /// A message's session and its place there.
    struct MessagePlace {
        session_pk: SessionPk,
        session_order: Vec<u8>,
    }
    statements {
        const OF_MESSAGE = "SELECT session_pk, session_order FROM message WHERE id=?1 AND duplicate_of IS NULL";
    }
}

struct CopiedKey {
    source: PrefixSource,
    position: [u64; 2],
    key: Key,
}

struct Frame {
    pk: SessionPk,
    session: SessionId,
    through: Option<(SessionPk, SessionId, String)>,
    copied: Vec<CopiedKey>,
    issues: Vec<ParentIssue>,
    unstored_copy: bool,
}

/// A message's place in a selection, and its key when the caller knows it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MessagePosition {
    pub message: usize,
    pub key: Option<MessagePk>,
}

pub(super) struct Visibility {
    pub(super) kinds: String,
    pub(super) prompts: bool,
}

/// Block kinds as the comma-separated SQL list of an `IN (...)` test.
fn block_kind_list(kinds: &[polylogue_model::BlockKind]) -> String {
    kinds
        .iter()
        .map(|kind| format!("'{}'", kind.as_str()))
        .collect::<Vec<_>>()
        .join(",")
}

/// A message selection belongs to the reader that made it. Bodies are read
/// lazily; the parents' history keeps keys for ordering, branch points and deduplication.
pub struct MessageSelection<'r, 'a> {
    reader: &'r Reader<'a>,
    own: Option<(SessionPk, SessionId)>,
    with_parents: Option<Vec<Key>>,
    parents: Parents,
    copied_path: CopiedPath,
    /// Whether tool results carry their structured data; a read of chosen
    /// blocks leaves it unread ([`Self::for_blocks`]).
    structured: bool,
    visibility: Option<Visibility>,
}

impl<'a> Reader<'a> {
    /// A range needs known lineage gaps without locating the inherited
    /// transcript lines or reading any of their bodies.
    pub fn parent_status(&self, id: &SessionId) -> Result<(Parents, bool)> {
        let Some(pk) = self.session_pk(id)? else {
            return Ok((Parents { issues: Vec::new() }, false));
        };
        let conn = self.conn()?;
        if !has_parent_history(conn, pk)? {
            return Ok((Parents { issues: Vec::new() }, false));
        }
        let (_, issues, unstored) = parent_keys(conn, pk, id, KeyScope::Inherited)?;
        Ok((Parents { issues }, unstored))
    }

    /// The names several sessions claim, one of which is the session or is
    /// claimed by it. What is stated under such a name is a session of its
    /// own (the view `session_binding`).
    pub fn contested_parts(&self, id: &SessionId) -> Result<Vec<ParentIssue>> {
        let mut statement = self.conn()?.prepare_cached(
            "SELECT DISTINCT a.alias, a.session_id FROM session_alias a
             WHERE a.session_id <> a.alias AND a.alias IN (
               SELECT ?1 UNION SELECT own.alias FROM session_alias own WHERE own.session_id = ?1)
             ORDER BY a.alias, a.session_id",
        )?;
        let named = |id: String| {
            SessionId::parse(&id).map_err(|error| StoreError::stored(0, error.to_string()))
        };
        let mut claimed = BTreeMap::<String, Vec<SessionId>>::new();
        let mut rows = statement.query([id.to_string()])?;
        while let Some(row) = rows.next()? {
            claimed
                .entry(row.get(0)?)
                .or_default()
                .push(named(row.get(1)?)?);
        }
        claimed
            .into_iter()
            .filter(|(_, claimants)| claimants.len() > 1)
            .map(|(part, claimants)| {
                let part = named(part)?;
                Ok(ParentIssue::ContestedPart { part, claimants })
            })
            .collect()
    }

    /// Parent transcript ranges use the same copied members and order as message reads.
    pub fn parent_parts(
        &self,
        id: &SessionId,
    ) -> Result<(Vec<polylogue_model::read::CompositionPart>, Parents, bool)> {
        let Some(pk) = self.session_pk(id)? else {
            return Ok((Vec::new(), Parents { issues: Vec::new() }, false));
        };
        let (mut keys, issues, unstored) = parent_keys(self.conn()?, pk, id, KeyScope::Inherited)?;
        // The session's own message for a copied ID is read with its own rows.
        keys.retain(|key| key.session_pk != pk);
        let parents = Parents { issues };
        if keys.is_empty() {
            return Ok((Vec::new(), parents, unstored));
        }
        // Resolve only inherited headers by key. The parent walk supplies
        // their order, including a copied prefix whose order differs from
        // its source session. Transcript bodies remain unread here.
        let messages = key_list(&keys)?;
        let conn = self.conn()?;
        let mut statement = conn.prepare_cached(
            "SELECT picked.key,
                    CASE WHEN EXISTS(SELECT 1 FROM transcript_line previous
                          WHERE previous.session_pk = line.session_pk AND previous.position < line.position
                            AND previous.message_pk IS NOT NULL) THEN line.position ELSE 0 END,
                    COALESCE((SELECT following.position FROM transcript_line following
                              WHERE following.session_pk = line.session_pk AND following.position > line.position
                                AND following.message_pk IS NOT NULL ORDER BY following.position LIMIT 1),
                             (SELECT max(final.position) + 1 FROM transcript_line final
                              WHERE final.session_pk = line.session_pk))
               FROM json_each(?1) picked JOIN transcript_line line ON line.message_pk = picked.value
               ORDER BY picked.key",
        )?;
        let spans =
            statement.query_map([messages], |row| <(usize, usize, usize)>::try_from(row))?;
        let mut parts: Vec<polylogue_model::read::CompositionPart> = Vec::new();
        let path = CopiedPath::of(conn, pk, id)?;
        for span in spans {
            let (item, start, end) = span?;
            let key = &keys[item];
            let session = &key.session;
            let inherited_branch = path.mark(key).map(|mark| match mark {
                Some(true) => polylogue_model::read::BranchState::Active,
                Some(false) => polylogue_model::read::BranchState::Abandoned {
                    n: None,
                    total: None,
                },
                None => polylogue_model::read::BranchState::default(),
            });
            if let Some(last) = parts.last_mut()
                && &last.session == session
                && last.end == start
                && last.inherited_branch == inherited_branch
            {
                last.end = end;
            } else {
                parts.push(polylogue_model::read::CompositionPart {
                    session: session.clone(),
                    start,
                    end,
                    inherited: true,
                    inherited_branch,
                    joined_by: None,
                });
            }
        }
        Ok((parts, parents, unstored))
    }

    /// Where the messages are shown that `id`'s files state and its reading
    /// has neither as its own nor as an inherited prefix; most first. Several
    /// files can state one message without saying where they have it from,
    /// and it is shown in one session only. A file that does say so, since it
    /// is a copy of a cloud session, has them under a name of their own.
    pub fn shown_elsewhere(&self, id: &SessionId) -> Result<polylogue_model::read::ShownElsewhere> {
        let Some(pk) = self.session_pk(id)? else {
            return Ok(polylogue_model::read::ShownElsewhere::default());
        };
        let conn = self.conn()?;
        let inherited = if has_parent_history(conn, pk)? {
            key_list(&parent_keys(conn, pk, id, KeyScope::Inherited)?.0)?
        } else {
            "[]".into()
        };
        let mut statement = conn.prepare_cached(concat!(
            "WITH ",
            crate::session_sql::session_names!(),
            " SELECT s.id, count(*) FROM (
                 SELECT DISTINCT p.message_pk AS pk
                 FROM names n JOIN message_parse p ON p.session_id = n.stated_id
                 WHERE p.apart IS NOT NULL AND p.message_pk IS NOT NULL
                   AND p.message_pk NOT IN (SELECT value FROM json_each(?2))
                 UNION
                 SELECT p.message_pk FROM message_parse p
                 WHERE p.session_id = ?3 AND p.message_pk IS NOT NULL
                   AND p.message_pk NOT IN (SELECT value FROM json_each(?2))) stated
             JOIN message m ON m.pk = stated.pk JOIN session s ON s.pk = m.session_pk
             WHERE s.id <> ?1 GROUP BY s.pk ORDER BY count(*) DESC, s.id"
        ))?;
        let copied = polylogue_model::cloud::copied_part(&id.to_string());
        let rows = statement.query_map([id.to_string(), inherited, copied], |row| {
            Ok((row.get::<_, String>(0)?, row.get(1)?))
        })?;
        rows.map(|row| {
            let (session, messages) = row?;
            let session = SessionId::parse(&session).map_err(StoreError::stored_data)?;
            Ok((session, messages))
        })
        .collect::<Result<_>>()
        .map(polylogue_model::read::ShownElsewhere)
    }

    pub fn select_messages<'r>(
        &'r self,
        id: &SessionId,
        with_parents: bool,
    ) -> Result<MessageSelection<'r, 'a>> {
        let own = self.session_pk(id)?.map(|pk| (pk, id.clone()));
        let has_parents = if let Some((pk, _)) = own.as_ref().filter(|_| with_parents) {
            has_parent_history(self.conn()?, *pk)?
        } else {
            false
        };
        let (keys, issues, _) = match own.as_ref().filter(|_| has_parents) {
            Some((pk, _)) => parent_keys(self.conn()?, *pk, id, KeyScope::Complete)?,
            None => (Vec::new(), Vec::new(), false),
        };
        let copied_path = match own.as_ref().filter(|_| has_parents) {
            Some((pk, _)) => CopiedPath::of(self.conn()?, *pk, id)?,
            None => CopiedPath::default(),
        };
        self.check()?;
        Ok(MessageSelection {
            reader: self,
            own,
            with_parents: has_parents.then_some(keys),
            parents: Parents { issues },
            copied_path,
            structured: true,
            visibility: None,
        })
    }
}

#[derive(Default)]
struct CopiedPath {
    chatgpt: Option<SessionPk>,
    members: HashSet<String>,
    marked: bool,
}

impl CopiedPath {
    fn of(conn: &Connection, pk: SessionPk, session: &SessionId) -> Result<Self> {
        if session.origin().as_str() != "chatgpt" {
            return Ok(Self::default());
        }
        let members: Vec<String> = conn.values(
            "SELECT message_id FROM active_path_elsewhere WHERE session_pk=?1",
            [pk],
        )?;
        let marked = !members.is_empty() || conn.exists(
            "SELECT EXISTS(SELECT 1 FROM message WHERE session_pk=?1 AND on_active_path IS NOT NULL)",
            [pk],
        )?;
        Ok(Self {
            chatgpt: Some(pk),
            members: members.into_iter().collect(),
            marked,
        })
    }

    fn mark(&self, key: &Key) -> Option<Option<bool>> {
        (self.chatgpt.is_some_and(|pk| key.session_pk != pk))
            .then(|| self.marked.then(|| self.members.contains(&key.id)))
    }
}

fn has_parent_history(conn: &Connection, pk: SessionPk) -> Result<bool> {
    let test = crate::session_sql::may_inherit("s");
    conn.exists(&format!("SELECT {test} FROM session s WHERE s.pk=?1"), [pk])
}

fn parent_frame(
    conn: &Connection,
    pk: SessionPk,
    session: SessionId,
    active: &HashSet<SessionPk>,
) -> Result<Frame> {
    let mut frame = Frame {
        pk,
        session,
        through: None,
        copied: Vec::new(),
        issues: Vec::new(),
        unstored_copy: false,
    };
    let child = &frame.session;
    let mut prefixes = BTreeMap::<SessionId, bool>::new();
    let copies = copies::Copies::of(conn, child)?;
    let listed = copies.listed();
    let mut points = BTreeMap::<SessionId, String>::new();
    let mut conflict = false;
    for (name, point, copies) in crate::lineage::inherited_prefixes(conn, &child.to_string())? {
        let Ok(parent) = SessionId::parse(&name) else {
            frame.issues.push(ParentIssue::InvalidParent {
                child: child.clone(),
                parent: name,
            });
            continue;
        };
        *prefixes.entry(parent.clone()).or_default() |= copies;
        let Some(point) = point else { continue };
        // A listed copy names each member of one prefix. Its points do
        // not compete to cut the parent. Distinct parents still conflict.
        if let Some(previous) = points.get(&parent)
            && (listed.contains(&parent) || previous == &point)
        {
            continue;
        }
        if let Some((first, first_branch_point)) = points.first_key_value() {
            conflict = true;
            frame.issues.push(ParentIssue::ConflictingParents {
                child: child.clone(),
                first: first.clone(),
                first_branch_point: first_branch_point.clone(),
                second: parent.clone(),
                second_branch_point: point.clone(),
            });
        }
        points.entry(parent).or_insert(point);
    }
    let mut members = HashSet::new();
    for (parent, copied) in prefixes {
        // A list (including a declared empty list) chooses members. Without
        // one a located link cuts composed order, ahead of chain inference.
        let point = points.get(&parent).filter(|_| !listed.contains(&parent));
        if point.is_some() && conflict {
            continue;
        }
        if point.is_none() && !copied {
            frame.issues.push(ParentIssue::MissingBranchPoint {
                child: child.clone(),
                parent,
                branch_point: None,
            });
            continue;
        }
        let parent_pk: Option<SessionPk> = conn.value(
            "SELECT pk FROM session WHERE id=?1 AND has_transcript=1",
            [parent.to_string()],
        )?;
        let Some(parent_pk) = parent_pk else {
            if point.is_some() {
                frame.issues.push(ParentIssue::MissingParent {
                    child: child.clone(),
                    parent,
                });
            } else {
                frame.unstored_copy = true;
                members.insert(parent);
            }
            continue;
        };
        if active.contains(&parent_pk) {
            frame.issues.push(ParentIssue::Cycle { session: parent });
            continue;
        }
        if let Some(point) = point {
            frame.through = Some((parent_pk, parent, point.clone()));
        } else {
            members.insert(parent);
        }
    }
    copies.select(&mut frame, &members);
    Ok(frame)
}

fn key_list(keys: &[Key]) -> Result<String> {
    Ok(serde_json::to_string(
        &keys.iter().map(|key| key.message_pk.0).collect::<Vec<_>>(),
    )?)
}

/// One bound SQL value for the complete transcript, independent of the
/// number of keys. Usage and SQL fields need neither bodies nor branch marks.
pub(crate) fn composed_keys(conn: &Connection, pk: SessionPk, id: &SessionId) -> Result<String> {
    let (keys, issues, _) = parent_keys(conn, pk, id, KeyScope::Complete)?;
    require_complete(&issues)?;
    key_list(&keys)
}

fn require_complete(issues: &[ParentIssue]) -> Result<()> {
    match issues.first() {
        Some(issue) => Err(StoreError::IncompleteParents(Box::new(issue.clone()))),
        None => Ok(()),
    }
}

enum KeyScope {
    Complete,
    Inherited,
}

fn parent_keys(
    conn: &Connection,
    pk: SessionPk,
    id: &SessionId,
    scope: KeyScope,
) -> Result<(Vec<Key>, Vec<ParentIssue>, bool)> {
    let mut active = HashSet::from([pk]);
    let mut frames = Vec::new();
    let mut frame = parent_frame(conn, pk, id.clone(), &active)?;
    // At most one undisputed cut per child. Direct copies add no recursion.
    while let Some((parent_pk, parent, point)) = frame.through.take() {
        crate::cancellation::check_current()?;
        active.insert(parent_pk);
        frames.push((frame, point));
        frame = parent_frame(conn, parent_pk, parent, &active)?;
    }

    // Reuse one composed prefix as cuts are applied on the way back down.
    let mut keys = Vec::new();
    loop {
        crate::cancellation::check_current()?;
        let (copied, issue) = copied_order(&frame.session, frame.copied)?;
        frame.issues.extend(issue);
        // A through-prefix can reach a row now owned here. Keep its own
        // slot, matching the unfiltered own tail appended to transcript parts.
        keys.retain(|key: &Key| key.session_pk != frame.pk);
        keys.extend(copied);
        if matches!(scope, KeyScope::Complete) || !frames.is_empty() {
            for own in own_keys(conn, frame.pk)? {
                keys.push(Key {
                    session_pk: frame.pk,
                    session: frame.session.clone(),
                    message_pk: own.pk,
                    id: own.id,
                });
            }
        }
        let Some((mut child, branch_point)) = frames.pop() else {
            let mut seen = HashSet::new();
            keys.retain(|key| seen.insert(key.message_pk));
            return Ok((keys, frame.issues, frame.unstored_copy));
        };
        match keys.iter().position(|key| key.id == branch_point) {
            Some(at) => keys.truncate(at + 1),
            None => {
                keys.clear();
                frame.issues.push(ParentIssue::MissingBranchPoint {
                    child: child.session.clone(),
                    parent: frame.session,
                    branch_point: Some(branch_point),
                });
            }
        }
        child.issues.extend(frame.issues);
        child.unstored_copy |= frame.unstored_copy;
        frame = child;
    }
}

/// A session's own message keys and IDs in reading order.
fn own_keys(conn: &Connection, session: SessionPk) -> Result<Vec<OwnKey>> {
    conn.all(&OwnKey::OF_SESSION, [session])
}

/// Compare messages in the same target view used by reading. Own-session
/// coordinates are indexed; inherited items use that target lineage's metadata
/// order, including branch truncation and copied-prefix ambiguity. The fallback
/// costs O(messages in that lineage), and never loads message bodies.
pub(crate) fn compare_session_messages(
    conn: &Connection,
    target: &SessionId,
    left: &MessageId,
    right: &MessageId,
) -> Result<std::cmp::Ordering> {
    let target_pk: SessionPk = conn
        .scalar_optional(
            "SELECT pk FROM session WHERE id=?1 AND has_transcript=1",
            [target.to_string()],
        )?
        .ok_or_else(|| StoreError::NotFound(format!("session:{target}")))?;
    let coordinate = |id: &MessageId| -> Result<(String, SessionPk, Vec<u8>)> {
        let id = crate::chain_names::resolved_message(conn, id)?.to_string();
        let place = conn
            .maybe(&MessagePlace::OF_MESSAGE, [&id])?
            .ok_or_else(|| StoreError::NotFound(polylogue_model::message_reference(&id)))?;
        Ok((id, place.session_pk, place.session_order))
    };
    let left = coordinate(left)?;
    let right = coordinate(right)?;
    if left.1 == target_pk && right.1 == target_pk {
        return Ok((&left.2, &left.0).cmp(&(&right.2, &right.0)));
    }
    if !has_parent_history(conn, target_pk)? {
        return Err(polylogue_model::Reason::NotInSession {
            item: "the seen items".into(),
            session: format!("session:{target}"),
        }
        .into());
    }
    let (keys, issues, _) = parent_keys(conn, target_pk, target, KeyScope::Complete)?;
    let locate = |id: &str| -> Result<usize> {
        keys.iter().position(|key| key.id == id).ok_or_else(|| {
            issues.first().map_or_else(
                || {
                    StoreError::from(polylogue_model::Reason::NotInSession {
                        item: polylogue_model::message_reference(id),
                        session: format!("session:{target}"),
                    })
                },
                |issue| StoreError::IncompleteParents(Box::new(issue.clone())),
            )
        })
    };
    Ok(locate(&left.0)?.cmp(&locate(&right.0)?))
}

/// Each source contributes only its recorded ordering constraints. A unique
/// topological order composes copied families without choosing a source by ID.
fn copied_order(
    child: &SessionId,
    copies: Vec<CopiedKey>,
) -> Result<(Vec<Key>, Option<ParentIssue>)> {
    let mut parses = BTreeMap::<PrefixSource, Vec<([u64; 2], MessagePk)>>::new();
    let mut keys = BTreeMap::new();
    for copy in copies {
        parses
            .entry(copy.source)
            .or_default()
            .push((copy.position, copy.key.message_pk));
        keys.entry(copy.key.message_pk).or_insert(copy.key);
    }
    let mut edges = BTreeMap::<MessagePk, BTreeSet<MessagePk>>::new();
    let mut incoming: BTreeMap<MessagePk, usize> = keys.keys().map(|key| (*key, 0)).collect();
    let message = |key: MessagePk| -> Result<MessageId> {
        MessageId::parse(&keys[&key].id).map_err(|error| StoreError::stored(0, error.to_string()))
    };
    for positions in parses.values_mut() {
        positions.sort_unstable_by(|(a, left), (b, right)| {
            a.cmp(b).then_with(|| keys[left].id.cmp(&keys[right].id))
        });
        positions.dedup();
        for pair in positions.windows(2) {
            let (left, right) = (pair[0].1, pair[1].1);
            if left != right && pair[0].0 == pair[1].0 {
                return Ok((
                    Vec::new(),
                    Some(ParentIssue::UnknownOrder {
                        child: child.clone(),
                        first: message(left)?,
                        second: message(right)?,
                    }),
                ));
            }
            if left != right && edges.entry(left).or_default().insert(right) {
                *incoming
                    .get_mut(&right)
                    .expect("every source member has a key") += 1;
            }
        }
    }
    let mut ready: BTreeSet<_> = incoming
        .iter()
        .filter(|(_, count)| **count == 0)
        .map(|(key, _)| (&keys[key].id, *key))
        .collect();
    let mut order = Vec::new();
    while !incoming.is_empty() {
        let candidates: Vec<_> = ready.iter().map(|(_, key)| *key).take(2).collect();
        let issue = match candidates.as_slice() {
            [] => {
                let (left, right) = edges
                    .iter()
                    .filter_map(|(left, next)| {
                        incoming
                            .contains_key(left)
                            .then(|| {
                                next.iter()
                                    .filter(|right| incoming.contains_key(right))
                                    .min_by_key(|right| &keys[right].id)
                                    .map(|right| (*left, *right))
                            })
                            .flatten()
                    })
                    .min_by_key(|(left, _)| &keys[left].id)
                    .expect("a remaining cycle has an edge");
                Some(ParentIssue::ConflictingOrder {
                    child: child.clone(),
                    first: message(left)?,
                    second: message(right)?,
                })
            }
            [left, right] => Some(ParentIssue::UnknownOrder {
                child: child.clone(),
                first: message(*left)?,
                second: message(*right)?,
            }),
            _ => None,
        };
        if let Some(issue) = issue {
            return Ok((Vec::new(), Some(issue)));
        }
        let (_, key) = ready.pop_first().expect("one uniquely ordered member");
        incoming.remove(&key);
        order.push(key);
        for next in edges.get(&key).into_iter().flatten() {
            let count = incoming.get_mut(next).expect("unvisited source successor");
            *count -= 1;
            if *count == 0 {
                ready.insert((&keys[next].id, *next));
            }
        }
    }
    Ok((
        order
            .into_iter()
            .map(|key| keys.remove(&key).expect("each member emitted once"))
            .collect(),
        None,
    ))
}

/// Snapshot ordinals are physical export metadata. Only sourced visits
/// need them, once per contributing owner, before any view filtering.
fn export_orders(conn: &Connection, keys: &[Key]) -> Result<HashMap<MessagePk, i64>> {
    let mut statement = conn.prepare_cached(
        "WITH picked AS (SELECT value AS pk FROM json_each(?1)),
         ranks AS (SELECT pk, row_number() OVER (
                      PARTITION BY session_pk ORDER BY session_order,id)-1 AS ordinal
                   FROM message WHERE duplicate_of IS NULL AND session_pk IN (
                      SELECT m.session_pk FROM picked k JOIN message m ON m.pk=k.pk))
         SELECT pk, ordinal FROM ranks WHERE pk IN (SELECT pk FROM picked)",
    )?;
    Ok(statement
        .query_map([key_list(keys)?], |row| <(_, _)>::try_from(row))?
        .collect::<rusqlite::Result<_>>()?)
}

impl MessageSelection<'_, '_> {
    /// Keep hidden messages' metadata positions while leaving their bodies unread.
    pub fn for_blocks(mut self, kinds: &[polylogue_model::BlockKind], prompts: bool) -> Self {
        self.structured = false;
        self.visibility = Some(Visibility {
            kinds: block_kind_list(kinds),
            prompts,
        });
        self
    }

    pub fn parents(&self) -> &Parents {
        &self.parents
    }

    /// Require the complete requested parent history before using its metadata
    /// as a strict content or source binding. No record bodies are loaded.
    pub fn require_complete(&self) -> Result<()> {
        require_complete(&self.parents.issues)
    }

    /// Visit original source values with the selection's placement and
    /// active path. Use `visit` for composed message fields.
    pub fn visit_with_sources(
        &self,
        start: MessagePosition,
        mut visit: impl FnMut(Message, MessageParse) -> ControlFlow<()>,
    ) -> Result<Option<MessagePk>> {
        self.visit_from_rows(start, true, |message, parse| {
            visit(
                message,
                parse.expect("a sourced visit selects the record order"),
            )
        })
    }

    /// Skip source messages before hydrating their blocks. With the start
    /// message's key, a session's own messages before it are not read
    /// at all. Returns the key of the last message visited.
    pub fn visit(
        &self,
        start: MessagePosition,
        mut visit: impl FnMut(Message) -> ControlFlow<()>,
    ) -> Result<Option<MessagePk>> {
        self.visit_from_rows(start, false, |message, _| visit(message))
    }

    fn visit_from_rows(
        &self,
        start: MessagePosition,
        ordered: bool,
        mut visit: impl FnMut(Message, Option<MessageParse>) -> ControlFlow<()>,
    ) -> Result<Option<MessagePk>> {
        if let Some(keys) = &self.with_parents {
            let mut last = None;
            let remaining = &keys[start.message.min(keys.len())..];
            let orders = if ordered {
                Some(export_orders(self.reader.conn()?, remaining)?)
            } else {
                None
            };
            for key in remaining {
                let mut flow = ControlFlow::Continue(());
                let _flow = self.reader.visit_messages_where(
                    key.session_pk,
                    &key.session,
                    Some(key.message_pk),
                    MessageContent {
                        order: if let Some(orders) = &orders {
                            RecordOrder::Known(*orders.get(&key.message_pk).ok_or_else(|| {
                                StoreError::internal("selected message has no physical order")
                            })?)
                        } else {
                            RecordOrder::Skip
                        },
                        structured: self.structured,
                        visibility: self.visibility.as_ref(),
                    },
                    |pk| pk == key.message_pk,
                    &mut |pk, message, mut parse| {
                        last = Some(pk);
                        if let Some(parse) = &mut parse {
                            parse.inherited = self
                                .own
                                .as_ref()
                                .is_some_and(|(pk, _)| key.session_pk != *pk);
                            if let Some(mark) = self.copied_path.mark(key) {
                                parse.on_active_path = mark;
                            }
                        }
                        flow = visit(message, parse);
                        ControlFlow::Break(())
                    },
                )?;
                if flow.is_break() {
                    break;
                }
            }
            return Ok(last);
        }
        let mut remaining = start.message;
        let after_prefix = |_| {
            if remaining == 0 {
                true
            } else {
                remaining -= 1;
                false
            }
        };
        match start.key {
            Some(key) => self.visit_own(Some(key), ordered, |_| true, visit),
            None => self.visit_own(None, ordered, after_prefix, visit),
        }
    }

    /// Visits the own session's messages `keep` takes, in order, from message
    /// `from` when given; `keep` sees each key before its blocks are read.
    fn visit_own(
        &self,
        from: Option<MessagePk>,
        ordered: bool,
        keep: impl FnMut(MessagePk) -> bool,
        mut visit: impl FnMut(Message, Option<MessageParse>) -> ControlFlow<()>,
    ) -> Result<Option<MessagePk>> {
        let mut last = None;
        let mut visit = |pk, message, parse| {
            last = Some(pk);
            visit(message, parse)
        };
        if let Some((pk, id)) = &self.own {
            let _flow = self.reader.visit_messages_where(
                *pk,
                id,
                from,
                MessageContent {
                    order: if ordered {
                        RecordOrder::OwnSession
                    } else {
                        RecordOrder::Skip
                    },
                    structured: self.structured,
                    visibility: self.visibility.as_ref(),
                },
                keep,
                &mut visit,
            )?;
        }
        Ok(last)
    }
}

/// The rows this module declares statements for, for the every-statement test.
#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<OwnKey>();
    check.row::<MessagePlace>();
}

#[cfg(test)]
mod tests;
