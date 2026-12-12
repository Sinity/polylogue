//! Message selection in one pinned read, with incomplete parents kept explicit.
use super::*;
mod navigation;
use std::collections::VecDeque;
use std::ops::ControlFlow;

pub use polylogue_model::read::{ParentIssue, Parents};

struct Key {
    session_pk: SessionPk,
    session: SessionId,
    message_pk: MessagePk,
    id: String,
    order: i64,
    inherited: bool,
}

struct Prefix {
    parent: String,
    copies_prefix: bool,
    branch_point: Option<String>,
}

row! {
    /// One of a session's own messages at its place in the reading order.
    pub(super) struct OwnKey {
        pub(super) pk: MessagePk,
        pub(super) id: String,
        pub(super) record_order: i64,
    }
    statements {
        const OF_SESSION = concat!(
            super::order::record_ranks!(),
            "SELECT m.pk, m.id, c.record_order FROM record_ranks c JOIN message m ON m.pk=c.pk
            ORDER BY c.record_order"
        );
    }
}

row! {
    /// A parent's message that a session's file copied, at its place in the
    /// copying reading.
    struct CopiedMessage {
        pk: MessagePk,
        id: String,
        record_order: i64,
        input: String,
        chain: i64,
        position: u64,
        record_position: u64,
    }
    statements {
        const OF_COPY = concat!(
            super::order::record_ranks!(),
            "SELECT DISTINCT m.pk, m.id, c.record_order, ir.id AS input, s.chain, s.position, s.record_position
            FROM (SELECT own.pk, own.input_pk, own.source_chain AS chain, own.position, own.record_position
                  FROM message own WHERE own.session_pk = ?1
                  UNION ALL
                  SELECT beside.pk, o.input_pk, o.chain, o.position, o.record_position
                  FROM message beside JOIN message_other_parse o ON o.message_pk = beside.pk
                  WHERE beside.session_pk = ?1) s
            JOIN message m ON m.pk = s.pk
            JOIN record_ranks c ON c.pk=m.pk
            JOIN input_key ir ON ir.pk=s.input_pk
            WHERE m.duplicate_of IS NULL
              AND EXISTS(SELECT 1 FROM shared_prefix p WHERE p.input_pk=s.input_pk AND p.chain=s.chain AND p.child_id=?2 AND p.parent_id=?3 AND p.explicit_members=0)
              AND NOT EXISTS(SELECT 1 FROM shared_prefix p WHERE p.input_pk=s.input_pk AND p.chain=s.chain AND p.child_id=?2 AND p.parent_id=?3 AND p.explicit_members=1)
            ORDER BY m.session_order, m.id"
        );
    }
}

/// A listed copy (`p`) can reach the canonical row (`m`) when the
/// recorded parent owns it, states it, or itself has an exact copy from
/// its owner.
macro_rules! listed_copy_evidence {
    () => {
        "(m.session_pk=(SELECT pk FROM session WHERE id=p.parent_id)
          OR (m.stated_session=p.parent_id AND m.stated_id IS NULL)
          OR EXISTS(SELECT 1 FROM message_other_parse o
                    WHERE o.message_pk=m.pk AND o.message_id=p.message_id AND o.session_id=p.parent_id)
          OR EXISTS(SELECT 1 FROM shared_prefix_message prior JOIN session owner ON owner.pk=m.session_pk
                    WHERE prior.child_id=p.parent_id AND prior.parent_id=owner.id
                      AND prior.message_id=p.message_id))"
    };
}

row! {
    /// A parent's message that a copy lists by name, at its stated place in
    /// the copying reading.
    struct ListedMessage {
        pk: MessagePk,
        id: String,
        session_pk: SessionPk,
        session: SessionId,
        record_order: i64,
        source_input: String,
        source_chain: i64,
        source_version: String,
        position: String,
        record_position: String,
    }
    statements {
        const OF_COPY = concat!(
            "WITH members AS (
               SELECT DISTINCT p.message_id, m.pk, m.session_pk,
                      p.source_input, p.source_chain, p.source_version, p.position, p.record_position
               FROM shared_prefix_message p LEFT JOIN message m ON m.id=p.message_id
                 AND m.duplicate_of IS NULL AND ",
            listed_copy_evidence!(),
            " WHERE p.child_id=?1 AND p.parent_id=?2),
             ranks AS (SELECT pk, row_number() OVER (PARTITION BY session_pk ORDER BY session_order,id)-1 AS ordinal
                       FROM message WHERE session_pk IN (SELECT DISTINCT session_pk FROM members)
                         AND duplicate_of IS NULL)
             SELECT p.pk, p.message_id AS id, p.session_pk, s.id AS session, r.ordinal AS record_order,
                    p.source_input,p.source_chain,p.source_version,p.position,p.record_position
             FROM members p JOIN ranks r ON r.pk=p.pk JOIN session s ON s.pk=p.session_pk",
        );
        const STATED_ELSEWHERE = "WITH members AS (
            SELECT m.pk,m.id AS message_id,m.session_pk,m.input_pk,m.source_chain AS chain,m.position,m.record_position
            FROM message m WHERE m.stated_session=?1 AND m.stated_id IS NULL AND m.session_pk<>?2
              AND m.duplicate_of IS NULL
            UNION ALL
            SELECT m.pk,m.id,m.session_pk,o.input_pk,o.chain,o.position,o.record_position
            FROM message_other_parse o JOIN message m ON m.pk=o.message_pk
            WHERE o.session_id=?1 AND o.message_id=m.id AND m.session_pk<>?2 AND m.duplicate_of IS NULL),
          ranks AS (SELECT pk, row_number() OVER (PARTITION BY session_pk ORDER BY session_order,id)-1 AS ordinal
                    FROM message WHERE session_pk IN (SELECT DISTINCT session_pk FROM members)
                      AND duplicate_of IS NULL)
          SELECT m.pk,m.message_id AS id,m.session_pk,s.id AS session,r.ordinal AS record_order,
                 i.id AS source_input,m.chain AS source_chain,p.parser_version AS source_version,
                 CAST(m.position AS TEXT) AS position,CAST(m.record_position AS TEXT) AS record_position
          FROM members m JOIN ranks r ON r.pk=m.pk JOIN session s ON s.pk=m.session_pk
          JOIN input_key i ON i.pk=m.input_pk JOIN parse_state p ON p.input_pk=m.input_pk AND p.chain=m.chain
          WHERE NOT EXISTS(SELECT 1 FROM shared_prefix_message listed WHERE listed.child_id=?1
            AND listed.message_id=m.message_id AND listed.input_pk=m.input_pk AND listed.chain=m.chain)";
    }
}

const MISSING_LISTED_MESSAGES: &str = concat!(
    "SELECT DISTINCT p.message_id FROM shared_prefix_message p
     WHERE p.child_id=?1 AND p.parent_id=?2 AND NOT EXISTS(
       SELECT 1 FROM message m WHERE m.id=p.message_id AND m.duplicate_of IS NULL AND ",
    listed_copy_evidence!(),
    ") ORDER BY p.message_id",
);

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
    input: String,
    chain: i64,
    version: String,
    sequence: u64,
    position: u64,
    key: Key,
}

impl ListedMessage {
    fn into_copy(self) -> Result<CopiedKey> {
        let coordinate = |value: &str| -> Result<u64> {
            value.parse().map_err(|_| {
                StoreError::stored_data(format!(
                    "a listed copy's coordinate {value:?} is not a number"
                ))
            })
        };
        Ok(CopiedKey {
            input: self.source_input,
            chain: self.source_chain,
            version: self.source_version,
            sequence: coordinate(&self.position)?,
            position: coordinate(&self.record_position)?,
            key: Key {
                session_pk: self.session_pk,
                session: self.session,
                message_pk: self.pk,
                id: self.id,
                order: self.record_order,
                inherited: true,
            },
        })
    }
}

struct Frame {
    pk: SessionPk,
    session: SessionId,
    prefixes: VecDeque<Prefix>,
    keys: Vec<Key>,
    copied: Vec<CopiedKey>,
    issues: Vec<ParentIssue>,
    unstored_copy: bool,
    /// The fork whose parent view this frame is constructing.
    via: Option<(SessionId, Option<String>)>,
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
    /// Whether tool results carry their structured data; a text read leaves
    /// it unread ([`Self::for_text`]).
    structured: bool,
    visibility: Option<Visibility>,
}

impl<'a> Reader<'a> {
    /// Parent transcript ranges use the same copied members and order as message reads.
    pub fn parent_parts(
        &self,
        id: &SessionId,
    ) -> Result<(Vec<polylogue_model::read::CompositionPart>, Parents, bool)> {
        let (pk, keys, issues, unstored) = loop {
            let restarts = self.restarts();
            let Some(pk) = self.session_pk(id)? else {
                return Ok((Vec::new(), Parents { issues: Vec::new() }, false));
            };
            let mut sources = HashSet::new();
            let (keys, issues, unstored) =
                parent_keys(self.conn()?, pk, id, KeyScope::Inherited(&mut sources))?;
            for session in &sources {
                self.summarized(session)?;
            }
            if self.restarts() == restarts {
                break (pk, keys, issues, unstored);
            }
        };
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
    chatgpt: bool,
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
            chatgpt: true,
            members: members.into_iter().collect(),
            marked,
        })
    }

    fn mark(&self, key: &Key) -> Option<Option<bool>> {
        (self.chatgpt && key.inherited).then(|| self.marked.then(|| self.members.contains(&key.id)))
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
    via: Option<(SessionId, Option<String>)>,
) -> Result<Frame> {
    let mut prefixes: VecDeque<Prefix> =
        crate::lineage::inherited_prefixes(conn, &session.to_string())?
            .into_iter()
            .map(|(parent, branch_point, copies_prefix)| Prefix {
                parent,
                branch_point,
                copies_prefix,
            })
            .collect();
    let forks: std::collections::BTreeSet<_> = prefixes
        .iter()
        .filter_map(|link| {
            Some((
                SessionId::parse(&link.parent).ok()?,
                link.branch_point.as_ref()?.clone(),
            ))
        })
        .collect();
    let mut issues = Vec::new();
    if forks.len() > 1 {
        let mut recorded = forks.into_iter();
        let (first, first_branch_point) = recorded.next().expect("conflicting recorded forks");
        for (second, second_branch_point) in recorded {
            issues.push(ParentIssue::ConflictingParents {
                child: session.clone(),
                first: first.clone(),
                first_branch_point: first_branch_point.clone(),
                second,
                second_branch_point,
            });
        }
        // No branch is selected from incompatible recorded fork points.
        prefixes.retain(|prefix| {
            prefix.branch_point.is_none() || SessionId::parse(&prefix.parent).is_err()
        });
        // Conflicting provider branch points do not erase separately recorded
        // byte copies. Their listed members choose no provider branch_point.
        let copies: Vec<String> = conn.values(
            "SELECT DISTINCT parent_id FROM shared_prefix WHERE child_id=?1 AND explicit_members=1 ORDER BY parent_id",
            [session.to_string()],
        )?;
        for parent in copies {
            if !prefixes
                .iter()
                .any(|prefix| prefix.parent == parent && prefix.branch_point.is_none())
            {
                prefixes.push_back(Prefix {
                    parent,
                    copies_prefix: true,
                    branch_point: None,
                });
            }
        }
    }
    Ok(Frame {
        pk,
        session,
        prefixes,
        keys: Vec::new(),
        copied: Vec::new(),
        issues,
        unstored_copy: false,
        via,
    })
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

enum KeyScope<'a> {
    Complete,
    /// Track every source of the prefix, even when its previous summary
    /// hides the branch point and the walk retains none of its keys.
    Inherited(&'a mut HashSet<SessionId>),
}

fn parent_keys(
    conn: &Connection,
    pk: SessionPk,
    id: &SessionId,
    mut scope: KeyScope<'_>,
) -> Result<(Vec<Key>, Vec<ParentIssue>, bool)> {
    let mut frames = vec![parent_frame(conn, pk, id.clone(), None)?];
    let mut active = HashSet::from([pk]);
    // Short indexed lookups on a deep path can each finish before SQLite's
    // progress handler runs.
    loop {
        crate::cancellation::check_current()?;
        let frame = frames
            .last_mut()
            .expect("the root frame remains until return");
        if let Some(link) = frame.prefixes.pop_front() {
            let parent = match SessionId::parse(&link.parent) {
                Ok(parent) => parent,
                Err(_) => {
                    frame.issues.push(ParentIssue::InvalidParent {
                        child: frame.session.clone(),
                        parent: link.parent,
                    });
                    continue;
                }
            };
            let parent_pk: Option<SessionPk> = conn.value(
                "SELECT pk FROM session WHERE id=?1 AND has_transcript=1",
                [parent.to_string()],
            )?;
            let Some(parent_pk) = parent_pk else {
                // A copied prefix whose source is not stored leaves the
                // child's messages its own; it is no broken link.
                if link.copies_prefix {
                    frame.unstored_copy = true;
                } else if link.branch_point.is_none() {
                    frame.issues.push(ParentIssue::MissingBranchPoint {
                        child: frame.session.clone(),
                        parent,
                        branch_point: None,
                    });
                } else {
                    frame.issues.push(ParentIssue::MissingParent {
                        child: frame.session.clone(),
                        parent,
                    });
                }
                continue;
            };
            if active.contains(&parent_pk) {
                frame.issues.push(ParentIssue::Cycle { session: parent });
                continue;
            }
            if let KeyScope::Inherited(sources) = &mut scope {
                sources.insert(parent.clone());
            }
            let explicit: bool = conn.exists("SELECT EXISTS(SELECT 1 FROM shared_prefix WHERE parent_id=?1 AND child_id=?2 AND explicit_members=1)", params![parent.to_string(),frame.session.to_string()])?;
            if explicit || link.copies_prefix && link.branch_point.is_none() {
                let (child_text, parent_text) = (frame.session.to_string(), parent.to_string());
                let params = params![parent_pk, child_text, parent_text];
                let key = |message_pk, id, order| Key {
                    session_pk: parent_pk,
                    session: parent.clone(),
                    message_pk,
                    id,
                    order,
                    inherited: true,
                };
                for copied in conn.all(&CopiedMessage::OF_COPY, params)? {
                    frame.copied.push(CopiedKey {
                        input: copied.input,
                        chain: copied.chain,
                        version: String::new(),
                        sequence: copied.position,
                        position: copied.record_position,
                        key: key(copied.pk, copied.id, copied.record_order),
                    });
                }
                let missing: Vec<MessageId> =
                    conn.values(MISSING_LISTED_MESSAGES, params![child_text, parent_text])?;
                frame.issues.extend(missing.into_iter().map(|message| {
                    ParentIssue::MissingCopiedMessage {
                        child: frame.session.clone(),
                        parent: parent.clone(),
                        message,
                    }
                }));
                for listed in conn.all(&ListedMessage::OF_COPY, params![child_text, parent_text])? {
                    frame.copied.push(listed.into_copy()?);
                }
            } else if link.branch_point.is_none() {
                frame.issues.push(ParentIssue::MissingBranchPoint {
                    child: frame.session.clone(),
                    parent,
                    branch_point: None,
                });
            } else {
                let child = frame.session.clone();
                active.insert(parent_pk);
                frames.push(parent_frame(
                    conn,
                    parent_pk,
                    parent,
                    Some((child, link.branch_point)),
                )?);
            }
            continue;
        }
        let mut done = frames.pop().expect("the current frame exists");
        if done.session.origin().as_str() == "chatgpt" {
            for listed in conn.all(
                &ListedMessage::STATED_ELSEWHERE,
                params![done.session.to_string(), done.pk],
            )? {
                done.copied.push(listed.into_copy()?);
            }
        }
        if let KeyScope::Inherited(sources) = &mut scope {
            // A listed message may be stored under a different session.
            for item in &done.copied {
                if !sources.contains(&item.key.session) {
                    sources.insert(item.key.session.clone());
                }
            }
        }
        let (copied, issue) = copied_order(&done.session, std::mem::take(&mut done.copied))?;
        done.keys.extend(copied);
        done.issues.extend(issue);
        if matches!(scope, KeyScope::Complete) || done.via.is_some() {
            for own in own_keys(conn, done.pk)? {
                done.keys.push(Key {
                    session_pk: done.pk,
                    session: done.session.clone(),
                    message_pk: own.pk,
                    id: own.id,
                    order: own.record_order,
                    inherited: false,
                });
            }
        }
        active.remove(&done.pk);
        let Some(child_frame) = frames.last_mut() else {
            let mut seen = HashSet::new();
            done.keys.retain(|key| seen.insert(key.message_pk));
            return Ok((done.keys, done.issues, done.unstored_copy));
        };
        let (child, branch_point) = done.via.expect("only the root has no incoming fork");
        match done
            .keys
            .iter()
            .position(|key| Some(&key.id) == branch_point.as_ref())
        {
            Some(at) => done.keys.truncate(at + 1),
            None => {
                done.keys.clear();
                done.issues.push(ParentIssue::MissingBranchPoint {
                    child,
                    parent: done.session,
                    branch_point,
                });
            }
        }
        // Move the common single-parent prefix rather than copying it at
        // every ancestor of a long chain.
        if child_frame.keys.is_empty() {
            child_frame.keys = done.keys;
        } else {
            child_frame.keys.extend(done.keys);
        }
        child_frame.issues.extend(done.issues);
        child_frame.unstored_copy |= done.unstored_copy;
    }
}

/// A session's own message keys and IDs in reading order.
pub(super) fn own_keys(conn: &Connection, session: SessionPk) -> Result<Vec<OwnKey>> {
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
    let mut parses =
        std::collections::BTreeMap::<(String, i64, String), Vec<(u64, u64, MessagePk)>>::new();
    let mut keys = std::collections::BTreeMap::new();
    for copy in copies {
        parses
            .entry((copy.input, copy.chain, copy.version))
            .or_default()
            .push((copy.sequence, copy.position, copy.key.message_pk));
        keys.entry(copy.key.message_pk).or_insert(copy.key);
    }
    let mut edges =
        std::collections::BTreeMap::<MessagePk, std::collections::BTreeSet<MessagePk>>::new();
    let mut incoming: std::collections::BTreeMap<MessagePk, usize> =
        keys.keys().map(|key| (*key, 0)).collect();
    let message = |key: MessagePk| -> Result<MessageId> {
        MessageId::parse(&keys[&key].id).map_err(|error| StoreError::stored(0, error.to_string()))
    };
    for positions in parses.values_mut() {
        positions.sort_unstable_by_key(|(sequence, position, _)| (*sequence, *position));
        positions.dedup();
        for pair in positions.windows(2) {
            let (left, right) = (pair[0].2, pair[1].2);
            if left != right && (pair[0].0, pair[0].1) == (pair[1].0, pair[1].1) {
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
    let mut ready: std::collections::BTreeSet<_> = incoming
        .iter()
        .filter(|(_, count)| **count == 0)
        .map(|(key, _)| *key)
        .collect();
    let mut order = Vec::new();
    while !incoming.is_empty() {
        let candidates: Vec<_> = ready.iter().copied().take(2).collect();
        let issue = match candidates.as_slice() {
            [] => {
                let (left, right) = edges
                    .iter()
                    .find_map(|(left, next)| {
                        incoming
                            .contains_key(left)
                            .then(|| {
                                next.iter()
                                    .find(|right| incoming.contains_key(right))
                                    .map(|right| (*left, *right))
                            })
                            .flatten()
                    })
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
        let key = ready.pop_first().expect("one uniquely ordered member");
        incoming.remove(&key);
        order.push(key);
        for next in edges.get(&key).into_iter().flatten() {
            let count = incoming.get_mut(next).expect("unvisited source successor");
            *count -= 1;
            if *count == 0 {
                ready.insert(*next);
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

impl MessageSelection<'_, '_> {
    /// The same selection read for a text view, which never shows a tool
    /// result's structured data: it is left unread, so a large value costs
    /// nothing to page past.
    pub fn for_text(mut self) -> Self {
        self.structured = false;
        self.visibility = None;
        self
    }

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
            for key in keys.iter().skip(start.message) {
                let mut flow = ControlFlow::Continue(());
                let _ = self.reader.visit_messages_where(
                    key.session_pk,
                    &key.session,
                    Some(key.message_pk),
                    MessageContent {
                        order: if ordered {
                            RecordOrder::Known(key.order)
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
            let _ = self.reader.visit_messages_where(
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

    /// The sessions of the selection in order, each with the messages it
    /// contributes when that is not all of its own.
    fn sessions(&self) -> Vec<(SessionPk, Option<Vec<MessagePk>>)> {
        match (&self.with_parents, &self.own) {
            (Some(keys), _) => {
                let mut sessions: Vec<(SessionPk, Option<Vec<MessagePk>>)> = Vec::new();
                for key in keys {
                    match sessions.last_mut() {
                        Some((pk, Some(members))) if *pk == key.session_pk => {
                            members.push(key.message_pk);
                        }
                        _ => sessions.push((key.session_pk, Some(vec![key.message_pk]))),
                    }
                }
                sessions
            }
            (None, Some((pk, _))) => vec![(*pk, None)],
            (None, None) => Vec::new(),
        }
    }

    pub(super) fn keys(&self) -> Result<Vec<MessagePk>> {
        match &self.with_parents {
            Some(keys) => Ok(keys.iter().map(|key| key.message_pk).collect()),
            None => match &self.own {
                Some((pk, _)) => Ok(self
                    .reader
                    .own_keys(*pk)?
                    .into_iter()
                    .map(|own| own.pk)
                    .collect()),
                None => Ok(Vec::new()),
            },
        }
    }
}

/// The rows this module declares statements for, for the every-statement test.
#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<OwnKey>();
    check.row::<CopiedMessage>();
    check.row::<ListedMessage>();
    check.row::<MessagePlace>();
}

#[cfg(test)]
mod tests;
