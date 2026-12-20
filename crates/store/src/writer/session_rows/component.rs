//! Composition of marked sessions apart from the writer
//! (docs/architecture.md, composition). [`ComposeInput`] finds the
//! component of a marked session: every session whose statements its rows
//! can read or move, through aliases, shared message IDs, copied prefixes,
//! the messages its events follow and the rows it shows now.
//! Finding the component also reads the rows shown now, whose removal or
//! move it must cover. [`compose_component`] composes the component whole
//! from the statements present on a connection that may be a read
//! snapshot: it reads only statements, their content and the parse facts,
//! never a composed row, and writes only private scratch pages. [`apply`] writes the difference between the
//! [`RowSet`] and the stored rows in the writer's transaction, unless a
//! mark of the component moved since the snapshot.
//!
//! The rules are the writer's own: statement selection, conversations,
//! field groups, call pairing, event selection and placement, relations and
//! session settling are the same functions the writer's composition calls.
use super::events::{self, displayed_alias};
use super::links::RelationKey;
use super::messages::{ConversationRow, membership, set_membership};
use super::*;
use crate::content::ContentPiece;
use std::collections::{HashMap, HashSet};

/// A mark's place in its session's pending composition: the first
/// commit it waits since, and the last commit that marked it. A mark that
/// is the same at the apply as at the snapshot has had no statement of its
/// session change in between.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::writer) struct Mark {
    from_counter: i64,
    marked_at: i64,
}

/// The sessions of one component, read on a connection whose statements
/// composition reads, with the marks among them.
pub(in crate::writer) struct ComposeInput<'c> {
    conn: &'c Connection,
    /// Every session ID of the component, as stated and as shown.
    names: BTreeSet<String>,
    marks: BTreeMap<String, Mark>,
}

/// The marks among `names` now.
fn marks_among(conn: &Connection, names: &BTreeSet<String>) -> Result<BTreeMap<String, Mark>> {
    let mut marks = BTreeMap::new();
    let mut query = conn
        .prepare_cached("SELECT from_counter,marked_at FROM compose_pending WHERE session_id=?1")?;
    for name in names {
        if let Some(mark) = query
            .query_row([name], |r| {
                Ok(Mark {
                    from_counter: r.get(0)?,
                    marked_at: r.get(1)?,
                })
            })
            .optional()?
        {
            marks.insert(name.clone(), mark);
        }
    }
    Ok(marks)
}

impl Mark {
    /// The last commit that marked it.
    pub(in crate::writer) fn marked_at(&self) -> i64 {
        self.marked_at
    }
}

impl<'c> ComposeInput<'c> {
    /// The components of every marked session, disjoint.
    #[cfg(test)]
    pub(in crate::writer) fn marked(conn: &'c Connection) -> Result<Vec<Self>> {
        marked_components(conn)?
            .into_iter()
            .map(|names| Self::of_names(conn, names))
            .collect()
    }

    /// The component `names`, as [`marked_components`] found it, with its
    /// marks read on `conn`: a worker composes it on its own snapshot.
    pub(in crate::writer) fn of_names(
        conn: &'c Connection,
        names: BTreeSet<String>,
    ) -> Result<Self> {
        Ok(Self {
            conn,
            marks: marks_among(conn, &names)?,
            names,
        })
    }

    /// The component of the sessions `seeds`, as stated or shown.
    #[cfg(test)]
    pub(in crate::writer) fn of(
        conn: &'c Connection,
        seeds: impl IntoIterator<Item = String>,
    ) -> Result<Self> {
        let names = closure(conn, &mut Identities::new(conn), seeds)?;
        Self::of_names(conn, names)
    }

    /// Every session ID of the component.
    pub(in crate::writer) fn names(&self) -> &BTreeSet<String> {
        &self.names
    }

    /// The marks among the component's sessions at its snapshot.
    pub(in crate::writer) fn marks(&self) -> &BTreeMap<String, Mark> {
        &self.marks
    }

    /// Whether a session of the component is marked.
    #[cfg(test)]
    pub(in crate::writer) fn is_marked(&self) -> bool {
        !self.marks.is_empty()
    }
}

/// The session IDs of each component with a marked session, disjoint.
/// A closure can reach an earlier component that did not reach it (an
/// event follows a message of another session); they are one component.
pub(in crate::writer) fn marked_components(conn: &Connection) -> Result<Vec<BTreeSet<String>>> {
    let _finding: crate::activity::ActivityGuard =
        crate::activity::doing("finding connected sessions");
    let marked: Vec<String> = conn
        .prepare_cached("SELECT session_id FROM compose_pending ORDER BY session_id")?
        .query_map([], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    let mut ids = Identities::new(conn);
    // Each name's component, and each component's representative after
    // merges (a union-find over component indexes).
    let mut owner = HashMap::<String, usize>::new();
    let mut parent: Vec<usize> = Vec::new();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for seed in marked {
        if owner.contains_key(&seed) {
            continue;
        }
        let names = closure(conn, &mut ids, [seed])?;
        let index = parent.len();
        parent.push(index);
        for name in names {
            if let Some(&earlier) = owner.get(&name) {
                let earlier = find(&mut parent, earlier);
                parent[earlier] = index;
            } else {
                owner.insert(name, index);
            }
        }
    }
    let mut components = BTreeMap::<usize, BTreeSet<String>>::new();
    for (name, index) in owner {
        let root = find(&mut parent, index);
        components.entry(root).or_default().insert(name);
    }
    Ok(components.into_values().collect())
}

/// Every session ID the composition of `seeds` reads or writes rows of.
pub(super) fn closure(
    conn: &Connection,
    ids: &mut Identities<'_>,
    seeds: impl IntoIterator<Item = String>,
) -> Result<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    let mut queue: Vec<String> = seeds.into_iter().collect();
    let mut messages = HashSet::new();
    let mut events = HashSet::new();
    let mut chains = HashSet::new();
    while let Some(name) = queue.pop() {
        if names.contains(&name) {
            continue;
        }
        names.insert(name.clone());
        let shown = ids.session(&name)?;
        queue.push(shown.clone());
        queue.extend(ids.stated(&shown)?);
        // A copied prefix relates its ends whichever of them states its
        // messages.
        for ends in conn
            .prepare_cached(
                "SELECT child_id,parent_id FROM shared_prefix WHERE child_id=?1
                 UNION SELECT child_id,parent_id FROM shared_prefix WHERE parent_id=?1",
            )?
            .query_map([&name], |r| <(String, String)>::try_from(r))?
        {
            let (child, parent) = ends?;
            queue.push(child);
            queue.push(parent);
        }
        let stated: Vec<(String, i64, i64)> = conn
            .prepare_cached(
                "SELECT DISTINCT message_id,input_pk,chain FROM message_parse WHERE session_id=?1",
            )?
            .query_map([&name], |r| <(String, i64, i64)>::try_from(r))?
            .collect::<rusqlite::Result<_>>()?;
        for (id, input, chain) in stated {
            // A copied prefix of the chain makes a conversation of its child.
            if chains.insert((input, chain)) {
                for ends in conn
                    .prepare_cached(
                        "SELECT child_id,parent_id FROM shared_prefix WHERE input_pk=?1 AND chain=?2",
                    )?
                    .query_map(params![input, chain], |r| <(String, String)>::try_from(r))?
                {
                    let (child, parent) = ends?;
                    queue.push(child);
                    queue.push(parent);
                }
            }
            let shown_id = ids.named_in(&shown, &id)?;
            for message in [shown_id, id] {
                if messages.insert(message.clone()) {
                    message_sessions(conn, ids, &message, &mut queue)?;
                }
            }
        }
        let stated_events: Vec<(String, Option<String>, Option<String>)> = conn
            .prepare_cached(
                "SELECT event_id,shown_as,after_message_id FROM event_parse WHERE session_id=?1",
            )?
            .query_map([&name], |r| {
                <(String, Option<String>, Option<String>)>::try_from(r)
            })?
            .collect::<rusqlite::Result<_>>()?;
        for (id, alias, after) in stated_events {
            for event in [Some(id), alias].into_iter().flatten() {
                if events.insert(event.clone()) {
                    event_sessions(conn, &event, &mut queue)?;
                }
            }
            if let Some(after) = after {
                for message in [ids.named_in(&shown, &after)?, after] {
                    if messages.insert(message.clone()) {
                        message_sessions(conn, ids, &message, &mut queue)?;
                    }
                }
            }
        }
        // The rows shown now, which the composition moves or removes.
        if let Some(pk) = session_pk(conn, &name)? {
            let shown_rows: Vec<(String, Option<String>)> = conn
                .prepare_cached("SELECT id,copy_of FROM message WHERE session_pk=?1")?
                .query_map([pk], |r| <(String, Option<String>)>::try_from(r))?
                .collect::<rusqlite::Result<_>>()?;
            // A conversation's own copy is composed with the ID it copies.
            for message in shown_rows
                .into_iter()
                .flat_map(|(id, origin)| std::iter::once(id).chain(origin))
            {
                if messages.insert(message.clone()) {
                    message_sessions(conn, ids, &message, &mut queue)?;
                }
            }
            let shown_events: Vec<String> = conn
                .prepare_cached("SELECT id FROM event WHERE session_pk=?1")?
                .query_map([pk], |r| r.get(0))?
                .collect::<rusqlite::Result<_>>()?;
            for event in shown_events {
                if events.insert(event.clone()) {
                    event_sessions(conn, &event, &mut queue)?;
                }
            }
        }
    }
    Ok(names)
}

/// Queues the sessions that state message `id` under any of its names, the
/// session that shows it or a copy of it, the sessions of the events that
/// follow it, and the ends of the prefixes that list it.
fn message_sessions(
    conn: &Connection,
    ids: &mut Identities<'_>,
    id: &str,
    queue: &mut Vec<String>,
) -> Result<()> {
    for stated in ids.stated_messages(id)? {
        for session in conn
            .prepare_cached(
                "SELECT DISTINCT session_id FROM message_parse
                 WHERE pl_id_key(message_id)=pl_id_key(?1) AND message_id=?1",
            )?
            .query_map([&stated], |r| r.get::<_, String>(0))?
        {
            queue.push(session?);
        }
    }
    for session in conn
        .prepare_cached(
            "SELECT s.id FROM message m JOIN session s ON s.pk=m.session_pk WHERE m.id=?1
             UNION SELECT s.id FROM message m INDEXED BY message_copy
               JOIN session s ON s.pk=m.session_pk WHERE m.copy_of=?1",
        )?
        .query_map([id], |r| r.get::<_, String>(0))?
    {
        queue.push(session?);
    }
    // The events that follow it are placed by it.
    for session in conn
        .prepare_cached(
            "SELECT DISTINCT session_id FROM event_parse
             WHERE after_message_id=?1 AND session_id IS NOT NULL",
        )?
        .query_map([id], |r| r.get::<_, String>(0))?
    {
        queue.push(session?);
    }
    for ends in conn
        .prepare_cached(
            "SELECT r.child_id,r.parent_id FROM shared_prefix_message m
             JOIN shared_prefix r ON r.pk=m.prefix_pk WHERE m.message_id=?1",
        )?
        .query_map([id], |r| <(String, String)>::try_from(r))?
    {
        let (child, parent) = ends?;
        queue.push(child);
        queue.push(parent);
    }
    Ok(())
}

/// Queues the sessions the statements shown as event `id` state, and the
/// session that shows it.
fn event_sessions(conn: &Connection, id: &str, queue: &mut Vec<String>) -> Result<()> {
    for session in conn
        .prepare_cached(
            "SELECT DISTINCT p.session_id FROM event_parse p
             WHERE pl_id_key(coalesce(p.shown_as,p.event_id))=pl_id_key(?1)
               AND coalesce(p.shown_as,p.event_id)=?1 AND p.session_id IS NOT NULL
             UNION SELECT s.id FROM event e JOIN session s ON s.pk=e.session_pk WHERE e.id=?1",
        )?
        .query_map([id], |r| r.get::<_, String>(0))?
    {
        queue.push(session?);
    }
    Ok(())
}

/// The statements of event rows `pks`, as candidates for selection.
fn candidates_by_pk(conn: &Connection, pks: &[i64]) -> Result<Vec<events::Candidate>> {
    let mut found = Vec::with_capacity(pks.len());
    for page in pks.chunks(events::page_size()) {
        let mut query = conn.prepare_cached(events::CANDIDATES_BY_PK)?;
        let mut rows = query.query([serde_json::to_string(page)?])?;
        while let Some(r) = rows.next()? {
            found.push(events::candidate(r)?);
        }
    }
    Ok(found)
}

/// The block row columns composition decides, in [`BLOCK_COLUMNS`] order.
const BLOCK_COLUMNS: &str = "position,kind,text_id,content_group,content_start,content_length,
    data_length,call_id,blob_hash,media_type,file_name,size,url,direction,encrypted,other_type,
    source_position";
const BLOCK_COLUMN_COUNT: usize = 17;
/// The tool call row columns composition decides, the call's pairing last.
const CALL_COLUMNS: &str = "call_id,at,tool,action,command,path,run_by_script,command_norm,
    outcome,outcome_reason,result_message_id,result_position,exit_code,result_at,
    reported_duration_ms";
const CALL_COLUMN_COUNT: usize = 15;
/// Where a call's pairing starts among [`CALL_COLUMNS`].
const PAIRING_COLUMNS: usize = 8;
/// The event row columns composition decides.
const EVENT_COLUMNS: &str =
    "position,after_message_id,kind,at,at_until,at_precision,session_order,statement_pk";
const EVENT_COLUMN_COUNT: usize = 8;

/// The rows of a component as composition shows them, by what they name
/// rather than by row ID.
#[derive(Debug, Default)]
pub(in crate::writer) struct RowSet {
    /// Every session ID of the component, and the marks among them at the
    /// snapshot.
    names: BTreeSet<String>,
    marks: BTreeMap<String, Mark>,
    /// Each session the component names, with whether it has a
    /// transcript; `None` when it shows no row.
    pub sessions: BTreeMap<String, Option<bool>>,
    pub messages: Messages,
    /// Each message statement of the component and the message it belongs to.
    pub members: BTreeMap<i64, Option<String>>,
    pub events: BTreeMap<String, ShownEvent>,
    /// Each event statement of the component and the ID it is shown as
    /// when that is not its own.
    pub event_names: BTreeMap<i64, Option<String>>,
    pub relations: BTreeMap<RelationKey, Vec<crate::lineage::Relation>>,
}

#[derive(Debug, Clone, PartialEq)]
pub(in crate::writer) struct ShownMessage {
    pub session: String,
    pub copy_of: Option<String>,
    /// The message columns after its session ([`MESSAGE_COLUMNS`]).
    pub columns: Vec<Value>,
    /// Field group and supplying statement, ordered.
    pub routes: Vec<(String, i64)>,
    pub blocks: Vec<ShownBlock>,
    pub markers: Vec<insert::MarkerLocation>,
}

#[derive(Debug, Clone, PartialEq)]
pub(in crate::writer) struct ShownBlock {
    /// [`BLOCK_COLUMNS`].
    pub columns: Vec<Value>,
    /// Its call's row ([`CALL_COLUMNS`]) when it is a tool call.
    pub call: Option<Vec<Value>>,
}

#[derive(Debug, Clone, PartialEq)]
pub(in crate::writer) struct ShownEvent {
    pub session: Option<String>,
    /// [`EVENT_COLUMNS`].
    pub columns: Vec<Value>,
}

impl ShownEvent {
    fn statement_pk(&self) -> &Value {
        &self.columns[EVENT_COLUMN_COUNT - 1]
    }
}

mod pages;
use pages::Messages;

/// Placement and origin needed after the message payload has been staged.
struct Built {
    session: String,
    copy_of: Option<String>,
    order: Vec<u8>,
    /// The position its selected statement has in its input.
    statement_position: i64,
}

fn int(value: Option<i64>) -> Value {
    value.map_or(Value::Null, Value::Integer)
}

fn text(value: Option<&str>) -> Value {
    value.map_or(Value::Null, |v| Value::Text(v.to_owned()))
}

fn block_columns(position: usize, block: &NewBlock) -> Vec<Value> {
    let mut columns = vec![
        Value::Integer(position as i64),
        Value::Text(block.facts.kind.to_owned()),
        int(block.text_id),
        Value::Integer(block.piece.group),
        Value::Integer(block.piece.start),
        Value::Integer(block.piece.length),
        int(block.piece.data_length),
        text(block.facts.call_id.as_deref()),
    ];
    columns.extend(block.facts.tail.iter().cloned());
    columns.push(text(block.source_position.as_deref()));
    columns
}

fn call_columns(
    call_id: Option<&str>,
    at: Option<i64>,
    facts: &CallFacts,
    pairing: &Pairing,
) -> Vec<Value> {
    let mut columns = vec![
        text(call_id),
        int(at),
        text(facts.tool.as_deref()),
        Value::Text(facts.action.to_owned()),
        text(facts.command.as_deref()),
        text(facts.path.as_deref()),
        Value::Integer(i64::from(facts.run_by_script)),
        text(facts.command_norm.as_deref()),
    ];
    columns.extend(pairing_columns(pairing));
    columns
}

fn pairing_columns(pairing: &Pairing) -> Vec<Value> {
    vec![
        Value::Text(pairing.outcome.clone()),
        text(pairing.reason.as_deref()),
        text(pairing.message()),
        int(pairing.position()),
        int(pairing.exit),
        int(pairing.result_at),
        int(pairing.duration),
    ]
}

/// Composes the component whole from the statements `input`'s connection
/// reads. Reads no composed row and leaves the index unchanged.
pub(in crate::writer) fn compose_component(input: &ComposeInput<'_>) -> Result<RowSet> {
    let conn = input.conn;
    let changes = ChangeSummary::default();
    let context = Context {
        tx: conn,
        counter: 0,
        changes: &changes,
    };
    let mut work = CompositionWork::new(&context, Identities::new(conn));
    let mut rows = RowSet {
        names: input.names.clone(),
        marks: input.marks.clone(),
        ..RowSet::default()
    };
    // Every message stated under the component's names, as shown.
    let mut shown_ids = BTreeSet::new();
    for name in &input.names {
        let shown = work.ids.session(name)?;
        let stated: Vec<String> = conn
            .prepare_cached("SELECT DISTINCT message_id FROM message_parse WHERE session_id=?1")?
            .query_map([name], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        for id in stated {
            shown_ids.insert(work.ids.named_in(&shown, &id)?);
        }
    }
    let _composing: crate::activity::ActivityGuard = crate::activity::doing_on(
        "composing messages",
        format!("{} message IDs", shown_ids.len()),
    );
    let mut built = BTreeMap::<String, Built>::new();
    let mut calls = Calls::default();
    for shown in shown_ids {
        let selected = work.select_statements(&shown)?;
        if selected.standing.is_empty() {
            continue;
        }
        let mut produced: Vec<(Vec<usize>, String)> = Vec::new();
        for ConversationRow {
            conversation,
            members,
            id,
            mut reduced,
        } in work.conversation_rows(&shown, &selected)?
        {
            let message = work.bind_message(&id, &mut reduced, 0)?;
            let mut routes: Vec<(String, i64)> = reduced
                .groups
                .iter()
                .map(|(group, source)| (group.as_str().to_owned(), source.pk))
                .collect();
            routes.sort_unstable();
            let session = reduced.session.clone();
            let copy_of = conversation.as_ref().map(|_| shown.clone());
            calls.observe(&id, &session, &message);
            let blocks = message
                .blocks
                .iter()
                .enumerate()
                .map(|(position, block)| ShownBlock {
                    columns: block_columns(position, block),
                    call: block.call.as_ref().map(|facts| {
                        call_columns(
                            block.facts.call_id.as_deref(),
                            message.at,
                            facts,
                            &Pairing::unpaired(),
                        )
                    }),
                })
                .collect();
            rows.messages.insert(
                conn,
                id.clone(),
                ShownMessage {
                    session: session.clone(),
                    copy_of: copy_of.clone(),
                    columns: message.row.into_iter().skip(1).collect(),
                    routes,
                    markers: message.markers,
                    blocks,
                },
            )?;
            built.insert(
                id.clone(),
                Built {
                    session,
                    copy_of,
                    order: message.order,
                    statement_position: reduced.content.position,
                },
            );
            produced.push((members, id));
        }
        for (i, existing) in selected.standing.iter().enumerate() {
            rows.members
                .insert(existing.pk, membership(&produced, i, selected.retracted[i]));
        }
    }
    rows.messages.pairings = calls.pair(&mut work, &built)?;
    compose_events(&mut work, &input.names, &built, &mut rows)?;
    // Relations of the component's sessions, as shown.
    let mut keys = BTreeSet::new();
    for name in &input.names {
        let named: Vec<RelationKey> = conn
            .prepare_cached(
                "SELECT parent_id,child_id,kind,reason FROM link_parse WHERE parent_id=?1
                 UNION SELECT parent_id,child_id,kind,reason FROM link_parse WHERE child_id=?1",
            )?
            .query_map([name], |r| <RelationKey>::try_from(r))?
            .collect::<rusqlite::Result<_>>()?;
        for (parent, child, kind, reason) in named {
            keys.insert((
                work.ids.session(&parent)?,
                work.ids.session(&child)?,
                kind,
                reason,
            ));
        }
    }
    for key in keys {
        let relations = work.relation_rows(&key)?;
        if !relations.is_empty() {
            rows.relations.insert(key, relations);
        }
    }
    // A session shows a row while a parse names it or one of its
    // conversation's own messages is shown in it.
    let mut sessions: BTreeSet<String> = input.names.clone();
    sessions.extend(built.values().map(|m| m.session.clone()));
    sessions.extend(rows.events.values().filter_map(|e| e.session.clone()));
    for session in sessions {
        let (mut own, mut stated_at_all) = work.session_statements(&session)?;
        if !own
            && built
                .values()
                .any(|m| m.session == session && m.copy_of.is_some())
        {
            own = true;
            stated_at_all = true;
        }
        rows.sessions.insert(session, stated_at_all.then_some(own));
    }
    for session in built
        .values()
        .map(|m| &m.session)
        .chain(rows.events.values().filter_map(|e| e.session.as_ref()))
    {
        if rows.sessions[session].is_none() {
            return Err(StoreError::Invalid(
                "a session without parses still shows rows".into(),
            ));
        }
    }
    Ok(rows)
}

type CallKey = (String, String, Option<String>);
type Answer = (Vec<u8>, String, i64, Option<ResultOutcome>, Option<i64>);

#[derive(Default)]
struct Calls {
    calls: BTreeMap<CallKey, BTreeSet<String>>,
    results: BTreeMap<CallKey, Answer>,
}

impl Calls {
    fn observe(&mut self, id: &str, session: &str, message: &NewMessage) {
        for (position, block) in message.blocks.iter().enumerate() {
            let Some(call) = &block.facts.call_id else {
                continue;
            };
            if block.call.is_some() {
                self.calls
                    .entry((session.to_owned(), call.clone(), message.turn.clone()))
                    .or_default()
                    .insert(id.to_owned());
            }
            if let Some(outcome) = &block.result {
                let key = (session.to_owned(), call.clone(), message.turn.clone());
                if self.results.get(&key).is_none_or(|first| {
                    (&message.order, id, position as i64) < (&first.0, first.1.as_str(), first.2)
                }) {
                    self.results.insert(
                        key,
                        (
                            message.order.clone(),
                            id.to_owned(),
                            position as i64,
                            outcome.clone(),
                            message.at,
                        ),
                    );
                }
            }
        }
    }

    /// Pairs each call of the composed messages with its result: the first
    /// tool_result block with its call ID in session order, in its own session
    /// before the sessions of the origins its copied messages name, and an
    /// outcome learned after the result, for a call run in the background.
    fn pair(
        self,
        work: &mut CompositionWork<'_, '_>,
        built: &BTreeMap<String, Built>,
    ) -> Result<BTreeMap<(String, String), Pairing>> {
        let Self { calls, results } = self;
        let mut pairings = BTreeMap::new();
        for ((session, call, turn), messages) in calls {
            let mut result = results.get(&(session.clone(), call.clone(), turn.clone()));
            if result.is_none() {
                let origins: BTreeSet<&str> = messages
                    .iter()
                    .filter_map(|id| built[id].copy_of.as_ref())
                    .filter_map(|origin| built.get(origin))
                    .map(|origin| origin.session.as_str())
                    .filter(|origin| *origin != session)
                    .collect();
                result = origins
                    .into_iter()
                    .filter_map(|origin| {
                        results.get(&(origin.to_owned(), call.clone(), turn.clone()))
                    })
                    .min_by(|a, b| (&a.0, &a.1, a.2).cmp(&(&b.0, &b.1, b.2)));
            }
            let background = work.background_outcome(&session, &call, turn.as_deref())?;
            let pairing = Pairing::of(
                result.map(|(_, message, position, outcome, at)| {
                    (message.to_owned(), *position, outcome.clone(), *at)
                }),
                background.as_ref(),
            );
            for id in messages {
                pairings.insert((id, call.clone()), pairing.clone());
            }
        }
        Ok(pairings)
    }
}

/// Selects and places every event the component's statements state, by
/// the ID each statement is shown as.
fn compose_events(
    work: &mut CompositionWork<'_, '_>,
    names: &BTreeSet<String>,
    built: &BTreeMap<String, Built>,
    rows: &mut RowSet,
) -> Result<()> {
    type Named = (
        i64,
        String,
        Option<String>,
        Option<String>,
        ContentPiece,
        Option<String>,
    );
    let conn = work.tx();
    let read = |r: &rusqlite::Row<'_>| -> rusqlite::Result<Named> {
        Ok((
            r.get(0)?,
            r.get(1)?,
            r.get(2)?,
            r.get(3)?,
            ContentPiece::of(r, 4)?,
            r.get(8)?,
        ))
    };
    const NAMED: &str = "SELECT p.pk,p.event_id,p.session_id,p.after_message_id,
        p.content_group,p.content_start,p.content_length,p.data_length,p.shown_as FROM event_parse p";
    let mut statements = BTreeMap::<i64, Named>::new();
    for name in names {
        for named in conn
            .prepare_cached(&format!("{NAMED} WHERE p.session_id=?1"))?
            .query_map([name], read)?
        {
            let named = named?;
            statements.insert(named.0, named);
        }
    }
    let mut shown_names = BTreeSet::new();
    for (_, id, _, _, _, alias) in statements.values() {
        shown_names.insert(id.clone());
        shown_names.extend(alias.clone());
    }
    for id in shown_names {
        for named in conn
            .prepare_cached(&format!(
                "{NAMED} WHERE pl_id_key(coalesce(p.shown_as,p.event_id))=pl_id_key(?1)
                   AND coalesce(p.shown_as,p.event_id)=?1"
            ))?
            .query_map([&id], read)?
        {
            let named = named?;
            statements.insert(named.0, named);
        }
    }
    let mut by_name = BTreeMap::<String, Vec<i64>>::new();
    for (pk, (_, id, session, after, piece, _)) in statements {
        let alias = displayed_alias(
            conn,
            &mut work.reader,
            &mut work.ids,
            &id,
            session.as_deref(),
            after.as_deref(),
            piece,
        )?;
        by_name
            .entry(alias.clone().unwrap_or(id))
            .or_default()
            .push(pk);
        rows.event_names.insert(pk, alias);
    }
    for (id, pks) in by_name {
        let candidates = candidates_by_pk(conn, &pks)?;
        let selected = work.select_event(candidates)?;
        let (at, until, precision) = work.event_time(&selected)?;
        let placed = work.shown_placement(&selected, |after| {
            Ok(built.get(after).map_or((None, None), |message| {
                (
                    Some(message.statement_position),
                    Some(message.order.clone()),
                )
            }))
        })?;
        rows.events.insert(
            id,
            ShownEvent {
                session: placed.session,
                columns: vec![
                    Value::Integer(placed.position),
                    text(placed.after.as_deref()),
                    Value::Text(selected.kind.clone()),
                    int(at),
                    int(until),
                    text(precision.as_deref()),
                    placed.order.map_or(Value::Null, Value::Blob),
                    Value::Integer(selected.pk),
                ],
            },
        );
    }
    Ok(())
}

/// The rows a component shows now, with their row IDs.
pub(in crate::writer) struct Stored {
    pub rows: RowSet,
    sessions: BTreeMap<String, i64>,
    pub messages: BTreeMap<String, i64>,
    events: BTreeMap<String, i64>,
}

fn values(r: &rusqlite::Row<'_>, from: usize, count: usize) -> rusqlite::Result<Vec<Value>> {
    (from..from + count).map(|n| r.get::<_, Value>(n)).collect()
}

pub(in crate::writer) fn read_message(conn: &Connection, pk: i64) -> Result<ShownMessage> {
    static MESSAGE_SQL: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        format!(
            "SELECT s.id,m.copy_of,{} FROM message m JOIN session s ON s.pk=m.session_pk
         WHERE m.pk=?1",
            MESSAGE_COLUMNS[1..]
                .iter()
                .map(|c| format!("m.{c}"))
                .collect::<Vec<_>>()
                .join(",")
        )
    });
    static BLOCK_SQL: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        format!("SELECT pk,{BLOCK_COLUMNS} FROM block WHERE message_pk=?1 ORDER BY position")
    });
    static CALL_SQL: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        format!("SELECT {CALL_COLUMNS} FROM tool_call WHERE call_block_pk=?1")
    });

    let (session, copy_of, columns) = conn.prepare_cached(&MESSAGE_SQL)?.query_row([pk], |r| {
        Ok((
            r.get(0)?,
            r.get(1)?,
            values(r, 2, MESSAGE_COLUMNS.len() - 1)?,
        ))
    })?;
    let mut blocks = Vec::new();
    let rows: Vec<(i64, Vec<Value>)> = conn
        .prepare_cached(&BLOCK_SQL)?
        .query_map([pk], |r| Ok((r.get(0)?, values(r, 1, BLOCK_COLUMN_COUNT)?)))?
        .collect::<rusqlite::Result<_>>()?;
    for (block, columns) in rows {
        let call = conn
            .prepare_cached(&CALL_SQL)?
            .query_row([block], |r| values(r, 0, CALL_COLUMN_COUNT))
            .optional()?;
        blocks.push(ShownBlock { columns, call });
    }
    let routes = conn
        .prepare_cached(
            "SELECT field_group,statement_pk FROM message_route WHERE message_pk=?1
                 ORDER BY field_group,statement_pk",
        )?
        .query_map([pk], |r| <(String, i64)>::try_from(r))?
        .collect::<rusqlite::Result<_>>()?;

    let markers = conn.prepare_cached("SELECT block,offset,id,problem FROM message_marker WHERE message_pk=?1 ORDER BY block,offset")?
        .query_map([pk],|r|Ok(insert::MarkerLocation{block:r.get(0)?,offset:r.get(1)?,id:r.get(2)?,problem:r.get(3)?}))?
        .collect::<rusqlite::Result<_>>()?;
    Ok(ShownMessage {
        markers,
        session,
        copy_of,
        columns,
        routes,
        blocks,
    })
}

/// The rows stored now for what `composed` names: its sessions, the
/// messages and events shown in them or under its IDs, its statements'
/// memberships and names, and the relations of its sessions.
pub(in crate::writer) fn stored(conn: &Connection, composed: &RowSet) -> Result<Stored> {
    let mut found = Stored {
        rows: RowSet::default(),
        sessions: BTreeMap::new(),
        messages: BTreeMap::new(),
        events: BTreeMap::new(),
    };
    let mut message_ids: BTreeSet<String> = composed.messages.keys().cloned().collect();
    let mut event_ids: BTreeSet<String> = composed.events.keys().cloned().collect();
    let names = composed.names.iter().chain(composed.sessions.keys());
    for name in names.clone() {
        let row: Option<(i64, bool)> = conn
            .prepare_cached("SELECT pk,has_transcript FROM session WHERE id=?1")?
            .query_row([name], |r| <(i64, bool)>::try_from(r))
            .optional()?;
        if composed.sessions.contains_key(name) {
            found
                .rows
                .sessions
                .insert(name.clone(), row.map(|(_, transcript)| transcript));
        }
        if let Some((pk, _)) = row {
            found.sessions.insert(name.clone(), pk);
            for id in conn
                .prepare_cached("SELECT id FROM message WHERE session_pk=?1")?
                .query_map([pk], |r| r.get::<_, String>(0))?
            {
                message_ids.insert(id?);
            }
            for id in conn
                .prepare_cached("SELECT id FROM event WHERE session_pk=?1")?
                .query_map([pk], |r| r.get::<_, String>(0))?
            {
                event_ids.insert(id?);
            }
        }
    }
    // A shown message the component decides wherever it is shown: one it
    // composes, and one whose selected statement or member statement is
    // the component's (its membership moves with the composition).
    for &statement in composed.members.keys() {
        for id in conn
            .prepare_cached(
                "SELECT m.id FROM message_parse p JOIN message m ON m.pk=p.message_pk WHERE p.pk=?1
                 UNION SELECT id FROM message WHERE statement_pk=?1",
            )?
            .query_map([statement], |r| r.get::<_, String>(0))?
        {
            message_ids.insert(id?);
        }
    }
    for id in message_ids {
        if let Some(pk) = conn
            .prepare_cached("SELECT pk FROM message WHERE id=?1")?
            .query_row([&id], |row| row.get(0))
            .optional()?
        {
            found.messages.insert(id, pk);
        }
    }
    for &statement in composed.members.keys() {
        let member: Option<Option<String>> = conn
            .prepare_cached(
                "SELECT m.id FROM message_parse p LEFT JOIN message m ON m.pk=p.message_pk
                 WHERE p.pk=?1",
            )?
            .query_row([statement], |r| r.get(0))
            .optional()?;
        if let Some(member) = member {
            found.rows.members.insert(statement, member);
        }
    }
    let event_sql = format!(
        "SELECT e.pk,s.id,{} FROM event e LEFT JOIN session s ON s.pk=e.session_pk WHERE e.id=?1",
        EVENT_COLUMNS
            .split(',')
            .map(|c| format!("e.{c}"))
            .collect::<Vec<_>>()
            .join(",")
    );
    for id in event_ids {
        if let Some((pk, session, columns)) = conn
            .prepare_cached(&event_sql)?
            .query_row([&id], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, Option<String>>(1)?,
                    values(r, 2, EVENT_COLUMN_COUNT)?,
                ))
            })
            .optional()?
        {
            found.events.insert(id.clone(), pk);
            found
                .rows
                .events
                .insert(id, ShownEvent { session, columns });
        }
    }
    for &statement in composed.event_names.keys() {
        let alias: Option<Option<String>> = conn
            .prepare_cached("SELECT shown_as FROM event_parse WHERE pk=?1")?
            .query_row([statement], |r| r.get(0))
            .optional()?;
        if let Some(alias) = alias {
            found.rows.event_names.insert(statement, alias);
        }
    }
    for name in names {
        let relations: Vec<(RelationKey, crate::lineage::Relation)> = conn
            .prepare_cached(
                "SELECT parent_id,child_id,kind,reason,branch_point,spawning_call,copies_prefix,
                        evidence,source_chain,input_pk
                 FROM session_link WHERE parent_id=?1
                 UNION SELECT parent_id,child_id,kind,reason,branch_point,spawning_call,copies_prefix,
                        evidence,source_chain,input_pk
                 FROM session_link WHERE child_id=?1",
            )?
            .query_map([name], |r| {
                Ok((
                    (r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?),
                    crate::lineage::Relation {
                        branch_point: r.get(4)?,
                        spawning_call: r.get(5)?,
                        copies_prefix: r.get(6)?,
                        evidence: r.get(7)?,
                        source_chain: r.get(8)?,
                        input_pk: r.get(9)?,
                    },
                ))
            })?
            .collect::<rusqlite::Result<_>>()?;
        for (key, relation) in relations {
            let held = found.rows.relations.entry(key).or_default();
            if !held.contains(&relation) {
                held.push(relation);
            }
        }
    }
    for relations in found.rows.relations.values_mut() {
        relations.sort_by(|a, b| {
            (&a.branch_point, &a.spawning_call).cmp(&(&b.branch_point, &b.spawning_call))
        });
    }
    Ok(found)
}

/// Writes `rows` where the stored rows differ, in the writer's
/// transaction, and clears the component's marks. Writes nothing and
/// returns false when a mark of the component moved since the snapshot
/// `rows` were composed at: its statements changed since, and the marks
/// stay for a later composition. Rows a transaction removed since the
/// snapshot are written again or left removed as `rows` says.
pub(in crate::writer) fn apply(context: &Context<'_>, rows: RowSet) -> Result<bool> {
    let tx = context.tx;
    let changes = context.changes;
    if marks_among(tx, &rows.names)? != rows.marks {
        return Ok(false);
    }
    let _applying: crate::activity::ActivityGuard = crate::activity::doing_on(
        "applying a component",
        format!("{} messages", rows.messages.len()),
    );
    let Stored {
        rows: before,
        sessions: mut session_pks,
        messages: message_pks,
        events: event_pks,
    } = stored(tx, &rows)?;
    for (name, state) in &rows.sessions {
        let Some(own) = *state else { continue };
        let pk = match session_pks.get(name) {
            Some(&pk) => pk,
            None => {
                let pk = insert_session(tx, name, context.counter)?;
                session_pks.insert(name.clone(), pk);
                pk
            }
        };
        if tx
            .prepare_cached(
                "UPDATE session SET has_transcript=?2 WHERE pk=?1 AND has_transcript IS NOT ?2",
            )?
            .execute(params![pk, own])?
            > 0
        {
            changes.transcript_membership_changed(tx, name)?;
            crate::lineage::mark_pending(tx, name)?;
        }
        changes.session(pk);
        changes.whole_session(pk);
    }
    let mut released_texts = BTreeSet::new();
    let mut shown_pks = BTreeMap::<&str, i64>::new();
    for (id, &pk) in &message_pks {
        if rows.messages.contains_key(id) {
            shown_pks.insert(id, pk);
        } else {
            changes.message(tx, pk)?;
            remove_message_row(tx, pk, &mut released_texts)?;
        }
    }
    for id in rows.messages.keys() {
        let shown = rows.messages.get(id)?;
        let session_pk = session_pks[&shown.session];
        let mut columns = Vec::with_capacity(MESSAGE_COLUMNS.len() + 1);
        columns.push(Value::Integer(session_pk));
        columns.extend(shown.columns.iter().cloned());
        let Some(&pk) = shown_pks.get(id.as_str()) else {
            columns.push(Value::Text(id.clone()));
            let pk: i64 = tx
                .prepare_cached(&format!(
                    "INSERT INTO message({},id) VALUES ({}) RETURNING pk",
                    MESSAGE_COLUMNS.join(","),
                    vec!["?"; MESSAGE_COLUMNS.len() + 1].join(",")
                ))?
                .query_row(rusqlite::params_from_iter(&columns), |r| r.get(0))?;
            changes.new_message(pk);
            if shown.copy_of.is_some() {
                tx.prepare_cached("UPDATE message SET copy_of=?2 WHERE pk=?1")?
                    .execute(params![pk, shown.copy_of])?;
            }
            insert_blocks(tx, pk, session_pk, &shown.blocks)?;
            write_routes(tx, pk, &shown.routes)?;
            for marker in &shown.markers {
                insert::insert_marker(tx, pk, marker)?;
            }
            shown_pks.insert(id, pk);
            continue;
        };
        let old = read_message(tx, pk)?;
        if old == shown {
            continue;
        }
        changes.message(tx, pk)?;
        if old.session != shown.session || old.columns != shown.columns {
            tx.prepare_cached(&UPDATE_MESSAGE)?
                .execute(rusqlite::params_from_iter(
                    columns.iter().chain(std::iter::once(&Value::Integer(pk))),
                ))?;
        }
        if old.copy_of != shown.copy_of {
            tx.prepare_cached("UPDATE message SET copy_of=?2 WHERE pk=?1")?
                .execute(params![pk, shown.copy_of])?;
        }
        let same_blocks = old.session == shown.session
            && old.blocks.len() == shown.blocks.len()
            && old.blocks.iter().zip(&shown.blocks).all(|(a, b)| {
                a.columns == b.columns
                    && a.call.as_ref().map(|c| &c[..PAIRING_COLUMNS])
                        == b.call.as_ref().map(|c| &c[..PAIRING_COLUMNS])
            });
        if same_blocks {
            for (position, (a, b)) in old.blocks.iter().zip(&shown.blocks).enumerate() {
                if let (Some(a), Some(b)) = (&a.call, &b.call)
                    && a != b
                {
                    tx.prepare_cached(
                        "UPDATE tool_call SET outcome=?3,outcome_reason=?4,result_message_id=?5,
                             result_position=?6,exit_code=?7,result_at=?8,reported_duration_ms=?9
                         WHERE call_block_pk=(SELECT pk FROM block WHERE message_pk=?1 AND position=?2)",
                    )?
                    .execute(rusqlite::params_from_iter(
                        [Value::Integer(pk), Value::Integer(position as i64)]
                            .iter()
                            .chain(&b[PAIRING_COLUMNS..]),
                    ))?;
                    if let Value::Text(call) = &b[0] {
                        changes.call_result(tx, session_pk, call)?;
                    }
                }
            }
        } else {
            clear_block_rows(tx, pk, &mut released_texts)?;
            insert_blocks(tx, pk, session_pk, &shown.blocks)?;
        }
        if old.markers != shown.markers {
            tx.prepare_cached("DELETE FROM message_marker WHERE message_pk=?1")?
                .execute([pk])?;
            for marker in &shown.markers {
                insert::insert_marker(tx, pk, marker)?;
            }
        }
        if old.routes != shown.routes {
            tx.prepare_cached("DELETE FROM message_route WHERE message_pk=?1")?
                .execute([pk])?;
            write_routes(tx, pk, &shown.routes)?;
        }
    }
    for (&statement, member) in &rows.members {
        let target = member.as_deref().map(|id| shown_pks[id]);
        set_membership(tx, statement, target)?;
    }
    // An event whose selected statement changes is shown again: another
    // event may select its old statement in this same component.
    for (id, &pk) in &event_pks {
        let keep = rows
            .events
            .get(id)
            .is_some_and(|shown| shown.statement_pk() == before.events[id].statement_pk());
        if !keep {
            changes.event(tx, pk)?;
            tx.prepare_cached("DELETE FROM event WHERE pk=?1")?
                .execute([pk])?;
        }
    }
    for (&statement, alias) in &rows.event_names {
        tx.prepare_cached("UPDATE event_parse SET shown_as=?2 WHERE pk=?1 AND shown_as IS NOT ?2")?
            .execute(params![statement, alias])?;
    }
    for (id, shown) in &rows.events {
        let session_pk = shown.session.as_ref().map(|s| session_pks[s]);
        let held = event_pks.get(id).filter(|_| {
            before
                .events
                .get(id)
                .is_some_and(|old| old.statement_pk() == shown.statement_pk())
        });
        match held {
            Some(&pk) => {
                if before.events[id] == *shown {
                    continue;
                }
                changes.event(tx, pk)?;
                tx.prepare_cached(&format!(
                    "UPDATE event SET session_pk=?2,({EVENT_COLUMNS})=({}) WHERE pk=?1",
                    (3..3 + EVENT_COLUMN_COUNT)
                        .map(|n| format!("?{n}"))
                        .collect::<Vec<_>>()
                        .join(",")
                ))?
                .execute(rusqlite::params_from_iter(
                    [Value::Integer(pk), int(session_pk)]
                        .iter()
                        .chain(&shown.columns),
                ))?;
            }
            None => {
                let pk: i64 = tx
                    .prepare_cached(&format!(
                        "INSERT INTO event(id,session_pk,{EVENT_COLUMNS}) VALUES ({}) RETURNING pk",
                        ["?"; EVENT_COLUMN_COUNT + 2].join(",")
                    ))?
                    .query_row(
                        rusqlite::params_from_iter(
                            [Value::Text(id.clone()), int(session_pk)]
                                .iter()
                                .chain(&shown.columns),
                        ),
                        |r| r.get(0),
                    )?;
                changes.new_event(pk);
            }
        }
    }
    let empty = Vec::new();
    let keys: BTreeSet<&RelationKey> = rows
        .relations
        .keys()
        .chain(before.relations.keys())
        .collect();
    for key in keys {
        let now = rows.relations.get(key).unwrap_or(&empty);
        let old = before.relations.get(key).unwrap_or(&empty);
        if now == old {
            continue;
        }
        let (parent, child, kind, reason) = key;
        if crate::lineage::is_lineage(kind) {
            if now.is_empty() != old.is_empty() {
                changes.linked_sessions_changed();
            }
            crate::lineage::mark_pending(tx, child)?;
        }
        changes.link_child(tx, child)?;
        tx.prepare_cached(
            "DELETE FROM session_link WHERE parent_id=?1 AND child_id=?2 AND kind=?3 AND reason IS ?4",
        )?
        .execute(params![parent, child, kind, reason])?;
        for relation in now {
            tx.prepare_cached(
                "INSERT INTO session_link(parent_id,child_id,kind,reason,copies_prefix,branch_point,
                     spawning_call,evidence,source_chain,input_pk)
                 VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)",
            )?
            .execute(params![
                parent,
                child,
                kind,
                reason,
                relation.copies_prefix,
                relation.branch_point,
                relation.spawning_call,
                relation.evidence,
                relation.source_chain,
                relation.input_pk
            ])?;
        }
        for session in [parent, child] {
            if let Some(pk) = session_pk(tx, session)? {
                changes.session(pk);
            }
        }
    }
    for (name, state) in &rows.sessions {
        if state.is_some() {
            continue;
        }
        let Some(&pk) = session_pks.get(name) else {
            continue;
        };
        if tx.exists(
            "SELECT EXISTS(SELECT 1 FROM message WHERE session_pk=?1)
             OR EXISTS(SELECT 1 FROM event WHERE session_pk=?1)",
            [pk],
        )? {
            return Err(StoreError::Invalid(
                "a session without parses still shows rows".into(),
            ));
        }
        if before.sessions.get(name).copied().flatten() == Some(true) {
            changes.transcript_membership_changed(tx, name)?;
        }
        crate::session_row::remove(tx, pk, name, context.counter)?;
        crate::lineage::mark_pending(tx, name)?;
    }
    for name in rows.marks.keys() {
        tx.prepare_cached("DELETE FROM compose_pending WHERE session_id=?1")?
            .execute([name])?;
    }
    parses::remove_released_texts(tx, &released_texts)?;
    release_unless_pending(tx)?;
    Ok(true)
}

/// Frees the content groups deferred withdrawals released, once no
/// composition is pending: a stale block of a pending session can name one.
pub(in crate::writer) fn release_unless_pending(tx: &Connection) -> Result<()> {
    if !tx.exists("SELECT EXISTS(SELECT 1 FROM compose_pending)", [])? {
        let released = tx
            .prepare_cached("DELETE FROM compose_released RETURNING content_group")?
            .query_map([], |r| r.get::<_, i64>(0))?
            .collect::<rusqlite::Result<BTreeSet<i64>>>()?;
        parses::remove_released_groups(tx, &released)?;
    }
    Ok(())
}

fn insert_blocks(
    tx: &Connection,
    message_pk: i64,
    session_pk: i64,
    blocks: &[ShownBlock],
) -> Result<()> {
    let block_sql = format!(
        "INSERT INTO block(message_pk,session_pk,{BLOCK_COLUMNS}) VALUES ({}) RETURNING pk",
        ["?"; BLOCK_COLUMN_COUNT + 2].join(",")
    );
    let call_sql = format!(
        "INSERT INTO tool_call(session_pk,call_block_pk,{CALL_COLUMNS}) VALUES ({})",
        ["?"; CALL_COLUMN_COUNT + 2].join(",")
    );
    for block in blocks {
        let pk: i64 = tx.prepare_cached(&block_sql)?.query_row(
            rusqlite::params_from_iter(
                [Value::Integer(message_pk), Value::Integer(session_pk)]
                    .iter()
                    .chain(&block.columns),
            ),
            |r| r.get(0),
        )?;
        if let Some(call) = &block.call {
            tx.prepare_cached(&call_sql)?
                .execute(rusqlite::params_from_iter(
                    [Value::Integer(session_pk), Value::Integer(pk)]
                        .iter()
                        .chain(call),
                ))?;
        }
    }
    Ok(())
}

fn write_routes(tx: &Connection, message_pk: i64, routes: &[(String, i64)]) -> Result<()> {
    for (group, statement) in routes {
        tx.prepare_cached(
            "INSERT INTO message_route(message_pk,field_group,statement_pk) VALUES (?1,?2,?3)",
        )?
        .execute(params![message_pk, group, statement])?;
    }
    Ok(())
}

/// Removes a message's blocks and calls; the texts they named are released.
fn clear_block_rows(tx: &Connection, message_pk: i64, released: &mut BTreeSet<i64>) -> Result<()> {
    for text in tx
        .prepare_cached("SELECT text_id FROM block WHERE message_pk=?1 AND text_id IS NOT NULL")?
        .query_map([message_pk], |r| r.get::<_, i64>(0))?
    {
        released.insert(text?);
    }
    tx.prepare_cached(
        "DELETE FROM tool_call WHERE call_block_pk IN (SELECT pk FROM block WHERE message_pk=?1)",
    )?
    .execute([message_pk])?;
    tx.prepare_cached("DELETE FROM block WHERE message_pk=?1")?
        .execute([message_pk])?;
    Ok(())
}

fn remove_message_row(tx: &Connection, pk: i64, released: &mut BTreeSet<i64>) -> Result<()> {
    clear_block_rows(tx, pk, released)?;
    tx.prepare_cached("DELETE FROM message_route WHERE message_pk=?1")?
        .execute([pk])?;
    tx.prepare_cached("UPDATE message_parse SET message_pk=NULL WHERE message_pk=?1")?
        .execute([pk])?;
    tx.prepare_cached("DELETE FROM message WHERE pk=?1")?
        .execute([pk])?;
    Ok(())
}

/// Composes, on `context`'s own transaction, which reads its own
/// statements, the components of the marked sessions among `reached`, and
/// applies them.
pub(in crate::writer) fn compose_marks_among(
    context: &Context<'_>,
    reached: &BTreeSet<String>,
) -> Result<()> {
    let tx = context.tx;
    let seeds: Vec<String> = marks_among(tx, reached)?.into_keys().collect();
    if seeds.is_empty() {
        return Ok(());
    }
    let mut ids = Identities::new(tx);
    let mut composed = BTreeSet::new();
    for seed in seeds {
        if composed.contains(&seed) {
            continue;
        }
        let names = closure(tx, &mut ids, [seed])?;
        composed.extend(names.iter().cloned());
        let rows = compose_component(&ComposeInput::of_names(tx, names)?)?;
        if !apply(context, rows)? {
            return Err(StoreError::internal(
                "a composition mark moved inside its own transaction",
            ));
        }
    }
    Ok(())
}
