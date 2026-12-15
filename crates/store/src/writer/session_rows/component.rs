//! Composition of marked sessions apart from the writer
//! (docs/architecture.md, composition). [`ComposeInput`] finds the
//! component of a marked session: every session whose statements its rows
//! can read or move, through aliases, shared message IDs, copied prefixes,
//! the messages its events follow and the rows it shows now.
//! [`compose_component`] composes the component whole from the statements
//! present on a connection that may be a read snapshot: it reads only
//! statements, their content and the parse facts, never a composed row,
//! and writes nothing. [`apply`] writes the difference between the
//! [`RowSet`] and the stored rows in the writer's transaction, unless a
//! mark of the component moved since the snapshot.
//!
//! The rules are the writer's own: statement selection, conversations,
//! field groups, call pairing, event selection and placement, relations and
//! session settling are the same functions the writer's composition calls.
use super::events::{self, displayed_alias};
use super::links::RelationKey;
use super::messages::{ConversationRow, membership};
use super::*;
use crate::content::ContentPiece;
use std::collections::HashSet;

/// The sessions of one component, read on a connection whose statements
/// composition reads.
pub(in crate::writer) struct ComposeInput<'c> {
    conn: &'c Connection,
    /// Every session ID of the component, as stated and as shown.
    names: BTreeSet<String>,
}

impl<'c> ComposeInput<'c> {
    /// The component of the sessions `seeds`, as stated or shown.
    pub(in crate::writer) fn of(
        conn: &'c Connection,
        seeds: impl IntoIterator<Item = String>,
    ) -> Result<Self> {
        let names = closure(conn, &mut Identities::new(conn), seeds)?;
        Self::of_names(conn, names)
    }

    fn of_names(conn: &'c Connection, names: BTreeSet<String>) -> Result<Self> {
        Ok(Self { conn, names })
    }

    /// Every session ID of the component.
    #[cfg(test)]
    pub(in crate::writer) fn names(&self) -> &BTreeSet<String> {
        &self.names
    }
}

/// Every session ID the composition of `seeds` reads or writes rows of.
fn closure(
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
            let shown_rows: Vec<String> = conn
                .prepare_cached("SELECT id FROM message WHERE session_pk=?1")?
                .query_map([pk], |r| r.get(0))?
                .collect::<rusqlite::Result<_>>()?;
            for message in shown_rows {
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
/// session that shows it or a copy of it, and the ends of the prefixes
/// that list it.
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
/// The event row columns composition decides.
const EVENT_COLUMNS: &str =
    "position,after_message_id,kind,at,at_until,at_precision,session_order,statement_pk";
const EVENT_COLUMN_COUNT: usize = 8;

/// The rows of a component as composition shows them, by what they name
/// rather than by row ID.
#[derive(Debug, Default)]
pub(in crate::writer) struct RowSet {
    /// Every session ID of the component.
    names: BTreeSet<String>,
    /// Each session the component names, with whether it has a
    /// transcript; `None` when it shows no row.
    pub sessions: BTreeMap<String, Option<bool>>,
    pub messages: BTreeMap<String, ShownMessage>,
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

/// A message composed, before its calls are paired.
struct Built {
    session: String,
    copy_of: Option<String>,
    routes: Vec<(String, i64)>,
    message: NewMessage,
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
    vec![
        text(call_id),
        int(at),
        text(facts.tool.as_deref()),
        Value::Text(facts.action.to_owned()),
        text(facts.command.as_deref()),
        text(facts.path.as_deref()),
        Value::Integer(i64::from(facts.run_by_script)),
        text(facts.command_norm.as_deref()),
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
/// reads. Reads no composed row and writes nothing.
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
    let mut built = BTreeMap::<String, Built>::new();
    for shown in &shown_ids {
        let selected = work.select_statements(shown)?;
        if selected.standing.is_empty() {
            continue;
        }
        let mut produced: Vec<(Vec<usize>, String)> = Vec::new();
        for ConversationRow {
            conversation,
            members,
            id,
            mut reduced,
        } in work.conversation_rows(shown, &selected)?
        {
            let message = work.bind_message(&id, &mut reduced, 0)?;
            let mut routes: Vec<(String, i64)> = reduced
                .groups
                .iter()
                .map(|(group, source)| (group.as_str().to_owned(), source.pk))
                .collect();
            routes.sort_unstable();
            built.insert(
                id.clone(),
                Built {
                    session: reduced.session.clone(),
                    copy_of: conversation.as_ref().map(|_| shown.clone()),
                    routes,
                    message,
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
    let pairings = pair_calls(&mut work, &built)?;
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
    for (id, built) in built {
        let Built {
            session,
            copy_of,
            routes,
            message,
            ..
        } = built;
        let blocks = message
            .blocks
            .iter()
            .enumerate()
            .map(|(position, block)| ShownBlock {
                columns: block_columns(position, block),
                call: block.call.as_ref().map(|facts| {
                    let pairing = block
                        .facts
                        .call_id
                        .as_ref()
                        .and_then(|call| pairings.get(&(session.clone(), call.clone())));
                    call_columns(
                        block.facts.call_id.as_deref(),
                        message.at,
                        facts,
                        pairing.unwrap_or(&Pairing::unpaired()),
                    )
                }),
            })
            .collect();
        rows.messages.insert(
            id,
            ShownMessage {
                session,
                copy_of,
                columns: message.row[1..].to_vec(),
                routes,
                blocks,
            },
        );
    }
    // A session shows a row while a parse names it or one of its
    // conversation's own messages is shown in it.
    let mut sessions: BTreeSet<String> = input.names.clone();
    sessions.extend(rows.messages.values().map(|m| m.session.clone()));
    sessions.extend(rows.events.values().filter_map(|e| e.session.clone()));
    for session in sessions {
        let (mut own, mut stated_at_all) = work.session_statements(&session)?;
        if !own
            && rows
                .messages
                .values()
                .any(|m| m.session == session && m.copy_of.is_some())
        {
            own = true;
            stated_at_all = true;
        }
        rows.sessions.insert(session, stated_at_all.then_some(own));
    }
    for session in rows
        .messages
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

/// Pairs each call of the composed messages with its result: the first
/// tool_result block with its call ID in session order, in its own session
/// before the sessions of the origins its copied messages name, and an
/// outcome learned after the result, for a call run in the background.
fn pair_calls(
    work: &mut CompositionWork<'_, '_>,
    built: &BTreeMap<String, Built>,
) -> Result<BTreeMap<(String, String), Pairing>> {
    type Answer<'b> = (
        &'b [u8],
        &'b str,
        i64,
        &'b Option<ResultOutcome>,
        Option<i64>,
    );
    let mut calls = BTreeMap::<(String, String), BTreeSet<&str>>::new();
    let mut results = BTreeMap::<(&str, &str), Answer<'_>>::new();
    for (id, message) in built {
        for (position, block) in message.message.blocks.iter().enumerate() {
            let Some(call) = block.facts.call_id.as_deref() else {
                continue;
            };
            if block.call.is_some() {
                calls
                    .entry((message.session.clone(), call.to_owned()))
                    .or_default()
                    .insert(id);
            }
            if let Some(outcome) = &block.result {
                let answer = (
                    message.message.order.as_slice(),
                    id.as_str(),
                    position as i64,
                    outcome,
                    message.message.at,
                );
                let first = results
                    .entry((message.session.as_str(), call))
                    .or_insert(answer);
                if (answer.0, answer.1, answer.2) < (first.0, first.1, first.2) {
                    *first = answer;
                }
            }
        }
    }
    let mut pairings = BTreeMap::new();
    for ((session, call), messages) in calls {
        let mut result = results.get(&(session.as_str(), call.as_str())).copied();
        if result.is_none() {
            let origins: BTreeSet<&str> = messages
                .iter()
                .filter_map(|id| built[*id].copy_of.as_ref())
                .filter_map(|origin| built.get(origin))
                .map(|origin| origin.session.as_str())
                .filter(|origin| *origin != session)
                .collect();
            result = origins
                .into_iter()
                .filter_map(|origin| results.get(&(origin, call.as_str())).copied())
                .min_by(|a, b| (a.0, a.1, a.2).cmp(&(b.0, b.1, b.2)));
        }
        let background = work.background_outcome(&session, &call)?;
        let pairing = Pairing::of(
            result.map(|(_, message, position, outcome, at)| {
                (message.to_owned(), position, outcome.clone(), at)
            }),
            background.as_ref(),
        );
        pairings.insert((session, call), pairing);
    }
    Ok(pairings)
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
                    Some(message.message.order.clone()),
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
    messages: BTreeMap<String, i64>,
    events: BTreeMap<String, i64>,
}

fn values(r: &rusqlite::Row<'_>, from: usize, count: usize) -> rusqlite::Result<Vec<Value>> {
    (from..from + count).map(|n| r.get::<_, Value>(n)).collect()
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
    let message_sql = format!(
        "SELECT m.pk,s.id,m.copy_of,{} FROM message m JOIN session s ON s.pk=m.session_pk
         WHERE m.id=?1",
        MESSAGE_COLUMNS[1..]
            .iter()
            .map(|c| format!("m.{c}"))
            .collect::<Vec<_>>()
            .join(",")
    );
    let block_sql =
        format!("SELECT pk,{BLOCK_COLUMNS} FROM block WHERE message_pk=?1 ORDER BY position");
    let call_sql = format!("SELECT {CALL_COLUMNS} FROM tool_call WHERE call_block_pk=?1");
    for id in message_ids {
        let Some((pk, session, copy_of, columns)) = conn
            .prepare_cached(&message_sql)?
            .query_row([&id], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<String>>(2)?,
                    values(r, 3, MESSAGE_COLUMNS.len() - 1)?,
                ))
            })
            .optional()?
        else {
            continue;
        };
        let mut blocks = Vec::new();
        let rows: Vec<(i64, Vec<Value>)> = conn
            .prepare_cached(&block_sql)?
            .query_map([pk], |r| Ok((r.get(0)?, values(r, 1, BLOCK_COLUMN_COUNT)?)))?
            .collect::<rusqlite::Result<_>>()?;
        for (block, columns) in rows {
            let call = conn
                .prepare_cached(&call_sql)?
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
        found.messages.insert(id.clone(), pk);
        found.rows.messages.insert(
            id,
            ShownMessage {
                session,
                copy_of,
                columns,
                routes,
                blocks,
            },
        );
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
