//! A part's rows planned before the writer takes it (docs/architecture.md,
//! the write path). The thread that hands a batch to the writer reads the
//! index once for each part ([`plan_batch`]): which of its texts are stored, which of its messages
//! another parse already states, and what the sessions it adds to hold for
//! its calls and parents. A message no other parse states is composed from
//! its own parse alone, here, into the rows the writer inserts
//! ([`FreshMessage`]); the writer reads nothing for it.
//!
//! A plan names the commit it was read at. The writer keeps the names its
//! transactions wrote since ([`RecentWrites`]) and takes a plan only when
//! none of the sessions and messages it was made from was written after its
//! read; otherwise it plans the part again on its own connection, with the
//! same function. A message the plan could not compose alone (another input
//! states it, its session is shown under another name, its chain holds it
//! already) is composed by [`super::session_rows`] from every parse present.

use super::identity::{Identities, message_session};
use super::parses::ChangedMessage;
use super::session_rows::{self, BlockFacts, CallFacts, ResultOutcome, text_words};
use crate::Result;
use polylogue_model::{Block, FinishState, Timestamp};
use rusqlite::types::Value;
use rusqlite::{Connection, OptionalExtension, params};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Arc;

/// The index a plan was read from: its instance, and its commit number
/// when the read began.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::writer) struct PlanRead {
    pub instance: Option<String>,
    pub commit: i64,
}

impl PlanRead {
    pub(in crate::writer) fn of(conn: &Connection) -> Result<Self> {
        Ok(conn.query_row(
            "SELECT (SELECT value FROM meta WHERE key='index_instance'),
                 COALESCE((SELECT CAST(value AS INTEGER) FROM meta WHERE key='commit_number'),0)",
            [],
            |row| {
                Ok(Self {
                    instance: row.get(0)?,
                    commit: row.get(1)?,
                })
            },
        )?)
    }
}

/// One part's plan against one read of the index.
#[derive(Debug, Clone, PartialEq)]
pub struct PartPlan {
    pub(in crate::writer) read: PlanRead,
    pub(in crate::writer) route: polylogue_model::Route,
    /// The chain of its input the part's fresh messages were planned for:
    /// the one chain the input had parsed, `None` when it had none.
    pub(in crate::writer) chain: Option<i64>,
    /// The session rows the plan read facts of.
    pub(in crate::writer) session_rows: Vec<i64>,
    /// The part's texts the index already held, by hash.
    pub(in crate::writer) texts: HashMap<[u8; 32], i64>,
    /// The messages composed from their own parse alone, in part order.
    pub(in crate::writer) fresh: Vec<Arc<FreshMessage>>,
    /// Stored content already identical to a complete, incoming observation.
    pub(in crate::writer) shared_content: HashMap<usize, crate::content::ContentRange>,
    pub(in crate::writer) repacked: HashMap<usize, crate::content::RepackedGroup>,
    /// What the read found of each session the fresh messages are in.
    pub(in crate::writer) sessions: HashMap<String, SessionFacts>,
    /// The events no other parse states, by their place in the part's
    /// output, each with the ID it was planned under.
    pub(in crate::writer) fresh_events: Vec<(usize, String)>,
    /// The session order of each stored message a fresh event follows.
    pub(in crate::writer) followed: HashMap<String, Vec<u8>>,
}

/// What a plan read of one session's stored rows.
#[derive(Debug, Clone, Default, PartialEq)]
pub(in crate::writer) struct SessionFacts {
    /// Call IDs of the part that stored blocks or background outcomes of
    /// the session name already: their pairing reads those rows.
    pub open_calls: HashSet<String>,
    /// The session order of each stored message a fresh message replies to.
    pub parents: HashMap<String, Vec<u8>>,
    /// How many stored replies each of those parents, and each parent the
    /// part states, already has.
    pub replies: HashMap<String, i64>,
}

/// A message no other parse states, as its own parse alone composes it.
#[derive(Debug, Clone, PartialEq)]
pub(in crate::writer) struct FreshMessage {
    /// Its place in the part's output.
    pub index: usize,
    pub id: String,
    pub session: String,
    pub parent: Option<String>,
    pub at: Option<i64>,
    /// The message row's columns ([`session_rows::MESSAGE_COLUMNS`]); the
    /// session row, the order and the input's key are the writer's to set.
    pub columns: Vec<Value>,
    pub blocks: Vec<FreshBlock>,
}

/// One block of a fresh message.
#[derive(Debug, Clone, PartialEq)]
pub(in crate::writer) struct FreshBlock {
    pub facts: BlockFacts,
    pub text: Option<[u8; 32]>,
    pub call: Option<CallFacts>,
    /// For a tool result, what it says of its call's outcome.
    pub result: Option<Option<ResultOutcome>>,
}

/// The sessions and messages a part names: what its rows are written
/// under, and so what a plan of it was made from.
#[derive(Debug, Default)]
pub(in crate::writer) struct PartNames {
    pub sessions: BTreeSet<String>,
    pub messages: Vec<String>,
}

impl PartNames {
    /// The names among these that writing the part changes what a plan
    /// read of. A part that states only events writes nothing a plan reads
    /// of their sessions: an event's own ID and the message it follows are
    /// remembered among the messages.
    pub(in crate::writer) fn written(mut self, part: &super::ParsePart) -> Self {
        let output = &part.output;
        let only_events = output.messages.is_empty()
            && output.links.is_empty()
            && output.prefix_copies.is_empty()
            && output.prefix_members.is_empty()
            && output.background.is_empty()
            && output
                .sessions
                .iter()
                .all(|session| session.aliases.is_empty());
        if only_events {
            self.sessions.clear();
        }
        self
    }

    pub(in crate::writer) fn of(part: &super::ParsePart) -> Self {
        let mut names = Self::default();
        let output = &part.output;
        for session in &output.sessions {
            names.sessions.insert(session.id.to_string());
            names
                .sessions
                .extend(session.aliases.iter().map(ToString::to_string));
        }
        for row in &output.messages {
            let id = row.message.id.to_string();
            names.sessions.insert(row.message.session.to_string());
            names.sessions.extend(message_session(&id));
            if let Some(parent) = &row.message.parent {
                names.sessions.extend(message_session(&parent.to_string()));
            }
            let origin = row.message.session.origin().as_str();
            for block in &row.message.blocks {
                if let Block::ToolCall {
                    call_id: Some(call),
                    ..
                }
                | Block::ToolResult {
                    call_id: Some(call),
                    ..
                } = block
                {
                    names
                        .sessions
                        .extend(message_session(&format!("{origin}:{call}")));
                }
            }
            names.messages.push(id);
        }
        for (index, event) in output.events.iter().enumerate() {
            names
                .sessions
                .extend(event.session.as_ref().map(ToString::to_string));
            if let Some(after) = &event.after {
                names.messages.push(after.to_string());
            }
            // An event's ID, under a name no message has.
            let id = output.event_ids.get(&index).or_else(|| {
                part.prepared
                    .events
                    .get(index)
                    .map(|event| &event.content_id)
            });
            if let Some(id) = id {
                names.messages.push(event_name(id));
            }
        }
        for link in &output.links {
            names.sessions.insert(link.parent.to_string());
            names.sessions.insert(link.child.to_string());
        }
        for prefix in &output.prefix_copies {
            names.sessions.insert(prefix.parent.to_string());
            names.sessions.insert(prefix.child.to_string());
        }
        for member in &output.prefix_members {
            names.sessions.insert(member.parent.to_string());
            names.sessions.insert(member.child.to_string());
            names.messages.push(member.message.to_string());
        }
        for update in &output.background {
            names.sessions.insert(update.session.to_string());
        }
        names
    }
}

thread_local! {
    /// The planning thread's read connection and the file it opened.
    static READ: std::cell::RefCell<Option<((u64, u64), Connection)>> =
        const { std::cell::RefCell::new(None) };
}

/// Runs `read` on this thread's connection to the index the writer updates.
fn with_read<T>(
    writer: &super::WriterQueue,
    read: impl FnOnce(&Connection) -> Result<T>,
) -> Result<T> {
    let files = writer.files()?;
    READ.with(|held| {
        let mut held = held.borrow_mut();
        if !matches!(&*held, Some((opened, _)) if *opened == files.identity) {
            let conn = writer.location.open_index_connection(&files.path)?;
            conn.pragma_update(None, "query_only", true)?;
            *held = Some((files.identity, conn));
        }
        let (_, conn) = held.as_ref().expect("opened above");
        read(conn)
    })
}

/// Plans the parts of a batch that have no plan yet against one read of
/// the index and keeps each plan on its part. It runs on the thread that
/// hands the batch to the writer, once the batch's rows are prepared and
/// its attachment references settled: a plan holds where each block lies
/// in the content as it will be stored.
pub(in crate::writer) fn plan_batch(
    writer: &super::WriterQueue,
    batch: &mut super::Batch,
) -> Result<()> {
    if !batch.parse.iter().any(|part| {
        part.planned.is_none()
            && part.prepared.released
            && !(part.output.messages.is_empty() && part.output.events.is_empty())
    }) {
        return Ok(());
    }
    crate::fault::check("plan.part", &batch.input.id)?;
    let chain = match batch.change {
        crate::Change::Reparse { chain }
        | crate::Change::Observed { chain, .. }
        | crate::Change::Shorter { chain } => Some(chain),
        _ => None,
    };
    with_read(writer, |conn| {
        let tx = conn.unchecked_transaction()?;
        let read = PlanRead::of(&tx)?;
        for part in &mut batch.parse {
            if part.planned.is_none() {
                part.planned = plan(&tx, &read, &batch.input, chain, part, None)?.map(Arc::new);
            }
        }
        Ok(())
    })
}

/// The name an event's ID is remembered under, among message IDs.
pub(in crate::writer) fn event_name(id: &str) -> String {
    format!("\0event {id}")
}

/// Plans one part against `conn`: a worker's read of the index, or the
/// writer's transaction before it writes the part's rows.
pub(in crate::writer) fn plan(
    conn: &Connection,
    read: &PlanRead,
    input: &super::InputKey,
    chain: Option<i64>,
    part: &super::ParsePart,
    replaced: Option<&BTreeMap<(String, String), ChangedMessage>>,
) -> Result<Option<PartPlan>> {
    if !part.prepared.released || (part.output.messages.is_empty() && part.output.events.is_empty())
    {
        return Ok(None);
    }
    let mut plan = PartPlan {
        read: read.clone(),
        route: input.route,
        chain,
        session_rows: Vec::new(),
        texts: stored_texts(conn, part)?,
        fresh: Vec::new(),
        shared_content: HashMap::new(),
        repacked: HashMap::new(),
        sessions: HashMap::new(),
        fresh_events: Vec::new(),
        followed: HashMap::new(),
    };
    if let Some(replaced) = replaced {
        let mut reader = crate::content::Reader::with_group_cache();
        for (index, row) in part.output.messages.iter().enumerate() {
            let key = (row.message.session.to_string(), row.message.id.to_string());
            let prior = replaced.get(&key).and_then(|change| change.previous);
            if let Some(prior) = prior
                && let Some(content) = matching_content(conn, &mut reader, part, index, [prior])?
            {
                plan.shared_content.insert(index, content);
            }
        }
    }
    if composed_alone(conn, input, chain, part, &mut plan)? {
        let mut plain = PlainSessions {
            identities: Identities::new(conn),
            known: HashMap::new(),
        };
        fresh_messages(conn, input, part, &mut plan, &mut plain)?;
        if replaced.is_none() {
            fresh_events(conn, part, &mut plan, &mut plain)?;
        }
    }
    repack_shared_content(part, &mut plan)?;
    Ok(Some(plan))
}

fn repack_shared_content(part: &super::ParsePart, plan: &mut PartPlan) -> Result<()> {
    if plan.shared_content.is_empty() {
        return Ok(());
    }
    let mut kept: HashSet<usize> = part
        .prepared
        .events
        .iter()
        .map(|event| event.content.group)
        .collect();
    let mut omitted: HashMap<usize, Vec<std::ops::Range<u64>>> = HashMap::new();
    for (index, value) in part.prepared.messages.iter().enumerate() {
        let piece = value.content;
        if plan.shared_content.contains_key(&index) {
            omitted
                .entry(piece.group)
                .or_default()
                .push(piece.start..piece.start + piece.length);
        } else {
            kept.insert(piece.group);
        }
    }
    for (group, ranges) in omitted {
        if kept.contains(&group) {
            let repacked =
                crate::content::RepackedGroup::new(part.prepared.content.get(group)?, ranges)?;
            plan.repacked.insert(group, repacked);
        }
    }
    Ok(())
}

fn matching_content(
    conn: &Connection,
    reader: &mut crate::content::Reader,
    part: &super::ParsePart,
    index: usize,
    candidates: impl IntoIterator<Item = ([u8; 32], crate::content::ContentRange)>,
) -> Result<Option<crate::content::ContentRange>> {
    let incoming = &part.prepared.messages[index];
    if !incoming.has_all_blocks() || part.output.stored_fields.contains_key(&index) {
        return Ok(None);
    }
    let mut packed = None;
    for (hash, content) in candidates {
        if hash != incoming.hash
            || u64::try_from(content.length).ok() != Some(incoming.content.length)
        {
            continue;
        }
        if packed.is_none() {
            packed = Some(part.prepared.content.read(incoming.content)?);
        }
        // Version equality alone does not establish packed-byte equality.
        // Some packs contain source-local references.
        if reader.bytes(conn, content)? == packed.as_deref().expect("decoded incoming value") {
            return Ok(Some(content));
        }
    }
    Ok(None)
}

/// Keys listed per statement: a statement's list is one JSON parameter.
const KEYS_PER_QUERY: usize = 10_000;

/// The rows of `sql` for `keys`, which it takes as the JSON list `?1`,
/// with `session` as `?2` when the statement is about one session.
fn for_keys<T>(
    conn: &Connection,
    sql: &str,
    keys: &[String],
    session: Option<&dyn rusqlite::ToSql>,
    mut row: impl FnMut(&rusqlite::Row<'_>) -> rusqlite::Result<T>,
) -> Result<Vec<T>> {
    let mut found = Vec::new();
    for chunk in keys.chunks(KEYS_PER_QUERY) {
        let list = serde_json::to_string(chunk)?;
        let mut statement = conn.prepare_cached(sql)?;
        let mut rows = match session {
            Some(session) => statement.query(params![list, session])?,
            None => statement.query(params![list])?,
        };
        while let Some(found_row) = rows.next()? {
            found.push(row(found_row)?);
        }
    }
    Ok(found)
}

/// The part's texts the index holds, by hash: those a thread that only
/// reads can find ([`crate::row_keys::find_merged`]). The writer looks for
/// the rest when it writes the part.
fn stored_texts(conn: &Connection, part: &super::ParsePart) -> Result<HashMap<[u8; 32], i64>> {
    let hashes: Vec<[u8; 32]> = part.prepared.texts.hashes().copied().collect();
    crate::row_keys::find_merged(conn, crate::row_keys::Keyed::Text, &hashes)
}

/// Which sessions are shown under their own ID and show no copy, as one
/// read found them.
struct PlainSessions<'c> {
    identities: Identities<'c>,
    known: HashMap<String, bool>,
}

impl PlainSessions<'_> {
    fn is(&mut self, session: &str) -> Result<bool> {
        if let Some(plain) = self.known.get(session) {
            return Ok(*plain);
        }
        let plain = self.identities.session(session)? == session
            && self.identities.copies(session)?.is_empty();
        self.known.insert(session.to_owned(), plain);
        Ok(plain)
    }
}

/// Whether rows of `part` may be composed from its own parse alone, as far
/// as its sessions' names and its input's chains decide; records the chain
/// the plan is for.
fn composed_alone(
    conn: &Connection,
    input: &super::InputKey,
    chain: Option<i64>,
    part: &super::ParsePart,
    plan: &mut PartPlan,
) -> Result<bool> {
    // A session that records the IDs of its copies changes which session
    // every one of those IDs names: composition from the parses present
    // decides it.
    if part
        .output
        .sessions
        .iter()
        .any(|session| !session.aliases.is_empty())
    {
        return Ok(false);
    }
    let own_pk: Option<i64> = conn
        .prepare_cached("SELECT pk FROM input_key WHERE id=?1")?
        .query_row([&input.id], |row| row.get(0))
        .optional()?;
    // The input's other chains decide which of its content-named messages
    // are held, and a chain its input has a newer parsed chain than is not
    // the input's latest parse: only a part of the input's one chain, or of
    // the first chain of an input that has none, is composed alone. A part
    // that appends without naming its chain continues the one there is.
    if let Some(pk) = own_pk {
        let chains: Vec<i64> = conn
            .prepare_cached("SELECT chain FROM parse_state WHERE input_pk=?1")?
            .query_map([pk], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        plan.chain = match (chain, chains.as_slice()) {
            (Some(chain), []) => Some(chain),
            (Some(chain), [only]) if *only == chain => Some(chain),
            (None, []) if part.start == 0 => None,
            (None, [only]) if part.start > 0 => Some(*only),
            _ => return Ok(false),
        };
    }
    Ok(true)
}

/// The events of `part` only it states, in sessions shown under their own
/// names, with the place of each stored message one of them follows.
fn fresh_events(
    conn: &Connection,
    part: &super::ParsePart,
    plan: &mut PartPlan,
    plain: &mut PlainSessions<'_>,
) -> Result<()> {
    let mut named = Vec::new();
    for (index, event) in part.output.events.iter().enumerate() {
        // An event about its input is named by its chain, which a plan made
        // before the bytes are stored does not know; an imported event keeps
        // the sources its earlier statements gave.
        if event.session.is_none() || part.output.imported_events.contains_key(&index) {
            continue;
        }
        let id = match part.output.event_ids.get(&index) {
            Some(id) => id.clone(),
            None => part.prepared.events[index].content_id.clone(),
        };
        named.push((index, id));
    }
    if named.is_empty() {
        return Ok(());
    }
    let ids: Vec<String> = named.iter().map(|(_, id)| id.clone()).collect();
    let mut times = HashMap::<&str, usize>::new();
    for id in &ids {
        *times.entry(id).or_default() += 1;
    }
    // An event some parse states, or one still shown: a chain being
    // replaced has lost its parse rows while its events still show theirs,
    // until the replacement ends and compares them.
    let wanted: Vec<&[u8]> = ids.iter().map(String::as_bytes).collect();
    let mut taken = HashSet::<String>::new();
    for kind in [
        crate::row_keys::Keyed::EventParse,
        crate::row_keys::Keyed::Event,
    ] {
        taken.extend(
            crate::row_keys::read(conn, kind, &wanted)?
                .into_keys()
                .filter_map(|id| String::from_utf8(id).ok()),
        );
    }
    let fresh_messages: HashSet<&str> = plan.fresh.iter().map(|m| m.id.as_str()).collect();
    let mut followed = BTreeSet::new();
    for (index, id) in &named {
        if times[id.as_str()] > 1 || taken.contains(id) {
            continue;
        }
        let event = &part.output.events[*index];
        let after = event.after.as_ref().map(ToString::to_string);
        let mut sessions: Vec<String> = event.session.iter().map(ToString::to_string).collect();
        sessions.extend(after.as_deref().and_then(message_session));
        let mut renamed = false;
        for session in &sessions {
            renamed |= !plain.is(session)?;
        }
        if renamed {
            continue;
        }
        if let Some(after) = after
            && !fresh_messages.contains(after.as_str())
        {
            followed.insert(after);
        }
        plan.fresh_events.push((*index, id.clone()));
    }
    let followed: Vec<String> = followed.into_iter().collect();
    plan.followed.extend(for_keys(
        conn,
        "SELECT id, session_order FROM message WHERE id IN (SELECT value FROM json_each(?1))",
        &followed,
        None,
        |row| Ok((row.get::<_, String>(0)?, row.get::<_, Vec<u8>>(1)?)),
    )?);
    Ok(())
}

/// Composes the messages of `part` that their own parse alone composes
/// and reads what their sessions hold for them.
fn fresh_messages(
    conn: &Connection,
    input: &super::InputKey,
    part: &super::ParsePart,
    plan: &mut PartPlan,
    plain: &mut PlainSessions<'_>,
) -> Result<()> {
    if part.output.messages.is_empty() {
        return Ok(());
    }
    let ids: Vec<String> = part
        .output
        .messages
        .iter()
        .map(|row| row.message.id.to_string())
        .collect();
    let mut times = HashMap::<&str, usize>::new();
    for id in &ids {
        *times.entry(id).or_default() += 1;
    }
    let mut claims: HashMap<String, Vec<([u8; 32], crate::content::ContentRange)>> = HashMap::new();
    for (id, hash, content) in for_keys(
        conn,
        "SELECT message_id,hash,content_group,content_start,content_length FROM message_parse
         WHERE message_id IN (SELECT value FROM json_each(?1))",
        &ids,
        None,
        |row| {
            Ok((
                row.get(0)?,
                row.get(1)?,
                crate::content::ContentRange {
                    group: row.get(2)?,
                    start: row.get(3)?,
                    length: row.get(4)?,
                },
            ))
        },
    )? {
        claims.entry(id).or_default().push((hash, content));
    }
    let mut taken: HashSet<String> = claims.keys().cloned().collect();
    // An event that arrived before the message it follows is placed again
    // when the message arrives.
    taken.extend(for_keys(
        conn,
        "SELECT DISTINCT after_message_id FROM event
         WHERE after_message_id IN (SELECT value FROM json_each(?1))",
        &ids,
        None,
        |row| row.get::<_, String>(0),
    )?);
    let background: HashSet<(String, &str)> = part
        .output
        .background
        .iter()
        .filter_map(|update| Some((update.session.to_string(), update.call_id.as_deref()?)))
        .collect();
    // Plans list fresh messages in part order. Each row here came entirely
    // from this part. Check eligibility against this read before sharing it.
    let mut previous = part
        .planned
        .as_ref()
        .filter(|plan| plan.route == input.route)
        .into_iter()
        .flat_map(|plan| &plan.fresh)
        .peekable();
    let mut reused = 0;
    let mut content_reader = crate::content::Reader::default();
    for (index, row) in part.output.messages.iter().enumerate() {
        let id = &ids[index];
        if !plan.shared_content.contains_key(&index)
            && let Some(candidates) = claims.get(id)
            && let Some(content) = matching_content(
                conn,
                &mut content_reader,
                part,
                index,
                candidates.iter().copied(),
            )?
        {
            plan.shared_content.insert(index, content);
        }
        if times[id.as_str()] > 1 || taken.contains(id) {
            continue;
        }
        let session = row.message.session.to_string();
        let origin = row.message.session.origin().as_str();
        let parent = row.message.parent.as_ref().map(ToString::to_string);
        let mut named = vec![session.clone()];
        named.extend(message_session(id));
        named.extend(parent.as_deref().and_then(message_session));
        for block in &row.message.blocks {
            if let Block::ToolCall {
                call_id: Some(call),
                ..
            }
            | Block::ToolResult {
                call_id: Some(call),
                ..
            } = block
            {
                named.extend(message_session(&format!("{origin}:{call}")));
            }
        }
        let mut renamed = false;
        for session in &named {
            renamed |= !plain.is(session)?;
        }
        if renamed {
            continue;
        }
        while previous.next_if(|message| message.index < index).is_some() {}
        if let Some(message) = previous.next_if(|message| message.index == index) {
            plan.fresh.push(Arc::clone(message));
            reused += 1;
            continue;
        }
        let prepared = &part.prepared.messages[index];
        // A parse holding some of its version's blocks shows the blocks
        // other parses of the version hold.
        if !prepared.has_all_blocks() {
            continue;
        }
        let decoded;
        let decoded_texts;
        let (message, texts) = if part
            .output
            .stored_fields
            .get(&index)
            .is_some_and(|fields| !fields.is_empty())
        {
            // Values left in source bytes are encoded as references. Use
            // those stored values when they supply fields for shown rows.
            let (mut value, _) = part
                .prepared
                .content
                .with_piece(prepared.content, |bytes| {
                    crate::encoding::read_message_content(bytes, true)
                })?;
            for (block, stated) in value.blocks.iter_mut().zip(&row.message.blocks) {
                if let Some(text) = crate::encoding::block_text(stated) {
                    crate::encoding::restore_text(block, text.to_owned());
                }
            }
            decoded = value;
            decoded_texts = crate::encoding::text_hashes(&decoded.blocks);
            (&decoded, &decoded_texts)
        } else {
            (&row.message, &prepared.texts)
        };
        if prepared.pieces.len() != message.blocks.len() {
            continue;
        }
        let route = row.route(input.route);
        let columns = session_rows::message_columns(
            message,
            session_rows::MainRouteParse {
                session_pk: 0,
                order: &[],
                input_pk: 0,
                chain: 0,
                source_message_id: None,
                in_progress: FinishState::of(&row.message, route) == FinishState::InProgress,
                time: prepared.time.clone(),
                version: &prepared.hash,
                original_blocks: None,
                words: text_words(message),
            },
        )?;
        let at = message.at.map(Timestamp::unix_ms);
        let blocks = message
            .blocks
            .iter()
            .zip(texts.iter().copied())
            .map(|(block, text)| FreshBlock {
                facts: session_rows::block_facts(block),
                text,
                call: session_rows::call_facts(block),
                result: matches!(block, Block::ToolResult { .. }).then(|| ResultOutcome::of(block)),
            })
            .collect();
        plan.fresh.push(Arc::new(FreshMessage {
            index,
            id: id.clone(),
            session,
            parent,
            at,
            columns,
            blocks,
        }));
    }
    if reused > 0 {
        super::record::reused_planned_messages(reused);
    }
    session_facts(conn, plan, &background)
}

/// Reads, for each session the fresh messages are in, the stored rows
/// their calls and parents meet.
fn session_facts(
    conn: &Connection,
    plan: &mut PartPlan,
    background: &HashSet<(String, &str)>,
) -> Result<()> {
    let mut calls = HashMap::<&str, BTreeSet<String>>::new();
    let mut parents = HashMap::<&str, BTreeSet<String>>::new();
    let mut fresh = HashMap::<&str, HashSet<&str>>::new();
    for message in &plan.fresh {
        let session = message.session.as_str();
        fresh.entry(session).or_default().insert(&message.id);
        calls.entry(session).or_default().extend(
            message
                .blocks
                .iter()
                .filter_map(|block| block.facts.call_id.clone()),
        );
        parents
            .entry(session)
            .or_default()
            .extend(message.parent.clone());
    }
    let mut facts = HashMap::new();
    for (session, calls) in calls {
        let mut found = SessionFacts::default();
        let calls: Vec<String> = calls.into_iter().collect();
        found.open_calls.extend(
            background
                .iter()
                .filter(|(stated, _)| stated == session)
                .map(|(_, call)| (*call).to_owned()),
        );
        found.open_calls.extend(for_keys(
            conn,
            "SELECT DISTINCT call_id FROM background_outcome
             WHERE session_id=?2 AND call_id IN (SELECT value FROM json_each(?1))",
            &calls,
            Some(&session),
            |row| row.get::<_, String>(0),
        )?);
        let pk: Option<i64> = conn
            .prepare_cached("SELECT pk FROM session WHERE id=?1")?
            .query_row([session], |row| row.get(0))
            .optional()?;
        if let Some(pk) = pk {
            plan.session_rows.push(pk);
            found.open_calls.extend(for_keys(
                conn,
                "SELECT DISTINCT call_id FROM block
                 WHERE session_pk=?2 AND call_id IN (SELECT value FROM json_each(?1))",
                &calls,
                Some(&pk),
                |row| row.get::<_, String>(0),
            )?);
            let stated: Vec<String> = parents[session].iter().cloned().collect();
            found.replies.extend(for_keys(
                conn,
                "SELECT parent_id, count(*) FROM message INDEXED BY message_parent
                 WHERE session_pk=?2 AND parent_id IN (SELECT value FROM json_each(?1))
                   AND duplicate_of IS NULL GROUP BY parent_id",
                &stated,
                Some(&pk),
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?)),
            )?);
            let stored: Vec<String> = stated
                .into_iter()
                .filter(|parent| !fresh[session].contains(parent.as_str()))
                .collect();
            found.parents.extend(for_keys(
                conn,
                "SELECT id, session_order FROM message
                 WHERE session_pk=?2 AND id IN (SELECT value FROM json_each(?1))",
                &stored,
                Some(&pk),
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, Vec<u8>>(1)?)),
            )?);
        }
        facts.insert(session.to_owned(), found);
    }
    plan.sessions = facts;
    Ok(())
}

/// The names one transaction wrote, kept until it commits.
#[derive(Debug, Default)]
pub(crate) struct TxWrites {
    pub sessions: HashSet<String>,
    pub messages: HashSet<String>,
    /// Inputs that gained or lost a parsed chain, with the chain; an input
    /// more than one chain of which did has none named.
    pub inputs: HashMap<String, Option<i64>>,
    /// Texts no parse holds any more left with the transaction: a plan
    /// that found one of them stored names a row that is gone.
    pub texts_removed: bool,
}

impl TxWrites {
    pub(in crate::writer) fn record(&mut self, names: PartNames) {
        self.sessions.extend(names.sessions);
        self.messages.extend(names.messages);
    }

    /// Records that `chain` of `input` gained or lost its parse state: the
    /// input's set of parsed chains, which a plan of any part of it read,
    /// has changed.
    pub(in crate::writer) fn chain_changed(&mut self, input: &str, chain: i64) {
        self.inputs
            .entry(input.to_owned())
            .and_modify(|held| {
                if *held != Some(chain) {
                    *held = None;
                }
            })
            .or_insert(Some(chain));
    }
}

/// Names kept for a plan to be checked against, at most: beyond it the
/// oldest commits' names are dropped and plans read before them are made
/// again.
const NAMES_KEPT: usize = 2_000_000;

/// What the writer's transactions wrote since `floor`, by the commit that
/// last wrote each name: what a plan read at an earlier commit could not
/// have seen.
#[derive(Debug, Default, Clone)]
pub(crate) struct RecentWrites {
    instance: Option<String>,
    /// Commits at or below this are not remembered: a plan read before it
    /// is not known to be current.
    floor: i64,
    /// Everything remembered is to be dropped at the next commit: rows
    /// changed in a transaction that did not record its names.
    forgotten: bool,
    texts_removed: i64,
    sessions: HashMap<Arc<str>, i64>,
    messages: HashMap<Arc<str>, i64>,
    /// Inputs that gained or lost a parsed chain: the chain (none when
    /// more than one did) and the last commit that changed one.
    inputs: HashMap<String, (Option<i64>, i64)>,
    session_rows: HashMap<i64, i64>,
    /// Session rows changed outside a parse transaction, taken as changed
    /// by the next one.
    rows_changed: Vec<i64>,
    commits: VecDeque<CommitNames>,
    kept: usize,
}

/// The names one commit wrote, kept in commit order so the oldest can be
/// dropped.
#[derive(Debug, Clone)]
struct CommitNames {
    commit: i64,
    sessions: Vec<Arc<str>>,
    messages: Vec<Arc<str>>,
}

impl RecentWrites {
    /// Nothing remembered yet: only plans read from now on can be taken.
    pub(in crate::writer) fn start(index: &Connection) -> Result<Self> {
        let read = PlanRead::of(index)?;
        Ok(Self {
            instance: read.instance,
            floor: read.commit,
            ..Self::default()
        })
    }

    /// Whether nothing `plan` was made from has been written since its
    /// read, by the commits remembered or by the transaction being formed.
    pub(in crate::writer) fn current(
        &self,
        plan: &PartPlan,
        names: &PartNames,
        tx: &TxWrites,
        (input, chain): (&str, i64),
    ) -> bool {
        let read = plan.read.commit;
        // A plan reads which chains of its input are parsed: only the one
        // it is written to may have become so since.
        let other_chain = |changed: &Option<i64>| *changed != Some(chain);
        if tx.inputs.get(input).is_some_and(other_chain)
            || self
                .inputs
                .get(input)
                .is_some_and(|(changed, at)| *at > read && other_chain(changed))
        {
            return false;
        }
        if self.forgotten
            || plan.read.instance != self.instance
            || read < self.floor
            || self.texts_removed > read
            || tx.texts_removed
        {
            return false;
        }
        let after = |at: Option<&i64>| at.is_some_and(|at| *at > read);
        !names.sessions.iter().any(|session| {
            tx.sessions.contains(session) || after(self.sessions.get(session.as_str()))
        }) && !names.messages.iter().any(|message| {
            tx.messages.contains(message) || after(self.messages.get(message.as_str()))
        }) && !plan
            .session_rows
            .iter()
            .any(|row| self.rows_changed.contains(row) || after(self.session_rows.get(row)))
    }

    /// Takes in what the transaction committed as `commit` wrote.
    pub(in crate::writer) fn committed(&mut self, commit: i64, tx: TxWrites) {
        if self.forgotten {
            *self = Self {
                instance: self.instance.take(),
                floor: commit,
                ..Self::default()
            };
            return;
        }
        if tx.texts_removed {
            self.texts_removed = commit;
        }
        for row in self.rows_changed.drain(..) {
            self.session_rows.insert(row, commit);
        }
        let share = |names: HashSet<String>, held: &mut HashMap<Arc<str>, i64>| {
            names
                .into_iter()
                .map(|name| {
                    let name: Arc<str> = name.into();
                    held.insert(Arc::clone(&name), commit);
                    name
                })
                .collect::<Vec<_>>()
        };
        for (input, chain) in tx.inputs {
            self.inputs
                .entry(input)
                .and_modify(|held| {
                    *held = (if held.0 == chain { chain } else { None }, commit);
                })
                .or_insert((chain, commit));
        }
        let sessions = share(tx.sessions, &mut self.sessions);
        let messages = share(tx.messages, &mut self.messages);
        self.kept += sessions.len() + messages.len();
        self.commits.push_back(CommitNames {
            commit,
            sessions,
            messages,
        });
        while self.kept > NAMES_KEPT {
            let Some(dropped) = self.commits.pop_front() else {
                break;
            };
            self.kept -= dropped.sessions.len() + dropped.messages.len();
            self.floor = dropped.commit;
            for name in dropped.sessions {
                if self.sessions.get(&name) == Some(&dropped.commit) {
                    self.sessions.remove(&name);
                }
            }
            for name in dropped.messages {
                if self.messages.get(&name) == Some(&dropped.commit) {
                    self.messages.remove(&name);
                }
            }
        }
    }

    /// Session rows a transaction other than a parse transaction changed
    /// (their summaries).
    pub(in crate::writer) fn rows_changed(&mut self, rows: impl IntoIterator<Item = i64>) {
        self.rows_changed.extend(rows);
    }

    /// A transaction changed rows without recording their names (a group
    /// recompute): no plan read before the next commit is taken.
    pub(in crate::writer) fn forget(&mut self) {
        self.forgotten = true;
    }
}
