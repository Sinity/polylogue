//! The session rows (session, message, message_route, block, tool_call,
//! event, link, document) computed from the parses present
//! (docs/architecture.md, composition). Message and event projections
//! select the originating statement ([`messages`], [`events`]). A transaction
//! collects what its parses changed ([`ChangedNames`]); before it commits, the session rows of
//! those things are reduced using the rules of [`polylogue_model::statement`] and
//! written where they differ. Each shown row is a function of the
//! statements present, so it does not depend on the order or
//! division of the steps that brought them. Names stay as the source wrote
//! them: a message's parent and a link's ends are joined when read, a tool
//! result is joined to its call by call ID within the session, and an event
//! names the message it follows by ID.
use super::identity::Identities;
use super::parses::{self, ChangedNames};
use super::statements::{Restated, statement_session};
#[cfg(test)]
use super::statements::{StatementKind, replacement_reads};
use super::*;
use crate::change_summary::ChangeSummary;
use crate::row::{Columns as _, Rows as _};
use polylogue_model::read::BlockMetrics;
use polylogue_model::statement as compose;
use polylogue_model::{
    CallOutcome, FieldGroup, FinishState, MessageId, Route, SessionKind, UnknownReason,
};
use rusqlite::types::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};

mod events;
pub(super) mod fill;
mod insert;
mod links;
pub(super) mod messages;
pub(crate) use events::event_parses;
#[cfg(test)]
pub(crate) use events::set_events_per_page;
pub(in crate::writer) use events::{
    are_stored as events_are_stored, withdraw_unrestated as withdraw_unrestated_events,
    write as write_events,
};
pub(in crate::writer) use insert::{Dependents, NewBlock, NewMessage, write_messages};
#[cfg(test)]
pub(crate) use messages::statements_of as message_statements;
pub(crate) use messages::{ChangedMessage, MessageStatement};
pub(in crate::writer) use messages::{
    OrderChanges, PreparedValues, are_stored as messages_are_stored, fold_order,
    keys as message_keys, validate_sparse, withdraw_unrestated as withdraw_unrestated_messages,
    write as write_messages_of_step,
};
#[cfg(test)]
pub(crate) use {
    events::statement_reads as event_statement_reads,
    messages::statement_reads as message_statement_reads,
};

/// Whether any event statement names the stated session `?1`.
pub(crate) const SESSION_STATED_BY_AN_EVENT: &str =
    "SELECT EXISTS(SELECT 1 FROM event_parse WHERE session_id=?1)";

/// Whether a parse states the session `?1` or a message of it.
pub(crate) const SESSION_STATED_WITH_A_TRANSCRIPT: &str =
    "SELECT EXISTS(SELECT 1 FROM session_parse WHERE session_id=?1)
         OR EXISTS(SELECT 1 FROM message_parse WHERE session_id=?1)";

// A session with no statements of its own can still show copies. Probe
// its rows directly, even when the archive holds many unrelated copies.
const SESSION_SHOWS_COPY: &str = "SELECT EXISTS(SELECT 1 FROM message INDEXED BY message_session
                   WHERE session_pk=?1 AND copy_of IS NOT NULL)";

// The partial index is ordered by origin, then by session. Share one
// pass across affected links. Direct comparisons cost less than building
// and probing a membership table for a single link.
fn visit_copy_origins(
    tx: &Connection,
    endpoints: &[i64],
    mut visit: impl FnMut(String),
) -> Result<()> {
    let mut read = |sql: &str, args: &[&dyn rusqlite::ToSql]| -> Result<()> {
        let mut statement = tx.prepare_cached(sql)?;
        let mut rows = statement.query(args)?;
        while let Some(row) = rows.next()? {
            visit(row.get(0)?);
        }
        Ok(())
    };
    match endpoints {
        [] => Ok(()),
        [id] => read(
            "SELECT DISTINCT copy_of FROM message INDEXED BY message_copy
                      WHERE copy_of IS NOT NULL AND session_pk=?1",
            params![id],
        ),
        [left, right] => read(
            "SELECT DISTINCT copy_of FROM message INDEXED BY message_copy
                      WHERE copy_of IS NOT NULL AND session_pk IN (?1,?2)",
            params![left, right],
        ),
        _ => read(
            "SELECT DISTINCT copy_of FROM message INDEXED BY message_copy
                   WHERE copy_of IS NOT NULL AND session_pk IN (SELECT value FROM json_each(?1))",
            params![serde_json::to_string(endpoints)?],
        ),
    }
}

/// Which messages can read a changed fact, in increasing order of scope.
/// A statement in another session can supply a parent only if it resolves there.
/// Comparing several parents within one session also reads raw ancestry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum MessageScope {
    Membership,
    Ancestry,
    Whole,
}

/// What composition writes with.
pub(crate) struct Context<'a> {
    pub tx: &'a Connection,
    pub counter: i64,
    pub changes: &'a ChangeSummary,
}

/// Block facts and the header survive preparation. The header supplies
/// authorship and pricing and may contain arbitrary nested provider data,
/// so it is charged by a multiple of its stored length.
#[derive(Debug, Clone)]
pub(in crate::writer) struct MeasuredBlocks {
    blocks: Vec<Block>,
    words: i64,
    metrics: Vec<BlockMetrics>,
    /// The fields its stored piece holds before its blocks; `None` when
    /// measured from stored blocks, whose header is read with them.
    header: Option<Box<Message>>,
    charge: usize,
}

impl MeasuredBlocks {
    /// A decoded header holds at most this many times its JSON length.
    const HEADER_EXPANSION: usize = 4;

    pub(in crate::writer) fn prepare(
        blocks: Vec<Block>,
        header: &Message,
        packed: &mut PreparedMessage,
        marked: bool,
        remaining: &mut usize,
    ) -> Option<Box<Self>> {
        // A stored-field marker can change the measured value, and a
        // partial view may gain blocks. Neither can be bound as prepared.
        let limit = *remaining;
        let fields = packed
            .pieces
            .first()
            .map_or(packed.content.length as usize, |piece| piece.start);
        let base = size_of::<Self>()
            + size_of::<Message>()
            + fields * Self::HEADER_EXPANSION
            + blocks.capacity() * size_of::<Block>()
            + packed.pieces.capacity() * size_of::<crate::encoding::BlockPiece>();
        if !marked && packed.has_all_blocks() && base <= limit {
            let mut measured = Self::of(blocks);
            measured.charge += base;
            if measured.charge <= limit {
                *remaining -= measured.charge;
                measured.header = Some(Box::new(Message {
                    blocks: Vec::new(),
                    ..header.clone()
                }));
                return Some(Box::new(measured));
            }
        }
        packed.pieces = Vec::new();
        None
    }

    fn of(mut blocks: Vec<Block>) -> Self {
        let mut words = 0;
        let mut metrics = Vec::with_capacity(blocks.len());
        let mut charge = metrics.capacity() * size_of::<BlockMetrics>();
        for block in &mut blocks {
            if let Some(text) = block.text() {
                words += text.split_whitespace().count() as i64;
            }
            let metric = BlockMetrics::of(block);
            charge += metric.heap_bytes() + Self::strip(block);
            metrics.push(metric);
        }
        Self {
            blocks,
            words,
            metrics,
            header: None,
            charge,
        }
    }

    /// Drop payloads after measurement and charge the allocations kept
    /// for row binding, including spare capacity in provider strings.
    fn strip(block: &mut Block) -> usize {
        let bytes = |s: &Option<String>| s.as_ref().map_or(0, String::capacity);
        match block {
            // Marker identities depend on the selected message ID, which is
            // only known when binding the row. Charge candidate prose until then.
            Block::Text { text } if text.contains("::") => text.capacity(),
            Block::Text { text } => {
                *text = String::new();
                0
            }
            Block::Thinking {
                text,
                summary,
                signature,
                ..
            } => {
                *text = None;
                *summary = None;
                *signature = None;
                0
            }
            Block::ToolCall {
                call_id,
                tool,
                action,
                input,
                written_text,
                command,
                path,
                ..
            } => {
                // Preserve only the inputs needed to bind directory and poll facts.
                let directory =
                    polylogue_model::place::stated_directory(*action, input).map(str::to_owned);
                let poll = is_poll(tool.as_deref(), input).then(|| input["session_id"].take());
                let kept = bytes(&directory);
                *input = directory.map_or(Json::Null, |at| serde_json::json!({"workdir": at}));
                if let Some(id) = poll {
                    input["session_id"] = id;
                    input["chars"] = Json::String(String::new());
                }
                *written_text = None;
                bytes(call_id) + bytes(tool) + bytes(command) + bytes(path) + kept
            }
            Block::ToolResult {
                call_id,
                outcome,
                output,
                data,
                attachments,
                ..
            } => {
                *output = None;
                *data = None;
                *attachments = Vec::new();
                bytes(call_id)
                    + match outcome {
                        ToolOutcome::Error {
                            reason: Some(ErrorReason::Denied(reason)),
                        } => reason.capacity(),
                        _ => 0,
                    }
            }
            Block::Encrypted { ciphertext } => {
                *ciphertext = String::new();
                0
            }
            Block::Other { type_name, data } => {
                *data = Json::Null;
                type_name.capacity()
            }
            Block::Image(a) | Block::File(a) => {
                a.source_id = None;
                bytes(&a.name) + bytes(&a.media_type) + bytes(&a.url)
            }
        }
    }
}

/// Reduce the affected destinations once at the snapshot lock. Returns how
/// many shown message rows changed.
pub(super) fn compose(context: &Context<'_>, touched: ChangedNames) -> Result<u64> {
    let mut work = CompositionWork::new(context);
    #[cfg(any(test, feature = "fixture"))]
    super::counted::WHOLE_SESSIONS.add(touched.whole.len() as u64);
    let result = work.run(touched);
    super::facts::messages_composed(work.composed);
    result?;
    Ok(work.written)
}

/// Either end can be a short branch of a very long session. Walk only
/// the covering index until one end runs out. The origin comparison is
/// symmetric, so only that end needs to fetch statements and probe IDs.
fn smaller_first<'a>(tx: &Connection, child: &'a str, parent: &'a str) -> Result<[&'a str; 2]> {
    const KEYS: &str = "SELECT 1 FROM message_parse WHERE session_id=?1";
    let mut left = tx.prepare_cached(KEYS)?;
    let mut right = tx.prepare_cached(KEYS)?;
    let mut children = left.query([child])?;
    let mut parents = right.query([parent])?;
    while children.next()?.is_some() {
        if parents.next()?.is_none() {
            return Ok([parent, child]);
        }
    }
    Ok([child, parent])
}

/// The row of a shown session, when it has one.
fn session_pk(tx: &Connection, session: &str) -> Result<Option<i64>> {
    tx.scalar_optional("SELECT pk FROM session WHERE id=?1", [session])
}

/// Inserts the row of a session first seen, with its lineage due.
fn insert_session(tx: &Connection, session: &str, counter: i64) -> Result<i64> {
    let id = SessionId::parse(session).map_err(StoreError::internal)?;
    tx.prepare_cached("INSERT INTO session(id,origin,native_id,kind,cwd_json,commit_number,harness,has_transcript,
        message_count,human_prompt_count,human_command_count,word_count,human_word_count,model_word_count,
        thinking_count,compaction_count,tool_call_count,error_count)
        VALUES (?1,?2,?3,'main','[]',?4,NULL,0,0,0,0,0,0,0,0,0,0,0)")?
        .execute(params![session, id.origin().as_str(), id.native().as_str(), counter])?;
    let pk = tx.last_insert_rowid();
    crate::lineage::mark_pending(tx, session)?;
    Ok(pk)
}

/// A parse's content group and its start within the decoded group.
pub(crate) type ContentPlace = (i64, i64);

/// Visit nearby pieces together for any reads still needed. Rows without
/// a location (such as retractions) follow in ID order.
fn in_content_order(rows: BTreeMap<String, ChangedMessage>) -> Vec<String> {
    let mut ordered: Vec<_> = rows.into_iter().collect();
    let place = |row: &ChangedMessage| row.place.unwrap_or((i64::MAX, i64::MAX));
    ordered.sort_unstable_by(|(a, left), (b, right)| (place(left), a).cmp(&(place(right), b)));
    ordered.into_iter().map(|(id, _)| id).collect()
}

/// Source facts are stable while composing one unit: only its shown rows
/// change. Read each chain's and session's facts once for all their items.
#[derive(Default)]
struct ParseFacts {
    recency: HashMap<(i64, i64), i64>,
    newest_complete: HashMap<i64, Option<i64>>,
    export_observed: HashMap<(i64, i64), Option<i64>>,
    kinds: HashMap<(i64, i64), HashMap<String, Option<SessionKind>>>,
    chatgpt_starts: HashMap<(i64, i64, String), Option<Timestamp>>,
    origins: HashMap<i64, String>,
}

impl ParseFacts {
    fn origin(&mut self, tx: &Connection, input: i64) -> Result<&str> {
        Ok(match self.origins.entry(input) {
            std::collections::hash_map::Entry::Occupied(known) => known.into_mut(),
            std::collections::hash_map::Entry::Vacant(unknown) => unknown.insert(
                tx.prepare_cached("SELECT origin FROM input_key WHERE pk=?1")?
                    .query_row([input], |row| row.get(0))?,
            ),
        })
    }

    /// Whether an input is a browser capture, whose repeats of other
    /// sources' turns are marked (`summary::duplicates`).
    fn is_capture(&mut self, tx: &Connection, input: i64) -> Result<bool> {
        Ok(self.origin(tx, input)? == crate::summary::duplicates::CAPTURE)
    }

    /// Whether an input is a retrieved record of a cloud session. The
    /// records of one session repeat its items, each as the item stood when
    /// the record was made.
    fn is_cloud_snapshot(&mut self, tx: &Connection, input: i64) -> Result<bool> {
        Ok(self.origin(tx, input)? == polylogue_sources::cloud_snapshot::ORIGIN)
    }

    fn recency(&mut self, tx: &Connection, input: i64, chain: i64) -> Result<i64> {
        if let Some(&rank) = self.recency.get(&(input, chain)) {
            return Ok(rank);
        }
        // A rewrite back to an earlier chain's bytes continues that chain.
        // Rank by the latest revision the index has taken in, if any.
        let rank = tx
            .prepare_cached(
                "SELECT coalesce(latest_revision, chain) FROM parse_state WHERE input_pk=?1 AND chain=?2",
            )?
            .query_row(params![input, chain], |row| row.get(0))
            .optional()?
            .unwrap_or(chain);
        self.recency.insert((input, chain), rank);
        Ok(rank)
    }

    fn newer_complete(&mut self, tx: &Connection, input: i64, chain: i64) -> Result<bool> {
        let rank = self.recency(tx, input, chain)?;
        let newest = match self.newest_complete.entry(input) {
            std::collections::hash_map::Entry::Occupied(known) => *known.get(),
            std::collections::hash_map::Entry::Vacant(unknown) => *unknown.insert(tx.scalar(
                "SELECT max(coalesce(latest_revision, chain)) FROM parse_state
                 WHERE input_pk=?1 AND state='parsed'",
                [input],
            )?),
        };
        Ok(newest.is_some_and(|newest| newest > rank))
    }

    fn kind(&mut self, tx: &Connection, r: &MessageStatement) -> Result<Option<SessionKind>> {
        let kinds = self.kinds.entry((r.input_pk, r.chain)).or_default();
        if let Some(&kind) = kinds.get(&r.session) {
            return Ok(kind);
        }
        let kind: Option<Option<String>> = tx
            .prepare_cached(
                "SELECT json_extract(session_json,'$.kind') FROM session_parse WHERE input_pk=?1 AND chain=?2 AND session_id=?3",
            )?
            .query_row(params![r.input_pk, r.chain, r.session], |row| row.get(0))
            .optional()?;
        let kind = kind
            .flatten()
            .map(|kind| {
                SessionKind::from_name(&kind)
                    .ok_or_else(|| StoreError::stored(0, "unknown stored session kind"))
            })
            .transpose()?;
        kinds.insert(r.session.clone(), kind);
        Ok(kind)
    }

    /// Keeps each input's parses of an item from its newest chain stating it.
    fn keep_newest_chains<T>(
        &mut self,
        tx: &Connection,
        parses: &mut Vec<T>,
        key: impl Fn(&T) -> (i64, i64),
    ) -> Result<()> {
        if parses.len() < 2 {
            return Ok(());
        }
        let mut newest = BTreeMap::<i64, i64>::new();
        for r in parses.iter() {
            let (input, chain) = key(r);
            let rank = self.recency(tx, input, chain)?;
            let current = newest.entry(input).or_insert(rank);
            *current = (*current).max(rank);
        }
        parses.retain(|r| {
            let (input, chain) = key(r);
            newest.get(&input) == self.recency.get(&(input, chain))
        });
        Ok(())
    }
}

/// Decides what is shown from the stored statements alone: it reads no
/// row composition writes, so it gives the same on the writer inside its
/// transaction and on any connection that sees the same statements.
struct Reducer<'c> {
    conn: &'c Connection,
    ids: Identities<'c>,
    facts: ParseFacts,
    /// The parents each message's statements state, by shown session and
    /// stated ID: statements do not change while a run composes.
    stated_parents: HashMap<(String, String), Vec<String>>,
    prepared: messages::PreparedValues,
    reader: crate::content::Reader,
    /// Whether messages are bound with the entries of their transcript lines.
    with_entries: bool,
}

impl<'c> Reducer<'c> {
    fn new(conn: &'c Connection, with_entries: bool) -> Self {
        Self {
            conn,
            ids: Identities::new(conn),
            facts: ParseFacts::default(),
            stated_parents: HashMap::new(),
            prepared: Default::default(),
            reader: crate::content::Reader::with_group_cache(),
            with_entries,
        }
    }

    /// The ID the message a statement states is shown with: the stated ID
    /// as a row of the statement's session names it
    /// ([`Identities::named_in`]).
    fn shown_message(&mut self, session: &str, id: &str) -> Result<String> {
        let session = self.ids.session(session)?;
        self.ids.named_in(&session, id)
    }
}

const INPUT_CHAINS: &str = "SELECT chain FROM parse_state WHERE input_pk=?1";

struct CompositionWork<'a, 'c> {
    context: &'a Context<'c>,
    reducer: Reducer<'c>,
    /// Session rows by shown ID, created as needed.
    sessions: BTreeMap<String, i64>,
    /// Calls whose pairing with a result is computed again: (session row,
    /// call ID).
    calls: BTreeSet<(i64, String)>,
    /// Displayed IDs of events to recompose when the message they follow moves.
    events: BTreeSet<String>,
    /// Rows of the event page being composed, not yet written.
    new_events: Vec<[Value; 10]>,
    /// Chains to check for other statements of a new message or event.
    input_chains: HashMap<i64, Vec<i64>>,
    /// Texts a cleared block named; those nothing names any more leave.
    released_texts: BTreeSet<i64>,
    /// IDs reached solely by another message's membership or parent edges.
    /// Their own statements have not changed.
    parent_checks: BTreeSet<String>,
    /// Shown IDs whose statement membership moved during composition.
    displaced: Vec<String>,
    /// Messages composed, and shown message rows changed.
    composed: u64,
    written: u64,
}

/// What a tool call block states of its call's row.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct CallFacts {
    poll: bool,
    /// The tool's name; `None` when the source does not give it.
    tool: Option<String>,
    action: &'static str,
    directory: Option<String>,
    command: Option<String>,
    path: Option<String>,
    run_by_script: bool,
    command_norm: Option<String>,
}

fn is_poll(tool: Option<&str>, input: &Json) -> bool {
    tool == Some("write_stdin")
        && input["session_id"].as_i64().is_some()
        && input["chars"].as_str() == Some("")
}

/// The call a block makes, when it is a tool call.
pub(super) fn call_facts(block: &Block) -> Option<CallFacts> {
    let Block::ToolCall {
        tool,
        action,
        input,
        command,
        path,
        run_by_script,
        ..
    } = block
    else {
        return None;
    };
    Some(CallFacts {
        poll: is_poll(tool.as_deref(), input),
        tool: tool.clone(),
        action: action.as_str(),
        directory: polylogue_model::place::stated_directory(*action, input).map(str::to_owned),
        command: command.clone(),
        path: path.clone(),
        run_by_script: *run_by_script,
        // The tool-call derivation's value, written with the row so a
        // first build's derive does not rewrite every shell call.
        command_norm: (*action == ToolAction::Shell)
            .then(|| {
                command
                    .as_deref()
                    .and_then(polylogue_model::command::normalize)
            })
            .flatten(),
    })
}

/// The columns of a block row its value alone decides.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct BlockFacts {
    pub kind: &'static str,
    /// The call ID as the block states it.
    pub call_id: Option<String>,
    /// `blob_hash`, `media_type`, `file_name`, `size`, `url`, `direction`,
    /// `encrypted` and `other_type`.
    pub tail: [Value; 8],
}

pub(super) fn block_facts(block: &Block) -> BlockFacts {
    let (kind, call_id, attachment) = match block {
        Block::Text { .. } => ("text", None, None),
        Block::Thinking { .. } => ("thinking", None, None),
        Block::ToolCall { call_id, .. } => ("tool_call", call_id.as_deref(), None),
        Block::ToolResult { call_id, .. } => ("tool_result", call_id.as_deref(), None),
        Block::Image(a) => ("image", None, Some(a)),
        Block::File(a) => ("file", None, Some(a)),
        Block::Encrypted { .. } | Block::Other { .. } => ("other", None, None),
    };
    let text = |value: Option<&str>| value.map_or(Value::Null, |v| Value::Text(v.to_owned()));
    let named;
    BlockFacts {
        kind,
        call_id: call_id.map(str::to_owned),
        tail: [
            attachment
                .and_then(|a| a.blob)
                .map_or(Value::Null, |h| Value::Blob(h.0.to_vec())),
            text(attachment.and_then(|a| a.media_type.as_deref())),
            text(match block {
                Block::ToolResult { output_file, .. } => {
                    named = output_file
                        .as_deref()
                        .map(|file| crate::output_files::key(&file.session, &file.name));
                    named.as_deref()
                }
                _ => attachment.and_then(|a| a.name.as_deref()),
            }),
            attachment
                .and_then(|a| a.size)
                .and_then(|s| i64::try_from(s).ok())
                .map_or(Value::Null, Value::Integer),
            text(attachment.and_then(|a| a.url.as_deref())),
            attachment.map_or(Value::Null, |a| Value::Text(name(&a.direction))),
            Value::Integer(i64::from(matches!(
                block,
                Block::Thinking { redacted: true, .. } | Block::Encrypted { .. }
            ))),
            match block {
                Block::Other { type_name, .. } => Value::Text(type_name.clone()),
                _ => Value::Null,
            },
        ],
    }
}

impl<'a, 'c> CompositionWork<'a, 'c> {
    fn new(context: &'a Context<'c>) -> Self {
        Self {
            context,
            reducer: Reducer::new(context.tx, context.changes.records_rows()),
            sessions: BTreeMap::new(),
            calls: BTreeSet::new(),
            events: BTreeSet::new(),
            new_events: Vec::new(),
            input_chains: HashMap::new(),
            released_texts: BTreeSet::new(),
            parent_checks: BTreeSet::new(),
            displaced: Vec::new(),
            composed: 0,
            written: 0,
        }
    }
}

impl<'c> CompositionWork<'_, 'c> {
    fn tx(&self) -> &'c Connection {
        self.context.tx
    }

    /// Only a new supplier can be compared just with the winner. If another
    /// chain states this ID, selecting the newest can displace an old source.
    fn other_chain_states(&mut self, sql: &str, input: i64, own: i64, id: &str) -> Result<bool> {
        use std::collections::hash_map::Entry;
        let tx = self.tx();
        let chains = match self.input_chains.entry(input) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(slot) => slot.insert(tx.values(INPUT_CHAINS, [input])?),
        };
        for &chain in chains.iter() {
            if chain != own && tx.prepare_cached(sql)?.exists(params![input, chain, id])? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn run(&mut self, mut touched: ChangedNames) -> Result<()> {
        // A reference names a content or scoped message by the kind its
        // statement declares, so a statement arriving or leaving can rename
        // references other statements make in the session the name is
        // shown in. Only a claimed session's names are ever renamed.
        for session in std::mem::take(&mut touched.named_sessions) {
            if self.reducer.ids.claimed(&session)? {
                let shown = self.reducer.ids.session(&session)?;
                touched.whole.insert(session);
                touched.whole.insert(shown);
            }
        }
        self.screen_message_additions(&mut touched)?;
        self.name_changed_events(&mut touched)?;
        let ChangedNames {
            mut sessions,
            whole,
            messages,
            prepared,
            message_facts,
            events,
            event_rows: _,
            names_without_id: _,
            hook_rows: _,
            named_sessions: _,
            remarked,
            links,
            origin_links,
            documents,
            event_additions,
            message_additions: _,
            calls,
            order: _,
            released_texts,
            released_groups,
            replaced: _,
            counter: _,
            storing: _,
            // Composed with each chain (`rows::Pending::finish_chains`).
            directories: _,
        } = touched;
        self.reducer.prepared = prepared;
        self.released_texts = released_texts;
        // Sessions composed whole, by the names given when each was named
        // and by the sessions those names are shown as now: every message,
        // event and link stated under their names, and every row they show
        // now, is composed from the statements present, each composed
        // message's calls are paired again, and every summary of the
        // session starts again from its first row.
        let mut whole_sessions = BTreeSet::new();
        for stated in &whole {
            whole_sessions.insert(stated.clone());
            whole_sessions.insert(self.reducer.ids.session(stated)?);
        }
        let mut message_ids = BTreeMap::<String, ChangedMessage>::new();
        for (message, change) in messages {
            // A stated ID is shown as itself or, for a copy's statement of
            // it, under the ID it has in the session that records the copy.
            for shown in [self.reducer.ids.message(&message)?, message] {
                message_ids.entry(shown).or_default().merge(change);
            }
        }
        let tx = self.tx();
        // A link names which of two conversations is the origin of a message
        // both state with different content: compose those messages again
        // when such a link appears or leaves. A message stated while the
        // link stands is composed through its own change.
        let mut endpoints = Vec::new();
        for statement in &origin_links {
            let (parent, child, ..): (
                String,
                String,
                String,
                Option<String>,
                Option<String>,
                Option<String>,
            ) = serde_json::from_slice(statement)?;
            let ends = smaller_first(tx, &child, &parent)?;
            // Probe the other end by message ID. Unary + keeps SQLite
            // from scanning that session once per candidate.
            let mut shared = tx.prepare_cached(
                "SELECT a.message_id FROM message_parse a
                 WHERE a.session_id=?1 AND EXISTS (
                     SELECT 1 FROM message_parse b WHERE b.message_id=a.message_id
                       AND +b.session_id=?2 AND a.blocks_hash IS NOT b.blocks_hash)",
            )?;
            for stated in shared.query_map(ends, |row| row.get::<_, String>(0))? {
                message_ids
                    .entry(self.reducer.ids.message(&stated?)?)
                    .or_default();
            }
            for session in [parent, child] {
                let shown = self.reducer.ids.session(&session)?;
                if let Some(pk) = self.session_pk(&shown)? {
                    endpoints.push(pk);
                }
            }
        }
        endpoints.sort_unstable();
        endpoints.dedup();
        visit_copy_origins(tx, &endpoints, |origin| {
            message_ids.entry(origin).or_default();
        })?;
        // Resolve old and new source names together at the commit position.
        // Whole composition also visits every row previously shown there.
        let mut scopes = BTreeMap::new();
        for (stated, scope) in message_facts {
            let shown = self.reducer.ids.session(&stated)?;
            let work = scopes.entry(shown).or_insert(scope);
            *work = (*work).max(scope);
        }
        for session in &whole_sessions {
            scopes.remove(session);
            self.name_stated_messages(session, MessageScope::Whole, &mut message_ids)?;
            if let Some(pk) = self.session_pk(session)? {
                messages::visit_shown_keys(tx, pk, |shown, source| {
                    if let Some((id, stated)) = source {
                        let owner = self.reducer.ids.session(&stated)?;
                        let next = self.reducer.ids.named_in(&owner, &id)?;
                        message_ids.entry(next).or_default();
                    }
                    message_ids.entry(shown).or_default();
                    Ok(())
                })?;
            }
        }
        // Schedule parent readers last. A directly changed statement or a
        // change to a whole session must always invalidate the summary.
        for (session, scope) in scopes {
            self.name_stated_messages(&session, scope, &mut message_ids)?;
        }
        let whole_sessions: Vec<String> = whole_sessions.into_iter().collect();
        let mut session_work: BTreeSet<String> = whole_sessions.iter().cloned().collect();
        // Moving membership can uncover an earlier displayed key.
        // Reduction reads final identity from statements, so moving their
        // membership cannot change an already reduced key's result.
        session_work.extend(self.compose_messages(in_content_order(message_ids))?);
        self.reducer.prepared = Default::default();
        self.pair_calls(calls)?;
        sessions.extend(self.compose_events(events, event_additions)?);
        for stated in &sessions {
            session_work.insert(self.reducer.ids.session(stated)?);
            session_work.insert(stated.clone());
        }
        self.compose_links(links, &whole_sessions)?;
        for document in documents {
            self.compose_document(&document)?;
        }
        for session in session_work {
            self.settle_session(&session)?;
        }
        for stated in remarked {
            let shown = self.reducer.ids.session(&stated)?;
            if let Some(pk) = self.session_pk(&shown)? {
                self.context.changes.remarked(pk);
            }
        }
        // Whatever composition found changed or unchanged in their rows,
        // the sessions composed whole are summarized again from the start.
        for session in &whole_sessions {
            if let Some(pk) = self.session_pk(session)? {
                self.context.changes.whole_session(pk);
            }
        }
        parses::remove_released_texts(tx, &self.released_texts)?;
        parses::remove_released_groups(self.tx(), &released_groups)?;
        Ok(())
    }

    /// Composes the messages shown as `pending` and those their rows
    /// displace; returns the sessions that show them.
    fn compose_messages(&mut self, mut pending: Vec<String>) -> Result<BTreeSet<String>> {
        let mut sessions = BTreeSet::new();
        let mut composed = BTreeSet::new();
        while !pending.is_empty() {
            let mut fresh = Vec::new();
            let mut ids = pending.drain(..);
            while ids.len() != 0 {
                // Publication can create a copy under another ID. Never
                // carry evidence of absence across an insert or update.
                let count = ids.len().min(256 - fresh.len());
                let mut unshown = messages::unshown(self.context.tx, &ids.as_slice()[..count])?;
                for message in ids.by_ref().take(count) {
                    if composed.contains(&message) {
                        continue;
                    }
                    let queued = fresh.len();
                    sessions.extend(self.compose_message(&message, unshown, &mut fresh)?);
                    composed.insert(message);
                    // Only a deferred direct insert leaves the page untouched.
                    unshown &= fresh.len() > queued;
                }
                if fresh.len() == 256 {
                    self.insert_page(&mut fresh)?;
                }
            }
            drop(ids);
            self.insert_page(&mut fresh)?;
            std::mem::swap(&mut pending, &mut self.displaced);
        }
        Ok(sessions)
    }

    fn name_stated_messages(
        &mut self,
        session: &str,
        scope: MessageScope,
        messages: &mut BTreeMap<String, ChangedMessage>,
    ) -> Result<()> {
        let own = if scope == MessageScope::Membership {
            self.session_pk(session)?
        } else {
            None
        };
        let stated = self.reducer.ids.stated(session)?;
        let renamed = stated.iter().any(|name| name != session);
        for name in stated {
            messages::visit_stated_keys(self.context.tx, &name, scope, own, |id, place| {
                let change = ChangedMessage { place: Some(place) };
                let shown;
                let id = if renamed {
                    shown = self.reducer.ids.named_in(session, id)?;
                    shown.as_str()
                } else {
                    id
                };
                if let Some(work) = messages.get_mut(id) {
                    work.merge(change);
                } else {
                    if scope != MessageScope::Whole {
                        self.parent_checks.insert(id.to_owned());
                    }
                    messages.insert(id.to_owned(), change);
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// The session row of a shown session, when it has one.
    fn session_pk(&mut self, session: &str) -> Result<Option<i64>> {
        if let Some(pk) = self.sessions.get(session) {
            return Ok(Some(*pk));
        }
        let pk = session_pk(self.tx(), session)?;
        if let Some(pk) = pk {
            self.sessions.insert(session.to_owned(), pk);
        }
        Ok(pk)
    }

    /// The session row of a shown session, created on first sight.
    fn session_row(&mut self, session: &str) -> Result<i64> {
        if let Some(pk) = self.session_pk(session)? {
            return Ok(pk);
        }
        let pk = insert_session(self.tx(), session, self.context.counter)?;
        self.sessions.insert(session.to_owned(), pk);
        Ok(pk)
    }

    /// A session exists while some reading states it, under its own ID or
    /// a copy's; it is a stub while only events name it. Its own columns
    /// are computed from its parses' facts by its session summary
    /// (`summary/session.rs`).
    fn settle_session(&mut self, session: &str) -> Result<()> {
        let (mut own, mut stated_at_all) = self.session_statements(session)?;
        let held = self.session_pk(session)?;
        // A copy run in another session's file states this conversation's
        // own message for an ID its origin shows otherwise.
        if !own
            && let Some(pk) = held
            && self.tx().exists(SESSION_SHOWS_COPY, [pk])?
        {
            own = true;
            stated_at_all = true;
        }
        match (held, stated_at_all) {
            (None, false) => Ok(()),
            (Some(pk), false) => {
                if self.tx().exists(
                    "SELECT EXISTS(SELECT 1 FROM message WHERE session_pk=?1)
                     OR EXISTS(SELECT 1 FROM event WHERE session_pk=?1)",
                    [pk],
                )? {
                    return Err(StoreError::Internal(
                        "a session without parses still shows rows".into(),
                    ));
                }
                if self
                    .tx()
                    .scalar::<bool>("SELECT has_transcript FROM session WHERE pk=?1", [pk])?
                {
                    self.context
                        .changes
                        .transcript_membership_changed(self.tx(), session)?;
                }
                crate::session_row::remove(self.tx(), pk, session, self.context.counter)?;
                self.sessions.remove(session);
                crate::lineage::mark_pending(self.tx(), session)
            }
            (_, true) => {
                let pk = self.session_row(session)?;
                self.context.changes.session(pk);
                self.set_has_transcript(pk, session, own)
            }
        }
    }

    /// Whether a parse states session `session`'s facts or a message of it
    /// (it has a transcript), and whether any parse names it at all: a
    /// session is a stub while only events name it.
    fn session_statements(&mut self, session: &str) -> Result<(bool, bool)> {
        let mut own = false;
        let mut stated_at_all = false;
        for id in &self.reducer.ids.stated(session)? {
            own |= self.tx().exists(SESSION_STATED_WITH_A_TRANSCRIPT, [id])?;
            stated_at_all |= own || self.tx().exists(SESSION_STATED_BY_AN_EVENT, [id])?;
        }
        Ok((own, stated_at_all))
    }

    /// Records whether session `pk` has a transcript (it is a stub while only
    /// events name it); a change marks its lineage due.
    fn set_has_transcript(&mut self, pk: i64, session: &str, has_transcript: bool) -> Result<()> {
        let changed = self
            .tx()
            .prepare_cached(
                "UPDATE session SET has_transcript=?2 WHERE pk=?1 AND has_transcript IS NOT ?2",
            )?
            .execute(params![pk, has_transcript])?;
        if changed > 0 {
            self.context
                .changes
                .transcript_membership_changed(self.tx(), session)?;
            crate::lineage::mark_pending(self.tx(), session)?;
        }
        Ok(())
    }

    fn stored_message_columns(&self, pk: i64) -> Result<Vec<Value>> {
        static SELECT: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
            format!(
                "SELECT {} FROM message WHERE pk=?1",
                MESSAGE_COLUMNS.join(",")
            )
        });
        let mut statement = self.tx().prepare_cached(&SELECT)?;
        Ok(statement.query_row([pk], |row| {
            (0..MESSAGE_COLUMNS.len())
                .map(|n| row.get::<_, Value>(n))
                .collect::<rusqlite::Result<Vec<_>>>()
        })?)
    }

    /// Writes the `changed` columns of `row`. SQLite writes the entry of
    /// every index on a column that is set, though its value stays.
    fn update_message(&self, pk: i64, row: &[Value], changed: &[usize]) -> Result<()> {
        let assignments: Vec<String> = changed
            .iter()
            .map(|&n| format!("{}=?", MESSAGE_COLUMNS[n]))
            .collect();
        let sql = format!("UPDATE message SET {} WHERE pk=?", assignments.join(","));
        self.tx()
            .prepare_cached(&sql)?
            .execute(rusqlite::params_from_iter(
                changed
                    .iter()
                    .map(|&n| &row[n])
                    .chain(std::iter::once(&Value::Integer(pk))),
            ))?;
        Ok(())
    }

    /// The events placed after a message move with it: their place in the
    /// transcript changes, and those that take their place in the input
    /// from the message's parse are composed again.
    fn events_after(&mut self, message: &str, placement: bool) -> Result<()> {
        let rows = self
            .tx()
            .prepare_cached("SELECT e.pk,e.id FROM event e WHERE e.after_message_id=?1")?
            .query_map([message], |row| <(i64, String)>::try_from(row))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        for (pk, id) in rows {
            if placement {
                self.context.changes.event(self.tx(), pk)?;
            }
            self.events.insert(id);
        }
        Ok(())
    }

    fn remove_message(&mut self, pk: i64, session_pk: i64, id: &str) -> Result<()> {
        self.context.changes.message(self.tx(), pk)?;
        self.clear_blocks(pk)?;
        self.tx()
            .execute("DELETE FROM message_route WHERE message_pk=?1", [pk])?;
        self.events_after(id, true)?;
        // Detach members and visit their resolved names before deleting
        // the row. Their source facts remain available for composition.
        let detached: Vec<(String, String)> = self
            .tx()
            .prepare_cached(
                "UPDATE message_parse SET message_pk=NULL WHERE message_pk=?1
                 RETURNING message_id, session_id",
            )?
            .query_map([pk], |row| <(String, String)>::try_from(row))?
            .collect::<rusqlite::Result<_>>()?;
        for (stated, session) in detached {
            let session = self.reducer.ids.session(&session)?;
            let message = self.reducer.ids.named_in(&session, &stated)?;
            self.displaced.push(message);
        }
        self.tx().execute("DELETE FROM message WHERE pk=?1", [pk])?;
        self.context.changes.session(session_pk);
        Ok(())
    }

    /// Removes a message's blocks and calls; the calls its blocks named and
    /// answered are paired again.
    fn clear_blocks(&mut self, message_pk: i64) -> Result<()> {
        let calls = self
            .tx()
            .prepare_cached(
                "SELECT session_pk,call_id FROM block WHERE message_pk=?1 AND call_id IS NOT NULL",
            )?
            .query_map([message_pk], |r| <(i64, String)>::try_from(r))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        // A text is held by the block rows that name it.
        for text in self
            .tx()
            .prepare_cached(
                "SELECT text_id FROM block WHERE message_pk=?1 AND text_id IS NOT NULL",
            )?
            .query_map([message_pk], |r| r.get::<_, i64>(0))?
        {
            self.released_texts.insert(text?);
        }
        self.tx()
            .prepare_cached(
                "DELETE FROM tool_call WHERE call_block_pk IN
                 (SELECT pk FROM block WHERE message_pk = ?1)",
            )?
            .execute([message_pk])?;
        self.tx()
            .prepare_cached("DELETE FROM block WHERE message_pk = ?1")?
            .execute([message_pk])?;
        self.calls.extend(calls);
        Ok(())
    }

    /// Pairs each touched call with its result: the first tool_result block
    /// with its call ID and recorded turn in session order. An outcome learned after the
    /// result, for a call run in the background, is the call's outcome.
    fn pair_calls(&mut self, stated: BTreeSet<(String, String)>) -> Result<()> {
        let mut calls = std::mem::take(&mut self.calls);
        for (session, call) in stated {
            let shown = self.reducer.ids.session(&session)?;
            if let Some(pk) = self.session_pk(&shown)? {
                // An outcome stated under a copy names the call as the copy
                // does; the call's row has the name it is shown with.
                let origin = shown.split_once(':').map_or("", |(origin, _)| origin);
                let call = self.reducer.ids.call(&shown, origin, &call)?;
                calls.insert((pk, call));
            }
        }
        // A conversation's own message for an ID its origin shows otherwise
        // can make a call whose result the copied prefix holds in the
        // origin's session: pair it there too.
        // The sessions copying a session's messages are read once per
        // session, not once per call: the read visits every message of it.
        let mut copies = BTreeMap::<i64, Vec<i64>>::new();
        for (session_pk, call_id) in calls.clone() {
            if let std::collections::btree_map::Entry::Vacant(entry) = copies.entry(session_pk) {
                let found = self
                    .tx()
                    .prepare_cached(
                        "SELECT DISTINCT c.session_pk FROM message c INDEXED BY message_copy
                         JOIN message o ON o.id=c.copy_of
                         WHERE c.copy_of IS NOT NULL AND o.session_pk=?1 AND c.session_pk<>?1",
                    )?
                    .query_map([session_pk], |row| row.get::<_, i64>(0))?
                    .collect::<rusqlite::Result<Vec<_>>>()?;
                entry.insert(found);
            }
            for &copy in &copies[&session_pk] {
                if self.tx().exists(
                    "SELECT EXISTS(SELECT 1 FROM tool_call WHERE session_pk=?1 AND call_id=?2)",
                    params![copy, call_id],
                )? {
                    calls.insert((copy, call_id.clone()));
                }
            }
        }
        for (session_pk, call_id) in calls {
            let session: Option<String> = self
                .tx()
                .scalar_optional("SELECT id FROM session WHERE pk=?1", [session_pk])?;
            let Some(session) = session else { continue };
            let call_rows = self
                .tx()
                .prepare_cached(
                    "SELECT t.pk,json_extract(m.attrs_json,'$.attrs.turn_id') FROM tool_call t
                 JOIN block b ON b.pk=t.call_block_pk JOIN message m ON m.pk=b.message_pk
                 WHERE t.session_pk=?1 AND t.call_id=?2",
                )?
                .query_map(params![session_pk, call_id], |r| {
                    Ok((r.get::<_, i64>(0)?, r.get::<_, Option<String>>(1)?))
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            for (pk, turn) in call_rows {
                let result: Option<(String, i64, crate::content::ContentPiece, Option<i64>)> = self
                .tx()
                .prepare_cached(
                    // The call's own session first, then the sessions of
                    // the origins its copied messages name. Each candidate
                    // session is one seek of its call's blocks.
                    "WITH candidate(session_pk) AS (
                        SELECT ?1
                        UNION
                        SELECT o.session_pk FROM tool_call t
                        JOIN block cb ON cb.pk=t.call_block_pk
                        JOIN message c ON c.pk=cb.message_pk
                        JOIN message o ON o.id=c.copy_of
                        WHERE t.pk=?4)
                     SELECT m.id,b.position,b.content_group,b.content_start,b.content_length,b.data_length,m.at
                     FROM candidate s
                     CROSS JOIN block b INDEXED BY block_call ON b.session_pk=s.session_pk AND b.call_id=?2
                     JOIN message m ON m.pk=b.message_pk
                     WHERE b.kind='tool_result' AND json_extract(m.attrs_json,'$.attrs.turn_id') IS ?3
                     ORDER BY b.session_pk<>?1,m.session_order,m.id,b.position LIMIT 1",
                )?
                .query_row(params![session_pk, call_id, turn, pk], |r| {
                    Ok((r.get(0)?, r.get(1)?, crate::content::ContentPiece::of(r, 2)?, r.get(6)?))
                })
                .optional()?;
                let result = match result {
                    Some((message, idx, piece, at)) => {
                        let block: Block =
                            self.reducer.reader.json(self.context.tx, piece.body())?;
                        Some((message, idx, ResultOutcome::of(&block), at))
                    }
                    None => None,
                };
                let background = self.background_outcome(&session, &call_id, turn.as_deref())?;
                let columns = Pairing::of(result, background.as_ref());
                let same = self.tx().exists(
                "SELECT NOT EXISTS(SELECT 1 FROM tool_call WHERE session_pk=?1 AND pk=?2 AND NOT (
                     result_message_id IS ?3 AND result_position IS ?4 AND outcome IS ?5
                     AND outcome_reason IS ?6
                     AND exit_code IS ?7 AND result_at IS ?8 AND reported_duration_ms IS ?9 AND background IS ?10))",
                params![session_pk, pk, columns.message(), columns.position(), columns.outcome, columns.reason, columns.exit, columns.result_at, columns.duration,columns.background],
            )?;
                // The summaries read the result's message beside the call's
                // row (its time, its place), so the call's message is reached
                // whether or not the row changes.
                self.context
                    .changes
                    .call_result(self.tx(), session_pk, &call_id)?;
                self.context.changes.session(session_pk);
                if same {
                    continue;
                }
                self.tx()
                    .prepare_cached(
                        "UPDATE tool_call SET result_message_id=?3,result_position=?4,outcome=?5,
                         outcome_reason=?6,exit_code=?7,result_at=?8,reported_duration_ms=?9,background=?10
                     WHERE session_pk=?1 AND pk=?2",
                    )?
                    .execute(params![
                        session_pk,
                        pk,
                        columns.message(),
                        columns.position(),
                        columns.outcome,
                        columns.reason,
                        columns.exit,
                        columns.result_at,
                        columns.duration,columns.background,
                    ])?;
            }
        }
        Ok(())
    }

    /// What the parses of a session state of a call's outcome beside its
    /// result: each input's newest chain's last statement, then route
    /// precedence, then the first input ID. Readings of the call's own item
    /// are taken together.
    fn background_outcome(
        &mut self,
        session: &str,
        call: &str,
        turn: Option<&str>,
    ) -> Result<Option<polylogue_model::BackgroundUpdate>> {
        let mut found: Vec<(i64, i64, i64, String, Route, String)> = Vec::new();
        let origin = session.split_once(':').map_or("", |(origin, _)| origin);
        for stated in self.reducer.ids.stated(session)? {
            // The call as a copy names it, where the session's name for it
            // comes from the copy's.
            let as_stated = self
                .reducer
                .ids
                .call_as_stated(session, &stated, origin, call)?
                .unwrap_or_else(|| call.to_owned());
            let rows = self
                    .tx()
                    .prepare_cached(
                        "SELECT o.input_pk,o.chain,o.position,i.id,i.route,o.body FROM background_outcome o
                         JOIN input_key i ON i.pk=o.input_pk
                         WHERE o.session_id=?1 AND o.call_id IN (?2, ?3) AND o.turn_id=coalesce(?4,'')",
                    )?
                    .query_map(params![stated, call, as_stated,turn], |r| {
                        Ok((
                            r.get(0)?,
                            r.get(1)?,
                            r.get(2)?,
                            r.get(3)?,
                            r.name(4)?,
                            r.get(5)?,
                        ))
                    })?
                    .collect::<rusqlite::Result<Vec<_>>>()?;
            found.extend(rows);
        }
        self.reducer
            .facts
            .keep_newest_chains(self.context.tx, &mut found, |o| (o.0, o.1))?;
        found.sort_by(|a, b| {
            (FieldGroup::Content.rank(a.4), &a.3, std::cmp::Reverse(a.2)).cmp(&(
                FieldGroup::Content.rank(b.4),
                &b.3,
                std::cmp::Reverse(b.2),
            ))
        });
        let mut stated = found
            .iter()
            .map(|(.., body)| serde_json::from_str::<polylogue_model::BackgroundUpdate>(body));
        let Some(first) = stated.next().transpose()? else {
            return Ok(None);
        };
        if !first.of_item {
            return Ok(Some(first));
        }
        // Several records can each give a reading of the call's own item.
        let mut readings = vec![first];
        for reading in stated {
            readings.push(reading?);
        }
        readings.retain(|reading| reading.of_item);
        Ok(polylogue_model::statement::call_reading(readings))
    }

    /// Composes one shown document from the available source versions.
    fn compose_document(&mut self, id: &str) -> Result<()> {
        let mut found = self
            .tx()
            .prepare_cached(
                "SELECT i.id,r.input_pk,r.chain,r.route,r.hash,r.source_start,r.source_start+r.source_length,r.body,r.text_keys
                 FROM document_parse r JOIN input_key i ON i.pk=r.input_pk WHERE r.document_id=?1",
            )?
            .query_map([id], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, i64>(2)?,
                    r.name::<Route>(3)?,
                    r.get::<_, Vec<u8>>(4)?,
                    r.get::<_, i64>(5)?,
                    r.get::<_, i64>(6)?,
                    r.get::<_, Vec<u8>>(7)?,
                    r.get::<_, String>(8)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        self.reducer
            .facts
            .keep_newest_chains(self.context.tx, &mut found, |r| (r.1, r.2))?;
        let stored: Option<(i64, Vec<u8>)> = self
            .tx()
            .prepare_cached("SELECT pk,version_hash FROM document WHERE id=?1")?
            .query_row([id], |r| <(i64, Vec<u8>)>::try_from(r))
            .optional()?;
        let selected = compose::document(
            &found
                .iter()
                .map(|r| {
                    let order = if found.len() > 1 {
                        parses::document_source_order(&r.7)?
                    } else {
                        parses::DocumentSourceOrder::default()
                    };
                    Ok(compose::StatedDocument {
                        input: &r.0,
                        source_order: order.revision(),
                        time: order.source_time,
                        route: r.3,
                        hash: &r.4,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
        );
        let Some(selected) = selected.map(|n| &found[n]) else {
            if let Some((pk, _)) = stored {
                self.tx()
                    .execute("DELETE FROM document_block WHERE document_pk=?1", [pk])?;
                self.tx()
                    .execute("DELETE FROM document WHERE pk=?1", [pk])?;
            }
            return Ok(());
        };
        let (input_pk, chain, start, length) =
            (selected.1, selected.2, selected.5, selected.6 - selected.5);
        if let Some((pk, hash)) = &stored
            && *hash == selected.4
        {
            self.tx()
                .prepare_cached(
                    "UPDATE document SET input_pk=?2,source_chain=?3,source_start=?4,source_length=?5,commit_number=?6
                     WHERE pk=?1 AND NOT (input_pk IS ?2 AND source_chain IS ?3 AND source_start IS ?4 AND source_length IS ?5)",
                )?
                .execute(params![pk, input_pk, chain, start, length, self.context.counter])?;
            return Ok(());
        }
        let mut document: polylogue_model::Document = crate::encoding::unpack_json(&selected.7)?;
        let text_ids = parses::restore_texts(
            self.context.tx,
            &mut self.reducer.reader,
            &selected.8,
            &mut document.blocks,
        )?;
        let prepared = PreparedDocument::new(&document)?;
        let time = crate::encoding::TimeColumns::of(document.source_time, document.time_accuracy());
        let pk = match stored {
            Some((pk, _)) => {
                self.tx().execute(
                    "UPDATE document SET purpose=?2,title=?3,at=?4,authorship=?5,version_hash=?6,input_pk=?7,
                         source_chain=?8,source_start=?9,source_length=?10,commit_number=?11,fields=?12,
                         at_until=?13,at_precision=?14 WHERE pk=?1",
                    params![pk, document.purpose.as_str(), document.title, time.at,
                        document.authorship.as_str(), &prepared.hash[..], input_pk, chain, start, length,
                        self.context.counter, prepared.fields, time.until, time.precision_name()],
                )?;
                pk
            }
            None => {
                self.tx().execute(
                    "INSERT INTO document(id,origin,native_id,purpose,title,at,authorship,version_hash,input_pk,
                         source_chain,source_start,source_length,fields,commit_number,at_until,at_precision)
                     VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16)",
                    params![id, document.id.origin().as_str(), document.id.native().as_str(), document.purpose.as_str(),
                        document.title, time.at, document.authorship.as_str(),
                        &prepared.hash[..], input_pk, chain, start, length, prepared.fields, self.context.counter,
                        time.until, time.precision_name()],
                )?;
                self.tx().last_insert_rowid()
            }
        };
        self.tx()
            .execute("DELETE FROM document_block WHERE document_pk=?1", [pk])?;
        for (idx, ((block, body), data)) in document
            .blocks
            .iter()
            .zip(&prepared.blocks)
            .zip(&prepared.data)
            .enumerate()
        {
            let text = prepared.texts[idx]
                .as_ref()
                .map(|_| {
                    text_ids[idx].ok_or_else(|| {
                        StoreError::stored_data("a document parse's text reference is missing")
                    })
                })
                .transpose()?;
            let blob = match block {
                Block::Image(attachment) | Block::File(attachment) => {
                    attachment.blob.map(|h| h.0.to_vec())
                }
                _ => None,
            };
            self.tx().execute(
                "INSERT INTO document_block(document_pk,position,kind,body,text_id,blob_hash,data) VALUES (?1,?2,?3,?4,?5,?6,?7)",
                params![pk, idx as i64, block.kind().as_str(), body, text, blob, data],
            )?;
        }
        Ok(())
    }
}

/// What a call's pairing with its result sets on its row.
#[derive(Debug, Clone)]
struct Pairing {
    background: bool,
    /// The result's message and its block's position, one fact: a call has
    /// both or neither.
    result: Option<(String, i64)>,
    outcome: String,
    reason: Option<String>,
    exit: Option<i64>,
    result_at: Option<i64>,
    duration: Option<i64>,
}

impl Pairing {
    /// A call no result answers. Its row gives no reason: whether the
    /// session went past the call depends on the rows after it, and is read
    /// from them ([`crate::session_sql::call_reason`]).
    fn unpaired() -> Self {
        Self {
            result: None,
            background: false,
            outcome: "unknown".into(),
            reason: None,
            exit: None,
            result_at: None,
            duration: None,
        }
    }

    /// The pairing of a call with its first result, a (message ID, block
    /// index, what the result block says, message time), and with what was
    /// learned of its outcome beside that, which wins: after it, for a call
    /// run in the background, or from all records of the call's own item.
    fn of(
        result: Option<(String, i64, Option<ResultOutcome>, Option<i64>)>,
        background: Option<&polylogue_model::BackgroundUpdate>,
    ) -> Self {
        let mut columns = Self::unpaired();
        let answered = result.is_some();
        if let Some((message, idx, outcome, at)) = result {
            columns.result = Some((message, idx));
            if let Some(result) = outcome {
                columns.outcome = result.outcome.to_owned();
                columns.reason = result.reason;
                columns.exit = result.exit;
                columns.result_at = at;
                columns.duration = result.duration;
            }
        }
        if let Some(update) = background {
            let (outcome, reason, exit) = outcome_columns(&update.outcome);
            columns.outcome = outcome.to_owned();
            columns.reason = reason;
            columns.exit = exit;
            columns.result_at = update.result_at.map(Timestamp::unix_ms);
            columns.duration = update
                .reported_duration_ms
                .and_then(|ms| i64::try_from(ms).ok());
        }
        // A background outcome that says only "no result" leaves an
        // unanswered call's reason to be read from the rows too.
        if !answered
            && columns.outcome == "unknown"
            && columns.reason.as_deref() == Some("no_result")
        {
            columns.reason = None;
        }
        columns.background = background.is_some_and(|update| !update.of_item)
            || columns.reason.as_deref() == Some("running_in_background");
        columns
    }

    /// The result's message ID column.
    fn message(&self) -> Option<&str> {
        self.result.as_ref().map(|(message, _)| message.as_str())
    }

    /// The result's block position column.
    fn position(&self) -> Option<i64> {
        self.result.as_ref().map(|&(_, position)| position)
    }
}

/// What a tool result block states of its call's outcome.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ResultOutcome {
    outcome: &'static str,
    reason: Option<String>,
    exit: Option<i64>,
    duration: Option<i64>,
}

impl ResultOutcome {
    pub(super) fn of(block: &Block) -> Option<Self> {
        let Block::ToolResult {
            outcome,
            reported_duration_ms,
            ..
        } = block
        else {
            return None;
        };
        let (outcome, reason, exit) = outcome_columns(outcome);
        Some(Self {
            outcome,
            reason,
            exit,
            duration: reported_duration_ms.and_then(|ms| i64::try_from(ms).ok()),
        })
    }
}

/// The message columns a statement's value decides, in the order
/// [`value_columns`] gives them.
pub(super) const VALUE_COLUMNS: &[&str] = &[
    "role",
    "written_by",
    "prompt_kind",
    "model",
    "at",
    "at_until",
    "at_precision",
    "at_time",
    "parent_id",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "cache_write_5m_tokens",
    "cache_write_long_tokens",
    "reasoning_tokens",
    "speed",
    "service_tier",
    "provider_cost_nusd",
    "stop_reason",
    "duration_ms",
    "words",
    "attrs_json",
];

/// Displayed message fields followed by its order, progress and source.
static MESSAGE_COLUMNS: std::sync::LazyLock<Vec<&'static str>> = std::sync::LazyLock::new(|| {
    let mut columns = vec!["session_pk", "original_blocks"];
    columns.extend(VALUE_COLUMNS);
    columns.extend(["session_order", "in_progress", "statement_pk"]);
    columns
});

/// The columns of a message row its value decides ([`VALUE_COLUMNS`]).
/// `time` is its time with its accuracy and `words` the words of its text
/// blocks.
pub(super) fn value_columns(m: &Message, time: Vec<u8>, words: i64) -> Vec<Value> {
    let author = polylogue_model::WrittenBy::of(m);
    let attrs = {
        let mut a = serde_json::Map::new();
        if !m.attrs.is_empty() {
            a.insert("attrs".into(), Json::Object(m.attrs.clone()));
        }
        if let Some(c) = &m.reported_cost_usd {
            a.insert("reported_cost_usd".into(), c.clone().into());
        }
        if !m.production.is_empty() {
            a.insert(
                "production".into(),
                serde_json::to_value(&m.production).unwrap_or_default(),
            );
        }
        (!a.is_empty()).then(|| serde_json::Value::Object(a).to_string())
    };
    let columns = crate::encoding::TimeColumns::of(m.at, m.time_accuracy());
    let u = &m.usage;
    // A count beyond SQLite's integer range is unknown, never wrapped.
    let n = |x: Option<u64>| x.and_then(|x| i64::try_from(x).ok());
    let int = |x: Option<i64>| x.map_or(Value::Null, Value::Integer);
    let text = |x: Option<String>| x.map_or(Value::Null, Value::Text);
    vec![
        Value::Text(name(&m.role)),
        Value::Text(author.as_str().to_owned()),
        text(m.prompt_kind.map(|k| name(&k))),
        text(m.model.clone()),
        int(columns.at),
        int(columns.until),
        text(columns.precision_name().map(str::to_owned)),
        Value::Blob(time),
        text(m.parent.as_ref().map(ToString::to_string)),
        int(n(u.input)),
        int(n(u.output)),
        int(n(u.cached_input)),
        int(n(u.cache_write)),
        // The five-minute part is known only when the one-hour part is.
        int(u
            .cache_write_long
            .and(u.cache_write)
            .and_then(|w| i64::try_from(w.saturating_sub(u.cache_write_long.unwrap_or(0))).ok())),
        int(n(u.cache_write_long)),
        int(n(u.reasoning)),
        text(u.speed.clone()),
        text(u.service_tier.clone()),
        int(reported_nusd(m.reported_cost_usd.as_ref())),
        text(m.stop_reason.clone()),
        int(n(m.duration_ms)),
        Value::Integer(words),
        text(attrs),
    ]
}

/// A message projection's placement and selected source.
pub(super) struct RowPlace<'a> {
    pub order: &'a [u8],
    pub in_progress: bool,
    /// The source's block count, when the row shows fewer.
    pub original_blocks: Option<u64>,
    pub statement_pk: i64,
}

pub(super) fn message_row(values: Vec<Value>, row: &RowPlace<'_>) -> Vec<Value> {
    // Inserts append the row key and ID to this same buffer.
    let mut columns = Vec::with_capacity(MESSAGE_COLUMNS.len() + 2);
    // The writer names the session's row ([`NewMessage::place`]).
    columns.push(Value::Null);
    columns.push(
        row.original_blocks
            .map_or(Value::Null, |n| Value::Text(n.to_string())),
    );
    columns.extend(values);
    columns.extend([
        Value::Blob(row.order.to_owned()),
        Value::Integer(i64::from(row.in_progress)),
        Value::Integer(row.statement_pk),
    ]);
    columns
}

pub(crate) fn outcome_columns(o: &ToolOutcome) -> (&'static str, Option<String>, Option<i64>) {
    let (reason, exit) = match o {
        ToolOutcome::Ok | ToolOutcome::Error { reason: None } => (None, None),
        ToolOutcome::ExitZero => (None, Some(0)),
        ToolOutcome::Error {
            reason: Some(reason),
        } => match reason {
            ErrorReason::ExitCode(code) => (Some("exit_code".into()), Some(*code)),
            ErrorReason::Denied(label) => (Some(format!("denied:{label}")), None),
            ErrorReason::Interrupted => (Some("interrupted".into()), None),
            ErrorReason::TimedOut => (Some("timed_out".into()), None),
        },
        ToolOutcome::NoResult => (Some("no_result".into()), None),
        ToolOutcome::Unknown { reason } => (Some(name(reason)), None),
    };
    (o.stored().as_str(), reason, exit)
}

/// The outcome [`outcome_columns`] gives these columns for; `None` where the
/// row says nothing of how the call ended.
pub(crate) fn outcome_of(
    outcome: &str,
    reason: Option<&str>,
    exit: Option<i64>,
) -> Option<ToolOutcome> {
    Some(match (CallOutcome::from_name(outcome)?, reason, exit) {
        (CallOutcome::Ok, _, Some(0)) => ToolOutcome::ExitZero,
        (CallOutcome::Ok, ..) => ToolOutcome::Ok,
        (CallOutcome::Error, reason, exit) => ToolOutcome::Error {
            reason: match (reason, exit) {
                (_, Some(code)) => Some(ErrorReason::ExitCode(code)),
                (Some("interrupted"), _) => Some(ErrorReason::Interrupted),
                (Some("timed_out"), _) => Some(ErrorReason::TimedOut),
                (Some(reason), _) => reason
                    .strip_prefix("denied:")
                    .map(|label| ErrorReason::Denied(label.to_owned())),
                (None, _) => None,
            },
        },
        (CallOutcome::Unknown | CallOutcome::Pending, reason, _) => ToolOutcome::Unknown {
            reason: UnknownReason::from_name(reason?)?,
        },
    })
}

pub(crate) fn name<T: serde::Serialize>(v: &T) -> String {
    match serde_json::to_value(v) {
        Ok(serde_json::Value::String(s)) => s,
        _ => String::new(),
    }
}

/// A provider's reported amount is an observed fact, separate from catalog
/// pricing. The number keeps its exact spelling (`arbitrary_precision`), so
/// it converts to nano-USD without passing through a float.
fn reported_nusd(usd: Option<&serde_json::Number>) -> Option<i64> {
    polylogue_model::money::nusd_from_usd(&usd?.to_string())
}
