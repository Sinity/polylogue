//! The session rows (session, message, message_route, block, tool_call,
//! event, link, document) computed from the parses present
//! (docs/architecture.md, composition). An event's row carries the
//! statement it is shown from ([`events`]). A transaction collects what its
//! parses changed ([`ChangedNames`]); before it commits, the session rows of
//! those things are computed again by the composition functions of
//! [`super::compose`] and written where they differ from what is stored.
//! Nothing is corrected by the difference a step made: each shown row is a
//! function of the parses present, so it does not depend on the order or
//! division of the steps that brought them. Names stay as the source wrote
//! them: a message's parent and a link's ends are joined when read, a tool
//! result is joined to its call by call ID within the session, and an event
//! names the message it follows by ID.
use super::compose;
use super::identity::Identities;
use super::parses::{self, ChangedNames};
use super::*;
use crate::change_summary::ChangeSummary;
use crate::row::Columns as _;
use polylogue_model::{FieldGroup, FinishState, MessageId, Route, SessionKind};
use rusqlite::types::{ToSqlOutput, Value, ValueRef};
use std::collections::{BTreeMap, BTreeSet, HashMap};

mod events;
mod fresh;
mod links;
pub(crate) use events::{ChangedEvent, Restated, event_parses};
pub(in crate::writer) use events::{
    withdraw_unrestated as withdraw_unrestated_events, write as write_events,
};
pub(crate) use fresh::{FreshPart, Placed, insert as insert_fresh};

/// Whether some event statement names the stated session `?1`: on a row
/// shown in it, on a row shown in another session, or beside a row. Each is
/// found by the session; the `event_parse` view would read every event.
pub(crate) const SESSION_STATED_BY_AN_EVENT: &str =
    "SELECT EXISTS(SELECT 1 FROM event_other_parse WHERE session_id=?1)
         OR EXISTS(SELECT 1 FROM event WHERE stated_session=?1)
         OR EXISTS(SELECT 1 FROM session s JOIN event e ON e.session_pk=s.pk
                   WHERE s.id=?1 AND e.stated_session IS NULL)";

/// What composition writes with.
pub(crate) struct Context<'a> {
    pub tx: &'a Connection,
    pub counter: i64,
    pub changes: &'a ChangeSummary,
}

/// One chain's parse of a message.
#[derive(Debug)]
pub(crate) struct SessionMessageParse {
    pub input_pk: i64,
    pub input: String,
    pub chain: i64,
    /// The message and session as the chain names them.
    pub message: String,
    pub session: String,
    pub seq: i64,
    pub position: i64,
    pub order_time: Option<i64>,
    pub route: Route,
    pub completion: FinishState,
    pub content: bool,
    pub hash: Vec<u8>,
    /// Where the parse's content is stored.
    pub stored: crate::content::ContentRange,
    /// The original block count and the ordinals stored by this parse.
    pub layout: crate::encoding::ParseLayout,
    pub text_keys: String,
}

/// What composition takes from a parse's value: its message and where its
/// blocks' pieces are stored.
#[derive(Debug)]
pub(crate) struct ParsedMessage {
    pub message: Message,
    pub words: i64,
    pub selection: polylogue_model::bundle::ShownBlocks,
    /// Each block's piece, in the content of a parse that holds it.
    pub pieces: Vec<crate::content::ContentPiece>,
    /// Each block's text row, as the parse already names it.
    pub text_ids: Vec<Option<i64>>,
}

enum MessageCandidate {
    Fields(Message, bool),
    Sparse(ParsedMessage),
}

impl ParsedMessage {
    /// The value of a message as its parses hold it, with its texts.
    pub(crate) fn of(stored: parses::StoredParse) -> Result<Self> {
        let parses::StoredParse {
            message,
            selection,
            pieces,
            text_ids,
        } = stored;
        selection.validate(message.blocks.len())?;
        Ok(Self {
            words: text_words(&message),
            text_ids,
            message,
            selection,
            pieces,
        })
    }
}

/// The words of a message's text blocks.
pub(crate) fn text_words(message: &Message) -> i64 {
    message
        .blocks
        .iter()
        .filter_map(Block::text)
        .map(|t| t.split_whitespace().count() as i64)
        .sum()
}

/// Writes the session rows of everything `touched` names; returns the number
/// of message rows written, changed or removed.
pub(crate) fn compose(context: &Context<'_>, touched: ChangedNames) -> Result<u64> {
    let mut work = CompositionWork::new(context, Identities::new(context.tx));
    work.run(touched)?;
    Ok(work.written)
}

/// The row of a shown session, when it has one.
fn session_pk(tx: &Connection, session: &str) -> Result<Option<i64>> {
    tx.scalar_optional("SELECT pk FROM session WHERE id=?1", [session])
}

/// Inserts the row of a session first seen, with its lineage due.
fn insert_session(tx: &Connection, session: &str, counter: i64) -> Result<i64> {
    let id = SessionId::parse(session).map_err(StoreError::invalid)?;
    tx.prepare_cached("INSERT INTO session(id,origin,native_id,kind,cwd_json,commit_number,harness,has_transcript,
        message_count,human_prompt_count,human_command_count,word_count,human_word_count,model_word_count,
        thinking_count,compaction_count,tool_call_count,error_count)
        VALUES (?1,?2,?3,'main','[]',?4,?2,0,0,0,0,0,0,0,0,0,0,0)")?
        .execute(params![session, id.origin().as_str(), id.native().as_str(), counter])?;
    let pk = tx.last_insert_rowid();
    crate::lineage::mark_pending(tx, session)?;
    Ok(pk)
}

/// A parse's content group and its start within the decoded group.
type ContentPlace = (i64, i64);

#[derive(Default)]
struct WithContentPlace<T> {
    at: Option<ContentPlace>,
    value: T,
}

impl<T> WithContentPlace<T> {
    fn record(&mut self, place: ContentPlace) {
        self.at = Some(self.at.map_or(place, |previous| previous.min(place)));
    }
}

/// Rows with neighboring content read the same decoded group. Rows without
/// a recorded location (such as retracted rows) are visited last, in ID order.
fn in_content_order<T>(
    mut rows: BTreeMap<String, WithContentPlace<T>>,
    whole: bool,
) -> impl Iterator<Item = (String, T)> {
    let mut ordered = Vec::new();
    if whole {
        ordered.extend(std::mem::take(&mut rows));
        let place = |at: Option<ContentPlace>| at.unwrap_or((i64::MAX, i64::MAX));
        ordered.sort_unstable_by(|(a, left), (b, right)| {
            (place(left.at), a).cmp(&(place(right.at), b))
        });
    }
    rows.into_iter()
        .chain(ordered)
        .map(|(id, row)| (id, row.value))
}

/// Source facts are stable while composing one unit: only its shown rows
/// change. Read each chain's and session's facts once for all their items.
#[derive(Default)]
struct ParseFacts {
    recency: HashMap<(i64, i64), i64>,
    newest_complete: HashMap<i64, Option<i64>>,
    kinds: HashMap<(i64, i64), HashMap<String, Option<SessionKind>>>,
}

impl ParseFacts {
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

    fn kind(&mut self, tx: &Connection, r: &SessionMessageParse) -> Result<Option<SessionKind>> {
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

struct CompositionWork<'a, 'c> {
    context: &'a Context<'c>,
    ids: Identities<'c>,
    facts: ParseFacts,
    /// Session rows by shown ID, created as needed.
    sessions: BTreeMap<String, i64>,
    /// Calls whose pairing with a result is computed again: (session row,
    /// call ID).
    calls: BTreeSet<(i64, String)>,
    /// Shown events to compose again because the message they follow
    /// moved, by the ID each is stated under.
    events: BTreeSet<String>,
    written: u64,
    reader: crate::content::Reader,
}

/// A tool call row waiting for its pairing.
struct Call {
    session_pk: i64,
    block_pk: i64,
    call_id: Option<String>,
    at: Option<i64>,
    facts: CallFacts,
}

/// What a tool call block states of its call's row.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct CallFacts {
    /// The tool's name; `None` when the source does not give it.
    tool: Option<String>,
    action: &'static str,
    command: Option<String>,
    path: Option<String>,
    run_by_script: bool,
    command_norm: Option<String>,
}

/// The call a block makes, when it is a tool call.
pub(super) fn call_facts(block: &Block) -> Option<CallFacts> {
    let Block::ToolCall {
        tool,
        action,
        command,
        path,
        run_by_script,
        ..
    } = block
    else {
        return None;
    };
    Some(CallFacts {
        tool: tool.clone(),
        action: action.as_str(),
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
        Block::Other { .. } => ("other", None, None),
    };
    let text = |value: Option<&str>| value.map_or(Value::Null, |v| Value::Text(v.to_owned()));
    BlockFacts {
        kind,
        call_id: call_id.map(str::to_owned),
        tail: [
            attachment
                .and_then(|a| a.blob)
                .map_or(Value::Null, |h| Value::Blob(h.0.to_vec())),
            text(attachment.and_then(|a| a.media_type.as_deref())),
            text(attachment.and_then(|a| a.name.as_deref())),
            attachment
                .and_then(|a| a.size)
                .and_then(|s| i64::try_from(s).ok())
                .map_or(Value::Null, Value::Integer),
            text(attachment.and_then(|a| a.url.as_deref())),
            attachment.map_or(Value::Null, |a| Value::Text(name(&a.direction))),
            Value::Integer(i64::from(matches!(
                block,
                Block::Thinking { redacted: true, .. }
            ))),
            match block {
                Block::Other { type_name, .. } => Value::Text(type_name.clone()),
                _ => Value::Null,
            },
        ],
    }
}

impl<'a, 'c> CompositionWork<'a, 'c> {
    fn new(context: &'a Context<'c>, ids: Identities<'c>) -> Self {
        Self {
            context,
            ids,
            facts: ParseFacts::default(),
            sessions: BTreeMap::new(),
            calls: BTreeSet::new(),
            events: BTreeSet::new(),
            written: 0,
            reader: crate::content::Reader::with_group_cache(),
        }
    }
}

impl<'c> CompositionWork<'_, 'c> {
    fn tx(&self) -> &'c Connection {
        self.context.tx
    }

    fn run(&mut self, touched: ChangedNames) -> Result<()> {
        let ChangedNames {
            sessions,
            whole,
            messages,
            events,
            links,
            documents,
            calls,
            released_texts,
            released_groups,
            replaced: _,
            planned,
            planning: _,
            capture_counts_changed: _,
        } = touched;
        // The messages inserted as planned are written already; what
        // follows composes the other names from every parse present, those
        // rows among them.
        self.written += planned;
        // Sessions composed whole: every message, event and link their
        // parses state, and every row they show now, are composed again.
        let mut shown_whole = BTreeSet::new();
        for stated in &whole {
            shown_whole.insert(stated.clone());
            shown_whole.insert(self.ids.session(stated)?);
        }
        let mut message_ids = BTreeMap::<String, WithContentPlace<()>>::new();
        let mut event_work = events;
        for ((_, message), change) in messages {
            let work = message_ids.entry(self.ids.message(&message)?).or_default();
            if let Some(place) = change.place {
                work.record(place);
            }
        }
        let mut whole_sessions = Vec::new();
        for session in &shown_whole {
            let stated = self.ids.stated(session)?;
            for id in &stated {
                for row in self
                    .tx()
                    .prepare_cached(
                        "SELECT message_id,content_group,content_start FROM message_parse
                         WHERE session_id=?1",
                    )?
                    .query_map([id], |r| <(String, i64, i64)>::try_from(r))?
                {
                    let (message, group, start) = row?;
                    message_ids
                        .entry(self.ids.message(&message)?)
                        .or_default()
                        .record((group, start));
                }
            }
            for message in self
                .tx()
                .prepare_cached(
                    "SELECT m.id FROM message m JOIN session s ON s.pk=m.session_pk WHERE s.id=?1",
                )?
                .query_map([session], |row| row.get::<_, String>(0))?
            {
                message_ids.entry(message?).or_default();
            }
            whole_sessions.push(session.clone());
        }
        let mut session_work: BTreeSet<String> = BTreeSet::new();
        for stated in sessions.iter().chain(&whole) {
            session_work.insert(self.ids.session(stated)?);
            session_work.insert(stated.clone());
        }
        for (message, ()) in in_content_order(message_ids, true) {
            if let Some(session) = self.compose_message(&message)? {
                session_work.insert(session);
            }
        }
        self.pair_calls(calls)?;
        for event in std::mem::take(&mut self.events) {
            event_work.entry(event).or_default();
        }
        self.compose_events(event_work, &whole_sessions)?;
        self.compose_links(links, &whole_sessions)?;
        for document in documents {
            self.compose_document(&document)?;
        }
        for session in session_work {
            self.settle_session(&session)?;
        }
        parses::remove_released_texts(self.tx(), &released_texts)?;
        parses::remove_released_groups(self.tx(), &released_groups)?;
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
        let stated = self.ids.stated(session)?;
        // A session is a stub while only events name it: no parse states
        // its facts or a message of it.
        let mut own = false;
        let mut stated_at_all = false;
        for id in &stated {
            own |= self.tx().exists(
                "SELECT EXISTS(SELECT 1 FROM session_parse WHERE session_id=?1)
                 OR EXISTS(SELECT 1 FROM message_parse WHERE session_id=?1)",
                [id],
            )?;
            stated_at_all |= own || self.tx().exists(SESSION_STATED_BY_AN_EVENT, [id])?;
        }
        let held = self.session_pk(session)?;
        match (held, stated_at_all) {
            (None, false) => Ok(()),
            (Some(pk), false) => {
                if self.tx().exists(
                    "SELECT EXISTS(SELECT 1 FROM message WHERE session_pk=?1)
                     OR EXISTS(SELECT 1 FROM event WHERE session_pk=?1)",
                    [pk],
                )? {
                    return Err(StoreError::Invalid(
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

    /// Each input's latest parse of a shown message it still states.
    fn session_message_parses(&mut self, shown: &str) -> Result<Vec<SessionMessageParse>> {
        let mut all = Vec::new();
        let mut statement = self.context.tx
            .prepare_cached(
                    "SELECT r.input_pk,i.id,r.chain,r.message_id,r.session_id,r.position,
                         r.record_position,r.order_time,r.route,r.finish_state,r.id_kind='content',r.hash,
                         r.content_group,r.content_start,r.content_length,r.block_shape,r.text_keys
                     FROM message_parse r JOIN input_key i ON i.pk=r.input_pk WHERE r.message_id=?1",
            )?;
        for stated in self.ids.stated_messages(shown)? {
            if self.ids.message(&stated)? != shown {
                continue;
            }
            let rows = statement.query_map([&stated], |r| {
                Ok(SessionMessageParse {
                    input_pk: r.get(0)?,
                    input: r.get(1)?,
                    chain: r.get(2)?,
                    message: r.get(3)?,
                    session: r.get(4)?,
                    seq: r.get(5)?,
                    position: r.get(6)?,
                    order_time: r.get(7)?,
                    route: r.name(8)?,
                    completion: r.name(9)?,
                    content: r.get(10)?,
                    hash: r.get(11)?,
                    stored: crate::content::ContentRange {
                        group: r.get(12)?,
                        start: r.get(13)?,
                        length: r.get(14)?,
                    },
                    layout: r.get(15)?,
                    text_keys: r.get(16)?,
                })
            })?;
            for row in rows {
                all.push(row?);
            }
        }
        let tx = self.context.tx;
        self.facts
            .keep_newest_chains(tx, &mut all, |r| (r.input_pk, r.chain))?;
        let mut kept = 0;
        for i in 0..all.len() {
            let r = &all[i];
            // A newer complete chain can stop stating a content-named message.
            if r.content && self.facts.newer_complete(tx, r.input_pk, r.chain)? {
                continue;
            }
            all.swap(kept, i);
            kept += 1;
        }
        all.truncate(kept);
        all.sort_by(|a, b| (&a.input, a.chain).cmp(&(&b.input, b.chain)));
        Ok(all)
    }

    /// A parse's value; a parse holding some of its version's blocks
    /// shows every block the parses of that version hold.
    fn value(&mut self, r: &SessionMessageParse) -> Result<ParsedMessage> {
        let stored = parses::read_known_parse(
            self.context.tx,
            &mut self.reader,
            &r.text_keys,
            &r.layout,
            &r.hash,
            r.stored,
        )?;
        let stored = if stored.selection.block_count == stored.message.blocks.len() as u64 {
            stored
        } else {
            let shown = self.ids.message(&r.message)?;
            let ids = self.ids.stated_messages(&shown)?;
            match parses::read_version_parse(self.context.tx, &mut self.reader, &ids, &r.hash)? {
                Some(merged) => merged,
                None => stored,
            }
        };
        ParsedMessage::of(stored)
    }

    /// Composes one shown message from its parses and writes its rows;
    /// returns the session it is shown in, if any.
    fn compose_message(&mut self, shown: &str) -> Result<Option<String>> {
        let parses = self.session_message_parses(shown)?;
        let stored: Option<(i64, i64)> = self
            .tx()
            .prepare_cached("SELECT pk,session_pk FROM message WHERE id=?1")?
            .query_row([shown], |r| <(i64, i64)>::try_from(r))
            .optional()?;
        if parses.is_empty() {
            if let Some((pk, session_pk)) = stored {
                self.remove_message(pk, session_pk, shown)?;
                self.written += 1;
            }
            return Ok(None);
        }
        if parses.len() == 1 && self.unchanged(shown, &parses[0], stored)? {
            self.events_placed_in_input_by(shown)?;
            return Ok(Some(self.ids.session(&parses[0].session)?));
        }
        let (main, groups, mut value) = if parses.len() == 1 {
            (0, Vec::new(), self.value(&parses[0])?)
        } else {
            let mut kinds = Vec::with_capacity(parses.len());
            for r in &parses {
                kinds.push(self.facts.kind(self.context.tx, r)?);
            }
            let mut candidates = Vec::with_capacity(parses.len());
            for r in &parses {
                let candidate = if r.layout.is_complete() {
                    let (message, blocks) = crate::encoding::read_message_fields(
                        self.reader.bytes(self.context.tx, r.stored)?,
                    )?;
                    r.layout.check_count(blocks)?;
                    MessageCandidate::Fields(message, blocks > 0)
                } else {
                    MessageCandidate::Sparse(self.value(r)?)
                };
                candidates.push(candidate);
            }
            let mut composed = {
                let inputs: Vec<_> = parses
                    .iter()
                    .zip(&candidates)
                    .zip(&kinds)
                    .map(|((r, candidate), kind)| {
                        let (message, has_content) = match candidate {
                            MessageCandidate::Fields(message, has_content) => {
                                (message, *has_content)
                            }
                            MessageCandidate::Sparse(value) => {
                                (&value.message, !value.message.blocks.is_empty())
                            }
                        };
                        compose::ComposeMessageParse {
                            input: &r.input,
                            route: r.route,
                            main: kind.is_none_or(|kind| kind == SessionKind::Main),
                            completion: r.completion,
                            hash: &r.hash,
                            has_content,
                            message,
                        }
                    })
                    .collect();
                compose::message(&inputs, |n| {
                    Ok(kinds[n].is_some_and(|kind| kind != SessionKind::Compaction))
                })?
                .expect("parses are not empty")
            };
            // The content and its word count are the main parse's.
            let mut value = match candidates.swap_remove(composed.main) {
                MessageCandidate::Fields(..) => self.value(&parses[composed.main])?,
                MessageCandidate::Sparse(value) => value,
            };
            composed.message.blocks = std::mem::take(&mut value.message.blocks);
            value.message = composed.message;
            (composed.main, composed.groups, value)
        };
        let r = &parses[main];
        let session = self.ids.session(&r.session)?;
        let session_pk = self.session_row(&session)?;
        // A copy's message is shown in its session, under its name there.
        value.message.id = MessageId::parse(shown).map_err(StoreError::invalid)?;
        value.message.session = SessionId::parse(&session).map_err(StoreError::invalid)?;
        if let Some(parent) = &value.message.parent {
            let renamed = self.ids.message(&parent.to_string())?;
            value.message.parent = Some(MessageId::parse(&renamed).map_err(StoreError::invalid)?);
        }
        let in_progress = r.completion == FinishState::InProgress
            && !groups.iter().any(|(group, _)| *group == FieldGroup::Stop);
        // The earliest place among the parses that know an order time, so
        // the message stays before what follows it in each input; a parse
        // that knows none never pulls it to the session's start.
        let order = parses
            .iter()
            .map(|m| {
                (
                    m.order_time.is_none(),
                    crate::encoding::message_order_key(m.order_time, &m.input, m.seq, m.position),
                )
            })
            .min()
            .map(|(_, order)| order)
            .expect("parses are not empty");
        let mut routes: Vec<(FieldGroup, i64, i64)> = groups
            .iter()
            .map(|(group, n)| (*group, parses[*n].input_pk, parses[*n].chain))
            .collect();
        routes.sort();
        let message = &value.message;
        let row = message_columns(
            message,
            MainRouteParse {
                session_pk,
                order: &order,
                input_pk: r.input_pk,
                chain: r.chain,
                source_message_id: (r.message != shown).then_some(r.message.as_str()),
                in_progress,
                time: crate::encoding::time_bytes(message.at, message.time_accuracy())?,
                version: &r.hash,
                original_blocks: (value.selection.block_count != value.pieces.len() as u64)
                    .then_some(value.selection.block_count),
                words: value.words,
            },
        )?;
        let stored_routes = match stored {
            Some((pk, _)) => self
                .tx()
                .prepare_cached("SELECT field_group,input_pk,chain FROM message_route WHERE message_pk=?1 ORDER BY field_group")?
                .query_map([pk], |row| <(String, i64, i64)>::try_from(row))?
                .collect::<rusqlite::Result<Vec<_>>>()?,
            None => Vec::new(),
        };
        let mut new_routes: Vec<(String, i64, i64)> = routes
            .iter()
            .map(|(group, input, chain)| (group.as_str().to_owned(), *input, *chain))
            .collect();
        new_routes.sort();
        let stored_row = match stored {
            Some((pk, _)) => Some(self.stored_message_columns(pk)?),
            None => None,
        };
        let pk = match (stored, &stored_row) {
            (Some((pk, before_session)), Some(before)) => {
                let content_same = before[..CONTENT_COLUMNS] == row[..CONTENT_COLUMNS]
                    && stored_routes == new_routes;
                if content_same {
                    // The same content may be stored again elsewhere (a
                    // reading written anew): its blocks name it there.
                    self.move_blocks(pk, &value.pieces)?;
                    self.context.changes.message(self.tx(), pk)?;
                    self.events_placed_in_input_by(shown)?;
                    if before[CONTENT_COLUMNS..] != row[CONTENT_COLUMNS..] {
                        self.update_message(pk, &row)?;
                        self.events_after(shown, false)?;
                        // The first suffix column is session_order. A moved
                        // result can change which block answers a call.
                        if before[CONTENT_COLUMNS] != row[CONTENT_COLUMNS] {
                            let calls: Vec<String> = self
                                .tx()
                                .prepare_cached(
                                    "SELECT DISTINCT call_id FROM block
                                     WHERE message_pk = ?1 AND kind = 'tool_result' AND call_id IS NOT NULL",
                                )?
                                .query_map([pk], |row| row.get(0))?
                                .collect::<rusqlite::Result<_>>()?;
                            for call in calls {
                                self.context
                                    .changes
                                    .call_result(self.tx(), session_pk, &call)?;
                                self.calls.insert((session_pk, call));
                            }
                        }
                    }
                    self.context.changes.session(session_pk);
                    return Ok(Some(session));
                }
                self.context.changes.message(self.tx(), pk)?;
                self.clear_blocks(pk)?;
                self.update_message(pk, &row)?;
                self.tx()
                    .prepare_cached("DELETE FROM message_route WHERE message_pk=?1")?
                    .execute([pk])?;
                if before_session != session_pk {
                    self.context.changes.session(before_session);
                }
                self.events_after(shown, true)?;
                pk
            }
            _ => {
                self.tx()
                    .prepare_cached(&INSERT_MESSAGE)?
                    .execute(rusqlite::params_from_iter(
                        std::iter::once(ToSqlOutput::Borrowed(ValueRef::Text(shown.as_bytes())))
                            .chain(row.iter().map(|v| ToSqlOutput::Borrowed(ValueRef::from(v)))),
                    ))?;
                let pk = self.tx().last_insert_rowid();
                self.context.changes.new_message(pk);
                self.events_after(shown, true)?;
                pk
            }
        };
        self.context.changes.session(session_pk);
        self.insert_blocks(pk, session_pk, &value)?;
        for (group, input, chain) in &routes {
            self.tx()
                .prepare_cached(
                    "INSERT INTO message_route(message_pk,field_group,input_pk,chain) VALUES (?1,?2,?3,?4)",
                )?
                .execute(params![pk, group.as_str(), input, chain])?;
        }
        self.written += 1;
        Ok(Some(session))
    }

    /// A message shown whole from one parse is unchanged when its row
    /// already shows that parse, in its session and place, and its blocks
    /// name that parse's stored content: nothing is read or written for it.
    fn unchanged(
        &mut self,
        shown: &str,
        r: &SessionMessageParse,
        stored: Option<(i64, i64)>,
    ) -> Result<bool> {
        let Some((pk, session_pk)) = stored else {
            return Ok(false);
        };
        let session = self.ids.session(&r.session)?;
        if self.session_pk(&session)? != Some(session_pk) {
            return Ok(false);
        }
        // A sparse parse can show blocks its other sources hold.
        if !r.layout.is_complete() {
            return Ok(false);
        }
        let order = crate::encoding::message_order_key(r.order_time, &r.input, r.seq, r.position);
        let in_progress = r.completion == FinishState::InProgress;
        let same = self.tx().exists(
            "SELECT EXISTS(SELECT 1 FROM message WHERE pk=?1 AND version_hash IS ?2 AND original_blocks IS NULL
                 AND input_pk=?3 AND source_chain=?4 AND source_message_id IS ?5
                 AND session_order=?6 AND in_progress=?7)
             AND NOT EXISTS(SELECT 1 FROM message_route WHERE message_pk=?1)
             AND NOT EXISTS(SELECT 1 FROM block WHERE message_pk=?1 AND (content_group IS NOT ?8
                 OR content_start < ?9 OR content_start >= ?9 + ?10))",
            params![
                pk,
                r.hash,
                r.input_pk,
                r.chain,
                (r.message != shown).then_some(r.message.as_str()),
                order,
                in_progress,
                r.stored.group,
                r.stored.start,
                r.stored.length
            ],
        )?;
        if same {
            self.context.changes.message(self.tx(), pk)?;
            self.context.changes.session(session_pk);
        }
        Ok(same)
    }

    /// Points a message's blocks at the pieces given, where they differ.
    fn move_blocks(&self, message_pk: i64, pieces: &[crate::content::ContentPiece]) -> Result<()> {
        let stored = self
            .tx()
            .prepare_cached(
                "SELECT position,content_group,content_start,content_length,data_length FROM block
                 WHERE message_pk=?1 ORDER BY position",
            )?
            .query_map([message_pk], |r| {
                Ok((r.get::<_, i64>(0)?, crate::content::ContentPiece::of(r, 1)?))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        for (idx, before) in stored {
            let piece = usize::try_from(idx)
                .ok()
                .and_then(|idx| pieces.get(idx))
                .ok_or_else(|| StoreError::Invalid("a shown block has no piece".into()))?;
            if *piece != before {
                self.tx()
                    .prepare_cached(
                        "UPDATE block SET content_group=?3,content_start=?4,content_length=?5,data_length=?6
                         WHERE message_pk=?1 AND position=?2",
                    )?
                    .execute(params![
                        message_pk,
                        idx,
                        piece.group,
                        piece.start,
                        piece.length,
                        piece.data_length
                    ])?;
            }
        }
        Ok(())
    }

    fn stored_message_columns(&self, pk: i64) -> Result<Vec<Value>> {
        let mut statement = self.tx().prepare_cached(&format!(
            "SELECT {} FROM message WHERE pk=?1",
            MESSAGE_COLUMNS.join(",")
        ))?;
        Ok(statement.query_row([pk], |row| {
            (0..MESSAGE_COLUMNS.len())
                .map(|n| row.get::<_, Value>(n))
                .collect::<rusqlite::Result<Vec<_>>>()
        })?)
    }

    fn update_message(&self, pk: i64, row: &[Value]) -> Result<()> {
        self.tx()
            .prepare_cached(&format!(
                "UPDATE message SET {} WHERE pk=?1",
                MESSAGE_COLUMNS
                    .iter()
                    .enumerate()
                    .map(|(n, column)| format!("{column}=?{}", n + 2))
                    .collect::<Vec<_>>()
                    .join(",")
            ))?
            .execute(rusqlite::params_from_iter(
                std::iter::once(Value::Integer(pk)).chain(row.iter().cloned()),
            ))?;
        Ok(())
    }

    /// The events placed after a message move with it: their place in the
    /// transcript changes, and those that take their place in the input
    /// from the message's parse are composed again.
    fn events_after(&mut self, message: &str, placement: bool) -> Result<()> {
        let rows = self
            .tx()
            .prepare_cached(
                "SELECT pk,coalesce(stated_id,id) FROM event WHERE after_message_id=?1",
            )?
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

    /// The events that take their place in their input from the statement
    /// a message is shown from are composed again: the statement may have
    /// moved in its input while the message's row stayed as it was.
    fn events_placed_in_input_by(&mut self, message: &str) -> Result<()> {
        let ids = self
            .tx()
            .prepare_cached(
                "SELECT coalesce(stated_id,id) FROM event
                 WHERE after_message_id=?1 AND stated_position IS NOT NULL",
            )?
            .query_map([message], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        self.events.extend(ids);
        Ok(())
    }

    fn remove_message(&mut self, pk: i64, session_pk: i64, id: &str) -> Result<()> {
        self.context.changes.message(self.tx(), pk)?;
        self.clear_blocks(pk)?;
        self.tx()
            .execute("DELETE FROM message_route WHERE message_pk=?1", [pk])?;
        self.events_after(id, true)?;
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

    fn insert_blocks(
        &mut self,
        message_pk: i64,
        session_pk: i64,
        value: &ParsedMessage,
    ) -> Result<()> {
        let m = &value.message;
        if value.pieces.len() != m.blocks.len() || value.text_ids.len() != m.blocks.len() {
            return Err(StoreError::Invalid(
                "prepared message differs from its parsed blocks".into(),
            ));
        }
        value.selection.validate(m.blocks.len())?;
        let origin = m.session.origin().as_str().to_owned();
        let at = m.at.map(Timestamp::unix_ms);
        let mut insert = self.tx().prepare_cached(
            "INSERT INTO block(message_pk, session_pk, position, kind, text_id, content_group,
                 content_start, content_length, data_length, call_id, blob_hash, media_type,
                 file_name, size, url, direction, encrypted, other_type, source_position)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19)",
        )?;
        for (idx, (block, piece)) in m.blocks.iter().zip(&value.pieces).enumerate() {
            let ordinal = value.selection.block_ordinals[idx];
            let source_position = (ordinal != idx as u64).then(|| ordinal.to_string());
            let facts = block_facts(block);
            let call_id = facts
                .call_id
                .as_deref()
                .map(|id| self.ids.call(&origin, id))
                .transpose()?;
            let [
                blob_hash,
                media_type,
                file_name,
                size,
                url,
                direction,
                encrypted,
                other_type,
            ] = &facts.tail;
            insert.execute(params![
                message_pk,
                session_pk,
                idx as i64,
                facts.kind,
                value.text_ids[idx],
                piece.group,
                piece.start,
                piece.length,
                piece.data_length,
                call_id,
                blob_hash,
                media_type,
                file_name,
                size,
                url,
                direction,
                encrypted,
                other_type,
                source_position,
            ])?;
            let block_pk = self.tx().last_insert_rowid();
            if let Some(call_id) = &call_id {
                self.calls.insert((session_pk, call_id.clone()));
            }
            if let Some(facts) = call_facts(block) {
                let call = Call {
                    session_pk,
                    block_pk,
                    call_id: call_id.clone(),
                    at,
                    facts,
                };
                self.insert_call(&call, &Pairing::unpaired())?;
            }
        }
        Ok(())
    }

    /// Writes a tool call's row with its pairing.
    fn insert_call(&self, call: &Call, pairing: &Pairing) -> Result<()> {
        self.tx()
            .prepare_cached(
                "INSERT INTO tool_call(session_pk, call_block_pk, call_id, at, tool, action,
                     command, path, outcome, outcome_reason, run_by_script, command_norm,
                     result_message_id, result_position, exit_code, result_at, reported_duration_ms)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)",
            )?
            .execute(params![
                call.session_pk,
                call.block_pk,
                call.call_id,
                call.at,
                call.facts.tool,
                call.facts.action,
                call.facts.command,
                call.facts.path,
                pairing.outcome,
                pairing.reason,
                call.facts.run_by_script,
                call.facts.command_norm,
                pairing.message(),
                pairing.position(),
                pairing.exit,
                pairing.result_at,
                pairing.duration,
            ])?;
        Ok(())
    }

    /// Pairs each touched call with its result: the first tool_result block
    /// with its call ID in session order. An outcome learned after the
    /// result, for a call run in the background, is the call's outcome.
    fn pair_calls(&mut self, stated: BTreeSet<(String, String)>) -> Result<()> {
        let mut calls = std::mem::take(&mut self.calls);
        for (session, call) in stated {
            let shown = self.ids.session(&session)?;
            if let Some(pk) = self.session_pk(&shown)? {
                calls.insert((pk, call));
            }
        }
        for (session_pk, call_id) in calls {
            let session: Option<String> = self
                .tx()
                .scalar_optional("SELECT id FROM session WHERE pk=?1", [session_pk])?;
            let Some(session) = session else { continue };
            if !self.tx().exists(
                "SELECT EXISTS(SELECT 1 FROM tool_call WHERE session_pk=?1 AND call_id=?2)",
                params![session_pk, call_id],
            )? {
                continue;
            }
            let result: Option<(String, i64, crate::content::ContentPiece, Option<i64>)> = self
                .tx()
                .prepare_cached(
                    "SELECT m.id,b.position,b.content_group,b.content_start,b.content_length,b.data_length,m.at
                     FROM block b JOIN message m ON m.pk=b.message_pk
                     WHERE b.session_pk=?1 AND b.call_id=?2 AND b.kind='tool_result'
                     ORDER BY m.session_order,m.id,b.position LIMIT 1",
                )?
                .query_row(params![session_pk, call_id], |r| {
                    Ok((r.get(0)?, r.get(1)?, crate::content::ContentPiece::of(r, 2)?, r.get(6)?))
                })
                .optional()?;
            let result = match result {
                Some((message, idx, piece, at)) => {
                    let block: Block = self.reader.json(self.context.tx, piece.body())?;
                    Some((message, idx, ResultOutcome::of(&block), at))
                }
                None => None,
            };
            let background = self.background_outcome(&session, &call_id)?;
            let columns = Pairing::of(result, background.as_ref());
            // An unanswered call keeps the reason its session summary gave it.
            let same = self.tx().exists(
                &format!(
                    "SELECT NOT EXISTS(SELECT 1 FROM tool_call WHERE session_pk=?1 AND call_id=?2 AND NOT (
                         result_message_id IS ?3 AND result_position IS ?4 AND outcome IS ?5
                         AND outcome_reason IS {SUMMARY_REASON}
                         AND exit_code IS ?7 AND result_at IS ?8 AND reported_duration_ms IS ?9))"
                ),
                params![session_pk, call_id, columns.message(), columns.position(), columns.outcome, columns.reason, columns.exit, columns.result_at, columns.duration, columns.reason_from_summary()],
            )?;
            if same {
                continue;
            }
            self.context
                .changes
                .call_result(self.tx(), session_pk, &call_id)?;
            self.context.changes.session(session_pk);
            self.tx()
                .prepare_cached(&format!(
                    "UPDATE tool_call SET result_message_id=?3,result_position=?4,outcome=?5,
                         outcome_reason={SUMMARY_REASON},
                         exit_code=?7,result_at=?8,reported_duration_ms=?9
                     WHERE session_pk=?1 AND call_id=?2"
                ))?
                .execute(params![
                    session_pk,
                    call_id,
                    columns.message(),
                    columns.position(),
                    columns.outcome,
                    columns.reason,
                    columns.exit,
                    columns.result_at,
                    columns.duration,
                    columns.reason_from_summary()
                ])?;
        }
        Ok(())
    }

    /// The background outcome the parses of a session state for a call:
    /// each input's newest chain's last statement, then route precedence,
    /// then the first input ID.
    fn background_outcome(
        &mut self,
        session: &str,
        call: &str,
    ) -> Result<Option<polylogue_model::BackgroundUpdate>> {
        let mut found: Vec<(i64, i64, i64, String, Route, String)> = Vec::new();
        for stated in self.ids.stated(session)? {
            let rows = self
                    .tx()
                    .prepare_cached(
                        "SELECT o.input_pk,o.chain,o.position,i.id,i.route,o.body FROM background_outcome o
                         JOIN input_key i ON i.pk=o.input_pk WHERE o.session_id=?1 AND o.call_id=?2",
                    )?
                    .query_map(params![stated, call], |r| {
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
        self.facts
            .keep_newest_chains(self.context.tx, &mut found, |o| (o.0, o.1))?;
        let best = found.into_iter().min_by(|a, b| {
            (FieldGroup::Content.rank(a.4), &a.3, std::cmp::Reverse(a.2)).cmp(&(
                FieldGroup::Content.rank(b.4),
                &b.3,
                std::cmp::Reverse(b.2),
            ))
        });
        best.map(|(.., body)| Ok(serde_json::from_str(&body)?))
            .transpose()
    }

    /// Composes one shown document: the newest source time, then route
    /// precedence, then the content hash.
    fn compose_document(&mut self, id: &str) -> Result<()> {
        let mut found = self
            .tx()
            .prepare_cached(
                "SELECT i.id,r.input_pk,r.chain,r.route,r.at,r.hash,r.source_start,r.source_start+r.source_length
                 FROM document_parse r JOIN input_key i ON i.pk=r.input_pk WHERE r.document_id=?1",
            )?
            .query_map([id], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, i64>(2)?,
                    r.name::<Route>(3)?,
                    r.get::<_, Option<i64>>(4)?,
                    r.get::<_, Vec<u8>>(5)?,
                    r.get::<_, i64>(6)?,
                    r.get::<_, i64>(7)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        self.facts
            .keep_newest_chains(self.context.tx, &mut found, |r| (r.1, r.2))?;
        let stored: Option<(i64, Vec<u8>)> = self
            .tx()
            .prepare_cached("SELECT pk,version_hash FROM document WHERE id=?1")?
            .query_row([id], |r| <(i64, Vec<u8>)>::try_from(r))
            .optional()?;
        let winner = compose::document(
            &found
                .iter()
                .map(|r| compose::DocumentParse {
                    input: &r.0,
                    time: r.4.and_then(Timestamp::from_unix_ms),
                    route: r.3,
                    hash: &r.5,
                })
                .collect::<Vec<_>>(),
        );
        let Some(winner) = winner.map(|n| &found[n]) else {
            if let Some((pk, _)) = stored {
                self.tx()
                    .execute("DELETE FROM document_block WHERE document_pk=?1", [pk])?;
                self.tx()
                    .execute("DELETE FROM document WHERE pk=?1", [pk])?;
            }
            return Ok(());
        };
        let (input_pk, chain, start, length) = (winner.1, winner.2, winner.6, winner.7 - winner.6);
        if let Some((pk, hash)) = &stored
            && *hash == winner.5
        {
            self.tx()
                .prepare_cached(
                    "UPDATE document SET input_pk=?2,source_chain=?3,source_start=?4,source_length=?5,commit_number=?6
                     WHERE pk=?1 AND NOT (input_pk IS ?2 AND source_chain IS ?3 AND source_start IS ?4 AND source_length IS ?5)",
                )?
                .execute(params![pk, input_pk, chain, start, length, self.context.counter])?;
            return Ok(());
        }
        let (document, text_ids) = parses::read_document(self.tx(), input_pk, chain, id)?
            .ok_or_else(|| StoreError::Invalid("a document parse has no body".into()))?;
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
                        StoreError::Invalid("a document parse's text reference is missing".into())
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

/// The reason a pairing gives a call's row: `?6`, or the stored reason when
/// the pairing leaves it to the session summary (`?10`) and the summary has
/// set one.
const SUMMARY_REASON: &str =
    "(CASE WHEN ?10 AND outcome_reason IN ('no_result','passed_without_result')
     THEN outcome_reason ELSE ?6 END)";

/// What a call's pairing with its result sets on its row.
struct Pairing {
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
    /// A call no result answers. Its reason is the session summary's
    /// (`summary/tool_calls.rs`): whether the session went past the call
    /// depends on the rows after it.
    fn unpaired() -> Self {
        Self {
            result: None,
            outcome: "unknown".into(),
            reason: None,
            exit: None,
            result_at: None,
            duration: None,
        }
    }

    /// The pairing of a call with its first result, a (message ID, block
    /// index, what the result block says, message time), and with the
    /// outcome learned after it for a call run in the background, which wins.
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
        // unanswered call's reason to the session summary too.
        if !answered
            && columns.outcome == "unknown"
            && columns.reason.as_deref() == Some("no_result")
        {
            columns.reason = None;
        }
        columns
    }

    /// The call's reason is the session summary's, which composition keeps
    /// as stored ([`Pairing::unpaired`]).
    fn reason_from_summary(&self) -> bool {
        self.result.is_none() && self.outcome == "unknown" && self.reason.is_none()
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

/// The main parse of a shown message and what it is shown with.
pub(super) struct MainRouteParse<'a> {
    pub session_pk: i64,
    /// The words of the main parse's text blocks.
    pub words: i64,
    pub order: &'a [u8],
    pub input_pk: i64,
    pub chain: i64,
    pub source_message_id: Option<&'a str>,
    pub in_progress: bool,
    pub time: Vec<u8>,
    pub version: &'a [u8],
    pub original_blocks: Option<u64>,
}

/// The message columns composition writes. The first [`CONTENT_COLUMNS`]
/// are its content and session; the rest are where its main parse is.
const MESSAGE_COLUMNS: &[&str] = &[
    "session_pk",
    "version_hash",
    "original_blocks",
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
    "cache_write_1h_tokens",
    "reasoning_tokens",
    "speed",
    "service_tier",
    "provider_cost_nusd",
    "cost_nusd",
    "stop_reason",
    "duration_ms",
    "words",
    "attrs_json",
    "session_order",
    "input_pk",
    "source_chain",
    "source_message_id",
    "in_progress",
];
// A changed message start must rewrite its calls' copies of that start.
const CONTENT_COLUMNS: usize = 27;
/// Where the columns a plan leaves to the writer are in [`MESSAGE_COLUMNS`].
const SESSION_COLUMN: usize = 0;
const AT_COLUMN: usize = 7;
const ORDER_COLUMN: usize = 27;
const INPUT_COLUMN: usize = 28;
const CHAIN_COLUMN: usize = 29;

pub(super) fn message_columns(m: &Message, main: MainRouteParse<'_>) -> Result<Vec<Value>> {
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
    let time = crate::encoding::TimeColumns::of(m.at, m.time_accuracy());
    let u = &m.usage;
    // A count beyond SQLite's integer range is unknown, never wrapped.
    let n = |x: Option<u64>| x.and_then(|x| i64::try_from(x).ok());
    let int = |x: Option<i64>| x.map_or(Value::Null, Value::Integer);
    let text = |x: Option<String>| x.map_or(Value::Null, Value::Text);
    Ok(vec![
        Value::Integer(main.session_pk),
        Value::Blob(main.version.to_vec()),
        text(main.original_blocks.map(|n| n.to_string())),
        Value::Text(name(&m.role)),
        Value::Text(author.as_str().to_owned()),
        text(m.prompt_kind.map(|k| name(&k))),
        text(m.model.clone()),
        int(time.at),
        int(time.until),
        text(time.precision_name().map(str::to_owned)),
        Value::Blob(main.time),
        text(m.parent.as_ref().map(ToString::to_string)),
        int(n(u.input)),
        int(n(u.output)),
        int(n(u.cached_input)),
        int(n(u.cache_write)),
        // The five-minute part is known only when the one-hour part is.
        int(u
            .cache_write_1h
            .and(u.cache_write)
            .and_then(|w| i64::try_from(w.saturating_sub(u.cache_write_1h.unwrap_or(0))).ok())),
        int(n(u.cache_write_1h)),
        int(n(u.reasoning)),
        text(u.speed.clone()),
        text(u.service_tier.clone()),
        int(reported_nusd(m.reported_cost_usd.as_ref())),
        // The cost derivation's value, written with the row so a first
        // build's derive does not rewrite every priced message.
        int(polylogue_model::Catalog::active().cost_nusd(
            m.model.as_deref(),
            m.at.map(polylogue_model::Timestamp::unix_ms),
            u,
        )),
        text(m.stop_reason.clone()),
        int(n(m.duration_ms)),
        Value::Integer(main.words),
        text(attrs),
        Value::Blob(main.order.to_owned()),
        Value::Integer(main.input_pk),
        Value::Integer(main.chain),
        text(main.source_message_id.map(str::to_owned)),
        Value::Integer(i64::from(main.in_progress)),
    ])
}

static INSERT_MESSAGE: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
    format!(
        "INSERT INTO message(id,{}) VALUES (?1,{})",
        MESSAGE_COLUMNS.join(","),
        (2..=MESSAGE_COLUMNS.len() + 1)
            .map(|n| format!("?{n}"))
            .collect::<Vec<_>>()
            .join(",")
    )
});

pub(crate) fn outcome_columns(o: &ToolOutcome) -> (&'static str, Option<String>, Option<i64>) {
    let (reason, exit) = match o {
        ToolOutcome::Ok | ToolOutcome::Error { reason: None } => (None, None),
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
