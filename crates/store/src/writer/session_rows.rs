//! The session rows (session, message, message_route, block, tool_call,
//! event, link, document) computed from the parses present
//! (docs/architecture.md, composition). The row of a message or event
//! carries the statement it is shown from ([`messages`], [`events`]). A transaction collects what its
//! parses changed ([`ChangedNames`]); before it commits, the session rows of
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
use crate::row::Columns as _;
use polylogue_model::statement as compose;
use polylogue_model::{FieldGroup, FinishState, MessageId, Route, SessionKind};
use rusqlite::types::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};

mod events;
mod insert;
mod links;
mod messages;
#[cfg(test)]
pub(crate) use events::set_events_per_page;
pub(crate) use events::{ChangedEvent, event_parses};
pub(in crate::writer) use events::{
    withdraw_unrestated as withdraw_unrestated_events, write as write_events,
};
pub(in crate::writer) use insert::{Dependents, NewBlock, NewMessage, write_messages};
pub(crate) use messages::{ChangedMessage, MessageStatement};
pub(crate) use messages::{one as message_statement, statements_of as message_statements};
pub(in crate::writer) use messages::{
    read as read_messages_of_step, validate_sparse,
    withdraw_unrestated as withdraw_unrestated_messages, write as write_messages_of_step,
};
#[cfg(test)]
pub(crate) use {
    events::statement_reads as event_statement_reads,
    messages::statement_reads as message_statement_reads,
};

/// Whether some event statement names the stated session `?1`: on a row
/// shown in it, on a row shown in another session, or beside a row. Each is
/// found by the session; the `event_parse` view would read every event.
pub(crate) const SESSION_STATED_BY_AN_EVENT: &str =
    "SELECT EXISTS(SELECT 1 FROM event_other_parse WHERE session_id=?1)
         OR EXISTS(SELECT 1 FROM event WHERE stated_session=?1)
         OR EXISTS(SELECT 1 FROM session s JOIN event e ON e.session_pk=s.pk
                   WHERE s.id=?1 AND e.stated_session IS NULL)";

/// Whether some parse states the facts of the stated session `?1` or a
/// message of it: each place a statement can be is asked by the session.
pub(crate) const SESSION_STATED_WITH_A_TRANSCRIPT: &str =
    "SELECT EXISTS(SELECT 1 FROM session_parse WHERE session_id=?1)
         OR EXISTS(SELECT 1 FROM message_other_parse WHERE session_id=?1)
         OR EXISTS(SELECT 1 FROM message WHERE stated_session=?1)
         OR EXISTS(SELECT 1 FROM session s JOIN message m ON m.session_pk=s.pk
                   WHERE s.id=?1 AND m.stated_session IS NULL)";

/// Which messages can read a changed fact, in increasing order of scope.
/// A claim in another session can lend a parent only if it resolves there.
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
    pub catalog: &'a polylogue_model::Catalog,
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
/// of messages composed and the number of message rows written, changed or
/// removed.
pub(crate) fn compose(context: &Context<'_>, touched: ChangedNames) -> Result<(u64, u64)> {
    let mut work = CompositionWork::new(context, Identities::new(context.tx));
    let result = work.run(touched);
    super::record::message_reads(work.headers.work);
    result?;
    Ok((work.composed, work.written))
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
    export_observed: HashMap<(i64, i64), Option<i64>>,
    kinds: HashMap<(i64, i64), HashMap<String, Option<SessionKind>>>,
    chatgpt_starts: HashMap<(i64, i64, String), Option<Timestamp>>,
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
    /// Texts a cleared block named; those nothing names any more leave.
    released_texts: BTreeSet<i64>,
    alternate_holds: parses::AlternateTextHolds,
    /// Messages to compose because a statement of theirs came off the row
    /// of another message, by shown ID.
    displaced: Vec<String>,
    /// The parents each message's statements state, by shown session and
    /// stated ID: statements do not change while a run composes.
    stated_parents: HashMap<(String, String), Vec<String>>,
    headers: messages::MessageHeaders,
    composed: u64,
    written: u64,
    reader: crate::content::Reader,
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
            released_texts: BTreeSet::new(),
            alternate_holds: parses::AlternateTextHolds::default(),
            displaced: Vec::new(),
            stated_parents: HashMap::new(),
            headers: messages::MessageHeaders::default(),
            composed: 0,
            written: 0,
            reader: crate::content::Reader::with_group_cache(),
        }
    }
}

impl<'c> CompositionWork<'_, 'c> {
    fn tx(&self) -> &'c Connection {
        self.context.tx
    }

    fn run(&mut self, mut touched: ChangedNames) -> Result<()> {
        let event_groups = self.changed_event_groups(&mut touched)?;
        let ChangedNames {
            sessions,
            whole,
            messages,
            repeats,
            message_facts,
            events,
            newly_stated,
            links,
            documents,
            calls,
            unpaired,
            released_texts,
            alternate_holds,
            released_groups,
            replaced: _,
            inserted: _,
            counter: _,
            capture_counts_changed: _,
        } = touched;
        self.calls.extend(unpaired);
        self.released_texts = released_texts;
        self.alternate_holds = alternate_holds;
        // Sessions composed whole, by the names given when each was named
        // and by the sessions those names are shown as now: every message,
        // event and link stated under their names, and every row they show
        // now, is composed from the statements present, each composed
        // message's calls are paired again, and every summary of the
        // session starts again from its first row.
        let mut whole_sessions = BTreeSet::new();
        for stated in &whole {
            whole_sessions.insert(stated.clone());
            whole_sessions.insert(self.ids.session(stated)?);
        }
        let mut message_ids = BTreeMap::<String, WithContentPlace<()>>::new();
        let mut withdrawn = BTreeSet::<messages::StatementKey>::new();
        for (message, change) in messages {
            withdrawn.extend(change.withdrawn);
            // A stated ID is shown as itself or, for a copy's statement of
            // it, under the ID it has in the session that records the copy.
            for shown in [self.ids.message(&message)?, message] {
                let work = message_ids.entry(shown).or_default();
                if let Some(place) = change.place {
                    work.record(place);
                }
            }
        }
        let tx = self.tx();
        // Resolve old and new source names together at the accepted cut.
        // Whole composition also visits every row previously shown there.
        let mut scopes = BTreeMap::new();
        for (stated, scope) in message_facts {
            let shown = self.ids.session(&stated)?;
            let work = scopes.entry(shown).or_insert(scope);
            *work = (*work).max(scope);
        }
        for session in &whole_sessions {
            scopes.insert(session.clone(), MessageScope::Whole);
        }
        for (session, scope) in scopes {
            self.name_stated_messages(&session, scope, &mut message_ids)?;
        }
        for session in &whole_sessions {
            if let Some(pk) = self.session_pk(session)? {
                messages::visit_shown_carriers(tx, pk, |shown, id, stated| {
                    let owner = self.ids.session(stated.unwrap_or(session))?;
                    let next = self.ids.named_in(&owner, id)?;
                    message_ids.entry(shown).or_default();
                    message_ids.entry(next).or_default();
                    Ok(())
                })?;
            }
        }
        let whole_sessions: Vec<String> = whole_sessions.into_iter().collect();
        let mut session_work: BTreeSet<String> = whole_sessions.iter().cloned().collect();
        for stated in &sessions {
            session_work.insert(self.ids.session(stated)?);
            session_work.insert(stated.clone());
        }
        // Moving a carrier can uncover another affected key. Placement
        // cannot change an already reduced key: its inputs were selected
        // by final identity from both carriers and alternates.
        let mut composed = BTreeSet::new();
        let mut pending: Vec<_> = in_content_order(message_ids, true)
            .map(|(message, ())| message)
            .collect();
        while !pending.is_empty() {
            for message in pending.drain(..) {
                if !composed.contains(&message) {
                    session_work.extend(self.compose_message(
                        &message,
                        &mut withdrawn,
                        whole_sessions.is_empty(),
                    )?);
                    composed.insert(message);
                }
            }
            std::mem::swap(&mut pending, &mut self.displaced);
        }
        // A repeated source was reduced in its savepoint. Dependencies
        // can still require a full reduction above. In either case settle
        // events, calls and summaries just once at the published cut.
        for (id, (pk, session_pk)) in repeats {
            if !composed.contains(&id) {
                self.composed += 1;
                self.context.changes.message(tx, pk)?;
                self.compose_dependents(pk, &id, session_pk)?;
            }
        }
        self.pair_calls(calls)?;
        self.compose_events(event_groups, events, &whole_sessions)?;
        self.compose_links(links, &whole_sessions)?;
        for document in documents {
            self.compose_document(&document)?;
        }
        for session in session_work {
            self.settle_session(&session)?;
        }
        for stated in newly_stated {
            let shown = self.ids.session(&stated)?;
            if let Some(pk) = self.session_pk(&shown)? {
                self.context.changes.newly_stated(pk);
            }
        }
        // Whatever composition found changed or unchanged in their rows,
        // the sessions composed whole are summarized again from the start.
        for session in &whole_sessions {
            if let Some(pk) = self.session_pk(session)? {
                self.context.changes.whole_session(pk);
            }
        }
        std::mem::take(&mut self.alternate_holds).apply(tx, &mut self.released_texts)?;
        parses::remove_released_texts(tx, &self.released_texts)?;
        parses::remove_released_groups(self.tx(), &released_groups)?;
        Ok(())
    }

    fn name_stated_messages(
        &mut self,
        session: &str,
        scope: MessageScope,
        messages: &mut BTreeMap<String, WithContentPlace<()>>,
    ) -> Result<()> {
        let stated = self.ids.stated(session)?;
        let renamed = stated.iter().any(|name| name != session);
        for name in stated {
            messages::visit_stated_keys(self.context.tx, &name, session, scope, |id, place| {
                if renamed {
                    let shown = self.ids.named_in(session, id)?;
                    messages.entry(shown).or_default().record(place);
                } else if let Some(work) = messages.get_mut(id) {
                    work.record(place);
                } else {
                    messages.insert(
                        id.to_owned(),
                        WithContentPlace {
                            at: Some(place),
                            value: (),
                        },
                    );
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// The ID the message a statement states is shown with: the stated ID
    /// as a row of the statement's session names it
    /// ([`Identities::named_in`]).
    fn shown_message(&mut self, held: &MessageStatement) -> Result<String> {
        let session = self.ids.session(&held.session)?;
        self.ids.named_in(&session, &held.id)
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
        #[cfg(test)]
        crate::writer::record::SETTLED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let stated = self.ids.stated(session)?;
        // A session is a stub while only events name it: no parse states
        // its facts or a message of it.
        let mut own = false;
        let mut stated_at_all = false;
        for id in &stated {
            own |= self.tx().exists(SESSION_STATED_WITH_A_TRANSCRIPT, [id])?;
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

    fn update_message(&self, sql: &str, pk: i64, row: &[Value]) -> Result<()> {
        self.tx()
            .prepare_cached(sql)?
            .execute(rusqlite::params_from_iter(
                row.iter().chain(std::iter::once(&Value::Integer(pk))),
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

    fn remove_message(&mut self, pk: i64, session_pk: i64, id: &str) -> Result<()> {
        self.context.changes.message(self.tx(), pk)?;
        self.clear_blocks(pk)?;
        self.tx()
            .execute("DELETE FROM message_route WHERE message_pk=?1", [pk])?;
        self.events_after(id, true)?;
        // The statements beside the row state a message that is shown
        // elsewhere now or not at all: they stand beside no row until that
        // message is composed, which follows.
        let beside: Vec<(String, String)> = self
            .tx()
            .prepare_cached(
                "UPDATE message_other_parse SET message_pk=NULL WHERE message_pk=?1
                 RETURNING message_id, session_id",
            )?
            .query_map([pk], |row| <(String, String)>::try_from(row))?
            .collect::<rusqlite::Result<_>>()?;
        for (stated, session) in beside {
            let session = self.ids.session(&session)?;
            let message = self.ids.named_in(&session, &stated)?;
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
    /// with its call ID in session order. An outcome learned after the
    /// result, for a call run in the background, is the call's outcome.
    fn pair_calls(&mut self, stated: BTreeSet<(String, String)>) -> Result<()> {
        let mut calls = std::mem::take(&mut self.calls);
        for (session, call) in stated {
            let shown = self.ids.session(&session)?;
            if let Some(pk) = self.session_pk(&shown)? {
                // An outcome stated under a copy names the call as the copy
                // does; the call's row has the name it is shown with.
                let origin = shown.split_once(':').map_or("", |(origin, _)| origin);
                let call = self.ids.call(&shown, origin, &call)?;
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
            let same = self.tx().exists(
                "SELECT NOT EXISTS(SELECT 1 FROM tool_call WHERE session_pk=?1 AND call_id=?2 AND NOT (
                     result_message_id IS ?3 AND result_position IS ?4 AND outcome IS ?5
                     AND outcome_reason IS ?6
                     AND exit_code IS ?7 AND result_at IS ?8 AND reported_duration_ms IS ?9))",
                params![session_pk, call_id, columns.message(), columns.position(), columns.outcome, columns.reason, columns.exit, columns.result_at, columns.duration],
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
                         outcome_reason=?6,exit_code=?7,result_at=?8,reported_duration_ms=?9
                     WHERE session_pk=?1 AND call_id=?2",
                )?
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
        let origin = session.split_once(':').map_or("", |(origin, _)| origin);
        for stated in self.ids.stated(session)? {
            // The call as a copy names it, where the session's name for it
            // comes from the copy's.
            let as_stated = super::identity::renamed(&format!("{origin}:{call}"), session, &stated)
                .and_then(|id| id.split_once(':').map(|(_, call)| call.to_owned()))
                .unwrap_or_else(|| call.to_owned());
            let rows = self
                    .tx()
                    .prepare_cached(
                        "SELECT o.input_pk,o.chain,o.position,i.id,i.route,o.body FROM background_outcome o
                         JOIN input_key i ON i.pk=o.input_pk
                         WHERE o.session_id=?1 AND o.call_id IN (?2, ?3)",
                    )?
                    .query_map(params![stated, call, as_stated], |r| {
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

    /// Composes one shown document from the available source versions.
    fn compose_document(&mut self, id: &str) -> Result<()> {
        let mut found = self
            .tx()
            .prepare_cached(
                "SELECT i.id,r.input_pk,r.chain,r.route,r.hash,r.source_start,r.source_start+r.source_length,r.body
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
                .map(|r| {
                    let order = if found.len() > 1 {
                        parses::document_source_order(&r.7)?
                    } else {
                        parses::DocumentSourceOrder::default()
                    };
                    Ok(compose::DocumentClaim {
                        input: &r.0,
                        source_order: order.revision(),
                        time: order.source_time,
                        route: r.3,
                        hash: &r.4,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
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
        let (input_pk, chain, start, length) = (winner.1, winner.2, winner.5, winner.6 - winner.5);
        if let Some((pk, hash)) = &stored
            && *hash == winner.4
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
    /// A call no result answers. Its row gives no reason: whether the
    /// session went past the call depends on the rows after it, and is read
    /// from them ([`crate::session_sql::call_reason`]).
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
        // unanswered call's reason to be read from the rows too.
        if !answered
            && columns.outcome == "unknown"
            && columns.reason.as_deref() == Some("no_result")
        {
            columns.reason = None;
        }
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
];

/// Every message column a row is written with. The first
/// [`CONTENT_COLUMNS`] are its session and content; the rest are where it is
/// placed and the statement it is shown from.
static MESSAGE_COLUMNS: std::sync::LazyLock<Vec<&'static str>> = std::sync::LazyLock::new(|| {
    let mut columns = vec![
        "session_pk",
        "version_hash",
        "blocks_hash",
        "original_blocks",
    ];
    columns.extend(VALUE_COLUMNS);
    columns.extend([
        "session_order",
        "input_pk",
        "source_chain",
        "stated_id",
        "in_progress",
        "source_start",
        "source_length",
        "position",
        "record_position",
        "order_time",
        "route",
        "finish_state",
        "id_kind",
        "response_key",
        "content_name",
        "content_group",
        "content_start",
        "content_length",
        "block_shape",
        "text_keys",
        "stated_session",
        "stated_at",
    ]);
    columns
});
// A changed message start must rewrite its calls' copies of that start.
const CONTENT_COLUMNS: usize = 4 + VALUE_COLUMNS.len();

fn message_update(columns: &[&str]) -> String {
    let assignments = columns
        .iter()
        .map(|name| format!("{name}=?"))
        .collect::<Vec<_>>()
        .join(",");
    format!("UPDATE message SET {assignments} WHERE pk=?")
}

static UPDATE_MESSAGE: std::sync::LazyLock<String> =
    std::sync::LazyLock::new(|| message_update(&MESSAGE_COLUMNS));
static UPDATE_PLACEMENT: std::sync::LazyLock<String> =
    std::sync::LazyLock::new(|| message_update(&MESSAGE_COLUMNS[CONTENT_COLUMNS..]));

fn message_cost(catalog: &polylogue_model::Catalog, m: &Message) -> Option<i64> {
    catalog.cost_nusd(
        m.model.as_deref(),
        m.at.map(polylogue_model::Timestamp::unix_ms),
        &m.usage,
    )
}

/// The columns of a message row its value decides ([`VALUE_COLUMNS`]).
/// `time` is its time with its accuracy and `words` the words of its text
/// blocks.
pub(super) fn value_columns(
    m: &Message,
    time: Vec<u8>,
    words: i64,
    catalog: &polylogue_model::Catalog,
) -> Vec<Value> {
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
        int(message_cost(catalog, m)),
        text(m.stop_reason.clone()),
        int(n(m.duration_ms)),
        Value::Integer(words),
        text(attrs),
    ]
}

/// What a message's row holds besides the columns its value decides.
pub(super) struct RowPlace<'a> {
    pub session_pk: i64,
    pub order: &'a [u8],
    /// The ID and session the row is shown under.
    pub shown_id: &'a str,
    pub shown_session: &'a str,
    pub in_progress: bool,
    /// The source's block count, when the row shows fewer.
    pub original_blocks: Option<u64>,
    /// The statement's own time, when the row shows another statement's.
    pub stated_at: Option<Option<i64>>,
    /// Texts the statement names separately from the shown blocks.
    pub text_keys: Option<&'a str>,
    /// The statement the row is shown from.
    pub statement: &'a MessageStatement,
}

/// A message's row ([`MESSAGE_COLUMNS`]) from the columns its value
/// decides and the statement it is shown from.
pub(super) fn message_row(values: Vec<Value>, row: &RowPlace<'_>) -> Result<Vec<Value>> {
    let held = row.statement;
    let text = |x: Option<&str>| x.map_or(Value::Null, |x| Value::Text(x.to_owned()));
    // Inserts append the row key and ID to this same buffer.
    let mut columns = Vec::with_capacity(MESSAGE_COLUMNS.len() + 2);
    columns.push(Value::Integer(row.session_pk));
    columns.push(Value::Blob(held.hash.clone()));
    columns.push(held.blocks_hash.clone().map_or(Value::Null, Value::Blob));
    columns.push(text(row.original_blocks.map(|n| n.to_string()).as_deref()));
    columns.extend(values);
    columns.extend(placement_columns(row)?);
    Ok(columns)
}

fn placement_columns(row: &RowPlace<'_>) -> Result<[Value; 22]> {
    let held = row.statement;
    let int = |x: Option<i64>| x.map_or(Value::Null, Value::Integer);
    let text = |x: Option<&str>| x.map_or(Value::Null, |x| Value::Text(x.to_owned()));
    Ok([
        Value::Blob(row.order.to_owned()),
        Value::Integer(held.input_pk),
        Value::Integer(held.chain),
        text((held.id != row.shown_id).then_some(held.id.as_str())),
        Value::Integer(i64::from(row.in_progress)),
        Value::Integer(held.start),
        Value::Integer(held.length),
        Value::Integer(held.position),
        Value::Integer(held.record_position),
        int(held.order_time),
        Value::Text(held.route.as_str().to_owned()),
        Value::Text(held.completion.as_str().to_owned()),
        Value::Text(
            if held.content_named {
                "content"
            } else {
                "native"
            }
            .to_owned(),
        ),
        text(held.response_key.as_deref()),
        text(held.content_name.as_deref()),
        Value::Integer(held.stored.group),
        Value::Integer(held.stored.start),
        Value::Integer(held.stored.length),
        held.layout.value()?,
        text(row.text_keys),
        text((held.session != row.shown_session).then_some(held.session.as_str())),
        int(row.stated_at.flatten()),
    ])
}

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
