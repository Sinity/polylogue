//! Names that belong to one chain, settled when its parse is formed.
//!
//! A parser writes names as the source writes them. Three kinds of name only
//! make sense inside one chain, and are settled here from the chain's rows
//! alone, so a chain read in one step and the same chain read in many give
//! the same parse:
//!
//! - **Responses.** A response written as several records (Claude Code
//!   writes one record per content block, sharing `message.id`) yields one
//!   row per record carrying the response key. Rows of one chain with the
//!   same session and key are one message, named by its first record, with
//!   the blocks of every record in byte order; each later record's own name
//!   becomes an alias of the message.
//! - **Content names.** A message without a native ID is written as its
//!   content name and its record's position ([`crate::content_ids`]); it is
//!   numbered by how many earlier messages of the chain have the same
//!   content name, after the records of each response have joined.
//!   A reference written the same way names the same message. Only rows the
//!   parser typed as content-named (`IdKind::Content`) are numbered, and a
//!   reference is renamed only when it names one of them: a source's own ID
//!   spelled the same way stays as written.
//! - **Aliases.** A parent, or the message an event follows, named through
//!   alias rows is the nearest message the aliases lead to; an alias row's
//!   target is stored that way too, so one lookup resolves any name.
//!
//! What a step needs from earlier steps of its chain it reads through
//! [`EarlierRows`]: the store's rows of the chain, or [`ChainNames`], the rows
//! settled earlier in the same run.
//!
//! Its output is versioned by [`crate::content_ids::PART`].

use crate::content_ids;
use polylogue_model::{
    Alias, CopyObservation, IdKind, Json, MessageId, MessageRow, Output, SessionId,
};
use std::collections::{HashMap, HashSet};

/// The rows a chain's parse already holds before the step being settled.
pub trait EarlierRows {
    /// Why the earlier rows could not be read.
    type Error;
    /// The message an earlier row of `session` with this response key
    /// formed, with its byte range.
    fn response(
        &mut self,
        session: &SessionId,
        key: &str,
    ) -> Result<Option<MessageRow>, Self::Error>;
    /// What `name` stands for, when an earlier alias row names it:
    /// `Some(None)` stands for no message.
    fn alias(&mut self, name: &MessageId) -> Result<Option<Option<MessageId>>, Self::Error>;
    /// How many earlier messages have this content name.
    fn content_count(&mut self, name: &str) -> Result<u64, Self::Error>;
    /// How many earlier messages have this content name and start before
    /// `position`: the number of the message written as `name@position`.
    fn content_before(&mut self, name: &str, position: u64) -> Result<u64, Self::Error>;
    /// The message of `session` whose first record is the chain's latest.
    fn latest_opened(&mut self, session: &SessionId) -> Result<Option<MessageId>, Self::Error>;
    /// The session of a message of the chain.
    fn session_of(&mut self, message: &MessageId) -> Result<Option<SessionId>, Self::Error>;
}

/// Why a step's names could not be settled.
#[derive(Debug, PartialEq, Eq)]
pub enum SettleError<E> {
    /// The step's own rows cannot be named: the chain's bytes are at fault.
    Content(&'static str),
    /// The chain's earlier rows could not be read.
    Lookup(E),
}

impl<E> From<&'static str> for SettleError<E> {
    fn from(problem: &'static str) -> Self {
        Self::Content(problem)
    }
}

impl<E: std::fmt::Display> std::fmt::Display for SettleError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Content(problem) => f.write_str(problem),
            Self::Lookup(error) => write!(f, "reading the chain's earlier rows: {error}"),
        }
    }
}

impl<E: std::fmt::Debug + std::fmt::Display> std::error::Error for SettleError<E> {}

impl SettleError<std::convert::Infallible> {
    /// The content problem of a settle that has no earlier rows to read.
    pub fn problem(self) -> &'static str {
        match self {
            Self::Content(problem) => problem,
            Self::Lookup(never) => match never {},
        }
    }
}

/// A step that starts a chain's parse, or restates whole conversations
/// (a capture frame), has no earlier rows to name things by.
pub struct NoEarlierRows;

/// A continuation can start with no prior committed reading of its chain.
impl<T: EarlierRows> EarlierRows for Option<T> {
    type Error = T::Error;

    fn response(
        &mut self,
        session: &SessionId,
        key: &str,
    ) -> Result<Option<MessageRow>, Self::Error> {
        self.as_mut()
            .map_or(Ok(None), |rows| rows.response(session, key))
    }
    fn alias(&mut self, name: &MessageId) -> Result<Option<Option<MessageId>>, Self::Error> {
        self.as_mut().map_or(Ok(None), |rows| rows.alias(name))
    }
    fn content_count(&mut self, name: &str) -> Result<u64, Self::Error> {
        self.as_mut().map_or(Ok(0), |rows| rows.content_count(name))
    }
    fn content_before(&mut self, name: &str, position: u64) -> Result<u64, Self::Error> {
        self.as_mut()
            .map_or(Ok(0), |rows| rows.content_before(name, position))
    }
    fn latest_opened(&mut self, session: &SessionId) -> Result<Option<MessageId>, Self::Error> {
        self.as_mut()
            .map_or(Ok(None), |rows| rows.latest_opened(session))
    }
    fn session_of(&mut self, message: &MessageId) -> Result<Option<SessionId>, Self::Error> {
        self.as_mut()
            .map_or(Ok(None), |rows| rows.session_of(message))
    }
}

impl EarlierRows for NoEarlierRows {
    type Error = std::convert::Infallible;
    fn response(&mut self, _: &SessionId, _: &str) -> Result<Option<MessageRow>, Self::Error> {
        Ok(None)
    }
    fn alias(&mut self, _: &MessageId) -> Result<Option<Option<MessageId>>, Self::Error> {
        Ok(None)
    }
    fn content_count(&mut self, _: &str) -> Result<u64, Self::Error> {
        Ok(0)
    }
    fn content_before(&mut self, _: &str, _: u64) -> Result<u64, Self::Error> {
        Ok(0)
    }
    fn latest_opened(&mut self, _: &SessionId) -> Result<Option<MessageId>, Self::Error> {
        Ok(None)
    }
    fn session_of(&mut self, _: &MessageId) -> Result<Option<SessionId>, Self::Error> {
        Ok(None)
    }
}

/// The rows settled earlier in one run over a chain, in front of the rows
/// the chain held before the run (`before`).
pub struct ChainNames<B> {
    pub before: B,
    responses: HashMap<(SessionId, String), MessageRow>,
    aliases: HashMap<MessageId, Option<MessageId>>,
    /// Start of each message of a content name, in reading order.
    content: HashMap<String, Vec<u64>>,
    /// A content name and position as written, to the number it was given.
    written: HashMap<(String, u64), u64>,
    /// Each session's message whose first record is the latest, with its start.
    opened: HashMap<SessionId, (u64, MessageId)>,
    /// Each message's session.
    sessions: HashMap<MessageId, SessionId>,
    /// About what the maps above hold, in bytes ([`Self::held_bytes`]).
    held: u64,
}

/// What one entry of the maps holds besides a response's row: its key and
/// value (IDs of a few dozen bytes each) and the map's own slot.
const ENTRY_BYTES: u64 = 256;

/// What a response's row holds, from the bytes it was read from: parsed,
/// a record's blocks and fields take up to about two and a half times its
/// bytes (measured on real Claude Code chains and on the synthetic one in
/// the sources' streaming tests), with its key beside them.
fn row_bytes(row: &MessageRow) -> u64 {
    row.end.saturating_sub(row.offset) * 5 / 2 + ENTRY_BYTES
}

impl<B: EarlierRows> ChainNames<B> {
    pub fn new(before: B) -> Self {
        Self {
            before,
            responses: HashMap::new(),
            aliases: HashMap::new(),
            content: HashMap::new(),
            written: HashMap::new(),
            opened: HashMap::new(),
            sessions: HashMap::new(),
            held: 0,
        }
    }

    /// About how many bytes the rows settled in this run hold: what a
    /// parse set aside keeps unless it lets go of them.
    pub fn held_bytes(&self) -> u64 {
        self.held
    }

    /// Settles a step and keeps what later steps of the run name it by.
    pub fn settle(&mut self, out: &mut Output) -> Result<(), SettleError<B::Error>> {
        self.settle_from(out, 0)
    }

    /// Settles a step beginning at `start`. A parser can re-emit an open
    /// message from before this byte range as a same-position upsert.
    pub fn settle_from(
        &mut self,
        out: &mut Output,
        start: u64,
    ) -> Result<(), SettleError<B::Error>> {
        let written = settle_from(out, self, start)?;
        let entry = |new: bool| if new { ENTRY_BYTES } else { 0 };
        for row in &out.messages {
            let mut new_session = false;
            let opened = self.opened.entry(row.session().clone()).or_insert_with(|| {
                new_session = true;
                (row.offset, row.message.id.clone())
            });
            if row.offset >= opened.0 {
                *opened = (row.offset, row.message.id.clone());
            }
            self.held += entry(new_session);
            let new = self
                .sessions
                .insert(row.message.id.clone(), row.session().clone())
                .is_none();
            self.held += entry(new);
            if let Some(key) = &row.response {
                self.held += row_bytes(row);
                if let Some(replaced) = self
                    .responses
                    .insert((row.session().clone(), key.clone()), row.clone())
                {
                    self.held -= row_bytes(&replaced);
                }
            }
        }
        for alias in &out.aliases {
            let new = self
                .aliases
                .insert(alias.name.clone(), alias.target.clone())
                .is_none();
            self.held += entry(new);
        }
        for number in written {
            self.content
                .entry(number.name.clone())
                .or_default()
                .push(number.source_start);
            let new = self
                .written
                .insert((number.name, number.written_at), number.occurrence)
                .is_none();
            self.held += entry(new) + 8;
        }
        Ok(())
    }
}

impl<B: EarlierRows> EarlierRows for ChainNames<B> {
    type Error = B::Error;
    fn response(
        &mut self,
        session: &SessionId,
        key: &str,
    ) -> Result<Option<MessageRow>, Self::Error> {
        match self.responses.get(&(session.clone(), key.to_owned())) {
            Some(row) => Ok(Some(row.clone())),
            None => self.before.response(session, key),
        }
    }
    fn alias(&mut self, name: &MessageId) -> Result<Option<Option<MessageId>>, Self::Error> {
        match self.aliases.get(name) {
            Some(target) => Ok(Some(target.clone())),
            None => self.before.alias(name),
        }
    }
    fn content_count(&mut self, name: &str) -> Result<u64, Self::Error> {
        let here = self.content.get(name).map_or(0, Vec::len) as u64;
        Ok(self.before.content_count(name)? + here)
    }
    fn content_before(&mut self, name: &str, position: u64) -> Result<u64, Self::Error> {
        if let Some(number) = self.written.get(&(name.to_owned(), position)) {
            return Ok(*number);
        }
        let here = self.content.get(name).map_or(0, |starts| {
            starts.iter().filter(|start| **start < position).count()
        }) as u64;
        Ok(self.before.content_before(name, position)? + here)
    }
    fn latest_opened(&mut self, session: &SessionId) -> Result<Option<MessageId>, Self::Error> {
        match self.opened.get(session) {
            Some((_, id)) => Ok(Some(id.clone())),
            None => self.before.latest_opened(session),
        }
    }
    fn session_of(&mut self, message: &MessageId) -> Result<Option<SessionId>, Self::Error> {
        match self.sessions.get(message) {
            Some(session) => Ok(Some(session.clone())),
            None => self.before.session_of(message),
        }
    }
}

/// A message given a new occurrence number in this step.
pub struct RenumberedMessage {
    pub name: String,
    pub written_at: u64,
    pub source_start: u64,
    pub occurrence: u64,
}

/// Settles the chain-local names of one step's rows against the chain's
/// earlier rows. Returns each content name and position as written with the
/// number it was given.
pub fn settle<E>(
    out: &mut Output,
    earlier: &mut dyn EarlierRows<Error = E>,
) -> Result<Vec<RenumberedMessage>, SettleError<E>> {
    settle_from(out, earlier, 0)
}

/// As [`settle`], with the first byte of this step for same-position upserts.
pub fn settle_from<E>(
    out: &mut Output,
    earlier: &mut dyn EarlierRows<Error = E>,
    start: u64,
) -> Result<Vec<RenumberedMessage>, SettleError<E>> {
    // The parser types a message named by its content (`IdKind::Content`);
    // its name as written stays a name the step's references may use after
    // joining removes the row of a response's later record.
    let written: HashSet<MessageId> = out
        .messages
        .iter()
        .filter(|row| row.id_kind == IdKind::Content)
        .map(|row| row.message.id.clone())
        .collect();
    join(out, earlier)?;
    let written = number_content(out, &written, earlier, start)?;
    for row in &out.messages {
        out.links
            .extend(crate::session_references::links(&row.message));
    }
    let mut seen = std::collections::HashSet::new();
    out.links.retain(|link| seen.insert(link.clone()));
    let mut declared = HashSet::new();
    out.copies.retain(|copy| match copy {
        CopyObservation::Source {
            run,
            expected_members,
        } => declared.insert((run.clone(), *expected_members)),
        CopyObservation::Member { .. } => true,
    });
    Ok(written)
}

/// Gives each content-named message its number and renames the references
/// to it. A name is renamed only when it names a message the parser typed
/// as content-named: one of this step (`written`), or one whose content
/// name an earlier message of the chain was given. Any other ID, however it
/// is spelled, is the source's and kept as written.
fn number_content<E>(
    out: &mut Output,
    written: &HashSet<MessageId>,
    earlier: &mut dyn EarlierRows<Error = E>,
    start: u64,
) -> Result<Vec<RenumberedMessage>, SettleError<E>> {
    let mut next: HashMap<String, u64> = HashMap::new();
    let mut given: HashMap<MessageId, MessageId> = HashMap::new();
    let mut renumbered = Vec::new();
    for row in &mut out.messages {
        if row.id_kind != IdKind::Content {
            continue;
        }
        let Some((name, position)) = content_ids::as_written(&row.message.id) else {
            continue;
        };
        let occurrence = if row.offset < start {
            // The first record's name already has an occurrence. Its
            // longer statement must neither consume nor record another.
            earlier
                .content_before(name, position)
                .map_err(SettleError::Lookup)?
        } else {
            let number = match next.get_mut(name) {
                Some(number) => number,
                None => {
                    let first = earlier.content_count(name).map_err(SettleError::Lookup)?;
                    next.entry(name.to_owned()).or_insert(first)
                }
            };
            let occurrence = *number;
            *number += 1;
            renumbered.push(RenumberedMessage {
                name: name.to_owned(),
                written_at: position,
                source_start: row.offset,
                occurrence,
            });
            occurrence
        };
        let Some(id) = content_ids::numbered(row.message.id.origin().as_str(), name, occurrence)
        else {
            return Err("a content name does not form an ID".into());
        };
        given.insert(std::mem::replace(&mut row.message.id, id.clone()), id);
    }
    // A response part's provisional name identifies its record, not
    // another occurrence of the message. Keep it as an alias key for the
    // next step and rename any references to it to the message's ID.
    for alias in &out.aliases {
        if written.contains(&alias.name)
            && let Some(target) = &alias.target
        {
            given.insert(
                alias.name.clone(),
                given.get(target).unwrap_or(target).clone(),
            );
        }
    }
    let mut rename = |id: &mut MessageId| -> Result<(), SettleError<E>> {
        if let Some(settled) = given.get(id) {
            *id = settled.clone();
            return Ok(());
        }
        let Some((name, position)) = content_ids::as_written(id) else {
            return Ok(());
        };
        // An earlier step's response part stays an alias of its message.
        if let Some(Some(target)) = earlier.alias(id).map_err(SettleError::Lookup)? {
            *id = target;
            return Ok(());
        }
        // No content-named message of the chain has this content name: the
        // ID is the source's.
        if earlier.content_count(name).map_err(SettleError::Lookup)? == 0 {
            return Ok(());
        }
        *id = content_ids::numbered(
            id.origin().as_str(),
            name,
            earlier
                .content_before(name, position)
                .map_err(SettleError::Lookup)?,
        )
        .ok_or("a content name does not form an ID")?;
        Ok(())
    };
    for row in &mut out.messages {
        if let Some(parent) = &mut row.message.parent {
            rename(parent)?;
        }
        // A tool call a source names after its message (`<message>:<n>`)
        // follows the message's settled name.
        let origin = row.message.id.origin().as_str().to_owned();
        for block in &mut row.message.blocks {
            if let polylogue_model::Block::ToolCall {
                call_id: Some(call),
                ..
            }
            | polylogue_model::Block::ToolResult {
                call_id: Some(call),
                ..
            } = block
                && let Some((head, rest)) = call.rsplit_once(':')
                && let Some(mut id) = crate::document::message_id(&origin, head)
            {
                let written = id.clone();
                rename(&mut id)?;
                if id != written {
                    *call = format!("{}:{rest}", id.native().as_str());
                }
            }
        }
    }
    for event in out.events.iter_mut().map(|row| &mut row.event) {
        if let Some(after) = &mut event.after {
            rename(after)?;
        }
        rename_in_boundary(event, &mut rename)?;
    }
    for link in &mut out.links {
        if let Some(at) = &mut link.branch_point {
            rename(at)?;
        }
    }
    for copy in &mut out.copies {
        if let CopyObservation::Member { run, message, .. } = copy
            && run.source.is_none()
        {
            rename(message)?;
        }
    }
    for alias in &mut out.aliases {
        if let Some(target) = &mut alias.target {
            rename(target)?;
        }
    }
    Ok(renumbered)
}

/// The message IDs a compaction boundary's typed data names (its summary,
/// the messages it evicted and kept). Every other event's data is the
/// source's as written.
fn rename_in_boundary<E>(
    event: &mut polylogue_model::Event,
    rename: &mut dyn FnMut(&mut MessageId) -> Result<(), SettleError<E>>,
) -> Result<(), SettleError<E>> {
    if event.kind != "compaction" {
        return Ok(());
    }
    // Restated input can contain an entire recording. Only normalized
    // references participate in renaming.
    let Some(fields) = event.data.as_object() else {
        return Ok(());
    };
    let metadata = fields
        .iter()
        .filter(|(key, _)| *key != "replacement_history")
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    let Ok(mut boundary) =
        serde_json::from_value::<polylogue_model::CompactionBoundary>(Json::Object(metadata))
    else {
        return Ok(());
    };
    let before = boundary.clone();
    for id in boundary
        .summary
        .iter_mut()
        .chain(boundary.evicted.iter_mut().flatten())
        .chain(&mut boundary.kept)
        .chain(boundary.kept_after.iter_mut())
    {
        rename(id)?;
    }
    if let Some(range) = &mut boundary.kept_range {
        rename(&mut range.first)?;
        rename(&mut range.last)?;
    }
    if boundary != before {
        let mut renamed = serde_json::to_value(boundary).expect("a compaction boundary is JSON");
        renamed["replacement_history"] = event.data["replacement_history"].take();
        event.data = renamed;
    }
    Ok(())
}

/// One thing a step states, at the start of its record. Within one record
/// its aliases come first, then its events, which follow what came before the
/// record, then its messages.
enum StatedThing {
    Message(usize),
    Alias(usize),
    Event(usize),
}

/// Joins the records of each response into one message and resolves
/// parents and event placements through aliases, in byte order: a name is
/// resolved by the aliases of the records before it. An event placed after a
/// later record of a response follows the latest message opened before it in
/// that response's session, as it follows that message on the timeline. The
/// response's session, not the event's: a record without a session (a file
/// history snapshot) is stated for the file's own session though the messages
/// before it may be a resumed session's. Messages a progress record carries
/// are another session's, so they do not move such an event.
fn join<E>(
    out: &mut Output,
    earlier: &mut dyn EarlierRows<Error = E>,
) -> Result<(), SettleError<E>> {
    let mut stated: Vec<(u64, u8, usize, StatedThing)> = Vec::new();
    for (index, row) in out.messages.iter().enumerate() {
        stated.push((row.offset, 2, index, StatedThing::Message(index)));
    }
    for (index, alias) in out.aliases.iter().enumerate() {
        stated.push((alias.offset, 0, index, StatedThing::Alias(index)));
    }
    for (index, row) in out.events.iter().enumerate() {
        let start = row.event.range.map_or(u64::MAX, |(start, _)| start);
        stated.push((start, 1, index, StatedThing::Event(index)));
    }
    stated.sort_by_key(|(offset, order, index, _)| (*offset, *order, *index));

    let mut names: HashMap<MessageId, Option<MessageId>> = HashMap::new();
    let mut open: HashMap<(SessionId, String), usize> = HashMap::new();
    let mut removed = vec![false; out.messages.len()];
    let mut joined = Vec::new();
    let mut reordered = false;
    let mut opened: HashMap<SessionId, MessageId> = HashMap::new();
    let mut sessions: HashMap<MessageId, SessionId> = HashMap::new();
    for (_, _, _, item) in stated {
        match item {
            StatedThing::Alias(index) => {
                let alias = &mut out.aliases[index];
                if let Some(target) = alias.target.take() {
                    alias.target = resolve(&names, earlier, target)?;
                }
                names.insert(alias.name.clone(), alias.target.clone());
            }
            StatedThing::Event(index) => {
                let event = &mut out.events[index].event;
                if let Some(after) = event.after.take() {
                    let resolved = resolve(&names, earlier, after.clone())?;
                    let session = match &resolved {
                        Some(id) if resolved.as_ref() != Some(&after) => match sessions.get(id) {
                            Some(session) => Some(session.clone()),
                            None => earlier.session_of(id).map_err(SettleError::Lookup)?,
                        },
                        _ => None,
                    };
                    event.after = match session {
                        Some(session) => match opened.get(&session) {
                            Some(id) => Some(id.clone()),
                            None => earlier
                                .latest_opened(&session)
                                .map_err(SettleError::Lookup)?
                                .or(resolved),
                        },
                        None => resolved,
                    };
                }
            }
            StatedThing::Message(index) => {
                let row = &mut out.messages[index];
                if row.response.is_some()
                    && row.id_kind == polylogue_model::IdKind::Native
                    && (sessions.contains_key(&row.message.id)
                        || earlier
                            .session_of(&row.message.id)
                            .map_err(SettleError::Lookup)?
                            .is_some()
                        || earlier
                            .alias(&row.message.id)
                            .map_err(SettleError::Lookup)?
                            .flatten()
                            .is_some())
                {
                    // A response key ties together distinct record UUIDs.
                    // A repeated UUID already supplied its own blocks.
                    removed[index] = true;
                    reordered = true;
                    continue;
                }
                if let Some(parent) = row.message.parent.take() {
                    row.message.parent = resolve(&names, earlier, parent)?;
                }
                sessions.insert(row.message.id.clone(), row.session().clone());
                let Some(key) = row.response.clone() else {
                    opened.insert(row.session().clone(), row.message.id.clone());
                    continue;
                };
                let response = (row.session().clone(), key);
                let alias = if let Some(&first) = open.get(&response) {
                    removed[index] = true;
                    let part = out.messages[index].clone();
                    let alias = alias_of(&part, &out.messages[first]);
                    continue_response(&mut out.messages[first], part);
                    alias
                } else if let Some(stated) = earlier
                    .response(&response.0, &response.1)
                    .map_err(SettleError::Lookup)?
                {
                    let mut part = std::mem::replace(&mut out.messages[index], stated);
                    // What the step states about the message is stated by
                    // this record; the earlier row's was written with it.
                    out.messages[index].attributes = std::mem::take(&mut part.attributes);
                    let alias = alias_of(&part, &out.messages[index]);
                    continue_response(&mut out.messages[index], part);
                    open.insert(response, index);
                    alias
                } else {
                    open.insert(response, index);
                    let row = &out.messages[index];
                    opened.insert(row.session().clone(), row.message.id.clone());
                    continue;
                };
                reordered = true;
                if alias.target.as_ref() != Some(&alias.name) {
                    names.insert(alias.name.clone(), alias.target.clone());
                    joined.push(alias);
                }
            }
        }
    }
    if !joined.is_empty() {
        out.aliases.extend(joined);
        out.aliases
            .sort_by(|a, b| (a.offset, &a.name).cmp(&(b.offset, &b.name)));
    }
    if reordered {
        remove_messages(out, &removed);
    }
    Ok(())
}

/// The alias a later record of a response leaves: its own name stands for
/// the response's message.
fn alias_of(part: &MessageRow, message: &MessageRow) -> Alias {
    Alias {
        offset: part.offset,
        end: part.end,
        name: part.message.id.clone(),
        target: Some(message.message.id.clone()),
    }
}

fn resolve<E>(
    names: &HashMap<MessageId, Option<MessageId>>,
    earlier: &mut dyn EarlierRows<Error = E>,
    name: MessageId,
) -> Result<Option<MessageId>, SettleError<E>> {
    if let Some(target) = names.get(&name) {
        return Ok(target.clone());
    }
    Ok(earlier
        .alias(&name)
        .map_err(SettleError::Lookup)?
        .unwrap_or(Some(name)))
}

/// Adds a later record of a response to its message: its blocks follow,
/// and what it states about the whole response (usage, stop reason, cost,
/// duration) replaces what earlier records stated.
fn continue_response(into: &mut MessageRow, part: MessageRow) {
    into.end = into.end.max(part.end);
    let m = &mut into.message;
    let part = part.message;
    let block_offset = m.blocks.len();
    m.blocks.extend(part.blocks);
    if !part.usage.is_empty() {
        m.usage = part.usage;
    }
    m.stop_reason = part.stop_reason.or(m.stop_reason.take());
    m.model = m.model.take().or(part.model);
    m.reported_cost_usd = part.reported_cost_usd.or(m.reported_cost_usd.take());
    m.duration_ms = part.duration_ms.or(m.duration_ms);
    m.production.merge(part.production);
    for (key, mut value) in part.attrs {
        if key == "content" {
            // Per-block details name their block by position.
            if let Some(details) = value.as_array_mut() {
                for detail in details {
                    if let Some(position) = detail.get("position").and_then(Json::as_u64) {
                        detail["position"] = Json::from(position + block_offset as u64);
                    }
                }
            }
            if let Some(Json::Array(existing)) = m.attrs.get_mut(&key) {
                if let Json::Array(additional) = value {
                    existing.extend(additional);
                }
                continue;
            }
        }
        m.attrs.insert(key, value);
    }
}

/// Drops joined message rows and leaves the rest in byte order.
fn remove_messages(out: &mut Output, removed: &[bool]) {
    let mut kept: Vec<MessageRow> = std::mem::take(&mut out.messages)
        .into_iter()
        .zip(removed)
        .filter_map(|(row, removed)| (!removed).then_some(row))
        .collect();
    kept.sort_by_key(|row| row.offset);
    out.messages = kept;
}

#[cfg(test)]
pub(crate) mod tests;
