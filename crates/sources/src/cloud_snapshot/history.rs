//! `codex-typed-history/1`: the turns and items of one Codex thread, read
//! through the provider's client library and written as one object.
//!
//! Later files of one thread repeat its items, each as it stood then. An
//! item is named by its thread, its turn and its own ID, so it is one
//! message, or two for a command and its result, in however many files it
//! is. The store shows the fullest state of it ([`polylogue_model::statement`]).
//!
//! The order of a thread is the order of its list. The times of items do not
//! always rise along it, and are kept as they are written.

pub(super) mod stream;

use super::record::{earlier, scoped};
use crate::RecordOutcome;
use crate::codex::items;
use crate::document::Sink;
use crate::export::{ExportState, FieldShape, Input, ItemSink, ScanError, ScanStats, scan_objects};
use crate::fields::{ExpectedType as T, Fields, KnownKinds, Rule};
use crate::time::{epoch_millis, epoch_seconds};
use polylogue_model::batch::{BackgroundUpdate, EventRow};
use polylogue_model::cloud::{IN_PROGRESS, OpenTurn, thread};
use polylogue_model::{
    Block, CompactionBoundary, Event, IdKind, Json, JsonExt as _, Message, MessageId, PromptKind,
    Role, SessionId, SourceTime, ToolAction, ToolOutcome, UnknownReason,
};
use std::collections::{HashMap, HashSet};

pub(super) use thread::HISTORY_SCHEMA as SCHEMA;

const TURN: &str = "turn";
const ENTRY: &str = "thread item";

pub(super) static WRAPPER: Fields = Fields::new(
    SCHEMA,
    &[
        ("schema", Rule::Read(T::String)),
        ("provider", Rule::Read(T::String)),
        ("session_id", Rule::Read(T::String)),
        ("version", Rule::Read(T::String)),
        ("turns", Rule::Read(T::Array)),
        ("items", Rule::Read(T::Array)),
    ],
);

static TURN_FIELDS: Fields = Fields::new(
    TURN,
    &[
        ("id", Rule::Read(T::String)),
        ("status", Rule::Read(T::String)),
        ("started_at", Rule::Read(T::Number)),
        ("completed_at", Rule::Read(T::Number)),
        ("duration_ms", Rule::Read(T::Number)),
        ("error", Rule::Read(T::String)),
    ],
)
.shape(
    &[],
    &[KnownKinds {
        path: "status",
        values: &["Completed", "Failed", "Interrupted", "InProgress"],
    }],
);

static ENTRY_FIELDS: Fields = Fields::new(
    ENTRY,
    &[
        ("turn_id", Rule::Read(T::String)),
        ("started_at_ms", Rule::Read(T::Number)),
        ("completed_at_ms", Rule::Read(T::Number)),
        ("unsupported_category", Rule::Read(T::String)),
        ("item", Rule::Read(T::Object)),
        ("item.type", Rule::Read(T::String)),
        ("item.id", Rule::Read(T::String)),
        ("item.client_id", Rule::Read(T::String)),
        ("item.content", Rule::Read(T::Array)),
        ("item.content[]", Rule::Read(T::Object)),
        ("item.content[].text", Rule::Read(T::String)),
        ("item.content[].image", Rule::Read(T::String)),
        ("item.content[].name", Rule::Read(T::String)),
        ("item.content[].path", Rule::Read(T::String)),
        ("item.text", Rule::Read(T::String)),
        ("item.phase", Rule::Read(T::String)),
        ("item.command", Rule::Read(T::String)),
        ("item.cwd", Rule::Read(T::String)),
        ("item.output", Rule::Read(T::String)),
        ("item.duration_ms", Rule::Read(T::Number)),
        ("item.exit_code", Rule::Read(T::Number)),
        ("item.source", Rule::Read(T::String)),
        ("item.status", Rule::Read(T::String)),
        ("item.changes", Rule::ReadWhole("the call's input")),
    ],
)
.shape(
    &[],
    &[
        KnownKinds {
            path: "item.type",
            values: &[
                "user",
                "assistant",
                "command",
                "file_change",
                "not_exported",
                "unsupported",
            ],
        },
        KnownKinds {
            path: "unsupported_category",
            values: &["mcp", "compaction"],
        },
    ],
);

struct Turn {
    range: (u64, u64),
    value: Json,
    has_entries: bool,
}

/// The entries of one turn, by their places in the list.
struct Span {
    first: u64,
    last: u64,
}

pub(super) struct History {
    session: SessionId,
    turns: Vec<Turn>,
    /// The turns whose first entry has a place in the list.
    starts: HashMap<u64, Vec<usize>>,
    /// Those whose last entry has, each with the turns after it that have
    /// no entry.
    ends: HashMap<u64, Vec<usize>>,
    /// The place of the next entry.
    next: u64,
    /// The message the previous entries ended with.
    last: Option<MessageId>,
}

#[derive(serde::Deserialize)]
struct OfTurn {
    turn_id: Option<String>,
}

impl History {
    /// Finds the turns and the items, wherever the file has them. An item is
    /// staged as it is read; of the turns, whose beginnings and ends lie
    /// among the items, all are kept.
    pub(super) fn scan(
        session: SessionId,
        reader: &mut dyn Input,
        items: &mut dyn ItemSink,
    ) -> Result<(Json, Self, ScanStats), ScanError> {
        let mut turns: Vec<Turn> = Vec::new();
        let mut spans: HashMap<String, Span> = HashMap::new();
        let mut place = 0;
        let (mut found, stats) = scan_objects(
            reader,
            false,
            &[("turns", FieldShape::Array), ("items", FieldShape::Array)],
            &["schema", "provider", "session_id", "version"],
            |_, field, _, range, raw| {
                if field == "turns" {
                    turns.push(Turn {
                        range: (range.start, range.end),
                        value: serde_json::from_str(raw.get()).map_err(|e| e.to_string())?,
                        has_entries: false,
                    });
                    return Ok(());
                }
                // An entry of another shape is that entry's fault, found
                // when it is read.
                let of = serde_json::from_str::<OfTurn>(raw.get()).ok();
                if let Some(turn) = of.and_then(|entry| entry.turn_id) {
                    spans
                        .entry(turn)
                        .or_insert(Span {
                            first: place,
                            last: place,
                        })
                        .last = place;
                }
                place += 1;
                items.push(range, Default::default(), raw.get().as_bytes())
            },
        )?;
        let wrapper = found.pop().map(|object| object.fields).unwrap_or_default();
        let mut starts: HashMap<u64, Vec<usize>> = HashMap::new();
        let mut ends: HashMap<u64, Vec<usize>> = HashMap::new();
        let mut last = None;
        for (n, turn) in turns.iter_mut().enumerate() {
            let span = turn.value.str("id").and_then(|id| spans.get(id));
            let end = match span {
                Some(span) => {
                    turn.has_entries = true;
                    starts.entry(span.first).or_default().push(n);
                    last = last.max(Some(span.last));
                    Some(span.last)
                }
                None => last,
            };
            if let Some(end) = end {
                ends.entry(end).or_default().push(n);
            }
        }
        let history = Self {
            session,
            turns,
            starts,
            ends,
            next: 0,
            last: None,
        };
        Ok((wrapper, history, stats))
    }

    /// Reads the turns, and states those that come before every entry. Gives
    /// the turns the file states no end of.
    pub(super) fn begin(&mut self, sink: &mut Sink<'_>) -> Vec<OpenTurn> {
        let mut open = Vec::new();
        let placed: HashSet<usize> = self.ends.values().flatten().copied().collect();
        for n in 0..self.turns.len() {
            let turn = &self.turns[n].value;
            sink.records.fields(TURN, turn, &TURN_FIELDS);
            let Some(id) = turn.text("id") else {
                sink.records
                    .record(TURN, &RecordOutcome::unreadable("a turn without an ID"));
                continue;
            };
            if ending(turn).is_none() {
                open.push(OpenTurn {
                    turn_id: id.to_owned(),
                    status: turn.text("status").map(snake_case),
                });
            }
            if !placed.contains(&n) {
                self.started(n, sink);
                self.ended(n, sink);
            }
            sink.records.record(TURN, &RecordOutcome::Used);
        }
        open
    }

    /// Reads the next entry of the list. The turns that start with it or end
    /// with it are stated around it.
    pub(super) fn entry(
        &mut self,
        bytes: &[u8],
        sink: &mut Sink<'_>,
        state: &mut dyn ExportState,
    ) -> Result<(), String> {
        let place = self.next;
        self.next += 1;
        for turn in self.starts.remove(&place).unwrap_or_default() {
            self.started(turn, sink);
        }
        let outcome = match serde_json::from_slice::<Json>(bytes) {
            Ok(entry) if entry.is_object() => {
                sink.records.fields(ENTRY, &entry, &ENTRY_FIELDS);
                self.read(place, &entry, sink, state)?
            }
            Ok(_) => RecordOutcome::unreadable("an entry that is no object"),
            Err(error) => RecordOutcome::unreadable(error.to_string()),
        };
        sink.records.record(ENTRY, &outcome);
        for turn in self.ends.remove(&place).unwrap_or_default() {
            if !self.turns[turn].has_entries {
                self.started(turn, sink);
            }
            self.ended(turn, sink);
        }
        Ok(())
    }

    fn read(
        &mut self,
        place: u64,
        value: &Json,
        sink: &mut Sink<'_>,
        state: &mut dyn ExportState,
    ) -> Result<RecordOutcome, String> {
        let item = value.get("item").unwrap_or(&Json::Null);
        let entry = Entry {
            session: &self.session,
            place,
            turn: value.text("turn_id"),
            started: value.get("started_at_ms").and_then(epoch_millis),
            completed: value.get("completed_at_ms").and_then(epoch_millis),
            item,
        };
        let Some(kind) = item.str("type") else {
            return Ok(RecordOutcome::unreadable("an entry without an item type"));
        };
        let left = match (kind, item.text("id")) {
            ("unsupported", id) => {
                self.unsupported(&entry, id, value.text("unsupported_category"), sink, state)?
            }
            (_, None) => return Ok(RecordOutcome::unreadable("an item without an ID")),
            ("user", Some(id)) => Some(entry.user(id, sink)?),
            ("assistant", Some(id)) => Some(entry.assistant(id, sink)?),
            ("command", Some(id)) => Some(entry.command(id, sink)?),
            ("file_change", Some(id)) => Some(entry.file_change(id, sink)?),
            ("not_exported", Some(id)) => Some(entry.reasoning(id, sink)?),
            (other, Some(id)) => {
                // Kept whole at its place, for a reader that knows the type.
                let mut message = entry.message(id, Role::System)?;
                message.blocks.push(Block::Other {
                    type_name: other.to_owned(),
                    data: item.clone(),
                });
                Some(entry.push(message, sink))
            }
        };
        if left.is_some() {
            self.last = left;
        }
        Ok(RecordOutcome::Used)
    }

    /// An entry the client library has no type for: that something is there,
    /// and when.
    fn unsupported(
        &self,
        entry: &Entry<'_>,
        id: Option<&str>,
        category: Option<&str>,
        sink: &mut Sink<'_>,
        state: &mut dyn ExportState,
    ) -> Result<Option<MessageId>, String> {
        let stamp = thread::stamp(
            entry.turn,
            entry.started.map(SourceTime::unix_ms),
            entry.completed.map(SourceTime::unix_ms),
        );
        if category == Some("compaction") {
            // The boundary alone: its summary was not supplied. It is the
            // same one before and after the compaction ended.
            let stamp = match entry.started {
                Some(started) => thread::stamp(entry.turn, Some(started.unix_ms()), None),
                None => stamp,
            };
            let name = if let Some(id) = id {
                format!("item/{}/{id}", entry.turn.unwrap_or("-"))
            } else {
                let equal = earlier(state, &format!("{stamp}/compaction"))?;
                format!("{stamp}:{equal}")
            };
            let boundary = serde_json::to_value(CompactionBoundary::default())
                .map_err(|error| error.to_string())?;
            let event = Event {
                after: self.last.clone(),
                ..Event::new(
                    Some(self.session.clone()),
                    "compaction",
                    entry.started.or(entry.completed),
                    boundary,
                )
            };
            sink.push_event_row(EventRow {
                id: Some(self.event_name("compaction", &name)),
                ..event.into()
            });
            return Ok(None);
        }
        let mut message = if let Some(id) = id {
            // The ID survives completion. The decoding must still match the
            // clocks of the particular history it came from.
            let mut message = entry.message(id, Role::System)?;
            message.attrs.insert(
                "unsupported_stamp".into(),
                scoped(&self.session, &stamp)?.to_string().into(),
            );
            message
        } else {
            let equal = earlier(state, &thread::unsupported(&stamp, 0))?;
            let name = scoped(&self.session, &thread::unsupported(&stamp, equal))?;
            entry.message_named(name, Role::System)
        };
        message.blocks.push(match category {
            Some("mcp") => Block::omitted("MCP tool call", "its content was not supplied"),
            _ => Block::omitted("item", "the provider's client does not know its kind"),
        });
        Ok(Some(entry.push(message, sink)))
    }

    /// The turn began. It is stated after what the previous entries left.
    fn started(&self, turn: usize, sink: &mut Sink<'_>) {
        let Turn { range, value, .. } = &self.turns[turn];
        let (Some(id), Some(at)) = (
            value.text("id"),
            value.get("started_at").and_then(epoch_seconds),
        ) else {
            return;
        };
        let data = serde_json::json!({ "turn_id": id, "started_at": value["started_at"] });
        self.turn_event(sink, "task_started", id, Some(at), *range, data);
    }

    /// The turn ended, which only a turn with a known end does: one that
    /// went on when the file was made is neither finished nor failed.
    fn ended(&self, turn: usize, sink: &mut Sink<'_>) {
        let Turn { range, value, .. } = &self.turns[turn];
        let (Some(id), Some(kind)) = (value.text("id"), ending(value)) else {
            return;
        };
        let mut data = serde_json::json!({ "turn_id": id });
        for (key, value) in value.as_object().into_iter().flatten() {
            if key != "id" && !value.is_null() {
                data[key] = value.clone();
            }
        }
        if let Some(status) = value.text("status") {
            data["status"] = snake_case(status).into();
        }
        let at = value.get("completed_at").and_then(epoch_seconds);
        self.turn_event(sink, kind, id, at, *range, data);
    }

    fn turn_event(
        &self,
        sink: &mut Sink<'_>,
        kind: &str,
        turn: &str,
        at: Option<SourceTime>,
        range: (u64, u64),
        data: Json,
    ) {
        // The same turn in another file can follow another message, when
        // that file holds more of what came before.
        let name = self.event_name(kind, &format!("{turn}\0{data}"));
        let event = Event {
            after: self.last.clone(),
            range: Some(range),
            ..Event::new(Some(self.session.clone()), kind, at, data)
        };
        sink.push_event_row(EventRow {
            id: Some(name),
            ..event.into()
        });
    }

    /// An event's identity in every file of the thread.
    fn event_name(&self, kind: &str, name: &str) -> String {
        crate::content_ids::shared_event_id(&[SCHEMA, &self.session.to_string(), kind, name])
    }
}

/// One entry of the list.
struct Entry<'a> {
    session: &'a SessionId,
    /// Its place in the list, from 0.
    place: u64,
    turn: Option<&'a str>,
    started: Option<SourceTime>,
    completed: Option<SourceTime>,
    item: &'a Json,
}

impl Entry<'_> {
    /// A message for the item with this ID, or for a part of it.
    fn message(&self, id: &str, role: Role) -> Result<Message, String> {
        let name = scoped(self.session, &format!("{}/{id}", self.turn.unwrap_or("-")))?;
        Ok(self.message_named(name, role))
    }

    fn message_named(&self, name: MessageId, role: Role) -> Message {
        let at = self.started.or(self.completed);
        let mut message = Message::new(name, self.session.clone(), role, at);
        if let Some(turn) = self.turn {
            message.attrs.insert("turn_id".into(), turn.into());
        }
        if role == Role::Assistant {
            // The list does not say which items one response of the model
            // brought.
            message.production.response_boundary_unknown = Some(true);
        }
        message
    }

    /// Adds the entry's message at its place in the list.
    fn push(&self, message: Message, sink: &mut Sink<'_>) -> MessageId {
        self.push_at(self.place * 2, message, sink)
    }

    /// An entry's result, when it has one, is the second of its two messages.
    fn push_at(&self, order: u64, message: Message, sink: &mut Sink<'_>) -> MessageId {
        let id = message.id.clone();
        sink.push_message(IdKind::Scoped, message).attributes.order = Some(order);
        id
    }

    fn user(&self, id: &str, sink: &mut Sink<'_>) -> Result<MessageId, String> {
        let mut message = self.message(id, Role::User)?;
        let content = self.item.array("content").into_iter().flatten();
        message.blocks = content.map(user_part).collect();
        let opening = message.blocks.iter().find_map(Block::text).unwrap_or("");
        message.prompt_kind = Some(items::opening_kind(opening));
        if let Some(client) = self.item.text("client_id") {
            message.attrs.insert("client_id".into(), client.into());
        }
        Ok(self.push(message, sink))
    }

    fn assistant(&self, id: &str, sink: &mut Sink<'_>) -> Result<MessageId, String> {
        let mut message = self.message(id, Role::Assistant)?;
        if let Some(text) = self.item.text("text") {
            message.blocks.push(Block::Text { text: text.into() });
        }
        message.production.phase = self.item.text("phase").map(snake_case);
        Ok(self.push(message, sink))
    }

    /// Reasoning that is there, whose text the file leaves out on purpose.
    fn reasoning(&self, id: &str, sink: &mut Sink<'_>) -> Result<MessageId, String> {
        let mut message = self.message(id, Role::Assistant)?;
        message.blocks.push(Block::Thinking {
            text: None,
            summary: None,
            signature: None,
            redacted: false,
        });
        Ok(self.push(message, sink))
    }

    fn command(&self, id: &str, sink: &mut Sink<'_>) -> Result<MessageId, String> {
        let command = self.item.str("command");
        let mut input = serde_json::Map::new();
        for key in ["command", "cwd"] {
            if let Some(value) = self.item.get(key).filter(|value| !value.is_null()) {
                input.insert(key.into(), value.clone());
            }
        }
        let call = Block::ToolCall {
            call_id: Some(id.to_owned()),
            tool: Some("exec_command".into()),
            action: ToolAction::Shell,
            input: input.into(),
            written_text: None,
            command: command.map(str::to_owned),
            path: None,
            run_by_script: false,
        };
        let output = self
            .item
            .str("output")
            .or_else(|| self.item.str("aggregated_output"))
            .map(str::to_owned);
        self.tool(id, call, output, Some("command output"), sink)
    }

    fn file_change(&self, id: &str, sink: &mut Sink<'_>) -> Result<MessageId, String> {
        let changes = self.item.get("changes").cloned().unwrap_or(Json::Null);
        let path = changes
            .as_array()
            .and_then(|changes| changes.iter().find_map(|change| change.text("path")))
            .map(str::to_owned);
        let call = Block::ToolCall {
            call_id: Some(id.to_owned()),
            tool: Some("file_change".into()),
            action: ToolAction::FileEdit,
            input: changes,
            written_text: None,
            command: None,
            path,
            run_by_script: false,
        };
        self.tool(id, call, None, None, sink)
    }

    /// A call, and its result once it has one. `lacking` names the output a
    /// call of this kind has, which an item can be without: that it is null
    /// says nobody supplied it, and an empty text that there was none.
    fn tool(
        &self,
        id: &str,
        call: Block,
        output: Option<String>,
        lacking: Option<&str>,
        sink: &mut Sink<'_>,
    ) -> Result<MessageId, String> {
        let mut message = self.message(id, Role::Assistant)?;
        message.blocks.push(call);
        if let Some(source) = self.item.text("source") {
            message.attrs.insert("source".into(), source.into());
        }
        let called = self.push(message, sink);

        let outcome = self.outcome();
        let duration = self.item.u64("duration_ms");
        let (result_at, result_at_evidence) = crate::time::parts(self.completed);
        sink.out.background.push(BackgroundUpdate {
            turn_id: self.turn.map(str::to_owned),
            result_at,
            result_at_evidence,
            reported_duration_ms: duration,
            session: self.session.clone(),
            task_id: id.to_owned(),
            call_id: Some(id.to_owned()),
            outcome: outcome.clone(),
            output_file: None,
            of_item: true,
        });
        let known = |reason| outcome != ToolOutcome::Unknown { reason };
        let ended = known(UnknownReason::StillRunning)
            && (known(UnknownReason::StatusFieldUnreadable) || self.completed.is_some());
        if output.is_none() && !ended {
            return Ok(called);
        }
        let mut result = self.message(&thread::result(id), Role::User)?;
        result.set_time(self.completed);
        result.prompt_kind = Some(PromptKind::Harness);
        let unsupplied = lacking.filter(|_| output.is_none());
        result.blocks.push(Block::ToolResult {
            reported_duration_ms: duration,
            call_id: Some(id.to_owned()),
            outcome,
            output,
            data: None,
            attachments: Vec::new(),
            output_file: None,
        });
        if let Some(lacking) = unsupplied {
            result
                .blocks
                .push(Block::omitted(lacking, "not supplied by the provider"));
        }
        Ok(self.push_at(self.place * 2 + 1, result, sink))
    }

    /// How the item stood: its exit code, else its status.
    fn outcome(&self) -> ToolOutcome {
        let status = self.item.text("status").map(snake_case);
        let code = self.item.i64("exit_code");
        if code.is_none() && status.as_deref() == Some(IN_PROGRESS) {
            return ToolOutcome::Unknown {
                reason: UnknownReason::StillRunning,
            };
        }
        let stated = serde_json::json!({ "status": status, "exit_code": code });
        items::completed(&stated).map_or(
            ToolOutcome::Unknown {
                reason: UnknownReason::StatusFieldUnreadable,
            },
            |done| done.outcome,
        )
    }
}

/// One part of what a person or a program sent to the thread.
fn user_part(part: &Json) -> Block {
    if let Some(text) = part.str("text") {
        return Block::Text { text: text.into() };
    }
    if part.get("image").is_some() {
        return Block::omitted("image", "left out of the history");
    }
    // A skill, an app or a file named in the prompt.
    let type_name = match part.str("name") {
        Some(_) => "mention",
        None => "content",
    };
    Block::Other {
        type_name: type_name.into(),
        data: part.clone(),
    }
}

/// The kind of the event that states how a turn ended; `None` for one
/// without a known end.
fn ending(turn: &Json) -> Option<&'static str> {
    match turn.text("status").map(snake_case).as_deref() {
        Some("interrupted") => Some("turn_aborted"),
        Some("completed" | "failed") => Some("task_complete"),
        _ if turn.get("completed_at").and_then(epoch_seconds).is_some() => Some("task_complete"),
        _ => None,
    }
}

/// The client library writes the names of a type's variants (`InProgress`,
/// `FinalAnswer`) where the thread's own records write `in_progress`.
fn snake_case(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 2);
    for letter in name.chars() {
        if letter.is_uppercase() && !out.is_empty() && !out.ends_with('_') {
            out.push('_');
        }
        out.extend(letter.to_lowercase());
    }
    out
}

#[cfg(test)]
mod tests;
