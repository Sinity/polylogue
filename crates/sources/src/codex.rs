//! Codex: rollouts `<codex>/sessions/YYYY/MM/DD/rollout-<time>-<thread>.jsonl`
//! (and the same under `archived_sessions/`), the prompt history
//! `history.jsonl` and the thread-name index `session_index.jsonl`, where
//! `<codex>` is `$CODEX_HOME`, by default `~/.codex`.
//!
//! A rollout is one thread. Each line is an outer record
//! `{timestamp, type, payload}`; files from mid-2025 write the items bare
//! after a header line. Items arrive complete, so a parser never holds a
//! whole turn: each response item is one addressable contribution. Rollouts
//! do not identify complete response membership across stream retries.
//! Usage and quota are independent observations, not item attributes.
//!
//! A forked subagent's rollout (`forked_from_id`) starts with its source's
//! history copied in (`subagent_history_start_ordinal` says where its own
//! begins; before 0.149 it counts the whole rollout, and the fork's own
//! records begin at its first prompt equal to the last copied spawn call's
//! message). The copy is stored once, in the source: copied items that carry
//! an ID keep it and their original session, and the rest is accounted as
//! copied. A thread spawned without a fork holds only its own records.

use polylogue_model::JsonExt;
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("codex", 9);
/// Rollout record interpretation, independent of the SQLite dump reader.
pub const ROLLOUT_PART: crate::origin::ParserPart =
    crate::origin::ParserPart::new("codex-rollout", 4);

mod fields;
mod header;
mod index;
mod items;
mod usage;

pub mod database;

use crate::lines::Record;
use crate::origin::{RecordedId, Root};
use crate::parse::{BackgroundUpdate, MessageRow, Output, Parse, Parser};
use crate::time;
use crate::{RecordOutcome, Records};
use items::ItemCompletion;
use polylogue_model::{
    Block, CopyMode, CopyObservation, CopyRun, Event, IdKind, Json, Link, LinkKind, Message,
    MessageId, NativeId, Origin, Production, PromptKind, QuotaLimit, QuotaSample, QuotaWindow,
    Role, Session, SessionId, SessionKind, TitleSource, ToolAction, ToolOutcome, Usage,
};
use serde::{Deserialize, Serialize};

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const ROOT: Root = Root {
    env: Some("CODEX_HOME"),
    default: ".codex",
};

pub(crate) const LOCATIONS: &[&str] = &[
    "sessions/**/rollout-*.jsonl",
    "archived_sessions/**/rollout-*.jsonl",
    "history.jsonl",
    "session_index.jsonl",
];

pub(crate) use header::{recorded_directory, rollout_id};

/// The images a rollout's records attach by local path, and the working
/// directory a relative path resolves against.
pub const LOCAL_REFERENCES: crate::origin::LocalReferences = crate::origin::LocalReferences {
    directory: recorded_directory,
    each: local_references,
};

/// Each local file a record refers to: `local_images` entries, typed
/// `local_image` items and `file://` image URLs, anywhere in the record.
fn local_references(
    value: &Json,
    emit: &mut dyn FnMut(&str) -> std::io::Result<()>,
) -> std::io::Result<()> {
    match value {
        Json::Object(o) => {
            if let Some(images) = value.array("local_images") {
                for image in images {
                    // A typed entry is emitted once by the recursion below.
                    let path = image.as_str().or_else(|| {
                        image
                            .str("path")
                            .filter(|_| image.str("type") != Some("local_image"))
                    });
                    if let Some(path) = path {
                        emit(path)?;
                    }
                }
            }
            if value.str("type") == Some("local_image")
                && let Some(path) = value.str("path")
            {
                emit(path)?;
            }
            if matches!(value.str("type"), Some("input_image" | "image"))
                && let Some(path) = o
                    .get("image_url")
                    .or_else(|| o.get("url"))
                    .and_then(Json::as_str)
                    .filter(|p| p.starts_with("file://"))
            {
                emit(path)?;
            }
            for value in o.values() {
                local_references(value, emit)?;
            }
        }
        Json::Array(values) => {
            for value in values {
                local_references(value, emit)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// A rollout is named by the session its first record states
/// (`codex:rollout:<session id>`), wherever Codex moves or compresses it. A
/// later page of a paginated thread, whose header continues the thread's own
/// history up to a record (`history_base`), is its own input named by that
/// record too (`codex:rollout:<session id>:page:<record>`): two files of one
/// thread are never one input's rewrites of each other.
pub(crate) const ROLLOUT_ID: crate::origin::ProviderId = crate::origin::ProviderId {
    named: |path| matches!(File::from_path(path), Some(File::Rollout { .. })),
    read: |reader| {
        Ok(match rollout_id(reader)? {
            RecordedId::Named(id) => RecordedId::Named(format!("codex:rollout:{id}")),
            other => other,
        })
    },
};

pub fn recognize(path: &Path, head: &crate::document::Head<'_>) -> bool {
    let head = head.bytes;
    File::from_path(path).is_some() && crate::document::starts_object_lines(head)
}

/// A token count's `rate_limits`: the plan, credits, and a `primary` and
/// `secondary` window of the limit `limit_id`. A window's reset is epoch
/// seconds. Relative resets lack the provider observation time needed to
/// place them: token records can be emitted after draining tools.
fn quota(q: &Json) -> Option<QuotaSample> {
    let limit = q
        .str("limit_id")
        .filter(|s| !s.is_empty())
        .unwrap_or("codex");
    let windows = ["primary", "secondary"]
        .iter()
        .filter_map(|slot| {
            let w = q.get(*slot)?;
            let minutes = w.i64("window_minutes")?;
            let resets_at = w
                .i64("resets_at")
                .and_then(polylogue_model::Timestamp::from_unix_seconds);
            let used = w.get("used_percent").and_then(|u| {
                u.as_f64()
                    .or_else(|| u.as_str().and_then(|s| s.parse().ok()))
            });
            Some(QuotaWindow {
                limit: QuotaLimit {
                    limit: limit.to_owned().into(),
                    minutes,
                    from_first_response: false,
                },
                used_percent: used,
                resets_at,
                status: None,
            })
        })
        .collect();
    let sample = QuotaSample {
        plan: q
            .str("plan_type")
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
        credits: q
            .get("credits")
            .and_then(|c| c.str("balance").filter(|s| !s.is_empty()))
            .map(str::to_owned),
        windows,
    };
    (sample != QuotaSample::default()).then_some(sample)
}
pub fn open(path: &Path) -> Option<Parse> {
    Some(Parse::Lines(match File::from_path(path)? {
        File::Rollout { thread } => Box::new(Rollout { thread }),
        File::History => Box::new(index::History),
        File::SessionIndex => Box::new(index::SessionIndex),
    }))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum File {
    /// A thread's rollout; the thread ID from the file name, for files
    /// whose first record does not name it.
    Rollout {
        thread: Option<String>,
    },
    History,
    SessionIndex,
}

impl File {
    pub fn from_path(path: &Path) -> Option<Self> {
        let name = path.file_name()?.to_str()?;
        let name = name.strip_suffix(".zst").unwrap_or(name);
        match name {
            "history.jsonl" => Some(Self::History),
            "session_index.jsonl" => Some(Self::SessionIndex),
            _ => {
                let stem = name.strip_prefix("rollout-")?.strip_suffix(".jsonl")?;
                // A later page of a paginated thread is
                // `rollout-<time>-<thread>_<page>`: the thread precedes the page.
                let stem = match stem.rsplit_once('_') {
                    Some((thread, page)) if polylogue_model::is_uuid(page) => thread,
                    _ => stem,
                };
                // `rollout-<time>-<uuid>`: the ASCII UUID occupies the last 36 bytes.
                let thread = stem
                    .len()
                    .checked_sub(36)
                    .and_then(|at| stem.get(at..))
                    .filter(|thread| polylogue_model::is_uuid(thread))
                    .map(str::to_owned);
                Some(Self::Rollout { thread })
            }
        }
    }
}

/// A message item's role, of the four the Responses item format defines, or the
/// unreadable record a message with another role or none is.
fn message_role(item: &Json) -> Result<Role, RecordOutcome> {
    match item.str("role").filter(|s| !s.is_empty()) {
        Some("user") => Ok(Role::User),
        Some("assistant") => Ok(Role::Assistant),
        Some("developer" | "system") => Ok(Role::System),
        Some(other) => Err(RecordOutcome::unreadable(format!("unknown role {other}"))),
        None => Err(RecordOutcome::unreadable("a message with no role")),
    }
}

/// Who wrote a user message of `session` that a rollout holds: a
/// subagent's own prompts are the delegating agent's, and a thread started
/// without a terminal took its prompts from a program, whose source is
/// unknown (`None`). A message copied from a parent keeps its kind.
fn prompt_writer(
    parser_state: &ParserState,
    session: &SessionId,
    kind: PromptKind,
) -> Option<PromptKind> {
    let own = parser_state.session.as_ref().filter(|s| s.id == *session);
    if !matches!(kind, PromptKind::Prose | PromptKind::Command) || own.is_none() {
        return Some(kind);
    }
    if own.is_some_and(|s| s.kind == SessionKind::Subagent) {
        Some(PromptKind::Model)
    } else if parser_state.supplied_prompts {
        None
    } else {
        Some(kind)
    }
}

fn origin() -> Origin {
    Origin::new("codex").expect("constant origin")
}

pub(crate) fn session_id(native: &str) -> Option<SessionId> {
    Some(SessionId::new(origin(), NativeId::new(native).ok()?))
}

fn message_id(native: &str) -> Option<MessageId> {
    Some(MessageId::new(origin(), NativeId::new(native).ok()?))
}

pub(crate) struct Rollout {
    pub(crate) thread: Option<String>,
}

/// Rollouts use ISO timestamps or contemporary Unix clocks. Do not
/// interpret shorter counters, microseconds or nanoseconds as milliseconds.
fn rollout_time(value: &Json) -> Option<time::SourceTime> {
    if value.is_string() {
        return time::rfc3339(value);
    }
    let n = value.as_f64()?;
    if (1e9..1e10).contains(&n) {
        time::epoch_seconds(value)
    } else if (1e12..1e13).contains(&n) {
        time::epoch_millis(value)
    } else {
        None
    }
}

fn item_turn(item: &Json) -> Option<&str> {
    item.str("turn_id")
        .or_else(|| {
            item.pointer("/internal_chat_message_metadata_passthrough/turn_id")
                .and_then(Json::as_str)
        })
        .filter(|turn| !turn.is_empty())
}

impl ParserState {
    fn begin_turn(&mut self, id: Option<&str>) {
        if id.is_none() || id != self.turn_id.as_deref() {
            self.calls.clear();
            self.answer = None;
            self.turn_id = id.map(str::to_owned);
        }
    }
}

/// A tool call seen in the current turn.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Call {
    tool: String,
    /// A question call's message can have a different ID from its call ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    message: Option<MessageId>,
    /// The handle a `write_stdin` or `wait` call continues.
    continues: Option<String>,
    answered: bool,
    /// How the harness recorded the command ending, when its
    /// `item_completed` arrived before the output.
    completed: Option<ItemCompletion>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ParserState {
    session: Option<Session>,
    /// The thread a subagent's copied history came from, and the outer record
    /// ordinal where the subagent's own records begin.
    copied_from: Option<String>,
    copied_until: Option<u64>,
    /// The relation that the copied history or a first compaction can locate.
    #[serde(default)]
    branch_relation: Option<Link>,
    #[serde(default)]
    copied_history_complete: bool,
    /// Codex before 0.149 states the copied-history ordinal as the fork's
    /// whole record count. The copy then ends at the first prompt equal to
    /// the message of the last spawn call it holds: the fork's own prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    unstated_boundary: Option<Option<String>>,
    /// The last copied item, where the child branched.
    branch_point: Option<MessageId>,
    /// The running subagent threads whose `started` activity has stated a
    /// spawn; a child leaves when its `completed` activity arrives.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    spawned: BTreeSet<String>,
    model: Option<String>,
    /// The thread runs without a terminal (`codex exec`): the program that
    /// started it supplied its prompts, so who wrote them is unknown.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    supplied_prompts: bool,
    #[serde(default)]
    usage: usage::Observer,
    #[serde(default)]
    scope_recorded: bool,
    /// The file's first record has been read. Its byte offset cannot say
    /// so: a byte order mark or blank lines may come before it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    started: bool,
    turn_id: Option<String>,
    /// Keep a digest across parse steps, not a second copy of the answer.
    answer: Option<[u8; 32]>,
    /// The open turn's tool calls, by call ID.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    calls: BTreeMap<String, Call>,
    /// Commands left running, by handle (`process 123`, `cell 4`), to the
    /// call that started them.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    running: BTreeMap<String, (String, Option<String>)>,
    last: Option<MessageId>,
    /// The last quota reading is a repeated snapshot.
    limits: Option<String>,
    /// Reasoning effort the current turn asked for.
    effort: Option<String>,
    /// The service tier the thread runs at (`default`, `flex`, `priority`),
    /// from its settings; prices follow it.
    #[serde(default)]
    tier: Option<String>,
    /// The byte range of the record being read, for events.
    #[serde(skip)]
    current: Option<(u64, u64)>,
    /// Where the record being read holds its item: under `/payload`, or
    /// at its top in a 2025 rollout's bare item.
    #[serde(skip)]
    item_at: &'static str,
    #[serde(skip)]
    copied_session: Option<SessionId>,
    /// The previous record, when it was a stored user prompt: an item or a
    /// `user_message` event. Codex can write one prompt both ways in
    /// adjacent records; the second of the pair is the same prompt.
    #[serde(default)]
    prompt: Option<Prompt>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Prompt {
    text: String,
    from_event: bool,
    row: MessageRow,
}

const BARE_ITEMS: &[&str] = &[
    "message",
    "reasoning",
    "function_call",
    "function_call_output",
    "custom_tool_call",
    "custom_tool_call_output",
    "local_shell_call",
    "web_search_call",
];

/// Classification also runs for record counts. Leave timestamps and
/// ordinals to the stateful read.
fn envelope(v: &Json) -> (&str, &Json) {
    let ty = v.str("type").filter(|s| !s.is_empty());
    if let Some(payload) = v.get("payload").filter(|p| p.is_object()) {
        return (ty.unwrap_or("?"), payload);
    }
    let ty = match ty {
        Some(t @ ("retained_context" | "realtime_item")) => t,
        // Mid-2025 rollouts: a header, then bare items and state markers.
        Some(t) if BARE_ITEMS.contains(&t) => "response_item",
        Some(_) => "?",
        None if v.get("record_type").is_some() => "state",
        None if v.get("id").is_some() => "older_header",
        None => "?",
    };
    (ty, v)
}

impl Rollout {
    fn unknown_boundaries(session: SessionId, out: &mut Output) {
        out.push_event({
            let (at, time_accuracy) = crate::time::parts(None);
            Event {
                session: Some(session),
                kind: "response_boundaries_unknown".into(),
                at,
                at_quality: time_accuracy.quality,
                at_precision: time_accuracy.precision,
                at_until: time_accuracy.until,
                after: None,
                range: None,
                data: serde_json::json!({}),
            }
        });
    }

    fn own(&self, parser_state: &mut ParserState) -> Option<SessionId> {
        if parser_state.session.is_none() {
            let id = session_id(self.thread.as_deref()?)?;
            parser_state.session = Some(Session::new(id, SessionKind::Main));
        }
        parser_state.session.as_ref().map(|s| s.id.clone())
    }

    fn session_meta(
        &self,
        parser_state: &mut ParserState,
        p: &Json,
        at: Option<crate::time::SourceTime>,
        out: &mut Output,
    ) -> RecordOutcome {
        let Some(thread) = p
            .str("id")
            .filter(|s| !s.is_empty())
            .or(self.thread.as_deref())
        else {
            return RecordOutcome::unreadable("session_meta without a thread ID");
        };
        let Some(id) = session_id(thread) else {
            return RecordOutcome::unreadable("thread ID is empty");
        };
        if parser_state.session.as_ref().is_some_and(|s| s.id != id) {
            let child = parser_state
                .session
                .as_ref()
                .expect("current thread")
                .id
                .clone();
            link(
                out,
                LinkKind::Resume,
                id,
                child,
                None,
                None,
                "session_meta.id",
            );
            return self.event(parser_state, p, "session_meta", at, out);
        }
        parser_state.supplied_prompts =
            p.str("source") == Some("exec") || p.str("originator") == Some("codex_exec");
        let subagent = p.str("thread_source").filter(|s| !s.is_empty()) == Some("subagent")
            || p.get("source").and_then(|s| s.get("subagent")).is_some();
        let kind = if subagent {
            SessionKind::Subagent
        } else {
            SessionKind::Main
        };
        let s = parser_state
            .session
            .get_or_insert_with(|| Session::new(id.clone(), kind));
        if subagent {
            s.kind = SessionKind::Subagent;
        }
        if let Some(at) = p.get("timestamp").and_then(rollout_time) {
            s.offer_start(at.timestamp(), at.accuracy())
                .expect("decoded source time is valid");
        }
        if let Some(cwd) = p.str("cwd").filter(|s| !s.is_empty()) {
            s.offer_cwd(cwd);
        }
        if let Some(v) = p.str("cli_version").filter(|s| !s.is_empty()) {
            s.tool_version = Some(v.to_owned());
        }
        if let Some(branch) = p
            .get("git")
            .and_then(|g| g.str("branch").filter(|s| !s.is_empty()))
        {
            s.git_branch = Some(branch.to_owned());
        }
        if let Some(url) = p
            .get("git")
            .and_then(|g| g.str("repository_url").filter(|s| !s.is_empty()))
        {
            s.repo = Some(url.to_owned());
        }
        s.instructions = p
            .str("instructions")
            .filter(|s| !s.is_empty())
            .or_else(|| p.pointer("/base_instructions/text").and_then(Json::as_str))
            .map(str::to_owned)
            .or(s.instructions.take());
        s.model_provider = p
            .str("model_provider")
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or(s.model_provider.take());
        s.git_commit = p
            .pointer("/git/commit_hash")
            .and_then(Json::as_str)
            .map(str::to_owned)
            .or(s.git_commit.take());
        // A spawned thread's name is on the record or in its spawn source.
        let spawn = p.pointer("/source/subagent/thread_spawn");
        if let Some(name) = p
            .str("agent_nickname")
            .filter(|s| !s.is_empty())
            .or_else(|| spawn.and_then(|t| t.str("agent_nickname").filter(|s| !s.is_empty())))
        {
            s.offer_title(name, TitleSource::AgentName);
        }
        let parent = p
            .str("parent_thread_id")
            .filter(|s| !s.is_empty())
            .or_else(|| {
                p.get("source")
                    .and_then(|s| s.get("subagent"))
                    .and_then(|s| s.get("thread_spawn"))
                    .and_then(|t| t.str("parent_thread_id").filter(|s| !s.is_empty()))
            });
        let forked = p.str("forked_from_id").filter(|s| !s.is_empty());
        // Only a fork starts from copied history. A thread spawned without
        // one also carries the ordinal, there counting its own records.
        let copies_history = forked.and(p.u64("subagent_history_start_ordinal"));
        if let Some(start) = copies_history {
            parser_state.copied_until = Some(start);
            parser_state.copied_history_complete = false;
            parser_state.copied_from = forked.map(str::to_owned);
            parser_state.unstated_boundary = p
                .str("cli_version")
                .is_none_or(states_whole_count)
                .then_some(None);
        }
        // The thread this one branched from is its fork source. The header
        // states a plain fork; subsequent evidence can locate the branch
        // point.
        let (kind, evidence) = if forked.is_some_and(|f| Some(f) != parent) {
            (LinkKind::Fork, "forked_from_id")
        } else {
            (LinkKind::Spawn, "parent_thread_id")
        };
        if let Some(from) = forked.and_then(session_id).filter(|from| *from != id) {
            let relation = Link {
                kind,
                copies_prefix: copies_history.is_some(),
                reason: None,
                parent: from.clone(),
                child: id.clone(),
                branch_point: None,
                call_id: None,
                evidence: evidence.into(),
            };
            if copies_history.is_some() {
                Self::unknown_boundaries(from, out);
            } else {
                out.links.push(relation.clone());
            }
            parser_state.branch_relation = Some(relation);
        }
        // The other relations this record names are stated now.
        let named = [
            (LinkKind::Spawn, parent, "parent_thread_id"),
            (
                LinkKind::Fork,
                forked.filter(|f| Some(*f) != parent),
                "forked_from_id",
            ),
        ];
        for (kind, from, evidence) in named {
            let Some(from) = from.and_then(session_id) else {
                continue;
            };
            let deferred = parser_state
                .branch_relation
                .as_ref()
                .is_some_and(|relation| {
                    relation.kind == kind && relation.parent == from && relation.child == id
                });
            if !deferred {
                link(out, kind, from, id.clone(), None, None, evidence);
            }
        }
        let facts: serde_json::Map<String, Json> = ["agent_role", "agent_path", "agent_nickname"]
            .into_iter()
            .filter_map(|key| {
                let value = p
                    .str(key)
                    .filter(|s| !s.is_empty())
                    .or_else(|| spawn?.str(key).filter(|s| !s.is_empty()))?;
                Some((key.to_owned(), Json::from(value)))
            })
            .collect();
        if !facts.is_empty() {
            let outcome = self.event(parser_state, &Json::Object(facts), "thread_facts", at, out);
            if outcome != RecordOutcome::Used {
                return outcome;
            }
        }
        self.event(parser_state, p, "session_meta", at, out)
    }

    fn event(
        &self,
        parser_state: &mut ParserState,
        data: &Json,
        kind: &str,
        at: Option<crate::time::SourceTime>,
        out: &mut Output,
    ) -> RecordOutcome {
        let Some(session) = self.own(parser_state) else {
            return RecordOutcome::unreadable("no thread ID in the file name or its header");
        };
        out.push_event({
            let (at, time_accuracy) = crate::time::parts(at);
            Event {
                session: Some(session),
                kind: kind.to_owned(),
                at,
                at_quality: time_accuracy.quality,
                at_precision: time_accuracy.precision,
                at_until: time_accuracy.until,
                after: parser_state.last.clone(),
                range: parser_state.current,
                data: data.clone(),
            }
        });
        RecordOutcome::Used
    }

    fn event_by_time(
        &self,
        parser_state: &mut ParserState,
        data: &Json,
        kind: &str,
        at: Option<crate::time::SourceTime>,
        out: &mut Output,
    ) -> RecordOutcome {
        let outcome = self.event(parser_state, data, kind, at, out);
        if outcome == RecordOutcome::Used {
            let event = &mut out.events.last_mut().expect("new event").event;
            event.after = None;
            if let Some(parent) = &parser_state.copied_session {
                event.session = Some(parent.clone());
            }
        }
        outcome
    }

    /// Whether a record belongs to history a subagent copied from its
    /// parent.
    fn copied(parser_state: &ParserState, ordinal: Option<u64>) -> bool {
        matches!((parser_state.copied_until, ordinal), (Some(until), Some(o)) if o > 1 && o < until)
    }

    fn response_item(
        &self,
        parser_state: &mut ParserState,
        record: Record<'_>,
        item: &Json,
        at: Option<crate::time::SourceTime>,
        copied: bool,
        out: &mut Output,
    ) -> RecordOutcome {
        let ty = item.str("type").filter(|s| !s.is_empty()).unwrap_or("?");
        let session = if copied {
            // A copy with a known parent keeps its contents there. Items
            // without provider IDs use the parent's content names.
            let Some(parent) = parser_state.copied_from.as_deref() else {
                return RecordOutcome::skipped("copied from an unnamed parent thread");
            };
            match session_id(parent) {
                Some(s) => s,
                None => return RecordOutcome::unreadable("parent thread ID is empty"),
            }
        } else {
            match self.own(parser_state) {
                Some(s) => s,
                None => {
                    return RecordOutcome::unreadable(
                        "no thread ID in the file name or its header",
                    );
                }
            }
        };
        if ty == "message"
            && let Err(outcome) = message_role(item)
        {
            return outcome;
        }
        let Some((role, prompt_kind, mut blocks)) =
            self.item_blocks(parser_state, &session, ty, item, at, out)
        else {
            return RecordOutcome::skipped("item with no content");
        };
        let (id, id_kind) = match item.str("id").filter(|s| !s.is_empty()) {
            Some(native) => (message_id(native), IdKind::Native),
            None => (
                crate::content_ids::named_blocks(&session, role, &mut blocks, record.offset),
                IdKind::Content,
            ),
        };
        let Some(id) = id else {
            return RecordOutcome::unreadable("item ID is empty");
        };
        if matches!(
            ty,
            "function_call" | "custom_tool_call" | "local_shell_call" | "tool_search_call"
        ) && let Some(Block::ToolCall {
            call_id: Some(call_id),
            tool: Some(tool),
            input,
            ..
        }) = blocks.first()
        {
            let continues = match tool.as_str() {
                "write_stdin" => input
                    .get("session_id")
                    .map(|s| format!("process {}", unquote(s))),
                "wait" => input.get("cell_id").map(|s| format!("cell {}", unquote(s))),
                _ => None,
            };
            if let Some(turn) = item_turn(item) {
                parser_state.begin_turn(Some(turn));
            }
            parser_state.calls.insert(
                call_id.clone(),
                Call {
                    tool: tool.clone(),
                    message: (tool.rsplit('.').next() == Some("request_user_input"))
                        .then(|| id.clone()),
                    continues,
                    ..Call::default()
                },
            );
        }
        let mut attrs = serde_json::Map::new();
        if let Some(turn) = item_turn(item).or(parser_state.turn_id.as_deref()) {
            attrs.insert("turn_id".into(), Json::from(turn));
        }
        if ty == "message" {
            let code_languages: Vec<_> = item
                .array("content")
                .into_iter()
                .flatten()
                .enumerate()
                .filter_map(|(block, part)| {
                    if part.str("type") != Some("code") || part.str("code").is_none() {
                        return None;
                    }
                    let language = part
                        .str("language")
                        .filter(|language| !language.is_empty())?;
                    Some(serde_json::json!({"block": block, "language": language}))
                })
                .collect();
            if !code_languages.is_empty() {
                attrs.insert("code_languages".into(), Json::Array(code_languages));
            }
        }
        let message = {
            let (at, time_accuracy) = crate::time::parts(at);
            Message {
                id: id.clone(),
                session,
                parent: None,
                role,
                at,
                at_quality: time_accuracy.quality,
                at_precision: time_accuracy.precision,
                at_until: time_accuracy.until,
                model: (role == Role::Assistant)
                    .then(|| parser_state.model.clone())
                    .flatten(),
                prompt_kind,
                blocks,
                usage: Usage::default(),
                stop_reason: None,
                reported_cost_usd: None,
                duration_ms: None,
                attrs,
                production: Production {
                    phase: item
                        .str("phase")
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned),
                    response_boundary_unknown: (role == Role::Assistant).then_some(true),
                    effort: (role == Role::Assistant && !copied)
                        .then(|| parser_state.effort.clone())
                        .flatten(),
                    ..Production::default()
                },
            }
        };
        let mut row = MessageRow {
            response: None,
            page_text: false,
            id_kind,
            offset: record.offset,
            end: record.offset + record.bytes.len() as u64,
            message,
            attributes: Default::default(),
        };
        if copied {
            let parent = row.message.session.clone();
            if let Some(child) = self.own(parser_state)
                && parent != child
            {
                out.copies.push(CopyObservation::Source {
                    run: CopyRun {
                        parent,
                        child,
                        mode: CopyMode::FromChain,
                        source: None,
                    },
                    expected_members: None,
                });
            }
            parser_state.branch_point = Some(id);
            row.attributes.stored_fields = stored_item_fields(ty, item, parser_state.item_at, &row);
            out.messages.push(row);
            return RecordOutcome::Used;
        }
        if ty == "message"
            && row.message.role == Role::Assistant
            && item_turn(item).is_none_or(|id| Some(id) == parser_state.turn_id.as_deref())
        {
            parser_state.answer = Some(*blake3::hash(row.message.text().as_bytes()).as_bytes());
        }
        parser_state.last = Some(id);
        row.attributes.stored_fields = stored_item_fields(ty, item, parser_state.item_at, &row);
        out.messages.push(row);
        RecordOutcome::Used
    }

    /// An item's role, prompt kind and blocks; `None` for an item with
    /// nothing in it.
    fn item_blocks(
        &self,
        parser_state: &mut ParserState,
        session: &SessionId,
        ty: &str,
        item: &Json,
        at: Option<crate::time::SourceTime>,
        out: &mut Output,
    ) -> Option<(Role, Option<PromptKind>, Vec<Block>)> {
        let call_id = || {
            item.str("call_id")
                .filter(|s| !s.is_empty())
                .or(item.str("id").filter(|s| !s.is_empty()))
                .map(str::to_owned)
        };
        Some(match ty {
            "compaction_summary" => (
                Role::User,
                Some(PromptKind::CompactionSummary),
                vec![Block::Text {
                    text: item.str("message").filter(|s| !s.is_empty())?.to_owned(),
                }],
            ),
            "message" => {
                let content = item.get("content").unwrap_or(&Json::Null);
                let blocks = items::message_blocks(content, &mut out.blobs);
                match message_role(item).ok()? {
                    Role::User => (
                        Role::User,
                        prompt_writer(parser_state, session, items::prompt_kind(item)),
                        blocks,
                    ),
                    role => (role, None, blocks),
                }
            }
            "agent_message" => {
                let content = item.get("content").unwrap_or(&Json::Null);
                let mut blocks = match content {
                    Json::Array(parts) => parts
                        .iter()
                        .flat_map(|part| {
                            if let Some(ciphertext) = part
                                .str("encrypted_content")
                                .filter(|value| !value.is_empty())
                            {
                                vec![Block::Other {
                                    type_name: "encrypted_agent_message".into(),
                                    data: serde_json::json!({"ciphertext": ciphertext}),
                                }]
                            } else {
                                items::message_blocks(
                                    &Json::Array(vec![part.clone()]),
                                    &mut out.blobs,
                                )
                            }
                        })
                        .collect(),
                    _ => items::message_blocks(content, &mut out.blobs),
                };
                blocks.insert(
                    0,
                    Block::Other {
                        type_name: "agent_message".into(),
                        data: serde_json::json!({
                            "author": item.get("author"),
                            "recipient": item.get("recipient"),
                        }),
                    },
                );
                (Role::User, Some(PromptKind::Model), blocks)
            }
            "reasoning" => (Role::Assistant, None, vec![items::reasoning_block(item)]),
            "function_call" | "custom_tool_call" | "local_shell_call" | "tool_search_call" => {
                let tool = items::tool_name(item)
                    .unwrap_or_else(|| ty.trim_end_matches("_call").to_owned());
                let input = items::call_input(item);
                let id = call_id();
                let block = Block::ToolCall {
                    written_text: items::written_text(&tool, &input),
                    run_by_script: false,
                    call_id: id,
                    action: items::action(&tool),
                    command: items::call_command(&tool, &input),
                    path: items::call_path(&tool, &input),
                    tool: Some(tool),
                    input,
                };
                (Role::Assistant, None, vec![block])
            }
            "function_call_output" | "custom_tool_call_output" | "tool_search_output" => {
                let id = call_id();
                let raw = item
                    .get("output")
                    .or_else(|| item.get("tools"))
                    .unwrap_or(&Json::Null);
                let (text, attachments) = items::output_parts(raw, &mut out.blobs);
                let (outcome, duration) = if item_turn(item)
                    .is_some_and(|turn| Some(turn) != parser_state.turn_id.as_deref())
                {
                    (
                        items::output_outcome("?", &text, raw.is_object().then_some(raw)).0,
                        None,
                    )
                } else {
                    self.answer(parser_state, session, id.as_deref(), (&text, raw), at, out)
                };
                let block = Block::ToolResult {
                    reported_duration_ms: duration.or_else(|| items::reported_duration(&text)),
                    call_id: id,
                    outcome,
                    output: (!raw.is_null()).then_some(text),
                    data: (!raw.is_string() && !raw.is_null()).then(|| raw.clone()),
                    attachments,
                };
                (Role::User, Some(PromptKind::Harness), vec![block])
            }
            "web_search_call" => {
                // One item holds both the search and that it ran.
                let id = call_id();
                let outcome = match item.str("status").filter(|s| !s.is_empty()) {
                    Some("completed") => ToolOutcome::Ok,
                    Some("failed") => ToolOutcome::Error { reason: None },
                    _ => ToolOutcome::Unknown {
                        reason: polylogue_model::UnknownReason::StatusFieldUnreadable,
                    },
                };
                let blocks = vec![
                    Block::ToolCall {
                        written_text: None,
                        run_by_script: false,
                        call_id: id.clone(),
                        tool: Some("web_search".into()),
                        action: ToolAction::Web,
                        input: item.get("action").cloned().unwrap_or(Json::Null),
                        command: None,
                        path: None,
                    },
                    Block::ToolResult {
                        reported_duration_ms: None,
                        call_id: id,
                        outcome,
                        output: None,
                        data: None,
                        attachments: Vec::new(),
                    },
                ];
                (Role::Assistant, None, blocks)
            }
            other => (
                Role::Assistant,
                None,
                vec![Block::Other {
                    type_name: other.to_owned(),
                    data: item.clone(),
                }],
            ),
        })
    }

    /// The outcome of a call's output, and its duration when the harness
    /// recorded one. Updates the call a `write_stdin` or `wait` continues,
    /// and links an agent a `spawn_agent` call started.
    /// The output is its text and the value as recorded.
    fn answer(
        &self,
        parser_state: &mut ParserState,
        session: &SessionId,
        call_id: Option<&str>,
        (text, raw): (&str, &Json),
        at: Option<crate::time::SourceTime>,
        out: &mut Output,
    ) -> (ToolOutcome, Option<u64>) {
        let call = call_id
            .and_then(|id| parser_state.calls.get(id).cloned())
            .unwrap_or_default();
        let tool = if call.tool.is_empty() {
            "?"
        } else {
            call.tool.as_str()
        };
        let (mut outcome, running) =
            items::output_outcome(tool, text, raw.is_object().then_some(raw));
        let mut duration = None;
        if let Some(done) = &call.completed {
            outcome = done.outcome.clone();
            duration = done.duration_ms;
        }
        if let (Some(handle), Some(id)) = (running, call_id) {
            let handle = handle.key();
            let original = (id.to_owned(), parser_state.turn_id.clone());
            if call.continues.as_ref() == Some(&handle) {
                parser_state.running.entry(handle).or_insert(original);
            } else {
                parser_state.running.insert(handle, original);
            }
        }
        // A later read of a running command reports how it ended.
        if let Some(handle) = &call.continues
            && !matches!(
                outcome,
                ToolOutcome::Unknown {
                    reason: polylogue_model::UnknownReason::RunningInBackground
                }
            )
            && let Some((original, turn_id)) = parser_state.running.remove(handle)
        {
            out.background.push(BackgroundUpdate {
                turn_id,
                result_at: at.map(crate::time::SourceTime::timestamp),
                result_at_evidence: at.map_or(
                    polylogue_model::TimeAccuracy::UNKNOWN,
                    crate::time::SourceTime::accuracy,
                ),
                reported_duration_ms: None,
                session: session.clone(),
                task_id: handle.clone(),
                call_id: Some(original),
                outcome: outcome.clone(),
                output_file: None,
            });
        }
        if tool.ends_with("spawn_agent")
            && let Ok(Json::Object(reply)) = serde_json::from_str::<Json>(text.trim())
            && let Some(child) = reply
                .get("agent_id")
                .and_then(Json::as_str)
                .and_then(session_id)
        {
            link(
                out,
                LinkKind::Spawn,
                session.clone(),
                child,
                None,
                call_id.map(str::to_owned),
                "spawn_agent",
            );
        }
        if let Some(id) = call_id
            && let Some(c) = parser_state.calls.get_mut(id)
        {
            c.answered = true;
        }
        (outcome, duration)
    }

    /// A thread item the harness recorded when it finished.
    fn item_completed(
        &self,
        parser_state: &mut ParserState,
        record: Record<'_>,
        p: &Json,
        at: Option<crate::time::SourceTime>,
        out: &mut Output,
    ) -> RecordOutcome {
        let item = p.get("item").unwrap_or(&Json::Null);
        let ty = item.str("type").filter(|s| !s.is_empty()).unwrap_or("?");
        let turn_id = p
            .str("turn_id")
            .map(str::to_owned)
            .or_else(|| parser_state.turn_id.clone());
        let turn = turn_id.as_deref();
        let started = p.get("started_at_ms").and_then(time::epoch_millis);
        let completed = p.get("completed_at_ms").and_then(time::epoch_millis);
        let timed = started.is_some() || completed.is_some();
        if timed {
            let data = serde_json::json!({"turn_id":turn,"item_id":item.str("id"),"item_type":ty,
                "started_at_ms":started.map(time::SourceTime::unix_ms),
                "completed_at_ms":completed.map(time::SourceTime::unix_ms)});
            let outcome = self.event(parser_state, &data, "item_time", at, out);
            if outcome != RecordOutcome::Used {
                return outcome;
            }
        }
        match ty {
            "AgentMessage" | "UserMessage" | "Reasoning" if timed => RecordOutcome::Used,
            "AgentMessage" | "UserMessage" | "Reasoning" => {
                RecordOutcome::skipped("mirrors the response item, which is stored")
            }
            "ContextCompaction" => {
                RecordOutcome::skipped("mirrors the compacted record, which is stored")
            }
            "CommandExecution" | "FileChange" | "McpToolCall" | "WebSearch" | "ImageView" => {
                let Some(session) = self.own(parser_state) else {
                    return RecordOutcome::unreadable(
                        "no thread ID in the file name or its header",
                    );
                };
                let id = item.str("id").filter(|s| !s.is_empty()).unwrap_or("");
                if parser_state.turn_id.is_some()
                    && turn != parser_state.turn_id.as_deref()
                    && !id.is_empty()
                {
                    if let Some(done) = items::completed_record(p) {
                        out.background
                            .push(call_ended(session, id, turn_id, done, at));
                        return RecordOutcome::Used;
                    }
                    return self.event(parser_state, p, "item_completed", at, out);
                }
                if let Some(call) = parser_state.calls.get_mut(id) {
                    let Some(done) = items::completed_record(p) else {
                        return RecordOutcome::skipped("call item without a status");
                    };
                    if call.answered {
                        out.background.push(call_ended(
                            session,
                            id,
                            parser_state.turn_id.clone(),
                            done,
                            at,
                        ));
                    } else {
                        call.completed = Some(done);
                    }
                    return RecordOutcome::Used;
                }
                // A command a code-mode script ran: no call item of its own.
                let Some(blocks) = items::recovered_call(item, &mut out.blobs) else {
                    return RecordOutcome::skipped("tool item without an ID");
                };
                let Some(mid) = message_id(id) else {
                    return RecordOutcome::unreadable("item ID is empty");
                };
                let duration = items::completed_record(p).and_then(|c| c.duration_ms);
                out.messages.push(MessageRow {
                    response: None,
                    page_text: false,
                    id_kind: polylogue_model::IdKind::Native,
                    offset: record.offset,
                    end: record.offset + record.bytes.len() as u64,
                    message: {
                        let (at, time_accuracy) = crate::time::parts(at);
                        Message {
                            id: mid.clone(),
                            session,
                            parent: None,
                            role: Role::Assistant,
                            at,
                            at_quality: time_accuracy.quality,
                            at_precision: time_accuracy.precision,
                            at_until: time_accuracy.until,
                            model: None,
                            prompt_kind: Some(PromptKind::Harness),
                            blocks,
                            usage: Usage::default(),
                            stop_reason: None,
                            reported_cost_usd: None,
                            duration_ms: duration,
                            attrs: turn
                                .map(|id| ("turn_id".to_owned(), Json::from(id)))
                                .into_iter()
                                .collect(),
                            production: Production::default(),
                        }
                    },
                    attributes: Default::default(),
                });
                parser_state.last = Some(mid);
                RecordOutcome::Used
            }
            "SubAgentActivity" => {
                // A completed child is closed: forgetting it keeps the
                // carried state to the children still running.
                if item.str("kind") == Some("completed")
                    && let Some(child) = item.str("agent_thread_id").and_then(session_id)
                {
                    parser_state.spawned.remove(&child.to_string());
                }
                // An interaction may name the current agent's parent or peer.
                if item.str("kind") == Some("started")
                    && let (Some(parent), Some(child)) = (
                        self.own(parser_state),
                        item.str("agent_thread_id")
                            .filter(|s| !s.is_empty())
                            .and_then(session_id),
                    )
                    && parser_state.spawned.insert(child.to_string())
                {
                    let call = item.str("id").filter(|s| !s.is_empty()).map(str::to_owned);
                    link(
                        out,
                        LinkKind::Spawn,
                        parent,
                        child,
                        None,
                        call,
                        "SubAgentActivity",
                    );
                }
                self.event(parser_state, p, "subagent_activity", at, out)
            }
            other => {
                let kind = format!("item_{}", crate::hook_spool::snake_case(other));
                self.event(parser_state, p, &kind, at, out)
            }
        }
    }

    fn event_msg(
        &self,
        parser_state: &mut ParserState,
        record: Record<'_>,
        p: &Json,
        at: Option<crate::time::SourceTime>,
        out: &mut Output,
        records: &mut Records,
    ) -> RecordOutcome {
        let sub = p.str("type").filter(|s| !s.is_empty()).unwrap_or("?");
        match sub {
            "token_count" => {
                // Keep the observation as reported, including malformed,
                // rate-only and context-size reports. Its time is emission time.
                self.event_by_time(parser_state, p, "token_count", at, out);
                let Some(session) = self.own(parser_state) else {
                    return RecordOutcome::unreadable(
                        "no thread ID in the file name or its header",
                    );
                };
                let session = parser_state.copied_session.clone().unwrap_or(session);
                let report_id = crate::content_ids::untagged_hash(&(
                    session,
                    at.map(crate::time::SourceTime::timestamp),
                    p,
                ));
                if let Some(info) = p.get("info").filter(|info| !info.is_null())
                    && let Some(sample) = parser_state.usage.read(
                        info,
                        report_id,
                        parser_state.model.clone(),
                        parser_state.tier.clone(),
                    )
                {
                    self.event_by_time(
                        parser_state,
                        &serde_json::to_value(sample).expect("usage reading"),
                        polylogue_model::reports::USAGE_REPORT,
                        at,
                        out,
                    );
                }
                if let Some(sample) = p.get("rate_limits").and_then(quota) {
                    let identity = crate::content_ids::untagged_hash(&sample);
                    if parser_state.limits.as_ref() != Some(&identity) {
                        parser_state.limits = Some(identity);
                        // A report is this sample observed at this time: a
                        // reading that returns to an earlier value is a new
                        // report in its own place, while the same sample at
                        // the same instant stays one report.
                        let report_id = crate::content_ids::untagged_hash(&(
                            at.map(crate::time::SourceTime::timestamp),
                            &sample,
                        ));
                        let sample = polylogue_model::QuotaReport {
                            report_id,
                            sample,
                            measured_at: None,
                        };
                        self.event_by_time(
                            parser_state,
                            &serde_json::to_value(sample).expect("quota reading"),
                            polylogue_model::reports::QUOTA_REPORT,
                            at,
                            out,
                        );
                    }
                }
                RecordOutcome::Used
            }
            "item_completed" => {
                records.fields("event_msg/item_completed", p, &fields::ITEM_COMPLETED);
                self.item_completed(parser_state, record, p, at, out)
            }
            "agent_message"
            | "agent_reasoning"
            | "agent_reasoning_raw_content"
            | "agent_reasoning_section_break" => {
                RecordOutcome::skipped("mirrors a response item, which is stored")
            }
            "exec_command_end" | "patch_apply_end" | "mcp_tool_call_end" => {
                // Older rollouts: how a call ended, before item_completed.
                let id = p.str("call_id").filter(|s| !s.is_empty()).unwrap_or("");
                if p.str("turn_id")
                    .is_none_or(|turn| Some(turn) == parser_state.turn_id.as_deref())
                    && let (Some(call), Some(done)) =
                        (parser_state.calls.get_mut(id), items::completed(p))
                {
                    if call.answered
                        && let Some(session) = parser_state.session.as_ref().map(|s| s.id.clone())
                    {
                        out.background.push(call_ended(
                            session,
                            id,
                            parser_state.turn_id.clone(),
                            done,
                            at,
                        ));
                    } else {
                        call.completed = Some(done);
                    }
                }
                self.event(parser_state, p, sub, at, out)
            }
            "task_started" | "turn_started" => {
                parser_state.begin_turn(p.str("turn_id"));
                self.event(parser_state, p, sub, at, out)
            }
            "task_complete" | "turn_aborted" => {
                if let (Some(active), Some(done)) =
                    (parser_state.turn_id.as_deref(), p.str("turn_id"))
                    && active != done
                {
                    return self.event(parser_state, p, sub, at, out);
                }
                if sub == "task_complete"
                    && let (Some(answer), Some(text)) =
                        (parser_state.answer, p.str("last_agent_message"))
                    && answer != *blake3::hash(text.as_bytes()).as_bytes()
                {
                    records.field_fault(
                        "task_complete",
                        "last_agent_message differs from the assistant message",
                    );
                }
                parser_state.answer = None;
                parser_state.turn_id = None;
                // Calls do not outlive their turn; commands still running do.
                parser_state.calls.clear();
                self.event(parser_state, p, sub, at, out)
            }
            "thread_settings" => {
                if let Some(tier) = p
                    .get("thread_settings")
                    .and_then(|s| s.str("service_tier").filter(|s| !s.is_empty()))
                {
                    parser_state.tier = Some(tier.to_owned());
                }
                self.event(parser_state, p, sub, at, out)
            }
            "thread_name_updated" => {
                if let (Some(name), Some(s)) = (
                    p.str("thread_name").filter(|s| !s.is_empty()),
                    parser_state.session.as_mut(),
                ) {
                    s.offer_title(name, TitleSource::Generated);
                }
                self.event(parser_state, p, sub, at, out)
            }
            _ => self.event(parser_state, p, sub, at, out),
        }
    }
}

/// The text of a user message item, for pairing it with a `user_message`
/// event that records the same prompt.
fn user_content(item: &Json) -> Option<(&Json, String)> {
    if item.str("type").filter(|s| !s.is_empty()) != Some("message")
        || item.str("role").filter(|s| !s.is_empty()) != Some("user")
    {
        return None;
    }
    let content = item.get("content")?;
    let Json::Array(parts) = content else {
        return None;
    };
    Some((
        content,
        parts
            .iter()
            .filter_map(|c| c.str("text").filter(|s| !s.is_empty()))
            .collect::<Vec<_>>()
            .join("\n"),
    ))
}

/// The task message of a `spawn_agent` call item.
fn spawn_message(ty: &str, item: &Json) -> Option<String> {
    if ty != "response_item"
        || item.str("type") != Some("function_call")
        || !item.str("name").is_some_and(|n| n.ends_with("spawn_agent"))
    {
        return None;
    }
    let arguments: Json = serde_json::from_str(item.str("arguments")?).ok()?;
    arguments.str("message").map(str::to_owned)
}

/// Whether a Codex version writes a fork's copied-history ordinal as its
/// whole record count rather than the end of the copy (before 0.149).
fn states_whole_count(version: &str) -> bool {
    let mut parts = version.split('.').map(|p| p.parse::<u64>().ok());
    match (parts.next().flatten(), parts.next().flatten()) {
        (Some(major), Some(minor)) => major == 0 && minor < 149,
        _ => true,
    }
}

/// A user event can stand on its own or mirror a response item.
fn user_event_item(event: &Json) -> Json {
    let text = event.str("message").unwrap_or_default();
    let mut content = vec![serde_json::json!({"type": "input_text", "text": text})];
    if let Some(images) = event.array("images") {
        content.extend(
            images
                .iter()
                .filter_map(Json::as_str)
                .map(|url| serde_json::json!({"type": "input_image", "image_url": url})),
        );
    }
    if let Some(images) = event.array("local_images") {
        content.extend(
            images
                .iter()
                .filter_map(|image| image.as_str().or_else(|| image.str("path")))
                .filter(|path| !path.is_empty())
                .map(|path| serde_json::json!({"type": "local_image", "path": path})),
        );
    }
    let mut item = serde_json::json!({"type": "message", "role": "user", "content": content});
    if let Some(id) = event.str("client_id").filter(|s| !s.is_empty()) {
        item["id"] = Json::String(id.to_owned());
    }
    item
}

impl Prompt {
    fn complete_mirror(mut self, content: &Json, end: u64, out: &mut Output) -> RecordOutcome {
        let mut blobs = Vec::new();
        let mut blocks = items::message_blocks(content, &mut blobs);
        let original = &mut self.row.message.blocks;
        if !blocks
            .iter()
            .any(|block| !matches!(block, Block::Text { .. }) && !original.contains(block))
        {
            return if self.from_event {
                RecordOutcome::skipped(
                    "same prompt as the user_message event before it, which is stored",
                )
            } else {
                RecordOutcome::skipped(
                    "same prompt as the user message item before it, which is stored",
                )
            };
        }
        // Use the item's block order, including the position of its images.
        // Keep attachments recorded only in the event as well.
        if self.from_event {
            std::mem::swap(original, &mut blocks);
        }
        let extra: Vec<_> = blocks
            .into_iter()
            .filter(|block| !matches!(block, Block::Text { .. }) && !original.contains(block))
            .collect();
        // The event names a local image by path where the item carries it
        // inline: in order, the path names the item's image without one.
        let mut unnamed = original.iter_mut().filter_map(|block| match block {
            Block::Image(image) if image.url.is_none() => Some(image),
            _ => None,
        });
        let extra: Vec<_> = extra
            .into_iter()
            .filter_map(|block| match block {
                Block::Image(local)
                    if local.blob.is_none()
                        && local.url.as_deref().is_some_and(items::is_local_path) =>
                {
                    match unnamed.next() {
                        Some(image) => {
                            image.url = local.url;
                            None
                        }
                        None => Some(Block::Image(local)),
                    }
                }
                other => Some(other),
            })
            .collect();
        original.extend(extra);
        self.row.end = end;
        // Both records cite one prompt at its first offset. The same-offset
        // upsert also completes a prompt already emitted by an earlier step.
        if out
            .messages
            .last()
            .is_some_and(|row| row.offset == self.row.offset)
        {
            out.messages.pop();
        }
        out.messages.push(self.row);
        out.blobs.extend(blobs);
        RecordOutcome::Used
    }
}

/// How a call whose output was already read ended, as an update of its result.
fn call_ended(
    session: SessionId,
    call: &str,
    turn_id: Option<String>,
    done: ItemCompletion,
    at: Option<crate::time::SourceTime>,
) -> BackgroundUpdate {
    let (result_at, result_at_evidence) = crate::time::parts(at);
    BackgroundUpdate {
        turn_id,
        result_at,
        result_at_evidence,
        reported_duration_ms: done.duration_ms,
        session,
        task_id: call.to_owned(),
        call_id: Some(call.to_owned()),
        outcome: done.outcome,
        output_file: None,
    }
}

fn unquote(v: &Json) -> String {
    match v {
        Json::String(s) => s.clone(),
        other => other.to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
fn link(
    out: &mut Output,
    kind: LinkKind,
    parent: SessionId,
    child: SessionId,
    at: Option<MessageId>,
    call_id: Option<String>,
    evidence: &str,
) {
    if parent == child {
        return;
    }
    let value = Link {
        kind,
        copies_prefix: false,
        reason: None,
        parent,
        child,
        branch_point: at,
        call_id,
        evidence: evidence.to_owned(),
    };
    out.links.push(value);
}

impl Parser for Rollout {
    type ParserState = ParserState;

    fn kind(&self, v: &Json) -> String {
        let (ty, p) = envelope(v);
        match ty {
            "response_item" | "event_msg" => {
                let sub = p.str("type").filter(|s| !s.is_empty()).unwrap_or("?");
                format!("{ty}/{sub}")
            }
            _ => ty.to_owned(),
        }
    }

    fn parse_record(
        &self,
        parser_state: &mut ParserState,
        record: Record<'_>,
        v: &Json,
        out: &mut Output,
        records: &mut Records,
    ) -> RecordOutcome {
        let first = !std::mem::replace(&mut parser_state.started, true);
        if !v.is_object() {
            return RecordOutcome::unreadable("record is not a JSON object");
        }
        let (ty, p) = envelope(v);
        let sub = p.str("type").filter(|s| !s.is_empty()).unwrap_or("?");
        let ordinal = v.u64("ordinal");
        let wrapped = !std::ptr::eq(p, v);
        parser_state.item_at = if wrapped { "/payload" } else { "" };
        if ty != "session_meta"
            && let (Some(until), Some(ordinal)) = (parser_state.copied_until, ordinal)
            && ordinal >= until.saturating_sub(1)
        {
            parser_state.copied_history_complete = true;
        }
        if ty == "response_item" && sub != "token_count" {
            records.fields(&format!("response_item/{sub}"), p, fields::for_item(sub));
        }
        let user_event = ty == "event_msg" && sub == "user_message";
        if user_event {
            records.fields("event_msg/user_message", p, &fields::USER_MESSAGE);
        }
        // A checked payload's envelope is accounted on its own: the
        // driver's whole-record pass does not run once a record is checked.
        if wrapped && (user_event || (ty == "response_item" && sub != "token_count")) {
            records.fields(
                &format!("{ty} envelope"),
                &crate::fields::header(v, &["payload"]),
                &fields::ENVELOPE,
            );
        }
        parser_state.current = Some((record.offset, record.offset + record.bytes.len() as u64));
        if first {
            parser_state.usage.start();
        }
        if Self::copied(parser_state, ordinal)
            && let Some(spawned) = parser_state.unstated_boundary.as_mut()
        {
            let event_item = user_event.then(|| user_event_item(p));
            let prompt = event_item
                .as_ref()
                .or_else(|| (ty == "response_item").then_some(p))
                .and_then(user_content)
                .map(|(_, text)| text);
            if let Some(message) = spawn_message(ty, p) {
                *spawned = Some(message);
            } else if prompt.is_some() && prompt == *spawned {
                parser_state.copied_until = ordinal;
                parser_state.copied_history_complete = true;
                parser_state.unstated_boundary = None;
            }
        }
        let copied = Self::copied(parser_state, ordinal);
        parser_state.copied_session = copied
            .then(|| parser_state.copied_from.as_deref().and_then(session_id))
            .flatten();
        // Usage stays readable from a copy whose parent rollout is missing;
        // its report identity keeps it to one count when both are read.
        let token_observation =
            (ty == "event_msg" && sub == "token_count") || ty == "token_usage_record";
        if copied && ty != "response_item" && !token_observation {
            return RecordOutcome::skipped("copied from the parent thread, which stores it");
        }
        // Some writers put the time on the item, not the outer record.
        let at = v.get("timestamp").and_then(rollout_time).or_else(|| {
            wrapped
                .then_some(p)
                .and_then(|p| p.get("timestamp"))
                .and_then(rollout_time)
        });
        let prev = parser_state.prompt.take();
        if ty == "response_item" && sub == "token_count" {
            return self.event_by_time(parser_state, p, "token_count_item", at, out);
        }
        let event_item = user_event.then(|| user_event_item(p));
        if let Some(item) = event_item
            .as_ref()
            .or_else(|| (ty == "response_item").then_some(p))
            && let Some((content, text)) = user_content(item)
        {
            let from_event = event_item.is_some();
            if let Some(prev) =
                prev.filter(|prev| prev.from_event != from_event && prev.text == text)
            {
                return prev.complete_mirror(
                    content,
                    record.offset + record.bytes.len() as u64,
                    out,
                );
            }
            let d = self.response_item(parser_state, record, item, at, copied, out);
            if d == RecordOutcome::Used {
                parser_state.prompt = Some(Prompt {
                    text,
                    from_event,
                    row: out.messages.last().expect("new prompt").clone(),
                });
            }
            return d;
        }
        match ty {
            "session_meta" | "older_header" => self.session_meta(parser_state, p, at, out),
            "state" => {
                RecordOutcome::skipped("turn-state marker of 2025 rollouts; holds no content")
            }
            "response_item" => self.response_item(parser_state, record, p, at, copied, out),
            "event_msg" => self.event_msg(parser_state, record, p, at, out, records),
            "retained_context" | "realtime_item" => {
                let kind = v
                    .get("payload")
                    .and_then(|payload| payload.str("type"))
                    .filter(|kind| !kind.is_empty())
                    .unwrap_or("missing");
                if !matches!(
                    (ty, kind),
                    ("retained_context", "verified_answer")
                        | (
                            "realtime_item",
                            "realtime_session_started" | "realtime_session_closed"
                        )
                ) {
                    return RecordOutcome::skipped(format!(
                        "{ty} payload type {kind} has no reader"
                    ));
                }
                let after = (kind == "verified_answer")
                    .then(|| {
                        p.str("call_id")
                            .and_then(|call_id| parser_state.calls.get(call_id))
                            .and_then(|call| call.message.clone())
                    })
                    .flatten();
                let outcome = self.event_by_time(parser_state, p, kind, at, out);
                if outcome == RecordOutcome::Used {
                    out.events.last_mut().expect("new event").event.after = after;
                }
                outcome
            }
            "turn_context" => {
                if let Some(id) = p.str("turn_id") {
                    parser_state.begin_turn(Some(id));
                }
                if let Some(model) = p.str("model").filter(|s| !s.is_empty()) {
                    parser_state.model = Some(model.to_owned());
                }
                parser_state.effort = p.str("effort").filter(|s| !s.is_empty()).map(str::to_owned);
                if let Some(tier) = p.str("service_tier").filter(|s| !s.is_empty()) {
                    parser_state.tier = Some(tier.to_owned());
                }
                if let (Some(cwd), Some(s)) = (
                    p.str("cwd").filter(|s| !s.is_empty()),
                    parser_state.session.as_mut(),
                ) {
                    s.offer_cwd(cwd);
                }
                if let Some(s) = parser_state.session.as_mut()
                    && s.instructions.is_none()
                {
                    s.instructions = p
                        .str("user_instructions")
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned);
                }
                self.event(parser_state, p, "turn_context", at, out)
            }
            "token_usage_record" => {
                let outcome = self.event_by_time(parser_state, p, "token_usage_record", at, out);
                if outcome == RecordOutcome::Used
                    && let Some(report) = parser_state.usage.record(
                        p,
                        parser_state.model.clone(),
                        parser_state.tier.clone(),
                    )
                {
                    self.event_by_time(
                        parser_state,
                        &serde_json::to_value(report).expect("usage reading"),
                        polylogue_model::reports::USAGE_REPORT,
                        at,
                        out,
                    );
                }
                outcome
            }
            "compacted" => {
                records.fields("compacted", p, &fields::COMPACTED);
                // A fork starts from its parent's history: the last
                // identified item is where it branched. Keep that history
                // as source data, without creating authored messages.
                if parser_state.last.is_none()
                    && let Some(history) = p.array("replacement_history")
                    && let Some(at) = history
                        .iter()
                        .rev()
                        .find_map(|i| i.str("id").filter(|s| !s.is_empty()))
                    && let Some(point) = message_id(at)
                {
                    if parser_state.copied_until.is_some() {
                        parser_state.branch_point = Some(point);
                    } else if let Some(mut relation) = parser_state.branch_relation.take() {
                        relation.branch_point = Some(point);
                        out.links.push(relation);
                    }
                }
                let outcome = self.event(parser_state, &Json::Null, "compaction", at, out);
                let mut boundary = polylogue_model::CompactionBoundary {
                    kept: p
                        .array("replacement_history")
                        .into_iter()
                        .flatten()
                        .filter_map(|item| item.str("id").filter(|s| !s.is_empty()))
                        .filter_map(message_id)
                        .collect(),
                    replacement_history: p
                        .get("replacement_history")
                        .cloned()
                        .unwrap_or(Json::Null),
                    ..Default::default()
                };
                if let Some(summary) = p.str("message").filter(|s| !s.is_empty()) {
                    let item = serde_json::json!({"type":"compaction_summary", "message":summary});
                    if self.response_item(parser_state, record, &item, at, false, out)
                        == RecordOutcome::Used
                    {
                        boundary.summary = parser_state.last.clone();
                    }
                }
                let restated = !boundary.replacement_history.is_null();
                if let Some(row) = out.events.last_mut() {
                    row.event.data = serde_json::to_value(boundary).expect("boundary is JSON");
                    // The restated history stays in the stored record.
                    if restated {
                        row.stored_fields = vec![polylogue_model::StoredField {
                            block: None,
                            field: "/replacement_history".into(),
                            start: record.offset,
                            end: record.offset + record.bytes.len() as u64,
                            pointer: format!("{}/replacement_history", parser_state.item_at),
                        }];
                    }
                }
                outcome
            }
            "world_state" | "inter_agent_communication_metadata" => {
                self.event(parser_state, p, ty, at, out)
            }
            _ => RecordOutcome::skipped("unrecognized record type"),
        }
    }

    fn flush(&self, parser_state: &mut ParserState, out: &mut Output, _finished: bool) {
        // Nothing read yet names nothing: the session's facts come with its
        // first record.
        if !parser_state.scope_recorded
            && parser_state.session.is_some()
            && let Some(session) = self.own(parser_state)
        {
            Self::unknown_boundaries(session, out);
            parser_state.scope_recorded = true;
        }
        // A partial copied prefix cannot locate its final point.
        if parser_state.copied_history_complete
            && let Some(mut relation) = parser_state.branch_relation.take()
        {
            relation.branch_point = parser_state.branch_point.clone();
            out.links.push(relation);
        }
        out.sessions = parser_state.session.iter().cloned().collect();
    }
}

#[cfg(test)]
mod tests;

/// Opaque provider values stay in the original bytes. The parsed block
/// names their location for whole-value reads.
fn stored_item_fields(
    ty: &str,
    item: &Json,
    item_at: &str,
    row: &MessageRow,
) -> Vec<polylogue_model::StoredField> {
    match ty {
        "reasoning"
            if matches!(
                row.message.blocks.first(),
                Some(Block::Thinking {
                    signature: Some(_),
                    ..
                })
            ) =>
        {
            vec![polylogue_model::StoredField {
                block: Some(0),
                field: "/signature".into(),
                start: row.offset,
                end: row.end,
                pointer: format!("{item_at}/encrypted_content"),
            }]
        }
        "agent_message" => item
            .array("content")
            .into_iter()
            .flatten()
            .enumerate()
            .filter_map(|(index, part)| {
                part.str("encrypted_content")
                    .filter(|value| !value.is_empty())?;
                Some(polylogue_model::StoredField {
                    // Block zero records the sender and recipient.
                    block: Some((index + 1) as u64),
                    field: "/data/ciphertext".into(),
                    start: row.offset,
                    end: row.end,
                    pointer: format!("{item_at}/content/{index}/encrypted_content"),
                })
            })
            .collect(),
        _ => Vec::new(),
    }
}
