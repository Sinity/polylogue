//! Claude Code session files under its configuration directory
//! (`$CLAUDE_CONFIG_DIR`, default `~/.claude`):
//!
//! - `projects/<project>/<session>.jsonl`, the main transcript, and a copy
//!   some versions keep at `<project>/<session>/<session>.jsonl`;
//! - subagent transcripts in `<project>/<session>/subagents/agent-<id>.jsonl`,
//!   Workflow agents one level deeper in `subagents/workflows/<run>/`, and
//!   the older layout `<project>/agent-<id>.jsonl`;
//! - a Workflow run's journal, `subagents/workflows/<run>/journal.jsonl`.
//!
//! One line is one record. An assistant response arrives as several
//! records sharing `message.id`, one per content block; they become one
//! message. A message copied from another session (a resume replays the
//! earlier history) keeps its ID and its original session, so it is stored
//! once. Copying is recorded independently of explicit provider links.

use polylogue_model::JsonExt;
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("claude-code", 15);
/// Version 15 reads a record that was copied out of a cloud session as that
/// session's ([`cloud_copy`]). A file that holds none keeps its parse: only
/// this version keeps the mark such a message has.
pub(crate) const COPIED_OUT_CHANGE: crate::origin::NarrowChange = crate::origin::NarrowChange {
    part: PART,
    from: &[14],
    retry_unreadable: false,
    prompt: None,
    fields: &[
        ("user", &fields::MESSAGE_FIELDS),
        ("assistant", &fields::MESSAGE_FIELDS),
        ("summary", &fields::MESSAGE_FIELDS),
    ],
};
// Only the file reader accepts arbitrary export labels. The embedded
// readers keep their own contracts. The index migration marks imported
// chains for reparse before unchanged native chains can take this version.
pub(crate) const FILE_PART: crate::origin::ParserPart =
    crate::origin::ParserPart::new("claude-code", 16);
pub(crate) const EXPORT_CHANGE: crate::origin::NarrowChange = crate::origin::NarrowChange {
    part: FILE_PART,
    from: &[15],
    retry_unreadable: false,
    prompt: None,
    fields: &[],
};
pub const ORIGIN: &str = "claude-code";

pub mod blocks;
pub(crate) mod cloud_copy;
mod export;
mod fields;
pub mod instructions;
pub(crate) mod workflow_run;

pub mod side;

use crate::lines::Record;
use crate::origin::Root;
use crate::parse::{BackgroundUpdate, MessageRow, Output, Parse, Parser};
use crate::time;
use crate::{RecordOutcome, Records};
use polylogue_model::{
    ApiError, Attribution, Block, CopyMode, CopyObservation, CopyRun, ErrorReason, Event, EventRow,
    IdKind, Json, Link, LinkKind, Message, MessageId, NativeId, Origin, Production, PromptKind,
    QuotaLimit, QuotaSample, QuotaWindow, Role, Session, SessionId, SessionKind, Timestamp,
    TitleSource, ToolOutcome, Usage,
};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::Path;

pub const ROOT: Root = Root {
    env: Some("CLAUDE_CONFIG_DIR"),
    default: ".claude",
};

pub(crate) const LOCATIONS: &[&str] = &[
    "projects/*/*.jsonl",
    "projects/*/*/*.jsonl",
    "projects/*/*/subagents/agent-*.jsonl",
    "projects/*/*/subagents/workflows/*/agent-*.jsonl",
    "projects/*/*/subagents/workflows/*/journal.jsonl",
];

pub fn recognize(path: &Path, head: &crate::document::Head<'_>) -> bool {
    let head = head.bytes;
    File::from_path(path).is_some() && crate::document::starts_object_lines(head)
}

pub fn open(path: &Path) -> Option<Parse> {
    File::from_path(path).map(|file| Parse::Lines(Box::new(ClaudeCode { file })))
}

/// Only a native directory layout gives the filename authority over
/// records. A user can name a standalone export even `agent-anything`.
pub(crate) fn open_import(path: &Path) -> Option<Parse> {
    Some(match File::at(path, true)? {
        File::Export { .. } => Parse::Export(Box::<export::Transcript>::default()),
        file => Parse::Lines(Box::new(ClaudeCode { file })),
    })
}

/// Which kind of file is being read, from its place in the directory tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum File {
    /// A supplied filename is a label, never a session or copy target.
    Export { owner: Option<String> },
    /// A session's own transcript. `stem` is the session ID the file name
    /// carries (an `.orphaned-…` suffix removed).
    Main { stem: String },
    /// A subagent's transcript. `stem` is the file name (`agent-<id>`).
    Subagent { stem: String },
    /// A Workflow run's journal: which agents it started and what each
    /// returned. `session` is the session that ran the workflow.
    Journal { session: String, run: String },
    /// A transcript another program retrieved of a cloud session. Its name
    /// is that of the retrieval, and names no session.
    Retrieved { session: SessionId },
}

impl File {
    pub fn from_path(path: &Path) -> Option<Self> {
        Self::at(path, false)
    }

    fn at(path: &Path, imported: bool) -> Option<Self> {
        if path.extension()? != "jsonl" {
            return None;
        }
        let name = path.file_stem()?.to_str()?;
        let dirs: Vec<&str> = path
            .ancestors()
            .skip(1)
            .take(4)
            .map(|p| p.file_name().and_then(|n| n.to_str()).unwrap_or(""))
            .collect();
        let dir = |i: usize| dirs.get(i).copied().unwrap_or("");
        // `<session>/subagents/workflows/<run>/…`
        let in_workflow = dir(1) == "workflows" && dir(2) == "subagents";
        if in_workflow && name == "journal" {
            return Some(Self::Journal {
                session: dir(3).to_owned(),
                run: dir(0).to_owned(),
            });
        }
        let agent = name.starts_with("agent-");
        if agent && (dir(0) == "subagents" || in_workflow) {
            return Some(Self::Subagent {
                stem: name.to_owned(),
            });
        }
        if dir(0) == "subagents" || in_workflow {
            return None;
        }
        let in_tree = path
            .ancestors()
            .skip(1)
            .any(|p| p.file_name().is_some_and(|n| n == "projects"));
        if imported && !in_tree {
            return Some(Self::Export { owner: None });
        }
        if agent {
            // The older layout kept subagent transcripts beside the session.
            return Some(Self::Subagent {
                stem: name.to_owned(),
            });
        }
        let stem = name.split('.').next().unwrap_or(name);
        // Inside the tool's own tree the layout decides: a copy of the
        // transcript in the session's own directory reads as another input
        // of the same session, and any other file there is not a
        // transcript. An exported file brought in by `import` can sit
        // anywhere.
        if in_tree && dir(1) != "projects" && dir(0) != stem {
            return None;
        }
        Some(Self::Main {
            stem: stem.to_owned(),
        })
    }
}

pub(crate) struct ClaudeCode {
    pub(crate) file: File,
}

/// What the parser carries from one record to the next. A response
/// written as several records yields one row per record, and a record that
/// stands for another yields an alias row; both are joined when the chain's
/// reading is formed ([`crate::chain_names`]).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ParserState {
    /// The latest message, for placing events on the timeline.
    last: Option<MessageId>,
    /// A compaction boundary waiting for the summary record that follows
    /// it, so the boundary names its summary message. Any other record
    /// sends it as it is. Its range runs to the end of the record that sends
    /// it, since the event depends on the bytes up to there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pending_boundary: Option<Event>,
    /// Its ID, when every copy of its record states it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pending_boundary_id: Option<String>,
    compaction_ownership_reported: bool,
    /// The session-wide names (plan `slug`, `teamName`) last recorded, by
    /// kind and session, so each event is sent once per name, not with
    /// every record. A file names a few sessions.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    names: BTreeMap<String, String>,
    /// The directory each session was last in, by native ID.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    cwd: BTreeMap<String, String>,
    /// One entry per sidechain in the file: its latest record's UUID names
    /// its session. A parent other than a sidechain's latest record starts
    /// a separate sidechain.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    sidechains: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    open_tasks: BTreeMap<String, BTreeMap<String, String>>,
    /// The file opened with a prompt queued and no prompt has followed
    /// yet: the next one is the prompt the session was started with, which
    /// a program supplied (`claude -p`, or a prompt on the command line).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    queued_prompt: bool,
    /// The file's first record has been read. Its byte offset cannot say
    /// so: a byte order mark or blank lines may come before it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    started: bool,
    /// The prompt each session's records belong to (`promptId`), by native
    /// session ID. Records after a prompt that carry no key of their own
    /// (the responses and tool results) belong to it until the next one.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    prompts: BTreeMap<String, String>,
    /// Tool calls without a result yet, by the UUID of the record holding
    /// them. A result record names that record (`sourceToolAssistantUUID`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    open_calls: BTreeMap<String, Vec<String>>,
    /// The agents a Workflow run started for each of its tasks, in order.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    attempts: BTreeMap<String, Vec<String>>,
    /// What the file holds of cloud sessions, by the native ID of the local
    /// session that copied it.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    copied: BTreeMap<String, cloud_copy::Copied>,
}

impl ParserState {
    /// The boundary that waits, to be sent as it is or with its summary.
    fn take_boundary(&mut self) -> Option<EventRow> {
        let id = self.pending_boundary_id.take();
        let event = self.pending_boundary.take()?;
        Some(EventRow { id, ..event.into() })
    }

    /// The prompt a record belongs to: its own `promptId`, else the
    /// session's latest.
    fn prompt(&mut self, session: &str, v: &Json) -> Option<String> {
        match v.text("promptId") {
            Some(prompt) => {
                self.prompts.insert(session.to_owned(), prompt.to_owned());
                Some(prompt.to_owned())
            }
            None => self.prompts.get(session).cloned(),
        }
    }

    /// Keeps the calls an assistant record opens and closes the ones a
    /// result answers. A result without a call ID takes the call of the
    /// record it names in `sourceToolAssistantUUID` when that record holds
    /// exactly one open call. Returns the open calls of the named record as
    /// they were before this record answered any.
    fn pair_calls(&mut self, v: &Json, role: Role, blocks: &mut [Block]) -> Vec<String> {
        let source = v.text("sourceToolAssistantUUID").map(str::to_owned);
        let before = source
            .as_ref()
            .and_then(|uuid| self.open_calls.get(uuid).cloned())
            .unwrap_or_default();
        if role == Role::Assistant {
            let calls: Vec<String> = blocks
                .iter()
                .filter_map(|block| match block {
                    Block::ToolCall {
                        call_id: Some(id), ..
                    } if !id.is_empty() => Some(id.clone()),
                    _ => None,
                })
                .collect();
            if let Some(uuid) = v.text("uuid")
                && !calls.is_empty()
            {
                self.open_calls.insert(uuid.to_owned(), calls);
            }
            return before;
        }
        let mut unkeyed = 0;
        for block in blocks.iter_mut() {
            if let Block::ToolResult { call_id, .. } = block {
                match call_id {
                    Some(id) => self.close_call(id),
                    None => unkeyed += 1,
                }
            }
        }
        if unkeyed == 1
            && let [only] = before.as_slice()
            && let Some(Block::ToolResult { call_id, .. }) = blocks
                .iter_mut()
                .find(|block| matches!(block, Block::ToolResult { call_id: None, .. }))
        {
            *call_id = Some(only.clone());
            self.close_call(only);
        }
        before
    }

    fn close_call(&mut self, id: &str) {
        self.open_calls.retain(|_, calls| {
            calls.retain(|call| call != id);
            !calls.is_empty()
        });
    }

    fn record_tasks(&mut self, session: &SessionId, blocks: &[Block]) {
        let native = session.native().as_str();
        for block in blocks {
            match block {
                Block::ToolCall {
                    tool: Some(tool),
                    call_id: Some(id),
                    input,
                    ..
                } if tool == "Task" => {
                    if let Some(prompt) = input.text("prompt") {
                        self.open_tasks
                            .entry(native.to_owned())
                            .or_default()
                            .insert(id.clone(), prompt.to_owned());
                    }
                }
                Block::ToolResult {
                    call_id: Some(id), ..
                } => {
                    if let Some(tasks) = self.open_tasks.get_mut(native) {
                        tasks.remove(id);
                        if tasks.is_empty() {
                            self.open_tasks.remove(native);
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

fn origin() -> Origin {
    Origin::new(ORIGIN).expect("constant origin")
}

fn session_id(native: &str) -> Option<SessionId> {
    Some(SessionId::new(origin(), NativeId::new(native).ok()?))
}

fn message_id(native: &str) -> Option<MessageId> {
    Some(MessageId::new(origin(), NativeId::new(native).ok()?))
}

/// The session a record belongs to and its kind.
struct RecordSession {
    native: String,
    kind: SessionKind,
    sidechain_start: bool,
}

/// One record being read: its bytes and place, its decoded value, and the
/// session it states.
#[derive(Clone, Copy)]
struct Decoded<'a> {
    record: Record<'a>,
    value: &'a Json,
    session: &'a RecordSession,
}

/// The kind of an agent file's session, from the name Claude Code gives the
/// agent: the call that compacted the parent's history runs as
/// `acompact-…`, the call suggesting the operator's next prompt as
/// `aprompt_suggestion-…`.
fn agent_kind(native: &str) -> SessionKind {
    if native.starts_with("agent-acompact") {
        SessionKind::Compaction
    } else if native.starts_with("agent-aprompt_suggestion") {
        SessionKind::Suggestion
    } else {
        SessionKind::Subagent
    }
}

impl ClaudeCode {
    fn record_session(&self, parser_state: &ParserState, v: &Json) -> RecordSession {
        match &self.file {
            File::Subagent { stem } => {
                let native = v
                    .text("agentId")
                    .map(|a| format!("agent-{a}"))
                    .unwrap_or_else(|| stem.clone());
                let kind = agent_kind(&native);
                RecordSession {
                    native,
                    kind,
                    sidechain_start: false,
                }
            }
            File::Journal { session, .. } => RecordSession {
                native: session.clone(),
                kind: SessionKind::Main,
                sidechain_start: false,
            },
            File::Main { .. } | File::Export { .. } | File::Retrieved { .. } => {
                let base = self.main_session(v).unwrap_or_default().into_owned();
                if v.bool("isSidechain") == Some(true) {
                    let uuid = v
                        .text("uuid")
                        .map(str::to_owned)
                        .unwrap_or_else(|| crate::content_ids::untagged_hash(v));
                    let earlier = parser_state
                        .sidechains
                        .get(&uuid)
                        .or_else(|| {
                            v.str("parentUuid")
                                .and_then(|parent| parser_state.sidechains.get(parent))
                        })
                        .filter(|session| session.starts_with(&format!("{base}~side-")));
                    let first = format!("{base}~side-{uuid}");
                    RecordSession {
                        sidechain_start: earlier.is_none_or(|session| *session == first),
                        native: earlier.cloned().unwrap_or(first),
                        kind: SessionKind::Sidechain,
                    }
                } else {
                    RecordSession {
                        native: base,
                        kind: SessionKind::Main,
                        sidechain_start: false,
                    }
                }
            }
        }
    }

    /// The local session a record names, or the file's.
    fn local_session<'a>(&'a self, v: &'a Json) -> Option<&'a str> {
        v.text("sessionId").or(match &self.file {
            File::Main { stem } | File::Subagent { stem } => Some(stem.as_str()),
            File::Export { owner } => owner.as_deref(),
            File::Journal { .. } | File::Retrieved { .. } => None,
        })
    }

    /// The main session a record belongs to: the local one, or the part of
    /// it that was copied out of a cloud session.
    fn main_session<'a>(&'a self, v: &'a Json) -> Option<Cow<'a, str>> {
        let local = self.local_session(v)?;
        Some(if self.holds_copies() && cloud_copy::is_copy(v) {
            Cow::Owned(cloud_copy::part_of(local))
        } else {
            Cow::Borrowed(local)
        })
    }

    /// The record's session, stated with the record's wrapper fields. Also
    /// sends the link that explains why a record belongs to a session other
    /// than the file's own.
    fn session(
        &self,
        parser_state: &mut ParserState,
        v: &Json,
        record_session: &RecordSession,
        out: &mut Output,
    ) -> Option<SessionId> {
        self.state_session(parser_state, v, record_session, None, out)
    }

    fn state_session(
        &self,
        parser_state: &mut ParserState,
        v: &Json,
        record_session: &RecordSession,
        fork: Option<(&SessionId, &MessageId)>,
        out: &mut Output,
    ) -> Option<SessionId> {
        let stated = session_id(&record_session.native)?;
        let id = if let Some((parent, at)) = fork {
            state(out, Session::new(stated.clone(), record_session.kind));
            link_at(
                out,
                LinkKind::Fork,
                parent.clone(),
                stated.clone(),
                Some(at.clone()),
                None,
                "forkedFrom",
            );
            parent.clone()
        } else {
            stated.clone()
        };
        // What a client wrote of itself into a copy it made is about its own
        // session, which states it (`cloud_copy`). Only the directory places
        // the cloud session too: it holds a checkout of the same repository.
        let copy = self.holds_copies() && cloud_copy::is_copy(v);
        if let Some(parent) = v.text("resumeSessionId").and_then(session_id)
            && parent != stated
        {
            link(
                out,
                LinkKind::Resume,
                parent,
                stated.clone(),
                "resumeSessionId",
            );
        }
        if fork.is_none() && !copy {
            let copied_into = match (&self.file, record_session.kind) {
                (File::Main { stem }, SessionKind::Main) => session_id(stem),
                (File::Subagent { stem }, SessionKind::Subagent | SessionKind::Suggestion)
                    if agent_kind(stem) != SessionKind::Compaction =>
                {
                    session_id(stem)
                }
                _ => None,
            };
            if let Some(child) = copied_into.filter(|child| *child != id) {
                out.copies.push(CopyObservation::Source {
                    run: CopyRun {
                        parent: id.clone(),
                        child,
                        mode: CopyMode::FromChain,
                        source: None,
                    },
                    expected_members: None,
                });
            }
        }
        let mut s = Session::new(id.clone(), record_session.kind);
        let retrieved = matches!(self.file, File::Retrieved { .. });
        if let Some(cwd) = v.text("cwd").filter(|_| !(copy && retrieved)) {
            // A step's directories continue from the one the session was
            // last in, so its moves, a move back included, join the earlier
            // ones (`Session::merge`).
            if !out.sessions.iter().any(|stated| stated.id == id)
                && let Some(previous) = parser_state.cwd.get(id.native().as_str())
            {
                s.offer_cwd(previous);
            }
            s.offer_cwd(cwd);
            parser_state
                .cwd
                .insert(id.native().as_str().to_owned(), cwd.to_owned());
        }
        if let Some(branch) = v.text("gitBranch").filter(|_| !copy) {
            s.git_branch = Some(branch.to_owned());
            // `HEAD` is written outside a checkout too.
            if let Some(cwd) = v.text("cwd").filter(|_| branch != "HEAD") {
                let at = v.get("timestamp").and_then(time::rfc3339);
                let at = at.map(|at| at.timestamp());
                let unnamed = polylogue_model::RepositoryIdentity::default();
                let inside = polylogue_model::DirectoryStatement::inside(cwd, at, unnamed);
                out.state_directory(inside);
            }
        }
        if let Some(version) = v.text("version").filter(|_| !copy) {
            s.tool_version = Some(version.to_owned());
        }
        if let Some(at) = v.get("timestamp").and_then(time::rfc3339) {
            s.offer_start(at);
        }
        if let Some(mode) = v.text("sessionKind") {
            s.mode = Some(mode.to_owned());
        }
        state(out, s);
        Some(id)
    }

    /// The file's own session, for records that name none.
    fn own_session(&self, v: &Json, out: &mut Output) -> Option<SessionId> {
        self.own_session_with(v, out, |_| {})
    }

    /// The session the record `v` says something about as the file's own,
    /// stated with what `facts` adds.
    fn own_session_with(
        &self,
        v: &Json,
        out: &mut Output,
        facts: impl FnOnce(&mut Session),
    ) -> Option<SessionId> {
        let (native, kind) = match &self.file {
            File::Main { .. } if cloud_copy::is_copy(v) => {
                (self.main_session(v)?, SessionKind::Main)
            }
            File::Main { stem } => (stem.into(), SessionKind::Main),
            File::Journal { session, .. } => (session.into(), SessionKind::Main),
            File::Subagent { stem } => (stem.into(), agent_kind(stem)),
            File::Export { .. } | File::Retrieved { .. } => {
                (self.main_session(v)?, SessionKind::Main)
            }
        };
        let id = session_id(&native)?;
        let mut s = Session::new(id.clone(), kind);
        facts(&mut s);
        state(out, s);
        Some(id)
    }

    /// Session-wide names carried on every record: the plan file the
    /// session writes (`slug`, as `plans/<slug>.md`) and the agent team it
    /// belongs to (`teamName`). Each is sent as an event when it first
    /// appears or changes, so readers find it from the session.
    fn names(
        &self,
        parser_state: &mut ParserState,
        record: Record<'_>,
        v: &Json,
        out: &mut Output,
    ) {
        if let Some(slug) = v.text("slug") {
            let data = serde_json::json!({ "slug": slug, "file": format!("plans/{slug}.md") });
            self.name_event(parser_state, record, v, out, "plan", slug, data);
        }
        if let Some(team) = v.text("teamName") {
            let data = serde_json::json!({ "team": team });
            self.name_event(parser_state, record, v, out, "team", team, data);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn name_event(
        &self,
        parser_state: &mut ParserState,
        record: Record<'_>,
        v: &Json,
        out: &mut Output,
        kind: &str,
        name: &str,
        data: Json,
    ) {
        let Some(native) = self.main_session(v) else {
            return;
        };
        let key = format!("{kind}\u{0}{native}");
        if parser_state.names.get(&key).map(String::as_str) == Some(name) {
            return;
        }
        parser_state.names.insert(key, name.to_owned());
        if let Some(session) = session_id(&native) {
            out.push_event(Event {
                after: parser_state.last.clone(),
                range: Some(record.range()),
                ..Event::new(
                    Some(session),
                    kind.to_owned(),
                    v.get("timestamp").and_then(time::rfc3339),
                    data,
                )
            });
        }
    }

    fn event(
        &self,
        parser_state: &mut ParserState,
        decoded: Decoded<'_>,
        kind: &str,
        out: &mut Output,
    ) -> RecordOutcome {
        let Decoded {
            record,
            value: v,
            session: record_session,
        } = decoded;
        let session = match v.get("sessionId").or(v.get("agentId")) {
            Some(_) => self.session(parser_state, v, record_session, out),
            None => self.own_session(v, out),
        };
        if session.is_none() && !matches!(self.file, File::Export { .. }) {
            return RecordOutcome::unreadable("session ID is empty");
        }
        out.push_event(Event {
            after: session.as_ref().and(parser_state.last.clone()),
            range: Some(record.range()),
            ..Event::new(
                session,
                kind.to_owned(),
                v.get("timestamp").and_then(time::rfc3339),
                context_boundary(kind, v),
            )
        });
        RecordOutcome::Used
    }

    /// The summary message of a compaction. The boundary record written just
    /// before it is sent now, naming this message; a summary with no such
    /// record (older versions) is a boundary of its own.
    fn compaction_summary(
        &self,
        parser_state: &mut ParserState,
        decoded: Decoded<'_>,
        out: &mut Output,
        records: &mut Records,
    ) -> RecordOutcome {
        let Decoded {
            record,
            session: record_session,
            ..
        } = decoded;
        let mut pending = parser_state.take_boundary();
        // A summary completes only its own session's boundary; another
        // session's boundary is sent as it is.
        if let Some(mut other) = pending.take_if(|b| {
            b.event.session.as_ref().map(|s| s.native().as_str())
                != Some(record_session.native.as_str())
        }) {
            other.event.range = other
                .event
                .range
                .map(|(start, _)| (start, record.range().1));
            out.events.push(other);
        }
        let own = if pending.is_none() {
            if self.event(parser_state, decoded, "compaction", out) != RecordOutcome::Used {
                return RecordOutcome::unreadable("compaction has no session");
            }
            out.events.pop()
        } else {
            None
        };
        let outcome = self.message(parser_state, decoded, Role::User, out, records);
        if let Some(mut row) = pending.or(own) {
            let boundary = &mut row.event;
            boundary.range = boundary.range.map(|(start, _)| (start, record.range().1));
            let mut data: polylogue_model::CompactionBoundary =
                serde_json::from_value(boundary.data.clone()).unwrap_or_default();
            data.summary = parser_state.last.clone();
            boundary.data = serde_json::to_value(data).expect("boundary is JSON");
            out.events.push(row);
        }
        outcome
    }

    /// An attachment record: an event with the whole record. Each MCP
    /// server it reports as failed is an event of its own, and the text the
    /// harness rendered from it for the model (`rendered[].content`) is
    /// context the model saw, as a hook's additional context is.
    fn attachment(
        &self,
        parser_state: &mut ParserState,
        decoded: Decoded<'_>,
        out: &mut Output,
        records: &mut Records,
    ) -> RecordOutcome {
        let Decoded {
            record,
            value: v,
            session: record_session,
        } = decoded;
        let outcome = self.event(parser_state, decoded, "attachment", out);
        if outcome != RecordOutcome::Used {
            return outcome;
        }
        records.fields("attachment", v, &fields::ATTACHMENT_FIELDS);
        let Some(session) = self.session(parser_state, v, record_session, out) else {
            return RecordOutcome::unreadable("session ID is empty");
        };
        for text in v.get("attachment").into_iter().flat_map(hook_context) {
            out.links
                .extend(crate::session_references::injected(&session, text));
        }
        let at = v.get("timestamp").and_then(time::rfc3339);
        let mut invalid = None;
        if let Some(failed) = v.get("attachment").and_then(|a| a.get("failedMcpServers")) {
            match failed.as_array() {
                Some(failed) => {
                    for server in failed {
                        let Some(name) = server.text("name") else {
                            invalid = Some("a failed MCP server has no name");
                            continue;
                        };
                        out.push_event(Event {
                            after: parser_state.last.clone(),
                            range: Some(record.range()),
                            ..Event::new(
                                Some(session.clone()),
                                "mcp_server_failed",
                                at,
                                serde_json::json!({
                                    "name": name,
                                    "error": server.get("error"),
                                    "code": server.get("errorCode"),
                                }),
                            )
                        });
                    }
                }
                None => invalid = Some("failedMcpServers is not an array"),
            }
        }
        // Without a URL the record says that the page was given up.
        if let Some(url) = v
            .get("attachment")
            .filter(|a| a.str("type") == Some("remote_session_change"))
            .and_then(|a| polylogue_model::session_url(a.str("url")?))
        {
            out.push_event(Event {
                after: parser_state.last.clone(),
                range: Some(record.range()),
                ..Event::new(
                    Some(session.clone()),
                    polylogue_model::SESSION_URL_EVENT,
                    at,
                    serde_json::json!({ "url": url }),
                )
            });
        }
        if let Some((prompt, prompt_kind)) = queued_prompt(v) {
            let blocks = blocks::blocks(v, prompt, &mut out.blobs);
            let mut attrs = message_attrs(v, &Json::Null, &blocks);
            if cloud_copy::is_marked(v) {
                attrs.insert("queued_command".into(), Json::Bool(true));
            }
            if let Some(prompt) = parser_state.prompt(session.native().as_str(), v) {
                attrs.insert("prompt_id".into(), Json::String(prompt));
            }
            let written = AttachedMessage {
                role: Role::User,
                prompt_kind,
                blocks,
                attrs,
            };
            return match self.attached(parser_state, record, v, session, written, out) {
                Ok(()) => invalid.map_or(outcome, RecordOutcome::unreadable),
                Err(unreadable) => unreadable,
            };
        }
        let mut blocks = Vec::new();
        if let Some(rendered) = v.get("rendered") {
            match rendered.as_array() {
                Some(rendered) => {
                    for part in rendered {
                        match part.get("content") {
                            Some(Json::String(text)) if !text.is_empty() => {
                                blocks.push(Block::Text { text: text.clone() })
                            }
                            Some(Json::String(_)) | None => {}
                            Some(_) => invalid = Some("rendered content is not text"),
                        }
                    }
                }
                None => invalid = Some("rendered is not an array"),
            }
        }
        if !blocks.is_empty() {
            let written = AttachedMessage {
                role: Role::System,
                prompt_kind: Some(PromptKind::InjectedContext),
                blocks,
                attrs: Default::default(),
            };
            if let Err(unreadable) = self.attached(parser_state, record, v, session, written, out) {
                return unreadable;
            }
        }
        match invalid {
            Some(reason) => RecordOutcome::unreadable(reason),
            None => outcome,
        }
    }

    /// Adds the message an attachment record holds.
    fn attached(
        &self,
        parser_state: &mut ParserState,
        record: Record<'_>,
        v: &Json,
        session: SessionId,
        written: AttachedMessage,
        out: &mut Output,
    ) -> Result<(), RecordOutcome> {
        let AttachedMessage {
            role,
            prompt_kind,
            blocks,
            attrs,
        } = written;
        let (id, id_kind) = match v.text("uuid") {
            Some(uuid) => (message_id(uuid), IdKind::Native),
            None => (
                crate::content_ids::named(&session, role, &blocks, record.offset),
                IdKind::Content,
            ),
        };
        let id = id.ok_or_else(|| RecordOutcome::unreadable("message ID is empty"))?;
        out.messages.push(MessageRow::new(
            record.range(),
            id_kind,
            Message {
                parent: written_parent(v),
                prompt_kind,
                blocks,
                attrs,
                ..Message::new(
                    id.clone(),
                    session,
                    role,
                    v.get("timestamp").and_then(time::rfc3339),
                )
            },
        ));
        parser_state.last = Some(id);
        Ok(())
    }

    fn hook_summary(
        &self,
        parser_state: &mut ParserState,
        decoded: Decoded<'_>,
        summary: HookText,
        out: &mut Output,
    ) -> RecordOutcome {
        let Decoded {
            record,
            value: v,
            session: record_session,
        } = decoded;
        let outcome = self.event(parser_state, decoded, "stop_hook_summary", out);
        if outcome != RecordOutcome::Used {
            return outcome;
        }
        let HookText {
            blocks,
            context_blocks,
            invalid,
        } = summary;
        if !blocks.is_empty() {
            let Some(session) = self.session(parser_state, v, record_session, out) else {
                return RecordOutcome::unreadable("session ID is empty");
            };
            let (id, id_kind) = match v.text("uuid") {
                Some(uuid) => (message_id(uuid), IdKind::Native),
                None => (
                    crate::content_ids::named(&session, Role::System, &blocks, record.offset),
                    IdKind::Content,
                ),
            };
            let Some(id) = id else {
                return RecordOutcome::unreadable("message ID is empty");
            };
            // The summary records supplied feedback, including when the
            // hook prevented continuation. It is not a delivery receipt.
            // This sidecar cites fields as the harness wrote them, not a value
            // stated in the message. The commit decides whether they were observed
            // locally or only declared by an import; neither changes the message hash.
            let injected_context = !context_blocks.is_empty();
            let hook_fields = context_blocks
                .into_iter()
                .map(|(block, source_index)| polylogue_model::ParsedHookField {
                    block,
                    start: record.offset,
                    end: record.range().1,
                    pointer: format!("/hookAdditionalContext/{source_index}"),
                })
                .collect();
            out.messages.push(MessageRow {
                attributes: polylogue_model::MessageAttributes {
                    hook_fields,
                    ..Default::default()
                },
                ..MessageRow::new(
                    record.range(),
                    id_kind,
                    Message {
                        parent: written_parent(v),
                        prompt_kind: Some(if injected_context {
                            PromptKind::InjectedContext
                        } else {
                            PromptKind::Harness
                        }),
                        blocks,
                        ..Message::new(
                            id.clone(),
                            session,
                            Role::System,
                            v.get("timestamp").and_then(time::rfc3339),
                        )
                    },
                )
            });
            parser_state.last = Some(id);
        }
        match invalid {
            Some(reason) => RecordOutcome::unreadable(reason),
            None => outcome,
        }
    }

    fn message(
        &self,
        parser_state: &mut ParserState,
        decoded: Decoded<'_>,
        role: Role,
        out: &mut Output,
        records: &mut Records,
    ) -> RecordOutcome {
        let Decoded {
            record,
            value: v,
            session: record_session,
        } = decoded;
        let kind = self.kind(v);
        records.fields(&kind, v, &fields::MESSAGE_FIELDS);
        let child = session_id(&record_session.native);
        let marked = self.holds_copies() && cloud_copy::is_marked(v);
        let fork = v.get("forkedFrom").and_then(|fork| {
            let parent = fork.str("sessionId")?;
            let parent = if marked {
                session_id(&cloud_copy::part_of(parent))?
            } else {
                session_id(parent)?
            };
            let message = message_id(fork.str("messageUuid")?)?;
            (Some(&parent) != child.as_ref()).then_some((parent, message))
        });
        let session_kind = record_session.kind;
        let sidechain_start = record_session.sidechain_start;
        let Some(session) = self.state_session(
            parser_state,
            v,
            record_session,
            fork.as_ref().map(|(parent, message)| (parent, message)),
            out,
        ) else {
            return RecordOutcome::unreadable("session ID is empty");
        };
        let msg = v.get("message").unwrap_or(&Json::Null);
        let content = msg.get("content").unwrap_or(&Json::Null);
        let mut blocks = blocks::blocks(v, content, &mut out.blobs);
        let end = record.range().1;
        let copied = fork.is_some();
        let (id, id_kind) = if let Some((parent, message)) = fork {
            let child = child.expect("a copy has a named child");
            out.copies.push(CopyObservation::Member {
                run: CopyRun {
                    parent,
                    child,
                    mode: CopyMode::Listed,
                    source: None,
                },
                message: message.clone(),
                position: [record.offset, 0],
                agreeing_blocks: None,
            });
            if let Some(name) = v.str("uuid").and_then(message_id)
                && name != message
            {
                out.aliases.push(polylogue_model::Alias {
                    offset: record.offset,
                    end,
                    name,
                    target: Some(message.clone()),
                });
            }
            (Some(message), IdKind::Native)
        } else {
            match v.text("uuid") {
                Some(uuid) => (message_id(uuid), IdKind::Native),
                None => (
                    crate::content_ids::named_blocks(&session, role, &mut blocks, record.offset),
                    IdKind::Content,
                ),
            }
        };
        let Some(id) = id else {
            return RecordOutcome::unreadable("message ID is empty");
        };
        if session_kind == SessionKind::Main && self.holds_copies() {
            parser_state.record_tasks(&session, &blocks);
        }
        let prompt_kind = if role == Role::User {
            // A subagent's prompts come from the agent that started it: its
            // opening prompt, a fork's boilerplate and directive, and later
            // messages that agent sends. A record copied from the parent
            // keeps the parent's writer.
            let spawned = matches!(
                session_kind,
                SessionKind::Subagent | SessionKind::Suggestion
            );
            let own_subagent = spawned
                && matches!(&self.file, File::Subagent { stem } if stem == session.native().as_str());
            let delegated = !copied
                && (sidechain_start || spawned && (written_parent(v).is_none() || own_subagent));
            prompt_kind(
                v,
                content,
                session_kind,
                delegated,
                &mut parser_state.queued_prompt,
            )
        } else {
            None
        };
        let usage = msg.get("usage").map(usage).unwrap_or_default();
        let stop_reason = msg.text("stop_reason").map(str::to_owned);
        let model = msg.text("model");
        // This reserved value marks a runtime-authored notice.
        let harness = role == Role::Assistant && model == Some("<synthetic>");
        let model = model.filter(|_| !harness).map(str::to_owned);
        let cost = v.get("costUSD").and_then(Json::as_number).cloned();
        let duration = v.u64("durationMs");
        let production = production(v, msg);
        if production.server_tool_use.is_none()
            && msg
                .pointer("/usage/server_tool_use")
                .is_some_and(|value| !value.is_null())
        {
            records.field_fault(&kind, "unreadable usage.server_tool_use");
        }
        let source_calls = parser_state.pair_calls(v, role, &mut blocks);
        let mut attrs = message_attrs(v, msg, &blocks);
        if let Some(prompt) = parser_state.prompt(session.native().as_str(), v) {
            attrs.insert("prompt_id".into(), Json::String(prompt));
        }
        // An agent call's result names the agent it started: the parent's
        // side of the spawn link, with the call. Agents started in parallel
        // each bind to the call whose result metadata names them; an agent
        // no result claims binds to the call of the message the record
        // answers, when that message held one open call.
        for (agent, call) in blocks::started_agents(v, content) {
            let call = call.or_else(|| match source_calls.as_slice() {
                [only] => Some(only.clone()),
                _ => None,
            });
            if let Some(child) = session_id(&format!("agent-{agent}"))
                && child != session
            {
                link_at(
                    out,
                    LinkKind::Spawn,
                    session.clone(),
                    child,
                    None,
                    call,
                    "toolUseResult.agentId",
                );
            }
        }

        // Each record of a response is a row of its own, carrying the key
        // that ties the records together; the sample joins them into one
        // message. Runtime notices keep their own record identity.
        let response = (role == Role::Assistant && !harness)
            .then(|| {
                msg.text("id")
                    .or_else(|| v.text("requestId"))
                    .map(str::to_owned)
            })
            .flatten();
        let message = Message {
            parent: written_parent(v),
            model,
            prompt_kind: if harness {
                Some(PromptKind::Harness)
            } else {
                prompt_kind
            },
            blocks,
            usage,
            stop_reason,
            reported_cost_usd: cost,
            duration_ms: duration,
            attrs,
            production,
            ..Message::new(
                id.clone(),
                session,
                role,
                v.get("timestamp").and_then(time::rfc3339),
            )
        };
        out.messages.push(MessageRow {
            response,
            ..MessageRow::new((record.offset, end), id_kind, message)
        });
        parser_state.last = Some(id);
        RecordOutcome::Used
    }

    /// A Workflow journal record: an agent the run started, what it
    /// returned, or the run's launch. Each spawned agent is linked to the
    /// session that ran the workflow and named by its label.
    fn journal(
        &self,
        parser_state: &mut ParserState,
        decoded: Decoded<'_>,
        ty: &str,
        out: &mut Output,
    ) -> RecordOutcome {
        let v = decoded.value;
        let kind = match ty {
            "started" => "workflow_agent_started",
            "result" => "workflow_agent_result",
            "launched" => "workflow_launched",
            _ => return RecordOutcome::skipped("unrecognized journal record"),
        };
        let Some(parent) = self.own_session(v, out) else {
            return RecordOutcome::unreadable("session ID is empty");
        };
        if let Some(agent) = v.text("agentId").map(|a| format!("agent-{a}"))
            && let Some(child) = session_id(&agent)
        {
            link(
                out,
                LinkKind::Spawn,
                parent,
                child.clone(),
                "workflow journal",
            );
            if let Some(label) = v.text("label") {
                let mut agent = Session::new(child, SessionKind::Subagent);
                agent.offer_title(label, TitleSource::AgentName);
                state(out, agent);
            }
        }
        let (key, agent) = (v.text("key"), v.text("agentId"));
        let outcome = self.event(parser_state, decoded, kind, out);
        if outcome != RecordOutcome::Used {
            return outcome;
        }
        let event = &mut out.events.last_mut().expect("the event just sent").event;
        if let (Some(data), File::Journal { run, .. }) = (event.data.as_object_mut(), &self.file) {
            data.insert("run".into(), run.as_str().into());
            // A task keeps its key when the run starts another agent for
            // it, so the agents started under one key are its attempts. The
            // result names the one whose answer the run took.
            if let (Some(key), Some(agent)) = (key, agent) {
                let attempts = parser_state.attempts.entry(key.to_owned()).or_default();
                let known = attempts.iter().position(|started| started == agent);
                let at = known.unwrap_or(attempts.len());
                if known.is_none() {
                    attempts.push(agent.to_owned());
                }
                data.insert("attempt".into(), (at + 1).into());
                if at > 0 {
                    data.insert("retry_of".into(), attempts[at - 1].as_str().into());
                }
            }
        }
        outcome
    }

    fn title(&self, v: &Json, field: &str, source: TitleSource, out: &mut Output) -> RecordOutcome {
        let Some(text) = v.text(field) else {
            return RecordOutcome::skipped(format!("no {field}"));
        };
        if self
            .own_session_with(v, out, |s| s.offer_title(text, source))
            .is_none()
        {
            return RecordOutcome::unreadable("session ID is empty");
        }
        RecordOutcome::Used
    }
}

/// Explicit authorship wins over the position of the prompt in the file.
/// `None` when the writer is unknown: a prompt a program supplied (through
/// the SDK, or as the prompt a session was started with), which may relay a
/// person's words or another agent's. Versions that record no prompt source
/// name the SDK as the record's entry point; before that only the prompt
/// queued at the head of the file shows it, and `queued` holds until that
/// prompt has been read.
fn prompt_kind(
    v: &Json,
    content: &Json,
    session_kind: SessionKind,
    delegated: bool,
    queued: &mut bool,
) -> Option<PromptKind> {
    if v.bool("isCompactSummary") == Some(true) {
        return Some(PromptKind::CompactionSummary);
    }
    let kind = blocks::prompt_kind(v, content);
    // A copied launch can contain a harness preamble and a prompt in
    // one string. Keep both, without claiming who wrote the remainder.
    if kind == PromptKind::InjectedContext
        && cloud_copy::is_marked(v)
        && let Some(rest) = content
            .as_str()
            .and_then(|s| s.trim_start().strip_prefix("<system-reminder>"))
        && let Some((_, tail)) = rest.split_once("</system-reminder>")
        && !tail.trim().is_empty()
        && !tail.trim_start().starts_with('<')
        && v.get("origin").is_none()
        && v.bool("isMeta") != Some(true)
    {
        return None;
    }
    let human = blocks::persons_turn(v);
    let written = matches!(kind, PromptKind::Prose | PromptKind::Command);
    let started_with = written && std::mem::take(queued);
    if kind == PromptKind::Prose && session_kind == SessionKind::Compaction && !human {
        return None;
    }
    if delegated && !human && written {
        return Some(PromptKind::Model);
    }
    let entry = v.text("entrypoint");
    let supplied = v.str("promptSource") == Some("sdk")
        || entry.is_some_and(|e| e.starts_with("sdk"))
        || started_with && entry.is_none();
    if !human && written && supplied {
        return None;
    }
    Some(kind)
}

/// States a session's facts from one record: merged into what the step
/// already states about it, as the writer merges steps.
fn state(out: &mut Output, mut session: Session) {
    match out.sessions.iter_mut().find(|s| s.id == session.id) {
        Some(stated) => {
            let cwd = std::mem::take(&mut session.cwd);
            stated.merge(&session);
            for dir in &cwd {
                stated.offer_cwd(dir);
            }
        }
        None => out.sessions.push(session),
    }
}

fn link(out: &mut Output, kind: LinkKind, parent: SessionId, child: SessionId, evidence: &str) {
    link_at(out, kind, parent, child, None, None, evidence);
}

fn link_at(
    out: &mut Output,
    kind: LinkKind,
    parent: SessionId,
    child: SessionId,
    at: Option<MessageId>,
    call_id: Option<String>,
    evidence: &str,
) {
    out.links.push(Link {
        copies_prefix: matches!(evidence, "fork-context-ref" | cloud_copy::MARK),
        branch_point: at,
        call_id,
        ..Link::new(kind, parent, child, evidence.to_owned())
    });
}

/// The texts of an attachment that holds a hook's context.
fn hook_context(attachment: &Json) -> Vec<&str> {
    if attachment.str("type") != Some("hook_additional_context") {
        return Vec::new();
    }
    match attachment.get("content") {
        Some(Json::Array(texts)) => texts.iter().filter_map(Json::as_str).collect(),
        Some(Json::String(text)) => vec![text],
        _ => Vec::new(),
    }
}

/// The record's parent as the source names it.
fn written_parent(v: &Json) -> Option<MessageId> {
    v.text("parentUuid").and_then(message_id)
}

/// Where a record starts and ends in its input.
/// Claude Code's subscription windows: five hours from the first response
/// after the last window ended, and a week on a fixed schedule. They exist
/// whether or not a turn was ever refused.
pub(crate) const QUOTA_LIMITS: &[QuotaLimit] = &[
    QuotaLimit {
        limit: Cow::Borrowed("five_hour"),
        minutes: polylogue_model::FIVE_HOUR_MINUTES,
        from_first_response: true,
    },
    QuotaLimit {
        limit: Cow::Borrowed("seven_day"),
        minutes: polylogue_model::WEEK_MINUTES,
        from_first_response: false,
    },
];

/// `quotaLimits`, which Claude Code records only when it refuses a turn:
/// `{status, resetsAt, rateLimitType}`.
fn quota(q: &Json) -> Option<QuotaSample> {
    let kind = q.text("rateLimitType")?;
    let limit = QUOTA_LIMITS.iter().find(|l| {
        kind == l.limit
            || (l.minutes == polylogue_model::WEEK_MINUTES && kind.starts_with("seven_day"))
    })?;
    let status = q.text("status").map(str::to_owned);
    Some(QuotaSample {
        windows: vec![QuotaWindow {
            limit: QuotaLimit {
                limit: Cow::Owned(kind.to_owned()),
                ..limit.clone()
            },
            // A refused turn means the window is used up; other states do
            // not say how much.
            used_percent: (status.as_deref() == Some("rejected")).then_some(100.0),
            resets_at: q.i64("resetsAt").and_then(Timestamp::from_unix_seconds),
            status,
        }],
        ..QuotaSample::default()
    })
}

/// How the harness produced a message: settings, attribution and the
/// API's diagnostics (`Production`).
fn production(v: &Json, msg: &Json) -> Production {
    let s = |k: &str| v.text(k).map(str::to_owned);
    let kept = |x: Option<&Json>| x.filter(|x| !x.is_null()).cloned();
    Production {
        server_tool_use: msg
            .pointer("/usage/server_tool_use")
            .and_then(|value| serde_json::from_value(value.clone()).ok()),
        iterations: msg.pointer("/usage/iterations").and_then(Json::as_u64),
        phase: None,
        response_boundary_unknown: None,
        effort: s("effort").or_else(|| s("perTurnEffort")),
        requested_model: s("requestedModel"),
        advisor_model: s("advisorModel"),
        attribution: Attribution {
            agent: s("attributionAgent"),
            skill: s("attributionSkill"),
            plugin: s("attributionPlugin"),
            mcp_server: s("attributionMcpServer"),
            mcp_tool: s("attributionMcpTool"),
        },
        thinking_ms: v.u64("thinkingDurationMs"),
        first_token_ms: msg.u64("ttftMs"),
        api_error: s("error").map(|kind| ApiError {
            kind,
            status: v.u64("apiErrorStatus").and_then(|n| u16::try_from(n).ok()),
        }),
        cache_miss: kept(
            msg.get("diagnostics")
                .and_then(|d| d.get("cache_miss_reason")),
        ),
        refusal: kept(msg.get("stop_details")),
        permission: kept(v.get("permissionDecision")),
        request: s("requestRef"),
        request_id: s("requestId"),
        turn_origin: s("turnOrigin"),
        quota: v.get("quotaLimits").and_then(quota),
    }
}

fn context_boundary(kind: &str, value: &Json) -> Json {
    let strings = |pointer: &str| {
        value
            .pointer(pointer)
            .and_then(Json::as_array)
            .map(|values| {
                values
                    .iter()
                    .filter_map(Json::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default()
    };
    match kind {
        "compaction" => serde_json::to_value(polylogue_model::CompactionBoundary {
            pre_tokens: value
                .pointer("/compactMetadata/preTokens")
                .and_then(Json::as_u64),
            post_tokens: value
                .pointer("/compactMetadata/postTokens")
                .and_then(Json::as_u64),
            trigger: value
                .pointer("/compactMetadata/trigger")
                .and_then(Json::as_str)
                .map(str::to_owned),
            kept: value
                .pointer("/compactMetadata/preservedMessages/uuids")
                .and_then(Json::as_array)
                .into_iter()
                .flatten()
                .filter_map(Json::as_str)
                .filter_map(message_id)
                .collect(),
            kept_range: value
                .pointer("/compactMetadata/preservedSegment")
                .and_then(|segment| {
                    Some(polylogue_model::KeptRange {
                        first: segment.str("headUuid").and_then(message_id)?,
                        last: segment.str("tailUuid").and_then(message_id)?,
                    })
                }),
            kept_after: value
                .pointer("/compactMetadata/preservedMessages/anchorUuid")
                .or_else(|| value.pointer("/compactMetadata/preservedSegment/anchorUuid"))
                .and_then(Json::as_str)
                .and_then(message_id),
            ..Default::default()
        })
        .expect("boundary is JSON"),
        "microcompaction" => serde_json::to_value(polylogue_model::MicrocompactionBoundary {
            tokens_saved: value
                .pointer("/microcompactMetadata/tokensSaved")
                .and_then(Json::as_u64),
            removed_calls: strings("/microcompactMetadata/compactedToolIds"),
            removed_attachments: strings("/microcompactMetadata/clearedAttachmentUUIDs"),
        })
        .expect("boundary is JSON"),
        _ => value.clone(),
    }
}

fn message_attrs(record: &Json, message: &Json, blocks: &[Block]) -> serde_json::Map<String, Json> {
    let mut attrs = crate::fields::attributes(record, &fields::MESSAGE_FIELDS);
    for (field, attr) in [
        ("promptSource", "prompt_source"),
        ("entrypoint", "entrypoint"),
    ] {
        if let Some(value) = record.text(field) {
            attrs.insert(attr.into(), Json::String(value.to_owned()));
        }
    }
    if let Some(usage) = message.object("usage") {
        let details: serde_json::Map<String, Json> = usage
            .iter()
            .filter(|(key, _)| {
                !matches!(
                    key.as_str(),
                    "input_tokens"
                        | "output_tokens"
                        | "cache_read_input_tokens"
                        | "cache_creation_input_tokens"
                        | "service_tier"
                )
            })
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        if !details.is_empty() {
            attrs.insert("usage".into(), Json::Object(details));
        }
    }
    if let Some(result) = record.get("toolUseResult") {
        let in_result = blocks.iter().any(|block| matches!(block, Block::ToolResult { data: Some(data), .. } if data == result || data.get("toolUseResult") == Some(result)));
        if in_result {
            attrs.remove("toolUseResult");
        } else {
            attrs.insert("toolUseResult".into(), result.clone());
        }
    }
    let details: Vec<Json> = message
        .array("content")
        .into_iter()
        .flatten()
        .enumerate()
        .filter_map(|(position, block)| {
            let fields: serde_json::Map<String, Json> = block
                .as_object()?
                .iter()
                .filter(|(key, _)| {
                    matches!(
                        key.as_str(),
                        "citations" | "summaries" | "start_timestamp" | "stop_timestamp"
                    )
                })
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect();
            (!fields.is_empty()).then(|| serde_json::json!({"position":position,"fields":fields}))
        })
        .collect();
    if !details.is_empty() {
        attrs.insert("content".into(), Json::Array(details));
    }
    attrs
}

/// The usage object of an Anthropic Messages response.
pub(crate) fn usage(u: &Json) -> Usage {
    let n = |k: &str| u.u64(k);
    let thinking = n("thinking_tokens").or_else(|| {
        u.pointer("/output_tokens_details/thinking_tokens")
            .and_then(Json::as_u64)
    });
    // `output_tokens` counts thinking too; `Usage.output` excludes it. A
    // record whose thinking exceeds its output leaves output unknown.
    let output = match (n("output_tokens"), thinking) {
        (Some(output), Some(thinking)) => output.checked_sub(thinking),
        (output, None) => output,
        (None, Some(_)) => None,
    };
    Usage {
        input_including_cache: None,
        input: n("input_tokens"),
        cached_input: n("cache_read_input_tokens"),
        cache_write: n("cache_creation_input_tokens"),
        output,
        reasoning: thinking,
        cache_write_long: u
            .get("cache_creation")
            .and_then(|c| c.u64("ephemeral_1h_input_tokens")),
        service_tier: u.text("service_tier").map(str::to_owned),
        speed: u.text("speed").map(str::to_owned),
    }
}

/// Polylogue labels typed diagnostics for readers; the error and reason
/// strings stay unchanged. The complete summary as the harness wrote it remains in its event.
struct HookText {
    blocks: Vec<Block>,
    /// Original block ordinal and the position in the record's own array.
    context_blocks: Vec<(u64, usize)>,
    invalid: Option<&'static str>,
}

fn hook_text(v: &Json) -> HookText {
    let mut blocks = Vec::new();
    let mut context_blocks = Vec::new();
    let mut invalid = None;
    if let Some(errors) = v.get("hookErrors") {
        match errors.as_array() {
            Some(errors) => {
                for error in errors {
                    match error.as_str() {
                        Some(error) => blocks.push(Block::Text {
                            text: format!("Stop hook error:\n{error}"),
                        }),
                        None => invalid = Some("hookErrors contains a non-string value"),
                    }
                }
            }
            None => invalid = Some("hookErrors is not an array of strings"),
        }
    }
    let prevented = v.get("preventedContinuation");
    if prevented.is_some_and(|value| !value.is_boolean()) {
        invalid = Some("preventedContinuation is not a boolean");
    }
    let reason = v.get("stopReason");
    if reason.is_some_and(|value| !value.is_string()) {
        invalid = Some("stopReason is not a string");
    }
    if prevented.and_then(Json::as_bool) == Some(true) {
        blocks.push(Block::Text {
            text: "Stop hook prevented continuation.".into(),
        });
        if let Some(reason) = reason.and_then(Json::as_str) {
            blocks.push(Block::Text {
                text: format!("Stop hook reason:\n{reason}"),
            });
        }
    }
    if let Some(context) = v.get("hookAdditionalContext") {
        match context.as_array() {
            Some(context) => {
                for (source_index, text) in context.iter().enumerate() {
                    match text.as_str() {
                        Some(text) => {
                            context_blocks.push((blocks.len() as u64, source_index));
                            blocks.push(Block::Text {
                                text: text.to_owned(),
                            });
                        }
                        None => invalid = Some("hookAdditionalContext contains a non-string value"),
                    }
                }
            }
            None => invalid = Some("hookAdditionalContext is not an array of strings"),
        }
    }
    HookText {
        blocks,
        context_blocks,
        invalid,
    }
}

/// A background task's completion, from the notification the harness
/// queues for the model.
fn background_update(v: &Json) -> Option<(String, ToolOutcome, Option<String>, Option<String>)> {
    let content = v.str("content")?;
    let tag = |name: &str| {
        let open = format!("<{name}>");
        let start = content.find(&open)? + open.len();
        let end = content[start..].find(&format!("</{name}>"))?;
        Some(content[start..start + end].trim().to_owned())
    };
    let task = tag("task-id")?;
    let exit = tag("summary").and_then(|s| {
        let at = s.find("exit code")? + "exit code".len();
        s[at..]
            .trim()
            .split(|c: char| !c.is_ascii_digit() && c != '-')
            .next()?
            .parse()
            .ok()
    });
    let outcome = match tag("status")?.as_str() {
        "completed" => ToolOutcome::Ok,
        "failed" => ToolOutcome::Error {
            reason: exit.map(ErrorReason::ExitCode),
        },
        "killed" | "stopped" => ToolOutcome::Error {
            reason: Some(ErrorReason::Interrupted),
        },
        _ => return None,
    };
    Some((task, outcome, tag("tool-use-id"), tag("output-file")))
}

impl Parser for ClaudeCode {
    type ParserState = ParserState;

    /// Session facts go out in the order of their native IDs.
    fn flush(&self, parser_state: &mut ParserState, out: &mut Output, finished: bool) {
        // No summary follows a boundary at the end of a finished input.
        if finished && let Some(boundary) = parser_state.take_boundary() {
            out.events.push(boundary);
        }
        out.sessions
            .sort_by(|a, b| a.id.native().as_str().cmp(b.id.native().as_str()));
    }

    fn kind(&self, v: &Json) -> String {
        let ty = v.text("type").unwrap_or("?");
        let sub = match ty {
            "system" => v.text("subtype"),
            "progress" => v.get("data").and_then(|d| d.text("type")),
            _ => None,
        };
        match sub {
            Some(sub) => format!("{ty}/{sub}"),
            None => ty.to_owned(),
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
        let before = cloud_copy::Before::of(out);
        let outcome = self.read_record(parser_state, record, v, out, records);
        self.relate_copy(parser_state, v, before, out);
        outcome
    }
}

impl ClaudeCode {
    fn read_record(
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
        let Some(ty) = v.text("type") else {
            return RecordOutcome::skipped("no type field");
        };
        if first {
            parser_state.queued_prompt =
                ty == "queue-operation" && v.str("operation") == Some("enqueue");
        }
        // Worked out once, before the sidechain map below moves on.
        let record_session = self.record_session(parser_state, v);
        let decoded = Decoded {
            record,
            value: v,
            session: &record_session,
        };
        if let File::Journal { .. } = self.file {
            return self.journal(parser_state, decoded, ty, out);
        }
        // A top-level user type also occurs in other tools' logs. Only
        // Claude's message envelope is evidence for a transcript turn.
        if matches!(ty, "user" | "assistant") && !v.get("message").is_some_and(Json::is_object) {
            return RecordOutcome::unreadable("missing message object");
        }
        if record_session.kind == SessionKind::Sidechain {
            self.sidechain(parser_state, v, ty, &record_session, out);
        }
        let hook = (ty == "system" && v.text("subtype") == Some("stop_hook_summary"))
            .then(|| hook_text(v));
        let message_record = matches!(ty, "user" | "assistant")
            || (ty == "summary" && v.get("message").is_some())
            || hook
                .as_ref()
                .is_some_and(|summary| !summary.blocks.is_empty())
            || ty == "attachment" && (renders_context(v) || queued_prompt(v).is_some());
        if !message_record {
            alias_row(record, v, out);
        }
        self.names(parser_state, record, v, out);
        if record_session.kind == SessionKind::Compaction
            && !parser_state.compaction_ownership_reported
        {
            self.compaction_ownership(record, v, out);
            parser_state.compaction_ownership_reported = true;
        }
        if matches!(ty, "summary" | "custom-title" | "ai-title") {
            records.fields(ty, v, &fields::TITLE_FIELDS);
        }
        if ty == "continued-in" {
            records.fields(ty, v, &fields::CONTINUATION_FIELDS);
        }
        let summary = (ty == "user" && v.bool("isCompactSummary") == Some(true))
            || (ty == "summary" && v.get("message").is_some());
        if !summary && let Some(mut boundary) = parser_state.take_boundary() {
            let range = &mut boundary.event.range;
            *range = range.map(|(start, _)| (start, record.range().1));
            out.events.push(boundary);
        }
        match ty {
            "user" if summary => self.compaction_summary(parser_state, decoded, out, records),
            "user" => self.message(parser_state, decoded, Role::User, out, records),
            "assistant" => self.message(parser_state, decoded, Role::Assistant, out, records),
            "system" => match v.text("subtype") {
                Some("stop_hook_summary") => self.hook_summary(
                    parser_state,
                    decoded,
                    hook.expect("recognized stop-hook summary"),
                    out,
                ),
                Some("compact_boundary") => {
                    records.fields("system/compact_boundary", v, &fields::COMPACTION_FIELDS);
                    let outcome = self.event(parser_state, decoded, "compaction", out);
                    if outcome == RecordOutcome::Used {
                        parser_state.pending_boundary = out.events.pop().map(|row| row.event);
                        parser_state.pending_boundary_id = self
                            .holds_copies()
                            .then(|| cloud_copy::sole_event_id(v, "compaction"))
                            .flatten();
                    }
                    outcome
                }
                Some("microcompact_boundary") => {
                    records.fields(
                        "system/microcompact_boundary",
                        v,
                        &fields::COMPACTION_FIELDS,
                    );
                    self.event(parser_state, decoded, "microcompaction", out)
                }
                Some(sub) => self.event(parser_state, decoded, &sub.replace('-', "_"), out),
                None => RecordOutcome::skipped("system record without a subtype"),
            },
            "attachment" => self.attachment(parser_state, decoded, out, records),
            "pr-link"
            | "permission-mode"
            | "last-prompt"
            | "bridge-session"
            | "frame-link"
            | "worktree-state"
            | "artifact-comment-monitor"
            | "artifact-autoreact-ledger" => {
                self.event(parser_state, decoded, &ty.replace('-', "_"), out)
            }
            "file-history-snapshot" | "file-history-delta" => {
                self.event(parser_state, decoded, "file_history", out)
            }
            "cost-state" => self.event(parser_state, decoded, "tool_cost", out),
            // The request the harness sent the model, rebuilt exactly: the
            // system prompt and tools (`shape`) and each message as sent
            // (`blob`) are keyed by hash, and the request lists them.
            "api-request" => self.event(parser_state, decoded, "api_request", out),
            "api-request-shape" => self.event(parser_state, decoded, "api_request_shape", out),
            "api-request-blob" => self.event(parser_state, decoded, "api_request_blob", out),
            "started" => self.event(parser_state, decoded, "subagent_started", out),
            "result" => self.event(parser_state, decoded, "subagent_result", out),
            "queue-operation" => {
                if let Some((task_id, outcome, call_id, output_file)) = background_update(v)
                    && let Some(session) = match v.get("sessionId") {
                        Some(_) => self.session(parser_state, v, &record_session, out),
                        None => self.own_session(v, out),
                    }
                {
                    let (result_at, result_at_evidence) =
                        crate::time::parts(v.get("timestamp").and_then(time::rfc3339));
                    out.background.push(BackgroundUpdate {
                        turn_id: None,
                        result_at,
                        result_at_evidence,
                        reported_duration_ms: v.u64("durationMs"),
                        session,
                        task_id,
                        call_id,
                        outcome,
                        output_file,
                        of_item: false,
                    });
                }
                self.event(parser_state, decoded, "queue", out)
            }
            "relocated" => {
                if let Some(dir) = v.text("relocatedCwd") {
                    self.own_session_with(v, out, |s| s.offer_cwd(dir));
                }
                self.event(parser_state, decoded, "relocated", out)
            }
            "agent-name" => {
                let d = self.title(v, "agentName", TitleSource::AgentName, out);
                if d != RecordOutcome::Used {
                    return d;
                }
                self.event(parser_state, decoded, "agent_name", out)
            }
            "custom-title" => self.title(v, "customTitle", TitleSource::Custom, out),
            "ai-title" => self.title(v, "aiTitle", TitleSource::Generated, out),
            // A `summary` line with only its text titles the session
            // (`leafUuid` names the message it summarizes). One carrying a
            // `message` is the summary a compaction replay wrote.
            "summary" if v.get("message").is_some() => {
                let mut value = v.clone();
                value["isCompactSummary"] = Json::Bool(true);
                let decoded = Decoded {
                    value: &value,
                    ..decoded
                };
                self.compaction_summary(parser_state, decoded, out, records)
            }
            "summary" => self.title(v, "summary", TitleSource::Summary, out),
            "continued-in" => {
                let (Some(parent), Some(child)) = (
                    self.own_session(v, out),
                    v.text("continuedInSessionId").and_then(session_id),
                ) else {
                    return RecordOutcome::skipped("continued-in without a target");
                };
                link(
                    out,
                    LinkKind::Continuation,
                    parent,
                    child,
                    "continuedInSessionId",
                );
                RecordOutcome::Used
            }
            "fork-context-ref" => {
                let child = self.session(parser_state, v, &record_session, out);
                let (Some(parent), Some(child)) =
                    (v.text("parentSessionId").and_then(session_id), child)
                else {
                    return RecordOutcome::skipped("fork-context-ref without a parent");
                };
                // Evidence for the subagent link, with its branch point:
                // never a second parent.
                let at = v.text("parentLastUuid").and_then(message_id);
                link_at(
                    out,
                    LinkKind::Spawn,
                    parent,
                    child,
                    at,
                    None,
                    "fork-context-ref",
                );
                self.event(parser_state, decoded, "fork_context", out)
            }
            "progress" => {
                let data = v.get("data").unwrap_or(&Json::Null);
                match data.text("type") {
                    Some("agent_progress") => {
                        self.agent_progress(parser_state, decoded, data, out, records)
                    }
                    Some("hook_progress") => self.event(parser_state, decoded, "hook_run", out),
                    Some(_) => {
                        RecordOutcome::skipped("progress tick; the tool's own result supersedes it")
                    }
                    None => RecordOutcome::skipped("progress without data"),
                }
            }
            "mode" => RecordOutcome::skipped("always \"normal\" in observed data"),
            "atis-latch" => RecordOutcome::skipped("always empty in observed data"),
            "agent-color" => RecordOutcome::skipped("terminal colour only; names no agent"),
            "init" => RecordOutcome::skipped("empty start marker"),
            _ => {
                records.fields(ty, v, &fields::UNKNOWN_RECORD);
                RecordOutcome::skipped("unrecognized record type")
            }
        }
    }

    /// A sidechain record: names its sidechain session by the sidechain's
    /// latest record, and on its first record links it to the session that
    /// started it, with the `Task` call whose prompt it repeats when exactly
    /// one open call matches.
    fn sidechain(
        &self,
        parser_state: &mut ParserState,
        v: &Json,
        ty: &str,
        record_session: &RecordSession,
        out: &mut Output,
    ) {
        let uuid = v
            .text("uuid")
            .map(str::to_owned)
            .unwrap_or_else(|| crate::content_ids::untagged_hash(v));
        if record_session.sidechain_start
            && !parser_state.sidechains.contains_key(&uuid)
            && v.get("sessionId").is_some()
            && let Some(parent) = self.main_session(v).and_then(|main| session_id(&main))
            && let Some(child) = session_id(&record_session.native)
        {
            let content = v.pointer("/message/content");
            let mut matching = parser_state
                .open_tasks
                .get(parent.native().as_str())
                .into_iter()
                .flatten()
                .filter(|(_, prompt)| {
                    let contains = |value: &Json| {
                        value
                            .as_str()
                            .is_some_and(|text| text.contains(prompt.as_str()))
                            || value.str("type") == Some("text")
                                && value
                                    .str("text")
                                    .is_some_and(|text| text.contains(prompt.as_str()))
                    };
                    ty == "user"
                        && match content {
                            Some(Json::Array(items)) => items.iter().any(contains),
                            Some(value) => contains(value),
                            None => false,
                        }
                });
            let call = matching
                .next()
                .filter(|_| matching.next().is_none())
                .map(|(id, _)| id.clone());
            link_at(
                out,
                LinkKind::Spawn,
                parent,
                child,
                None,
                call,
                "isSidechain",
            );
        }
        if let Some(parent) = v.str("parentUuid") {
            parser_state.sidechains.remove(parent);
        }
        parser_state
            .sidechains
            .insert(uuid, record_session.native.clone());
    }

    /// A compaction agent's file does not say which work session owns the
    /// replay; this is said once per file.
    fn compaction_ownership(&self, record: Record<'_>, v: &Json, out: &mut Output) {
        let session = self.own_session(v, out);
        out.push_event(Event { range: Some(record.range()), ..Event::new(session, "compaction_ownership_unknown", v.get("timestamp").and_then(time::rfc3339), serde_json::json!({
                "reason": "compactor identity and root carrier do not establish which work session owns the replay"
            })) });
    }

    /// An agent's progress as its parent's transcript records it: the spawn
    /// link with its call, and the agent's message it carries, named and
    /// joined as in the agent's own file.
    fn agent_progress(
        &self,
        parser_state: &mut ParserState,
        decoded: Decoded<'_>,
        data: &Json,
        out: &mut Output,
        records: &mut Records,
    ) -> RecordOutcome {
        let Decoded {
            record,
            value: v,
            session: record_session,
        } = decoded;
        records.fields("progress/agent_progress", v, &fields::AGENT_PROGRESS_FIELDS);
        let parent = self.session(parser_state, v, record_session, out);
        let child = data
            .text("agentId")
            .and_then(|a| session_id(&format!("agent-{a}")));
        let (Some(parent), Some(child)) = (parent, child) else {
            return RecordOutcome::skipped("agent progress without an agent ID");
        };
        let call = v.text("parentToolUseID").map(str::to_owned);
        link_at(
            out,
            LinkKind::Spawn,
            parent,
            child.clone(),
            None,
            call,
            "agent_progress",
        );
        if let Some(embedded) = data.get("message").filter(|m| m.is_object()) {
            let agent = ClaudeCode {
                file: File::Subagent {
                    stem: child.native().to_string(),
                },
            };
            let embedded = embedded_record(embedded, data, v.get("sessionId"));
            let role = match embedded.text("type") {
                Some("assistant") => Role::Assistant,
                Some("user") => Role::User,
                _ => {
                    return self.event(parser_state, decoded, "agent_progress", out);
                }
            };
            // An embedded message is named and joined like one in the
            // agent's own file; nothing carries over.
            let mut embedded_state = ParserState::default();
            let embedded_session = agent.record_session(&embedded_state, &embedded);
            let embedded_record = Decoded {
                record,
                value: &embedded,
                session: &embedded_session,
            };
            let outcome = agent.message(&mut embedded_state, embedded_record, role, out, records);
            if !matches!(outcome, RecordOutcome::Used) {
                return outcome;
            }
        }
        self.event(parser_state, decoded, "agent_progress", out)
    }
}

/// The agent message a progress record carries, as a record of the agent's
/// own file. Some progress records wrap an API message; others hold the API
/// message itself with its identity beside it. The agent's own file states
/// the parent's `session` in each record, which names the files of long
/// outputs; the copy leaves it to the progress record.
fn embedded_record(embedded: &Json, data: &Json, session: Option<&Json>) -> Json {
    let mut embedded = embedded.clone();
    if let Some(object) = embedded.as_object_mut() {
        if !object.contains_key("message") {
            let api = Json::Object(object.clone());
            object.clear();
            object.insert("message".into(), api);
        }
        for key in ["uuid", "timestamp", "parentUuid"] {
            if !object.contains_key(key)
                && let Some(value) = data.get(key)
            {
                object.insert(key.into(), value.clone());
            }
        }
        if !object.contains_key("sessionId")
            && let Some(session) = session
        {
            object.insert("sessionId".into(), session.clone());
        }
        if !object.contains_key("type")
            && let Some(role) = object.get("message").and_then(|m| m.get("role")).cloned()
        {
            object.insert("type".into(), role);
        }
    }
    embedded
}

/// Whether an attachment record carries text rendered for the model, which
/// makes it a message.
fn renders_context(v: &Json) -> bool {
    v.get("rendered")
        .and_then(Json::as_array)
        .is_some_and(|parts| {
            parts
                .iter()
                .any(|p| p.str("content").is_some_and(|t| !t.is_empty()))
        })
}

/// The message an attachment record holds.
struct AttachedMessage {
    role: Role,
    prompt_kind: Option<PromptKind>,
    blocks: Vec<Block>,
    attrs: serde_json::Map<String, Json>,
}

/// The prompt a person or another agent sent while a turn was running, which
/// Claude Code attaches to the turn, and its kind by the writer the record
/// names; `None` for the kind where it names none. The harness's own notices
/// arrive the same way and are not prompts. What the harness wrapped the
/// prompt in for the model stays in the record's event.
fn queued_prompt(v: &Json) -> Option<(&Json, Option<PromptKind>)> {
    let attachment = v
        .get("attachment")
        .filter(|a| a.str("type") == Some("queued_command"))?;
    let prompt = attachment.get("prompt").filter(|prompt| match prompt {
        Json::String(text) => !text.is_empty(),
        Json::Array(parts) => !parts.is_empty(),
        _ => false,
    })?;
    let kind = blocks::prompt_kind(attachment, prompt);
    let written = matches!(kind, PromptKind::Prose | PromptKind::Command);
    match attachment.get("origin").and_then(|o| o.str("kind")) {
        Some("human" | "peer" | "coordinator") => Some((prompt, Some(kind))),
        Some(_) => None,
        None if attachment.str("commandMode") != Some("prompt") => None,
        None if written => Some((prompt, None)),
        None if kind == PromptKind::Model => Some((prompt, Some(kind))),
        None => None,
    }
}

/// The alias row of a record that is not a message: a child naming it as its
/// parent belongs under the nearest message above it; a compaction boundary
/// points there through `logicalParentUuid`.
pub(crate) fn alias_row(record: Record<'_>, v: &Json, out: &mut Output) {
    let Some(name) = v.text("uuid").and_then(message_id) else {
        return;
    };
    let (offset, end) = record.range();
    out.aliases.push(polylogue_model::Alias {
        offset,
        end,
        name,
        target: v
            .text("logicalParentUuid")
            .or_else(|| v.text("parentUuid"))
            .and_then(message_id),
    });
}

#[cfg(test)]
mod tests;
