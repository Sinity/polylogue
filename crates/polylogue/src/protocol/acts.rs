//! Acts on live sessions: the arguments of the commands that start a
//! session or answer a session's hooks, and the replies of every act.
//! Each act is recorded as a delivery; a reply names it and says through
//! which channel it went and what came of it.
use crate::protocol::browser::ChatAnswer;
use polylogue_model::SessionId;
pub use polylogue_model::live::channel::Channel;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Start a session Polylogue hosts, in `cwd`, with `text` as its first
/// turn: on `harness`, or as an instance of `role`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Start {
    /// The first turn
    #[schemars(extend("argument_form" = "words"))]
    pub text: String,
    /// The harness or web chat to start
    #[serde(rename = "in")]
    pub harness: Option<String>,
    /// Start an instance of this role
    pub role: Option<String>,
    /// The working directory (default: the caller's directory)
    pub cwd: Option<PathBuf>,
    /// Attach these files to the first turn
    #[serde(default)]
    pub attach: Vec<PathBuf>,
    /// The model to run
    pub model: Option<String>,
    /// The model's effort setting
    pub effort: Option<String>,
    /// The provider's project
    pub project: Option<String>,
    /// Send the new web chat's first turn
    #[serde(default)]
    pub submit: bool,
}

/// A hook takes the messages and notices pending for its session.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Claim {
    pub session: SessionId,
    /// The addressed Claude Code transcript, before any hook output.
    pub transcript: Option<PathBuf>,
    /// Earlier claims of this session whose answer their hook never handed
    /// over, by request ID: it came after the hook's deadline, or the hook
    /// was stopped. What they took is given again.
    #[serde(default)]
    pub unanswered: Vec<String>,
    /// A later hook can request a visibility barrier without taking mail.
    #[serde(default)]
    pub observe_only: bool,
}

/// The synchronous permission hook asks for a decision given ahead.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Permission {
    pub session: SessionId,
    pub tool: String,
    pub input: serde_json::Value,
}

polylogue_model::stored_names! {
    /// What came of an act by the time it answered.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum ActOutcome {
        Delivered => "delivered",
        /// Seen in the recipient's own conversation: its transcript shows
        /// the turn the harness made of the message.
        InConversation => "in_conversation",
        /// Recorded and held for its channel; its outcome is recorded later.
        Prepared => "prepared",
        /// A resumed run started with it.
        Started => "started",
        /// Queued behind the session's running resume.
        Queued => "queued",
        NotSent => "not_sent",
        /// Submission may have happened, but its outcome could not be confirmed.
        Unknown => "unknown",
        Cancelled => "cancelled",
    }
}

polylogue_model::stored_names! {
    /// Which act on a session a report is of.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Act {
        Message => "message",
        Answer => "answer",
        Interrupt => "interrupt",
        /// The first turn of a session Polylogue starts and hosts.
        Start => "start",
    }
}

/// What came of one act on one session, read from the act's delivery. The
/// first reply and every repeat of the request report it alike.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ActReport {
    pub act: Act,
    pub session: SessionId,
    pub delivery: String,
    /// Absent when no channel took it, and for an act recorded before
    /// channels were typed whose record did not say
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel: Option<Channel>,
    pub outcome: ActOutcome,
    /// Why it was not sent
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<NotSentReason>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancellation: Option<AnswerCancellation>,
    /// What the outcome means here: when a prepared message reaches its
    /// session, what left it unconfirmed, or that this repeats an act
    /// accepted earlier
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// The request answered, `request:SESSION#AT`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request: Option<String>,
    /// The role a started session is an instance of
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    /// The session whose work a started session continues
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub briefed_from: Option<SessionId>,
    /// The message it continues from
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<String>,
    /// The interrupt of the session it continues, with `--stop-source`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_source: Option<Box<command_surface::Answer<ActReport>>>,
    pub undo: String,
}

pub use polylogue_model::delivery::NotSentReason;

/// A message: its annotation (none when it started a role's instance) and
/// each session it went to.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SendReply {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    pub deliveries: Vec<ActReport>,
}

/// What one recipient of `send` got: a session's message, or a web chat's
/// turn held as a chat action.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum SendTarget {
    Session(SendReply),
    WebChat(ChatAnswer),
}

/// Whom `send` reached, and the sessions it skipped with the line that sends to each alone.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SendReport {
    pub reached: Vec<SendTarget>,
    pub skipped: Vec<SkippedSession>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SkippedSession {
    pub session: String,
    pub reason: SkipReason,
    pub line: String,
}

/// Why a session in a multi-recipient send was skipped.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SkipReason {
    SessionMissing,
    SessionNotRunning {
        state: polylogue_model::live::LiveState,
    },
}

/// Why a hosted permission request was cancelled.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AnswerCancellation {
    /// The permission option kinds the harness offered.
    pub options: Vec<String>,
}

/// What `start`, `answer`, `interrupt` and `resume --in` did to a session,
/// or the web chat's turn held as a chat action.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ActReply {
    Session(Box<ActReport>),
    WebChat(ChatAnswer),
}

/// The messages and notices a hook takes for its session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ClaimedDeliveries {
    pub deliveries: Vec<ClaimedDelivery>,
    /// The `unanswered` claims the daemon had recorded. The others took
    /// nothing so far.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub settled: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ClaimedDelivery {
    pub id: String,
    pub text: String,
}

/// A decision given ahead for a session's pending tool request; none when
/// no standing answer applies, and the harness shows its own prompt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PermissionDecision {
    /// `approve` or `deny`
    pub decision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delivery: Option<String>,
}
