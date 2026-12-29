//! Chat actions and import jobs the browser extension runs, and what the
//! extension asks the archive about the conversations it sees.
use crate::browser::actions::ActionSummary;
use crate::browser::import_job::JobSummary;
use polylogue_model::chat::{ChatBinding, ChatClaim as Claim, ChatUpdate};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The extension instance `by` takes the oldest queued chat action, while
/// chat actions are on.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChatClaim {
    /// The extension instance taking the action
    pub by: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChatReport {
    /// The chat action
    pub id: String,
    pub claim: Claim,
    pub update: ChatUpdate,
}

/// The operator's answer to a held turn from the extension's popup: the
/// same answer as `answer allow|deny` on its web-chat session.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HeldTurnAnswer {
    /// The chat action
    pub id: String,
    /// allow or deny
    pub value: String,
    /// A reason given with the answer
    pub reason: Option<String>,
}

/// A chat action attachment's bytes, base64.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChatAttachment {
    /// The chat action
    pub id: String,
    /// The attachment's `id` in the action: its position, from 0
    pub attachment: String,
    pub claim: Claim,
}

/// The extension asks for the running reader's authenticated address.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReaderUrl {
    /// The session whose page to open; without one, the reader's first page
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<polylogue_model::SessionId>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReaderAddress {
    pub url: String,
}

/// The extension instance `by` takes the import job it holds or the
/// oldest waiting one.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportJobClaim {
    /// The extension instance taking the job
    pub by: String,
    /// Build of the extension checking for work, when packaged.
    #[serde(default)]
    pub revision: Option<String>,
    /// Version in this browser profile's installed extension manifest.
    #[serde(default)]
    pub installed_version: Option<String>,
    /// Version on the last capture the host acknowledged for this profile.
    #[serde(default)]
    pub capture_version: Option<String>,
    /// Entries in the popup's recent problems list. No page text.
    #[serde(default)]
    pub problems: Vec<super::status::ExtensionProblem>,
    /// Providers whose request budget or cooldown prevents a request now.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deferred: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportJobReport {
    /// The job
    pub id: String,
    /// The extension instance holding the job's claim
    pub by: String,
    /// Its progress or outcome
    pub report: ImportReport,
}

/// Asks, without writing, whether `by` still holds the job under this claim.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportJobCheck {
    /// The job
    pub id: String,
    /// The extension instance holding the job's claim
    pub by: String,
    /// The generation its claim returned
    pub generation: String,
}

/// The claim is still held; a progress report renews it.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ImportJobHeld {
    /// Milliseconds until the claim lapses unless renewed.
    pub expires_in_ms: i64,
}

/// A report from the current claim. Traversal stays in the browser.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportReport {
    pub generation: String,
    pub kind: String,
    pub scope: Option<String>,
    pub counts: polylogue_model::user::ImportJobCounts,
    pub detail: Option<String>,
}

/// Asks what the archive holds of some of a web chat's conversations (the
/// session, its message count and when it was last captured).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Conversations {
    /// The web chat, by the extension's name for it
    pub provider: String,
    /// The provider's conversation IDs
    pub ids: Vec<String>,
}

/// A selection in a chat web page saved as the operator's note on that
/// message. The request ID is the note's idempotency key.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SelectionNote {
    /// The note's text
    pub body: String,
    /// The selected text it quotes
    pub quote: String,
    /// The web chat, by the extension's name for it
    pub provider: String,
    /// The provider's conversation ID
    pub conversation_id: String,
    /// The provider's message ID the selection is in
    pub message_id: String,
    /// The page the selection was made on
    pub page_url: String,
    /// When the selection was made
    pub selected_at: String,
}

/// Returned only with a fresh commit. Replayed observations carry no grant.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ChatGrant {
    Prepare { claim: Claim },
    Submit { claim: Claim, binding: ChatBinding },
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChatCurrent {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grant: Option<ChatGrant>,
    pub action: Option<Box<ActionSummary>>,
}

/// The current state.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum ChatAnswer {
    Current(ChatCurrent),
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ImportJobCurrent {
    pub job: Option<Box<JobSummary>>,
    /// Only returned to the extension taking this claim.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub claim: Option<polylogue_model::user::ImportClaim>,
    /// The request ID already had a receipt: this answer replays it and
    /// nothing new was done.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub repeat: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum ImportJobAnswer {
    Current(ImportJobCurrent),
}

/// `chat attachment`: an attached file's bytes.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChatAttachmentBytes {
    pub media_type: String,
    /// The bytes, standard base64.
    pub bytes: String,
}

/// `conversations`: what the archive holds of each asked conversation, in
/// the order asked.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConversationsAnswer {
    pub provider: String,
    pub conversations: Vec<ConversationState>,
}

/// One conversation as the archive holds it; a conversation it lacks has
/// no message count.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConversationState {
    /// The provider's conversation ID.
    pub id: String,
    /// The session it is stored as; none for an ID no session can name.
    pub session: Option<String>,
    pub messages: Option<u64>,
    /// Its latest capture said files were still downloading; none when no
    /// stored session can name the conversation.
    pub downloading: Option<bool>,
    /// Its latest capture reports missing attachment bytes, including refusals.
    pub files_missing: Option<bool>,
    /// The latest capture holds the page's rendered turns.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rendered_turns: Option<bool>,
    /// When the latest stored capture of it was taken (ms).
    pub last_captured_at: Option<i64>,
}

/// The hosted request visible at read time. An unreachable host and a
/// host without request details are both read-only in the browser.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct PendingRequest {
    pub asks_for_text: bool,
    pub session: String,
    pub id: Option<String>,
    pub request: Option<serde_json::Value>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct Pending {
    pub requests: Vec<PendingRequest>,
}
