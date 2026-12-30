use crate::{BlobHash, Json};
use serde::{Deserialize, Serialize};

/// One part of a message's content, in the order the source wrote it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Block {
    Text {
        text: String,
    },
    Thinking {
        /// The reasoning as the model wrote it; absent when the provider
        /// withheld it, sent it encrypted or redacted it.
        text: Option<String>,
        /// A summary of the reasoning written for display (Claude's summaries
        /// of hidden thinking, OpenAI's reasoning summaries), kept apart from
        /// the reasoning itself. It can stand beside the text or alone.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        summary: Option<String>,
        /// Present when the provider sent the reasoning encrypted or
        /// redacted; the text is then absent.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        redacted: bool,
    },
    ToolCall {
        call_id: Option<String>,
        tool: Option<String>,
        /// What the call does, decided by the origin's parser from its own
        /// tool names.
        #[serde(default)]
        action: ToolAction,
        input: Json,
        /// Text written by a file-changing call, extracted from its origin's tool schema.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        written_text: Option<String>,
        /// The shell command, when the call runs one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        command: Option<String>,
        /// The file the call reads or edits, when it names one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        path: Option<String>,
        /// A command a script call ran, recorded without a call of its own:
        /// the script's call is then not counted beside its commands.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        run_by_script: bool,
    },
    /// A tool's result. It lives in the message that carried it and points
    /// at its call by `call_id`; the call may be in an earlier message.
    ToolResult {
        /// Elapsed time explicitly reported by the harness, distinct from timestamp differences.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reported_duration_ms: Option<u64>,
        call_id: Option<String>,
        outcome: ToolOutcome,
        output: Option<String>,
        /// Structured result data the source attached beside the text.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        data: Option<Json>,
        /// Images or files the tool returned (screenshots, rendered pages).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        attachments: Vec<Attachment>,
        /// The file the tool keeps the whole output in, when the output is
        /// too long for the transcript.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output_file: Option<Box<OutputFile>>,
    },
    Image(Attachment),
    File(Attachment),
    /// A message body the harness encrypted: present in the source, and
    /// readable only by the provider.
    Encrypted {
        ciphertext: String,
    },
    /// A block kind this origin's parser does not read yet. Kept whole.
    Other {
        type_name: String,
        data: Json,
    },
}

/// The [`Block::Other`] that stands for text the source says it left out: its
/// data gives the length as `characters`, null when the source does not say.
pub const OMITTED_TEXT: &str = "omitted_text";

/// The [`Block::Other`] that stands for one thing, not a text, that the
/// source says is there and did not supply ([`Block::omitted`]).
const OMITTED_ITEM: &str = "omitted_item";

stored_names! {
    /// A block's alternate without its contents: what the index stores as the
    /// block's kind.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum BlockKind {
        Text => "text",
        Thinking => "thinking",
        ToolCall => "tool_call",
        ToolResult => "tool_result",
        Image => "image",
        File => "file",
        Other => "other",
    }
}

stored_names! {
    /// What a tool call does. Each origin's parser maps its own tool names to
    /// one of these; everything after the parser reads only the action.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub enum ToolAction {
        /// Runs a shell command; `command` holds it.
        Shell => "shell",
        /// Runs code in a sandbox (a Python cell, a code-mode script).
        Code => "code",
        FileRead => "file_read",
        FileWrite => "file_write",
        FileEdit => "file_edit",
        /// Searches files, symbols or tools.
        Search => "search",
        Web => "web",
        /// Starts another agent.
        Subagent => "subagent",
        /// A tool an MCP server provides.
        Mcp => "mcp",
        #[default]
        Other => "other",
    }
}

impl ToolAction {
    /// Whether a call of this action edits files or runs a command: the calls
    /// the changes reading shows.
    pub fn changes_files_or_runs_commands(self) -> bool {
        matches!(self, Self::FileEdit | Self::FileWrite | Self::Shell)
    }
}

impl Block {
    /// Attachments carried directly or returned by a tool, in source order.
    pub fn attachments(&self) -> &[Attachment] {
        match self {
            Self::Image(attachment) | Self::File(attachment) => std::slice::from_ref(attachment),
            Self::ToolResult { attachments, .. } => attachments,
            _ => &[],
        }
    }

    /// The attachments of [`Block::attachments`], for in-place updates.
    pub fn attachments_mut(&mut self) -> &mut [Attachment] {
        match self {
            Self::Image(attachment) | Self::File(attachment) => std::slice::from_mut(attachment),
            Self::ToolResult { attachments, .. } => attachments,
            _ => &mut [],
        }
    }

    pub fn kind(&self) -> BlockKind {
        match self {
            Block::Text { .. } => BlockKind::Text,
            Block::Thinking { .. } => BlockKind::Thinking,
            Block::ToolCall { .. } => BlockKind::ToolCall,
            Block::ToolResult { .. } => BlockKind::ToolResult,
            Block::Image(_) => BlockKind::Image,
            Block::File(_) => BlockKind::File,
            Block::Encrypted { .. } | Block::Other { .. } => BlockKind::Other,
        }
    }

    /// Stands for one thing the source says is there and did not supply:
    /// `what` it is, in the singular, and `why` it is not here.
    pub fn omitted(what: &str, why: &str) -> Self {
        Self::Other {
            type_name: OMITTED_ITEM.into(),
            data: serde_json::json!({ "what": what, "why": why }),
        }
    }

    /// What [`Block::omitted`] stands for, and why it is not here.
    pub fn omission(&self) -> Option<(&str, &str)> {
        match self {
            Self::Other { type_name, data } if type_name == OMITTED_ITEM => {
                Some((data["what"].as_str()?, data["why"].as_str()?))
            }
            _ => None,
        }
    }

    /// Prose a person or model wrote, for search and display.
    pub fn text(&self) -> Option<&str> {
        match self {
            Block::Text { text } => Some(text),
            Block::Thinking { text, summary, .. } => text.as_deref().or(summary.as_deref()),
            _ => None,
        }
    }
}

/// A file holding a tool's whole output, beside the session that ran it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OutputFile {
    /// The session whose outputs the tool keeps the file among.
    pub session: crate::SessionId,
    pub name: String,
}

/// How a tool call ended. Kinds never collapse into one success figure.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ToolOutcome {
    Ok,
    /// The process explicitly reported exit status zero. Generic success has no code.
    ExitZero,
    Error {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<ErrorReason>,
    },
    /// The call was made and no result ever arrived.
    NoResult,
    /// A result exists but its status cannot be read.
    Unknown {
        reason: UnknownReason,
    },
}

stored_names! {
    /// A tool call's outcome as stored and queried: `pending` is a call with
    /// no result while the harness reports it running, decided when read.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum CallOutcome {
        Ok => "ok",
        Error => "error",
        Pending => "pending",
        Unknown => "unknown",
    }
}

impl ToolOutcome {
    /// The stored outcome; never `pending`, which only a read decides.
    pub fn stored(&self) -> CallOutcome {
        match self {
            ToolOutcome::Ok | ToolOutcome::ExitZero => CallOutcome::Ok,
            ToolOutcome::Error { .. } => CallOutcome::Error,
            ToolOutcome::NoResult | ToolOutcome::Unknown { .. } => CallOutcome::Unknown,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", content = "detail", rename_all = "snake_case")]
pub enum ErrorReason {
    /// Refused by a permission rule, mode or the user; the source's own label.
    Denied(String),
    Interrupted,
    TimedOut,
    ExitCode(i64),
}

crate::stored_names! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum UnknownReason {
        StatusFieldUnreadable => "status_field_unreadable",
        /// Started in the background; completion has not been seen yet.
        RunningInBackground => "running_in_background",
        /// The agent was waiting for it when its record was made.
        StillRunning => "still_running",
    }
}

impl UnknownReason {
    /// Why the outcome is unknown, in words for readers.
    pub fn describe(self) -> &'static str {
        match self {
            Self::StatusFieldUnreadable => "status field unreadable",
            Self::RunningInBackground => "running in the background",
            Self::StillRunning => "still running when it was recorded",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Attachment {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media_type: Option<String>,
    /// The length of the stored body; until that is stored, as stated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
    /// The size the source states, where a record shows another in `size` or
    /// the named body is not stored; null where the source states none.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub stated_size: Option<Option<u64>>,
    /// The bytes, when they were inline or found on disk and stored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blob: Option<BlobHash>,
    /// The reason a byte claim recorded by the source could not be read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<AttachmentFailure>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// The source's own ID for the file (ChatGPT `file-…`), by which an
    /// export's separately stored bytes are found.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_id: Option<String>,
    pub direction: AttachmentDirection,
}

/// A field that is there, also when it is null.
fn present<'de, D: serde::Deserializer<'de>>(value: D) -> Result<Option<Option<u64>>, D::Error> {
    Option::deserialize(value).map(Some)
}

impl Attachment {
    /// The attachment as its source states it, without what a record adds.
    pub fn stated(&self) -> Self {
        let mut stated = self.clone();
        if let Some(size) = stated.stated_size.take() {
            stated.size = size;
        }
        stated
    }

    /// The block a file makes by its media type: an image when the type
    /// says so, else a file.
    pub fn into_block(self) -> Block {
        if self
            .media_type
            .as_deref()
            .is_some_and(|kind| kind.starts_with("image/"))
        {
            Block::Image(self)
        } else {
            Block::File(self)
        }
    }
}

crate::stored_names! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum AttachmentFailure {
        InvalidBase64 => "invalid_base64",
        InvalidBlobHash => "invalid_blob_hash",
    }
}

impl AttachmentFailure {
    pub fn describe(self) -> &'static str {
        match self {
            Self::InvalidBase64 => "invalid inline base64",
            Self::InvalidBlobHash => "invalid stored blob hash",
        }
    }
}

crate::stored_names! {
    /// Whether the attachment went to the model or came from it.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub enum AttachmentDirection {
        /// The source records the media without establishing model delivery or authorship.
        Unknown => "unknown",
        #[default]
        Input => "input",
        Output => "output",
    }
}

#[cfg(test)]
mod tests;
