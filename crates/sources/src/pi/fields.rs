use crate::fields::{ExpectedType as T, Fields, KnownKinds, Rule};

pub(super) static MESSAGE: Fields = Fields::new(
    "pi_message",
    &[
        ("type", Rule::Read(T::String)),
        ("id", Rule::Read(T::String)),
        ("parentId", Rule::Kept("native tree parent, including null")),
        ("timestamp", Rule::Read(T::String)),
        ("message", Rule::Read(T::Object)),
        ("message.role", Rule::Read(T::String)),
        ("message.timestamp", Rule::Kept("native message time")),
        ("message.content", Rule::Read(T::StringOrArray)),
        ("message.content[].type", Rule::Read(T::String)),
        ("message.content[].text", Rule::Read(T::String)),
        ("message.content[].thinking", Rule::Read(T::String)),
        ("message.content[].thinkingSignature", Rule::Read(T::String)),
        ("message.content[].redacted", Rule::Read(T::Boolean)),
        ("message.content[].mimeType", Rule::Read(T::String)),
        ("message.content[].data", Rule::Read(T::String)),
        ("message.content[].id", Rule::Read(T::String)),
        ("message.content[].name", Rule::Read(T::String)),
        (
            "message.content[].arguments",
            Rule::ReadWhole("tool call input"),
        ),
        ("message.api", Rule::Kept("provider API")),
        ("message.provider", Rule::Kept("model provider")),
        ("message.model", Rule::Read(T::String)),
        (
            "message.responseModel",
            Rule::Kept("provider response model"),
        ),
        ("message.responseId", Rule::Kept("provider response ID")),
        ("message.stopReason", Rule::Read(T::String)),
        ("message.rawStopReason", Rule::Kept("provider stop reason")),
        ("message.endTurn", Rule::Kept("provider turn status")),
        ("message.errorMessage", Rule::Kept("provider error")),
        ("message.diagnostics", Rule::Kept("provider diagnostics")),
        ("message.deferred", Rule::Kept("deferred provider handle")),
        ("message.thinkingLevel", Rule::Kept("Pi thinking level")),
        ("message.providerThinkingLevel", Rule::Read(T::String)),
        ("message.durationMs", Rule::Read(T::Number)),
        (
            "message.usage",
            Rule::Kept("native usage and cost breakdown"),
        ),
        (
            "message.sections",
            Rule::Kept("system prompt section revisions"),
        ),
        ("message.toolsAdded", Rule::Kept("tool declarations added")),
        (
            "message.toolsRemoved",
            Rule::Kept("tool declarations removed"),
        ),
        ("message.customType", Rule::Kept("extension identifier")),
        ("message.display", Rule::Kept("extension display setting")),
        ("message.details", Rule::Kept("tool or extension metadata")),
        ("message.toolCallId", Rule::Read(T::String)),
        (
            "message.toolName",
            Rule::Kept("tool result's recorded name"),
        ),
        ("message.isError", Rule::Read(T::Boolean)),
        (
            "message.nestedCalls",
            Rule::Kept("calls attributed to the tool execution"),
        ),
        ("message.command", Rule::Kept("interactive shell command")),
        ("message.output", Rule::Read(T::String)),
        (
            "message.exitCode",
            Rule::Kept("interactive shell exit code"),
        ),
        (
            "message.cancelled",
            Rule::Kept("interactive shell cancellation"),
        ),
        (
            "message.truncated",
            Rule::Kept("interactive shell output truncation"),
        ),
        (
            "message.fullOutputPath",
            Rule::Kept("native path to full shell output"),
        ),
        (
            "message.excludeFromContext",
            Rule::Kept("shell context exclusion"),
        ),
        ("message.summary", Rule::Read(T::String)),
        ("message.fromId", Rule::Kept("summarized branch")),
        (
            "message.tokensBefore",
            Rule::Kept("native pre-compaction tokens"),
        ),
    ],
)
.shape(
    &[],
    &[KnownKinds {
        path: "message.content[].type",
        values: &["text", "thinking", "toolCall", "image"],
    }],
);

pub(super) static CUSTOM_MESSAGE: Fields = Fields::new(
    "pi_custom_message",
    &[
        ("type", Rule::Read(T::String)),
        ("id", Rule::Read(T::String)),
        ("parentId", Rule::Kept("native tree parent, including null")),
        ("timestamp", Rule::Read(T::String)),
        ("customType", Rule::Kept("extension identifier")),
        ("display", Rule::Kept("extension display setting")),
        ("details", Rule::Kept("extension provenance")),
        ("content", Rule::Read(T::StringOrArray)),
        ("content[].type", Rule::Read(T::String)),
        ("content[].text", Rule::Read(T::String)),
        ("content[].mimeType", Rule::Read(T::String)),
        ("content[].data", Rule::Read(T::String)),
    ],
)
.shape(
    &[],
    &[KnownKinds {
        path: "content[].type",
        values: &["text", "image"],
    }],
);

pub(super) static COMPACTION: Fields = Fields::new(
    "pi_compaction",
    &[
        ("type", Rule::Read(T::String)),
        ("id", Rule::Read(T::String)),
        ("parentId", Rule::Kept("native tree parent, including null")),
        ("timestamp", Rule::Read(T::String)),
        ("summary", Rule::Read(T::String)),
        (
            "firstKeptEntryId",
            Rule::Kept("native retained range start"),
        ),
        ("tokensBefore", Rule::Read(T::Number)),
        (
            "systemMessage",
            Rule::Kept("system prompt and tool checkpoint"),
        ),
        ("details", Rule::Kept("compaction metadata")),
        ("usage", Rule::Kept("summary model usage")),
        ("fromHook", Rule::Kept("extension-generated summary marker")),
    ],
);

pub(super) static BRANCH_SUMMARY: Fields = Fields::new(
    "pi_branch_summary",
    &[
        ("type", Rule::Read(T::String)),
        ("id", Rule::Read(T::String)),
        ("parentId", Rule::Kept("native tree parent, including null")),
        ("timestamp", Rule::Read(T::String)),
        ("summary", Rule::Read(T::String)),
        ("fromId", Rule::Kept("summarized branch")),
        ("details", Rule::Kept("branch summary metadata")),
        ("usage", Rule::Kept("summary model usage")),
        ("fromHook", Rule::Kept("extension-generated summary marker")),
    ],
);
