//! Codex response-item fields: each read or excluded with a reason. Records
//! that become events keep all their fields in the event's data, so only
//! items that become messages are checked.

use crate::fields::ExpectedType as T;
use crate::fields::{Fields, Rule::*};

const PASSTHROUGH: (&str, crate::fields::Rule) = (
    "internal_chat_message_metadata_passthrough",
    Excluded("opaque metadata the harness hands back to the API"),
);

pub(crate) fn for_item(ty: &str) -> &'static Fields {
    match ty {
        "message" => &MESSAGE,
        "reasoning" => &REASONING,
        "function_call" | "custom_tool_call" | "local_shell_call" | "tool_search_call" => &CALL,
        "function_call_output" | "custom_tool_call_output" | "tool_search_output" => &OUTPUT,
        "web_search_call" => &WEB_SEARCH,
        "agent_message" => &AGENT_MESSAGE,
        _ => &TYPE_ONLY,
    }
}

static MESSAGE: Fields = Fields::new(
    "message",
    &[
        ("type", Read(T::String)),
        ("id", Read(T::String)),
        ("timestamp", Read(T::StringOrNumber)),
        ("role", Read(T::String)),
        ("content", Read(T::StringOrArray)),
        ("content[].type", Read(T::String)),
        ("content[].text", Read(T::String)),
        ("content[].image_url", Read(T::String)),
        ("content[].file_url", Read(T::String)),
        ("content[].filename", Read(T::String)),
        // A `local_image` part names an image file on the machine.
        ("content[].path", Read(T::String)),
        // A `code` part (2025 assistant items) is kept whole as a block.
        ("content[].code", Read(T::String)),
        ("content[].language", Read(T::String)),
        (
            "content[].detail",
            Excluded("image resolution hint sent to the API"),
        ),
        (
            "content[].annotations",
            Excluded("not read yet; stays in the stored bytes"),
        ),
        (
            "content[].logprobs",
            Excluded("not read yet; stays in the stored bytes"),
        ),
        ("phase", Read(T::String)),
        ("status", Excluded("always \"completed\" when written")),
        (
            "end_turn",
            Excluded("the turn's end is its task_complete record"),
        ),
        (
            "internal_chat_message_metadata_passthrough",
            Read(T::Object),
        ),
        // What each content part of a user message is: the person's own
        // text and images, or context the harness added.
        (
            "internal_chat_message_metadata_passthrough.content_item_kinds",
            Read(T::Array),
        ),
        (
            "internal_chat_message_metadata_passthrough.content_item_metadata",
            Excluded("per-part provenance the part kinds already state"),
        ),
        (
            "internal_chat_message_metadata_passthrough.turn_id",
            Read(T::String),
        ),
        (
            "internal_chat_message_metadata_passthrough.create_time",
            Excluded("opaque metadata the harness hands back to the API"),
        ),
    ],
)
.shape(
    &[],
    &[
        crate::fields::KnownKinds {
            path: "type",
            values: &["message"],
        },
        crate::fields::KnownKinds {
            path: "content[].type",
            values: &[
                "input_text",
                "output_text",
                "text",
                "Text",
                "input_image",
                "image",
                "input_file",
                "local_image",
                "code",
            ],
        },
    ],
);

static REASONING: Fields = Fields::new(
    "reasoning",
    &[
        ("type", Read(T::String)),
        ("id", Read(T::String)),
        ("timestamp", Read(T::StringOrNumber)),
        ("summary", Read(T::Array)),
        ("summary[].type", Read(T::String)),
        ("summary[].text", Read(T::String)),
        ("content", Read(T::StringOrArray)),
        ("content[].type", Read(T::String)),
        ("content[].text", Read(T::String)),
        ("encrypted_content", Read(T::String)),
        PASSTHROUGH,
    ],
)
.shape(
    &[],
    &[crate::fields::KnownKinds {
        path: "type",
        values: &["reasoning"],
    }],
);

static CALL: Fields = Fields::new(
    "call",
    &[
        ("type", Read(T::String)),
        ("id", Read(T::String)),
        ("timestamp", Read(T::StringOrNumber)),
        ("turn_id", Read(T::String)),
        ("call_id", Read(T::String)),
        ("name", Read(T::String)),
        ("namespace", Read(T::String)),
        ("arguments", Kept("complete call input in tool block")),
        ("input", Kept("complete custom input in tool block")),
        ("action", Kept("complete action in tool block")),
        (
            "execution",
            Excluded("client or server side; the tool name already says"),
        ),
        (
            "status",
            Excluded("the call's outcome is read from its output"),
        ),
        PASSTHROUGH,
    ],
)
.shape(
    &[],
    &[crate::fields::KnownKinds {
        path: "type",
        values: &[
            "function_call",
            "custom_tool_call",
            "local_shell_call",
            "tool_search_call",
        ],
    }],
);

static OUTPUT: Fields = Fields::new(
    "output",
    &[
        ("type", Read(T::String)),
        ("timestamp", Read(T::StringOrNumber)),
        ("id", Read(T::String)),
        ("turn_id", Read(T::String)),
        ("call_id", Read(T::String)),
        ("output", Kept("complete structured output in tool result")),
        ("tools", Kept("tool search output in structured result")),
        ("name", Read(T::String)),
        ("namespace", Excluded("repeats the call's namespace")),
        (
            "execution",
            Excluded("client or server side; the call says"),
        ),
        (
            "status",
            Excluded("the outcome is read from the output text"),
        ),
        PASSTHROUGH,
    ],
)
.shape(
    &[],
    &[crate::fields::KnownKinds {
        path: "type",
        values: &[
            "function_call_output",
            "custom_tool_call_output",
            "tool_search_output",
        ],
    }],
);

static WEB_SEARCH: Fields = Fields::new(
    "web_search",
    &[
        ("type", Read(T::String)),
        ("id", Read(T::String)),
        ("status", Read(T::String)),
        ("action", Kept("complete action in tool block")),
        PASSTHROUGH,
    ],
)
.shape(
    &[],
    &[crate::fields::KnownKinds {
        path: "type",
        values: &["web_search_call"],
    }],
);

static AGENT_MESSAGE: Fields = Fields::new(
    "agent_message",
    &[
        ("type", Read(T::String)),
        ("id", Read(T::String)),
        ("author", Read(T::String)),
        ("recipient", Read(T::String)),
        ("content", Read(T::StringOrArray)),
        ("content[].type", Read(T::String)),
        ("content[].text", Read(T::String)),
        ("content[].encrypted_content", Read(T::String)),
        PASSTHROUGH,
    ],
)
.shape(
    &[],
    &[crate::fields::KnownKinds {
        path: "type",
        values: &["agent_message"],
    }],
);

static TYPE_ONLY: Fields = Fields::new("unlisted_item", &[("type", Read(T::String))]).shape(
    &[],
    &[crate::fields::KnownKinds {
        path: "type",
        values: &[
            "message",
            "reasoning",
            "function_call",
            "custom_tool_call",
            "local_shell_call",
            "tool_search_call",
            "function_call_output",
            "custom_tool_call_output",
            "tool_search_output",
            "web_search_call",
            "agent_message",
        ],
    }],
);

pub(crate) static ITEM_COMPLETED: Fields = Fields::new(
    "item_completed",
    &[
        ("type", Read(T::String)),
        ("thread_id", Read(T::String)),
        ("item.client_id", Read(T::String)),
        ("item.content", Read(T::Array)),
        ("item.content[].type", Read(T::String)),
        ("item.content[].text", Read(T::String)),
        ("turn_id", Read(T::String)),
        // The item's recorded start and end: its duration when the item
        // states none.
        ("started_at_ms", Read(T::Number)),
        ("completed_at_ms", Read(T::Number)),
        ("item.type", Read(T::String)),
        ("item.id", Read(T::String)),
        ("item.kind", Read(T::String)),
        ("item.agent_thread_id", Read(T::String)),
        ("item.status", Read(T::String)),
        ("item.exit_code", Read(T::Number)),
        ("item.duration", Read(T::NumberOrObject)),
        ("item.duration.secs", Read(T::Number)),
        ("item.duration.nanos", Read(T::Number)),
        ("item.durationMs", Read(T::Number)),
        ("item.command", Read(T::StringOrArray)),
        ("item.command[]", Read(T::String)),
        ("item.cwd", Read(T::String)),
        ("item.parsed_cmd", Kept("complete recovered command input")),
        ("item.aggregated_output", Read(T::String)),
        ("item.formatted_output", Read(T::String)),
        ("item.stdout", Read(T::String)),
        ("item.changes", Kept("complete recovered edit input")),
        ("item.path", Read(T::String)),
        ("item.server", Read(T::String)),
        ("item.tool", Read(T::String)),
        ("item.arguments", Kept("complete recovered MCP input")),
        ("item.input", Kept("complete recovered MCP input")),
        (
            "item.result",
            Kept("complete structured recovered tool result"),
        ),
        ("item.error", Kept("complete recovered tool error")),
        (
            "item.output",
            Excluded("repeats the response item's output"),
        ),
        (
            "item.name",
            Excluded("repeats the response item's tool name"),
        ),
        (
            "item.namespace",
            Excluded("repeats the response item's namespace"),
        ),
        ("item.query", Read(T::String)),
        ("item.action", Kept("complete recovered web input")),
    ],
)
.shape(
    &["item.changes"],
    &[crate::fields::KnownKinds {
        path: "item.type",
        values: &[
            "AgentMessage",
            "UserMessage",
            "Reasoning",
            "ContextCompaction",
            "CommandExecution",
            "FileChange",
            "McpToolCall",
            "WebSearch",
            "ImageView",
            "SubAgentActivity",
            "FunctionCallOutput",
        ],
    }],
);

/// The outer record around an item: its time, kind, place and the item.
/// Anything else beside them is reported unread. `client_authored` among
/// them says nothing established about who wrote the item.
pub(crate) static ENVELOPE: Fields = Fields::new(
    "envelope",
    &[
        ("type", Read(T::String)),
        ("timestamp", Read(T::StringOrNumber)),
        ("ordinal", Read(T::Number)),
        ("payload", Read(T::Object)),
    ],
);

pub(crate) static USER_MESSAGE: Fields = Fields::new(
    "user_message",
    &[
        ("type", Read(T::String)),
        ("client_id", Read(T::String)),
        ("message", Read(T::String)),
        ("images", Read(T::Array)),
        ("images[]", Read(T::String)),
        ("local_images", Read(T::Array)),
        ("local_images[]", Read(T::StringOrObject)),
        ("local_images[].path", Read(T::String)),
    ],
);

/// The compaction boundary keeps the replacement history as Codex wrote it, beside normalized message identities.
pub(crate) static COMPACTED: Fields = Fields::new(
    "compacted",
    &[
        ("message", Read(T::String)),
        (
            "replacement_history",
            Kept("replacement history kept in the compaction boundary"),
        ),
    ],
);
