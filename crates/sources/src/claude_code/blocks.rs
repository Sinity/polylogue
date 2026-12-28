//! Message content: blocks, tool-result outcomes and what kind of user
//! message a record is.

use crate::parse::ExtractedBlob;
use polylogue_model::JsonExt;
use polylogue_model::{
    Attachment, AttachmentDirection, Block, ErrorReason, Json, PromptKind, ToolAction, ToolOutcome,
    UnknownReason,
};

/// A successful Bash command and its plain stdout. Other harnesses
/// can add timing and token counts that change the output's line numbers.
pub fn bash_stdout<'a>(call: &'a Block, result: &'a Block) -> Option<(&'a str, &'a str)> {
    let Block::ToolCall {
        tool: Some(tool),
        command: Some(command),
        run_by_script: false,
        ..
    } = call
    else {
        return None;
    };
    let Block::ToolResult {
        outcome: ToolOutcome::Ok | ToolOutcome::ExitZero,
        output: Some(text),
        data,
        attachments,
        ..
    } = result
    else {
        return None;
    };
    if tool != "Bash" || !attachments.is_empty() {
        return None;
    }
    let stdout = match data {
        None => text.as_str(),
        Some(value) => ["/content/stdout", "/toolUseResult/stdout", "/stdout"]
            .into_iter()
            .find_map(|key| value.pointer(key).and_then(Json::as_str))?,
    };
    if stdout.contains("<persisted-output>") || stdout.contains("<output-truncated>") {
        return None;
    }
    Some((command, stdout))
}

/// The blocks of `message.content`, which is a string or an array of
/// blocks. A content of another shape, and an array member that is not a
/// block object, is kept whole as a block of its own, never dropped.
pub fn blocks(record: &Json, content: &Json, blobs: &mut Vec<ExtractedBlob>) -> Vec<Block> {
    match content {
        Json::Null => Vec::new(),
        Json::String(text) => vec![Block::Text { text: text.clone() }],
        Json::Array(items) => {
            let results = items.iter().filter(|i| is_result(ty(i))).count();
            items
                .iter()
                .map(|item| match item {
                    Json::Object(_) => block(record, item, results == 1, blobs),
                    Json::String(text) => Block::Text { text: text.clone() },
                    other => Block::Other {
                        type_name: "content".into(),
                        data: other.clone(),
                    },
                })
                .collect()
        }
        Json::Object(_) => vec![block(record, content, true, blobs)],
        other => vec![Block::Other {
            type_name: "content".into(),
            data: other.clone(),
        }],
    }
}

fn ty(item: &Json) -> &str {
    item.str("type").unwrap_or("")
}

fn is_result(kind: &str) -> bool {
    matches!(
        kind,
        "tool_result"
            | "web_search_tool_result"
            | "web_fetch_tool_result"
            | "code_execution_tool_result"
            | "bash_code_execution_tool_result"
            | "text_editor_code_execution_tool_result"
            | "tool_search_tool_result"
    )
}

/// File content carried by a declared file-changing tool, without interpreting other arguments.
fn written_text(tool: &str, input: &Json) -> Option<String> {
    match tool {
        "Write" => input.str("content").map(str::to_owned),
        "Edit" => input.str("new_string").map(str::to_owned),
        "NotebookEdit" => input.str("new_source").map(str::to_owned),
        "MultiEdit" => {
            let bodies: Vec<_> = input
                .get("edits")?
                .as_array()?
                .iter()
                .filter_map(|edit| edit.str("new_string"))
                .collect();
            (!bodies.is_empty()).then(|| bodies.join("\n\n"))
        }
        _ => None,
    }
}

/// What a Claude Code tool does, by its name. Server tools (`web_search`,
/// `code_execution`) run on the API side under their own names.
pub fn action(tool: &str) -> ToolAction {
    match tool {
        "Bash" | "BashOutput" | "KillShell" => ToolAction::Shell,
        "Read" | "NotebookRead" => ToolAction::FileRead,
        "Write" => ToolAction::FileWrite,
        "Edit" | "MultiEdit" | "NotebookEdit" => ToolAction::FileEdit,
        "Grep" | "Glob" | "LS" | "ToolSearch" => ToolAction::Search,
        "WebFetch" | "WebSearch" | "web_search" | "web_fetch" => ToolAction::Web,
        "code_execution" | "bash_code_execution" => ToolAction::Code,
        "Task" | "Agent" => ToolAction::Subagent,
        t if t.starts_with("mcp__") => ToolAction::Mcp,
        _ => ToolAction::Other,
    }
}

fn block(record: &Json, item: &Json, sole_result: bool, blobs: &mut Vec<ExtractedBlob>) -> Block {
    match ty(item) {
        // A text block whose text is not a string keeps its value.
        "text" if !matches!(item.get("text"), None | Some(Json::Null | Json::String(_))) => {
            Block::Other {
                type_name: "text".into(),
                data: item.clone(),
            }
        }
        "text" => Block::Text {
            text: item.str("text").map(str::to_owned).unwrap_or_default(),
        },
        "thinking" => Block::Thinking {
            summary: None,
            text: item.str("thinking").map(str::to_owned),
            signature: item.str("signature").map(str::to_owned),
            redacted: false,
        },
        "redacted_thinking" => Block::Thinking {
            summary: None,
            text: None,
            signature: item.str("data").map(str::to_owned),
            redacted: true,
        },
        "tool_use" | "server_tool_use" => {
            let input = item.get("input").cloned().unwrap_or(Json::Null);
            let tool = item.str("name").map(str::to_owned);
            Block::ToolCall {
                written_text: written_text(tool.as_deref().unwrap_or(""), &input),
                run_by_script: false,
                call_id: item.text("id").map(str::to_owned),
                action: action(tool.as_deref().unwrap_or("")),
                tool,
                command: input.str("command").map(str::to_owned),
                path: ["file_path", "notebook_path", "path"]
                    .iter()
                    .find_map(|k| input.str(k).map(str::to_owned)),
                input,
            }
        }
        kind if is_result(kind) => tool_result(record, item, sole_result, blobs),
        "image" => Block::Image(image(item, AttachmentDirection::Input, blobs)),
        "document" => Block::File(image(item, AttachmentDirection::Input, blobs)),
        other => Block::Other {
            type_name: other.to_owned(),
            data: item.clone(),
        },
    }
}

/// An image or document block. Inline base64 bytes become a blob.
fn image(
    item: &Json,
    direction: AttachmentDirection,
    blobs: &mut Vec<ExtractedBlob>,
) -> Attachment {
    let source = item.get("source").unwrap_or(&Json::Null);
    let mut attachment = Attachment {
        media_type: source.str("media_type").map(str::to_owned),
        url: source.str("url").map(str::to_owned),
        direction,
        ..Attachment::default()
    };
    if let Some(decoded) = crate::inline_bytes::decode_anthropic(source) {
        crate::inline_bytes::attach(&mut attachment, decoded, blobs);
    }
    attachment
}

fn tool_result(
    record: &Json,
    item: &Json,
    sole_result: bool,
    blobs: &mut Vec<ExtractedBlob>,
) -> Block {
    let meta = result_metadata(record, item, sole_result);
    let mut attachments = Vec::new();
    let output = match item.get("content") {
        Some(Json::String(s)) => Some(s.clone()),
        Some(Json::Array(parts)) => {
            for part in parts
                .iter()
                .filter(|p| matches!(ty(p), "image" | "document"))
            {
                attachments.push(image(part, AttachmentDirection::Output, blobs));
            }
            let texts: Vec<&str> = parts.iter().filter_map(|p| p.str("text")).collect();
            Some(texts.join("\n"))
        }
        Some(Json::Object(content)) => {
            let streams: Vec<&str> = ["stdout", "stderr"]
                .iter()
                .filter_map(|key| content.get(*key).and_then(Json::as_str))
                .filter(|text| !text.is_empty())
                .collect();
            (!streams.is_empty()).then(|| streams.join("\n"))
        }
        _ => None,
    };
    // A long output is replaced by a note naming its file; the record's
    // metadata names it too when the record holds one result.
    let output_file = meta
        .and_then(|meta| meta.str("persistedOutputPath"))
        .or_else(|| {
            let text = output.as_deref()?;
            if text.starts_with("<persisted-output>") {
                return crate::tool_output::path_after(text, "saved to: ");
            }
            // An MCP result over the limit: one sentence ends at the path.
            text.starts_with("Error: result (")
                .then(|| crate::tool_output::path_after(text, "Output has been saved to "))?
                .map(|path| path.strip_suffix('.').unwrap_or(path))
        })
        .and_then(|path| {
            let session = record.text("sessionId")?;
            crate::tool_output::named(
                path,
                &[session, "tool-results"],
                super::session_id(session)?,
            )
        })
        .map(Box::new);
    Block::ToolResult {
        reported_duration_ms: meta
            .and_then(|m| m.get("durationMs").or_else(|| m.get("duration_ms")))
            .and_then(Json::as_u64),
        call_id: item.text("tool_use_id").map(str::to_owned),
        outcome: outcome(record, item, meta, output.as_deref()),
        output,
        data: match item.get("content") {
            Some(content) if !content.is_string() => {
                Some(serde_json::json!({"toolUseResult":meta,"content":content}))
            }
            _ => meta.cloned(),
        },
        attachments,
        output_file,
    }
}

/// The agents a record's tool results started, each with the call whose
/// result metadata names it. An agent the record names but no single result
/// claims keeps no call.
pub(crate) fn started_agents(record: &Json, content: &Json) -> Vec<(String, Option<String>)> {
    let results: Vec<&Json> = match content {
        Json::Array(items) => items.iter().filter(|i| ty(i) == "tool_result").collect(),
        _ => Vec::new(),
    };
    let mut agents: Vec<(String, Option<String>)> = Vec::new();
    for item in &results {
        if let Some(agent) = result_metadata(record, item, results.len() == 1)
            .and_then(|meta| meta.str("agentId"))
            .filter(|agent| !agent.is_empty())
            && !agents.iter().any(|(known, _)| known == agent)
        {
            let call = item.text("tool_use_id").map(str::to_owned);
            agents.push((agent.to_owned(), call));
        }
    }
    if let Some(agent) = record
        .get("toolUseResult")
        .and_then(|r| r.str("agentId"))
        .filter(|agent| !agent.is_empty())
        && !agents.iter().any(|(known, _)| known == agent)
    {
        agents.push((agent.to_owned(), None));
    }
    agents
}

/// Multi-result records associate metadata by tool call ID. An
/// unkeyed result belongs to a block only when the record has one result.
fn result_metadata<'a>(record: &'a Json, item: &Json, sole: bool) -> Option<&'a Json> {
    let result = record.get("toolUseResult")?;
    let id = item.text("tool_use_id");
    let matches = |value: &&Json| {
        id.is_some_and(|id| {
            ["tool_use_id", "toolUseId", "call_id", "id"]
                .iter()
                .any(|key| value.str(key) == Some(id))
        })
    };
    if let Some(items) = result.as_array() {
        return items.iter().find(matches);
    }
    if let Some(id) = id {
        if let Some(value) = result.get(id).filter(|v| v.is_object()) {
            return Some(value);
        }
        for key in ["results", "toolResults"] {
            if let Some(value) = result.array(key).and_then(|list| list.iter().find(matches)) {
                return Some(value);
            }
        }
        if matches(&result) {
            return Some(result);
        }
    }
    // A sole result takes metadata that names no call. Metadata naming
    // another call, or keyed by call, is that call's, not this one's.
    let keyed = ["tool_use_id", "toolUseId", "call_id"]
        .iter()
        .any(|key| result.get(key).is_some())
        || ["results", "toolResults"]
            .iter()
            .any(|key| result.get(key).is_some_and(Json::is_array));
    sole.then_some(result)
        .filter(|value| value.is_object() && !keyed)
}

/// The result's outcome, from the most specific signal present: a denial,
/// an interruption, a timeout, a background launch, then `is_error`.
pub fn outcome(
    record: &Json,
    item: &Json,
    meta: Option<&Json>,
    output: Option<&str>,
) -> ToolOutcome {
    let denial = item
        .get("toolDenialKind")
        .or_else(|| record.get("toolDenialKind"))
        .and_then(Json::as_str)
        .filter(|s| !s.is_empty());
    if let Some(kind) = denial {
        return ToolOutcome::Error {
            reason: Some(ErrorReason::Denied(kind.to_owned())),
        };
    }
    let meta_bool = |k| meta.and_then(|m| m.bool(k));
    if meta_bool("interrupted") == Some(true) {
        return ToolOutcome::Error {
            reason: Some(ErrorReason::Interrupted),
        };
    }
    if meta
        .and_then(|m| m.get("timedOutAfterMs"))
        .is_some_and(|v| v.as_u64().is_some())
    {
        return ToolOutcome::Error {
            reason: Some(ErrorReason::TimedOut),
        };
    }
    let background = item.get("backgroundTaskId").is_some()
        || meta.is_some_and(|m| m.get("backgroundTaskId").is_some());
    if background {
        return ToolOutcome::Unknown {
            reason: UnknownReason::RunningInBackground,
        };
    }
    if let Some(code) = meta
        .and_then(|m| m.get("exitCode").or_else(|| m.get("exit_code")))
        .or_else(|| {
            item.get("content").and_then(|content| {
                content
                    .get("return_code")
                    .or_else(|| content.get("exit_code"))
            })
        })
        .and_then(Json::as_i64)
    {
        // An exit code of 0 under a set error flag is a conflict, and the
        // flag wins.
        let flagged = item.bool("is_error") == Some(true)
            || meta_bool("isError").or_else(|| meta_bool("is_error")) == Some(true);
        return if code == 0 && !flagged {
            ToolOutcome::Ok
        } else {
            ToolOutcome::Error {
                reason: Some(ErrorReason::ExitCode(code)),
            }
        };
    }
    if meta_bool("isError").or_else(|| meta_bool("is_error")) == Some(true) {
        return ToolOutcome::Error { reason: None };
    }
    let server_error = item.get("content").is_some_and(|content| {
        if let Some(parts) = content.as_array() {
            parts.iter().any(|part| ty(part).ends_with("_error"))
        } else {
            ty(content).ends_with("_error")
        }
    });
    if server_error {
        return ToolOutcome::Error { reason: None };
    }
    match item.get("is_error") {
        None | Some(Json::Null) => ToolOutcome::Ok,
        Some(Json::Bool(false)) => ToolOutcome::Ok,
        Some(Json::Bool(true)) => ToolOutcome::Error {
            reason: output.and_then(exit_code).map(ErrorReason::ExitCode),
        },
        Some(_) => ToolOutcome::Unknown {
            reason: UnknownReason::StatusFieldUnreadable,
        },
    }
}

/// The exit code a shell result prints (`Exit code 2`); the last one wins.
pub fn exit_code(text: &str) -> Option<i64> {
    text.lines().rev().find_map(|line| {
        let l = line.trim().to_ascii_lowercase();
        let rest = l
            .strip_prefix("exit code:")
            .or_else(|| l.strip_prefix("exit code"))?;
        rest.trim().parse().ok()
    })
}

/// Whether the harness recorded this turn as a person's: its writer, or
/// where no writer is recorded a prompt typed or queued at the terminal.
pub(crate) fn persons_turn(record: &Json) -> bool {
    match record.get("origin").and_then(|o| o.str("kind")) {
        Some(kind) => kind == "human",
        None => matches!(record.str("promptSource"), Some("typed" | "queued")),
    }
}

/// What the harness recorded about a turn decides first, and the text never
/// overrides it: a person's turn is theirs whatever it opens with, since
/// people paste and quote notices, notes and other agents' messages.
pub fn prompt_kind(record: &Json, content: &Json) -> PromptKind {
    let text = match content {
        Json::String(s) => s.as_str(),
        Json::Array(items) => {
            if !items.is_empty() && items.iter().all(|i| ty(i) == "tool_result") {
                return PromptKind::Harness;
            }
            items.iter().find_map(|i| i.str("text")).unwrap_or("")
        }
        _ => "",
    };
    let t = text.trim_start();
    if !persons_turn(record)
        && let Some(kind) = composed(record, t)
    {
        return kind;
    }
    let slash = t.strip_prefix('/').is_some_and(|rest| {
        !t.trim_end().contains('\n')
            && rest.split_whitespace().next().is_some_and(|w| {
                w.chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | ':'))
            })
    });
    if slash
        || t.starts_with("<command-name>")
        || t.starts_with("<command-message>")
        || t.starts_with("<bash-input>")
        || t.starts_with('!')
        // A memory line is one line; a longer text that opens with a
        // heading is prose.
        || t.starts_with('#') && !t.trim_end().contains('\n')
    {
        PromptKind::Command
    } else {
        PromptKind::Prose
    }
}

/// The kind of a turn no person is recorded to have submitted, when the
/// harness or another agent composed it: by the writer the record names,
/// else by its fields, else by how the harness opens such text.
fn composed(record: &Json, t: &str) -> Option<PromptKind> {
    if CONTINUATION_SUMMARIES.iter().any(|m| t.starts_with(m)) {
        return Some(PromptKind::CompactionSummary);
    }
    if t.starts_with("Base directory for this skill:") || t.starts_with("<system-reminder>") {
        return Some(PromptKind::InjectedContext);
    }
    // Newer versions state who wrote the prompt; they also mark another
    // agent's message as meta, so the writer is read first.
    if let Some(kind) = record.get("origin").and_then(|o| o.str("kind")) {
        // A peer agent's message, or the coordinating agent's message to
        // its worker, is a model's; notices and plugins are the harness's.
        return Some(if matches!(kind, "peer" | "coordinator") {
            PromptKind::Model
        } else {
            PromptKind::Harness
        });
    }
    // Versions that name no writer wrap another agent's message.
    if let Some(rest) = AGENT_PREFIXES.iter().find_map(|m| t.strip_prefix(m)) {
        // The team's own notices come under the reserved member `system`.
        return Some(if rest.starts_with(" teammate_id=\"system\"") {
            PromptKind::Harness
        } else {
            PromptKind::Model
        });
    }
    if record.bool("isMeta") == Some(true) {
        return Some(PromptKind::Harness);
    }
    // An accepted plan starts its session as a prompt holding the plan the
    // model wrote.
    if record.get("planContent").is_some() {
        return Some(PromptKind::Model);
    }
    (HARNESS_PREFIXES.iter().any(|m| t.starts_with(m)) || t.trim_end() == "(no content)")
        .then_some(PromptKind::Harness)
}

/// How the harness opens the summary that continues a session whose context
/// ran out; versions before the `isCompactSummary` flag wrote only the text.
const CONTINUATION_SUMMARIES: &[&str] = &[
    "This session is being continued from a previous session that ran out of context.",
    "This session is being continued from a previous conversation that ran out of context.",
];

/// How versions that name no writer open a user-role message carrying
/// another agent's text: a message from another session, a teammate's.
const AGENT_PREFIXES: &[&str] = &[
    "Another Claude session sent a message:",
    "<teammate-message",
];

/// Text prefixes this harness writes at the start of user-role messages
/// (compaction summaries and injected context are recognized before these).
const HARNESS_PREFIXES: &[&str] = &[
    "<local-command-stdout>",
    "<local-command-stderr>",
    "<local-command-caveat>",
    "<bash-stdout>",
    "<bash-stderr>",
    "<task-notification>",
    "<agent-notification>",
    "[Request interrupted by user",
    "Caveat: The messages below were generated by the user while running local commands",
    "Caveat: The messages below are were generated by the user while running local commands",
    "[SUGGESTION MODE: Suggest what the user might naturally type next into Claude Code.",
];

#[cfg(test)]
mod tests;
