//! Codex response items as blocks, and the outcome of a tool call read
//! from its output.
//!
//! Codex writes each item complete: a message, a reasoning summary, a tool
//! call, a tool output. Outputs carry no status field; the outcome is in
//! the text the harness writes (`Process exited with code 0`, `Exit code:
//! 1`, a JSON `metadata.exit_code`, `Script failed`). A tool whose output
//! has no such marker and that runs commands has an unknown outcome, never
//! a success.

use crate::parse::ExtractedBlob;
use polylogue_model::JsonExt;
use polylogue_model::{
    Attachment, AttachmentDirection, Block, ErrorReason, Json, PromptKind, ToolAction, ToolOutcome,
    UnknownReason,
};

fn ty(item: &Json) -> &str {
    item.str("type").unwrap_or("")
}

/// The blocks of a message item's `content`.
pub fn message_blocks(content: &Json, blobs: &mut Vec<ExtractedBlob>) -> Vec<Block> {
    match content {
        Json::String(text) => vec![Block::Text { text: text.clone() }],
        Json::Array(items) => items.iter().map(|i| content_block(i, blobs)).collect(),
        _ => Vec::new(),
    }
}

fn content_block(item: &Json, blobs: &mut Vec<ExtractedBlob>) -> Block {
    match ty(item) {
        "input_text" | "output_text" | "text" | "Text" => Block::Text {
            text: item.text("text").unwrap_or_default().to_owned(),
        },
        "code" if item.str("code").is_some() => Block::Text {
            text: item.str("code").unwrap_or_default().to_owned(),
        },
        "input_image" | "image" => Block::Image(image(item, AttachmentDirection::Input, blobs)),
        "local_image" if item.str("path").is_some_and(|p| !p.is_empty()) => {
            Block::Image(local_image(item.str("path").unwrap_or_default()))
        }
        "input_file" => Block::File(Attachment {
            name: item.text("filename").map(str::to_owned),
            url: item.text("file_url").map(str::to_owned),
            direction: AttachmentDirection::Input,
            ..Attachment::default()
        }),
        other => Block::Other {
            type_name: other.to_owned(),
            data: item.clone(),
        },
    }
}

/// An image named by its path on the machine the session ran on. Capture
/// collects the file by the same path.
pub(crate) fn local_image(path: &str) -> Attachment {
    Attachment {
        url: Some(path.to_owned()),
        direction: AttachmentDirection::Input,
        ..Attachment::default()
    }
}

/// A local path, not a `data:`, `file:` or network URL.
pub(crate) fn is_local_path(url: &str) -> bool {
    !url.contains("://") && !url.starts_with("data:")
}

/// A base64 `data:` URL claims inline bytes. Other URLs are references.
fn image(
    item: &Json,
    direction: AttachmentDirection,
    blobs: &mut Vec<ExtractedBlob>,
) -> Attachment {
    let url = item.text("image_url").or_else(|| item.text("url"));
    let mut attachment = Attachment {
        direction,
        ..Attachment::default()
    };
    match url.and_then(data_url) {
        Some((media_type, data)) => {
            attachment.media_type = Some(media_type.to_owned());
            crate::inline_bytes::attach(
                &mut attachment,
                crate::inline_bytes::decode_bytes(data),
                blobs,
            );
        }
        None => attachment.url = url.map(str::to_owned),
    }
    attachment
}

fn data_url(url: &str) -> Option<(&str, Option<&str>)> {
    let rest = url.strip_prefix("data:")?;
    let (meta, data) = rest
        .split_once(',')
        .map_or((rest, None), |(meta, data)| (meta, Some(data)));
    let media_type = meta.strip_suffix(";base64")?;
    Some((media_type, data))
}

/// What a user message item is. Versions that say what each content part is
/// (`content_item_kinds`) decide it: the person's own text or image makes a
/// prompt, and an item of other parts only (goal context, instructions,
/// notices) is the harness's. Otherwise the text's opening decides.
pub fn prompt_kind(item: &Json) -> PromptKind {
    let opening = opening_kind(
        item.array("content")
            .and_then(|items| items.iter().find_map(|c| c.str("text")))
            .unwrap_or(""),
    );
    if opening == PromptKind::Command {
        return opening;
    }
    let mut kinds = item
        .pointer("/internal_chat_message_metadata_passthrough/content_item_kinds")
        .and_then(Json::as_array)
        .into_iter()
        .flatten()
        .filter_map(Json::as_str)
        .peekable();
    if kinds.peek().is_none() {
        opening
    } else if kinds.any(|kind| matches!(kind, "user.text" | "user.image")) {
        PromptKind::Prose
    } else {
        PromptKind::Harness
    }
}

/// What a user message is by the opening of its first text.
pub(crate) fn opening_kind(text: &str) -> PromptKind {
    let text = text.trim_start();
    if text.starts_with("<user_shell_command>") {
        PromptKind::Command
    } else if HARNESS_PREFIXES.iter().any(|m| text.starts_with(m)) {
        PromptKind::Harness
    } else {
        PromptKind::Prose
    }
}

/// The reasoning summary or raw reasoning text; `None` when only the
/// encrypted content was written.
pub(crate) fn reasoning_block(item: &Json) -> Block {
    let mut parts: Vec<&str> = Vec::new();
    for key in ["summary", "content"] {
        if let Some(items) = item.array(key) {
            parts.extend(items.iter().filter_map(|c| c.str("text")));
        }
    }
    let signature = item.text("encrypted_content").map(str::to_owned);
    Block::Thinking {
        summary: None,
        text: (!parts.is_empty()).then(|| parts.join("\n\n")),
        redacted: parts.is_empty() && signature.is_some(),
        signature,
    }
}

/// The tool name a call is filed under: an MCP namespace joins its name
/// (`mcp__serena__find_symbol`); Codex's own namespaces (`collaboration`)
/// stay apart from the name with a dot.
pub fn tool_name(item: &Json) -> Option<String> {
    let name = item.text("name")?;
    Some(match item.text("namespace") {
        Some(ns) if ns.starts_with("mcp__") && !name.starts_with(ns) => {
            format!("{}__{name}", ns.trim_end_matches('_'))
        }
        Some(ns) if !ns.starts_with("mcp__") => format!("{ns}.{name}"),
        _ => name.to_owned(),
    })
}

/// A call's arguments: `arguments` holds JSON in a string; custom tools
/// send free text in `input`.
pub(crate) fn call_input(item: &Json) -> Json {
    if let Some(args) = item.get("arguments") {
        return match args {
            Json::String(s) => serde_json::from_str(s).unwrap_or_else(|_| args.clone()),
            other => other.clone(),
        };
    }
    item.get("input")
        .or_else(|| item.get("action"))
        .cloned()
        .unwrap_or(Json::Null)
}

/// The heading block of a message between agents or threads.
pub(crate) fn between_agents(author: Option<&Json>, recipient: Option<&Json>) -> Block {
    Block::Other {
        type_name: "agent_message".into(),
        data: serde_json::json!({"author": author, "recipient": recipient}),
    }
}

/// A message another thread sent with `send_message_to_thread`, as the
/// receiving thread records it: an output without a call, whose text names
/// the sending thread.
pub(crate) struct Delegation<'a> {
    pub from: &'a str,
    pub text: &'a str,
}

impl<'a> Delegation<'a> {
    pub fn of(item: &'a Json) -> Option<Self> {
        if item.str("name") != Some("send_message_to_thread") || item.text("call_id").is_some() {
            return None;
        }
        let body = item
            .str("output")?
            .trim()
            .strip_prefix("<codex_delegation>")?
            .strip_suffix("</codex_delegation>")?;
        let (from, rest) = body
            .trim()
            .strip_prefix("<source_thread_id>")?
            .split_once("</source_thread_id>")?;
        let text = rest
            .trim()
            .strip_prefix("<input>")?
            .strip_suffix("</input>")?;
        Some(Self {
            from: from.trim(),
            text,
        })
    }
}

/// Whether the harness encrypted this argument: a Fernet token, whose
/// version byte and the high bytes of its time give the fixed start.
fn is_encrypted(text: &str) -> bool {
    text.len() >= 100
        && text.starts_with("gAAAA")
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'='))
}

/// The input of a call that messages another agent, whose text the harness
/// encrypts before it writes the rollout. The input says so in the text's
/// place; the ciphertext stays in the record.
pub(crate) fn without_ciphertext(tool: &str, mut input: Json) -> Json {
    if matches!(
        tool.rsplit('.').next(),
        Some("spawn_agent" | "send_message" | "followup_task")
    ) && input.str("message").is_some_and(is_encrypted)
    {
        input["message"] = serde_json::json!({"encrypted": true});
    }
    input
}

/// The built-in patch tool, by either spelling of its name.
fn is_patch_tool(tool: &str) -> bool {
    matches!(tool, "apply_patch" | "functions.apply_patch")
}

/// The built-in patch body, distinct from arbitrary tool arguments.
pub fn written_text(tool: &str, input: &Json) -> Option<String> {
    if !is_patch_tool(tool) {
        return None;
    }
    input
        .as_str()
        .or_else(|| input.str("input"))
        .map(str::to_owned)
}

/// What a Codex tool does, by its name. Code mode's `exec` runs a script
/// whose own `exec_command` calls are counted as the shell commands.
pub fn action(tool: &str) -> ToolAction {
    match tool {
        "shell" | "local_shell" | "exec_command" | "shell_command" => ToolAction::Shell,
        "exec" => ToolAction::Code,
        t if is_patch_tool(t) => ToolAction::FileEdit,
        "file_change" => ToolAction::FileEdit,
        "view_image" => ToolAction::FileRead,
        "tool_search" => ToolAction::Search,
        "web_search" => ToolAction::Web,
        "spawn_agent" => ToolAction::Subagent,
        t if t.starts_with("mcp__") => ToolAction::Mcp,
        _ => ToolAction::Other,
    }
}

/// The shell command a call runs, for search over commands.
pub(crate) fn call_command(tool: &str, input: &Json) -> Option<String> {
    let field = |k: &str| input.get(k);
    let joined = |v: &Json| match v {
        Json::String(s) => Some(s.clone()),
        Json::Array(parts) => {
            let words: Vec<&str> = parts.iter().filter_map(Json::as_str).collect();
            (!words.is_empty()).then(|| shell_line(&words))
        }
        _ => None,
    };
    match tool {
        "exec_command" | "shell_command" => {
            field("cmd").or_else(|| field("command")).and_then(joined)
        }
        "shell" | "local_shell" => field("command").and_then(joined),
        "exec" => input.as_str().map(str::to_owned),
        _ => None,
    }
}

/// `["zsh", "-lc", "git status"]` reads as the script it runs.
fn shell_line(words: &[&str]) -> String {
    match words {
        [_, flag, script] if flag.starts_with('-') && flag.ends_with('c') => (*script).to_owned(),
        _ => words.join(" "),
    }
}

/// The file a call edits, for patch tools.
pub(crate) fn call_path(tool: &str, input: &Json) -> Option<String> {
    if !is_patch_tool(tool) {
        return input.str("path").map(str::to_owned);
    }
    let patch = input.as_str().or_else(|| input.str("input"))?;
    patch.lines().find_map(|l| {
        ["*** Update File: ", "*** Add File: ", "*** Delete File: "]
            .iter()
            .find_map(|p| l.strip_prefix(p))
            .map(|p| p.trim().to_owned())
    })
}

/// A command still running when its output was written; a later
/// `write_stdin` or `wait` reports how it ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RunningCommand {
    /// A unified-exec process, continued by `write_stdin { session_id }`.
    Process(String),
    /// A code-mode script cell, continued by `wait { cell_id }`.
    Cell(String),
}

impl RunningCommand {
    pub fn key(&self) -> String {
        match self {
            Self::Process(id) => format!("process {id}"),
            Self::Cell(id) => format!("cell {id}"),
        }
    }
}

/// Tools (and the patch tool) whose output reports how a command ended. For
/// other tools an output with no failure marker is a success.
const COMMAND_TOOLS: &[&str] = &[
    "exec_command",
    "shell",
    "shell_command",
    "local_shell",
    "exec",
    "write_stdin",
    "wait",
];

fn exit(code: i64) -> ToolOutcome {
    if code == 0 {
        ToolOutcome::ExitZero
    } else {
        ToolOutcome::Error {
            reason: Some(ErrorReason::ExitCode(code)),
        }
    }
}

/// A direct exec's combined output. The header must belong to this result,
/// never to an inner call printed by a script or a continuation.
pub fn exec_output<'a>(call: &'a Block, result: &'a Block) -> Option<(&'a str, &'a str)> {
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
        outcome: ToolOutcome::ExitZero,
        output: Some(output),
        attachments,
        output_file: None,
        ..
    } = result
    else {
        return None;
    };
    if tool != "exec_command" || !attachments.is_empty() {
        return None;
    }
    let (header, body) = output.split_once("\nOutput:\n")?;
    if !harness_header(header).eq(header.lines())
        || !header
            .lines()
            .any(|line| line == "Process exited with code 0")
    {
        return None;
    }
    Some((command, body))
}

/// A harness header starts at the first line. The command echo may span
/// lines, so go past its closing quote before looking for status fields.
fn harness_header(output: &str) -> impl Iterator<Item = &str> {
    let mut lines = output.lines().peekable();
    if lines
        .peek()
        .is_some_and(|line| line.starts_with("Command: "))
    {
        let first = lines.next().unwrap_or_default();
        if !first.trim_end().ends_with('\'') {
            while lines.peek().is_some_and(|line| {
                !line.starts_with("Chunk ID: ") && !line.starts_with("Wall time: ")
            }) {
                if lines
                    .next()
                    .is_some_and(|line| line.trim_end().ends_with('\''))
                {
                    break;
                }
            }
        }
    }
    lines.take_while(|line| {
        [
            "Chunk ID: ",
            "Wall time: ",
            "Process exited with code ",
            "Process running with session ID ",
            "Exit code: ",
            "Original token count: ",
            "Total output lines: ",
            "Script running with cell ID ",
        ]
        .iter()
        .any(|marker| line.starts_with(marker))
            || matches!(*line, "Script completed" | "Script failed")
    })
}

fn number_after<'a>(header: &[&'a str], marker: &str) -> Option<&'a str> {
    let rest = header
        .iter()
        .find_map(|l| l.trim_start().strip_prefix(marker))?
        .trim_start();
    let end = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '-'))
        .unwrap_or(rest.len());
    (end > 0).then(|| &rest[..end])
}

/// The outcome a tool output reports, and the command it left running.
/// `structured` is the output as the record wrote it, when that is an
/// object: its status fields count as they do in the same object written
/// as a string.
pub(crate) fn output_outcome(
    tool: &str,
    output: &str,
    structured: Option<&Json>,
) -> (ToolOutcome, Option<RunningCommand>) {
    let head: Vec<&str> = harness_header(output).collect();
    if let Some(code) = number_after(&head, "Process exited with code")
        .or_else(|| number_after(&head, "Exit code:"))
        .and_then(|n| n.parse().ok())
    {
        return (exit(code), None);
    }
    if let Some(id) = number_after(&head, "Process running with session ID") {
        return (running(), Some(RunningCommand::Process(id.to_owned())));
    }
    if let Some(id) = number_after(&head, "Script running with cell ID") {
        return (running(), Some(RunningCommand::Cell(id.to_owned())));
    }
    let first = output.lines().next().unwrap_or("").trim();
    if first == "Script completed" {
        return (ToolOutcome::Ok, None);
    }
    if first == "Script failed" || first.starts_with("Script error") {
        return (ToolOutcome::Error { reason: None }, None);
    }
    if first.starts_with("aborted") || first.contains("interrupted by the user") {
        return (
            ToolOutcome::Error {
                reason: Some(ErrorReason::Interrupted),
            },
            None,
        );
    }
    let parsed = structured
        .is_none()
        .then(|| serde_json::from_str::<Json>(output.trim()).ok())
        .flatten();
    if let Some(Json::Object(map)) = structured.or(parsed.as_ref()) {
        if let Some(code) = map.get("metadata").and_then(|m| m.i64("exit_code")) {
            return (exit(code), None);
        }
        if map.get("timed_out").and_then(Json::as_bool) == Some(true) {
            return (
                ToolOutcome::Error {
                    reason: Some(ErrorReason::TimedOut),
                },
                None,
            );
        }
        if map.get("success").and_then(Json::as_bool) == Some(false) {
            return (ToolOutcome::Error { reason: None }, None);
        }
    }
    if is_failure_line(first) {
        return (ToolOutcome::Error { reason: None }, None);
    }
    if COMMAND_TOOLS.contains(&tool) || is_patch_tool(tool) {
        (
            ToolOutcome::Unknown {
                reason: UnknownReason::StatusFieldUnreadable,
            },
            None,
        )
    } else {
        (ToolOutcome::Ok, None)
    }
}

/// The harness header reports seconds independently of command output.
pub fn reported_duration(output: &str) -> Option<u64> {
    harness_header(output)
        .find_map(|line| {
            line.trim()
                .strip_prefix("Wall time: ")
                .and_then(|s| s.strip_suffix(" seconds"))
        })
        .and_then(|seconds| seconds.parse::<f64>().ok())
        .filter(|seconds| {
            seconds.is_finite() && *seconds >= 0.0 && *seconds < u64::MAX as f64 / 1000.0
        })
        .map(|seconds| (seconds * 1000.0).round() as u64)
}

fn running() -> ToolOutcome {
    ToolOutcome::Unknown {
        reason: UnknownReason::RunningInBackground,
    }
}

/// `apply_patch verification failed: …`, `write_stdin failed: …`,
/// `collab spawn failed: …`: the harness names the failed step first.
fn is_failure_line(first: &str) -> bool {
    let Some((head, _)) = first.split_once(" failed") else {
        return false;
    };
    head.len() <= 40
        && head
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ' ')
}

/// The text of a tool output, which is a string, a list of content items
/// (text and images) or a JSON value.
pub(crate) fn output_parts(
    output: &Json,
    blobs: &mut Vec<ExtractedBlob>,
) -> (String, Vec<Attachment>) {
    match output {
        Json::String(s) => (s.clone(), Vec::new()),
        Json::Array(items) => {
            let mut attachments = Vec::new();
            let mut texts = Vec::new();
            for item in items {
                match ty(item) {
                    "input_image" | "output_image" | "image" => {
                        attachments.push(image(item, AttachmentDirection::Output, blobs));
                    }
                    _ => {
                        if let Some(t) = item.str("text") {
                            texts.push(t);
                        }
                    }
                }
            }
            (texts.join("\n"), attachments)
        }
        Json::Object(map) => match map.get("content").or_else(|| map.get("output")) {
            Some(inner) if !inner.is_null() => output_parts(inner, blobs),
            _ => (output.to_string(), Vec::new()),
        },
        Json::Null => (String::new(), Vec::new()),
        other => (other.to_string(), Vec::new()),
    }
}

/// How a command or tool item recorded by the thread ended, from its
/// `item_completed` record.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct ItemCompletion {
    pub outcome: ToolOutcome,
    pub duration_ms: Option<u64>,
}

pub fn completed(item: &Json) -> Option<ItemCompletion> {
    let status = item.text("status");
    let code = item.i64("exit_code");
    let outcome = match (status, code) {
        (_, Some(code)) => exit(code),
        (Some("completed"), None) => ToolOutcome::Ok,
        (Some("failed" | "error"), None) => ToolOutcome::Error { reason: None },
        (Some("declined" | "rejected"), None) => ToolOutcome::Error {
            reason: Some(ErrorReason::Denied(status.unwrap_or_default().to_owned())),
        },
        (Some("interrupted" | "cancelled" | "aborted"), None) => ToolOutcome::Error {
            reason: Some(ErrorReason::Interrupted),
        },
        (Some("inProgress" | "in_progress" | "running"), None) => running(),
        _ => return None,
    };
    let duration_ms = item
        .get("duration")
        .and_then(duration_ms)
        .or_else(|| item.u64("durationMs"));
    Some(ItemCompletion {
        outcome,
        duration_ms,
    })
}

/// How an `item_completed` record's item ended. Without a duration on the
/// item, the record's own start and end (`started_at_ms`,
/// `completed_at_ms`) give it.
pub fn completed_record(record: &Json) -> Option<ItemCompletion> {
    let mut done = completed(record.get("item")?)?;
    if done.duration_ms.is_none()
        && let (Some(start), Some(end)) =
            (record.u64("started_at_ms"), record.u64("completed_at_ms"))
    {
        done.duration_ms = end.checked_sub(start);
    }
    Some(done)
}

/// `{"secs": 1, "nanos": 500000000}` or a number of milliseconds.
fn duration_ms(v: &Json) -> Option<u64> {
    if let Some(ms) = v.as_u64() {
        return Some(ms);
    }
    let secs = v.u64("secs")?;
    let nanos = v.u64("nanos").unwrap_or(0);
    secs.checked_mul(1000)?.checked_add(nanos / 1_000_000)
}

/// The tool call and result a thread item records, for a command the
/// harness ran with no call item of its own (code-mode scripts run
/// commands this way).
pub(crate) fn recovered_call(item: &Json, blobs: &mut Vec<ExtractedBlob>) -> Option<Vec<Block>> {
    let id = item.text("id")?.to_owned();
    let (tool, input, command, path, output) = match ty(item) {
        "CommandExecution" => {
            let command = match item.get("command") {
                Some(Json::Array(words)) => {
                    let w: Vec<&str> = words.iter().filter_map(Json::as_str).collect();
                    Some(shell_line(&w))
                }
                Some(Json::String(s)) => Some(s.clone()),
                _ => None,
            };
            let output = item
                .text("aggregated_output")
                .or_else(|| item.text("formatted_output"))
                .or_else(|| item.text("stdout"))
                .map(str::to_owned);
            let input = serde_json::json!({
                "command": item.get("command"),
                "cwd": item.get("cwd"),
                "parsed_cmd": item.get("parsed_cmd"),
            });
            // A code-mode script's command: the `exec_command` tool the
            // script called.
            ("exec_command", input, command, None, output)
        }
        "FileChange" => {
            let changes = item.get("changes").cloned().unwrap_or(Json::Null);
            // Keyed by path; older items wrote a list of `{path, …}`.
            let path = match &changes {
                // Objects have no meaningful path order; keep this chosen
                // path stable with or without serde's preserve_order.
                Json::Object(map) => map.keys().min().cloned(),
                Json::Array(list) => list.first().and_then(|c| c.text("path")).map(str::to_owned),
                _ => None,
            };
            let output = item.text("stdout").map(str::to_owned);
            ("file_change", changes, None, path, output)
        }
        "McpToolCall" => {
            let server = item.text("server").unwrap_or("mcp");
            let tool = item.text("tool").unwrap_or("?");
            let result = item
                .get("result")
                .filter(|r| !r.is_null())
                .or_else(|| item.get("error"));
            let (output, attachments) = result
                .map(|raw| {
                    let (text, attachments) = output_parts(raw, blobs);
                    (Some(text), attachments)
                })
                .unwrap_or_default();
            let input = call_input(item);
            let name = format!("mcp__{server}__{tool}");
            return Some(vec![
                Block::ToolCall {
                    written_text: None,
                    run_by_script: false,
                    call_id: Some(id.clone()),
                    tool: Some(name),
                    action: ToolAction::Mcp,
                    input,
                    command: None,
                    path: None,
                },
                result_block(&id, item, output, attachments),
            ]);
        }
        "WebSearch" => {
            let input =
                serde_json::json!({ "query": item.get("query"), "action": item.get("action") });
            ("web_search", input, None, None, None)
        }
        "ImageView" => {
            let path = item.text("path").map(str::to_owned);
            let input = serde_json::json!({ "path": item.get("path") });
            ("view_image", input, None, path, None)
        }
        _ => return None,
    };
    Some(vec![
        Block::ToolCall {
            written_text: None,
            // A command execution item is a command a code-mode script ran.
            run_by_script: tool == "exec_command",
            call_id: Some(id.clone()),
            tool: Some(tool.to_owned()),
            action: action(tool),
            input,
            command,
            path,
        },
        result_block(&id, item, output, Vec::new()),
    ])
}

fn result_block(
    id: &str,
    item: &Json,
    output: Option<String>,
    attachments: Vec<Attachment>,
) -> Block {
    let done = completed(item);
    let reported_duration_ms = done.as_ref().and_then(|c| c.duration_ms);
    let outcome = done.map_or(
        ToolOutcome::Unknown {
            reason: UnknownReason::StatusFieldUnreadable,
        },
        |c| c.outcome,
    );
    Block::ToolResult {
        reported_duration_ms,
        call_id: Some(id.to_owned()),
        outcome,
        output,
        data: item
            .get("result")
            .filter(|value| !value.is_null())
            .or_else(|| item.get("error"))
            .cloned(),
        attachments,
        output_file: None,
    }
}

/// Text prefixes this harness writes at the start of user-role messages.
pub(crate) const HARNESS_PREFIXES: &[&str] = &[
    "<environment_context>",
    "# AGENTS.md instructions",
    "<user_instructions>",
    "<subagent_notification>",
    "<recommended_plugins>",
    "<codex_internal_context",
    "<turn_aborted>",
    "<skill>",
    "<user_action>",
    "<permissions instructions>",
    "<goal_context>",
    "<hook_prompt",
    "<external_codex_apps_open_page>",
    "Warning: The maximum number of unified exec processes you can keep open is ",
    "Warning: apply_patch was requested via ",
];

#[cfg(test)]
mod tests;
