//! Keep the model-facing streams beside the provider's original display data.

use polylogue_model::JsonExt;
use polylogue_model::{
    Block, ErrorReason, Json, OutputFile, SessionId, ToolOutcome, UnknownReason,
};

fn streams(output: Option<&str>, error: Option<&str>) -> Option<String> {
    match (output, error) {
        (Some(output), Some(error))
            if !output.is_empty() && !error.is_empty() && output != error =>
        {
            Some(format!("{output}\n{error}"))
        }
        (Some(""), Some(error)) => Some(error.to_owned()),
        (Some(output), _) => Some(output.to_owned()),
        (_, Some(error)) => Some(error.to_owned()),
        _ => None,
    }
}

/// The file the CLI moved an output it shortened to. A subagent's outputs
/// lie among those of the session that spawned it.
fn file(text: &str, session: &SessionId) -> Option<OutputFile> {
    let native = session.native().as_str();
    let main = native.split_once('/').map_or(native, |(main, _)| main);
    let path = ["Full output available at: ", "For full output see: "]
        .iter()
        .find_map(|marker| crate::tool_output::path_after(text, marker))?;
    crate::tool_output::named(
        path,
        &["tool-outputs", &format!("session-{main}")],
        super::session_id(super::ORIGIN, main)?,
    )
}

pub(super) fn result(call: &Json, session: &SessionId) -> Block {
    let response = call
        .array("result")
        .and_then(|r| r.first())
        .and_then(|r| r.pointer("/functionResponse/response"));
    let output = response.and_then(|r| r.str("output"));
    let error = response.and_then(|r| r.str("error"));
    let display = call.get("resultDisplay");
    let text = streams(output, error);
    let has_result = call.get("result").is_some_and(|value| {
        !value.is_null() && value.as_array().is_none_or(|items| !items.is_empty())
    }) || display.is_some_and(|value| !value.is_null());
    let outcome = match call.str("status") {
        Some("success") => ToolOutcome::Ok,
        Some("error") => ToolOutcome::Error { reason: None },
        Some("cancelled") => ToolOutcome::Error {
            reason: Some(ErrorReason::Interrupted),
        },
        _ if has_result => ToolOutcome::Unknown {
            reason: UnknownReason::StatusFieldUnreadable,
        },
        _ => ToolOutcome::NoResult,
    };
    let mut data = serde_json::Map::new();
    for key in ["result", "resultDisplay", "status"] {
        if let Some(value) = call.get(key) {
            data.insert(key.into(), value.clone());
        }
    }
    let output_file = text
        .as_deref()
        .and_then(|text| file(text, session))
        .map(Box::new);
    Block::ToolResult {
        reported_duration_ms: None,
        call_id: call.text("id").map(str::to_owned),
        outcome,
        output: text,
        data: (!data.is_empty()).then_some(Json::Object(data)),
        attachments: Vec::new(),
        output_file,
    }
}
