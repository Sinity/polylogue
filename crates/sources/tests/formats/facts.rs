//! Hand-written `facts.json` beside each input records what a reader of
//! the archive sees: sessions and links, ordered messages, roles, times,
//! parents, text, tool calls and results, and the record accounting (how
//! many records, and which were used, skipped or unreadable). The facts
//! come from the input and the format docs and are never regenerated from
//! parser output. Content-addressed IDs are derived from the specified
//! input bytes. See the Goldens section of `docs/testing.md` for the format.

use super::golden::{cases, parse_case, source_bytes};
use polylogue_model::{Block, IdKind, Output, Session, Timestamp};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[test]
fn parser_outputs_match_the_hand_written_facts() {
    let mut failures = Vec::new();
    let mut compared = 0;
    for (origin, case) in cases() {
        let facts_path = case.join("facts.json");
        let text = match fs::read_to_string(&facts_path) {
            Ok(text) => text,
            Err(error) => {
                failures.push(format!("{}: {error}", facts_path.display()));
                continue;
            }
        };
        compared += 1;
        let facts: Value = match serde_json::from_str(&text) {
            Ok(facts) => facts,
            Err(error) => {
                failures.push(format!("{}: {error}", facts_path.display()));
                continue;
            }
        };
        let facts = match normalized(facts, &origin, &case) {
            Ok(facts) => facts,
            Err(error) => {
                failures.push(format!("{}: {error}", facts_path.display()));
                continue;
            }
        };
        let step = match parse_case(&origin, &case) {
            Ok(step) => step,
            Err(error) => {
                failures.push(format!("{}: {error}", case.display()));
                continue;
            }
        };
        // Message attributes are compared only for the names the facts list.
        let attributes: Vec<String> = facts
            .get("message_attributes")
            .and_then(Value::as_array)
            .map(|names| {
                names
                    .iter()
                    .filter_map(|n| n.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let mut parsed = projection(
            &step.output,
            &origin,
            facts.get("events").is_some(),
            &attributes,
        );
        if let Some(names) = facts.get("message_attributes") {
            parsed["message_attributes"] = names.clone();
        }
        if facts.get("attachments").is_some() {
            parsed["attachments"] = attachments(&step.output);
        }
        if facts.get("aliases").is_some() {
            parsed["aliases"] = aliases(&step.output);
        }
        if facts.get("unknown_kinds").is_some() {
            parsed["unknown_kinds"] = json!(
                step.counts
                    .unexpected_fields
                    .iter()
                    .map(|field| field.unknown_kinds)
                    .sum::<u64>()
            );
        }
        if facts.get("counts").is_some() {
            parsed["counts"] = json!({
                "records": step.counts.records,
                "used": step.counts.used,
                "skipped": step.counts.skipped,
                "unreadable": step.counts.unreadable,
            });
        }
        let mut differences = Vec::new();
        differ("", &facts, &parsed, &mut differences);
        if !differences.is_empty() {
            failures.push(format!(
                "{}: the parse differs from the facts\n{}",
                facts_path.display(),
                differences.join("\n")
            ));
        }
    }
    assert!(compared > 0, "no golden cases found");
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

/// The parse in the shape of `facts.json`. Events are part of it only when
/// the facts list them.
fn projection(output: &Output, origin: &str, with_events: bool, attributes: &[String]) -> Value {
    let mut sessions: BTreeMap<String, Session> = BTreeMap::new();
    for session in &output.sessions {
        sessions
            .entry(session.id.to_string())
            .and_modify(|known| known.merge(session))
            .or_insert_with(|| session.clone());
    }
    // A growing Claude Code input keeps the first native statement. Updates
    // to the same source row, including the rest of a split response, replace it.
    let mut messages: BTreeMap<String, Vec<(&polylogue_model::MessageRow, bool)>> = BTreeMap::new();
    for row in &output.messages {
        let rows = messages.entry(row.message.session.to_string()).or_default();
        let content_named = row.id_kind == IdKind::Content;
        match rows
            .iter_mut()
            .find(|(known, _)| known.message.id == row.message.id)
        {
            Some(known) => {
                if origin != "claude-code" || content_named || known.0.offset == row.offset {
                    *known = (row, content_named);
                }
            }
            None => rows.push((row, content_named)),
        }
    }
    let mut ids: Vec<String> = sessions.keys().cloned().collect();
    ids.extend(
        messages
            .keys()
            .filter(|id| !sessions.contains_key(*id))
            .cloned(),
    );
    ids.sort();

    let mut session_values = Vec::new();
    for id in ids {
        let mut value = Map::new();
        value.insert("id".into(), json!(id));
        let session = sessions.get(&id);
        value.insert(
            "kind".into(),
            session.map_or(Value::Null, |s| json!(s.kind.as_str())),
        );
        if let Some(title) = session.and_then(|s| s.title.as_ref()) {
            value.insert("title".into(), json!(title.text));
        }
        let rows = messages.get(&id).map(Vec::as_slice).unwrap_or_default();
        let ended: BTreeMap<&str, &polylogue_model::ToolOutcome> = output
            .background
            .iter()
            .filter(|update| update.session.to_string() == id)
            .filter_map(|update| Some((update.call_id.as_deref()?, &update.outcome)))
            .collect();
        value.insert(
            "messages".into(),
            Value::Array(session_messages(rows, &ended, attributes)),
        );
        session_values.push(Value::Object(value));
    }

    let mut facts = Map::new();
    facts.insert("sessions".into(), Value::Array(session_values));
    let mut links: Vec<Value> = output
        .links
        .iter()
        .map(|link| {
            let mut value = Map::new();
            value.insert("kind".into(), json!(link.kind.as_str()));
            value.insert("parent".into(), json!(link.parent.to_string()));
            value.insert("child".into(), json!(link.child.to_string()));
            if let Some(reason) = link.reason {
                value.insert("reason".into(), json!(reason.as_str()));
            }
            Value::Object(value)
        })
        .collect();
    if !links.is_empty() {
        links.sort_by_key(link_order);
        facts.insert("links".into(), Value::Array(links));
    }
    let documents: Vec<Value> = output
        .documents
        .iter()
        .map(|row| {
            let mut value = Map::new();
            if let Some(title) = &row.document.title {
                value.insert("title".into(), json!(title));
            }
            value.insert("text".into(), json!(joined_text(&row.document.blocks)));
            Value::Object(value)
        })
        .collect();
    if !documents.is_empty() {
        facts.insert("documents".into(), Value::Array(documents));
    }
    if with_events {
        let events = output
            .events
            .iter()
            .map(|event| {
                json!({
                    "session": event.event.session.as_ref().map(ToString::to_string),
                    "kind": event.event.kind,
                    "at": event.event.at.map(|at| at.to_string()),
                })
            })
            .collect();
        facts.insert("events".into(), Value::Array(events));
    }
    if !output.directories.is_empty() {
        facts.insert("directories".into(), json!(output.directories));
    }
    Value::Object(facts)
}

/// The names of other sessions that each session claims. Part of the parse
/// only when the facts list aliases.
fn aliases(output: &Output) -> Value {
    let mut claimed = BTreeMap::<String, std::collections::BTreeSet<String>>::new();
    for session in output.sessions.iter().filter(|s| !s.aliases.is_empty()) {
        let names = session.aliases.iter().map(ToString::to_string);
        claimed
            .entry(session.id.to_string())
            .or_default()
            .extend(names);
    }
    json!(claimed)
}

/// Every message attachment in source order: its name, media type, the size
/// of the stored bytes and why a recorded byte claim could not be read.
/// Part of the parse only when the facts list attachments.
fn attachments(output: &Output) -> Value {
    output
        .messages
        .iter()
        .flat_map(|row| &row.message.blocks)
        .flat_map(Block::attachments)
        .map(|attachment| {
            json!({
                "name": attachment.name,
                "media_type": attachment.media_type,
                "stored_size": attachment.blob.and(attachment.size),
                "failure": attachment.failure.map(|failure| failure.as_str()),
            })
        })
        .collect()
}

/// One session's messages, with each call's result found by its call ID
/// among all the session's results. A call that ran on after its result was
/// written (a background task) shows the outcome it ended with.
fn session_messages(
    rows: &[(&polylogue_model::MessageRow, bool)],
    ended: &BTreeMap<&str, &polylogue_model::ToolOutcome>,
    attributes: &[String],
) -> Vec<Value> {
    let mut results: BTreeMap<&str, Vec<Value>> = BTreeMap::new();
    let mut call_ids = Vec::new();
    for (row, _) in rows {
        for block in &row.message.blocks {
            match block {
                Block::ToolResult {
                    call_id: Some(call_id),
                    outcome,
                    output,
                    ..
                } => results.entry(call_id).or_default().push(result_value(
                    ended.get(call_id.as_str()).copied().unwrap_or(outcome),
                    output.as_deref(),
                )),
                Block::ToolCall {
                    call_id: Some(call_id),
                    ..
                } => call_ids.push(call_id.as_str()),
                _ => {}
            }
        }
    }
    let position = |id: &polylogue_model::MessageId| {
        rows.iter()
            .position(|(row, content_named)| *content_named && &row.message.id == id)
    };
    rows.iter()
        .map(|(row, content_named)| {
            let message = &row.message;
            let mut value = Map::new();
            value.insert(
                "id".into(),
                if *content_named {
                    Value::Null
                } else {
                    json!(message.id.to_string())
                },
            );
            value.insert("role".into(), json!(message.role.as_str()));
            value.insert(
                "at".into(),
                message.at.map_or(Value::Null, |at| json!(at.to_string())),
            );
            value.insert(
                "parent".into(),
                match &message.parent {
                    None => Value::Null,
                    Some(parent) => match position(parent) {
                        Some(index) => json!(index + 1),
                        None => json!(parent.to_string()),
                    },
                },
            );
            value.insert("text".into(), json!(joined_text(&message.blocks)));
            if !attributes.is_empty() {
                let listed: Map<String, Value> = attributes
                    .iter()
                    .filter_map(|name| Some((name.clone(), message.attrs.get(name)?.clone())))
                    .collect();
                value.insert("attributes".into(), Value::Object(listed));
            }
            let encrypted = message
                .blocks
                .iter()
                .filter(|block| matches!(block, Block::Encrypted { .. }))
                .count();
            if encrypted > 0 {
                value.insert("encrypted".into(), json!(encrypted));
            }
            let thinking: Vec<&str> = message
                .blocks
                .iter()
                .filter_map(|block| match block {
                    Block::Thinking {
                        text: Some(text), ..
                    } if !text.is_empty() => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            if !thinking.is_empty() {
                value.insert("thinking".into(), json!(thinking.join("\n\n")));
            }
            let summaries: Vec<&str> = message
                .blocks
                .iter()
                .filter_map(|block| match block {
                    Block::Thinking {
                        summary: Some(summary),
                        ..
                    } if !summary.is_empty() => Some(summary.as_str()),
                    _ => None,
                })
                .collect();
            if !summaries.is_empty() {
                value.insert("thinking_summary".into(), json!(summaries.join("\n\n")));
            }
            let calls: Vec<Value> = message
                .blocks
                .iter()
                .filter_map(|block| match block {
                    Block::ToolCall {
                        call_id,
                        tool,
                        command,
                        path,
                        ..
                    } => {
                        let mut call = Map::new();
                        call.insert("name".into(), json!(tool));
                        if let Some(command) = command {
                            call.insert("command".into(), json!(command));
                        }
                        if let Some(path) = path {
                            call.insert("path".into(), json!(path));
                        }
                        let found = call_id
                            .as_deref()
                            .and_then(|id| results.get(id))
                            .map(Vec::as_slice)
                            .unwrap_or_default();
                        call.insert(
                            "result".into(),
                            match found {
                                [] => Value::Null,
                                [one] => one.clone(),
                                several => Value::Array(several.to_vec()),
                            },
                        );
                        Some(Value::Object(call))
                    }
                    _ => None,
                })
                .collect();
            if !calls.is_empty() {
                value.insert("calls".into(), Value::Array(calls));
            }
            let unpaired: Vec<Value> = message
                .blocks
                .iter()
                .filter_map(|block| match block {
                    Block::ToolResult {
                        call_id,
                        outcome,
                        output,
                        ..
                    } if call_id.as_deref().is_none_or(|id| !call_ids.contains(&id)) => {
                        let outcome = call_id
                            .as_deref()
                            .and_then(|id| ended.get(id).copied())
                            .unwrap_or(outcome);
                        Some(result_value(outcome, output.as_deref()))
                    }
                    _ => None,
                })
                .collect();
            if !unpaired.is_empty() {
                value.insert("results".into(), Value::Array(unpaired));
            }
            Value::Object(value)
        })
        .collect()
}

fn result_value(outcome: &polylogue_model::ToolOutcome, output: Option<&str>) -> Value {
    let outcome = serde_json::to_value(outcome).expect("an outcome serializes");
    json!({"outcome": outcome["kind"], "text": output})
}

/// The text parts of a message or document, in order, empty ones left out,
/// joined by a blank line.
fn joined_text(blocks: &[Block]) -> String {
    blocks
        .iter()
        .filter_map(|block| match block {
            Block::Text { text } if !text.is_empty() => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn link_order(link: &Value) -> (String, String, String) {
    let field = |name: &str| link[name].as_str().unwrap_or_default().to_owned();
    (field("parent"), field("child"), field("kind"))
}

/// The facts with every time as the instant the parse renders and sessions
/// and links in the order the projection gives them.
fn normalized(mut facts: Value, origin: &str, case: &Path) -> Result<Value, String> {
    let sessions = facts
        .get_mut("sessions")
        .and_then(Value::as_array_mut)
        .ok_or("facts have no sessions list")?;
    for session in sessions.iter_mut() {
        // An export with no native session ID takes its complete input's
        // content address (docs/sessions.md, Sessions).
        if session.get("id") == Some(&Value::Null) {
            let hash = blake3::hash(&source_bytes(case)?);
            session["id"] = json!(format!("{origin}:~{hash}"));
        }
        normalize_sidechain_id(&mut session["id"], case)?;
        for message in session
            .get_mut("messages")
            .and_then(Value::as_array_mut)
            .ok_or("a session has no messages list")?
        {
            normalize_time(message)?;
        }
    }
    sessions.sort_by_key(|session| session["id"].as_str().unwrap_or_default().to_owned());
    if let Some(links) = facts.get_mut("links").and_then(Value::as_array_mut) {
        for link in links.iter_mut() {
            normalize_sidechain_id(&mut link["parent"], case)?;
            normalize_sidechain_id(&mut link["child"], case)?;
        }
        links.sort_by_key(link_order);
    }
    if let Some(events) = facts.get_mut("events").and_then(Value::as_array_mut) {
        for event in events {
            normalize_time(event)?;
        }
    }
    Ok(facts)
}

/// A Claude Code sidechain without a UUID takes the canonical content
/// hash of its first record (docs/sessions.md, Sessions).
fn normalize_sidechain_id(id: &mut Value, case: &Path) -> Result<(), String> {
    if !id.is_object() {
        return Ok(());
    }
    let main = id["sidechain_of"]
        .as_str()
        .ok_or("an unnamed sidechain needs its main session ID")?;
    let first = id["first_record"]
        .as_u64()
        .and_then(|line| line.checked_sub(1))
        .and_then(|line| usize::try_from(line).ok())
        .ok_or("the sidechain's first record needs a one-based line number")?;
    let input = source_bytes(case)?;
    let line = input
        .split(|byte| *byte == b'\n')
        .nth(first)
        .ok_or("the sidechain's first record is outside the input")?;
    let value: Value = serde_json::from_slice(line).map_err(|error| error.to_string())?;
    let json = canonical_json::canonical_json(&value).map_err(|error| error.to_string())?;
    let hash = blake3::hash(&json);
    *id = json!(format!("{main}~side-{hash}"));
    Ok(())
}

fn normalize_time(holder: &mut Value) -> Result<(), String> {
    let Some(at) = holder.get_mut("at") else {
        return Err(format!("no `at` in {holder}"));
    };
    if !at.is_null() {
        let instant = written_time(at).ok_or_else(|| format!("unreadable time {at}"))?;
        *at = json!(instant.to_string());
    }
    Ok(())
}

/// A time as the facts write it: RFC 3339 text with an offset, or a number
/// of seconds since 1970, or of milliseconds when it is 10^11 or more.
/// Decimal digits are read exactly, not through a float.
fn written_time(at: &Value) -> Option<Timestamp> {
    match at {
        Value::String(text) => Timestamp::parse_rfc3339(text),
        Value::Number(number) => {
            let text = number.to_string();
            let (whole, fraction) = text.split_once('.').unwrap_or((&text, ""));
            let whole: i128 = whole.parse().ok()?;
            let digits = format!("{fraction:0<9}");
            let fraction: i128 = digits.get(..9)?.parse().ok()?;
            let fraction = if whole < 0 { -fraction } else { fraction };
            let nanos = if whole.abs() >= 100_000_000_000 {
                whole * 1_000_000 + fraction / 1_000
            } else {
                whole * 1_000_000_000 + fraction
            };
            Timestamp::from_unix_ns(nanos)
        }
        _ => None,
    }
}

/// Every place where the facts and the parse differ, by JSON path.
fn differ(path: &str, facts: &Value, parsed: &Value, out: &mut Vec<String>) {
    match (facts, parsed) {
        (Value::Object(want), Value::Object(got)) => {
            let mut keys: Vec<&String> = want.keys().chain(got.keys()).collect();
            keys.sort();
            keys.dedup();
            for key in keys {
                let path = format!("{path}.{key}");
                match (want.get(key), got.get(key)) {
                    (Some(want), Some(got)) => differ(&path, want, got, out),
                    (Some(want), None) => out.push(format!("{path}: facts {want}, parse has none")),
                    (None, Some(got)) => out.push(format!("{path}: facts have none, parse {got}")),
                    (None, None) => {}
                }
            }
        }
        (Value::Array(want), Value::Array(got)) => {
            for index in 0..want.len().max(got.len()) {
                let path = format!("{path}[{index}]");
                match (want.get(index), got.get(index)) {
                    (Some(want), Some(got)) => differ(&path, want, got, out),
                    (Some(want), None) => out.push(format!("{path}: facts {want}, parse has none")),
                    (None, Some(got)) => out.push(format!("{path}: facts have none, parse {got}")),
                    (None, None) => {}
                }
            }
        }
        (want, got) if want != got => out.push(format!("{path}: facts {want}, parse {got}")),
        _ => {}
    }
}
