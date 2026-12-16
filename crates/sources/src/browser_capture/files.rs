//! What a capture holds, read with the same parser the loop uses: its
//! conversation and the files its messages name. The extension inspects the
//! acknowledged observation before fetching any external bytes.

use super::*;
use crate::parse::run_document;
use polylogue_model::capture_log::Slot;
use serde_json::json;
use std::collections::HashMap;

pub fn files(bytes: &[u8]) -> Result<Json, String> {
    let step = run_document(&Capture, bytes).map_err(|e| e.to_string())?;
    let event = step
        .output
        .events
        .iter()
        .find(|e| e.event.kind == "browser_capture")
        .map(|e| &e.event.data);
    let (provider, conversation) =
        if let Some(data) = event.filter(|e| e.get("observation_id").is_some()) {
            (
                data.str("provider").map(str::to_owned),
                data.str("conversation").map(str::to_owned),
            )
        } else {
            let capture: Json = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
            let session = &capture["session"];
            (
                session.str("provider").map(str::to_owned),
                session.str("provider_session_id").map(str::to_owned),
            )
        };
    let mut slots = event.and_then(|e| e.array("slots")).into_iter().flatten();
    // The parser refused a provider conversation the capture does not name.
    if let Some(reason) = step
        .counts
        .unreadable
        .keys()
        .find_map(|key| key.strip_prefix("conversation: "))
    {
        return Err(reason.to_owned());
    }
    if step.output.sessions.len() != 1 {
        return Err("the capture holds no single conversation".into());
    }
    let session = &step.output.sessions[0];
    let expected = provider
        .as_deref()
        .zip(conversation.as_deref())
        .and_then(|(provider, id)| session_for(provider, id));
    if expected.as_ref() != Some(&session.id) {
        return Err(
            "the provider's conversation has another identity than the capture names".into(),
        );
    }
    let mut files = Vec::new();
    for row in &step.output.messages {
        let id = row.message.id.to_string();
        let message = id.split_once(':').map_or(id.as_str(), |(_, native)| native);
        for block in &row.message.blocks {
            for file in block.attachments() {
                files.push(json!({
                    "id": file
                        .source_id
                        .clone()
                        .or_else(|| file.name.clone())
                        .or_else(|| file.url.clone())
                        .unwrap_or_else(|| format!("{message}:{}", files.len())),
                    "message": message,
                    "slot": if file.blob.is_none(){ slots.next().and_then(|s|s.get("slot")) }else{None},
                    "name": file.name,
                    "media_type": file.media_type,
                    "size": file.size,
                    "url": file.url,
                    "file_id": file.source_id,
                    // The provider's JSON already carries these bytes.
                    "inline": file.blob.is_some(),
                }));
            }
        }
    }
    Ok(json!({
        "conversation": {
            "provider": provider,
            "id": conversation,
            "title": session.title.as_ref().map(|t| &t.text),
            "messages": step.output.messages.len(),
            "temporary": session.mode.as_deref() == Some(TEMPORARY_MODE),
        },
        "scope":event.and_then(|e|e.pointer("/provenance/scope")),
        "files": files,
    }))
}

/// Source records, keyed by unambiguous native message ID. Never assign a
/// file to an occurrence by a suffix, display label or projected block index.
fn records(raw: &Json) -> HashMap<&str, Option<(String, &Json)>> {
    let mut records = HashMap::new();
    let mut insert = |id, path, value| {
        records
            .entry(id)
            .and_modify(|prior| *prior = None)
            .or_insert(Some((path, value)));
    };
    for (key, node) in raw["mapping"].as_object().into_iter().flatten() {
        let Some(msg) = node.get("message").filter(|m| m.is_object()) else {
            continue;
        };
        let id = msg.str("id").filter(|s| !s.is_empty()).unwrap_or(key);
        let key = key.replace('~', "~0").replace('/', "~1");
        insert(
            id,
            format!("/raw_provider_payload/mapping/{key}/message"),
            msg,
        );
    }
    let responses = &raw["responses"];
    let (root, list) = match responses.get("responses") {
        Some(rows) => ("/raw_provider_payload/responses/responses", rows),
        None => ("/raw_provider_payload/responses", responses),
    };
    for (i, row) in list.as_array().into_iter().flatten().enumerate() {
        let (field, msg) = match row.get("response") {
            Some(response) => (format!("{root}/{i}/response"), response),
            None => (format!("{root}/{i}"), row),
        };
        if let Some(id) = msg.str("responseId").or_else(|| msg.str("id")) {
            insert(id, field, msg);
        }
    }
    records
}

/// Where the sandbox link `url` first stands in `text` as a whole link, not
/// as the start of a longer one.
fn link_at(text: &str, url: &str) -> Option<usize> {
    crate::chatgpt::sandbox_links(text).find_map(|(at, link)| (link == url).then_some(at))
}

/// Consume successive occurrences of each source value within its own
/// field. A new text block cannot renumber either the field or its files.
fn coordinate(
    msg: &Json,
    file: &Attachment,
    seen: &mut HashMap<String, u64>,
) -> Option<(String, u64)> {
    if let Some(url) = file.url.as_deref().filter(|u| u.starts_with("sandbox:")) {
        for (i, text) in msg["content"]["parts"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
        {
            if let Some(start) = text.as_str().and_then(|s| link_at(s, url)) {
                return Some((format!("/content/parts/{i}"), start as u64));
            }
        }
        return link_at(msg["content"].str("text")?, url)
            .map(|at| ("/content/text".into(), at as u64));
    }
    if file.url.is_some()
        && file.url.as_deref() == msg["content"]["screenshot"].str("asset_pointer")
    {
        let key = "/content/screenshot".to_owned();
        if seen.insert(key.clone(), 1).is_none() {
            return Some((key, 0));
        }
    }
    for (field, key, want) in [
        ("/content/parts", "asset_pointer", file.url.as_deref()),
        ("/metadata/attachments", "id", file.source_id.as_deref()),
        (
            "/metadata/ada_visualizations",
            "file_id",
            file.source_id.as_deref(),
        ),
        (
            "/fileAttachmentsMetadata",
            "fileMetadataId",
            file.source_id.as_deref(),
        ),
        ("/imageAttachments", "url", file.url.as_deref()),
    ] {
        let Some(values) = msg.pointer(field).and_then(Json::as_array) else {
            continue;
        };
        let cursor = seen.entry(field.to_string()).or_default();
        for (i, item) in values.iter().enumerate().skip(*cursor as usize) {
            let actual = item
                .str(key)
                .or_else(|| (key == "url").then(|| item.as_str()).flatten());
            if (actual.is_some() && actual == want)
                || (key == "fileMetadataId"
                    && want.is_none()
                    && file.url.is_some()
                    && item.str("fileUri") == file.url.as_deref())
                || (key == "id" && actual.is_none() && want.is_none() && file.url.is_none())
            {
                *cursor = i as u64 + 1;
                return Some((format!("{field}/{i}"), 0));
            }
        }
    }
    None
}

pub(super) fn manifest(capture: &Json, messages: &[MessageRow]) -> Vec<Json> {
    let mut sources = None;
    let mut slots = Vec::new();
    for row in messages {
        let mut seen = HashMap::new();
        for (block, b) in row.message.blocks.iter().enumerate() {
            for (attachment, file) in b.attachments().iter().enumerate() {
                if file.blob.is_some() {
                    continue;
                }
                let id = row.message.id.to_string();
                let native = id.split_once(':').map_or(id.as_str(), |(_, native)| native);
                let record = sources
                    .get_or_insert_with(|| records(&capture["raw_provider_payload"]))
                    .get(native)
                    .and_then(Option::as_ref);
                let slot = record.and_then(|(path, msg)| {
                    let (field, occurrence) = coordinate(msg, file, &mut seen)?;
                    Some(Slot {
                        field: format!("{path}{field}"),
                        occurrence,
                        descriptor: Slot::descriptor(file),
                    })
                });
                slots.push(json!({"message":id,"block":block,"attachment":attachment,"slot":slot,"size":file.size}));
            }
        }
    }
    slots
}
