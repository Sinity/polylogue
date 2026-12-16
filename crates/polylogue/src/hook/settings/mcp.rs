//! Polylogue's member of a JSON settings file's `mcpServers` object (Claude
//! Code's `.claude.json`, Gemini CLI's `settings.json`), edited in place:
//! every other byte stays as written.

use super::spans::{self, Kind, splice};
use serde_json::Value;
use std::io;

/// The server name Polylogue's entry is kept under.
pub const NAME: &str = "polylogue";

/// Adds, replaces or removes `mcpServers.polylogue` in `text`, a JSON
/// object. An `mcpServers` object that removal leaves empty goes too.
pub fn edit(text: &str, entry: &Value, install: bool) -> io::Result<String> {
    let parsed = super::parse::settings(text)?;
    if !parsed.is_object() {
        return Err(super::invalid("settings", "an object"));
    }
    if parsed
        .get("mcpServers")
        .is_some_and(|servers| !servers.is_object())
    {
        return Err(super::invalid("mcpServers", "an object"));
    }
    if install
        && parsed
            .get("mcpServers")
            .and_then(|servers| servers.get(NAME))
            == Some(entry)
    {
        return Ok(text.to_owned());
    }
    let root = spans::read(text)?;
    let Kind::Object(members) = &root.kind else {
        return Err(super::invalid("settings", "an object"));
    };
    let member_spans: Vec<_> = members
        .iter()
        .map(|(_, start, value)| *start..value.end)
        .collect();
    let Some(servers) = root.member("mcpServers") else {
        if !install {
            return Ok(text.to_owned());
        }
        let servers = serde_json::json!({ NAME: entry });
        let edits = splice(
            text,
            &root,
            &member_spans,
            &vec![false; member_spans.len()],
            |layout| vec![layout.member("mcpServers", &servers)],
        );
        return Ok(spans::apply(text, edits));
    };
    let Kind::Object(entries) = &servers.kind else {
        return Err(super::invalid("mcpServers", "an object"));
    };
    let entry_spans: Vec<_> = entries
        .iter()
        .map(|(_, start, value)| *start..value.end)
        .collect();
    let ours: Vec<bool> = entries.iter().map(|(name, _, _)| name == NAME).collect();
    if !install && ours.iter().all(|ours| !ours) {
        return Ok(text.to_owned());
    }
    if !install && ours.iter().all(|ours| *ours) {
        let removed: Vec<bool> = members
            .iter()
            .map(|(name, _, _)| name == "mcpServers")
            .collect();
        let edits = splice(text, &root, &member_spans, &removed, |_| Vec::new());
        return Ok(spans::apply(text, edits));
    }
    let edits = splice(text, servers, &entry_spans, &ours, |layout| {
        if install {
            vec![layout.member(NAME, entry)]
        } else {
            Vec::new()
        }
    });
    Ok(spans::apply(text, edits))
}
