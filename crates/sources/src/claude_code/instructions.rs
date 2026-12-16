//! File inclusions explicitly delimited in Claude request messages.
use serde_json::Value;

pub struct IncludedFile<'a> {
    pub path: &'a str,
    pub scope: &'a str,
    pub body: &'a str,
}

/// The scope is the harness's description, not a deduction from a path.
/// Keep body whitespace intact for comparison with the captured bytes.
pub fn included_files(message: &Value) -> Vec<IncludedFile<'_>> {
    let mut files = Vec::new();
    if message["role"] != "user" {
        return files;
    }
    for block in message["content"].as_array().into_iter().flatten() {
        if block["type"] != "text" {
            continue;
        }
        let Some(reminder) = block["text"]
            .as_str()
            .and_then(|s| s.strip_prefix("<system-reminder>"))
            .and_then(|s| s.strip_suffix("\n</system-reminder>"))
        else {
            continue;
        };
        for section in reminder.split("\n\nContents of ").skip(1) {
            let Some((heading, body)) = section.split_once("):\n\n") else {
                continue;
            };
            let Some((path, scope)) = heading.rsplit_once(" (") else {
                continue;
            };
            if !path.is_empty() && !scope.is_empty() && !heading.contains('\n') {
                files.push(IncludedFile { path, scope, body });
            }
        }
    }
    files
}

#[cfg(test)]
mod tests;
