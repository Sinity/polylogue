//! Neutral generated text: words from a fixed vocabulary, so a population
//! holds no captured content and its sizes are exact.
use super::Rng;
use serde_json::{Value, json};

const WORDS: &[&str] = &[
    "the", "a", "of", "to", "and", "in", "is", "it", "for", "on", "with", "that", "this", "as",
    "be", "by", "from", "at", "or", "not", "value", "list", "table", "field", "record", "index",
    "parser", "reader", "writer", "buffer", "window", "count", "total", "range", "offset",
    "length", "branch", "commit", "test", "check", "build", "module", "function", "method",
    "struct", "error", "result", "option", "string", "number", "byte", "line", "column", "file",
    "path", "folder", "query", "filter", "order", "group", "limit", "page", "cursor", "token",
    "stream", "chunk", "block", "frame", "header", "footer", "body", "title", "summary", "note",
    "garden", "river", "stone", "lantern", "harbor", "meadow", "orchard", "copper", "maple",
    "signal", "pattern", "measure", "sample", "change", "update", "remove", "insert", "select",
    "return", "first", "last", "next", "previous", "small", "large", "quick", "careful", "plain",
    "simple", "shared", "local", "remote", "early", "later", "every", "each", "some", "none",
    "should", "could", "would", "will", "can", "may", "must", "then", "else", "when", "while",
    "because", "unless", "after", "before", "between", "inside", "outside", "above", "below",
];

/// Exactly `bytes` bytes of words, with an occasional line break.
pub fn prose(rng: &mut Rng, bytes: usize) -> String {
    let mut text = String::with_capacity(bytes + 16);
    let mut since_break = 0u32;
    while text.len() < bytes {
        if !text.is_empty() {
            if since_break > 14 && rng.below(6) == 0 {
                text.push('\n');
                since_break = 0;
            } else {
                text.push(' ');
            }
        }
        text.push_str(WORDS[rng.below(WORDS.len() as u64) as usize]);
        since_break += 1;
    }
    text.truncate(bytes);
    text
}

/// A shell command, a short one padded with words to `bytes`.
pub fn command(rng: &mut Rng, bytes: usize) -> String {
    let form = rng.below(4);
    let mut word = || WORDS[rng.below(WORDS.len() as u64) as usize];
    let mut command = match form {
        0 => format!("cargo test -p {} {}", word(), word()),
        1 => format!("rg -n {} src/{}.rs", word(), word()),
        2 => format!("git diff --stat -- {}/{}", word(), word()),
        _ => format!("ls {}/{}", word(), word()),
    };
    if bytes > command.len() + 3 {
        command.push_str(" # ");
        command.push_str(&prose(rng, bytes - command.len()).replace('\n', " "));
    }
    command
}

/// Claude Code indexes the new file or replacement text separately.
/// The census counts just that text for writes and edits, and the whole
/// record for other calls. Shell commands are written by the caller.
pub fn tool(rng: &mut Rng, action: &str, bytes: usize) -> Option<(&'static str, Value)> {
    if !["file_read", "file_write", "file_edit", "search", "other"].contains(&action) {
        return None;
    }
    let word = |rng: &mut Rng| WORDS[rng.below(WORDS.len() as u64) as usize];
    let path = format!("/home/op/work/{}/{}.rs", word(rng), word(rng));
    Some(match action {
        "file_read" => ("Read", json!({"file_path": path})),
        "file_write" => (
            "Write",
            json!({"file_path": path, "content": prose(rng, bytes)}),
        ),
        "file_edit" => {
            let old = prose(rng, bytes);
            let new = prose(rng, bytes);
            (
                "Edit",
                json!({"file_path": path, "old_string": old, "new_string": new}),
            )
        }
        "search" => ("Grep", json!({"pattern": word(rng), "path": path})),
        _ => (
            "TodoWrite",
            json!({"todos": [{"content": prose(rng, bytes.saturating_sub(134))}]}),
        ),
    })
}

/// A positive number drawn from an exponential distribution with mean one.
pub fn exponential(rng: &mut Rng) -> f64 {
    -(1.0 - rng.unit()).ln()
}

/// Splits `total` among parts in proportion to their weights, giving each
/// part with a weight a byte first while the total allows. Parts without a
/// weight get nothing unless none has one.
pub fn split(total: u64, weights: &[f64]) -> Vec<u64> {
    if weights.is_empty() {
        return Vec::new();
    }
    let all: f64 = weights.iter().sum();
    let even = vec![1.0; weights.len()];
    let (weights, sum) = if all > 0.0 {
        (weights, all)
    } else {
        (even.as_slice(), even.len() as f64)
    };
    let parts = weights.iter().filter(|w| **w > 0.0).count() as u64;
    let mut rest = total;
    let mut shares = vec![0u64; weights.len()];
    for (share, _) in shares.iter_mut().zip(weights).filter(|(_, w)| **w > 0.0) {
        *share = rest.min(1);
        rest -= *share;
    }
    let spread = total.saturating_sub(parts);
    let mut last = 0;
    for (i, w) in weights.iter().enumerate().filter(|(_, w)| **w > 0.0) {
        let add = ((spread as f64 * w / sum) as u64).min(rest);
        shares[i] += add;
        rest -= add;
        last = i;
    }
    shares[last] += rest;
    shares
}

/// A size drawn from an exponential distribution with the given mean, at
/// least one byte and at most eight means.
pub fn output_size(rng: &mut Rng, mean: u64) -> usize {
    let mean = mean.max(1) as f64;
    (exponential(rng) * mean).clamp(1.0, 8.0 * mean) as usize
}
