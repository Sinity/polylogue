//! Neutral generated text: words from a fixed vocabulary, so a population
//! holds no captured content and its sizes are exact.
use super::Rng;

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

/// A short shell command.
pub fn command(rng: &mut Rng) -> String {
    let form = rng.below(4);
    let mut word = || WORDS[rng.below(WORDS.len() as u64) as usize];
    match form {
        0 => format!("cargo test -p {} {}", word(), word()),
        1 => format!("rg -n {} src/{}.rs", word(), word()),
        2 => format!("git diff --stat -- {}/{}", word(), word()),
        _ => format!("ls {}/{}", word(), word()),
    }
}

/// Splits `total` among `parts` in random proportions, giving each part a
/// byte first while the total allows.
pub fn split(rng: &mut Rng, total: u64, parts: usize) -> Vec<u64> {
    if parts == 0 {
        return Vec::new();
    }
    let floor = u64::from(total >= parts as u64);
    let mut shares = vec![floor; parts];
    let mut rest = total - floor * parts as u64;
    if floor == 0 {
        for share in shares.iter_mut().take(rest as usize) {
            *share = 1;
        }
        return shares;
    }
    let weights: Vec<f64> = (0..parts).map(|_| -(1.0 - rng.unit()).ln()).collect();
    let sum: f64 = weights.iter().sum();
    for (share, w) in shares.iter_mut().zip(&weights) {
        let add = ((rest as f64) * w / sum) as u64;
        let add = add.min(rest);
        *share += add;
        rest -= add;
    }
    shares[parts - 1] += rest;
    shares
}

/// A size drawn from an exponential distribution with the given mean, at
/// least one byte and at most eight means.
pub fn output_size(rng: &mut Rng, mean: u64) -> usize {
    let mean = mean.max(1) as f64;
    (-(1.0 - rng.unit()).ln() * mean).clamp(1.0, 8.0 * mean) as usize
}
