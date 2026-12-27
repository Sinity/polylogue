//! One conservative presentation estimator, shared by pages, briefs and packs.
pub const TOKEN_ESTIMATOR: &str = "utf8-words-v1";
const BYTES_PER_TOKEN: usize = 4;

/// Even a single word costs at least one token per four encoded bytes.
pub fn max_bytes_for_tokens(tokens: u64) -> usize {
    usize::try_from(tokens)
        .unwrap_or(usize::MAX)
        .saturating_mul(BYTES_PER_TOKEN)
}

pub fn estimate_tokens(text: &str) -> usize {
    let words = text
        .split_whitespace()
        .map(|word| {
            let length = word.chars().count();
            if length > 16 { length.div_ceil(8) } else { 1 }
        })
        .fold(0usize, usize::saturating_add);
    text.len()
        .div_ceil(BYTES_PER_TOKEN)
        .max(words.saturating_mul(13).div_ceil(10))
}

#[cfg(test)]
mod growth;
