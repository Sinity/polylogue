//! Text as search sees it. The full-text index (SQLite FTS5, `unicode61`
//! with `remove_diacritics 2`) folds case and accents and splits on
//! anything that is not a letter, a digit or a private-use character (icon
//! font glyphs belong to the word they touch). It does not fold letters with a
//! stroke, so `fold` maps those first, both when text is indexed and when a
//! query is written; `Łódź` is then found by `lodz`.
//!
//! `tokens` and `key` reproduce the tokenizer's view in Rust, for marking
//! matches in snippets and for turning a typed term into an FTS5 phrase.

use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;

/// Letters with a stroke mapped to their base letter, the one fold the
/// index tokenizer does not do itself. Everything else is left as written.
pub fn fold(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            'ß' => out.push_str("ss"),
            'ẞ' => out.push_str("SS"),
            'ł' => out.push('l'),
            'Ł' => out.push('L'),
            'ø' => out.push('o'),
            'Ø' => out.push('O'),
            'đ' => out.push('d'),
            'Đ' => out.push('D'),
            'ħ' => out.push('h'),
            'Ħ' => out.push('H'),
            'ı' => out.push('i'),
            'ŧ' => out.push('t'),
            'Ŧ' => out.push('T'),
            'ƀ' => out.push('b'),
            'Ƀ' => out.push('B'),
            'ɨ' => out.push('i'),
            'Ɨ' => out.push('I'),
            'ʉ' => out.push('u'),
            'Ʉ' => out.push('U'),
            'ƶ' => out.push('z'),
            'Ƶ' => out.push('Z'),
            'ƚ' => out.push('l'),
            'Ƚ' => out.push('L'),
            'ɉ' => out.push('j'),
            'Ɉ' => out.push('J'),
            'ɍ' => out.push('r'),
            'Ɍ' => out.push('R'),
            'ǥ' => out.push('g'),
            'Ǥ' => out.push('G'),
            _ => out.push(c),
        }
    }
    out
}

/// The comparison key of one token: stroke-folded, accents removed,
/// case-folded, as the index compares it. The index's tokenizer folds a
/// final sigma to sigma, which lower-casing alone leaves apart.
///
/// The index writer calls this for the command and path of every tool call,
/// and most are ASCII, where only the case can differ.
pub fn key(token: &str) -> String {
    if token.is_ascii() {
        return token.to_ascii_lowercase();
    }
    key_of_any(token)
}

/// [`key`] for text in any script.
fn key_of_any(token: &str) -> String {
    fold(token)
        .nfd()
        .filter(|c| !is_combining_mark(*c))
        .flat_map(char::to_lowercase)
        .map(|c| if c == 'ς' { 'σ' } else { c })
        .collect()
}

/// Whether the index tokenizer keeps `c` inside a token: a letter, a digit or
/// a private-use code point (its default token categories are L*, N* and Co).
fn is_token_char(c: char) -> bool {
    c.is_alphanumeric()
        || matches!(c, '\u{E000}'..='\u{F8FF}' | '\u{F0000}'..='\u{FFFFD}' | '\u{100000}'..='\u{10FFFD}')
}

/// The tokens of `text` with their byte ranges: maximal runs of letters,
/// digits and private-use characters (combining marks stay inside the run they
/// follow).
pub fn tokens(text: &str) -> Vec<(usize, usize)> {
    let mut out = vec![];
    let mut start = None;
    for (i, c) in text.char_indices() {
        let inside = is_token_char(c) || (start.is_some() && is_combining_mark(c));
        match (inside, start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                out.push((s, i));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        out.push((s, text.len()));
    }
    out
}

/// Whether `text` holds the words of `term` in order, as the index would
/// match the phrase: each token compared by its [`key`], and with `prefix`
/// the last one only by its start (`deploy*` matches `deployment`). `false`
/// when the term has no token.
pub fn has_words(text: &str, term: &str, prefix: bool) -> bool {
    let keys = |text: &str| -> Vec<String> {
        tokens(text)
            .into_iter()
            .map(|(start, end)| key(&text[start..end]))
            .collect()
    };
    let wanted = keys(term);
    let Some((last, before)) = wanted.split_last() else {
        return false;
    };
    let words = keys(text);
    words.windows(wanted.len()).any(|window| {
        let (word, others) = window.split_last().expect("a window of at least one word");
        others == before
            && if prefix {
                word.starts_with(last.as_str())
            } else {
                word == last
            }
    })
}

/// One typed search term as an FTS5 expression: its tokens as a phrase
/// (`weekday_offset()` becomes `"weekday offset"`), with a trailing `*`
/// kept as a prefix search on the last token. `None` when the term holds
/// no letter or digit, so there is nothing the index could match.
pub fn fts_phrase(term: &str) -> Option<String> {
    let prefix = term.ends_with('*');
    let folded = fold(term.trim_end_matches('*'));
    let words: Vec<&str> = tokens(&folded)
        .into_iter()
        .map(|(s, e)| &folded[s..e])
        .collect();
    if words.is_empty() {
        return None;
    }
    // Tokens hold only letters, digits, private-use characters and combining marks, so the phrase
    // needs no quote escaping.
    let mut phrase = format!("\"{}\"", words.join(" "));
    if prefix {
        phrase.push('*');
    }
    Some(phrase)
}

#[cfg(test)]
mod tests;
