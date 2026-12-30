//! SQL tokens shared by schema comparison and diagnostic redaction.

struct Token<'a> {
    text: &'a str,
    value: bool,
}

fn word(c: char) -> bool {
    c.is_alphanumeric() || c == '_' || c == '$'
}

fn scan(mut rest: &str) -> impl Iterator<Item = Token<'_>> {
    // The length of a quoted run, where a doubled quote stands for itself.
    let quoted = |text: &str, end: char| {
        let mut chars = text.char_indices().skip(1).peekable();
        while let Some((at, c)) = chars.next() {
            if c == end {
                if end != ']' && chars.peek().is_some_and(|(_, next)| *next == end) {
                    chars.next();
                } else {
                    return at + c.len_utf8();
                }
            }
        }
        text.len()
    };
    let span = |text: &str, of: &dyn Fn(char) -> bool| text.find(|c| !of(c)).unwrap_or(text.len());
    std::iter::from_fn(move || {
        loop {
            let first = rest.chars().next()?;
            let next = rest[first.len_utf8()..].chars().next();
            let (value, length) = match first {
                c if c.is_whitespace() => {
                    rest = &rest[c.len_utf8()..];
                    continue;
                }
                '-' if next == Some('-') => {
                    rest = &rest[rest.find('\n').unwrap_or(rest.len())..];
                    continue;
                }
                '/' if next == Some('*') => {
                    rest = &rest[rest[2..].find("*/").map_or(rest.len(), |at| at + 4)..];
                    continue;
                }
                '\'' => (true, quoted(rest, '\'')),
                'x' | 'X' if next == Some('\'') => (true, 1 + quoted(&rest[1..], '\'')),
                '"' | '`' | '[' => {
                    let length = quoted(rest, if first == '[' { ']' } else { first });
                    (false, length)
                }
                '?' | ':' | '@' | '$' => (true, 1 + span(&rest[1..], &|c| word(c) || c == ':')),
                c if c.is_ascii_digit()
                    || (c == '.' && next.is_some_and(|c| c.is_ascii_digit())) =>
                {
                    let mut length = span(rest, &|c| word(c) || c == '.');
                    // A signed exponent; `0x1e` has none.
                    if rest[..length].ends_with(['e', 'E'])
                        && !rest.starts_with("0x")
                        && !rest.starts_with("0X")
                        && rest[length..].starts_with(['+', '-'])
                    {
                        length += 1 + span(&rest[length + 1..], &|c| c.is_ascii_digit());
                    }
                    (true, length)
                }
                c if word(c) => {
                    let length = span(rest, &word);
                    (false, length)
                }
                c => (false, c.len_utf8()),
            };
            let (text, tail) = rest.split_at(length);
            rest = tail;
            return Some(Token { text, value });
        }
    })
}

/// Tokens for comparing schema definitions. Keep exact values and quoted
/// names, including spaces, escaped quotes and apparent comment markers.
/// Only use with schema SQL. Diagnostics must use [`normalized`].
pub fn schema_tokens(sql: &str) -> impl Iterator<Item = &str> {
    scan(sql).map(|token| token.text)
}

/// SQL with every literal and parameter as `?`, a list of them as one, no
/// comments and even spacing. Quoted names stay as they are.
pub fn normalized(sql: &str) -> String {
    // Keep literal replacements static and borrow other tokens until rendering.
    let mut tokens: Vec<&str> = Vec::new();
    for token in scan(sql) {
        tokens.push(if token.value { "?" } else { token.text });
        // `?,?` is `?`, and `(?),(?)` is `(?)`.
        for list in [["?"].as_slice(), &["(", "?", ")"]] {
            let n = list.len();
            if tokens.len() > 2 * n {
                let tail = &tokens[tokens.len() - 2 * n - 1..];
                if tail[..n] == *list && tail[n] == "," && tail[n + 1..] == *list {
                    tokens.truncate(tokens.len() - n - 1);
                }
            }
        }
    }
    let wordy = |c: Option<char>| c.is_some_and(|c| word(c) || matches!(c, '?' | '"' | '`' | '['));
    let mut text = String::new();
    for token in tokens {
        if wordy(token.chars().next())
            && (wordy(text.chars().last()) || text.ends_with([',', ')', ']', '*']))
        {
            text.push(' ');
        }
        text.push_str(token);
    }
    text
}

#[cfg(test)]
mod tests;
