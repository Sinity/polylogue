//! SQL text that may leave the process it ran in.

/// SQL with every literal and parameter as `?`, a list of them as one, no
/// comments and even spacing. Quoted names stay as they are.
pub fn normalized(sql: &str) -> String {
    let mut tokens: Vec<String> = Vec::new();
    let mut rest = sql;
    let word = |c: char| c.is_alphanumeric() || c == '_' || c == '$';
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
    while let Some(first) = rest.chars().next() {
        let next = rest[first.len_utf8()..].chars().next();
        let (token, length) = match first {
            c if c.is_whitespace() => (None, c.len_utf8()),
            '-' if next == Some('-') => (None, rest.find('\n').unwrap_or(rest.len())),
            '/' if next == Some('*') => {
                (None, rest[2..].find("*/").map_or(rest.len(), |at| at + 4))
            }
            '\'' => (Some("?".to_owned()), quoted(rest, '\'')),
            'x' | 'X' if next == Some('\'') => (Some("?".to_owned()), 1 + quoted(&rest[1..], '\'')),
            '"' | '`' | '[' => {
                let length = quoted(rest, if first == '[' { ']' } else { first });
                (Some(rest[..length].to_owned()), length)
            }
            '?' | ':' | '@' | '$' => (
                Some("?".to_owned()),
                1 + span(&rest[1..], &|c| word(c) || c == ':'),
            ),
            c if c.is_ascii_digit() || (c == '.' && next.is_some_and(|c| c.is_ascii_digit())) => {
                let mut length = span(rest, &|c| word(c) || c == '.');
                // A signed exponent; `0x1e` has none.
                if rest[..length].ends_with(['e', 'E'])
                    && !rest.starts_with("0x")
                    && !rest.starts_with("0X")
                    && rest[length..].starts_with(['+', '-'])
                {
                    length += 1 + span(&rest[length + 1..], &|c| c.is_ascii_digit());
                }
                (Some("?".to_owned()), length)
            }
            c if word(c) => {
                let length = span(rest, &word);
                (Some(rest[..length].to_owned()), length)
            }
            c => (Some(c.to_string()), c.len_utf8()),
        };
        rest = &rest[length..];
        let Some(token) = token else { continue };
        tokens.push(token);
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
        text.push_str(&token);
    }
    text
}

#[cfg(test)]
mod tests;
