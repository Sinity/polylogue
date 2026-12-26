//! Terminal text uses visible hexadecimal escapes before optional ANSI styling.
use std::fmt::{self, Write as _};
use std::io::{self, Write};

/// Controls and direction marks cannot appear literally in a completion.
pub fn is_control(c: char) -> bool {
    c.is_control() || is_direction_control(c)
}

/// Preserve tabs and newlines; show C0, DEL, C1 and Unicode direction controls.
/// This is idempotent so already rendered terminal text can cross another text surface.
pub fn escape(text: &str) -> String {
    escaped(text, false)
}

/// A field displayed on one line, with tabs and newlines visible too.
pub fn inline(text: &str) -> String {
    escaped(text, true)
}

fn escaped(text: &str, inline: bool) -> String {
    let mut out = String::with_capacity(text.len());
    let mut start = 0;
    for (at, c) in text.char_indices() {
        if !is_control(c) || (!inline && matches!(c, '\n' | '\t')) {
            continue;
        }
        out.push_str(&text[start..at]);
        match c {
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => write!(out, "\\x{:02x}", c as u32).expect("writing to a String"),
            _ => write!(out, "\\u{{{:04x}}}", c as u32).expect("writing to a String"),
        }
        start = at + c.len_utf8();
    }
    out.push_str(&text[start..]);
    out
}

/// The Unicode marks, embeddings, overrides and isolates that change the
/// direction text is displayed in.
fn is_direction_control(c: char) -> bool {
    matches!(
        c,
        '\u{061c}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}'
    )
}

/// Serialized JSON stays valid and round trips controls even when shown on a terminal.
pub fn json(value: &impl serde::Serialize, pretty: bool) -> String {
    let text = if pretty {
        serde_json::to_string_pretty(value)
    } else {
        serde_json::to_string(value)
    }
    .expect("JSON values serialize");
    let Some(at) = text.find(json_control) else {
        return text;
    };
    let mut out = Vec::with_capacity(text.len());
    out.extend_from_slice(&text.as_bytes()[..at]);
    write_json_fragment(&mut out, &text[at..]).expect("writing to a Vec");
    String::from_utf8(out).expect("JSON is UTF-8")
}

// The JSON serializer already escaped C0 characters.
fn json_control(c: char) -> bool {
    c >= '\u{7f}' && is_control(c)
}

pub(crate) fn write_json_fragment(
    writer: &mut (impl Write + ?Sized),
    fragment: &str,
) -> io::Result<()> {
    let mut start = 0;
    for (at, c) in fragment.char_indices() {
        if json_control(c) {
            writer.write_all(&fragment.as_bytes()[start..at])?;
            write!(writer, "\\u{:04x}", c as u32)?;
            start = at + c.len_utf8();
        }
    }
    writer.write_all(&fragment.as_bytes()[start..])
}

/// The daemon produces plain terminal text; only the displaying client adds styling.
pub(crate) fn line(out: &mut dyn Write, args: fmt::Arguments<'_>) -> io::Result<()> {
    writeln!(out, "{}", escape(&args.to_string()))
}

/// Add a fixed heading style after escaping at the displaying client.
pub fn heading(text: &str, color: bool) -> String {
    let mut heading = title(text, color);
    if color && !text.contains('\n') {
        heading.push('\n');
    }
    heading
}

/// A document supplies its own newline after the title.
pub(crate) fn title(text: &str, color: bool) -> String {
    let mut escaped = escape(text);
    if color {
        let end = escaped.find('\n').unwrap_or(escaped.len());
        escaped.insert_str(end, "\x1b[0m");
        escaped.insert_str(0, "\x1b[1m");
    }
    escaped
}

#[cfg(test)]
mod tests;
