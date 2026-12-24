//! Terminal text uses visible hexadecimal escapes before optional ANSI styling.
use std::fmt::{self, Write as _};
use std::io::{self, Write};

/// Preserve tabs and newlines; show C0, DEL, C1 and Unicode direction controls.
/// This is idempotent so already rendered terminal text can cross another text surface.
pub fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\n' | '\t' => out.push(c),
            '\u{00}'..='\u{1f}' | '\u{7f}'..='\u{9f}' => {
                write!(out, "\\x{:02x}", c as u32).expect("writing to a String");
            }
            c if is_direction_control(c) => {
                write!(out, "\\u{{{:04x}}}", c as u32).expect("writing to a String");
            }
            _ => out.push(c),
        }
    }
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
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if matches!(c, '\u{7f}'..='\u{9f}') || is_direction_control(c) {
            write!(out, "\\u{:04x}", c as u32).expect("writing to a String");
        } else {
            out.push(c);
        }
    }
    out
}

/// The daemon produces plain terminal text; only the displaying client adds styling.
pub(crate) fn line(out: &mut dyn Write, args: fmt::Arguments<'_>) -> io::Result<()> {
    writeln!(out, "{}", escape(&args.to_string()))
}

/// Add a fixed heading style after escaping at the displaying client.
pub fn heading(text: &str, color: bool) -> String {
    bold_first_line(&escape(text), color)
}

/// Style the first line of already escaped terminal text as the heading.
pub fn bold_first_line(escaped: &str, color: bool) -> String {
    if color {
        let (first, rest) = escaped.split_once('\n').unwrap_or((escaped, ""));
        format!("\x1b[1m{first}\x1b[0m\n{rest}")
    } else {
        escaped.to_owned()
    }
}

#[cfg(test)]
mod tests;
