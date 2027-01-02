//! Pure layout and streaming encoders over projected read records.
//! The service selects records and prepares relationships; this crate never
//! reads sources, probes a terminal, or changes archived text.
//!
//! The service selects the shown `bundle::Record` values, calls
//! `model::read::project_record`, and supplies `LayoutFacts`.
//! `layout_record` lays one record out as `ReadItem` values;
//! `visit_source_block` and `visit_document_root` emit a block's or a
//! document root's items to a callback. Selection, source access, context
//! membership, grants and tool relationship lookup belong to the service and
//! store.
//!
//! `Encoder` writes a header, items and footer incrementally to a caller-owned
//! `Write` sink. Terminal, Markdown, HTML, JSON and JSONL consume the same
//! items. There are no filesystem, environment, clock or terminal probes. A
//! full export releases each source record after writing it. JSON bundle
//! records pass directly to the bundle writer; layout substitutions never
//! become source records.
//!
//! `PageBuilder` holds one bounded page. `push_at` receives the
//! record reference and item ordinal separately from the item's displayed
//! source, because a paired tool call can originate outside the current record.
//! Its `ItemPlace` is the next unread item or Unicode character position. The
//! service seals that position with the selection, options and source revision,
//! and constructs every `ReadyCall` through the command table.
//!
//! Transcript text splits at Unicode scalar positions in the original text.
//! In the formats a person reads, a tool call, thinking or a stored record
//! splits in its text too, under its own heading. Other items split in their
//! complete, control-safe JSON encoding. Every form carries that encoding's
//! digest. The indexed entry supplies one charge
//! for its whole layout. A row item or authored slot has its own charge.
//! `finish_with` fits the entire compact `ReadPage`, including snapshot and
//! signed calls, after numbering rows in reading order. Only the unanchored
//! edge can move. A zero-token read advances one scalar or one accessible
//! empty item, or fails explicitly if even that cannot fit.
//!
//! Expanded tool output keeps its first and last N lines (`--show tools:N`,
//! 100 by default), with counts for the omitted middle. A line over 4,000
//! characters is bounded by kept ends. `--show tools:full` keeps the complete
//! value. The source record always keeps the complete result.
//! Availability, annotations, context omissions, branches and alternates keep
//! typed value states instead of inventing zero or success.
//!
//! Web routes embed `html::document` in the common `web_shell::Frame`.
//! Standalone HTML exports embed the same shared visual tokens, use system
//! fonts and contain no scripts. Archived Markdown has raw HTML disabled and
//! checked link schemes. Store-prepared image bytes are verified against the
//! stored blob hash; only supported raster MIME types within the configured
//! limit are embedded. SVG and HTML remain links. Multiple tool-result
//! attachments have separate prepared data keyed by source reference,
//! original block ordinal and attachment position.
pub mod commands;
pub mod csv;
mod encode;
pub mod html;
mod layout;
mod live;
pub mod measures;
mod note;
pub mod pager;
pub mod ready;
pub mod results;
pub mod schema;
pub mod terminal;
pub mod web;
pub use encode::{
    ARCHIVE_NOTICE, Citations, EncodeOptions, Encoder, Quotation, encode_document, json_bytes,
};
#[cfg(test)]
use layout::visit_record;
pub use layout::{layout_record, visit_document_root, visit_source_block};
pub use polylogue_model::read::{Format, ReadError};

/// The finest unit a duration is shown in ([`duration`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DurationUnit {
    /// Ages and waits in status and live listings: `45s`, `7m`, `3h 12m`.
    Minute,
    /// What a call or a run took: `850ms`, `12s`, `3m 43s`.
    Second,
}

/// A duration as a person reads it: its largest unit and, when it is not
/// zero, the next one, down to `finest` (`2d 4h`, `3h 12m`, `3m 43s`). A
/// duration shorter than `finest` is shown in the next finer unit alone
/// (`45s` at minutes, `850ms` at seconds). Every unit is floored, so a
/// duration is never overstated.
pub fn duration(ms: u64, finest: DurationUnit) -> String {
    const UNITS: [(u64, &str); 5] = [
        (86_400_000, "d"),
        (3_600_000, "h"),
        (60_000, "m"),
        (1_000, "s"),
        (1, "ms"),
    ];
    let finest = match finest {
        DurationUnit::Minute => 2,
        DurationUnit::Second => 3,
    };
    let major = UNITS[..=finest]
        .iter()
        .position(|(size, _)| ms >= *size)
        .unwrap_or(finest + 1);
    let (size, name) = UNITS[major];
    let count = ms / size;
    match UNITS.get(major + 1).filter(|_| major < finest) {
        Some((minor_size, minor_name)) if ms % size / minor_size > 0 => {
            format!("{count}{name} {}{minor_name}", ms % size / minor_size)
        }
        _ => format!("{count}{name}"),
    }
}

/// Bytes in binary units.
pub fn size(n: u64) -> String {
    const UNITS: [&str; 5] = ["KiB", "MiB", "GiB", "TiB", "PiB"];
    if n < 1024 {
        return format!("{n} B");
    }
    let mut value = n as f64 / 1024.;
    let mut unit = 0;
    while value >= 1024. && unit + 1 < UNITS.len() {
        value /= 1024.;
        unit += 1;
    }
    format!("{value:.1} {}", UNITS[unit])
}

/// Colour sequences occupy no cells, even across writes.
#[derive(Clone, Copy, Default)]
struct LineWidth {
    cells: usize,
    in_sequence: bool,
}

impl LineWidth {
    fn push(&mut self, c: char) -> usize {
        use unicode_width::UnicodeWidthChar;
        if self.in_sequence {
            self.in_sequence = c != 'm';
        } else if c == '\x1b' {
            self.in_sequence = true;
        } else {
            self.cells += c.width().unwrap_or(0);
        }
        self.cells
    }
}

/// Display rows occupied by successive writes, counting a final unterminated
/// line but no extra row after a newline.
pub struct ScreenRows {
    columns: usize,
    complete: usize,
    line: Option<LineWidth>,
    partial: Vec<u8>,
}

impl ScreenRows {
    pub fn new(columns: usize) -> Self {
        Self {
            columns: columns.max(1),
            complete: 0,
            line: None,
            partial: Vec::new(),
        }
    }

    fn text(&mut self, text: &str) {
        for c in text.chars() {
            let line = self.line.get_or_insert_default();
            if c == '\n' {
                self.complete += line.cells.div_ceil(self.columns).max(1);
                self.line = None;
            } else {
                line.push(c);
            }
        }
    }

    fn consume(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            match std::str::from_utf8(input) {
                Ok(text) => {
                    self.text(text);
                    break;
                }
                Err(error) => {
                    let (valid, rest) = input.split_at(error.valid_up_to());
                    self.text(std::str::from_utf8(valid).expect("valid prefix"));
                    let Some(len) = error.error_len() else {
                        self.partial.extend_from_slice(rest);
                        break;
                    };
                    self.text("\u{fffd}");
                    input = &rest[len..];
                }
            }
        }
    }

    /// Count invalid UTF-8 as replacement characters, as for a lossy decode
    /// of the whole buffer. Only an incomplete last scalar can change later.
    pub fn push(&mut self, mut bytes: &[u8]) -> usize {
        // Finish a split scalar without copying the rest of a large write.
        while !self.partial.is_empty() && !bytes.is_empty() {
            let mut prefix = std::mem::take(&mut self.partial);
            prefix.push(bytes[0]);
            bytes = &bytes[1..];
            self.consume(&prefix);
        }
        self.consume(bytes);
        let mut line = self.line;
        if !self.partial.is_empty() {
            line.get_or_insert_default().push('\u{fffd}');
        }
        self.complete + line.map_or(0, |l| l.cells.div_ceil(self.columns).max(1))
    }
}

/// `text` cut to `cells` display cells. Colour sequences are kept and take
/// no cells. With `ellipsis`, a cut text ends in `…` inside the width; a
/// cut text that held colours ends by resetting them.
pub fn cut(text: &str, cells: usize, ellipsis: bool) -> String {
    let room = cells.saturating_sub(usize::from(ellipsis));
    let mut used = 0;
    let mut widths = results::display_clusters(text).map(|(at, width)| {
        used += width;
        (at, used)
    });
    let Some((at, used)) = widths.find(|&(_, used)| used > room) else {
        return text.to_owned();
    };
    // A final cell only needs to make way for an ellipsis if more follows.
    if used <= cells && !widths.any(|(_, used)| used > cells) {
        return text.to_owned();
    }
    let mut out = text[..at].to_owned();
    if ellipsis && cells > 0 {
        out.push('…');
    }
    if out.contains('\x1b') {
        out.push_str("\x1b[0m");
    }
    out
}

/// A count as a person reads it: every digit with thousands separators
/// below a million (`999,999`), then two decimals (`1.23M`, `4.50B`).
pub fn count_words(n: u64) -> String {
    match n {
        0..1_000_000 => exact_count(n),
        1_000_000..1_000_000_000 => format!("{:.2}M", n as f64 / 1e6),
        _ => format!("{:.2}B", n as f64 / 1e9),
    }
}

/// `n` in full with thousands separators: for counts read against a limit,
/// where rounding (199,996,000 as `200.00M`) would show a limit reached.
pub fn exact_count(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

pub use polylogue_model::command::shell_quote;
#[cfg(test)]
mod tests;
