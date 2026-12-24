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
mod encode;
pub mod html;
mod layout;
pub mod measures;
mod note;
pub mod pager;
pub mod ready;
pub mod results;
pub mod schema;
pub mod terminal;
pub mod web;
pub use encode::{ARCHIVE_NOTICE, EncodeOptions, Encoder, encode_document, json_bytes};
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

/// The display cells of `text`; colour sequences take none.
fn width(text: &str) -> usize {
    use unicode_width::UnicodeWidthChar;
    let mut cells = 0;
    let mut in_sequence = false;
    for c in text.chars() {
        match (in_sequence, c) {
            (false, '\x1b') => in_sequence = true,
            (true, 'm') => in_sequence = false,
            (true, _) => {}
            (false, c) => cells += c.width().unwrap_or(0),
        }
    }
    cells
}

/// How many rows `text` takes on a screen of `columns`, long lines wrapped.
pub fn screen_rows(text: &str, columns: usize) -> usize {
    text.lines()
        .map(|line| width(line).div_ceil(columns.max(1)).max(1))
        .sum()
}

/// `text` cut to `cells` display cells. Colour sequences are kept and take
/// no cells. With `ellipsis`, a cut text ends in `…` inside the width; a
/// cut text that held colours ends by resetting them.
pub fn cut(text: &str, cells: usize, ellipsis: bool) -> String {
    use unicode_width::UnicodeWidthChar;
    if width(text) <= cells {
        return text.to_owned();
    }
    let room = cells.saturating_sub(usize::from(ellipsis));
    let (mut out, mut used, mut coloured) = (String::new(), 0, false);
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            coloured = true;
            out.push(c);
            for c in chars.by_ref() {
                out.push(c);
                if c == 'm' {
                    break;
                }
            }
            continue;
        }
        let width = c.width().unwrap_or(0);
        if used + width > room {
            break;
        }
        out.push(c);
        used += width;
    }
    if ellipsis && cells > 0 {
        out.push('…');
    }
    if coloured {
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
