//! A query's answer as a terminal table or an HTML table: rows, groups and
//! summaries alike, each text hit with its snippet (matches in bold on a
//! terminal, `<mark>` in HTML), then notes and the `--why` breakdown of an
//! empty result. The count and the calls that page on are the answer's.

pub mod conversation;
use crate::{Format, html::escape};
use conversation::Conversation;
use polylogue_model::price::UNPRICED_BESIDE;
use serde_json::Value;
use std::io::{self, Write};

/// A CLI listing. Only a terminal that will remember the rows supplies a width.
pub fn listing(
    data: &Value,
    color: bool,
    width: Option<usize>,
    out: &mut dyn Write,
) -> io::Result<()> {
    ordered_listing(data, color, width, &[], out)
}

/// A promoted hit retains the ordinal from the unmodified query page.
pub fn ordered_listing(
    data: &Value,
    color: bool,
    width: Option<usize>,
    order: &[usize],
    out: &mut dyn Write,
) -> io::Result<()> {
    render_table(
        data,
        Format::Terminal,
        out,
        false,
        color,
        RowLabels::Cli(width, order),
        &[],
    )
}

/// The table for a reader without row numbers (a model over MCP): a row
/// whose cells do not already show its reference starts with it, as it is
/// written in a later call.
pub fn referenced(data: &Value, out: &mut dyn Write) -> io::Result<()> {
    render_table(
        data,
        Format::Terminal,
        out,
        false,
        false,
        RowLabels::References,
        &[],
    )
}

/// What starts each row of a terminal table.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RowLabels<'a> {
    /// A width means this terminal remembers `@N`. Pipes use full references.
    Cli(Option<usize>, &'a [usize]),
    /// The row's reference, where its cells do not already show it.
    References,
}

/// The rows as HTML, then the count, the notes and the `--why` breakdown.
/// Rows found by their text are a list of hits, each with its passage; any
/// other rows are a table. A cell of a column that holds references links
/// to the web reader's page for it. `counted` leaves the count line out,
/// for a page whose heading gives [`summary`].
/// The view has already rendered the envelope's notes above the table.
pub fn linked_html(
    data: &Value,
    out: &mut dyn Write,
    counted: bool,
    shown_notes: &[String],
) -> io::Result<()> {
    render_table(
        data,
        Format::Html,
        out,
        counted,
        false,
        RowLabels::References,
        shown_notes,
    )
}

/// What a listing shows of what matched, in its unit's name: `4 sessions`,
/// `50 of 120 messages`, `no sessions`.
pub fn summary(data: &Value) -> String {
    let things = data["unit"].as_str().unwrap_or("rows");
    let count = data["count"].as_u64();
    let shown = data["rows"].as_array().map_or(0, Vec::len);
    let incomplete = data["incomplete"]
        .as_array()
        .is_some_and(|parts| !parts.is_empty());
    // Units are named in the plural.
    let named = |count: u64| match count {
        1 => things.strip_suffix('s').unwrap_or(things),
        _ => things,
    };
    // A page past the first says which rows it holds.
    let first = data["offset"].as_u64().unwrap_or(0) + 1;
    let last = first - 1 + shown as u64;
    match count {
        Some(count) if first > 1 && shown > 0 => format!("{things} {first}–{last} of {count}"),
        None if first > 1 && shown > 0 => format!("{things} {first}–{last}; count deferred"),
        Some(0) if !incomplete => format!("no {things}"),
        Some(count) if shown as u64 == count => format!("{count} {}", named(count)),
        Some(count) => format!("{shown} of {count} {things}"),
        None => format!("{shown} {things} shown; count deferred"),
    }
}

/// The web reader's page for a cell of a column that holds references.
fn cell_url(reference: &str, value: &Value) -> Option<String> {
    use web_shell::encode_url_component as encoded;
    let id = value.as_str()?;
    let url = match reference {
        "session" => format!("/s/{}", encoded(id)),
        "document" => format!("/d/{}", encoded(id)),
        "message" => format!("/m/{}", encoded(id)),
        "annotation" => format!("/a/{}", encoded(id)),
        kind => crate::html::reference_url(&format!("{kind}:{id}"))?,
    };
    crate::html::safe_url(&url).then_some(url)
}

fn columns_named(data: &Value, name: &str) -> bool {
    data["columns"]
        .as_array()
        .is_some_and(|columns| columns.iter().any(|column| column["name"] == name))
}

/// Whether a sum of costs leaves out a response or a session of a tree,
/// by the counts beside it.
fn is_lower_bound(row: &Value, column: &str) -> bool {
    column.strip_prefix("sum_").is_some_and(|field| {
        ["unpriced", "partial"].iter().any(|count| {
            row[format!("{count}_{field}")]
                .as_u64()
                .is_some_and(|count| count > 0)
        })
    })
}

/// `format` is `Terminal` or `Html`; `counted` leaves out the HTML count line.
fn render_table(
    data: &Value,
    format: Format,
    out: &mut dyn Write,
    counted: bool,
    color: bool,
    labels: RowLabels<'_>,
    shown_notes: &[String],
) -> io::Result<()> {
    let described: Vec<(String, &str)> = data["columns"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|c| {
            let name = c["name"].as_str()?;
            Some((name.to_owned(), c["kind"].as_str().unwrap_or_default()))
        })
        .collect();
    let rows: Vec<&Value> = data["rows"].as_array().into_iter().flatten().collect();
    // The count of responses a cost leaves out is part of that cost's cell.
    let (described, left_out): (Vec<_>, Vec<_>) = described.into_iter().partition(|(name, _)| {
        !UNPRICED_BESIDE
            .iter()
            .any(|(cost, count)| count == name && columns_named(data, cost))
    });
    let left_out = |row: &Value, cost: &str| {
        UNPRICED_BESIDE
            .iter()
            .find(|(name, _)| *name == cost)
            .filter(|(_, count)| left_out.iter().any(|(name, _)| name == count))
            .and_then(|(_, count)| row[*count].as_u64())
            .filter(|count| *count > 0)
    };
    let columns: Vec<String> = described.iter().map(|(name, _)| name.clone()).collect();
    let references = data["references"]
        .as_array()
        .filter(|refs| refs.len() == rows.len());
    // A group or an explicit projection remains a table. Only ordinary
    // session pages with their own native targets have this presentation.
    let conversations = data["unit"] == "sessions"
        && !rows.is_empty()
        && columns
            .iter()
            .map(String::as_str)
            .filter(|name| *name != "rank" && !(format == Format::Html && *name == "messages"))
            .eq([
                "id",
                "origin",
                "kind",
                "title",
                "started",
                "last_active",
                "cwd",
                "repo",
            ])
        && references.is_some_and(|refs| refs.iter().all(|r| session_id(r).is_some()))
        && rows.iter().all(|row| row.is_object());
    let row_cells = |(n, &r): (usize, &&Value)| {
        let mut cells: Vec<String> = described
            .iter()
            .map(|(c, kind)| {
                let value = &r[c.as_str()];
                if let ("money", Value::Number(n)) = (*kind, value)
                    && let Some(text) = polylogue_model::money::nusd_from_usd(&n.to_string())
                        .map(polylogue_model::money::usd_display)
                {
                    match left_out(r, c) {
                        Some(unpriced) => format!("≥ {text} ({unpriced} unpriced)"),
                        None if is_lower_bound(r, c) => format!("≥ {text}"),
                        None => text,
                    }
                } else if let (Some(unit), Value::Number(_)) = (duration_unit(kind), value) {
                    // A duration keeps its unit: milliseconds and seconds
                    // are both plain numbers in the reply.
                    format!("{} {unit}", cell(value))
                } else if format == Format::Terminal {
                    terminal_cell(value)
                } else {
                    cell(value)
                }
            })
            .collect();
        if !matches!(labels, RowLabels::Cli(None, _))
            && let Some(label) = data["short_references"][n].as_str()
            && let Some(session) = references.and_then(|refs| session_id(&refs[n]))
        {
            for (at, (name, _)) in described.iter().enumerate() {
                if data["columns"][at]["reference"] == "session" && r[name.as_str()] == session {
                    cells[at] = if format == Format::Terminal {
                        crate::terminal::escape(label)
                    } else {
                        label.to_owned()
                    };
                }
            }
        }
        cells
    };
    let cell_rows = || rows.iter().enumerate().map(row_cells);
    if format == Format::Html {
        if !rows.is_empty() {
            html(
                data,
                &columns,
                &cell_rows().collect::<Vec<_>>(),
                &rows,
                conversations,
                out,
            )?;
        }
    } else if let RowLabels::Cli(width, order) = labels {
        let starts: Option<Vec<String>> = match width {
            Some(_) => references
                .is_some_and(|refs| refs.iter().all(Value::is_string))
                .then(|| {
                    (0..rows.len())
                        .map(|n| format!("@{}", order.get(n).copied().unwrap_or(n) + 1))
                        .collect()
                }),
            None => references
                .and_then(|refs| refs.iter().map(|r| r.as_str().map(str::to_owned)).collect()),
        };
        if conversations && let Some(keys) = &starts {
            for (row, key) in rows.iter().zip(keys) {
                let conversation = Conversation::from_row(row.as_object().expect("session row"));
                let key = crate::terminal::inline(key);
                if let Some(width) = width {
                    let room = width.saturating_sub(display_width(&key) + 2);
                    writeln!(out, "{key}  {}", conversation.compact(room))?;
                } else {
                    writeln!(
                        out,
                        "{key}  {}",
                        crate::terminal::inline(conversation.title)
                    )?;
                    writeln!(
                        out,
                        "  {}  {}",
                        crate::terminal::inline(conversation.activity.unwrap_or("undated")),
                        crate::terminal::inline(&conversation.context())
                    )?;
                }
                let (open, close) = if color {
                    ("\x1b[1m", "\x1b[0m")
                } else {
                    ("", "")
                };
                if let Some(snippet) = marked(&row["snippet"], open, close, crate::terminal::inline)
                {
                    for line in wrap_text(
                        &snippet,
                        width.map_or(usize::MAX, |w| w.saturating_sub(4).max(1)),
                    ) {
                        writeln!(out, "    {line}")?;
                    }
                }
                attached(row, out, "    ")?;
            }
            return footer(data, format, out, counted, shown_notes);
        }
        let tools = data["unit"] == "tool_calls";
        let mut widths: Vec<_> = columns
            .iter()
            .map(|name| display_width(&crate::terminal::escape(name)))
            .collect();
        let prefix = starts.as_ref().map_or(0, |labels| {
            labels.iter().map(|l| display_width(l)).max().unwrap_or(0) + 2
        });
        let separators = 2 * columns.len().saturating_sub(1);
        let limit = width.unwrap_or(100);
        // Hits and tools are records from the start. Abandon the table as
        // soon as one row makes its columns wider than the available space.
        let mut table = Vec::new();
        if !tools && !has_snippets(&rows) {
            for cells in cell_rows() {
                for (col, value) in widths.iter_mut().zip(&cells) {
                    *col = (*col).max(display_width(value));
                }
                if prefix + widths.iter().sum::<usize>() + separators > limit {
                    break;
                }
                table.push(cells);
            }
        }
        if table.len() == rows.len() {
            terminal(
                &columns,
                &table,
                &rows,
                out,
                color,
                starts.as_deref(),
                &widths,
            )?;
        } else {
            drop(table);
            for (n, (row, cells)) in rows.iter().zip(cell_rows()).enumerate() {
                let number = starts
                    .as_ref()
                    .filter(|_| width.is_some())
                    .map(|labels| &labels[n]);
                let reference = references
                    .and_then(|refs| refs[n].as_str())
                    .filter(|_| tools || number.is_none());
                let mut parts = Vec::new();
                if let Some(number) = number {
                    parts.push(number.clone());
                }
                let (open, close) = if color {
                    ("\x1b[1m", "\x1b[0m")
                } else {
                    ("", "")
                };
                if let Some(hit) = marked(&row["snippet"], open, close, crate::terminal::escape) {
                    parts.push(hit);
                }
                let priority: &[&str] = if tools {
                    &["tool", "command", "outcome", "exit_code"]
                } else {
                    &["title"]
                };
                for &key in priority {
                    if let Some(i) = columns.iter().position(|name| name == key) {
                        let value = &cells[i];
                        parts.push(if key == "exit_code" {
                            format!("exit {value}")
                        } else {
                            value.clone()
                        });
                    }
                }
                if let Some(reference) = reference {
                    parts.push(crate::terminal::escape(reference));
                }
                for (key, value) in columns.iter().zip(&cells) {
                    let repeats_id = key == "id"
                        && reference.is_some_and(|r| {
                            r == value.as_str()
                                || r.split_once(':')
                                    .is_some_and(|(_, id)| id == value.as_str())
                        });
                    if priority.contains(&key.as_str()) || repeats_id {
                        continue;
                    }
                    parts.push(format!("{}={value}", crate::terminal::escape(key)));
                }
                write_fields(out, &parts, width)?;
                attached(row, out, "    ")?;
            }
        }
    } else {
        let cells = cell_rows().collect::<Vec<_>>();
        let starts = row_references(data, &cells);
        let widths = columns
            .iter()
            .enumerate()
            .map(|(i, name)| {
                cells
                    .iter()
                    .map(|row| display_width(&row[i]))
                    .fold(display_width(&crate::terminal::escape(name)), usize::max)
            })
            .collect::<Vec<_>>();
        terminal(
            &columns,
            &cells,
            &rows,
            out,
            color,
            starts.as_deref(),
            &widths,
        )?;
    }
    footer(data, format, out, counted, shown_notes)
}

/// Grapheme boundaries safe for a terminal line break. The only control
/// sequences in these escaped fields are the renderer's own SGR marks.
pub(crate) fn display_clusters(text: &str) -> impl Iterator<Item = (usize, usize)> + '_ {
    use unicode_segmentation::UnicodeSegmentation;
    use unicode_width::UnicodeWidthStr;
    let mut in_mark = false;
    text.grapheme_indices(true)
        .filter_map(move |(offset, cluster)| {
            if in_mark || cluster == "\x1b" {
                in_mark = cluster != "m";
                None
            } else {
                Some((offset, cluster.width()))
            }
        })
}

pub fn display_width(text: &str) -> usize {
    if text.is_ascii() && !text.contains('\x1b') {
        return text.len();
    }
    display_clusters(text).map(|(_, width)| width).sum()
}

/// Break a terminal paragraph at spaces, or between graphemes for
/// unbroken paths. ANSI styling does not consume columns.
pub fn wrap_text(text: &str, width: usize) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut rest = text;
    let width = width.max(2);
    loop {
        let mut used = 0;
        let mut space = None;
        let mut split = None;
        for (at, cells) in display_clusters(rest) {
            if used > 0 && rest[at..].starts_with(' ') {
                space = Some(at);
            }
            used += cells;
            if used > width {
                split = Some(space.unwrap_or(at));
                break;
            }
        }
        let Some(at) = split else {
            lines.push(rest);
            return lines;
        };
        lines.push(&rest[..at]);
        rest = rest[at..].trim_start_matches(' ');
    }
}

/// Move a field together when possible. A shell continuation keeps a long
/// reference usable by copy and paste. Redirected fields stay intact.
fn write_fields(out: &mut dyn Write, fields: &[String], width: Option<usize>) -> io::Result<()> {
    let limit = width.unwrap_or(100);
    let mut used = 0;
    for (i, field) in fields.iter().enumerate() {
        let size = display_width(field);
        if i > 0 {
            if used + 2 + size > limit {
                write!(out, "\n  ")?;
                used = 0;
            } else {
                write!(out, "  ")?;
            }
            used += 2;
        }
        if width.is_none() || used + size <= limit {
            write!(out, "{field}")?;
            used += size;
            continue;
        }
        let mut start = 0;
        for (at, cells) in display_clusters(field) {
            if used + cells >= limit && at > start && used > 0 {
                writeln!(out, "{}\\", &field[start..at])?;
                start = at;
                used = 0;
            }
            used += cells;
        }
        write!(out, "{}", &field[start..])?;
    }
    writeln!(out)
}

/// Each row's reference as a later call writes it (a session's short
/// reference, any other row's whole reference), or none when every row's
/// cells already show it or the rows have no references.
fn row_references(data: &Value, cells: &[Vec<String>]) -> Option<Vec<String>> {
    let shown = data["short_references"]
        .as_array()
        .or_else(|| data["references"].as_array())
        .filter(|refs| refs.len() == cells.len())?;
    let labels: Vec<String> = shown
        .iter()
        .map(|label| label.as_str().map(str::to_owned))
        .collect::<Option<_>>()?;
    let missing = labels
        .iter()
        .zip(cells)
        .any(|(label, row)| !row.iter().any(|cell| cell == label));
    missing.then_some(labels)
}

/// The unit a duration column's numbers are in, by its kind.
fn duration_unit(kind: &str) -> Option<&'static str> {
    match kind {
        "duration" => Some("ms"),
        "duration_seconds" => Some("s"),
        _ => None,
    }
}

fn cell(v: &Value) -> String {
    match v {
        Value::Null => "–".into(),
        Value::String(s) => one_line(s),
        Value::Array(items) if items.len() == 1 => "[1 row]".into(),
        Value::Array(items) => format!("[{} rows]", items.len()),
        Value::Number(n) => match n.as_f64() {
            Some(f) if n.is_f64() => {
                let s = format!("{f:.4}");
                s.trim_end_matches('0').trim_end_matches('.').to_owned()
            }
            _ => n.to_string(),
        },
        other => other.to_string(),
    }
}

fn terminal_cell(value: &Value) -> String {
    match value.as_str() {
        Some(text) => one_line(&crate::terminal::escape(text)),
        None => crate::terminal::escape(&cell(value)),
    }
}

fn one_line(s: &str) -> String {
    let mut line = String::with_capacity(s.len());
    for word in s.split_whitespace() {
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(word);
    }
    line
}

/// Whether any row carries a text-hit snippet: Markdown and HTML tables add
/// the snippet column together.
fn has_snippets(rows: &[&Value]) -> bool {
    rows.iter().any(|r| r["snippet"].is_object())
}

/// The snippet with its marks (character ranges) wrapped by `open`/`close`.
fn marked(snippet: &Value, open: &str, close: &str, escape: fn(&str) -> String) -> Option<String> {
    let text = snippet["text"].as_str()?;
    let length = text.chars().count();
    let mut marks: Vec<(usize, usize)> = snippet["marks"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| {
            let (s, e) = (m[0].as_u64()? as usize, m[1].as_u64()? as usize);
            (s <= e && e <= length).then_some((s, e))
        })
        .collect();
    marks.sort_unstable();
    // Accepted ranges are disjoint, so only their boundaries need byte offsets.
    let mut rest = text;
    let mut take = |count| {
        let end = rest
            .char_indices()
            .nth(count)
            .map_or(rest.len(), |(i, _)| i);
        let (part, tail) = rest.split_at(end);
        rest = tail;
        part
    };
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    for (s, e) in marks {
        if s < at {
            continue;
        }
        out.push_str(&escape(take(s - at)));
        out.push_str(open);
        out.push_str(&escape(take(e - s)));
        out.push_str(close);
        at = e;
    }
    out.push_str(&escape(rest));
    Some(one_line(&out))
}

fn terminal(
    columns: &[String],
    cells: &[Vec<String>],
    rows: &[&Value],
    out: &mut dyn Write,
    color: bool,
    labels: Option<&[String]>,
    widths: &[usize],
) -> io::Result<()> {
    let columns: Vec<String> = columns.iter().map(|s| crate::terminal::escape(s)).collect();
    if cells.is_empty() {
        return Ok(());
    }
    let line = |vals: &[String]| -> String {
        vals.iter()
            .zip(widths)
            .map(|(v, w)| format!("{v}{}", " ".repeat(w.saturating_sub(display_width(v)))))
            .collect::<Vec<_>>()
            .join("  ")
            .trim_end()
            .to_owned()
    };
    let num = labels.map_or(0, |labels| {
        labels
            .iter()
            .map(|label| display_width(&crate::terminal::escape(label)))
            .max()
            .unwrap_or(0)
    });
    if labels.is_some() {
        write!(out, "{:num$}  ", "")?;
    }
    writeln!(out, "{}", line(&columns))?;
    let (open, close) = if color {
        ("\x1b[1m", "\x1b[0m")
    } else {
        ("", "")
    };
    for (n, (r, row)) in cells.iter().zip(rows).enumerate() {
        if let Some(label) = labels.and_then(|labels| labels.get(n)) {
            let label = crate::terminal::escape(label);
            write!(out, "{label}  {}", " ".repeat(num - display_width(&label)))?;
        }
        writeln!(out, "{}", line(r))?;
        if let Some(s) = marked(&row["snippet"], open, close, crate::terminal::escape) {
            writeln!(out, "    {s}")?;
        }
        attached(row, out, "    ")?;
    }
    Ok(())
}

fn attached(row: &Value, out: &mut dyn Write, indent: &str) -> io::Result<()> {
    let Some(obj) = row.as_object() else {
        return Ok(());
    };
    for (name, v) in obj {
        if let Value::Array(items) = v
            && items.iter().all(Value::is_object)
            && !items.is_empty()
        {
            writeln!(out, "{indent}{}:", crate::terminal::escape(name))?;
            for item in items {
                let fields: Vec<String> = item
                    .as_object()
                    .into_iter()
                    .flatten()
                    .map(|(k, v)| format!("{}={}", crate::terminal::escape(k), terminal_cell(v)))
                    .collect();
                writeln!(out, "{indent}  {}", fields.join("  "))?;
            }
        }
    }
    Ok(())
}

fn session_id(reference: &Value) -> Option<String> {
    match polylogue_model::Reference::parse(reference.as_str()?).ok()? {
        polylogue_model::Reference::Session(session) => Some(session.to_string()),
        _ => None,
    }
}

/// Only the listing's native target can make a row keyboard-actionable.
/// A projected cell can still link to an entirely different object.
fn row_target(data: &Value, n: usize) -> Option<(&str, String)> {
    let references = data["references"].as_array()?;
    if references.len() != data["rows"].as_array()?.len() {
        return None;
    }
    let reference = references.get(n)?.as_str()?;
    let href = crate::html::reference_url(reference)?;
    crate::html::safe_url(&href).then_some((reference, href))
}

fn open_row(out: &mut dyn Write, tag: &str, target: Option<&(&str, String)>) -> io::Result<()> {
    write!(out, "<{tag} class=\"hit\" tabindex=\"-1\"")?;
    if let Some((reference, _)) = target {
        write!(out, " data-row data-reference=\"{}\"", escape(reference))?;
    }
    write!(out, ">")
}

fn html(
    data: &Value,
    columns: &[String],
    cells: &[Vec<String>],
    rows: &[&Value],
    conversations: bool,
    out: &mut dyn Write,
) -> io::Result<()> {
    let descriptors: Vec<_> = data["columns"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|column| column["name"].is_string())
        .collect();
    if conversations || has_snippets(rows) {
        return hits(data, columns, &descriptors, cells, rows, conversations, out);
    }
    writeln!(out, "<div class=\"table-scroll\"><table class=\"results\">")?;
    write!(out, "<thead><tr>")?;
    for (column, descriptor) in columns.iter().zip(&descriptors) {
        write!(out, "<th{}>{}</th>", figure(descriptor), escape(column))?;
    }
    writeln!(out, "</tr></thead><tbody>")?;
    for (n, (r, row)) in cells.iter().zip(rows).enumerate() {
        let target = row_target(data, n);
        open_row(out, "tr", target.as_ref())?;
        for (i, v) in r.iter().enumerate() {
            let column = descriptors[i];
            let value = &row[columns[i].as_str()];
            write!(out, "<td{}>", figure(column))?;
            let cell = column["reference"]
                .as_str()
                .and_then(|reference| cell_url(reference, value));
            // The shell opens the first link. Keep the native action first,
            // including when no displayed column contains that target.
            if i == 0
                && let Some((reference, href)) = &target
                && cell.as_ref() != Some(href)
            {
                write!(
                    out,
                    "<a data-open href=\"{}\" title=\"{}\">Open</a> ",
                    escape(href),
                    escape(reference)
                )?;
            }
            match cell {
                Some(href) => write!(
                    out,
                    "<a href=\"{}\"{}>{}</a>",
                    escape(&href),
                    whole(value, v),
                    escape(v)
                )?,
                // A time reads to the minute; its title keeps the value.
                None if column["kind"] == "time" && !value.is_null() => write!(
                    out,
                    "<time title=\"{}\">{}</time>",
                    escape(v),
                    escape(&minute(v).replace('T', " "))
                )?,
                None => match value.as_array().filter(|items| !items.is_empty()) {
                    Some(items) => write!(out, "{}", nested_rows(v, items))?,
                    None => write!(out, "{}", escape(v))?,
                },
            }
            write!(out, "</td>")?;
        }
        writeln!(out, "</tr>")?;
    }
    writeln!(out, "</tbody></table></div>")
}

/// The title of a cell shown shorter than its value: the whole value.
fn whole(value: &Value, shown: &str) -> String {
    match value.as_str().filter(|whole| *whole != shown) {
        Some(whole) => format!(" title=\"{}\"", escape(whole)),
        None => String::new(),
    }
}

/// The mark of a column of times: its cells stay on one line.
fn figure(column: &Value) -> &'static str {
    match column["kind"].as_str() {
        Some("time") => " class=\"time\"",
        _ => "",
    }
}

/// A time cell without its seconds and offset, which the cell's title
/// keeps: the reply gives times in the zone of the logical day.
pub(crate) fn minute(time: &str) -> &str {
    let stamp = time.as_bytes();
    let dated = stamp.len() >= 16
        && stamp[4] == b'-'
        && stamp[7] == b'-'
        && stamp[10] == b'T'
        && stamp[13] == b':';
    if dated {
        time.get(..16).unwrap_or(time)
    } else {
        time
    }
}

/// Rows found by their text, each as a hit: its title linked to its page
/// (where the row has one), its other columns as one line of facts, and the
/// matched passage, which opens at its message.
fn hits(
    data: &Value,
    columns: &[String],
    descriptors: &[&Value],
    cells: &[Vec<String>],
    rows: &[&Value],
    conversations: bool,
    out: &mut dyn Write,
) -> io::Result<()> {
    let named = |name: &str| columns.iter().position(|column| column == name);
    let url = |at: usize, row: &Value| {
        descriptors[at]["reference"]
            .as_str()
            .and_then(|reference| cell_url(reference, &row[columns[at].as_str()]))
    };
    let title = named("title");
    writeln!(out, "<ol class=\"hits\">")?;
    for (n, (r, row)) in cells.iter().zip(rows).enumerate() {
        let target = row_target(data, n);
        open_row(out, "li", target.as_ref())?;
        write!(out, "<div class=\"hit-head\">")?;
        let own = target.as_ref().and_then(|(_, href)| {
            (0..columns.len()).find(|&at| url(at, row).as_ref() == Some(href))
        });
        let conversation =
            conversations.then(|| Conversation::from_row(row.as_object().expect("session row")));
        let heading = conversation
            .as_ref()
            .map(|session| session.title)
            .or_else(|| {
                title
                    .filter(|&at| !row[columns[at].as_str()].is_null())
                    .map(|at| r[at].as_str())
            });
        if let Some((reference, href)) = &target {
            let text = heading
                .or_else(|| own.map(|at| r[at].as_str()))
                .unwrap_or(reference);
            write!(
                out,
                "<a class=\"hit-title\" href=\"{}\">{}</a> ",
                escape(href),
                escape(text)
            )?;
        } else if let Some(text) = heading {
            write!(out, "<span class=\"hit-title\">{}</span> ", escape(text))?;
        }
        write!(out, "<span class=\"hit-facts\">")?;
        if let Some(session) = conversation {
            if let Some(time) = session.activity {
                write!(
                    out,
                    "<time title=\"Last active {}\" datetime=\"{}\">{}</time>",
                    escape(time),
                    escape(time),
                    escape(&minute(time).replace('T', " "))
                )?;
            } else {
                write!(out, "Last activity unknown")?;
            }
            let context = session.context();
            if !context.is_empty() {
                write!(out, " · {}", escape(&context))?;
            }
            if let Some(messages) = row["messages"].as_u64() {
                write!(
                    out,
                    " · {messages} {}",
                    if messages == 1 { "message" } else { "messages" }
                )?;
            }
            if let Some(kind) = row["kind"].as_str().filter(|kind| *kind != "main") {
                write!(out, " · {}", escape(kind))?;
            }
        } else {
            // One time first, then the row's reference, then the rest. The
            // title is the heading and the order of the list is the rank; a
            // row's origin is the start of its reference, and its page gives
            // when it was last active and that it is a main session.
            let time = descriptors
                .iter()
                .position(|column| column["kind"] == "time");
            let shown = |at: &usize| {
                let (name, value) = (columns[*at].as_str(), &row[columns[*at].as_str()]);
                !(value.is_null()
                    || Some(*at) == title
                    || matches!(name, "rank" | "origin" | "last_active")
                    || (name == "kind" && value == "main")
                    || (descriptors[*at]["kind"] == "time" && Some(*at) != time))
            };
            let order = time
                .into_iter()
                .chain(own)
                .chain((0..r.len()).filter(|at| Some(*at) != time && Some(*at) != own));
            let mut first = true;
            for at in order.filter(shown) {
                let text = &r[at];
                if !first {
                    write!(out, " · ")?;
                }
                first = false;
                let name = escape(&columns[at]);
                // The title already links the row's own page.
                let link = url(at, row).filter(|_| Some(at) != own);
                match (descriptors[at]["kind"].as_str(), link) {
                    (_, Some(href)) => write!(
                        out,
                        "<a title=\"{name}\" href=\"{}\">{}</a>",
                        escape(&href),
                        escape(text)
                    )?,
                    (Some("time"), None) => write!(
                        out,
                        "<time title=\"{name} {}\" datetime=\"{}\">{}</time>",
                        escape(text),
                        escape(text),
                        escape(&minute(text).replace('T', " "))
                    )?,
                    // A count reads with what it counts: `18 messages`.
                    (Some("number"), None) => {
                        write!(out, "<span title=\"{name}\">{} {name}</span>", escape(text))?
                    }
                    // A reference shown short says its column and whole value.
                    (_, None) => match row[columns[at].as_str()]
                        .as_str()
                        .filter(|whole| *whole != text.as_str())
                    {
                        Some(whole) => write!(
                            out,
                            "<span title=\"{name} {}\">{}</span>",
                            escape(whole),
                            escape(text)
                        )?,
                        None => write!(out, "<span title=\"{name}\">{}</span>", escape(text))?,
                    },
                }
            }
        }
        write!(out, "</span></div>")?;
        let snippet = &row["snippet"];
        if let Some(passage) = marked(snippet, "<mark>", "</mark>", escape) {
            write!(out, "<p class=\"passage\">")?;
            let hit = data["hits"][n.to_string()]
                .as_str()
                .and_then(|source| polylogue_model::Reference::parse(source).ok())
                .and_then(|source| match &source {
                    polylogue_model::Reference::Message(id)
                    | polylogue_model::Reference::Block { message: id, .. } => Some(format!(
                        "/m/{}?around=3#focus={}",
                        web_shell::encode_url_component(&id.to_string()),
                        web_shell::encode_url_component(&source.to_string())
                    )),
                    _ => None,
                })
                .filter(|href| crate::html::safe_url(href));
            match hit {
                Some(href) => write!(out, "<a href=\"{}\">{passage}</a>", escape(&href))?,
                None => write!(out, "{passage}")?,
            }
            // A hit in another session than the row's (a subagent or a
            // continuation the row folds in) says which, so the match is
            // found where the row's own session does not hold it.
            let session = session_id(&data["references"][n]);
            if let Some(other) = snippet["session"]
                .as_str()
                .filter(|other| session.is_some() && Some(*other) != session.as_deref())
            {
                let name = escape(&format!("session:{other}"));
                match cell_url("session", &snippet["session"]) {
                    Some(href) => write!(
                        out,
                        " <span class=\"hit-session\">↳ in <a href=\"{}\">{name}</a></span>",
                        escape(&href)
                    )?,
                    None => write!(out, " <span class=\"hit-session\">↳ in {name}</span>")?,
                }
            }
            write!(out, "</p>")?;
        }
        if conversations && let Some((reference, _)) = &target {
            write!(
                out,
                "<details class=\"meta\"><summary>Session details</summary><code>{}</code>",
                escape(reference)
            )?;
            for (key, value) in columns.iter().zip(r) {
                if !row[key.as_str()].is_null()
                    && matches!(key.as_str(), "started" | "cwd" | "rank")
                {
                    write!(out, " · {} {}", escape(key), escape(value))?;
                }
            }
            write!(out, "</details>")?;
        }
        writeln!(out, "</li>")?;
    }
    writeln!(out, "</ol>")
}

/// The rows a cell holds, under the count the cell shows: a table when
/// they are objects (a column per field, in first-seen order), else a list.
fn nested_rows(summary: &str, items: &[Value]) -> String {
    let text = |value: &Value| match value {
        Value::Object(_) | Value::Array(_) => value.to_string(),
        other => cell(other),
    };
    let mut columns: Vec<&str> = Vec::new();
    for item in items {
        for name in item
            .as_object()
            .into_iter()
            .flat_map(|fields| fields.keys())
        {
            if !columns.contains(&name.as_str()) {
                columns.push(name);
            }
        }
    }
    let mut out = format!("<details><summary>{}</summary>", escape(summary));
    if columns.is_empty() || items.iter().any(|item| !item.is_object()) {
        out.push_str("<ul>");
        for item in items {
            out.push_str(&format!("<li>{}</li>", escape(&text(item))));
        }
        out.push_str("</ul>");
    } else {
        out.push_str("<table><thead><tr>");
        for column in &columns {
            out.push_str(&format!("<th>{}</th>", escape(column)));
        }
        out.push_str("</tr></thead><tbody>");
        for item in items {
            out.push_str("<tr>");
            for column in &columns {
                out.push_str(&format!("<td>{}</td>", escape(&text(&item[*column]))));
            }
            out.push_str("</tr>");
        }
        out.push_str("</tbody></table>");
    }
    out.push_str("</details>");
    out
}

fn footer(
    data: &Value,
    format: Format,
    out: &mut dyn Write,
    counted: bool,
    shown_notes: &[String],
) -> io::Result<()> {
    let mut lines = vec![];
    // How much was shown and the calls that page on are the answer's own
    // footer; a web page without a heading that counts gives the count here.
    // A text table says when nothing matched, unless a part failed.
    let incomplete = data["incomplete"]
        .as_array()
        .is_some_and(|parts| !parts.is_empty());
    if format == Format::Html {
        if !counted {
            lines.push(summary(data));
        }
    } else if data["count"] == 0 && !incomplete {
        lines.push("no rows".to_owned());
    }
    let mut registration_detail = None;
    if let Some(registration) = data["resolved"].get("registration") {
        let evidence: polylogue_model::saved_queries::Registration =
            serde_json::from_value(registration.clone())?;
        if format == Format::Html {
            registration_detail = Some(evidence);
        } else if evidence.pre_registered() {
            lines.push(evidence.to_string());
        }
    }
    for n in data["incomplete"]
        .as_array()
        .into_iter()
        .flatten()
        .chain(data["notes"].as_array().into_iter().flatten())
    {
        if let Some(n) = n.as_str()
            && !shown_notes.iter().any(|shown| shown == n)
        {
            lines.push(n.to_owned());
        }
    }
    // A count the deadline stopped is unknown, never zero.
    let count = |value: &Value| {
        value
            .as_u64()
            .map_or("unknown".to_owned(), |n| n.to_string())
    };
    for w in data["why"].as_array().into_iter().flatten() {
        lines.push(format!(
            "{} → {} of {}",
            w["clause"].as_str().unwrap_or(""),
            count(&w["matches"]),
            count(&w["of"])
        ));
    }
    for l in lines {
        match format {
            Format::Html => writeln!(out, "<p class=\"meta\">{}</p>", escape(&l))?,
            Format::Terminal => crate::terminal::line(out, format_args!("{l}"))?,
            _ => writeln!(out, "{l}")?,
        }
    }
    if let Some(evidence) = registration_detail {
        writeln!(
            out,
            "<details class=\"meta\"><summary>Query registration</summary><code>{}</code></details>",
            escape(&evidence.to_string())
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
