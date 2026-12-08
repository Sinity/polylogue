//! A query's answer as a terminal table or an HTML table: rows, groups and
//! summaries alike, each text hit with its snippet (matches in bold on a
//! terminal, `<mark>` in HTML), then the count, what the next page needs,
//! notes, and the `--why` breakdown of an empty result.

use crate::{Format, html::escape};
use serde_json::Value;
use std::io::{self, Write};

/// The numbered terminal table. The caller decides `color` (a terminal and
/// no `NO_COLOR`); with it, snippet matches are wrapped in bold ANSI.
pub fn terminal_with_color(data: &Value, color: bool, out: &mut dyn Write) -> io::Result<()> {
    render_table(data, Format::Terminal, out, None, color)
}

type LinkTarget<'a> = dyn Fn(&Value, &Value) -> Option<String> + 'a;

/// HTML links are chosen per column descriptor and cell, then escaped here.
pub fn linked_html(data: &Value, out: &mut dyn Write, target: &LinkTarget<'_>) -> io::Result<()> {
    render_table(data, Format::Html, out, Some(target), false)
}

/// `format` is `Terminal` or `Html`; `target` is given with `Html`.
fn render_table(
    data: &Value,
    format: Format,
    out: &mut dyn Write,
    target: Option<&LinkTarget<'_>>,
    color: bool,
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
    let columns: Vec<String> = described.iter().map(|(name, _)| name.clone()).collect();
    let rows: Vec<&Value> = data["rows"].as_array().into_iter().flatten().collect();
    let cells: Vec<Vec<String>> = rows
        .iter()
        .map(|r| {
            described
                .iter()
                .map(|(c, kind)| {
                    let value = &r[c.as_str()];
                    if let ("money", Value::Number(n)) = (*kind, value)
                        && let Some(text) = polylogue_model::money::nusd_from_usd(&n.to_string())
                            .map(polylogue_model::money::usd_display)
                    {
                        text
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
                .collect()
        })
        .collect();
    match target {
        Some(target) => html(data, &columns, &cells, &rows, out, target)?,
        None => terminal(&columns, &cells, &rows, out, color)?,
    }
    footer(data, format, out)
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
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Whether any row carries a text-hit snippet: Markdown and HTML tables add
/// the snippet column together.
fn has_snippets(rows: &[&Value]) -> bool {
    rows.iter().any(|r| r["snippet"].is_object())
}

/// The snippet with its marks (character ranges) wrapped by `open`/`close`.
fn marked(snippet: &Value, open: &str, close: &str, escape: fn(&str) -> String) -> Option<String> {
    let text = snippet["text"].as_str()?;
    // Byte offset of each character position, the end included.
    let bytes: Vec<usize> = text
        .char_indices()
        .map(|(at, _)| at)
        .chain([text.len()])
        .collect();
    let mut marks: Vec<(usize, usize)> = snippet["marks"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| {
            let (s, e) = (m[0].as_u64()? as usize, m[1].as_u64()? as usize);
            (s <= e).then_some((*bytes.get(s)?, *bytes.get(e)?))
        })
        .collect();
    marks.sort_unstable();
    let mut out = String::new();
    let mut at = 0;
    for (s, e) in marks {
        if s < at {
            continue;
        }
        out.push_str(&escape(&text[at..s]));
        out.push_str(open);
        out.push_str(&escape(&text[s..e]));
        out.push_str(close);
        at = e;
    }
    out.push_str(&escape(&text[at..]));
    Some(one_line(&out))
}

fn terminal(
    columns: &[String],
    cells: &[Vec<String>],
    rows: &[&Value],
    out: &mut dyn Write,
    color: bool,
) -> io::Result<()> {
    let columns: Vec<String> = columns.iter().map(|s| crate::terminal::escape(s)).collect();
    if cells.is_empty() {
        return Ok(());
    }
    let widths: Vec<usize> = columns
        .iter()
        .enumerate()
        .map(|(i, c)| {
            cells
                .iter()
                .map(|r| r[i].chars().count())
                .chain([c.chars().count()])
                .max()
                .unwrap_or(0)
        })
        .collect();
    let line = |vals: &[String]| -> String {
        vals.iter()
            .zip(&widths)
            .map(|(v, w)| format!("{v:<w$}"))
            .collect::<Vec<_>>()
            .join("  ")
            .trim_end()
            .to_owned()
    };
    // Rows are numbered: `@N` names row N of this list in a later command.
    let num = cells.len().to_string().len() + 1;
    writeln!(out, "{:num$}  {}", "", line(&columns))?;
    let (open, close) = if color {
        ("\x1b[1m", "\x1b[0m")
    } else {
        ("", "")
    };
    for (n, (r, row)) in cells.iter().zip(rows).enumerate() {
        writeln!(out, "{:<num$}  {}", format!("@{}", n + 1), line(r))?;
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

fn html(
    data: &Value,
    columns: &[String],
    cells: &[Vec<String>],
    rows: &[&Value],
    out: &mut dyn Write,
    target: &LinkTarget<'_>,
) -> io::Result<()> {
    let descriptors: Vec<_> = data["columns"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|column| column["name"].is_string())
        .collect();
    writeln!(out, "<table class=\"results\">")?;
    let with_snippet = has_snippets(rows);
    write!(out, "<thead><tr>")?;
    for c in columns {
        write!(out, "<th>{}</th>", escape(c))?;
    }
    if with_snippet {
        write!(out, "<th>snippet</th>")?;
    }
    writeln!(out, "</tr></thead><tbody>")?;
    for (r, row) in cells.iter().zip(rows) {
        write!(out, "<tr class=\"hit\" tabindex=\"-1\">")?;
        for (i, v) in r.iter().enumerate() {
            let column = descriptors[i];
            let value = &row[columns[i].as_str()];
            match target(column, value).filter(|href| crate::html::safe_url(href)) {
                Some(href) => write!(
                    out,
                    "<td><a href=\"{}\">{}</a></td>",
                    escape(&href),
                    escape(v)
                )?,
                None => match value.as_array().filter(|items| !items.is_empty()) {
                    Some(items) => write!(out, "<td>{}</td>", nested_rows(v, items))?,
                    None => write!(out, "<td>{}</td>", escape(v))?,
                },
            }
        }
        if with_snippet {
            let snippet = &row["snippet"];
            let s = marked(snippet, "<mark>", "</mark>", escape).unwrap_or_default();
            // The hit opens at its message. A hit in another session than
            // the row's (a subagent or continuation the row folds in) says
            // which, so the match is found where the row's own session
            // does not hold it.
            let link = |reference: &str, value: &Value| {
                target(&serde_json::json!({ "reference": reference }), value)
                    .filter(|href| crate::html::safe_url(href))
            };
            write!(out, "<td>")?;
            match link("hit", &snippet["message"]) {
                Some(href) => write!(out, "<a href=\"{}\">{s}</a>", escape(&href))?,
                None => write!(out, "{s}")?,
            }
            let own = descriptors
                .iter()
                .find(|column| column["reference"] == "session")
                .and_then(|column| row[column["name"].as_str()?].as_str());
            if let Some(session) = snippet["session"]
                .as_str()
                .filter(|session| Some(*session) != own)
                && own.is_some()
            {
                let name = escape(&format!("session:{session}"));
                match link("session", &snippet["session"]) {
                    Some(href) => write!(
                        out,
                        " <span class=\"hit-session\">↳ in <a href=\"{}\">{name}</a></span>",
                        escape(&href)
                    )?,
                    None => write!(out, " <span class=\"hit-session\">↳ in {name}</span>")?,
                }
            }
            write!(out, "</td>")?;
        }
        writeln!(out, "</tr>")?;
    }
    writeln!(out, "</tbody></table>")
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

/// The shared continuation line for row and measure text views.
pub fn continuation(next: &str) -> String {
    format!("more: --cursor {next}")
}

fn next_page(data: &Value) -> Option<String> {
    data["next"].as_str().map(continuation)
}

fn footer(data: &Value, format: Format, out: &mut dyn Write) -> io::Result<()> {
    let count = data["count"].as_u64();
    let shown = data["rows"].as_array().map_or(0, Vec::len);
    let mut lines = vec![];
    let incomplete = data["incomplete"]
        .as_array()
        .is_some_and(|parts| !parts.is_empty());
    lines.push(match count {
        Some(0) if !incomplete => "no rows".to_owned(),
        Some(count) if shown as u64 == count => {
            format!("{count} row{}", if count == 1 { "" } else { "s" })
        }
        Some(count) => format!("{shown} of {count} rows"),
        None => format!("{shown} rows shown; count deferred"),
    });
    if let Some(next) = next_page(data) {
        lines.push(next);
    }
    for n in data["incomplete"]
        .as_array()
        .into_iter()
        .flatten()
        .chain(data["notes"].as_array().into_iter().flatten())
    {
        if let Some(n) = n.as_str() {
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
            Format::Html => writeln!(out, "<p>{}</p>", escape(&l))?,
            Format::Terminal => crate::terminal::line(out, format_args!("{l}"))?,
            _ => writeln!(out, "{l}")?,
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
