//! Local destinations receive a completed document. Never pass archive text as arguments.
use super::line::Destination;
use std::{
    io::{self, Seek, Write},
    process::{Command, Stdio},
};

pub(super) fn preview(
    to: &Destination,
    mut input: impl io::Read + Seek,
    extension: &str,
) -> io::Result<()> {
    if matches!(to, Destination::Browser) {
        let mut file = tempfile::Builder::new()
            .prefix("polylogue-")
            .suffix(extension)
            .tempfile()?;
        io::copy(&mut input, &mut file)?;
        file.flush()?;
        let status = Command::new("xdg-open")
            .arg(file.path())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .status()?;
        if !status.success() {
            return Err(io::Error::other(format!("xdg-open: {status}")));
        }
        let (_, path) = file.keep().map_err(|e| e.error)?;
        eprintln!("polylogue: local preview {}", path.display());
        return Ok(());
    }
    let mut errors = Vec::new();
    for (name, args) in [
        ("wl-copy", &[][..]),
        ("xclip", &["-selection", "clipboard"][..]),
        ("pbcopy", &[][..]),
    ] {
        input.rewind()?;
        let mut attempt = || -> io::Result<()> {
            let mut child = Command::new(name)
                .args(args)
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .spawn()?;
            let copied = io::copy(&mut input, &mut child.stdin.take().expect("piped stdin"));
            let status = child.wait()?;
            copied?;
            if !status.success() {
                return Err(io::Error::other(status.to_string()));
            }
            Ok(())
        };
        match (attempt)() {
            Ok(()) => return Ok(()),
            Err(error) => errors.push(format!("{name}: {error}")),
        }
    }
    Err(io::Error::other(errors.join(", ")))
}

pub(super) fn listing(
    first: &crate::protocol::query::Rows,
    answer: &command_surface::Answer<serde_json::Value>,
    client: &crate::config::Client,
    to: Option<&Destination>,
    format: polylogue_render::Format,
) -> io::Result<()> {
    use crate::protocol::{line::LineAnswer, query::paging};
    use polylogue_render::{Format, csv, html::escape};
    let write = |out: &mut dyn Write| -> io::Result<()> {
        let html = format == Format::Html;
        if html {
            write!(
                out,
                "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>Polylogue</title><style>body{{font:1rem system-ui;color-scheme:light dark}}td,th{{white-space:pre-wrap;padding:.5rem;text-align:left;border-bottom:1px solid}}</style></head><body><table><thead><tr>"
            )?;
            for column in &first.columns {
                write!(out, "<th>{}</th>", escape(&column.name))?;
            }
            write!(out, "</tr></thead><tbody>")?;
        } else if format == Format::Csv {
            for (i, column) in first.columns.iter().enumerate() {
                if i > 0 {
                    out.write_all(b",")?;
                }
                csv::text(out, &column.name)?;
            }
            out.write_all(b"\r\n")?;
        }
        let daemon = crate::client::Address::of(&client.paths, &client.archive);
        let mut next = paging::call(&answer.envelope.next, paging::NEXT).cloned();
        let mut page = std::borrow::Cow::Borrowed(first);
        loop {
            if !page.incomplete.is_empty() {
                return Err(io::Error::other(format!(
                    "incomplete table: {}",
                    page.incomplete.join(", ")
                )));
            }
            for row in &page.rows {
                if format == Format::Jsonl {
                    serde_json::to_writer(&mut *out, row)?;
                    writeln!(out)?;
                    continue;
                }
                if html {
                    write!(out, "<tr>")?;
                }
                for (i, column) in first.columns.iter().enumerate() {
                    let cell = row.get(&column.name);
                    if html {
                        let value = match cell {
                            None => "unknown".into(),
                            Some(serde_json::Value::String(s)) => s.clone(),
                            Some(v) => v.to_string(),
                        };
                        write!(out, "<td>{}</td>", escape(&value))?;
                    } else {
                        if i > 0 {
                            out.write_all(b",")?;
                        }
                        csv::cell(out, cell, column.kind == polylogue_query::ColKind::Time)?;
                    }
                }
                out.write_all(if html { b"</tr>" } else { b"\r\n" })?;
            }
            if next.is_some() != page.next.is_some() {
                return Err(io::Error::other("missing or unexpected table continuation"));
            }
            let Some(request) = next.take() else {
                break;
            };
            let reply = crate::client::call_ready(&daemon, &request)?;
            let LineAnswer::Listing(listing) =
                super::run_line::decoded(&reply).map_err(|e| io::Error::other(e.message))?
            else {
                return Err(io::Error::other("table continuation returned steps"));
            };
            let rows = listing
                .into_rows()
                .map_err(|e| io::Error::other(e.message))?;
            if rows.columns != first.columns
                || rows.offset != page.offset + page.rows.len() as u64
                || rows.next.is_some() && rows.next == page.next
            {
                return Err(io::Error::other(
                    "table continuation changed columns or row position",
                ));
            }
            next = paging::call(&reply.envelope.next, paging::NEXT).cloned();
            page = std::borrow::Cow::Owned(rows);
        }
        if html {
            write!(out, "</tbody></table>")?;
            for note in &first.notes {
                write!(out, "<p>{}</p>", escape(note))?;
            }
            writeln!(out, "</body></html>")?;
        }
        Ok(())
    };
    match to {
        Some(Destination::File(path)) => {
            let mut file = super::staged_file::StagedFile::new(path)?;
            write(&mut file)?;
            file.commit()?;
        }
        Some(dest @ (Destination::Browser | Destination::Clipboard)) => {
            let mut file = tempfile::tempfile()?;
            write(&mut file)?;
            file.rewind()?;
            preview(
                dest,
                file,
                if format == Format::Html {
                    ".html"
                } else {
                    ".txt"
                },
            )?;
        }
        Some(Destination::Dir(_) | Destination::Pager) => {
            return Err(io::Error::other(
                "table export needs stdout, file, browser or clipboard",
            ));
        }
        _ => write(&mut io::stdout().lock())?,
    }
    Ok(())
}
