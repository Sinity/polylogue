//! RFC 4180 fields. Quote text independently of whether it contains a delimiter.
//! Reserved sentinels, apostrophes and spreadsheet formulas gain one apostrophe.
use polylogue_model::read::{ItemKind, ReadItem};
use std::io::{self, Write};

fn escaped(out: &mut dyn Write, text: &str) -> io::Result<()> {
    for chunk in text.split_inclusive('"') {
        out.write_all(chunk.as_bytes())?;
        if chunk.ends_with('"') {
            out.write_all(b"\"")?;
        }
    }
    Ok(())
}

fn start(out: &mut dyn Write, text: &str) -> io::Result<()> {
    if text.starts_with(['\'', '\\', '\t', '\r', '\n'])
        || text
            .trim_start_matches(|c: char| c.is_whitespace() || c.is_control() || c == '\u{feff}')
            .starts_with(['=', '+', '-', '@', '＝', '＋', '－', '＠'])
    {
        out.write_all(b"'")?;
    }
    escaped(out, text)
}

pub fn text(out: &mut dyn Write, value: &str) -> io::Result<()> {
    out.write_all(b"\"")?;
    start(out, value)?;
    out.write_all(b"\"")
}

pub fn cell(out: &mut dyn Write, value: Option<&serde_json::Value>, time: bool) -> io::Result<()> {
    use serde_json::Value;
    match value {
        None => out.write_all(br"\U"),
        Some(Value::Null) => out.write_all(br"\N"),
        Some(Value::String(s)) => text(out, s),
        Some(value) if time && value.is_i64() => {
            let at = value
                .as_i64()
                .and_then(polylogue_model::Timestamp::from_unix_ms)
                .ok_or_else(|| io::Error::other("timestamp outside supported range"))?;
            write!(out, "{at}")
        }
        Some(value @ (Value::Array(_) | Value::Object(_))) => {
            text(out, &serde_json::to_string(value)?)
        }
        Some(value) => write!(out, "{value}"),
    }
}

// Keep the last field open between blocks, even when a message exceeds a page.
#[derive(Default)]
pub(super) struct Messages {
    open: bool,
    prose: bool,
}

impl Messages {
    pub fn finish(&mut self, out: &mut dyn Write) -> io::Result<()> {
        if self.open {
            out.write_all(b"\"\r\n")?;
        }
        *self = Self::default();
        Ok(())
    }
    pub fn push(&mut self, out: &mut dyn Write, item: &ReadItem) -> io::Result<()> {
        match &item.kind {
            ItemKind::MessageHeader { header } => {
                self.finish(out)?;
                for id in [
                    item.source.source_session.as_ref().map(ToString::to_string),
                    item.source.message.as_ref().map(ToString::to_string),
                ] {
                    if let Some(id) = id {
                        text(out, &id)?;
                    } else {
                        out.write_all(br"\U")?;
                    }
                    out.write_all(b",")?;
                }
                write!(out, "{},", header.role.as_str())?;
                if let Some(at) = header.time.at {
                    write!(out, "{at}")?;
                } else {
                    out.write_all(br"\U")?;
                }
                out.write_all(b",\"")?;
                self.open = true;
            }
            ItemKind::Text { text: body } if self.open && !body.is_empty() => {
                if self.prose {
                    out.write_all(b"\n")?;
                    escaped(out, body)?;
                } else {
                    start(out, body)?;
                }
                self.prose = true;
            }
            _ => {}
        }
        Ok(())
    }
}
