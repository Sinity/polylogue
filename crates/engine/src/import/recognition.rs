//! Recognition of a file on its own using the origin's declared prefix,
//! document shape or record probe.
use super::*;
use polylogue_sources::document::{Head, Shape, read_head, rewind_past_byte_order_mark};
use polylogue_sources::origin::StandaloneRule;

/// Structures recognition tries that no single origin declares.
const BUNDLE: &str = "Polylogue bundle";
const LAYOUT: &str = "live tool layout";
const NAMED: &str = "explicit format";

/// The origin whose declared structure `file` has; `attempts` receives
/// each structure actually tried, in order.
pub(super) fn declared(
    path: &Path,
    file: &mut (impl std::io::Read + std::io::Seek),
    named_origin: Option<&str>,
    attempts: &mut Vec<String>,
) -> std::io::Result<Option<&'static OriginSpec>> {
    file.rewind()?;
    attempts.push(BUNDLE.into());
    let bytes = read_head(&mut *file)?;
    rewind_past_byte_order_mark(file)?;
    if polylogue_sources::polylogue_bundle::manifest(&mut *file).is_some() {
        file.rewind()?;
        return Ok(polylogue_sources::origin::by_name(
            polylogue_sources::polylogue_bundle::ORIGIN,
        ));
    }
    file.rewind()?;
    let shape = Shape::read(std::io::Read::by_ref(file));
    rewind_past_byte_order_mark(file)?;
    let head = Head {
        bytes: &bytes,
        shape: shape.as_ref(),
    };
    if let Some(name) = named_origin {
        attempts.push(format!("{NAMED} {name}"));
        let Some(origin) = polylogue_sources::origin::by_name(name).filter(|o| o.importable())
        else {
            return Ok(None);
        };
        return Ok((origin.arrival == Arrival::Import
            || origin.recognizes_input(path, &head, file)?)
        .then_some(origin));
    }
    // A declared structure wherever it lies; then a tool's file outside its
    // root, by its preserved layout.
    for origin in ORIGINS.iter().filter(|origin| {
        origin.importable() && matches!(origin.import.alone, StandaloneRule::Structure(_))
    }) {
        if let StandaloneRule::Structure(name) = origin.import.alone {
            attempts.push(name.into());
        }
        if origin.recognizes_input(path, &head, file)? {
            return Ok(Some(origin));
        }
    }
    for origin in ORIGINS.iter().filter(|origin| {
        origin.importable() && matches!(origin.import.alone, StandaloneRule::LayoutOrRecordedId(_))
    }) {
        if let StandaloneRule::LayoutOrRecordedId(name) = origin.import.alone {
            attempts.push(name.into());
        }
        rewind_past_byte_order_mark(file)?;
        if origin.states_its_id(path, &mut std::io::BufReader::new(&mut *file))? {
            return Ok(Some(origin));
        }
    }
    rewind_past_byte_order_mark(file)?;
    // A path that keeps the tool's own directory with the location
    // (`.codex/history.jsonl`) names that tool before a bare location match.
    for rooted in [true, false] {
        for o in ORIGINS.iter().filter(|o| {
            matches!(
                o.import.alone,
                StandaloneRule::Layout | StandaloneRule::LayoutOrRecordedId(_)
            ) && o.importable()
                && o.locations.iter().any(|p| {
                    if rooted {
                        !o.root.default.is_empty()
                            && polylogue_sources::locations::ends_in(path, o.root.default, p)
                    } else {
                        polylogue_sources::locations::ends_in(path, "", p)
                    }
                })
        }) {
            attempts.push(format!("{LAYOUT} of {}", o.name));
            if o.recognizes_input(path, &head, file)? {
                return Ok(Some(o));
            }
        }
    }
    Ok(None)
}

/// Why `file` was refused, read again: the structures recognition tried
/// (it is deterministic over the same bytes) and, for a JSON text that does
/// not parse, where its syntax first fails.
pub(super) fn refused_reading(
    path: &Path,
    file: &mut (impl std::io::Read + std::io::Seek),
    named_origin: Option<&str>,
) -> std::io::Result<(Vec<String>, Option<SyntaxPosition>)> {
    let mut attempts = Vec::new();
    declared(path, file, named_origin, &mut attempts)?;
    rewind_past_byte_order_mark(file)?;
    Ok((attempts, syntax_position(file)?))
}

/// The first syntax failure of a text that begins as JSON (one document or
/// a sequence of values, such as JSON lines); none for other bytes.
fn syntax_position(
    file: &mut (impl std::io::Read + std::io::Seek),
) -> std::io::Result<Option<SyntaxPosition>> {
    use std::io::{BufRead, Read};
    let start = file.stream_position()?;
    let mut reader = std::io::BufReader::new(&mut *file);
    let first = loop {
        let buffer = reader.fill_buf()?;
        match buffer.iter().position(|b| !b.is_ascii_whitespace()) {
            Some(at) => break Some(buffer[at]),
            None if buffer.is_empty() => break None,
            None => {
                let n = buffer.len();
                reader.consume(n);
            }
        }
    };
    if !matches!(first, Some(b'{' | b'[')) {
        return Ok(None);
    }
    drop(reader);
    file.seek(std::io::SeekFrom::Start(start))?;
    let mut values = serde_json::Deserializer::from_reader(std::io::BufReader::new(&mut *file))
        .into_iter::<serde::de::IgnoredAny>();
    let error = loop {
        match values.next() {
            None => return Ok(None),
            Some(Ok(_)) => continue,
            Some(Err(error)) if error.is_io() => return Err(error.into()),
            Some(Err(error)) => break error,
        }
    };
    // serde_json counts lines from 1 and the bytes of the failing line
    // read so far; find where that line starts.
    file.seek(std::io::SeekFrom::Start(start))?;
    let mut line_start = 0u64;
    let mut line = 1usize;
    let mut bytes = std::io::BufReader::new(&mut *file).bytes();
    while line < error.line() {
        match bytes.next().transpose()? {
            Some(b'\n') => line += 1,
            Some(_) => {}
            None => break,
        }
        line_start += 1;
    }
    Ok(Some(SyntaxPosition {
        byte: start + line_start + (error.column() as u64).saturating_sub(1),
        line: error.line() as u64,
        column: error.column() as u64,
        reason: error.to_string(),
    }))
}

pub(super) fn refuse(
    report: &mut ImportReport,
    path: &Path,
    reason: impl Into<String>,
    structures_tried: Vec<String>,
    syntax: Option<SyntaxPosition>,
) {
    report.refused.push(ImportRefusal {
        path: path.to_path_buf(),
        code: polylogue_model::Code::Refused,
        reason: reason.into(),
        structures_tried,
        syntax,
    });
}

pub(super) fn file_refused(report: &mut ImportReport, path: &Path, error: std::io::Error) {
    use polylogue_model::Code;
    use std::io::ErrorKind;
    let code = match polylogue_model::Cause::of_io(&error) {
        _ if error.kind() == ErrorKind::NotFound => Code::NotFound,
        polylogue_model::Cause::Content => Code::Refused,
        _ => Code::Io,
    };
    report.refused.push(ImportRefusal {
        path: path.to_path_buf(),
        code,
        reason: error.to_string(),
        structures_tried: Vec::new(),
        syntax: None,
    });
}
