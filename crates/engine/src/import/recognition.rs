//! Recognition of a file on its own using the origin's declared prefix,
//! document shape or record probe.
use super::*;
use polylogue_sources::document::{Head, Shape, read_head, rewind_past_byte_order_mark};
use polylogue_sources::origin::StandaloneRule;

/// A refusal's structures tried that no single origin declares.
const BUNDLE: &str = "Polylogue bundle";
const LAYOUT: &str = "live tool layout";
const NAMED: &str = "explicit format";

/// Every structure import recognizes, as a refusal lists them.
pub(super) fn structures() -> Vec<String> {
    polylogue_sources::origin::Package::ALL
        .iter()
        .map(|package| package.structure())
        .chain(
            ORIGINS
                .iter()
                .filter_map(|origin| match origin.import.alone {
                    StandaloneRule::Structure(name) | StandaloneRule::LayoutOrRecordedId(name) => {
                        Some(name)
                    }
                    _ => None,
                }),
        )
        .chain([BUNDLE, LAYOUT, NAMED])
        .map(str::to_owned)
        .collect()
}

pub(super) fn declared(
    path: &Path,
    file: &mut (impl std::io::Read + std::io::Seek),
    named_origin: Option<&str>,
) -> std::io::Result<Option<&'static OriginSpec>> {
    file.rewind()?;
    let bytes = read_head(&mut *file)?;
    rewind_past_byte_order_mark(file)?;
    if polylogue_sources::polylogue_bundle::manifest(&mut *file).is_ok() {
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
    let mut structure = ORIGINS.iter().find(|o| {
        matches!(o.import.alone, StandaloneRule::Structure(_))
            && o.importable()
            && (o.recognize)(path, &head)
    });
    for origin in ORIGINS {
        if structure.is_some() {
            break;
        }
        if matches!(origin.import.alone, StandaloneRule::LayoutOrRecordedId(_))
            && origin.importable()
        {
            rewind_past_byte_order_mark(file)?;
            if origin.states_its_id(path, &mut std::io::BufReader::new(&mut *file))? {
                structure = Some(origin);
            }
        }
    }
    rewind_past_byte_order_mark(file)?;
    // A path that keeps the tool's own directory with the location
    // (`.codex/history.jsonl`) names that tool before a bare location match.
    if structure.is_some() {
        return Ok(structure);
    }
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
            if o.recognizes_input(path, &head, file)? {
                return Ok(Some(o));
            }
        }
    }
    Ok(None)
}

pub(super) fn refuse(report: &mut ImportReport, path: &Path, reason: impl Into<String>) {
    report.refused.push(ImportRefusal {
        path: path.to_path_buf(),
        code: polylogue_model::Code::Refused,
        reason: reason.into(),
        structures_tried: structures(),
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
    });
}
