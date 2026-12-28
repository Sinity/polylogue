//! A pack among the files of an import: its records are admitted as they
//! state themselves, and the inputs it brings are read like any other.
use super::*;
use polylogue_store::StoreError;
use polylogue_store::pack::{Contents, Outcome};

pub(super) fn import(
    importer: &FileImport,
    path: &Path,
    options: &ImportOptions,
    report: &mut ImportReport,
    check: &impl Fn() -> polylogue_store::Result<()>,
    received: &mut impl FnMut(ReceivedFiles) -> Result<(), EngineError>,
) -> Result<(), EngineError> {
    let result = if options.dry_run {
        Contents::check(&importer.archive, path).map(|contents| (contents.pack, None))
    } else {
        importer
            .archive
            .import_pack(&importer.writer, path, check)
            .map(|(pack, imported)| (pack, Some(imported)))
    };
    let (pack, imported) = match result {
        Ok(result) => result,
        Err(StoreError::Pack(refusal)) => {
            report.refused.push(ImportRefusal {
                path: path.to_path_buf(),
                code: match refusal.outcome {
                    Outcome::Missing => polylogue_model::Code::NotFound,
                    _ => polylogue_model::Code::Refused,
                },
                reason: refusal.to_string(),
                structures_tried: vec!["Polylogue pack".into()],
                syntax: None,
            });
            return Ok(());
        }
        Err(error) => return Err(error.into()),
    };
    let imported = imported.unwrap_or_default();
    if !options.dry_run {
        if imported.outcomes.keys().all(|o| *o == Outcome::Repeated) {
            report.already_stored.push(path.to_path_buf());
        } else {
            report.imported.push(path.to_path_buf());
        }
        report.position = report.position.latest(importer.writer.committed_position());
        // The walk finds what the pack brought; this only wakes it.
        received(ReceivedFiles { inputs: Vec::new() })?;
    }
    report.packs.push(PackImport {
        path: path.to_path_buf(),
        pack: pack.id,
        outcomes: imported
            .outcomes
            .iter()
            .map(|(outcome, count)| (outcome.as_str().to_owned(), *count))
            .collect(),
        conflicts: imported.conflicts,
        omissions: pack
            .manifest
            .omissions
            .iter()
            .map(ToString::to_string)
            .collect(),
        records: pack.manifest.counts,
    });
    Ok(())
}

/// The packs that brought inputs, whose reading only begins now.
pub(super) fn unread(report: &ImportReport) -> Vec<PathBuf> {
    report
        .packs
        .iter()
        .filter(|pack| {
            pack.records.contains_key("entry")
                && pack.outcomes.contains_key(Outcome::Accepted.as_str())
        })
        .map(|pack| pack.path.clone())
        .collect()
}
