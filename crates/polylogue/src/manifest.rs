//! A revision manifest is published only after the last revision is hashed.
use polylogue_store::verify::{ProblemKind, Verification};
use std::io::Write;
use std::path::Path;

pub(crate) fn write(
    path: &Path,
    verify: impl FnOnce(&mut dyn Write) -> polylogue_store::Result<Verification>,
) -> polylogue_store::Result<Verification> {
    let mut file = new_manifest(path).map_err(polylogue_store::StoreError::invalid)?;
    let found = {
        let mut out = std::io::BufWriter::new(file.as_file_mut());
        let found = verify(&mut out)?;
        out.flush()?;
        found
    };
    if found.manifest.is_some()
        && !found
            .problems
            .iter()
            .any(|problem| problem.kind == ProblemKind::RevisionUnreadable)
    {
        file.as_file().sync_all()?;
        file.persist_noclobber(path).map_err(|e| e.error)?;
    }
    Ok(found)
}

/// A temporary file beside `path`, which must name a new file in an
/// existing directory.
fn new_manifest(path: &Path) -> Result<tempfile::NamedTempFile, String> {
    if !path.is_absolute() {
        return Err("the manifest path must be absolute".into());
    }
    if path.symlink_metadata().is_ok() {
        return Err(format!("{} already exists", path.display()));
    }
    let directory = path
        .parent()
        .ok_or_else(|| format!("{} has no directory", path.display()))?;
    tempfile::Builder::new()
        .prefix(".polylogue-manifest-")
        .tempfile_in(directory)
        .map_err(|e| format!("cannot write in {}: {e}", directory.display()))
}
