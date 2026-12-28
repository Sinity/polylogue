//! `archive/archive.json`: the archive's identity, its mode and which archive
//! files exist. It is written first when an archive is created, so a crash
//! cannot leave archive files without it, and rewritten whole (written aside,
//! synced, renamed) when files were created. A file's version is in the file.
use crate::paths::HomePaths;
use crate::source::ArchiveSchema;
use crate::{Result, StoreError};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::Write as _;

polylogue_model::stored_names! {
    /// The mode the archive was created in; an archive is opened only in its
    /// recorded mode.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Mode {
        Standalone => "standalone",
        Primary => "primary",
    }
}

impl std::fmt::Display for Mode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// An archive's identity: 32 hex digits, random, written once into
/// `archive.json` when the archive is created. Every archive file and every
/// index of the archive records it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(transparent)]
pub struct ArchiveId(pub String);

/// The layout of `archive.json` and of the directory it is in.
const VERSION: u32 = 1;

/// The contents of `archive.json`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ArchiveJson {
    pub polylogue_archive: u32,
    pub mode: Mode,
    pub archive_id: ArchiveId,
    /// The archive files that were created. One that is gone was lost.
    pub files: BTreeSet<ArchiveSchema>,
    /// Set once the archive was started with its authored writes held.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authored_writes: Option<super::write_hold::AuthoredWrites>,
}

/// Every archive this build opens is standalone; primary mode is not built
/// in this version (`docs/primary-mode.md`).
const REQUESTED: Mode = Mode::Standalone;

pub(crate) fn read(paths: &HomePaths) -> Result<Option<ArchiveJson>> {
    let path = paths.archive_json();
    match fs::read(&path) {
        Ok(bytes) => {
            let damaged = |error| StoreError::stored_data(format!("{}: {error}", path.display()));
            let json: serde_json::Value = serde_json::from_slice(&bytes).map_err(damaged)?;
            if json["polylogue_archive"] != VERSION {
                return Err(StoreError::OtherLayout { path });
            }
            serde_json::from_value(json).map(Some).map_err(damaged)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// Writes `json` beside `archive.json`, syncs it, renames it over and syncs
/// the directory.
pub(crate) fn write(paths: &HomePaths, json: &ArchiveJson) -> Result<()> {
    let dir = paths.archive_dir();
    fs::create_dir_all(&dir)?;
    let mut temporary = tempfile::NamedTempFile::new_in(&dir)?;
    serde_json::to_writer_pretty(temporary.as_file_mut(), json)?;
    temporary.write_all(b"\n")?;
    temporary.as_file().sync_all()?;
    temporary
        .persist(paths.archive_json())
        .map_err(|error| error.error)?;
    File::open(&dir)?.sync_all()?;
    Ok(())
}

/// Refuses an `archive/` that holds files but no `archive.json`.
pub(crate) fn check_layout(paths: &HomePaths) -> Result<()> {
    let dir = paths.archive_dir();
    if !paths.archive_json().exists() && dir.is_dir() && fs::read_dir(&dir)?.next().is_some() {
        return Err(StoreError::stored_data(format!(
            "{} holds files but no archive.json; it is left as it was",
            dir.display()
        )));
    }
    Ok(())
}

/// Reads `archive.json`, checking the mode, or creates it with a new random
/// identity and no files yet. The caller holds the archive lock.
pub(crate) fn open(paths: &HomePaths) -> Result<ArchiveJson> {
    if let Some(json) = read(paths)? {
        if json.mode != REQUESTED {
            return Err(polylogue_model::Reason::ArchiveModeMismatch {
                archive: paths.home().display().to_string(),
                recorded: json.mode.to_string(),
                requested: REQUESTED.to_string(),
            }
            .into());
        }
        return Ok(json);
    }
    create(paths, ArchiveId(uuid::Uuid::new_v4().simple().to_string()))
}

/// Writes the record of a new archive that has no files yet.
pub(crate) fn create(paths: &HomePaths, archive_id: ArchiveId) -> Result<ArchiveJson> {
    let json = ArchiveJson {
        polylogue_archive: VERSION,
        mode: REQUESTED,
        archive_id,
        files: BTreeSet::new(),
        authored_writes: None,
    };
    write(paths, &json)?;
    Ok(json)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn archive_json_is_created_once_and_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let paths = HomePaths::of(dir.path());
        check_layout(&paths).unwrap();
        let created = open(&paths).unwrap();
        assert_eq!(created.archive_id.0.len(), 32);
        assert_eq!(open(&paths).unwrap(), created);
        let mut raised = created.clone();
        raised.files.insert(ArchiveSchema::Inputs);
        write(&paths, &raised).unwrap();
        assert_eq!(read(&paths).unwrap(), Some(raised));
    }

    /// Another layout's file is refused by name, a damaged one as damaged.
    #[test]
    fn archive_json_of_another_layout_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let paths = HomePaths::of(dir.path());
        std::fs::create_dir_all(paths.archive_dir()).unwrap();
        for text in [
            r#"{"polylogue_archive":2,"later":true}"#,
            r#"{"mode":"standalone","archive_id":"0123456789abcdef0123456789abcdef"}"#,
            "[]",
        ] {
            std::fs::write(paths.archive_json(), text).unwrap();
            assert!(
                matches!(read(&paths), Err(StoreError::OtherLayout { .. })),
                "{text}"
            );
        }
        for text in ["", r#"{"polylogue_archive":1,"mode":"standalone"}"#] {
            std::fs::write(paths.archive_json(), text).unwrap();
            assert!(
                matches!(read(&paths), Err(StoreError::StoredValue { .. })),
                "{text}"
            );
        }
    }
}
