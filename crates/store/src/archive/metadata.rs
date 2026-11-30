//! `archive/archive.json`: the archive's mode, its identity and the format of
//! each archive file. It is written first when an archive is created, so a
//! crash cannot leave archive files without it, and rewritten whole (written
//! aside, synced, renamed) when a file's format is raised.
use crate::paths::HomePaths;
use crate::source::ArchiveSchema;
use crate::{Result, StoreError};
use serde::{Deserialize, Serialize};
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

/// The format each archive file is at (0: not created yet).
#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Formats {
    pub inputs: u32,
    pub authored: u32,
    pub queries: u32,
    pub vectors: u32,
}

impl Formats {
    pub fn get(&self, schema: ArchiveSchema) -> u32 {
        match schema {
            ArchiveSchema::Inputs => self.inputs,
            ArchiveSchema::Authored => self.authored,
            ArchiveSchema::Queries => self.queries,
            ArchiveSchema::Vectors => self.vectors,
        }
    }

    pub fn set(&mut self, schema: ArchiveSchema, format: u32) {
        match schema {
            ArchiveSchema::Inputs => self.inputs = format,
            ArchiveSchema::Authored => self.authored = format,
            ArchiveSchema::Queries => self.queries = format,
            ArchiveSchema::Vectors => self.vectors = format,
        }
    }
}

/// The contents of `archive.json`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ArchiveJson {
    pub mode: Mode,
    pub archive_id: ArchiveId,
    pub formats: Formats,
}

/// Every archive this build opens is standalone; primary mode is not built
/// in this version (`docs/primary-mode.md`).
const REQUESTED: Mode = Mode::Standalone;

pub(crate) fn read(paths: &HomePaths) -> Result<Option<ArchiveJson>> {
    let path = paths.archive_json();
    match fs::read(&path) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|error| StoreError::stored_data(format!("{}: {error}", path.display()))),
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

/// Refuses a home in the earlier layout, and an `archive/` that holds files
/// but no `archive.json`.
pub(crate) fn check_layout(paths: &HomePaths) -> Result<()> {
    if let Some(path) = paths.earlier_layout() {
        return Err(StoreError::EarlierLayout {
            path: path.display().to_string(),
        });
    }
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
/// identity and no file formats yet. The caller holds the archive lock.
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
    let json = ArchiveJson {
        mode: REQUESTED,
        archive_id: ArchiveId(uuid::Uuid::new_v4().simple().to_string()),
        formats: Formats::default(),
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
        raised.formats.set(ArchiveSchema::Inputs, 1);
        write(&paths, &raised).unwrap();
        assert_eq!(read(&paths).unwrap(), Some(raised));
    }

    #[test]
    fn a_home_in_the_earlier_layout_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("archive.db"), b"").unwrap();
        assert!(matches!(
            check_layout(&HomePaths::of(dir.path())),
            Err(StoreError::EarlierLayout { .. })
        ));
    }
}
