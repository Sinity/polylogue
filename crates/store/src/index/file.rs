//! The installed index (`index/index.db`) and what it means
//! (docs/architecture.md, Durability: the index file). The archive's open
//! derives it from disk with [`IndexState::inspect`]; a process that opens
//! the archive without holding it uses [`IndexState::read_paths`].
//!
//! An index belongs to one archive: its meta holds the archive's identity
//! (`archive_id`, from `archive.json`) and the commits of `inputs.db` and
//! `authored.db` it has taken in (`inputs_commit`, `authored_commit`). An
//! index whose consulted history cannot be proved against both files is
//! never read: it is [`InstalledIndex::Unusable`], and the holder's open replaces
//! it with an empty index that catch-up fills, newest first. Why an index
//! started empty is kept in its meta (`index_start`) until its first fill
//! has finished, for `status` and for replies.
//!
//! Replacing the selector at `index/index.db` selects a complete directory
//! on the same filesystem. A crash leaves either the earlier index or the
//! new index selected. Unselected generations are collected on open.

use crate::archive::writer::Position;
use crate::paths::HomePaths;
use crate::source::ArchiveSchema;
use crate::{ConnExt as _, Result, StoreError};
use rusqlite::{Connection, OpenFlags};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::path::{Path, PathBuf};

pub use crate::archive::metadata::ArchiveId;

/// The index's meta key holding the identity of the archive it was built from.
pub(crate) const ARCHIVE_ID: &str = "archive_id";

/// The index's meta key holding the `inputs.db` commit it has taken in.
pub(crate) const INPUTS_COMMIT: &str = "inputs_commit";

/// The index's meta key holding the `authored.db` commit it has taken in.
pub(crate) const AUTHORED_COMMIT: &str = "authored_commit";

/// The index's meta key holding why it started empty.
const INDEX_START: &str = "index_start";

/// An inspection can leave the existing files in place when SQLite is busy.
pub(crate) const INSPECTION_WAIT: std::time::Duration = std::time::Duration::from_millis(100);

/// Why an index starts empty, or why the installed one cannot be read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum IndexStart {
    /// No index file: a new archive, or `index/` was deleted.
    NoIndex,
    /// Its `base` or `parse` group differs from this build's
    /// ([`crate::schema::groups::check_groups`]).
    TablesChanged,
    /// Built from another archive, or names none.
    OtherArchive,
    /// The archive cannot prove the history used by this generation.
    UnprovenHistory,
    /// It has taken in commits the archive files beside it do not have: an
    /// archive file was put back from an older copy.
    AheadOfArchive { index: Position, archive: Position },
}

impl std::fmt::Display for IndexStart {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoIndex => write!(f, "the archive had no index"),
            Self::TablesChanged => write!(f, "its base or parse tables changed in this version"),
            Self::OtherArchive => write!(f, "it was built from another archive"),
            Self::UnprovenHistory => {
                write!(f, "its input or authored history could not be verified")
            }
            Self::AheadOfArchive { index, archive } => write!(
                f,
                "it is ahead of its archive (index at inputs commit {}, authored commit {}; \
                 archive at {} and {})",
                index.inputs, index.authored, archive.inputs, archive.authored
            ),
        }
    }
}

impl IndexStart {
    /// Why an opened index must start again, for the refusals that mean
    /// "another base schema". Any other error is not a reason to replace it.
    pub(crate) fn of(error: &StoreError) -> Option<Self> {
        match error {
            StoreError::IndexStartsEmpty
            | StoreError::OtherFormat {
                database: "index", ..
            } => Some(Self::TablesChanged),
            _ => None,
        }
    }

    /// Why the index `index` started empty, as its meta records it.
    pub(crate) fn recorded(index: &Connection) -> Result<Option<Self>> {
        if !index.exists(
            "SELECT EXISTS(SELECT 1 FROM main.sqlite_schema WHERE type='table' AND name='meta')",
            [],
        )? {
            return Ok(None);
        }
        crate::meta_get(index, INDEX_START)?
            .map(|value| serde_json::from_str(&value).map_err(StoreError::from))
            .transpose()
    }
}

/// The index at `index/index.db`, as this build reads it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum InstalledIndex {
    /// No index file.
    None,
    /// An index of this archive that this build reads, at the commits it
    /// has taken in.
    Current {
        archive: ArchiveId,
        position: Position,
    },
    /// An index this build does not read. Reads answer `index_building`
    /// until the holder's open replaces it with an empty one.
    Unusable { why: IndexStart },
}

impl InstalledIndex {
    pub(crate) fn is_current(&self) -> bool {
        matches!(self, Self::Current { .. })
    }
}

/// The installed index and what it means: what `status` shows of the index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct IndexState {
    pub installed: InstalledIndex,
}

/// What the holder's open found of the installed index.
pub(crate) struct Inspected {
    pub(crate) files: IndexState,
    /// The reader that inspected it, kept until the writer has opened.
    pub(crate) connection: Option<Connection>,
    /// Its full-text files are missing or belong to another set.
    pub(crate) search_files_invalid: bool,
}

impl IndexState {
    /// Inspects the installed file and keeps its SQLite log open while
    /// the writer opens its own connection. Full-text files that are
    /// missing or belong to another set leave the index current: the
    /// holder's open gives it a new set and queues the `search` group.
    pub(crate) fn inspect(
        paths: &HomePaths,
        archive: &ArchiveId,
        mut step: impl FnMut(&'static str),
    ) -> Result<Inspected> {
        step("opening and checking the installed index reader");
        let index = open_installed(&paths.index_db())?;
        let files = Self {
            installed: installed_in(index.as_ref(), paths, Some(archive))?,
        };
        let mut search_files_invalid = false;
        if files.serves() {
            step("opening and checking the installed search files");
            let conn = index.as_ref().expect("an installed index has a connection");
            conn.busy_timeout(INSPECTION_WAIT)?;
            let search = crate::search::files::attach(conn)
                .and_then(|()| crate::search::files::verify_identity(conn))
                .and_then(|()| crate::search::files::verify_prose(conn));
            conn.busy_timeout(crate::archive::BUSY_TIMEOUT)?;
            if let Err(error) = search {
                if !invalid_index_data(&error) {
                    return Err(error);
                }
                crate::log!(
                    warning,
                    "index: installed full-text files are invalid, search is filled again: {error}"
                );
                search_files_invalid = true;
            }
        }
        Ok(Inspected {
            files,
            connection: index,
            search_files_invalid,
        })
    }

    /// Inspect the actual opened catalog, whether selected or private.
    pub(crate) fn read_paths(paths: &HomePaths) -> Result<Self> {
        let index = open_installed(&paths.index_db())?;
        Self::check(paths, index.as_ref())
    }

    pub(crate) fn check(paths: &HomePaths, index: Option<&Connection>) -> Result<Self> {
        let archive = crate::archive::metadata::read(paths)?;
        Ok(Self {
            installed: installed_in(index, paths, archive.as_ref().map(|json| &json.archive_id))?,
        })
    }

    /// Whether reads are served from `index/index.db`.
    pub fn serves(&self) -> bool {
        self.installed.is_current()
    }

    /// Why no index can be read, if none can.
    pub fn reason(&self) -> Option<IndexStart> {
        match &self.installed {
            InstalledIndex::None => Some(IndexStart::NoIndex),
            InstalledIndex::Unusable { why } => Some(why.clone()),
            InstalledIndex::Current { .. } => None,
        }
    }
}

/// The committed `inputs.db` and `authored.db` positions of the archive
/// under `paths`, read on a connection of their own.
pub(crate) fn archive_sources(paths: &HomePaths) -> Result<Connection> {
    let conn = Connection::open_in_memory()?;
    crate::source::attach(
        &conn,
        paths,
        &[ArchiveSchema::Inputs, ArchiveSchema::Authored],
    )?;
    Ok(conn)
}

#[cfg(test)]
pub(crate) fn archive_position(paths: &HomePaths) -> Result<Position> {
    position(&archive_sources(paths)?)
}

pub(crate) fn position(conn: &Connection) -> Result<Position> {
    Ok(Position {
        inputs: crate::source::commit_number(conn, ArchiveSchema::Inputs)?,
        authored: crate::source::commit_number(conn, ArchiveSchema::Authored)?,
        queries: 0,
    })
}

/// Defects in the index files themselves. Lock and access failures leave
/// the files in place for a later attempt.
pub(crate) fn invalid_index_data(error: &StoreError) -> bool {
    match error {
        StoreError::Io(error) => error.kind() == std::io::ErrorKind::NotFound,
        StoreError::StoredValue { .. } | StoreError::Invalid(_) => true,
        StoreError::Sqlite(error) => {
            use rusqlite::{Error, ErrorCode};
            matches!(
                error.sqlite_error_code(),
                Some(ErrorCode::DatabaseCorrupt | ErrorCode::NotADatabase | ErrorCode::Unknown)
            ) || matches!(
                error,
                Error::QueryReturnedNoRows
                    | Error::InvalidColumnType(..)
                    | Error::FromSqlConversionFailure(..)
                    | Error::IntegralValueOutOfRange(..)
            )
        }
        error => IndexStart::of(error).is_some(),
    }
}

/// The index instance stored in the main database.
#[cfg(test)]
pub(crate) fn read_index_instance(index: &Connection) -> Result<String> {
    crate::meta_get(index, "index_instance")?
        .filter(|generation| !generation.is_empty())
        .ok_or_else(|| StoreError::stored_data("the index names no generation"))
}

/// The archive commits taken in by the index (`queries` is never taken in).
pub(crate) fn index_position(index: &Connection) -> Result<Position> {
    let commit = |key: &str| -> Result<u64> {
        crate::meta_get(index, key)?
            .map(|kept| {
                kept.parse().map_err(|error| {
                    StoreError::stored_data(format!("the index's {key} is not a number: {error}"))
                })
            })
            .transpose()
            .and_then(|value| {
                value.ok_or_else(|| StoreError::stored_data(format!("the index lacks {key}")))
            })
    };
    Ok(Position {
        inputs: commit(INPUTS_COMMIT)?,
        authored: commit(AUTHORED_COMMIT)?,
        queries: 0,
    })
}

/// Records in a new index why it started empty, which archive it is built
/// from, and that it has taken in no commit yet.
pub(crate) fn record_start(
    index: &Connection,
    start: &IndexStart,
    archive: &ArchiveId,
) -> Result<()> {
    crate::meta_set(index, INDEX_START, serde_json::to_string(start)?)?;
    crate::meta_set(index, ARCHIVE_ID, &archive.0)?;
    crate::meta_set(index, INPUTS_COMMIT, "0")?;
    crate::meta_set(index, AUTHORED_COMMIT, "0")?;
    crate::archive::commit_identity::start(index)
}

/// Forgets why `index` started empty once its first fill has finished: a
/// recorded start means the fill is still running, which is what replies
/// and the status headline say (docs/operations.md, What it shows).
pub(crate) fn clear_start(index: &Connection) -> Result<bool> {
    let ended = index.execute("DELETE FROM main.meta WHERE key = ?1", [INDEX_START])? != 0;
    if ended {
        crate::search::files::mark_refill(index)?;
    }
    Ok(ended)
}

fn open_installed(path: &Path) -> Result<Option<Connection>> {
    if !path.try_exists()? {
        return Ok(None);
    }
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY
            | OpenFlags::SQLITE_OPEN_NO_MUTEX
            | OpenFlags::SQLITE_OPEN_URI,
    )?;
    conn.set_db_config(
        rusqlite::config::DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE,
        true,
    )?;
    conn.busy_timeout(crate::archive::BUSY_TIMEOUT)?;
    Ok(Some(conn))
}

fn installed_in(
    index: Option<&Connection>,
    paths: &HomePaths,
    archive: Option<&ArchiveId>,
) -> Result<InstalledIndex> {
    let Some(conn) = index else {
        return Ok(InstalledIndex::None);
    };
    // Pin the catalog first. A concurrent commit cannot pair an earlier
    // proof with later progress, or put this snapshot ahead of the source.
    let snapshot = conn.unchecked_transaction()?;
    let conn = &*snapshot;
    // An empty file: an index whose creation did not commit.
    if !conn.exists(
        "SELECT EXISTS(SELECT 1 FROM main.sqlite_schema WHERE type='table' AND name='meta')",
        [],
    )? {
        return Ok(InstalledIndex::None);
    }
    let Some(archive) = archive else {
        return Ok(InstalledIndex::Unusable {
            why: IndexStart::OtherArchive,
        });
    };
    let Some(built_from) = crate::meta_get(conn, ARCHIVE_ID)? else {
        return Ok(InstalledIndex::Unusable {
            why: IndexStart::OtherArchive,
        });
    };
    if built_from != archive.0 {
        return Ok(InstalledIndex::Unusable {
            why: IndexStart::OtherArchive,
        });
    }
    if conn.path().and_then(|path| Path::new(path).parent())
        == Some(paths.index_dir().canonicalize()?.as_path())
    {
        return Ok(InstalledIndex::Unusable {
            why: IndexStart::TablesChanged,
        });
    }
    let taken_in = match index_position(conn) {
        Ok(position) => position,
        Err(StoreError::StoredValue { .. }) => {
            return Ok(InstalledIndex::Unusable {
                why: IndexStart::UnprovenHistory,
            });
        }
        Err(error) => return Err(error),
    };
    let source = archive_sources(paths)?;
    let source = source.unchecked_transaction()?;
    let position = position(&source)?;
    if taken_in.inputs > position.inputs || taken_in.authored > position.authored {
        return Ok(InstalledIndex::Unusable {
            why: IndexStart::AheadOfArchive {
                index: taken_in,
                archive: position,
            },
        });
    }
    if !crate::archive::commit_identity::matches(conn, &source, taken_in, position)? {
        return Ok(InstalledIndex::Unusable {
            why: IndexStart::UnprovenHistory,
        });
    }
    Ok(InstalledIndex::Current {
        archive: archive.clone(),
        position: taken_in,
    })
}

pub(crate) fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

pub(crate) fn remove(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

pub(crate) fn sync_directory(dir: &Path) -> Result<()> {
    File::open(dir)?.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests;
