//! Every path of an archive home, defined once. Nothing else joins a file
//! name onto the home: `archive/` holds what cannot be rebuilt, `index/` what
//! is derived from it, `scratch/` work files the open path clears, and
//! `run-state.json` what the daemon saw of the files in its runs.
use std::path::{Path, PathBuf};

/// The size past which the inputs writer starts the next segment, after
/// the group that crossed it.
pub const SEGMENT_TARGET: u64 = 4 << 30;

/// The files of one archive home.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HomePaths {
    home: PathBuf,
}

impl HomePaths {
    pub fn of(home: &Path) -> Self {
        Self {
            home: home.to_path_buf(),
        }
    }

    pub fn home(&self) -> &Path {
        &self.home
    }

    /// Resolve existing ancestors before the archive directory itself exists.
    pub fn resolved_root(root: &Path) -> PathBuf {
        if let Ok(canonical) = root.canonicalize() {
            return canonical;
        }
        match (root.parent(), root.file_name()) {
            (Some(parent), Some(name)) => {
                let parent = if parent.as_os_str().is_empty() {
                    Path::new(".")
                } else {
                    parent
                };
                Self::resolved_root(parent).join(name)
            }
            _ => root.to_path_buf(),
        }
    }

    /// Whether a daemon holds this archive's writer lock. A daemon takes
    /// the lock before it opens the archive and binds its socket, so a held
    /// lock with no socket answering means a daemon is still starting.
    pub fn lock_held(&self) -> bool {
        let Ok(file) = std::fs::OpenOptions::new().read(true).open(self.lock()) else {
            return false;
        };
        match file.try_lock_shared() {
            Ok(()) => false,
            Err(std::fs::TryLockError::WouldBlock) => true,
            Err(std::fs::TryLockError::Error(_)) => false,
        }
    }

    /// Publishing an export or manifest must not add files to the archive.
    pub fn check_output(&self, path: &Path) -> crate::Result<()> {
        if Self::resolved_root(path).starts_with(Self::resolved_root(&self.archive_dir())) {
            return Err(crate::StoreError::invalid(
                "choose an output path outside archive/",
            ));
        }
        Ok(())
    }

    /// Exclude the writer for the duration of an offline operation.
    /// A backup can contain only archive/, with no owner file yet.
    pub(crate) fn stopped_guard(&self) -> crate::Result<std::fs::File> {
        if !self.archive_json().is_file() {
            return Err(crate::StoreError::invalid(
                "expected a home containing archive/archive.json",
            ));
        }
        let file = match std::fs::File::open(self.lock()) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                std::fs::OpenOptions::new()
                    .create(true)
                    .truncate(false)
                    .read(true)
                    .write(true)
                    .open(self.lock())?
            }
            Err(error) => return Err(error.into()),
        };
        match file.try_lock_shared() {
            Ok(()) => Ok(file),
            Err(std::fs::TryLockError::WouldBlock) => Err(crate::StoreError::Locked {
                path: self.home.clone(),
                holder: None,
            }),
            Err(std::fs::TryLockError::Error(error)) => Err(error.into()),
        }
    }

    /// The latest recorded walk per machine, outside any index read.
    pub fn source_walks(&self) -> crate::Result<Vec<polylogue_model::capture::FileWalk>> {
        crate::run_state::walks(&self.run_state())
    }

    /// A reader for immutable content by committed blob hash and range.
    pub fn blobs(&self) -> crate::blobs::Blobs {
        crate::blobs::Blobs::new(self.archive_dir(), self.inputs_db())
    }

    /// The daemon's lock: a file under flock holding its pid.
    pub fn lock(&self) -> PathBuf {
        self.home.join("lock")
    }

    /// Everything that cannot be rebuilt: what a backup copies.
    pub fn archive_dir(&self) -> PathBuf {
        self.home.join("archive")
    }

    /// The archive's mode, identity and the format of each archive file.
    pub fn archive_json(&self) -> PathBuf {
        self.archive_dir().join("archive.json")
    }

    pub fn inputs_db(&self) -> PathBuf {
        self.archive_dir().join("inputs.db")
    }

    pub fn authored_db(&self) -> PathBuf {
        self.archive_dir().join("authored.db")
    }

    pub fn queries_db(&self) -> PathBuf {
        self.archive_dir().join("queries.db")
    }

    pub fn vectors_db(&self) -> PathBuf {
        self.archive_dir().join("vectors.db")
    }

    pub fn segments_dir(&self) -> PathBuf {
        self.archive_dir().join("segments")
    }

    pub fn segment(&self, number: u32) -> PathBuf {
        self.archive_dir().join(segment_name(number))
    }

    /// The largest committed length any commit recorded for the current
    /// segment, written after each commit and synced at rotation and a clean stop (`bytes/segments.rs`).
    pub fn segment_committed_length(&self) -> PathBuf {
        self.segments_dir().join("committed-length")
    }

    /// Everything derived: deleting it starts the index empty.
    pub fn index_dir(&self) -> PathBuf {
        self.home.join("index")
    }

    pub fn index_db(&self) -> PathBuf {
        self.index_dir().join("index.db")
    }

    /// One full-text file beside the index that names its set.
    pub(crate) fn search_file(index_dir: &Path, set: &str) -> PathBuf {
        index_dir.join("search").join(set).join("output.db")
    }

    /// What the daemon saw of the files in its runs that the archive does
    /// not determine ([`crate::run_state`]).
    pub fn run_state(&self) -> PathBuf {
        self.home.join("run-state.json")
    }

    /// Disposable file positions at a proven inputs.db commit.
    pub(crate) fn watched_positions(&self) -> PathBuf {
        self.home.join("watched-positions.zst")
    }

    /// The comparison cache of tool-database reads: what each input's newest
    /// stored dump states, stamped with the revision it was built from
    /// (`tool_databases/catalog.rs`). Run state, not archive content:
    /// deleting it is always safe.
    pub fn tool_database_comparison(&self) -> PathBuf {
        self.home.join("tool-database-comparison.db")
    }

    /// The mapped search form of one embedding space's vectors, derived
    /// from `vectors.db` and kept beside the index generations.
    pub(crate) fn search_vectors(&self, file_name: &str) -> PathBuf {
        self.index_dir().join("vectors").join(file_name)
    }

    /// Work files, all deleted at open after the lock is taken.
    pub fn scratch_dir(&self) -> PathBuf {
        self.home.join("scratch")
    }

    /// Prepared encodings waiting for a put.
    pub fn staging_dir(&self) -> PathBuf {
        self.scratch_dir().join("staging")
    }
}

/// A segment's name as stored in `segment_file.name` and in each blob's
/// location: relative to the archive directory.
pub fn segment_name(number: u32) -> String {
    format!("segments/{number:08}.seg")
}

/// The number in a stored segment name; `None` for any other text.
pub fn segment_number(name: &str) -> Option<u32> {
    let digits = name.strip_prefix("segments/")?.strip_suffix(".seg")?;
    (digits.len() == 8 && digits.bytes().all(|b| b.is_ascii_digit()))
        .then(|| digits.parse().ok())
        .flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_names_round_trip_and_sort_by_number() {
        assert_eq!(segment_name(1), "segments/00000001.seg");
        assert_eq!(segment_number(&segment_name(42)), Some(42));
        assert!(segment_name(9) < segment_name(10));
        assert_eq!(segment_number("segments/current.hb"), None);
        assert_eq!(segment_number("segments/1.seg"), None);
    }

    #[test]
    fn the_three_directories_hold_their_files() {
        let paths = HomePaths::of(Path::new("/synthetic/home"));
        assert!(paths.inputs_db().starts_with(paths.archive_dir()));
        assert!(paths.segment(1).starts_with(paths.archive_dir()));
        assert!(HomePaths::search_file(&paths.index_dir(), "s").starts_with(paths.index_dir()));
        assert_eq!(paths.index_db().parent(), Some(paths.index_dir().as_path()));
        assert_eq!(paths.lock().parent(), Some(paths.home()));
    }
}
