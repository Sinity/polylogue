//! The index files as the open and a second process derive them
//! (docs/architecture.md, Durability: the index file).
use super::*;
use crate::archive::{Archive, cache, open_read, open_write};
use crate::{ReadPool, StoreError, Writer};

/// An archive at `root` with an installed index.
fn built(root: &Path) {
    let (archive, _lock) = Archive::open_or_create(root).unwrap();
    crate::fixture::install_empty_rebuild(&archive, &Writer::start(&archive).unwrap().sender())
        .unwrap();
}

fn archive_id(root: &Path) -> ArchiveId {
    archive_identity(&open_read(&root.join("archive.db")).unwrap())
        .unwrap()
        .0
}

/// The record position the installed index has taken in, read from its meta.
fn position(root: &Path) -> u64 {
    crate::meta_get(
        &open_read(&root.join("index.db")).unwrap(),
        ARCHIVE_POSITION,
    )
    .unwrap()
    .map_or(0, |kept| kept.parse().unwrap())
}

fn set_index_meta(root: &Path, key: &str, value: &str) {
    let index = open_write(&root.join("index.db"), cache::SETUP).unwrap();
    crate::meta_set(&index, key, value).unwrap();
}

fn served_reason(archive: &Archive) -> RebuildReason {
    match ReadPool::serving(archive, 1, 8 << 20).unwrap().reader() {
        Err(StoreError::IndexBuilding(build)) => build.reason,
        other => panic!("expected index_building, got {:?}", other.err()),
    }
}

#[test]
fn an_installed_index_is_current_beside_its_archive() {
    let dir = tempfile::tempdir().unwrap();
    built(dir.path());
    assert_eq!(
        IndexFiles::read_files(dir.path(), true).unwrap(),
        IndexFiles {
            installed: Installed::Current {
                archive: archive_id(dir.path()),
                position: Position(position(dir.path())),
            },
            rebuilding: Rebuilding::No,
        }
    );
}

#[test]
fn a_removed_index_can_be_rebuilt_with_its_old_wal_present() {
    let dir = tempfile::tempdir().unwrap();
    built(dir.path());
    let paths = Paths::of(dir.path());
    let writer = crate::archive::open_runtime_writer(&paths.index, cache::SETUP).unwrap();
    crate::meta_set(&writer, "only_in_the_old_index", "old").unwrap();
    drop(writer);
    let old_wal = with_suffix(&paths.index, "-wal");
    assert!(std::fs::metadata(&old_wal).unwrap().len() > 0);
    std::fs::remove_file(&paths.index).unwrap();

    built(dir.path());

    let current = open_read(&paths.index).unwrap();
    assert!(
        crate::meta_get(&current, "only_in_the_old_index")
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        IndexFiles::read_files(dir.path(), true).unwrap().installed,
        Installed::Current { .. }
    ));
}

/// An index is tied to its archive by the identity in both files' meta,
/// never by where the directory is: a copy built elsewhere and moved into
/// place is the installed index.
#[test]
fn an_index_moved_with_its_archive_stays_current() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("built-here");
    let moved = dir.path().join("moved-here");
    built(&first);
    let id = archive_id(&first);
    std::fs::rename(&first, &moved).unwrap();
    let (archive, _lock) = Archive::open_or_create(&moved).unwrap();
    assert_eq!(
        archive.index_files().unwrap(),
        IndexFiles {
            installed: Installed::Current {
                archive: id,
                position: Position(position(&moved)),
            },
            rebuilding: Rebuilding::No,
        }
    );
    assert_eq!(archive.index_build(), None);
    assert!(!moved.join(DIR).exists());
}

#[test]
fn an_index_of_another_archive_is_replaced_by_a_rebuild() {
    let dir = tempfile::tempdir().unwrap();
    built(dir.path());
    set_index_meta(dir.path(), ARCHIVE_ID, "0123456789abcdef0123456789abcdef");
    assert_eq!(
        IndexFiles::read_files(dir.path(), true).unwrap().installed,
        Installed::Unusable {
            why: RebuildReason::OtherArchive
        }
    );
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    assert_eq!(
        archive.index_files().unwrap().rebuilding,
        Rebuilding::Writing {
            reason: RebuildReason::OtherArchive
        }
    );
    assert_eq!(served_reason(&archive), RebuildReason::OtherArchive);
    crate::fixture::install_empty_rebuild(&archive, &Writer::start(&archive).unwrap().sender())
        .unwrap();
    assert_eq!(
        archive.index_files().unwrap(),
        IndexFiles {
            installed: Installed::Current {
                archive: archive_id(dir.path()),
                position: Position(position(dir.path())),
            },
            rebuilding: Rebuilding::No,
        }
    );
}

/// `archive.db` put back from an older copy is behind the index beside it.
#[test]
fn an_index_ahead_of_its_archive_is_replaced_by_a_rebuild() {
    let dir = tempfile::tempdir().unwrap();
    built(dir.path());
    let archive_position =
        crate::write_counter(&open_read(&dir.path().join("archive.db")).unwrap()).unwrap() as u64;
    let ahead = archive_position + 7;
    set_index_meta(dir.path(), ARCHIVE_POSITION, &ahead.to_string());
    let why = RebuildReason::AheadOfArchive {
        index: ahead,
        archive: archive_position,
    };
    assert_eq!(
        IndexFiles::read_files(dir.path(), true).unwrap().installed,
        Installed::Unusable { why: why.clone() }
    );
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    assert_eq!(served_reason(&archive), why);
    assert_eq!(archive.index_build().unwrap().reason, why);
}

#[test]
fn serving_open_does_not_install_a_ready_index_from_another_archive() {
    let dir = tempfile::tempdir().unwrap();
    built(dir.path());
    let paths = Paths::of(dir.path());
    std::fs::create_dir(&paths.dir).unwrap();
    std::fs::copy(&paths.index, &paths.ready).unwrap();
    {
        let ready = open_write(&paths.ready, cache::SETUP).unwrap();
        crate::meta_set(&ready, ARCHIVE_ID, "a different archive").unwrap();
    }
    let expected = IndexFiles::read_files(dir.path(), true).unwrap().installed;
    let (archive, _lock) = Archive::open_for_serving(dir.path()).unwrap();
    assert_eq!(
        archive.index_files().unwrap(),
        IndexFiles {
            installed: expected,
            rebuilding: Rebuilding::No
        }
    );
    assert!(!paths.dir.exists());
    let reads = ReadPool::serving(&archive, 1, 8 << 20).unwrap();
    reads.reader().unwrap().status(&[]).unwrap();
}

#[test]
fn serving_open_keeps_the_incumbent_if_the_ready_index_cannot_be_used() {
    for variant in ["valid", "missing", "swapped", "foreign", "busy"] {
        let dir = tempfile::tempdir().unwrap();
        built(dir.path());
        let paths = Paths::of(dir.path());
        let incumbent = open_read(&paths.index).unwrap();
        let incumbent_generation = index_generation(&incumbent).unwrap();
        let original_search = crate::search::files::paths(&incumbent).unwrap().unwrap();
        drop(incumbent);
        std::fs::create_dir(&paths.dir).unwrap();
        std::fs::copy(&paths.index, &paths.ready).unwrap();
        let ready_generation = uuid::Uuid::now_v7().to_string();
        let directory = format!("search-{}", uuid::Uuid::now_v7().simple());
        {
            let ready = Connection::open(&paths.ready).unwrap();
            crate::meta_set(&ready, "index_instance", &ready_generation).unwrap();
            crate::meta_set(&ready, "search_files", &directory).unwrap();
        }
        let search = dir.path().join(directory);
        std::fs::create_dir(&search).unwrap();
        for (number, original) in original_search.iter().enumerate() {
            std::fs::copy(original, search.join(format!("{number}.db"))).unwrap();
        }
        let mut locked = None;
        match variant {
            "missing" => std::fs::remove_file(search.join("0.db")).unwrap(),
            "swapped" => {
                std::fs::rename(search.join("0.db"), search.join("swap")).unwrap();
                std::fs::rename(search.join("1.db"), search.join("0.db")).unwrap();
                std::fs::rename(search.join("swap"), search.join("1.db")).unwrap();
            }
            "foreign" => {
                let other = tempfile::tempdir().unwrap();
                built(other.path());
                let index = open_read(&Paths::of(other.path()).index).unwrap();
                let files = crate::search::files::paths(&index).unwrap().unwrap();
                std::fs::copy(&files[0], search.join("0.db")).unwrap();
            }
            "busy" => {
                let lock = Connection::open(&paths.ready).unwrap();
                lock.pragma_update(None, "locking_mode", "exclusive")
                    .unwrap();
                lock.execute_batch("BEGIN EXCLUSIVE").unwrap();
                locked = Some(lock);
            }
            "valid" => {}
            _ => unreachable!(),
        }

        let (archive, _lock) = Archive::open_for_serving(dir.path()).unwrap();
        let reads = ReadPool::serving(&archive, 1, 8 << 20).unwrap();
        let reader = reads.reader().unwrap();
        let expected = if variant == "valid" {
            &ready_generation
        } else {
            &incumbent_generation
        };
        assert_eq!(
            &reader.change_position().unwrap().index_instance,
            expected,
            "{variant}"
        );
        drop(reader);
        if let Some(locked) = locked {
            assert!(paths.ready.exists());
            assert!(archive.index_status().unwrap().install_failure.is_some());
            let pipeline = ReadPool::open(&archive).unwrap();
            assert_eq!(
                pipeline
                    .reader()
                    .unwrap()
                    .change_position()
                    .unwrap()
                    .index_instance,
                incumbent_generation,
            );
            drop(pipeline);
            drop(locked);
            let writer = Writer::start(&archive).unwrap();
            writer.sender().install().unwrap();
            assert_eq!(
                reads
                    .reader()
                    .unwrap()
                    .change_position()
                    .unwrap()
                    .index_instance,
                ready_generation,
            );
            assert!(archive.index_status().unwrap().install_failure.is_none());
        }
        assert!(!paths.dir.exists(), "{variant}");
        assert_eq!(search.exists(), matches!(variant, "valid" | "busy"));
    }
}

#[test]
fn serving_open_replaces_an_index_with_invalid_search_files() {
    for variant in ["missing", "swapped", "unidentified", "old format"] {
        let dir = tempfile::tempdir().unwrap();
        built(dir.path());
        let archive_identity = archive_id(dir.path());
        let paths = Paths::of(dir.path());
        let index = open_read(&paths.index).unwrap();
        let previous = index_generation(&index).unwrap();
        let search = crate::search::files::paths(&index).unwrap().unwrap();
        drop(index);

        let reason = match variant {
            "missing" => {
                std::fs::remove_file(&search[0]).unwrap();
                RebuildReason::InvalidSearchFiles
            }
            "swapped" => {
                let scratch = search[0].with_extension("swap");
                std::fs::rename(&search[0], &scratch).unwrap();
                std::fs::rename(&search[1], &search[0]).unwrap();
                std::fs::rename(&scratch, &search[1]).unwrap();
                RebuildReason::InvalidSearchFiles
            }
            "unidentified" | "old format" => {
                let index = Connection::open(&paths.index).unwrap();
                index
                    .execute("DELETE FROM meta WHERE key='search_set'", [])
                    .unwrap();
                if variant == "old format" {
                    let found = schema::INDEX_VERSION - 1;
                    index.pragma_update(None, "user_version", found).unwrap();
                    RebuildReason::FormatVersion {
                        found,
                        wanted: schema::INDEX_VERSION,
                    }
                } else {
                    RebuildReason::InvalidSearchFiles
                }
            }
            _ => unreachable!(),
        };
        assert_eq!(
            IndexFiles::read_files(dir.path(), true).unwrap(),
            IndexFiles {
                installed: Installed::Unusable {
                    why: reason.clone()
                },
                rebuilding: Rebuilding::No,
            },
            "{variant}",
        );

        let (archive, _lock) = Archive::open_for_serving(dir.path()).unwrap();
        assert!(archive.index_files().unwrap().serves(), "{variant}");
        assert_eq!(archive_id(dir.path()), archive_identity, "{variant}");
        let index = open_read(&paths.index).unwrap();
        assert_ne!(index_generation(&index).unwrap(), previous, "{variant}");
        assert_eq!(
            IndexRebuild::recorded(&index).unwrap().unwrap().reason,
            reason,
            "{variant}"
        );
        crate::search::files::verify_identity(&index).unwrap();
    }
}

#[test]
fn serving_open_leaves_an_index_with_a_busy_search_file_in_place() {
    let dir = tempfile::tempdir().unwrap();
    built(dir.path());
    let paths = Paths::of(dir.path());
    let index = open_read(&paths.index).unwrap();
    let previous = index_generation(&index).unwrap();
    let search = crate::search::files::paths(&index).unwrap().unwrap();
    drop(index);
    let locked = Connection::open(&search[0]).unwrap();
    locked
        .pragma_update(None, "locking_mode", "exclusive")
        .unwrap();
    locked.execute_batch("BEGIN EXCLUSIVE").unwrap();

    let error = Archive::open_for_serving(dir.path()).expect_err("search file is locked");
    assert!(matches!(
        error,
        StoreError::Sqlite(error) if matches!(
            error.sqlite_error_code(),
            Some(rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked)
        )
    ));
    assert!(!paths.catch_up.exists());
    assert!(!paths.dir.exists());

    drop(locked);
    let (archive, _lock) = Archive::open_for_serving(dir.path()).unwrap();
    assert!(archive.index_files().unwrap().serves());
    let index = open_read(&paths.index).unwrap();
    assert_eq!(index_generation(&index).unwrap(), previous);
    assert_eq!(
        crate::search::files::paths(&index).unwrap().unwrap(),
        search
    );
}

#[test]
fn serving_open_replaces_an_unusable_index_and_keeps_the_new_generation() {
    let dir = tempfile::tempdir().unwrap();
    built(dir.path());
    set_index_meta(dir.path(), ARCHIVE_ID, "an earlier archive");
    let instance = {
        let (archive, _lock) = Archive::open_for_serving(dir.path()).unwrap();
        assert!(archive.index_files().unwrap().serves());
        assert!(archive.index_build().is_none());
        let reads = ReadPool::serving(&archive, 1, 8 << 20).unwrap();
        reads
            .reader()
            .unwrap()
            .change_position()
            .unwrap()
            .index_instance
    };
    let (archive, _lock) = Archive::open_for_serving(dir.path()).unwrap();
    let reads = ReadPool::serving(&archive, 1, 8 << 20).unwrap();
    assert_eq!(
        reads
            .reader()
            .unwrap()
            .change_position()
            .unwrap()
            .index_instance,
        instance
    );
}

/// A process that does not hold the archive derives the same files the
/// daemon's open made: during a rebuild of an index this build reads, it is
/// served from the installed index; with no index, reads answer
/// `index_building` with the rebuild's reason.
#[test]
fn a_second_process_sees_the_files_the_open_made() {
    let dir = tempfile::tempdir().unwrap();
    {
        let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
        assert_eq!(
            IndexFiles::read_files(dir.path(), true).unwrap(),
            archive.index_files().unwrap()
        );
        assert_eq!(served_reason(&archive), RebuildReason::NoIndex);
        crate::fixture::install_empty_rebuild(&archive, &Writer::start(&archive).unwrap().sender())
            .unwrap();
    }
    // An extra index changes the schema but not its tables: this build
    // reads the file while a rebuild replaces it.
    open_write(&dir.path().join("index.db"), cache::SETUP)
        .unwrap()
        .execute_batch("CREATE INDEX synthetic_extra ON message(pk)")
        .unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let files = IndexFiles::read_files(dir.path(), true).unwrap();
    assert_eq!(files, archive.index_files().unwrap());
    assert_eq!(
        files.rebuilding,
        Rebuilding::Writing {
            reason: RebuildReason::SchemaDiffers
        }
    );
    assert!(files.serves());
    let pool = ReadPool::serving(&archive, 1, 8 << 20).unwrap();
    assert_eq!(pool.reader().unwrap().status(&[]).unwrap().messages, 0);
}

/// The reason is on disk from the rebuild's start: a stop before the
/// install leaves it, and the next open rebuilds for it, though the index
/// that gave it is no longer there to read.
#[test]
fn the_reason_of_a_rebuild_survives_a_stop() {
    let dir = tempfile::tempdir().unwrap();
    built(dir.path());
    set_index_meta(dir.path(), ARCHIVE_ID, "0123456789abcdef0123456789abcdef");
    drop(Archive::open_or_create(dir.path()).unwrap());
    for suffix in ["", "-wal", "-shm"] {
        let _ = std::fs::remove_file(with_suffix(&dir.path().join("index.db"), suffix));
    }
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    assert_eq!(
        archive.index_files().unwrap(),
        IndexFiles {
            installed: Installed::None,
            rebuilding: Rebuilding::Writing {
                reason: RebuildReason::OtherArchive
            },
        }
    );
    assert_eq!(served_reason(&archive), RebuildReason::OtherArchive);
}

/// An index of another format is unusable, replaced by a rebuild that
/// records why; the archive is not touched, and the old index stays
/// `index.db` until the swap.
#[test]
fn an_index_of_another_format_is_replaced_and_the_rebuild_records_why() {
    for (change, why) in [
        (
            "PRAGMA user_version = 26",
            RebuildReason::FormatVersion {
                found: 26,
                wanted: schema::INDEX_VERSION,
            },
        ),
        (
            "CREATE TABLE synthetic_older(value)",
            RebuildReason::SchemaDiffers,
        ),
        ("PRAGMA application_id = 0", RebuildReason::OlderFormat),
    ] {
        let dir = tempfile::tempdir().unwrap();
        built(dir.path());
        let index = open_write(&dir.path().join("index.db"), cache::SETUP).unwrap();
        index.execute_batch(change).unwrap();
        let previous = schema::index_identity(&index).unwrap();
        drop(index);
        let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
        assert_eq!(
            archive.index_files().unwrap(),
            IndexFiles {
                installed: Installed::Unusable { why: why.clone() },
                rebuilding: Rebuilding::Writing {
                    reason: why.clone()
                },
            },
            "{change}"
        );
        assert!(dir.path().join("index.db").exists(), "{change}");
        let record = IndexRebuild {
            reason: why.clone(),
            previous_schema: Some(previous),
            schema: schema::build_index_identity().unwrap(),
        };
        assert_eq!(rebuild_record(dir.path()).unwrap(), Some(record.clone()));
        crate::fixture::install_empty_rebuild(&archive, &Writer::start(&archive).unwrap().sender())
            .unwrap();
        let status = ReadPool::serving(&archive, 1, 8 << 20)
            .unwrap()
            .reader()
            .unwrap()
            .status(&[])
            .unwrap();
        assert_eq!(status.index_rebuild, Some(record), "{change}");
        assert!(!dir.path().join(DIR).exists(), "{change}");
    }
}

#[test]
fn a_rebuild_directory_with_no_reason_is_removed_at_the_next_open() {
    let dir = tempfile::tempdir().unwrap();
    built(dir.path());
    std::fs::create_dir(dir.path().join(DIR)).unwrap();
    std::fs::write(dir.path().join(DIR).join("reason.json.partial"), b"{").unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    assert!(!dir.path().join(DIR).exists());
    assert_eq!(archive.index_files().unwrap().rebuilding, Rebuilding::No);
}
