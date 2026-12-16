//! The installed index as the open and a second process derive it
//! (docs/architecture.md, Durability: the index file).
use super::*;
use crate::archive::index_build::Selection;
use crate::archive::{Archive, cache, open_write};

fn archive_id(archive: &Archive) -> ArchiveId {
    crate::archive::metadata::read(&archive.paths)
        .unwrap()
        .unwrap()
        .archive_id
}

fn set_index_meta(paths: &HomePaths, key: &str, value: &str) {
    let index = open_write(&paths.index_db(), cache::SETUP).unwrap();
    crate::meta_set(&index, key, value).unwrap();
}

fn recorded_start(paths: &HomePaths) -> Option<IndexStart> {
    IndexStart::recorded(&crate::archive::open_read(&paths.index_db()).unwrap()).unwrap()
}

#[test]
fn a_new_archive_opens_with_an_empty_current_index() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    assert_eq!(
        archive.index_state().unwrap(),
        IndexState {
            installed: InstalledIndex::Current {
                archive: archive_id(&archive),
                position: Position::default(),
            },
        }
    );
    assert_eq!(recorded_start(&archive.paths), Some(IndexStart::NoIndex));
    assert!(archive.paths.index_db().is_symlink());
}

#[test]
fn opening_replaces_a_flat_catalog_with_a_generation() {
    let dir = tempfile::tempdir().unwrap();
    let paths = {
        let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
        archive.paths.clone()
    };
    let indexed = paths.index_db().canonicalize().unwrap();
    let generation = indexed.parent().unwrap();
    std::fs::remove_file(paths.index_db()).unwrap();
    for entry in std::fs::read_dir(generation).unwrap() {
        let entry = entry.unwrap();
        std::fs::rename(entry.path(), paths.index_dir().join(entry.file_name())).unwrap();
    }
    std::fs::remove_dir(generation).unwrap();
    set_index_meta(&paths, "flat-marker", "present");

    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    assert!(archive.paths.index_db().is_symlink());
    let index = archive.open_index_read().unwrap();
    assert_eq!(crate::meta_get(&index, "flat-marker").unwrap(), None);
    crate::search::files::verify_identity(&index).unwrap();
}

#[test]
fn generation_selection_recovers_at_both_sides_of_the_rename() {
    for selected in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let paths = {
            let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
            archive.paths.clone()
        };
        let old = paths.index_db().canonicalize().unwrap();
        set_index_meta(&paths, ARCHIVE_ID, "0123456789abcdef0123456789abcdef");
        let point = if selected {
            "index.install.after_rename"
        } else {
            "index.install.before_rename"
        };
        crate::fault::arm(
            point,
            &dir.path().to_string_lossy(),
            crate::fault::Action::Fail,
            0,
            1,
        );
        assert!(Archive::open_or_create(dir.path()).is_err());
        let found = paths.index_db().canonicalize().unwrap();
        assert_eq!(found != old, selected);
        assert!(old.is_file());
        let abandoned = paths.index_dir().join("generation-0123456789abcdef");
        std::fs::create_dir(&abandoned).unwrap();
        std::fs::write(abandoned.join("index.db"), b"partial index").unwrap();

        let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
        assert!(archive.index_state().unwrap().serves());
        let index = archive.open_index_read().unwrap();
        crate::search::files::verify_identity(&index).unwrap();
        assert_eq!(
            index.path().map(Path::new),
            Some(paths.index_db().canonicalize().unwrap().as_path())
        );
        // Opening leaves unused files to the serving loop's collection.
        assert!(old.exists() && abandoned.exists());
        crate::archive::index_build::sweep(&archive).unwrap();
        assert!(!old.exists());
        assert!(!abandoned.exists());
        if selected {
            assert_eq!(paths.index_db().canonicalize().unwrap(), found);
        }
    }
}

#[test]
fn selecting_a_fresh_index_keeps_file_counts_and_walks_from_run_state() {
    use crate::read::{FileCount, FileCounts, FileState};
    use polylogue_model::capture::{Accessibility, FileWalk, RootFileCounts};

    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let stored = FileCounts {
        counts: vec![FileCount {
            origin: "claude-code".into(),
            state: FileState::ALL[0],
            count: 3,
            bytes: 900,
        }],
        from_previous_run: false,
    };
    let walk = FileWalk {
        version: 1,
        machine: "synthetic".into(),
        observed_at: polylogue_model::Timestamp::from_unix_ms(1_000).unwrap(),
        roots: vec![RootFileCounts {
            path_bytes: b"/work/morrow".to_vec(),
            status: Accessibility::Accessible,
            entries: Vec::new(),
            unavailable_paths: Vec::new(),
        }],
    };
    crate::run_state::record_counts(&archive.paths.run_state(), &stored).unwrap();
    crate::run_state::record_walk(&archive.paths.run_state(), &walk).unwrap();
    let expected = FileCounts {
        counts: vec![FileCount {
            bytes: 0,
            ..stored.counts[0].clone()
        }],
        from_previous_run: true,
    };

    let pool = crate::ReadPool::open(&archive).unwrap();
    let serving = pool.reader().unwrap();
    let original = serving.index_identity().unwrap();
    assert_eq!(serving.stored_file_counts().unwrap(), expected);
    assert_eq!(archive.source_walks().unwrap(), std::slice::from_ref(&walk));

    let replacement = archive.prepare_replacement().unwrap();
    let ready = archive
        .prepare_selection(replacement.clone(), Position::default())
        .unwrap()
        .unwrap();
    assert_eq!(pool.reader().unwrap().index_identity().unwrap(), original);
    assert!(matches!(
        archive
            .select_ready(&replacement, ready, None, || {})
            .unwrap(),
        Selection::Selected(Ok(()))
    ));

    let selected = pool.reader().unwrap();
    assert_ne!(selected.index_identity().unwrap(), original);
    assert_eq!(selected.stored_file_counts().unwrap(), expected);
    assert_eq!(archive.source_walks().unwrap(), [walk]);
    for reader in [&serving, &selected] {
        assert_eq!(
            reader.conn().unwrap().scalar::<u64>(
                "SELECT count(*) FROM main.sqlite_schema WHERE name IN ('file_census', 'file_walk')",
                [],
            ).unwrap(),
            0,
        );
    }
}

#[test]
fn an_old_index_stays_on_disk_until_its_pool_releases_it() {
    let dir = tempfile::tempdir().unwrap();
    let paths = {
        let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
        archive.paths.clone()
    };
    let pool = crate::ReadPool::observe(&crate::paths::HomePaths::of(dir.path())).unwrap();
    let reader = pool.reader().unwrap();
    let old = paths.index_db().canonicalize().unwrap();
    assert_eq!(
        reader.conn().unwrap().path().map(Path::new),
        Some(old.as_path())
    );
    open_write(&paths.index_db(), cache::SETUP)
        .unwrap()
        .execute_batch("PRAGMA user_version=999")
        .unwrap();

    {
        let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
        assert_ne!(paths.index_db().canonicalize().unwrap(), old);
        assert!(old.is_file());
        crate::search::files::verify_identity(reader.conn().unwrap()).unwrap();
        crate::search::files::verify_identity(&archive.open_index_read().unwrap()).unwrap();
    }
    drop(reader);
    drop(pool);
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    crate::archive::index_build::sweep(&archive).unwrap();
    assert!(!old.exists());
}

#[test]
fn an_index_moved_with_its_archive_stays_current() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("built-here");
    let moved = dir.path().join("moved-here");
    let generation = {
        let (archive, _lock) = Archive::open_or_create(&first).unwrap();
        read_index_instance(&crate::archive::open_read(&archive.paths.index_db()).unwrap()).unwrap()
    };
    std::fs::rename(&first, &moved).unwrap();
    let (archive, _lock) = Archive::open_or_create(&moved).unwrap();
    assert!(archive.index_state().unwrap().serves());
    // The same index file, not a new empty one.
    assert_eq!(
        read_index_instance(&crate::archive::open_read(&archive.paths.index_db()).unwrap())
            .unwrap(),
        generation
    );
}

#[test]
fn an_index_of_another_archive_is_replaced_by_an_empty_one() {
    let dir = tempfile::tempdir().unwrap();
    let paths = {
        let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
        archive.paths.clone()
    };
    set_index_meta(&paths, ARCHIVE_ID, "0123456789abcdef0123456789abcdef");
    assert_eq!(
        IndexState::read_paths(&paths).unwrap().installed,
        InstalledIndex::Unusable {
            why: IndexStart::OtherArchive
        }
    );
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    assert!(archive.index_state().unwrap().serves());
    assert_eq!(recorded_start(&paths), Some(IndexStart::OtherArchive));
}

/// An index file this layout did not make is replaced, and the new one
/// says its base changed; a table no group declares keeps the index.
#[test]
fn an_index_of_another_layout_is_replaced_and_says_its_tables_changed() {
    for (change, replaced) in [
        ("PRAGMA user_version=999", true),
        ("PRAGMA application_id=0", true),
        ("CREATE TABLE synthetic_schema(value)", false),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let paths = {
            let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
            archive.paths.clone()
        };
        let index = open_write(&paths.index_db(), cache::SETUP).unwrap();
        crate::meta_set(&index, "kept-marker", "present").unwrap();
        index.execute_batch(change).unwrap();
        drop(index);
        let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
        assert!(archive.index_state().unwrap().serves(), "{change}");
        let marker = crate::meta_get(
            &crate::archive::open_read(&paths.index_db()).unwrap(),
            "kept-marker",
        )
        .unwrap();
        assert_eq!(marker.is_none(), replaced, "{change}");
        let expected = if replaced {
            IndexStart::TablesChanged
        } else {
            IndexStart::NoIndex
        };
        assert_eq!(recorded_start(&paths), Some(expected), "{change}");
    }
}

/// An archive file put back from an older copy is behind the index beside it.
#[test]
fn an_index_ahead_of_its_archive_is_replaced_by_an_empty_one() {
    let dir = tempfile::tempdir().unwrap();
    let paths = {
        let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
        archive.paths.clone()
    };
    let archive_at = archive_position(&paths).unwrap();
    set_index_meta(&paths, INPUTS_COMMIT, &(archive_at.inputs + 7).to_string());
    let why = IndexStart::AheadOfArchive {
        index: Position {
            inputs: archive_at.inputs + 7,
            ..Position::default()
        },
        archive: archive_at,
    };
    assert_eq!(
        IndexState::read_paths(&paths).unwrap().installed,
        InstalledIndex::Unusable { why: why.clone() }
    );
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    assert!(archive.index_state().unwrap().serves());
    assert_eq!(recorded_start(&paths), Some(why));
}

#[test]
fn an_index_file_whose_creation_did_not_commit_reads_as_none() {
    let dir = tempfile::tempdir().unwrap();
    let paths = {
        let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
        archive.paths.clone()
    };
    std::fs::remove_file(paths.index_db()).unwrap();
    std::fs::write(paths.index_db(), b"").unwrap();
    assert_eq!(
        IndexState::read_paths(&paths).unwrap().installed,
        InstalledIndex::None
    );
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    assert!(archive.index_state().unwrap().serves());
    assert_eq!(recorded_start(&paths), Some(IndexStart::NoIndex));
}

#[test]
fn a_second_process_sees_the_index_the_open_made() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    assert_eq!(
        IndexState::read_paths(&archive.paths).unwrap(),
        archive.index_state().unwrap()
    );
}

#[test]
fn a_linked_index_keeps_its_existing_search_set() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("archive");
    let separate = dir.path().join("derived");
    let (archive, lock) = Archive::open_or_create(&root).unwrap();
    let db = archive.paths.index_db();
    let set = crate::meta_get(&crate::archive::open_read(&db).unwrap(), "search_files")
        .unwrap()
        .unwrap();
    let original = archive.paths.index_dir();
    drop(lock);
    std::fs::rename(&original, &separate).unwrap();
    std::os::unix::fs::symlink(&separate, &original).unwrap();

    let (archive, _lock) = Archive::open_or_create(&root).unwrap();
    let db = crate::archive::open_read(&archive.paths.index_db()).unwrap();
    assert_eq!(crate::meta_get(&db, "search_files").unwrap(), Some(set));
    assert!(!dir.path().join("index").exists());
}

/// Full-text files that are missing or belong to another set keep the
/// index: the open names a new set and queues the `search` group, and every
/// other row stays.
#[test]
fn invalid_search_files_queue_the_search_group_and_keep_the_index() {
    for damage in ["missing", "another set"] {
        let dir = tempfile::tempdir().unwrap();
        let (archive, lock) = Archive::open_or_create(dir.path()).unwrap();
        let index = open_write(&archive.paths.index_db(), cache::SETUP).unwrap();
        index
            .execute("INSERT INTO meta VALUES ('index-marker', 'present')", [])
            .unwrap();
        let generation = read_index_instance(&index).unwrap();
        let set = crate::meta_get(&index, "search_files").unwrap().unwrap();
        drop(index);
        drop(lock);
        let selected = archive.paths.index_db().canonicalize().unwrap();
        let file = HomePaths::search_file(selected.parent().unwrap(), &set, 1);
        match damage {
            "missing" => {
                for suffix in ["", "-wal", "-shm"] {
                    if let Err(error) = std::fs::remove_file(with_suffix(&file, suffix)) {
                        assert_eq!(
                            error.kind(),
                            std::io::ErrorKind::NotFound,
                            "removing test database file: {error}"
                        );
                    }
                }
            }
            _ => {
                let conn = rusqlite::Connection::open(&file).unwrap();
                conn.execute("UPDATE search_file SET id = 'another set'", [])
                    .unwrap();
            }
        }

        let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
        assert!(archive.index_state().unwrap().serves(), "{damage}");
        let index = crate::archive::open_read(&archive.paths.index_db()).unwrap();
        assert_eq!(read_index_instance(&index).unwrap(), generation, "{damage}");
        assert_eq!(
            crate::meta_get(&index, "index-marker").unwrap().as_deref(),
            Some("present"),
            "{damage}"
        );
        let replaced = crate::meta_get(&index, "search_files").unwrap().unwrap();
        assert_ne!(replaced, set, "{damage}");
        let queue: Vec<String> = serde_json::from_str(
            &crate::meta_get(&index, crate::schema::groups::RECOMPUTE_QUEUE)
                .unwrap()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(queue, ["search"], "{damage}");
        assert_eq!(recorded_start(&archive.paths), Some(IndexStart::NoIndex));
        crate::search::files::verify_identity(&index).unwrap();
    }
}

/// Status shows the archive commits the serving index has taken in now,
/// not the ones it held when the archive opened (docs/architecture.md,
/// Durability: the index file).
#[test]
fn status_shows_the_commits_the_index_has_taken_in_since_the_open() {
    use crate::fixture::writer::{WriterArchive, prose};
    let mut w = WriterArchive::new();
    let opened = w.archive.index_state().unwrap();
    w.write("s", prose("s", 1, 1_000, "neutral prompt"));
    let archive = archive_position(&w.archive.paths).unwrap();
    assert!(archive.inputs > 0);
    let sender = w.writer.sender();
    sender.followed(archive, None).unwrap();
    let status = w.archive.index_status(&sender).unwrap();
    assert_eq!(
        status.files.installed,
        InstalledIndex::Current {
            archive: archive_id(&w.archive),
            position: archive,
        }
    );
    // What the open found stays as it was; only the position moves.
    assert_eq!(
        opened.installed,
        InstalledIndex::Current {
            archive: archive_id(&w.archive),
            position: Position::default(),
        }
    );
}

#[test]
fn missing_or_old_evidence_never_acquires_the_archive_current_identity() {
    for key in ["inputs_commit_identity", "authored_commit_identity"] {
        for value in [None, Some("empty"), Some("0 invalid")] {
            let dir = tempfile::tempdir().unwrap();
            let paths = {
                let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
                let index = open_write(&archive.index_db(), cache::SETUP).unwrap();
                match value {
                    Some(value) => crate::meta_set(&index, key, value).unwrap(),
                    None => {
                        index
                            .execute("DELETE FROM meta WHERE key = ?1", [key])
                            .unwrap();
                    }
                }
                archive.paths.clone()
            };
            let old = paths.index_db().canonicalize().unwrap();
            assert_eq!(
                IndexState::read_paths(&paths).unwrap().reason(),
                Some(IndexStart::UnprovenHistory)
            );
            let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
            assert_ne!(old, archive.index_db().canonicalize().unwrap());
            assert_eq!(recorded_start(&paths), Some(IndexStart::UnprovenHistory));
            let rejected = crate::archive::open_read(&old).unwrap();
            assert_eq!(crate::meta_get(&rejected, key).unwrap().as_deref(), value);
        }
    }
}
