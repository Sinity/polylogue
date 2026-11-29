//! The installed index as the open and a second process derive it
//! (docs/architecture.md, Durability: the index file).
use super::*;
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
        archive.index_files().unwrap(),
        IndexFiles {
            installed: Installed::Current {
                archive: archive_id(&archive),
                position: Position::default(),
            },
        }
    );
    assert_eq!(recorded_start(&archive.paths), Some(IndexStart::NoIndex));
    assert!(!archive.paths.catch_up_db().exists());
}

#[test]
fn an_index_moved_with_its_archive_stays_current() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("built-here");
    let moved = dir.path().join("moved-here");
    let generation = {
        let (archive, _lock) = Archive::open_or_create(&first).unwrap();
        index_generation(&crate::archive::open_read(&archive.paths.index_db()).unwrap()).unwrap()
    };
    std::fs::rename(&first, &moved).unwrap();
    let (archive, _lock) = Archive::open_or_create(&moved).unwrap();
    assert!(archive.index_files().unwrap().serves());
    // The same index file, not a new empty one.
    assert_eq!(
        index_generation(&crate::archive::open_read(&archive.paths.index_db()).unwrap()).unwrap(),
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
        IndexFiles::read_paths(&paths).unwrap().installed,
        Installed::Unusable {
            why: IndexStart::OtherArchive
        }
    );
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    assert!(archive.index_files().unwrap().serves());
    assert_eq!(recorded_start(&paths), Some(IndexStart::OtherArchive));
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
        IndexFiles::read_paths(&paths).unwrap().installed,
        Installed::Unusable { why: why.clone() }
    );
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    assert!(archive.index_files().unwrap().serves());
    assert_eq!(recorded_start(&paths), Some(why));
}

#[test]
fn an_index_file_whose_creation_did_not_commit_reads_as_none() {
    let dir = tempfile::tempdir().unwrap();
    let paths = {
        let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
        archive.paths.clone()
    };
    remove_database(&paths.index_db()).unwrap();
    std::fs::write(paths.index_db(), b"").unwrap();
    assert_eq!(
        IndexFiles::read_paths(&paths).unwrap().installed,
        Installed::None
    );
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    assert!(archive.index_files().unwrap().serves());
    assert_eq!(recorded_start(&paths), Some(IndexStart::NoIndex));
}

#[test]
fn a_second_process_sees_the_index_the_open_made() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    assert_eq!(
        IndexFiles::read_paths(&archive.paths).unwrap(),
        archive.index_files().unwrap()
    );
}
