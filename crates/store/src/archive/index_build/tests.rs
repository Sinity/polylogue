use super::*;

fn mark_prepared_connection(archive: &Archive) {
    let state = archive.index_build.inner.locked();
    state
        .prepared_index
        .as_ref()
        .unwrap()
        .connection
        .execute_batch("CREATE TEMP TABLE checked_connection(value);")
        .unwrap();
}

fn has_mark(connection: &Connection) -> bool {
    connection
        .exists(
            "SELECT EXISTS(SELECT 1 FROM temp.sqlite_schema WHERE name = 'checked_connection')",
            [],
        )
        .unwrap()
}

#[test]
fn the_installed_writer_reuses_only_its_prepared_connection() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    mark_prepared_connection(&archive);

    let private = dir.path().join("candidate.db");
    let candidate = Connection::open(&private).unwrap();
    crate::schema::ensure_index(&candidate).unwrap();
    drop(candidate);
    assert!(!has_mark(
        &archive.open_index_writer_at(&private, 8).unwrap()
    ));

    let installed = archive.index_db();
    let writer = archive.open_index_writer_at(&installed, 19).unwrap();
    assert!(has_mark(&writer));
    let cache_kib: i64 = writer
        .pragma_query_value(None, "cache_size", |row| row.get(0))
        .unwrap();
    assert_eq!(cache_kib, -19 * 1024);
    assert!(!has_mark(
        &archive.open_index_writer_at(&installed, 19).unwrap()
    ));
}

#[test]
fn a_replaced_index_file_never_uses_the_stale_connection() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    mark_prepared_connection(&archive);
    let replacement = dir.path().join("replacement.db");
    {
        let index = Connection::open(&replacement).unwrap();
        crate::schema::ensure_index(&index).unwrap();
        crate::meta_set(&index, "sample", "replacement").unwrap();
    }
    let selector = archive.paths.index_dir().join("new-index-link");
    std::os::unix::fs::symlink(&replacement, &selector).unwrap();
    std::fs::rename(selector, archive.index_db()).unwrap();

    let new = archive
        .open_index_writer_at(&archive.index_db(), 8)
        .unwrap();
    assert!(!has_mark(&new));
    assert_eq!(
        crate::meta_get(&new, "sample").unwrap().as_deref(),
        Some("replacement")
    );
}
