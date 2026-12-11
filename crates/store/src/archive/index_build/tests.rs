use super::*;

fn mark_prepared_connection(archive: &Archive) {
    let state = archive.state.index.inner.locked();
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
    let private = archive.index_files_at(&private).unwrap();
    assert!(!has_mark(
        &archive.open_index_writer_at(&private, 8).unwrap()
    ));

    let installed = archive.index_db().canonicalize().unwrap();
    let installed = archive.index_files_at(&installed).unwrap();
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
    let old = archive.index_db().canonicalize().unwrap();
    let pool = crate::ReadPool::with_budget(&archive, 4, 32 << 20).unwrap();
    let started = pool.reader().unwrap();
    let pending = pool.reader().unwrap();
    let before = started.read_position().unwrap();
    let idle = (pool.reader().unwrap(), pool.reader().unwrap());
    drop(idle);
    let fixed =
        crate::ReadPool::for_index(&archive, archive.index_files_at(&old).unwrap(), 1, 8 << 20)
            .unwrap();
    let replacement_dir = archive
        .paths
        .index_dir()
        .join("generation-AbCdEf0123456789");
    fs::create_dir(&replacement_dir).unwrap();
    let replacement = replacement_dir.join("index.db");
    {
        let index = Connection::open(&replacement).unwrap();
        crate::schema::ensure_index(&index).unwrap();
        crate::archive::index_instance::rotate(&index).unwrap();
        crate::meta_set(&index, "sample", "replacement").unwrap();
    }
    let files = archive.index_files_at(&replacement).unwrap();
    let replayed = file::archive_position(&archive.paths).unwrap();
    for incomplete in [
        Position {
            inputs: replayed.inputs + 1,
            ..replayed
        },
        Position {
            authored: replayed.authored + 1,
            ..replayed
        },
    ] {
        assert!(
            !archive
                .publish_replacement(&files, incomplete, || {})
                .unwrap()
        );
        assert_eq!(archive.index_db().canonicalize().unwrap(), old);
    }
    assert!(
        archive
            .publish_replacement(&files, replayed, || {})
            .unwrap()
    );

    let selected = archive.index_files_at(&archive.index_db()).unwrap();
    let new = archive.open_index_writer_at(&selected, 8).unwrap();
    assert!(!has_mark(&new));
    assert_eq!(
        crate::meta_get(&new, "sample").unwrap().as_deref(),
        Some("replacement")
    );

    let next = pool.reader().unwrap().read_position().unwrap();
    assert_ne!(before.index_instance, next.index_instance);
    assert_eq!(pending.read_position().unwrap(), next);
    assert_eq!(started.read_position().unwrap(), before);
    assert_eq!(fixed.reader().unwrap().read_position().unwrap(), before);

    sweep(&archive).unwrap();
    assert!(old.exists());
    drop((started, fixed));
    sweep(&archive).unwrap();
    assert!(!old.exists());
    assert!(replacement.exists());
}

#[test]
fn selecting_a_prepared_index_keeps_external_snapshots_and_accepts_a_restarted_selection() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, lock) = Archive::open_or_create(dir.path()).unwrap();
    let old = archive.index_db().canonicalize().unwrap();
    let serving = crate::ReadPool::open(&archive).unwrap();
    let served = serving.reader().unwrap();
    let observer = crate::ReadPool::observe(archive.paths()).unwrap();
    let started = observer.reader().unwrap();
    let before = started.read_position().unwrap();
    assert_eq!(served.read_position().unwrap(), before);
    let replacement = archive.prepare_replacement().unwrap();
    let candidate = replacement
        .path
        .parent()
        .unwrap()
        .file_name()
        .unwrap()
        .to_owned();
    let replacement_path = replacement.path.clone();
    // An incomplete set of table groups cannot take the serving index's place.
    let conn = archive.open_index_writer_at(&replacement, 8).unwrap();
    crate::meta_set(
        &conn,
        crate::schema::groups::RECOMPUTE_QUEUE,
        "[\"session\"]",
    )
    .unwrap();
    assert!(open_prepared(&archive, &candidate).is_err());
    assert_eq!(archive.index_db().canonicalize().unwrap(), old);
    crate::meta_set(&conn, crate::schema::groups::RECOMPUTE_QUEUE, "[]").unwrap();
    drop(conn);
    drop(lock);
    drop(replacement);
    assert!(matches!(
        served.read_position(),
        Err(crate::StoreError::Stopped)
    ));
    assert!(matches!(
        serving.reader(),
        Err(crate::StoreError::ScopeChanged)
    ));
    drop(served);
    drop(serving);

    let (selected, lock, prepared) = Archive::open_with_prepared_index(
        dir.path(),
        Some(&candidate),
        polylogue_model::Catalog::builtin_shared(),
        |_| {},
    )
    .unwrap();
    assert_eq!(selected.index_db().canonicalize().unwrap(), old);
    let writer = crate::Writer::start_prepared(&selected, prepared.unwrap()).unwrap();
    let replayed = writer.archive_position();
    crate::fault::arm(
        "index.install.before_rename",
        &dir.path().to_string_lossy(),
        crate::fault::Action::Fail,
        0,
        1,
    );
    assert!(writer.publish_prepared(replayed).is_err());
    assert_eq!(selected.index_db().canonicalize().unwrap(), old);
    crate::fault::arm(
        "index.install.after_rename",
        &dir.path().to_string_lossy(),
        crate::fault::Action::Fail,
        0,
        1,
    );
    assert!(writer.publish_prepared(replayed).is_err());
    drop(writer);
    let next = observer.reader().unwrap().read_position().unwrap();
    assert_eq!(
        selected.index_db().canonicalize().unwrap(),
        replacement_path
    );
    assert_ne!(before.index_instance, next.index_instance);
    assert_eq!(started.read_position().unwrap(), before);
    assert!(old.exists());

    drop(lock);
    let (again, _lock, prepared) = Archive::open_with_prepared_index(
        dir.path(),
        Some(&candidate),
        polylogue_model::Catalog::builtin_shared(),
        |_| {},
    )
    .unwrap();
    let writer = crate::Writer::start_prepared(&again, prepared.unwrap()).unwrap();
    assert!(writer.publish_prepared(writer.archive_position()).unwrap());
    assert_eq!(again.index_db().canonicalize().unwrap(), replacement_path);
    let renewed = crate::ReadPool::open(&again).unwrap();
    assert_eq!(renewed.reader().unwrap().read_position().unwrap(), next);
    assert_eq!(observer.reader().unwrap().read_position().unwrap(), next);
    assert_eq!(started.read_position().unwrap(), before);
}
