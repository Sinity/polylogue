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
fn an_old_search_set_leaves_on_the_first_open_without_a_reader() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, lock) = Archive::open_or_create(dir.path()).unwrap();
    let paths = archive.paths.clone();
    drop((archive, lock));

    let pool = crate::ReadPool::observe(&paths).unwrap();
    let reader = pool.reader().unwrap();
    let old = crate::search::files::paths(reader.conn().unwrap())
        .unwrap()
        .unwrap();
    Connection::open(paths.index_db())
        .unwrap()
        .execute(
            "UPDATE meta SET value = json_set(value, '$.search.rule', 0)
         WHERE key = 'group_versions'",
            [],
        )
        .unwrap();

    let (archive, lock) = Archive::open_or_create(dir.path()).unwrap();
    let current = archive.open_index_read().unwrap();
    let selected = crate::search::files::paths(&current).unwrap().unwrap();
    assert_ne!(old, selected);
    assert!(old.iter().all(|path| path.is_file()));
    drop(reader);
    drop((pool, current, archive, lock));

    let (archive, _lock) = Archive::open_or_create(dir.path()).unwrap();
    let writer = archive.index_files_at(&archive.index_db()).unwrap();
    sweep(&archive).unwrap();
    assert!(old.iter().all(|path| !path.exists()));
    assert!(selected.iter().all(|path| path.is_file()));
    crate::search::files::verify_identity(&archive.open_index_writer_at(&writer, 8).unwrap())
        .unwrap();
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
    let files = archive.prepare_replacement().unwrap();
    let replacement = files.path.clone();
    {
        let index = Connection::open(&replacement).unwrap();
        crate::meta_set(&index, "sample", "replacement").unwrap();
    }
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
            archive
                .prepare_selection(Arc::clone(&files), incomplete)
                .unwrap()
                .is_none()
        );
        assert_eq!(archive.index_db().canonicalize().unwrap(), old);
    }
    assert!(matches!(
        archive
            .select_ready(
                &files,
                archive
                    .prepare_selection(Arc::clone(&files), replayed)
                    .unwrap()
                    .unwrap(),
                None,
                || {}
            )
            .unwrap(),
        Selection::Selected(Ok(()))
    ));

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

// The fixture copies closed authoritative files and complete index
// generations. Neither branch changes any committed row by hand.
fn copy_tree(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let destination = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &destination);
        } else {
            fs::copy(entry.path(), destination).unwrap();
        }
    }
}

#[test]
fn a_prepared_index_requires_the_same_archive_history_at_its_cut() {
    use crate::fixture::writer::{WriterArchive, prose};
    use crate::paths::HomePaths;

    let dir = tempfile::tempdir().unwrap();
    let source = HomePaths::of(&dir.path().join("source"));
    let fork = HomePaths::of(&dir.path().join("fork"));
    let append = |paths: &HomePaths, session: &str| {
        let mut fixture = WriterArchive::at(paths.home());
        fixture.write(session, prose(session, 1, 1_000, session));
        fixture.writer.stop();
    };
    append(&source, "common");
    copy_tree(&source.archive_dir(), &fork.archive_dir());
    append(&source, "source-only");
    append(&fork, "fork-only");

    let identity = |paths| {
        crate::archive::metadata::read(paths)
            .unwrap()
            .unwrap()
            .archive_id
    };
    assert_eq!(identity(&source), identity(&fork));
    let cut = file::archive_position(&source).unwrap();
    assert_eq!(cut, file::archive_position(&fork).unwrap());
    for (paths, own, other) in [
        (&source, "claude-code:source-only", "claude-code:fork-only"),
        (&fork, "claude-code:fork-only", "claude-code:source-only"),
    ] {
        let pool = crate::ReadPool::observe(paths).unwrap();
        let reader = pool.reader().unwrap();
        let rows = reader
            .query("SELECT id FROM session ORDER BY id", &[])
            .unwrap();
        assert!(rows.iter().any(|row| row["id"] == own));
        assert!(rows.iter().all(|row| row["id"] != other));
    }
    let built = source.index_db().canonicalize().unwrap();
    let index = Connection::open(&built).unwrap();
    assert_eq!(file::index_position(&index).unwrap(), cut);
    assert!(crate::schema::groups::prepared(&index).unwrap());
    drop(index);

    let name = std::ffi::OsStr::new("generation-CopiedCandidate1");
    for paths in [&source, &fork] {
        copy_tree(built.parent().unwrap(), &paths.index_dir().join(name));
    }
    append(&source, "legitimate-tail");
    assert!(file::archive_position(&source).unwrap().inputs > cut.inputs);

    let open = |paths: &HomePaths| {
        Archive::open_with_prepared_index(
            paths.home(),
            Some(name),
            polylogue_model::Catalog::builtin_shared(),
            |_| {},
        )
    };
    let (opened, lock, candidate) = open(&source).unwrap();
    assert!(candidate.is_some());
    assert_eq!(opened.index_db().canonicalize().unwrap(), built);
    drop((candidate, lock, opened));

    let serving = fork.index_db().canonicalize().unwrap();
    assert!(open(&fork).is_err(), "a diverged copy was accepted");
    assert_eq!(fork.index_db().canonicalize().unwrap(), serving);
    append(&fork, "fork-tail");
    assert!(file::archive_position(&fork).unwrap().inputs > cut.inputs);
    assert!(
        open(&fork).is_err(),
        "an advanced diverged copy was accepted"
    );
    assert_eq!(fork.index_db().canonicalize().unwrap(), serving);
}

#[test]
fn selecting_a_prepared_index_keeps_external_snapshots_and_accepts_a_restarted_selection() {
    let dir = tempfile::tempdir().unwrap();
    let (archive, lock) = Archive::open_or_create(dir.path()).unwrap();
    let old = archive.index_db().canonicalize().unwrap();
    let serving = crate::ReadPool::open(&archive).unwrap();
    let served = serving.reader().unwrap();
    let delivery = served.scope_token();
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
    assert!(matches!(serving.reader(), Err(crate::StoreError::Stopped)));
    assert!(matches!(
        delivery.check(),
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
    assert!(
        writer
            .publish_prepared(writer.prepare_selection(replayed, 100).unwrap().unwrap())
            .is_err()
    );
    assert_eq!(selected.index_db().canonicalize().unwrap(), old);
    crate::fault::arm(
        "index.install.after_rename",
        &dir.path().to_string_lossy(),
        crate::fault::Action::Fail,
        0,
        1,
    );
    assert!(matches!(
        writer.publish_prepared(writer.prepare_selection(replayed, 100).unwrap().unwrap()),
        Ok(Selection::Selected(Err(_)))
    ));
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
    assert!(matches!(
        writer
            .publish_prepared(
                writer
                    .prepare_selection(writer.archive_position(), 100)
                    .unwrap()
                    .unwrap()
            )
            .unwrap(),
        Selection::Selected(Ok(()))
    ));
    assert_eq!(again.index_db().canonicalize().unwrap(), replacement_path);
    let renewed = crate::ReadPool::open(&again).unwrap();
    assert_eq!(renewed.reader().unwrap().read_position().unwrap(), next);
    assert_eq!(observer.reader().unwrap().read_position().unwrap(), next);
    assert_eq!(started.read_position().unwrap(), before);
}

/// Install a closed copy without going through candidate commit, as
/// restoring the wrong generation beside a copied archive would do.
fn restore_generation(paths: &crate::paths::HomePaths, catalog: &Path) {
    let name = "generation-RestoredCatalog1";
    copy_tree(catalog.parent().unwrap(), &paths.index_dir().join(name));
    let link = paths.index_dir().join("restore");
    symlink(Path::new(name).join("index.db"), &link).unwrap();
    fs::rename(link, paths.index_db()).unwrap();
}

fn rejects_restored_history(paths: &crate::paths::HomePaths) {
    let old = paths.index_db().canonicalize().unwrap();
    assert_eq!(
        IndexState::read_paths(paths).unwrap().reason(),
        Some(IndexStart::UnprovenHistory)
    );
    let pool = crate::ReadPool::observe(paths).unwrap();
    assert!(matches!(
        pool.reader().and_then(|reader| reader.read_position()),
        Err(StoreError::IndexBuilding(IndexStart::UnprovenHistory))
    ));
    drop(pool);
    let (archive, _lock) = Archive::open_or_create(paths.home()).unwrap();
    assert_ne!(archive.index_db().canonicalize().unwrap(), old);
    let conn = archive.open_index_read().unwrap();
    assert_eq!(
        IndexStart::recorded(&conn).unwrap(),
        Some(IndexStart::UnprovenHistory)
    );
    assert_eq!(file::index_position(&conn).unwrap(), Position::default());
    assert_eq!(
        conn.scalar::<i64>("SELECT count(*) FROM session", [])
            .unwrap(),
        0
    );
}

#[test]
fn equal_and_later_counters_do_not_prove_a_restored_inputs_or_authored_branch() {
    use crate::fixture::writer::{WriterArchive, prose};
    use crate::paths::HomePaths;

    for authored in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let original = HomePaths::of(&dir.path().join("original"));
        let fork = HomePaths::of(&dir.path().join("fork"));
        {
            let mut fixture = WriterArchive::at(original.home());
            fixture.write("shared", prose("shared", 1, 1, "common input"));
        }
        copy_tree(&original.archive_dir(), &fork.archive_dir());
        let append = |paths: &HomePaths, value: &str| {
            let mut fixture = WriterArchive::at(paths.home());
            if authored {
                fixture.note("tag", Some(value), None, "session:claude-code:shared");
            } else {
                fixture.write(value, prose(value, 1, 2, value));
            }
            fixture.writer.stop();
        };
        append(&original, "original");
        append(&fork, "fork");
        let catalog = original.index_db().canonicalize().unwrap();
        let cut = file::archive_position(&original).unwrap();
        assert_eq!(cut, file::archive_position(&fork).unwrap());
        for advanced in [false, true] {
            if advanced {
                append(&fork, "later");
                let now = file::archive_position(&fork).unwrap();
                assert!(if authored {
                    now.authored > cut.authored
                } else {
                    now.inputs > cut.inputs
                });
            }
            let serving = fork.index_db().canonicalize().unwrap();
            let name = "generation-PrivateCatalog01";
            let candidate = fork.index_dir().join(name);
            copy_tree(catalog.parent().unwrap(), &candidate);
            assert!(matches!(
                Archive::open_with_prepared_index(
                    fork.home(),
                    Some(name.as_ref()),
                    polylogue_model::Catalog::builtin_shared(),
                    |_| {},
                ),
                Err(StoreError::Invalid(_))
            ));
            assert_eq!(fork.index_db().canonicalize().unwrap(), serving);
            restore_generation(&fork, &catalog);
            rejects_restored_history(&fork);
        }
    }
}

#[test]
fn interrupted_newest_first_fill_proves_its_suffix_and_resumes_only_on_its_own_branch() {
    use crate::fixture::writer::{WriterArchive, prose};
    use crate::paths::HomePaths;

    let dir = tempfile::tempdir().unwrap();
    let source = HomePaths::of(&dir.path().join("source"));
    let fork = HomePaths::of(&dir.path().join("fork"));
    {
        let mut fixture = WriterArchive::at(source.home());
        fixture.write("base", prose("base", 1, 1, "shared input"));
    }
    copy_tree(&source.archive_dir(), &fork.archive_dir());
    for (paths, id) in [(&source, "own"), (&fork, "other")] {
        let mut fixture = WriterArchive::at(paths.home());
        fixture.write(id, prose(id, 1, 2, id));
    }
    let cut = file::archive_position(&source).unwrap();
    assert_eq!(cut, file::archive_position(&fork).unwrap());
    assert!(cut.inputs >= 2);
    fs::remove_file(source.index_db()).unwrap();
    {
        let (archive, _lock) = Archive::open_or_create(source.home()).unwrap();
        crate::fault::arm(
            "index.after_suffix",
            &source.home().to_string_lossy(),
            crate::fault::Action::Panic,
            0,
            1,
        );
        let mut writer = crate::Writer::start(&archive).unwrap();
        crate::fault::wait_recorded("index.after_suffix");
        writer.stop();
    }
    let interrupted = source.index_db().canonicalize().unwrap();
    let catalog = super::super::open_read(&interrupted).unwrap();
    assert_eq!(file::index_position(&catalog).unwrap().inputs, 0);
    assert_eq!(
        crate::writer::taking_in(&catalog).unwrap(),
        Some((cut.inputs, cut.inputs - 1))
    );
    assert_eq!(
        catalog
            .scalar::<String>("SELECT input FROM catch_up_order", [])
            .unwrap(),
        "input-own"
    );
    drop(catalog);
    assert!(IndexState::read_paths(&source).unwrap().serves());
    let name = interrupted.parent().unwrap().file_name().unwrap();
    assert!(matches!(
        Archive::open_with_prepared_index(
            source.home(),
            Some(name),
            polylogue_model::Catalog::builtin_shared(),
            |_| {},
        ),
        Err(StoreError::Invalid(_))
    ));
    restore_generation(&fork, &interrupted);
    rejects_restored_history(&fork);

    let (archive, _lock) = Archive::open_or_create(source.home()).unwrap();
    assert_eq!(archive.index_db().canonicalize().unwrap(), interrupted);
    let writer = crate::Writer::start(&archive).unwrap();
    assert!(writer.flush_rows().unwrap().errors.is_empty());
    let catalog = archive.open_index_read().unwrap();
    assert_eq!(file::index_position(&catalog).unwrap(), cut);
    assert_eq!(crate::writer::taking_in(&catalog).unwrap(), None);
    assert_eq!(
        catalog
            .scalar::<i64>("SELECT count(*) FROM catch_up_order", [])
            .unwrap(),
        2
    );
}

#[test]
fn a_tail_between_sync_and_rename_leaves_routing_untouched_until_replay() {
    use crate::fixture::writer::{WriterArchive, prose};
    let mut fixture = WriterArchive::new();
    fixture.write("base", prose("base", 1, 1, "shared input"));
    let mut candidate = fixture.writer.start_replacement().unwrap();
    let through = fixture.writer.archive_position();
    candidate.followed(through, None).unwrap();
    candidate.index_filled();
    let old = fixture.archive.index_db().canonicalize().unwrap();
    let root = fixture.archive.root.to_string_lossy();
    crate::fault::arm(
        "index.install.before_rename",
        &root,
        crate::fault::Action::Hold,
        0,
        1,
    );
    let sender = fixture.writer.archive().clone();
    let ready = candidate.prepare_selection(through, 100).unwrap().unwrap();
    std::thread::scope(|scope| {
        let selection = scope.spawn(|| {
            fixture
                .writer
                .publish_replacement(&mut candidate, ready, None, |_| {
                    panic!("switched before replay")
                })
        });
        crate::fault::wait_held();
        let request = crate::fixture::authored::operator_request(
            crate::user_writes::new_request_id(),
            polylogue_model::user::UserWrite::Assert {
                annotations: vec![polylogue_model::annotation::NewAnnotation {
                    kind: polylogue_model::annotation::AnnotationKind::from_name("tag").unwrap(),
                    key: Some("tail".into()),
                    value: None,
                    valid_until: None,
                    links: vec![polylogue_model::annotation::NewAnnotationLink {
                        role: polylogue_model::annotation::LinkRole::About,
                        reference: polylogue_model::Reference::parse("session:claude-code:base")
                            .unwrap(),
                    }],
                }],
            },
        );
        let written = sender.user(request);
        crate::fault::release();
        written.unwrap();
        assert!(matches!(
            selection.join().unwrap().unwrap(),
            Selection::Moved
        ));
    });
    assert_eq!(fixture.archive.index_db().canonicalize().unwrap(), old);
    let now = fixture.writer.archive_position();
    assert!(now.authored > through.authored);
    candidate.followed(now, None).unwrap();
    let ready = candidate.prepare_selection(now, 100).unwrap().unwrap();
    let mut routed = false;
    crate::fault::arm(
        "index.install.after_rename",
        &root,
        crate::fault::Action::Fail,
        0,
        1,
    );
    assert!(matches!(
        fixture
            .writer
            .publish_replacement(&mut candidate, ready, None, |_| routed = true),
        Ok(Selection::Selected(Err(_)))
    ));
    assert!(routed);
    let new = fixture.archive.index_db().canonicalize().unwrap();
    assert_ne!(old, new);
    let pool = fixture.writer.read_pool(1, 8 << 20).unwrap();
    assert_eq!(
        pool.reader().unwrap().conn().unwrap().path().map(Path::new),
        Some(new.as_path())
    );
}

#[test]
fn cancellation_at_the_selector_preserves_the_old_generation_and_its_readers() {
    use crate::fixture::writer::WriterArchive;
    let mut fixture = WriterArchive::new();
    let serving = fixture.writer.sender();
    let reads = serving.read_pool(1, 8 << 20).unwrap();
    let old = reads.reader().unwrap();
    let position = old.read_position().unwrap();
    let mut candidate = serving.start_replacement().unwrap();
    let through = fixture.writer.archive_position();
    candidate.followed(through, None).unwrap();
    candidate.index_filled();
    let ready = candidate.prepare_selection(through, 100).unwrap().unwrap();
    let request = fixture.archive.stop().child();
    let parent = crate::writer::ParentLifetime::capture(None, request.clone());
    crate::fault::arm(
        "index.install.before_rename",
        &fixture.archive.root.to_string_lossy(),
        crate::fault::Action::Hold,
        0,
        1,
    );
    std::thread::scope(|scope| {
        let switching = scope.spawn(|| {
            fixture
                .writer
                .publish_replacement(&mut candidate, ready, Some(&parent), |_| {
                    panic!("routed after cancellation")
                })
        });
        assert!(crate::fault::wait_held_within(
            std::time::Duration::from_secs(30)
        ));
        request.cancel();
        crate::fault::release();
        assert!(matches!(
            switching.join().unwrap(),
            Err(StoreError::ReadCancelled)
        ));
    });
    assert!(fixture.writer.same_index(&serving));
    assert_eq!(old.read_position().unwrap(), position);
    let selected = crate::ReadPool::open(&fixture.archive).unwrap();
    assert_eq!(
        selected
            .reader()
            .unwrap()
            .read_position()
            .unwrap()
            .index_instance,
        position.index_instance
    );
    crate::fault::clear();
}

#[test]
fn readiness_of_a_sibling_at_the_same_cut_cannot_switch_the_writer() {
    use crate::fixture::writer::WriterArchive;
    let mut fixture = WriterArchive::new();
    let serving = fixture.writer.sender();
    let mut other = serving.start_replacement().unwrap();
    let candidate = serving.start_replacement().unwrap();
    let through = fixture.writer.archive_position();
    candidate.followed(through, None).unwrap();
    candidate.index_filled();
    let ready = candidate.prepare_selection(through, 100).unwrap().unwrap();
    assert!(matches!(
        fixture
            .writer
            .publish_replacement(&mut other, ready, None, |_| panic!(
                "selected a different writer"
            )),
        Err(StoreError::Internal(_))
    ));
    assert!(fixture.writer.same_index(&serving));
}
