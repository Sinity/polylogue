use super::*;
use std::fs;
use std::time::Duration;

#[test]
fn missing_roots_advance_without_watching_unrelated_subtrees_or_reads() {
    let home = tempfile::tempdir().unwrap();
    let unrelated = home.path().join("unrelated/deep");
    fs::create_dir_all(&unrelated).unwrap();
    let mut config = crate::test_config();
    config.roots = crate::Roots::new(home.path().to_path_buf());
    let (tx, rx) = crossbeam_channel::unbounded();
    let mut roots = Roots::new(&config, tx, &Default::default()).unwrap();
    fs::write(unrelated.join("ignored"), "unrelated").unwrap();
    assert!(rx.recv_timeout(Duration::from_millis(100)).is_err());

    let spool = config.spool_dir(polylogue_sources::browser_capture::ORIGIN);
    fs::create_dir_all(&spool).unwrap();
    rx.recv_timeout(Duration::from_secs(10)).expect("a wake-up");
    roots.take();
    roots
        .refresh(&config, &Default::default(), &mut BTreeSet::new())
        .unwrap();
    let provider = spool.join("synthetic");
    fs::create_dir_all(&provider).unwrap();
    fs::write(provider.join("capture.json"), "{}").unwrap();
    rx.recv_timeout(Duration::from_secs(10)).expect("a wake-up");
    roots.take();
    // Drain the finite write burst before checking read access.
    while rx.recv_timeout(Duration::from_millis(100)).is_ok() {}
    roots.take();
    fs::read(provider.join("capture.json")).unwrap();
    fs::read_dir(&spool).unwrap().for_each(drop);
    assert!(rx.recv_timeout(Duration::from_millis(100)).is_err());
}

#[test]
fn repeated_paths_are_coalesced_and_watch_failures_request_a_full_scan() {
    use notify::event::{CreateKind, Flag};
    let mut changes = Changes::default();
    let event = notify::Event::new(notify::EventKind::Create(CreateKind::Folder))
        .add_path(PathBuf::from("/synthetic/new"));
    changes.record(Ok(event.clone()));
    changes.record(Ok(event));
    assert_eq!(changes.paths.len(), 1);
    assert!(!changes.full);
    changes.record(Err(notify::Error::generic("synthetic watch failure")));
    assert!(changes.full);
    assert_eq!(changes.errors.len(), 1);
    changes.full = false;
    changes.record(Ok(
        notify::Event::new(notify::EventKind::Other).set_flag(Flag::Rescan)
    ));
    assert!(changes.full);
    changes.full = false;
    changes.record(Ok(notify::Event::new(notify::EventKind::Any)));
    assert!(changes.full);
}

#[test]
fn removing_a_watched_root_marks_it_for_rewatch_but_a_change_below_it_does_not() {
    let home = tempfile::tempdir().unwrap();
    let mut config = crate::test_config();
    config.roots = crate::Roots::new(home.path().to_path_buf());
    fs::create_dir_all(config.spool_dir(polylogue_sources::browser_capture::ORIGIN)).unwrap();
    let (tx, _rx) = crossbeam_channel::unbounded();
    let mut roots = Roots::new(&config, tx, &Default::default()).unwrap();
    let root = roots.active.keys().next().cloned().expect("a watched root");
    roots.take();
    roots
        .refresh(&config, &Default::default(), &mut BTreeSet::new())
        .unwrap();
    assert!(!roots.retry);
    let unrelated = notify::Event::new(notify::EventKind::Remove(notify::event::RemoveKind::File))
        .add_path(root.join("child"));
    roots.changes.locked().record(Ok(unrelated));
    roots.take();
    assert!(!roots.retry, "a change below a root keeps its watch");
    let removed = notify::Event::new(notify::EventKind::Remove(notify::event::RemoveKind::Folder))
        .add_path(root);
    roots.changes.locked().record(Ok(removed));
    roots.take();
    assert!(roots.retry);
}

#[test]
fn a_take_returns_the_paths_and_the_overflow_seen_since_the_last() {
    let home = tempfile::tempdir().unwrap();
    let mut config = crate::test_config();
    config.roots = crate::Roots::new(home.path().to_path_buf());
    let (send, _) = crossbeam_channel::unbounded();
    let mut roots = Roots::new(&config, send, &Default::default()).unwrap();
    let path = home.path().join("cold.jsonl");
    roots
        .changes
        .locked()
        .record(Ok(notify::Event::new(notify::EventKind::Remove(
            notify::event::RemoveKind::File,
        ))
        .add_path(path.clone())));
    roots.changes.locked().record(Ok(
        notify::Event::new(notify::EventKind::Other).set_flag(notify::event::Flag::Rescan)
    ));
    assert!(roots.has_changes());
    let pending = roots.take();
    assert_eq!(pending.paths, [path].into_iter().collect());
    assert!(pending.full);
    assert!(!roots.has_changes());
    assert!(roots.take().paths.is_empty());
}

/// Rule: nothing on the loop's thread loops without a bound and a look at
/// the stop request. A directory on the way to a source that is there at
/// one look and gone at the next, every time, does not keep `refresh`
/// looking: it gives up after its few looks and says the directories did
/// not settle, and it does not look at all once a stop is requested.
#[test]
fn refresh_ends_while_a_source_directory_keeps_coming_and_going() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let home = tempfile::tempdir().unwrap();
    let mut config = crate::test_config();
    config.roots = crate::Roots::new(home.path().to_path_buf());
    let (tx, _rx) = crossbeam_channel::unbounded();
    let stop = polylogue_store::cancellation::Cancellation::default();
    let mut roots = Roots::new(&config, tx, &stop).unwrap();
    let spool = config.spool_dir(polylogue_sources::browser_capture::ORIGIN);
    fs::create_dir_all(spool.parent().unwrap()).unwrap();
    // Each time the watches are made, the directory changes under them.
    let looks = Arc::new(AtomicUsize::new(0));
    roots.watched = Some({
        let (looks, spool) = (Arc::clone(&looks), spool.clone());
        Box::new(move || {
            assert!(
                looks.fetch_add(1, Ordering::Relaxed) < 64,
                "refresh is still looking"
            );
            if spool.exists() {
                fs::remove_dir(&spool).unwrap();
            } else {
                fs::create_dir(&spool).unwrap();
            }
        })
    });
    let settled = roots.refresh(&config, &stop, &mut BTreeSet::new()).unwrap();
    assert!(!settled, "the directories never settled");
    assert_eq!(looks.load(Ordering::Relaxed), LOOKS);
    // The next refresh watches afresh, and settles once the directory
    // stays.
    roots.watched = None;
    assert!(roots.refresh(&config, &stop, &mut BTreeSet::new()).unwrap());
    // After a stop it does not look.
    fs::remove_dir_all(spool.parent().unwrap()).unwrap();
    stop.cancel();
    let looks_made = Arc::new(AtomicUsize::new(0));
    roots.watched = Some({
        let looks = Arc::clone(&looks_made);
        Box::new(move || {
            looks.fetch_add(1, Ordering::Relaxed);
        })
    });
    assert!(!roots.refresh(&config, &stop, &mut BTreeSet::new()).unwrap());
    assert_eq!(looks_made.load(Ordering::Relaxed), 0);
}

/// notify reports a directory created under a recursive root before it
/// watches it. Here its thread is held in between. The loop looks at the
/// new directory once `take` returns, and the file is written right after
/// that look, as early as the order of the steps allows: before notify's
/// own watch when `take` returns while notify is held. The file is
/// reported all the same, because `take` watched the directory first.
#[test]
#[cfg(feature = "faults")]
fn a_file_written_in_a_new_directory_before_notify_watches_it_is_reported() {
    use polylogue_store::fault::{self, Action};
    fault::clear();
    let home = tempfile::tempdir().unwrap();
    let mut config = crate::test_config();
    config.roots = crate::Roots::new(home.path().to_path_buf());
    let spool = config.spool_dir(polylogue_sources::browser_capture::ORIGIN);
    fs::create_dir_all(&spool).unwrap();
    let (tx, rx) = crossbeam_channel::unbounded();
    let mut roots = Roots::new(&config, tx, &Default::default()).unwrap();
    assert_eq!(roots.active.get(&spool), Some(&true));
    roots.take();
    let provider = spool.join("synthetic");
    let file = provider.join("capture.json");
    // The event of its creation, not any other event that names it.
    fault::arm(
        "watch.event",
        &format!("Create(Folder) [{provider:?}]"),
        Action::Hold,
        0,
        1,
    );
    fs::create_dir(&provider).unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(60)));
    // `take` either returns, or first reaches its own watch on the
    // directory, which waits for notify's held thread.
    let (step, steps) = crossbeam_channel::unbounded();
    let watching = step.clone();
    roots.watching_directory = Some(Box::new(move || {
        watching.send("watching").unwrap();
    }));
    let taking = std::thread::spawn(move || {
        let changes = roots.take();
        step.send("taken").unwrap();
        (roots, changes)
    });
    let look_then_write = || {
        let looked: Vec<_> = fs::read_dir(&provider)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        fs::write(&file, "{}").unwrap();
        looked
    };
    let (looked, (mut roots, changes)) = if steps.recv().unwrap() == "taken" {
        let looked = look_then_write();
        fault::release();
        (looked, taking.join().unwrap())
    } else {
        fault::release();
        let taken = taking.join().unwrap();
        (look_then_write(), taken)
    };
    assert!(
        changes.paths.contains(&provider),
        "{:?} after {:?}",
        changes.paths,
        fault::recorded("watch.event")
    );
    assert_eq!(looked, Vec::<PathBuf>::new());
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    let mut reported = BTreeSet::new();
    while !reported.contains(&file) && std::time::Instant::now() < deadline {
        assert!(
            !matches!(
                rx.recv_timeout(Duration::from_millis(100)),
                Err(crossbeam_channel::RecvTimeoutError::Disconnected)
            ),
            "watcher disconnected"
        );
        reported.extend(roots.take().paths);
    }
    assert!(reported.contains(&file), "{reported:?}");
    fault::clear();
}

#[test]
fn browser_file_shares_capture_watch_but_is_only_a_side_file() {
    use polylogue_sources::{browser_capture, browser_file};
    let home = tempfile::tempdir().unwrap();
    let mut config = crate::test_config();
    config.roots = crate::Roots::new(home.path().to_path_buf());
    let spool = config.spool_dir(browser_capture::ORIGIN);
    assert_eq!(spool, config.spool_dir(browser_file::ORIGIN));
    let provider = spool.join("example");
    fs::create_dir_all(&provider).unwrap();
    let file = provider.join("outcome.pfile");
    fs::write(&file, polylogue_model::capture_log::FILE_MAGIC).unwrap();
    fs::write(
        provider.join("partial.tmp"),
        polylogue_model::capture_log::FILE_MAGIC,
    )
    .unwrap();
    fs::write(provider.join("other.pfile"), b"{}").unwrap();
    let found = crate::collect::discover(&config);
    let files: Vec<_> = found
        .iter()
        .filter(|f| f.path.starts_with(&provider))
        .collect();
    assert_eq!(files.len(), 1);
    assert_eq!(files[0].path, file);
    assert_eq!(files[0].origin, browser_file::ORIGIN);
    assert_eq!(files[0].kind, crate::collect::FileKind::Side);
    let (changed, errors) = crate::collect::scan_paths(&config, &[file.clone()].into());
    assert!(errors.is_empty());
    assert_eq!(changed.len(), 1);
    assert_eq!(changed[0].path, file);
    assert_eq!(changed[0].origin.name, browser_file::ORIGIN);
}

#[test]
fn a_failed_watch_leaves_other_roots_live_and_rescans_only_the_recovered_path() {
    for notified in [false, true] {
        recover_watch(notified);
    }
}

fn recover_watch(notified: bool) {
    let home = polylogue_testkit::ClaudeHome::new();
    let failed = home.home.join(".claude");
    let working = home.home.join(".codex");
    fs::create_dir(&working).unwrap();
    let (mut engine, _lock) = crate::import::tests::engine(&home, 64 << 10);
    engine.run_until_idle().unwrap();
    let before = engine.archive.source_walks().unwrap();
    let config = engine.capture.config.clone();
    let (tx, rx) = crossbeam_channel::unbounded();

    // A real directory disappears between discovery and installing its watch.
    // Watch only the two targets so restoring the first cannot wake its parent.
    let away = home.dir.path().join("away");
    fs::rename(&failed, &away).unwrap();
    let mut roots = Roots::new(&config, tx, &Default::default()).unwrap();
    let wanted = BTreeMap::from([(failed.clone(), true), (working.clone(), true)]);
    roots
        .install(wanted, &config, &mut BTreeSet::new())
        .unwrap();
    assert!(roots.missing.next().is_some());
    engine.capture.watcher = Some(roots);
    let mut report = crate::Report::default();
    engine
        .drive(&mut report, None, crate::Engine::quiet)
        .unwrap();
    let error = report
        .errors
        .iter()
        .find(|error| error.subject == format!("source root {}", failed.display()))
        .expect("failed watch reported");
    assert!(error.message.contains("retry at 2026-10-07T10:01:00Z"));
    let walks = engine.archive.source_walks().unwrap();
    let affected: Vec<_> = walks[0]
        .roots
        .iter()
        .filter(|root| !root.watch_errors.is_empty())
        .collect();
    assert_eq!(affected.len(), 1);
    assert_eq!(
        affected[0].path_bytes,
        failed.as_os_str().as_encoded_bytes()
    );
    assert_eq!(affected[0].watch_errors, [error.to_string()]);

    let roots = engine.capture.watcher.as_mut().unwrap();
    let file = working.join("active");
    fs::write(&file, "live").unwrap();
    rx.recv_timeout(Duration::from_secs(10)).unwrap();
    let changes = roots.take();
    assert!(changes.paths.contains(&file));
    assert!(!changes.full);

    fs::rename(&away, &failed).unwrap();
    home.append(
        "gap.jsonl",
        &polylogue_testkit::claude_user("u", "gap", "during outage"),
    );
    // Refreshing after an unrelated write cannot short-circuit backoff.
    assert!(
        roots
            .refresh(&config, &Default::default(), &mut BTreeSet::new())
            .unwrap()
    );
    assert_eq!(roots.missing.times(&failed), 1);
    assert!(!roots.take().paths.contains(&failed));
    if notified {
        // A parent can report the failed root itself before the timer.
        // The failed install stays visible until refresh actually succeeds.
        roots
            .changes
            .locked()
            .record(Ok(notify::Event::new(notify::EventKind::Modify(
                notify::event::ModifyKind::Metadata(notify::event::MetadataKind::Permissions),
            ))
            .add_path(failed.clone())));
        assert!(roots.missing.waits(&failed, Instant::now()));
    } else {
        roots.missing.due_now();
    }
    engine
        .drive(&mut report, None, crate::Engine::quiet)
        .unwrap();
    engine.catch_up.commit(&mut report).unwrap();
    assert_eq!(home.texts("gap"), ["during outage"]);
    assert_eq!(report.full_scans, 0);
    assert_eq!(engine.archive.source_walks().unwrap(), before);

    let roots = engine.capture.watcher.as_mut().unwrap();
    assert!(roots.missing.is_empty());
    assert!(
        roots
            .refresh(&config, &Default::default(), &mut BTreeSet::new())
            .unwrap()
    );
    assert!(!roots.take().paths.contains(&failed));
    let live = failed.join("after");
    fs::write(&live, "watched again").unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while !roots.take().paths.contains(&live) {
        rx.recv_deadline(deadline)
            .expect("recovered root wakes capture");
    }
}
