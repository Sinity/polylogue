use super::*;
use crate::file_capture::LONG_READ_BYTES;

mod long_rollouts;
mod scheduling;

/// A location found and never read (no facts observed, no failed read,
/// nothing stored) is read in its turn with the other new files; one read,
/// refused or stored before is a known location whose change goes ahead.
#[test]
fn only_a_location_never_read_counts_as_new() {
    let origin = polylogue_sources::origin::by_name("claude-code").unwrap();
    assert!(Location::new("input".into(), origin).never_read());
    let facts = FileFacts {
        device: 1,
        inode: 1,
        size: 10,
        mtime_ns: 1,
        ctime_ns: 1,
    };
    let read = Location {
        facts: Some(facts),
        ..Location::new("input".into(), origin)
    };
    assert!(!read.never_read());
    let refused = Location {
        unread: Some(facts),
        ..Location::new("input".into(), origin)
    };
    assert!(!refused.never_read());
    let stored = Location {
        stored: 10,
        chain: Some(1),
        ..Location::new("input".into(), origin)
    };
    assert!(!stored.never_read());
}

fn engine_of(
    home: &polylogue_testkit::ClaudeHome,
) -> (crate::Engine, polylogue_store::ArchiveLock) {
    crate::import::tests::engine(home, 64 << 20)
}

/// A watcher names only the file that changed. Neither half of a replacement
/// pair can be stored under the other's old description or digest.
#[test]
fn a_retrieved_record_and_its_description_must_agree_after_replacement() {
    use polylogue_testkit::{ClaudeHome, cloud};

    for description_first in [false, true] {
        let home = ClaudeHome::new();
        let directory = home.home.join(".local/state/polylogue/cloud/snapshots");
        let place = "codex/019b8d99-6900-7000-8000-0000000000a1/export.md";
        let record = directory.join(place);
        let description = record.with_extension("md.json");
        let first = b"# Codex conversation\n\n## User\n\nFirst question.\n";
        let next = b"# Codex conversation\n\n## User\n\nA different question.\n";
        let at = "2026-12-20T10:00:00Z";
        cloud::deliver(&directory, place, at, first, &serde_json::Value::Null);
        let (mut engine, _lock) = engine_of(&home);
        let errors = engine.run_until_idle().unwrap().errors;
        assert!(errors.is_empty(), "{errors:?}");
        let capture = &mut engine.capture;
        for path in [&record, &description] {
            assert!(capture.locations[path].facts.is_some());
        }
        let mut replace = |describe: bool| {
            let path = if describe {
                let info = cloud::description(place, at, next, &serde_json::Value::Null);
                cloud::describe(&record, &info);
                &description
            } else {
                cloud::replace(&record, next);
                &record
            };
            let mut report = Report::default();
            let mut phases = Phases::unseen();
            capture.changed.insert(path.clone());
            capture.look(&mut report, &mut phases).unwrap();
            capture
                .compare_for(Duration::MAX, &mut report, &mut phases)
                .unwrap();
            assert!(report.errors.is_empty());
            report.inputs_changed
        };
        assert_eq!(replace(description_first), 0);
        assert_eq!(replace(!description_first), 2);
    }
}

#[test]
fn a_watched_side_recording_can_be_read_by_importing_its_exact_revision() {
    use std::{fs, io::Write as _};

    let home = polylogue_testkit::ClaudeHome::new();
    let relative = ".gemini/tmp/project/chats/parent/child.jsonl";
    let path = home.home.join(relative);
    let copy = home.dir.path().join("recovered").join(relative);
    let bytes = concat!(
        "{\"sessionId\":\"side-recording\",\"projectHash\":\"example\",\"kind\":\"subagent\"}\n",
        "{\"id\":\"u1\",\"type\":\"user\",\"content\":\"stored question\"}\n",
    );
    let length = bytes.len() as u64;
    let digest = polylogue_model::BlobHash::of(bytes.as_bytes());
    let session = polylogue_model::SessionId::parse("gemini-cli:side-recording/u1").unwrap();
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, bytes).unwrap();

    let side = polylogue_sources::origin::TOOL_CONTEXT;
    let original = {
        let (mut engine, _lock) = engine_of(&home);
        // Supply the predecessor's discovery verdict to the ordinary capture
        // path. Its observation and bytes are written by the capture writer.
        let found = FoundFile {
            path: path.clone(),
            origin: polylogue_sources::origin::by_name(side).unwrap(),
        };
        let facts = FileFacts::of(&fs::metadata(&path).unwrap());
        let mut report = Report::default();
        let Some(file) = engine
            .capture
            .compare_file(&found, facts, false, &mut report)
            .unwrap()
        else {
            panic!("the predecessor's observation should capture a side file");
        };
        let captured = file.run(&engine.worker_context(), engine.pool.shared());
        captured.result.unwrap();
        home.read(|r| r.last_source_observation(side, "test-machine", &path))
            .unwrap()
    };
    let known = || {
        home.read(|r| r.known_watched_input_at("test-machine", path.as_os_str().as_encoded_bytes()))
            .unwrap()
    };
    let before = known();
    assert_eq!(before.input_id, original.0);
    assert_eq!(before.format, side);
    let chain = before.chain.unwrap();

    {
        let (mut engine, _lock) = engine_of(&home);
        assert!(
            collect::discover(&engine.config)
                .iter()
                .any(|file| file.path == path && file.origin == "gemini-cli")
        );
        let report = engine.run_until_idle().unwrap();
        assert!(report.errors.is_empty(), "{report:?}");
        assert_eq!(known(), before);
        assert!(home.read(|r| r.session(&session)).is_none());
        assert!(
            home.read(|r| r.last_source_observation("gemini-cli", "test-machine", &path))
                .is_none()
        );

        let recovered = home.read(|r| r.stored_range(&original.0, chain, 0, length, &engine.blobs));
        assert_eq!(polylogue_model::BlobHash::of(&recovered), digest);
        fs::create_dir_all(copy.parent().unwrap()).unwrap();
        fs::write(&copy, recovered).unwrap();

        #[cfg(feature = "faults")]
        {
            use polylogue_store::fault::{self, Action};
            fault::arm("capture.after_commit", "", Action::Fail, 0, 1);
            let interrupted = engine.import(std::slice::from_ref(&copy));
            fault::clear();
            assert!(!interrupted.unwrap().work.errors.is_empty());
        }
    }

    let (mut engine, _lock) = engine_of(&home);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    #[cfg(feature = "faults")]
    assert_eq!(home.read(|r| r.messages(&session, false)).len(), 1);
    let report = engine.import(std::slice::from_ref(&copy)).unwrap();
    assert!(
        report.refused.is_empty() && report.work.errors.is_empty(),
        "{report:?}"
    );
    assert_eq!(report.packages[0].original, Some(digest));
    #[cfg(feature = "faults")]
    assert_eq!(
        report.already_stored.as_slice(),
        std::slice::from_ref(&copy)
    );

    let imported = home.read(|r| r.last_source_observation("gemini-cli", "test-machine", &copy));
    assert_eq!(imported.as_ref().unwrap().0, digest.to_string());
    let repeated = engine.import(std::slice::from_ref(&copy)).unwrap();
    assert_eq!(
        repeated.already_stored.as_slice(),
        std::slice::from_ref(&copy)
    );
    let conflict = engine
        .import_with_options(
            std::slice::from_ref(&copy),
            &crate::ImportOptions {
                origin: Some("openai-chat".into()),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(
        conflict
            .work
            .errors
            .iter()
            .any(|error| error.message.contains("already parsed as another origin")),
        "{conflict:?}"
    );
    assert_eq!(
        home.read(|r| r.last_source_observation("gemini-cli", "test-machine", &copy)),
        imported
    );

    let suffix = b"{\"id\":\"a1\",\"type\":\"gemini\",\"content\":\"later answer\"}\n";
    fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(suffix)
        .unwrap();
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    let messages = home.read(|r| r.messages(&session, false));
    assert_eq!(
        messages
            .iter()
            .map(|message| message.text())
            .collect::<Vec<_>>(),
        ["stored question"]
    );

    let after = known();
    assert_eq!(after.input_id, original.0);
    assert_eq!(after.format, side);
    assert_eq!(after.chain, Some(chain));
    assert_eq!(after.stored, length + suffix.len() as u64);
    assert_eq!(
        home.read(|r| r.last_source_observation(side, "test-machine", &path)),
        Some(original.clone())
    );
    assert_eq!(
        home.read(|r| r.stored_range(&original.0, chain, 0, length, &engine.blobs)),
        bytes.as_bytes()
    );
    assert_eq!(
        home.read(|r| r.stored_range(&original.0, chain, length, after.stored, &engine.blobs)),
        suffix
    );
}

/// Reads the state of every watched file.
fn load(engine: &mut crate::Engine) {
    let mut report = Report::default();
    engine.capture.load(&mut report).unwrap();
    while !engine.capture.loaded() {
        engine
            .answered
            .recv_timeout(Duration::from_secs(10))
            .unwrap();
        engine.capture.take_results(&mut report);
        engine.capture.load(&mut report).unwrap();
    }
    assert!(report.errors.is_empty(), "{report:?}");
}

fn failure(about: &str) -> Failure {
    Failure::bug(about, "a failure a test put there")
}

/// What is failing in `engine`'s capture, by what it is about.
fn failing(engine: &crate::Engine) -> Vec<About> {
    engine.capture.retries.keys().cloned().collect()
}

/// A failure ends when its cause is gone, and not before. A look that no
/// longer finds a failing file as a file to store ends its failure and
/// that of its references, whether the file is gone or a directory is
/// there now; a failing file that is still there keeps its failure; a step's failure is not a file's. A
/// failure is kept under the path, not its text: one of a path that is
/// not text names that path.
#[test]
fn a_files_failure_ends_when_a_look_no_longer_finds_the_file() {
    use std::os::unix::ffi::OsStringExt;
    let home = polylogue_testkit::ClaudeHome::new();
    home.append(
        "stays.jsonl",
        &polylogue_testkit::claude_user("u1", "stays", "kept"),
    );
    home.append(
        "goes.jsonl",
        &polylogue_testkit::claude_user("u2", "goes", "kept"),
    );
    home.append(
        "becomes-a-directory.jsonl",
        &polylogue_testkit::claude_user("u3", "dir", "kept"),
    );
    let odd = home.file("x").with_file_name(std::ffi::OsString::from_vec(
        b"not-\xff-text.jsonl".to_vec(),
    ));
    std::fs::write(&odd, polylogue_testkit::claude_user("u4", "odd", "kept")).unwrap();
    let (mut engine, _lock) = engine_of(&home);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let (stays, goes, dir) = (
        home.file("stays.jsonl"),
        home.file("goes.jsonl"),
        home.file("becomes-a-directory.jsonl"),
    );
    // The collectors read no file whose name is not text, so such a path
    // can fail only as a path given by hand; its failure names it exactly.
    assert!(!engine.capture.locations.contains_key(&odd));
    assert_ne!(
        About::from(&odd),
        About::from(&std::path::PathBuf::from(odd.display().to_string()))
    );
    // Three files whose capture failed; the one that stays still cannot
    // be read.
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&stays, std::fs::Permissions::from_mode(0o000)).unwrap();
    assert!(
        std::fs::File::open(&stays).is_err(),
        "this test needs a user that cannot open a mode 000 file"
    );
    let mut report = Report::default();
    for path in [&stays, &goes, &dir] {
        engine
            .capture
            .failed(path, failure(&path.display().to_string()), &mut report);
    }
    engine
        .capture
        .failed("a step", failure("a step"), &mut report);

    std::fs::remove_file(&goes).unwrap();
    std::fs::remove_file(&dir).unwrap();
    std::fs::create_dir(&dir).unwrap();
    engine.capture.walk();
    engine.run_until_idle().unwrap();
    let mut left = failing(&engine);
    left.sort();
    // The walk itself succeeded: a file whose format it could not check is
    // a gap in coverage.
    let mut expected = vec![About::File(stays), About::Step("a step".into())];
    expected.sort();
    assert_eq!(left, expected);
}

/// A read that failed for a cause that may pass is tried again after a
/// while with the file unchanged; one that was denied waits for the file
/// to change.
#[test]
fn a_read_that_failed_for_a_passing_cause_is_tried_again() {
    let home = polylogue_testkit::ClaudeHome::new();
    home.append(
        "one.jsonl",
        &polylogue_testkit::claude_user("u1", "one", "kept"),
    );
    home.append(
        "two.jsonl",
        &polylogue_testkit::claude_user("u2", "two", "kept"),
    );
    let (mut engine, _lock) = engine_of(&home);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let mut report = Report::default();
    for (name, kind) in [
        ("one.jsonl", std::io::ErrorKind::Other),
        ("two.jsonl", std::io::ErrorKind::PermissionDenied),
    ] {
        let path = home.file(name);
        let facts = FileFacts::of(&std::fs::metadata(&path).unwrap());
        let origin = polylogue_sources::origin::by_name("claude-code").unwrap();
        let found = FoundFile {
            path: path.clone(),
            origin,
        };
        let named = Named::Location {
            seen: true,
            document: false,
        };
        let input = engine.capture.location_id(&path);
        let file = engine
            .capture
            .capture_of(&found, facts, true, input, named, None);
        let mut captured = crate::file_capture::FileWork::new(file).finish(None);
        captured.result = Err(std::io::Error::new(kind, "a read that failed").into());
        engine.capture.in_flight.insert(
            captured.file.input.id.clone(),
            RunningCapture {
                path,
                recheck: false,
            },
        );
        engine.capture.stored_file(captured, &mut report);
    }
    assert_eq!(report.errors.len(), 2);
    let (one, two) = (home.file("one.jsonl"), home.file("two.jsonl"));
    assert!(
        engine.capture.retries.next().is_some(),
        "the passing failure has a time to be tried again"
    );
    assert_eq!(engine.capture.locations[&one].unread, None);
    assert!(engine.capture.locations[&two].unread.is_some());
    // When its time has come, the file is looked at again, unchanged.
    let due = engine
        .capture
        .retries
        .due(Instant::now() + crate::retry::RETRY_AFTER * 2);
    assert_eq!(due, [About::File(one)]);
}

/// Files matching at listing time need no ordering, but a stale listing
/// must neither hide a silent change nor discharge a whole comparison.
#[test]
fn a_walk_keeps_matching_files_out_of_the_changed_queue_and_checks_them_late() {
    let home = polylogue_testkit::ClaudeHome::new();
    let append = |n: u32, text: &str| {
        let session = format!("s{n}");
        home.append(
            &format!("{session}.jsonl"),
            &polylogue_testkit::claude_user(&format!("{session}-{text}"), &session, text),
        );
    };
    let path = |n: u32| home.file(&format!("s{n}.jsonl"));
    for n in 0..64 {
        append(n, "first");
    }
    let (mut engine, _lock) = engine_of(&home);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());

    append(0, "offline");
    append(64, "new");
    let capture = &mut engine.capture;
    let (mut report, mut phases) = (Report::default(), Phases::unseen());
    capture.walk();
    capture.look(&mut report, &mut phases).unwrap();
    while matches!(capture.walk, Walk::Listing(_)) {
        engine
            .answered
            .recv_timeout(Duration::from_secs(10))
            .unwrap();
        capture.take_results(&mut report);
    }
    let Walk::Listed(listing) = &capture.walk else {
        panic!("walk ended without a listing");
    };
    assert_eq!(listing.matching.len(), 63);
    assert_eq!(listing.scan.found.len(), 2);

    // None of these post-listing changes is named by a watcher.
    append(1, "late");
    std::fs::remove_file(path(2)).unwrap();
    capture.locations.get_mut(&path(3)).unwrap().comparison = PrefixProof::Due;
    capture.locations.get_mut(&path(4)).unwrap().stored = 1;
    capture.look(&mut report, &mut phases).unwrap();
    assert_eq!(capture.found.len(), 2);
    assert_eq!(capture.found.front().unwrap().file.path, path(0));
    capture
        .compare_for(Duration::MAX, &mut report, &mut phases)
        .unwrap();
    assert_eq!((report.full_scans, report.inputs_seen), (1, 64));
    assert_eq!(report.inputs_changed, 5);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert!(capture.locations[&path(2)].facts.is_none());
    let changed: BTreeSet<_> = capture
        .waiting
        .changed
        .iter()
        .map(|k| k.path.clone())
        .collect();
    assert_eq!(
        changed,
        BTreeSet::from([path(0), path(1), path(3), path(4)])
    );
    assert_eq!(capture.waiting.new.len(), 1);
    assert_eq!(capture.waiting.new[0].path, path(64));
    eprintln!("walk: 65 listed, 2 ordered, 63 rechecked after listing, 5 queued, 1 gone");
}

/// A path the watcher names is looked at while a walk's files are still
/// being compared, ahead of them.
#[test]
fn a_path_named_during_a_walk_is_looked_at_ahead_of_the_walks_files() {
    let home = polylogue_testkit::ClaudeHome::new();
    for n in 0..40 {
        home.append(
            &format!("walked-{n:02}.jsonl"),
            &polylogue_testkit::claude_user(&format!("u{n}"), &format!("walked-{n}"), "kept"),
        );
    }
    let (mut engine, _lock) = engine_of(&home);
    let mut report = Report::default();
    let mut phases = crate::run::Phases::unseen();
    load(&mut engine);
    engine.capture.walk();
    while !matches!(engine.capture.walk, Walk::Comparing(_)) {
        engine.capture.look(&mut report, &mut phases).unwrap();
        engine
            .answered
            .recv_timeout(Duration::from_secs(10))
            .unwrap();
        engine.capture.take_results(&mut report);
        engine.capture.look(&mut report, &mut phases).unwrap();
    }
    assert_eq!(engine.capture.found.len(), 40);
    // Written now, while the walk's files wait to be compared.
    home.append(
        "now.jsonl",
        &polylogue_testkit::claude_user("n", "now", "written now"),
    );
    engine.capture.changed.insert(home.file("now.jsonl"));
    engine.capture.look(&mut report, &mut phases).unwrap();
    assert_eq!(engine.capture.found.len(), 41);
    assert_eq!(engine.capture.found[0].file.path, home.file("now.jsonl"));
    assert!(
        matches!(engine.capture.walk, Walk::Comparing(_)),
        "the walk goes on"
    );
    assert!(engine.capture.changed.is_empty());
}

/// The index writer commits its open batch before it answers a walk's
/// report, so a walk makes one report and not one for each folder. A walk
/// that finds nothing new commits no batch of its own.
#[cfg(feature = "faults")]
#[test]
fn a_walk_of_many_folders_makes_one_report() {
    use polylogue_store::fault::{self, Action};
    let home = polylogue_testkit::ClaudeHome::new();
    for n in 0..5 {
        let name = format!("s{n}");
        let folder = home.home.join(format!(".claude/projects/-p{n}"));
        std::fs::create_dir_all(&folder).unwrap();
        let line = polylogue_testkit::claude_user("u", &name, "kept");
        std::fs::write(folder.join(format!("{name}.jsonl")), line).unwrap();
    }
    let (mut engine, _lock) = engine_of(&home);
    let errors = engine.run_until_idle().unwrap().errors;
    assert!(errors.is_empty(), "{errors:?}");
    assert_eq!(home.count("SELECT count(*) AS n FROM session"), 5);

    fault::arm("write.coverage", "", Action::Record, 0, u32::MAX);
    fault::arm("write.batch_commit", "", Action::Record, 0, u32::MAX);
    let report = engine.run_until_idle().unwrap();
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!((report.full_scans, report.inputs_seen), (1, 5));
    assert_eq!(fault::recorded("write.coverage").len(), 1);
    assert!(fault::recorded("write.batch_commit").is_empty());
}

/// Listing every source takes long on a busy disk. A file written meanwhile
/// is stored and parsed before the listing ends, and the walk, which has not
/// seen it, does not take it for gone.
#[cfg(feature = "faults")]
#[test]
fn a_file_written_while_the_sources_are_listed_does_not_wait() {
    use polylogue_store::fault::{self, Action};
    let home = polylogue_testkit::ClaudeHome::new();
    let line = polylogue_testkit::claude_user;
    home.append("old.jsonl", &line("o", "old", "kept"));
    let (mut engine, _lock) = engine_of(&home);
    let errors = engine.run_until_idle().unwrap().errors;
    assert!(errors.is_empty(), "{errors:?}");
    let sessions = || home.count("SELECT count(*) AS n FROM session");
    assert_eq!(sessions(), 1);

    fault::arm("source.walk", "", Action::Hold, 0, 1);
    let release = fault::ReleaseOnDrop;
    engine.capture.walk();
    let mut report = Report::default();
    engine.drive(&mut report, None, |_| true).unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(10)));
    // Written after the walk looked at its directory, as the watcher says.
    home.append("now.jsonl", &line("n", "now", "written now"));
    let now = home.file("now.jsonl");
    engine.capture.changed.insert(now.clone());
    let within = Instant::now() + Duration::from_secs(10);
    engine
        .drive(&mut report, Some(within), |_| sessions() == 2)
        .unwrap();
    assert_eq!(sessions(), 2, "it waits for the listing");
    assert!(matches!(engine.capture.walk, Walk::Listing(_)));

    drop(release);
    let errors = engine.run_until_idle().unwrap().errors;
    assert!(errors.is_empty(), "{errors:?}");
    fault::clear();
    assert_eq!(sessions(), 2);
    assert!(engine.capture.locations[&now].facts.is_some());
}

/// Reading what a large archive knows of every file takes long. Meanwhile a
/// line written now, and one written while no daemon ran, are stored and
/// parsed, and nothing beside the loop takes the connection it reads through.
#[cfg(feature = "faults")]
#[test]
fn a_file_written_while_the_source_state_is_read_does_not_wait() {
    use polylogue_store::fault::{self, Action};
    let home = polylogue_testkit::ClaudeHome::new();
    let line = polylogue_testkit::claude_user;
    for name in ["one", "two", "gone"] {
        home.append(&format!("{name}.jsonl"), &line(name, name, "kept"));
    }
    {
        let (mut engine, _lock) = engine_of(&home);
        let errors = engine.run_until_idle().unwrap().errors;
        assert!(errors.is_empty(), "{errors:?}");
    }
    home.append("one.jsonl", &line("one-2", "one", "without a daemon"));
    std::fs::remove_file(home.file("gone.jsonl")).unwrap();

    let (mut engine, _lock) = engine_of(&home);
    fault::arm("read.watched_inputs", "", Action::Hold, 0, 1);
    let release = fault::ReleaseOnDrop;
    let mut report = Report::default();
    engine.drive(&mut report, None, |_| true).unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(10)));
    home.append("two.jsonl", &line("two-2", "two", "written now"));
    engine.capture.changed.insert(home.file("two.jsonl"));
    let messages = || home.count("SELECT count(*) AS n FROM message");
    let within = Instant::now() + Duration::from_secs(10);
    engine
        .drive(&mut report, Some(within), |_| messages() == 5)
        .unwrap();
    assert_eq!(messages(), 5, "they wait for the source state");
    assert!(matches!(engine.capture.known, Known::Loading(_)));
    let stored = || home.count("SELECT count(*) AS n FROM inputs.revision");
    let before = stored();

    drop(release);
    let errors = engine.run_until_idle().unwrap().errors;
    assert!(errors.is_empty(), "{errors:?}");
    fault::clear();
    // The facts read meanwhile are older than what was stored: they replace
    // nothing, and no file is stored again.
    assert_eq!(stored(), before);
    assert_eq!(home.texts("one"), ["kept", "without a daemon"]);
    assert_eq!(home.texts("two"), ["kept", "written now"]);
    assert!(
        engine.capture.locations[&home.file("gone.jsonl")]
            .facts
            .is_none()
    );
}

/// A folder that became a link is listed under its new path only. Its files
/// are still there under the old one: the walk does not take them for gone and
/// asks the archive nothing about them. Once a file went, both paths say so.
#[cfg(feature = "faults")]
#[test]
fn files_below_a_folder_that_became_a_link_cost_no_archive_read() {
    use polylogue_store::fault::{self, Action};
    let home = polylogue_testkit::ClaudeHome::new();
    let projects = home.home.join(".claude/projects");
    let (old, new) = (projects.join("-old"), projects.join("-new"));
    std::fs::create_dir_all(&old).unwrap();
    for name in ["stays", "goes"] {
        let line = polylogue_testkit::claude_user(&format!("{name}-1"), name, "kept");
        std::fs::write(old.join(format!("{name}.jsonl")), line).unwrap();
    }
    let (mut engine, _lock) = engine_of(&home);
    let mut walk = || {
        fault::arm("source.gone", "", Action::Record, 0, u32::MAX);
        let report = engine.run_until_idle().unwrap();
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        assert_eq!(report.full_scans, 1);
        let asked = fault::recorded("source.gone").len();
        fault::clear();
        let there = |path: PathBuf| {
            let at = &engine.capture.locations[&path];
            at.facts.is_some()
        };
        let there = [&old, &new].map(|folder| {
            ["stays", "goes"].map(|name| {
                let path = folder.join(format!("{name}.jsonl"));
                engine.capture.locations.contains_key(&path) && there(path)
            })
        });
        (asked, there)
    };
    assert_eq!(walk(), (0, [[true, true], [false, false]]));

    std::fs::rename(&old, &new).unwrap();
    std::os::unix::fs::symlink(&new, &old).unwrap();
    assert_eq!(walk(), (0, [[true, true], [true, true]]));

    std::fs::remove_file(new.join("goes.jsonl")).unwrap();
    assert_eq!(walk(), (2, [[true, false], [true, false]]));
    assert_eq!(walk(), (0, [[true, false], [true, false]]));
}

/// A file that is missing at the first look and there again before the archive
/// is asked for its newest revision is not recorded as gone.
#[cfg(feature = "faults")]
#[test]
fn a_file_that_returns_before_the_archive_is_asked_is_not_gone() {
    use polylogue_store::fault::{self, Action};
    let home = polylogue_testkit::ClaudeHome::new();
    let line = polylogue_testkit::claude_user("u", "one", "kept");
    home.append("one.jsonl", &line);
    let (mut engine, _lock) = engine_of(&home);
    let errors = engine.run_until_idle().unwrap().errors;
    assert!(errors.is_empty(), "{errors:?}");
    let path = home.file("one.jsonl");
    std::fs::remove_file(&path).unwrap();

    fault::arm("source.gone", "one.jsonl", Action::Hold, 0, 1);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let _release = fault::ReleaseOnDrop;
            assert!(fault::wait_held_within(Duration::from_secs(10)));
            home.append("one.jsonl", &line);
        });
        engine.capture.observe_gone(&path).unwrap();
    });
    fault::clear();
    assert!(engine.capture.sightings.is_empty());
    assert!(engine.capture.locations[&path].facts.is_some());
    let errors = engine.run_until_idle().unwrap().errors;
    assert!(errors.is_empty(), "{errors:?}");
    let gone = "SELECT count(*) AS n FROM inputs.observation WHERE kind = 'deleted'";
    assert_eq!(home.count(gone), 0);
}

/// Looking whether files are gone takes its turn like comparing them does: a
/// file named meanwhile goes ahead of the rest.
#[test]
fn a_named_file_goes_ahead_of_the_look_for_gone_files() {
    let home = polylogue_testkit::ClaudeHome::new();
    let line = polylogue_testkit::claude_user;
    let names = ["a.jsonl", "b.jsonl", "c.jsonl"];
    for name in names {
        home.append(name, &line(name, name, "kept"));
    }
    let (mut engine, _lock) = engine_of(&home);
    let errors = engine.run_until_idle().unwrap().errors;
    assert!(errors.is_empty(), "{errors:?}");
    for name in names {
        std::fs::remove_file(home.file(name)).unwrap();
    }
    let capture = &mut engine.capture;
    capture.walk_wanted = false;
    capture.walk = Walk::Comparing(Comparison::default());
    let gone = |capture: &Capture| {
        let gone = |name: &&str| capture.locations[&home.file(name)].facts.is_none();
        names.iter().filter(|name| gone(name)).count()
    };
    let (mut report, mut phases) = (Report::default(), crate::run::Phases::unseen());
    let mut turn = |capture: &mut Capture| {
        capture.look(&mut report, &mut phases).unwrap();
        capture
            .compare_for(Duration::ZERO, &mut report, &mut phases)
            .unwrap();
        report.inputs_changed
    };
    assert_eq!((turn(capture), gone(capture)), (0, 1));
    home.append("now.jsonl", &line("n", "now", "written now"));
    capture.changed.insert(home.file("now.jsonl"));
    assert_eq!((turn(capture), gone(capture)), (1, 1));
    assert_eq!((turn(capture), gone(capture)), (1, 2));
    assert_eq!((turn(capture), gone(capture)), (1, 3));
    assert!(capture.walk.compares());
    turn(capture);
    assert!(!capture.walk.compares(), "the walk has ended");
}

/// Files that change after the walk has listed them, some named by the
/// watcher and some missed by it, are taken as they are at the end: nothing
/// older replaces them, a file that went is gone and one made anew is not.
/// A walk asked for meanwhile begins after this one.
#[cfg(feature = "faults")]
#[test]
fn files_that_change_after_they_were_listed_are_taken_as_they_are() {
    use polylogue_store::fault::{self, Action};
    let home = polylogue_testkit::ClaudeHome::new();
    let line = polylogue_testkit::claude_user;
    let all = ["grows", "grows-missed", "goes", "goes-missed", "returns"];
    for name in all {
        home.append(
            &format!("{name}.jsonl"),
            &line(&format!("{name}-1"), name, "first"),
        );
    }
    let (mut engine, _lock) = engine_of(&home);
    let errors = engine.run_until_idle().unwrap().errors;
    assert!(errors.is_empty(), "{errors:?}");
    let file = |name: &str| home.file(&format!("{name}.jsonl"));

    fault::arm("source.walk", "", Action::Hold, 0, 1);
    let release = fault::ReleaseOnDrop;
    engine.capture.walk();
    let mut report = Report::default();
    engine.drive(&mut report, None, |_| true).unwrap();
    assert!(fault::wait_held_within(Duration::from_secs(10)));
    for name in ["grows", "grows-missed"] {
        home.append(
            &format!("{name}.jsonl"),
            &line(&format!("{name}-2"), name, "second"),
        );
    }
    for name in ["goes", "goes-missed", "returns"] {
        std::fs::remove_file(file(name)).unwrap();
    }
    engine
        .capture
        .changed
        .extend(["grows", "goes", "returns"].map(file));
    let within = |seconds| Some(Instant::now() + Duration::from_secs(seconds));
    let named_taken = |engine: &crate::Engine| {
        let facts = |name: &str| engine.capture.locations[&file(name)].facts;
        facts("goes").is_none() && facts("returns").is_none()
    };
    engine.drive(&mut report, within(10), named_taken).unwrap();
    assert!(
        named_taken(&engine),
        "a file that went waits for the listing"
    );
    home.append("returns.jsonl", &line("anew-1", "anew", "made anew"));
    engine.capture.changed.insert(file("returns"));
    engine.capture.walk();
    engine.drive(&mut report, None, |_| true).unwrap();
    assert!(matches!(engine.capture.walk, Walk::Listing(_)));
    assert!(engine.capture.walk_wanted, "it begins after this one");

    // Only this walk's result counts below.
    engine.capture.walk_wanted = false;
    drop(release);
    let settled = |engine: &crate::Engine| engine.quiet();
    engine.drive(&mut report, within(10), settled).unwrap();
    fault::clear();
    assert!(settled(&engine));
    assert!(report.errors.is_empty(), "{report:?}");
    for name in ["grows", "grows-missed", "returns"] {
        let now = FileFacts::of(&std::fs::metadata(file(name)).unwrap());
        assert_eq!(
            engine.capture.locations[&file(name)].facts,
            Some(now),
            "{name}"
        );
    }
    for name in ["goes", "goes-missed"] {
        assert_eq!(engine.capture.locations[&file(name)].facts, None, "{name}");
    }
    let messages = |session: &str| {
        home.count(&format!(
            "SELECT count(*) AS n FROM message m JOIN session s ON s.pk = m.session_pk
             WHERE s.native_id = '{session}'"
        ))
    };
    assert_eq!(["grows", "grows-missed", "anew"].map(messages), [2, 2, 1]);
}

/// A capture that panicked is recorded as failing and waits for its file
/// to change: it is not looked at again by itself.
#[test]
fn a_capture_that_panicked_waits_for_its_file_to_change() {
    let home = polylogue_testkit::ClaudeHome::new();
    home.append(
        "one.jsonl",
        &polylogue_testkit::claude_user("u1", "one", "kept"),
    );
    let (mut engine, _lock) = engine_of(&home);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let path = home.file("one.jsonl");
    let facts = FileFacts::of(&std::fs::metadata(&path).unwrap());
    let origin = polylogue_sources::origin::by_name("claude-code").unwrap();
    let found = FoundFile {
        path: path.clone(),
        origin,
    };
    let named = Named::Location {
        seen: true,
        document: false,
    };
    let input = engine.capture.location_id(&path);
    let file = engine
        .capture
        .capture_of(&found, facts, true, input, named, None);
    let captured = crate::file_capture::FileWork::new(file)
        .finish(Some(crate::pool::Cut::Panicked("a defect".into())));
    engine.capture.in_flight.insert(
        captured.file.input.id.clone(),
        RunningCapture {
            path: path.clone(),
            recheck: false,
        },
    );
    let mut report = Report::default();
    engine.capture.stored_file(captured, &mut report);
    assert_eq!(report.errors.len(), 1, "{:?}", report.errors);
    assert_eq!(failing(&engine), [About::File(path.clone())]);
    assert!(
        engine.capture.locations[&path].unread.is_some(),
        "the file is taken as unread until it changes"
    );
    assert!(
        engine.capture.again.is_none(),
        "the file is looked at again by itself"
    );
    assert!(engine.capture.retries.next().is_none());
}

/// A session of about `bytes` bytes, written whole.
fn large_session(home: &polylogue_testkit::ClaudeHome, name: &str, bytes: usize) {
    let text = "x".repeat(4000);
    let mut body = String::with_capacity(bytes + 8192);
    let mut n = 0;
    while body.len() < bytes {
        body.push_str(&polylogue_testkit::claude_user(
            &format!("u{n}"),
            "big",
            &text,
        ));
        n += 1;
    }
    std::fs::create_dir_all(home.file(name).parent().unwrap()).unwrap();
    std::fs::write(home.file(name), body).unwrap();
}

/// An append behind a long stored prefix that is compared whole is long
/// work, so short captures go beside it, and it is stored once the whole
/// prefix matched.
#[test]
fn an_append_behind_a_long_prefix_is_long_work() {
    let home = polylogue_testkit::ClaudeHome::new();
    large_session(&home, "big.jsonl", (LONG_READ_BYTES + (1 << 20)) as usize);
    let path = home.file("big.jsonl");
    let (mut engine, _lock) = engine_of(&home);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    home.append(
        "big.jsonl",
        &polylogue_testkit::claude_user("b1", "big", "appended"),
    );
    let found = FoundFile {
        path: path.clone(),
        origin: polylogue_sources::origin::by_name("claude-code").unwrap(),
    };
    let facts = FileFacts::of(&std::fs::metadata(&path).unwrap());
    let mut report = Report::default();
    // As after a restart: nothing says how far the file was compared.
    engine.capture.locations.get_mut(&path).unwrap().comparison = Default::default();
    let queued = engine
        .capture
        .compare_file(&found, facts, false, &mut report)
        .unwrap();
    assert!(
        queued.is_some_and(|capture| capture.one_long_part()),
        "a small append behind a long prefix is long work"
    );
    let report = engine.run_until_idle().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    assert!(report.file_capture.prefix_bytes > LONG_READ_BYTES);
    assert_eq!(engine.capture.locations[&path].stored, facts.size);
}

/// A same-size change inside a long prefix, coalesced with an append, is
/// stored as a rewrite by the whole comparison a restarted engine makes.
#[test]
fn a_long_prefix_changed_with_an_append_is_stored_as_a_rewrite() {
    use std::io::{Seek as _, Write as _};
    let home = polylogue_testkit::ClaudeHome::new();
    large_session(&home, "big.jsonl", (LONG_READ_BYTES + (1 << 20)) as usize);
    let path = home.file("big.jsonl");
    let (mut engine, _lock) = engine_of(&home);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let chain = engine.capture.locations[&path].chain;
    engine.capture.locations.get_mut(&path).unwrap().comparison = Default::default();
    {
        let mut file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.seek(std::io::SeekFrom::Start(1 << 20)).unwrap();
        file.write_all(b"y").unwrap();
    }
    home.append(
        "big.jsonl",
        &polylogue_testkit::claude_user("b1", "big", "appended"),
    );
    let report = engine.run_until_idle().unwrap();
    assert!(report.errors.is_empty(), "{report:?}");
    let known = &engine.capture.locations[&path];
    assert_ne!(known.chain, chain, "a rewrite starts a new chain");
    assert_eq!(known.stored, std::fs::metadata(&path).unwrap().len());
}

/// A location's bytes are its first when it was never seen, or when it was
/// last seen gone; other bytes found in their place are a rewrite.
#[test]
fn a_file_made_anew_after_it_was_gone_is_a_first_revision() {
    let home = polylogue_testkit::ClaudeHome::new();
    let path = home.file("one.jsonl");
    let (mut engine, _lock) = engine_of(&home);
    for (text, goes) in [("one", false), ("another", true), ("a third", false)] {
        std::fs::remove_file(&path).ok();
        let user = polylogue_testkit::claude_user("u1", "one", text);
        home.append("one.jsonl", &user);
        engine.capture.walk();
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
        if goes {
            std::fs::remove_file(&path).unwrap();
            engine.capture.walk();
            assert!(engine.run_until_idle().unwrap().errors.is_empty());
        }
    }
    let kinds = |table: &str, order: &str| {
        let sql = format!("SELECT kind FROM inputs.{table} ORDER BY {order}");
        let reader = engine.reads.reader().unwrap();
        let rows = reader.query(&sql, &[]).unwrap();
        rows.iter()
            .map(|row| row["kind"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>()
    };
    assert_eq!(kinds("revision", "number"), ["first", "rewritten", "first"]);
    assert_eq!(
        kinds("observation", "commit_number, id"),
        ["first", "rewritten", "deleted", "first"]
    );
}

/// Another capture can store a newer revision between a look and its commit.
/// The look is refused without a failure, and the file is looked at again.
#[test]
fn a_look_overtaken_by_a_newer_revision_is_made_again_without_a_failure() {
    let looks: [fn(RevisionPoint) -> Op; 3] = [
        |over| Op::Seen {
            over,
            point: over,
            compared: false,
        },
        |over| Op::Prefix { over, length: 1 },
        |over| Op::Gone { over },
    ];
    for look in looks {
        let home = polylogue_testkit::ClaudeHome::new();
        let path = home.file("one.jsonl");
        home.append(
            "one.jsonl",
            &polylogue_testkit::claude_user("u1", "one", "older"),
        );
        let (mut engine, _lock) = engine_of(&home);
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
        let input = engine.capture.location_id(&path);
        let older = engine.archive.latest_revision(&input).unwrap().unwrap();
        home.append(
            "one.jsonl",
            &polylogue_testkit::claude_user("u2", "one", "newer"),
        );
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
        let facts = FileFacts::of(&std::fs::metadata(&path).unwrap());
        let observations = "SELECT count(*) AS n FROM inputs.observation";
        let recorded = home.count(observations);

        engine.capture.sighted(&path, look(older), None).unwrap();
        let mut report = Report::default();
        while !engine.capture.sightings.is_empty() {
            engine.capture.take_results(&mut report);
            std::thread::yield_now();
        }
        assert!(report.errors.is_empty(), "{report:?}");
        assert!(failing(&engine).is_empty());
        let (_, again) = engine.capture.again.as_ref().unwrap();
        assert!(again.contains(&path), "the file is looked at again");
        assert_eq!(engine.capture.locations[&path].facts, Some(facts));
        assert_eq!(home.count(observations), recorded);

        // Read again from the archive, the file is there and holds both.
        engine.capture.reload();
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
        assert_eq!(engine.capture.locations[&path].facts, Some(facts));
        assert_eq!(home.texts("one"), ["older", "newer"]);
        assert_eq!(home.count(observations), recorded);
    }
}

/// A capture whose commit stands but whose answer is lost with the process:
/// the next start finds the bytes stored and adds nothing.
#[cfg(feature = "faults")]
#[test]
fn an_append_stored_before_a_crash_adds_nothing_after_the_restart() {
    use polylogue_store::fault::{self, Action};
    let home = polylogue_testkit::ClaudeHome::new();
    let path = home.file("one.jsonl");
    home.append(
        "one.jsonl",
        &polylogue_testkit::claude_user("u1", "one", "older"),
    );
    let input = {
        let (mut engine, _lock) = engine_of(&home);
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
        home.append(
            "one.jsonl",
            &polylogue_testkit::claude_user("u2", "one", "newer"),
        );
        let found = FoundFile {
            path: path.clone(),
            origin: polylogue_sources::origin::by_name("claude-code").unwrap(),
        };
        let facts = FileFacts::of(&std::fs::metadata(&path).unwrap());
        let work = engine
            .capture
            .compare_file(&found, facts, true, &mut Report::default())
            .unwrap()
            .expect("the append is seen");
        // The engine ends at the lost answer, before the loop hears of it.
        fault::arm("capture.after_commit", "", Action::Fail, 0, 1);
        let captured = work.run(&engine.worker_context(), engine.pool.shared());
        fault::clear();
        assert!(captured.result.is_err());
        engine.capture.location_id(&path)
    };
    let count = |table: &str| home.count(&format!("SELECT count(*) AS n FROM inputs.{table}"));
    let stored = || ["chain", "revision", "extent", "observation"].map(count);
    let before = stored();
    assert_eq!(before[..3], [1, 2, 2]);

    let (mut engine, _lock) = engine_of(&home);
    // Its facts are compared, and its bytes when those are not known.
    for known in [true, false] {
        if !known {
            load(&mut engine);
            let location = engine.capture.locations.get_mut(&path).unwrap();
            location.facts = None;
        }
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
        assert_eq!(stored()[..3], before[..3]);
        assert_eq!(home.texts("one"), ["older", "newer"]);
    }
    let head = engine.archive.latest_revision(&input).unwrap().unwrap();
    let whole = std::fs::read(&path).unwrap();
    assert_eq!(
        home.read(|r| r.stored_range(&input, head.chain, 0, head.length, &engine.blobs)),
        whole
    );
}

#[test]
fn source_observations_survive_idle_and_reopen() {
    let home = polylogue_testkit::ClaudeHome::new();
    home.append(
        "observed.jsonl",
        &polylogue_testkit::claude_user("u", "observed", "hello"),
    );
    let seen = || {
        home.read(|r| {
            Ok(r.sources(&[], 0)?
                .into_iter()
                .find(|r| r.origin == "claude-code")
                .unwrap()
                .newest
                .unwrap())
        })
    };
    let at = {
        let (mut engine, _lock) = engine_of(&home);
        engine.run_until_idle().unwrap();
        let at = seen();
        engine.run_until_idle().unwrap();
        assert_eq!(at, seen());
        at
    };
    let (mut engine, _lock) = engine_of(&home);
    engine.run_until_idle().unwrap();
    assert_eq!(at, seen());
}
