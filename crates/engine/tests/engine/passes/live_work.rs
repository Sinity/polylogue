//! What waits for what at the workers (docs/architecture.md, One path):
//! a file being written is stored and parsed after one part of whatever
//! long task holds the worker (a parse, a re-parse, an export, the
//! storing of a long file), storing files never read does not wait for a
//! long parse, bytes stored are parsed while their file is still being
//! stored, and a file that is gone fails no more.

use super::*;
use polylogue_engine::{Lifetime, LoopMsg, SharedLoopStatus};
use polylogue_store::fault::{self, Action};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// A session of `lines` records, each its own part at a 256-byte range.
fn long_session(session: &str, lines: usize) -> String {
    (0..lines)
        .map(|n| {
            user(
                &format!("{session}-{n}"),
                session,
                &format!("line {n} ").repeat(24),
            )
        })
        .collect()
}

fn until(what: &str, mut ready: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(60);
    while !ready() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        // Each look opens readers, which ends the writer's open batch:
        // looking seldom keeps the parse it watches at its own speed.
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// How far the index's parse of the watched file `name` has come, and
/// the length stored of it.
fn parsed_of(w: &ClaudeHome, name: &str) -> (u64, u64) {
    let reads = w.reads();
    let reader = reads.reader().unwrap();
    let Some(known) = reader
        .known_watched_input_at("test-machine", w.file(name).as_os_str().as_encoded_bytes())
        .unwrap()
    else {
        return (0, 0);
    };
    let Some(chain) = known.chain else {
        return (0, known.stored);
    };
    let state = reader.chain_state(&known.input_id, chain).unwrap();
    (state.parsed_to(), known.stored)
}

struct Running {
    stop: polylogue_store::cancellation::Cancellation,
    tx: crossbeam_channel::Sender<LoopMsg>,
    status: Arc<SharedLoopStatus>,
    looping: Option<std::thread::JoinHandle<()>>,
    _lock: polylogue_store::ArchiveLock,
}

/// The loop on its own thread, with `workers` parse workers and parts of
/// 256 bytes.
fn running(w: &ClaudeHome, workers: usize) -> Running {
    let mut config = w.config(256);
    config.workers = workers;
    running_as(w, config)
}

fn running_as(w: &ClaudeHome, config: polylogue_engine::Config) -> Running {
    running_with_importer(w, config).0
}

fn running_with_importer(
    w: &ClaudeHome,
    config: polylogue_engine::Config,
) -> (Running, polylogue_engine::FileImport) {
    let (archive, lock) = Archive::open_or_create(&w.root).unwrap();
    let stop = archive.stop().clone();
    let mut engine = Engine::new(config, archive).unwrap();
    let (tx, rx) = crossbeam_channel::unbounded();
    let status = Arc::new(SharedLoopStatus::default());
    let importer = engine.file_import();
    let looping = {
        let (tx, status) = (tx.clone(), Arc::clone(&status));
        std::thread::spawn(move || {
            engine
                .run(tx, rx, &status, Lifetime::UntilStopped, || {})
                .unwrap();
        })
    };
    (
        Running {
            stop,
            tx,
            status,
            looping: Some(looping),
            _lock: lock,
        },
        importer,
    )
}

impl Drop for Running {
    fn drop(&mut self) {
        self.stop.cancel();
        // An assertion can unwind while a worker is held. Cancellation
        // alone cannot wake it, and the loop joins all its workers.
        fault::release();
        if let Some(looping) = self.looping.take()
            && let Err(panic) = looping.join()
            && !std::thread::panicking()
        {
            std::panic::resume_unwind(panic);
        }
    }
}

/// Stores `long.jsonl`, a session of `lines` records, without parsing it:
/// the loop then finds one chain to parse in thousands of parts.
fn stored_long_session(w: &ClaudeHome, lines: usize) {
    fault::clear();
    w.append("long.jsonl", &long_session("long", lines));
    fault::arm("parse", "long.jsonl", Action::Fail, 0, u32::MAX);
    let (mut engine, _lock) = w.engine(64 << 20);
    let stored = engine.run_until_idle().unwrap();
    assert_eq!(stored.inputs_changed, 1, "{stored:?}");
    fault::clear();
}

/// One worker is parsing a long session, part by part, when another file
/// is written. The new file is stored and parsed after at most the part
/// in hand: it is readable while much of the long session still waits.
#[test]
fn a_file_written_now_waits_for_one_part_of_a_long_parse() {
    let w = ClaudeHome::new();
    stored_long_session(&w, 200);
    fault::arm("parse", "long.jsonl", Action::Hold, 2, 1);
    let run = running(&w, 1);
    assert!(
        fault::wait_held_within(Duration::from_secs(60)),
        "the long session's parse never began"
    );
    fault::arm("watch.event", "now.jsonl", Action::Record, 0, u32::MAX);
    w.append("now.jsonl", &user("n1", "now", "written now"));
    // The watcher has the new file before the held part goes on.
    fault::wait_recorded("watch.event");
    fault::release();
    until("the file written now", || w.texts("now").len() == 1);
    let (parsed, stored) = parsed_of(&w, "long.jsonl");
    assert!(
        parsed < stored / 4 * 3,
        "the long session was parsed to {parsed} of {stored} before the file written now"
    );
    until("the long session", || {
        let (parsed, stored) = parsed_of(&w, "long.jsonl");
        parsed == stored
    });
    assert_eq!(w.texts("long").len(), 200);
    drop(run);
    fault::clear();
}

/// Files never read are stored while a long session is parsed: with one
/// worker, storing them takes turns with the parse and does not wait for
/// it to end.
#[test]
fn storing_files_never_read_does_not_wait_for_a_long_parse() {
    let w = ClaudeHome::new();
    stored_long_session(&w, 200);
    for n in 0..5 {
        let session = format!("short{n}");
        w.append(
            &format!("{session}.jsonl"),
            &user(&format!("s{n}"), &session, "short"),
        );
    }
    let run = running(&w, 1);
    until("every file to be stored", || {
        w.count("SELECT count(*) AS n FROM inputs.revision") == 6
    });
    let (parsed, stored) = parsed_of(&w, "long.jsonl");
    assert!(
        parsed < stored / 4 * 3,
        "every file was stored only once the long session was parsed to {parsed} of {stored}"
    );
    until("the long session", || {
        let (parsed, stored) = parsed_of(&w, "long.jsonl");
        stored > 0 && parsed == stored
    });
    drop(run);
}

/// A long session is being parsed again, under a new parser version, when
/// another file is written. A re-parse keeps the parts it has staged
/// until its one transaction, so it is not set aside; one worker stays
/// free of such tasks, and the new file is stored and parsed there while
/// the re-parse is still at the part it was held in. The chain is longer
/// than the bytes the workers may hold: it is counted apart from the
/// parts of other tasks, which are let in all the same.
#[test]
fn a_file_written_now_does_not_wait_for_a_long_reparse() {
    fault::clear();
    let w = ClaudeHome::new();
    w.append("long.jsonl", &long_session("long", 400));
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        let first = engine.run_until_idle().unwrap();
        assert!(first.errors.is_empty(), "{first:?}");
        let (chains, _) =
            polylogue_store::fixture::older_parse(&engine.archive, "claude-code").unwrap();
        assert_eq!(chains, 1);
    }
    let current = polylogue_sources::origin::by_name("claude-code")
        .unwrap()
        .parse_version();
    let version_of_long = || {
        let reads = w.reads();
        let reader = reads.reader().unwrap();
        let known = reader
            .known_watched_input_at(
                "test-machine",
                w.file("long.jsonl").as_os_str().as_encoded_bytes(),
            )
            .unwrap()
            .unwrap();
        let state = reader
            .chain_state(&known.input_id, known.chain.unwrap())
            .unwrap();
        state.version().map(str::to_owned)
    };
    assert_ne!(version_of_long().as_deref(), Some(current.as_str()));
    fault::arm("parse", "long.jsonl", Action::Hold, 2, 1);
    let mut config = w.config(256);
    config.workers = 2;
    config.bytes_in_flight = 64 << 10;
    assert!(fs::metadata(w.file("long.jsonl")).unwrap().len() > config.bytes_in_flight);
    let run = running_as(&w, config);
    assert!(
        fault::wait_held_within(Duration::from_secs(60)),
        "the long session's re-parse never began"
    );
    w.append("now.jsonl", &user("n1", "now", "written now"));
    // The re-parse stays held in its part: the other worker has the file.
    until("the file written now", || w.texts("now").len() == 1);
    assert!(fault::held(), "the re-parse went on by itself");
    assert_ne!(
        version_of_long().as_deref(),
        Some(current.as_str()),
        "the whole re-parse of the long session committed before the file written now was readable"
    );
    fault::release();
    until("the long session's re-parse", || {
        version_of_long().as_deref() == Some(current.as_str())
    });
    assert_eq!(w.texts("long").len(), 400);
    drop(run);
    fault::clear();
}

/// A long export is being delivered when a file is written. An export's
/// parse keeps its scan to its end, so it is not set aside; one worker
/// stays free of such tasks, and the new file is stored and parsed there
/// while the export is still at the delivery it was held in.
#[test]
fn a_file_written_now_does_not_wait_for_a_long_export() {
    fault::clear();
    let w = ClaudeHome::new();
    let export = w.dir.path().join("conversations.json");
    fs::write(&export, super::export_turns::chatgpt_export(60)).unwrap();
    let mut config = w.config(256);
    config.workers = 2;
    // The import answers at once and leaves its parse to catch-up.
    config.live_every = Duration::ZERO;
    fault::arm("export.delivery", "", Action::Hold, 2, 1);
    let (run, importer) = running_with_importer(&w, config);
    let options = polylogue_engine::ImportOptions {
        authorship: Some(polylogue_model::authorship::Authorship {
            author: polylogue_model::Author::Script("test".into()),
            via: polylogue_model::authorship::Channel::Import,
        }),
        ..Default::default()
    };
    importer
        .submit(&[export], &options, &run.tx, || Ok(()))
        .unwrap();
    assert!(
        fault::wait_held_within(Duration::from_secs(60)),
        "the export never reached its third delivery"
    );
    w.append("now.jsonl", &user("n1", "now", "written now"));
    until("the file written now", || w.texts("now").len() == 1);
    assert!(fault::held(), "the export went on by itself");
    fault::release();
    let exported = || w.count("SELECT count(*) AS n FROM session WHERE id LIKE 'chatgpt:%'");
    let delivered = exported();
    assert!(
        delivered < 45,
        "{delivered} of the export's 60 conversations were delivered before the file written now was readable"
    );
    until("the whole export", || exported() == 60);
    drop(run);
    fault::clear();
}

/// One worker is storing a long file never read, range by range, when a
/// file it has read before is appended to. The capture gives its worker
/// up between two ranges: the appended line is readable while much of the
/// long file is still to be stored.
#[test]
fn a_file_written_now_waits_for_one_range_of_a_long_capture() {
    fault::clear();
    let w = ClaudeHome::new();
    w.append("known.jsonl", &user("k1", "known", "read before"));
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
    }
    w.append("long.jsonl", &long_session("long", 200));
    let size = fs::metadata(w.file("long.jsonl")).unwrap().len();
    fault::arm("read.source_range", "long.jsonl", Action::Hold, 2, 1);
    let run = running(&w, 1);
    assert!(
        fault::wait_held_within(Duration::from_secs(60)),
        "the long file's third range was never read"
    );
    fault::arm("watch.event", "known.jsonl", Action::Record, 0, u32::MAX);
    w.append("known.jsonl", &user("k2", "known", "written now"));
    // The watcher has the appended file before the held range goes on.
    fault::wait_recorded("watch.event");
    fault::release();
    until("the line written now", || w.texts("known").len() == 2);
    let (_, stored) = parsed_of(&w, "long.jsonl");
    assert!(
        stored < size / 4 * 3,
        "{stored} of the long file's {size} bytes were stored before the line written now was readable"
    );
    until("the long file", || {
        let (parsed, stored) = parsed_of(&w, "long.jsonl");
        stored == size && parsed == stored
    });
    drop(run);
    fault::clear();
}

/// Catch-up parses what the archive committed without asking whether the
/// file's capture has ended: the ranges of a long file stored so far are
/// readable while the capture of its next range is held.
#[test]
fn bytes_stored_are_parsed_while_their_file_is_still_being_stored() {
    fault::clear();
    let w = ClaudeHome::new();
    w.append("long.jsonl", &long_session("long", 40));
    // The capture is held at its ninth range: eight are committed, and
    // the file's capture has not ended.
    fault::arm("read.source_range", "long.jsonl", Action::Hold, 8, 1);
    let run = running(&w, 2);
    assert!(
        fault::wait_held_within(Duration::from_secs(60)),
        "the long file's ninth range was never read"
    );
    let size = fs::metadata(w.file("long.jsonl")).unwrap().len();
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut readable = false;
    while !readable && Instant::now() < deadline {
        readable = !w.texts("long").is_empty();
        std::thread::sleep(Duration::from_millis(50));
    }
    let (_, stored) = parsed_of(&w, "long.jsonl");
    fault::release();
    assert!(
        stored < size,
        "the capture ended before its bytes were read"
    );
    assert!(
        readable,
        "nothing stored of the file was parsed while its capture was held"
    );
    until("the whole file", || w.texts("long").len() == 40);
    drop(run);
    fault::clear();
}

/// A parse that fails while its file is still being stored keeps the
/// parse of the records before the failure, with the failure as the
/// chain's state; the bytes stored after it are parsed from there.
#[test]
fn a_parse_that_fails_while_its_file_is_being_stored_keeps_what_it_parsed() {
    use polylogue_model::chain::ChainState;
    fault::clear();
    let w = ClaudeHome::new();
    let first = user("first", "failing", "valid prefix");
    let later = user("later", "failing", &"stored raw tail ".repeat(128));
    w.append("failing.jsonl", &(first.clone() + &later));
    let (part, size) = (first.len() as u64, (first.len() + later.len()) as u64);
    assert!(size > 3 * part);
    let state = || {
        let reads = w.reads();
        let reader = reads.reader().unwrap();
        let known = reader
            .known_watched_input_at(
                "test-machine",
                w.file("failing.jsonl").as_os_str().as_encoded_bytes(),
            )
            .unwrap()?;
        Some((
            reader.chain_state(&known.input_id, known.chain?).unwrap(),
            known.stored,
        ))
    };
    // Ranges and parts of one record's length. The capture is held before
    // its third range, and the parse of the second part panics: it reads
    // a chain two ranges long, of a file that is not stored yet.
    let mut config = w.config(part);
    config.workers = 2;
    fault::arm("read.source_range", "failing.jsonl", Action::Hold, 2, 1);
    // The first range may already have committed when the second arrives.
    // Fail the suffix whether the two parts belong to one task or two.
    fault::arm(
        "parse",
        &format!("byte {part} of {}", w.file("failing.jsonl").display()),
        Action::Panic,
        0,
        1,
    );
    let run = running_as(&w, config);
    assert!(
        fault::wait_held_within(Duration::from_secs(60)),
        "the file's third range was never read"
    );
    until("the parse that fails", || {
        matches!(state(), Some((ChainState::Failed { .. }, _)))
    });
    let (failed, stored) = state().unwrap();
    assert_eq!(stored, 2 * part, "the file is still being stored");
    assert_eq!(failed.seen_to(), stored);
    assert_eq!(failed.parsed_to(), part, "the valid prefix keeps its parse");
    assert!(
        matches!(&failed, ChainState::Failed { failure, .. } if failure.detail.contains("injected panic")),
        "{failed:?}"
    );
    assert_eq!(w.texts("failing"), ["valid prefix"]);
    fault::release();
    until("the rest of the file", || w.texts("failing").len() == 2);
    let (parsed, stored) = state().unwrap();
    assert_eq!(stored, size);
    assert!(
        matches!(parsed, ChainState::Parsed { parsed_to, .. } if parsed_to == size),
        "{parsed:?}"
    );
    drop(run);
    fault::clear();
}

/// Waits until `status` shows `path` as failing, removes the file, and
/// waits until nothing about it is failing: a failure ends when its cause
/// is gone, without a restart.
fn fails_until_gone(run: &Running, path: &std::path::Path) {
    let name = path.file_name().unwrap().to_string_lossy().into_owned();
    let names_it = |status: &polylogue_engine::LoopStatus| {
        status
            .last_report
            .errors
            .iter()
            .any(|error| error.to_string().contains(&name))
    };
    run.status
        .wait_for(Instant::now() + Duration::from_secs(60), names_it)
        .unwrap_or_else(|| panic!("{name} is not shown as failing"));
    fs::remove_file(path).unwrap();
    run.status
        .wait_for(Instant::now() + Duration::from_secs(30), |status| {
            !names_it(status)
        })
        .unwrap_or_else(|| panic!("{name} still fails once it is gone"));
}

/// The loop over a home with one file read, so a later failure is the
/// only one.
fn running_with_one_file(w: &ClaudeHome) -> Running {
    fault::clear();
    w.append("kept.jsonl", &user("k1", "kept", "kept"));
    let run = running(w, 2);
    until("the first file", || w.texts("kept").len() == 1);
    run
}

#[test]
fn a_watched_file_whose_read_fails_fails_no_more_once_it_is_gone() {
    let w = ClaudeHome::new();
    let run = running_with_one_file(&w);
    fault::arm(
        "read.source_range",
        "unreadable.jsonl",
        Action::Fail,
        0,
        u32::MAX,
    );
    w.append("unreadable.jsonl", &user("u1", "unreadable", "never read"));
    fails_until_gone(&run, &w.file("unreadable.jsonl"));
    drop(run);
    fault::clear();
}

/// A rollout that could never be opened has stored nothing, so the
/// archive knows no location for it.
#[test]
fn a_rollout_that_never_stored_fails_no_more_once_it_is_gone() {
    use std::os::unix::fs::PermissionsExt;
    let w = ClaudeHome::new();
    let dir = w.home.join(".codex/sessions/2026/11/21");
    fs::create_dir_all(&dir).unwrap();
    let run = running_with_one_file(&w);
    let path = dir.join("rollout-2026-11-21T10-00-00-unreadable.jsonl");
    let meta = serde_json::json!({"type":"session_meta","payload":{
        "id":"unreadable","timestamp":"2026-11-21T10:00:00Z","cwd":"/synthetic"}});
    // The watcher could open a newly written rollout before chmod.
    let staged = w.dir.path().join("unreadable");
    fs::write(&staged, format!("{meta}\n")).unwrap();
    fs::set_permissions(&staged, fs::Permissions::from_mode(0o000)).unwrap();
    assert!(
        fs::File::open(&staged).is_err(),
        "this test needs a user that cannot open a mode 000 file"
    );
    fs::rename(staged, &path).unwrap();
    fails_until_gone(&run, &path);
    drop(run);
}

/// A compressed rollout whose bytes do not decode.
#[test]
fn a_compressed_rollout_that_does_not_decode_fails_no_more_once_it_is_gone() {
    let w = ClaudeHome::new();
    let dir = w.home.join(".codex/archived_sessions");
    fs::create_dir_all(&dir).unwrap();
    let run = running_with_one_file(&w);
    let path = dir.join("rollout-2026-11-21T10-00-00-broken.jsonl.zst");
    fs::write(&path, b"not a zstd frame").unwrap();
    fails_until_gone(&run, &path);
    drop(run);
}

/// A tool database that is not a database.
#[test]
fn a_tool_database_that_cannot_be_read_fails_no_more_once_it_is_gone() {
    let w = ClaudeHome::new();
    let dir = w.home.join(".hermes");
    fs::create_dir_all(&dir).unwrap();
    let run = running_with_one_file(&w);
    let path = dir.join("state.db");
    fs::write(
        &path,
        b"not a database, and long enough to be read as one page",
    )
    .unwrap();
    fails_until_gone(&run, &path);
    drop(run);
}

/// Files never read are stored newest first, whatever tool wrote them
/// (docs/capture.md, Discovery): with one worker, the archive takes two
/// tools' files in the order of their modification times.
#[test]
fn files_never_read_are_stored_newest_first_whatever_tool_wrote_them() {
    use std::fs::{File, FileTimes};
    let w = ClaudeHome::new();
    let rollouts = w.home.join(".codex/sessions/2026/11/21");
    fs::create_dir_all(&rollouts).unwrap();
    let modified_at = |path: &std::path::Path, seconds: u64| {
        File::options()
            .write(true)
            .open(path)
            .unwrap()
            .set_times(
                FileTimes::new().set_modified(std::time::UNIX_EPOCH + Duration::from_secs(seconds)),
            )
            .unwrap();
    };
    // Each tool's files taken in turn would be stored 5, 3, 4, 1, 2.
    for seconds in [5, 4, 2] {
        let name = format!("claude-{seconds}");
        w.append(&format!("{name}.jsonl"), &user("u", &name, "a line"));
        modified_at(&w.file(&format!("{name}.jsonl")), seconds);
    }
    for seconds in [3, 1] {
        let path = rollouts.join(format!(
            "rollout-2026-11-21T10-00-0{seconds}-codex-{seconds}.jsonl"
        ));
        let meta = serde_json::json!({"type":"session_meta","payload":{
            "id":format!("codex-{seconds}"),"timestamp":"2026-11-21T10:00:00Z","cwd":"/synthetic"}});
        fs::write(&path, format!("{meta}\n")).unwrap();
        modified_at(&path, seconds);
    }
    let mut config = w.config(64 << 20);
    config.workers = 1;
    let (archive, _lock) = Archive::open_or_create(&w.root).unwrap();
    let mut engine = Engine::new(config, archive).unwrap();
    let stored = engine.run_until_idle().unwrap();
    assert!(stored.errors.is_empty(), "{stored:?}");
    let archive = rusqlite::Connection::open(w.root.join("archive/inputs.db")).unwrap();
    let order: Vec<i64> = archive
        .prepare(
            "SELECT r.file_mtime_ns / 1000000000 FROM input i
             JOIN revision r ON r.input = i.id AND r.kind = 'first'
             ORDER BY i.rowid",
        )
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(order, [5, 4, 3, 2, 1]);
}

/// Files stored in several ranges, written one after another while the
/// loop runs with two workers, each become readable: no capture or parse
/// that gave its worker up is left waiting.
#[test]
fn long_files_written_one_after_another_all_become_readable() {
    fault::clear();
    let w = ClaudeHome::new();
    let run = running(&w, 2);
    for n in 0..120 {
        let session = format!("written-{n}");
        w.append(&format!("{session}.jsonl"), &long_session(&session, 6));
        // Some are still being stored and parsed when the next is written.
        if n % 3 == 0 {
            until(&session, || w.texts(&session).len() == 6);
        }
    }
    for n in 0..120 {
        let session = format!("written-{n}");
        until(&session, || w.texts(&session).len() == 6);
    }
    drop(run);
}

/// The directories on the way to a source are created one after another
/// while the watcher is between finding the deepest one that exists and
/// watching it. A file put under them afterwards, in a directory made just
/// before it, is still stored at once, not at the next walk.
#[test]
fn a_source_directory_created_while_watches_are_made_is_still_watched() {
    fault::clear();
    let w = ClaudeHome::new();
    w.append("kept.jsonl", &user("k1", "kept", "kept"));
    let run = running(&w, 2);
    until("the first file", || w.texts("kept").len() == 1);
    let captures = w.config(256).state_dir().join("browser-capture");
    // The first directory on the way that does not exist yet.
    let first = captures
        .ancestors()
        .take_while(|dir| !dir.exists())
        .last()
        .expect("the capture directory does not exist yet")
        .to_path_buf();
    assert_ne!(first, captures, "{}", captures.display());
    // The watcher finds that directory and is held before it watches it.
    fault::arm("watch.roots", "", Action::Hold, 0, 1);
    fs::create_dir(&first).unwrap();
    assert!(
        fault::wait_held_within(Duration::from_secs(60)),
        "the new directory was never looked at"
    );
    fs::create_dir_all(&captures).unwrap();
    // Read while the loop is held, so the idle waited for is the one after
    // this look, however soon it comes.
    let idle = run.status.get().times_idle;
    fault::release();
    // The loop has looked at what changed and found no file.
    run.status
        .wait_for(Instant::now() + Duration::from_secs(60), |status| {
            status.times_idle > idle && !status.busy
        })
        .expect("the loop goes idle again");
    let stored = || w.count("SELECT count(DISTINCT input) AS n FROM inputs.revision");
    let before = stored();
    // The file appears whole, by a rename from outside the home: one input,
    // whether the loop finds it by its look at the new directory or by the
    // watch on it.
    let whole = w.dir.path().join("g1.json");
    fs::write(&whole, super::capture_file(&["one"])).unwrap();
    fs::create_dir_all(captures.join("grok")).unwrap();
    fs::rename(&whole, captures.join("grok/g1.json")).unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    while stored() == before && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(
        stored(),
        before + 1,
        "the file under the new directories was not stored"
    );
    drop(run);
    fault::clear();
}

/// A file smaller than a part whose last line is still being written has
/// nothing left to read after its one part, and does not give its worker
/// up before finding that out.
#[test]
fn a_parse_whose_next_step_ends_it_does_not_give_way() {
    fault::clear();
    let w = ClaudeHome::new();
    for n in 0..8 {
        let session = format!("partial-{n}");
        let whole = user(&format!("u{n}"), &session, "a whole line");
        let partial = user(&format!("v{n}"), &session, "a line still being written");
        w.append(
            &format!("{session}.jsonl"),
            &(whole + &partial[..partial.len() / 2]),
        );
    }
    fault::arm("pool.give_way", "", Action::Record, 0, u32::MAX);
    let mut config = w.config(64 << 20);
    config.workers = 1;
    let (archive, _lock) = Archive::open_or_create(&w.root).unwrap();
    let mut engine = Engine::new(config, archive).unwrap();
    let stored = engine.run_until_idle().unwrap();
    let gave_way = fault::recorded("pool.give_way").len();
    fault::clear();
    assert!(stored.errors.is_empty(), "{stored:?}");
    for n in 0..8 {
        assert_eq!(w.texts(&format!("partial-{n}")), ["a whole line"]);
    }
    assert_eq!(gave_way, 0, "a parse with nothing left to read gave way");
}

/// A file whose time is in the future counts as written when Polylogue
/// first read it, however long the engine has run: a file written after
/// that is parsed before it.
#[test]
fn a_file_written_after_one_with_a_time_in_the_future_was_read_goes_first() {
    fault::clear();
    let w = ClaudeHome::new();
    // The engines read the clock the files' times come from.
    let engine = |workers: usize| {
        let mut config = w.config(64 << 20);
        config.clock = polylogue_model::WallClock::new(jiff::Timestamp::now);
        config.workers = workers;
        let (archive, lock) = Archive::open_or_create(&w.root).unwrap();
        (Engine::new(config, archive).unwrap(), lock)
    };
    // Each is stored by an engine that cannot parse, so both wait.
    let store = || {
        fault::arm("parse", "", Action::Fail, 0, u32::MAX);
        let (mut engine, _lock) = engine(3);
        engine.run_until_idle().unwrap();
        fault::clear();
    };
    w.append(
        "zz-future.jsonl",
        &user("f1", "zz-future", "dated in the future"),
    );
    let future = std::time::SystemTime::now() + Duration::from_secs(70 * 365 * 86_400);
    fs::File::options()
        .write(true)
        .open(w.file("zz-future.jsonl"))
        .unwrap()
        .set_modified(future)
        .unwrap();
    store();
    std::thread::sleep(Duration::from_millis(50));
    w.append("now.jsonl", &user("n1", "now", "written now"));
    store();
    // A later engine, started well after both were read.
    std::thread::sleep(Duration::from_millis(50));
    fault::arm("parse", "", Action::Record, 0, u32::MAX);
    let (mut engine, _lock) = engine(1);
    let pass = engine.run_until_idle().unwrap();
    let parsed: Vec<String> = fault::recorded("parse")
        .into_iter()
        .map(|(subject, _)| subject)
        .collect();
    fault::clear();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    assert_eq!(w.texts("now").len(), 1);
    assert_eq!(w.texts("zz-future").len(), 1);
    assert!(
        parsed.len() == 2 && parsed[0].ends_with("now.jsonl"),
        "the file with a time in the future was parsed first: {parsed:?}"
    );
}

/// The loop asked to stop by a message, with no cancellation: the chains
/// that waited for the worker are not begun after the running one ended.
#[test]
fn a_loop_told_to_stop_begins_nothing_more() {
    fault::clear();
    let w = ClaudeHome::new();
    for n in 0..6 {
        w.append(
            &format!("waiting-{n}.jsonl"),
            &user(&format!("w{n}"), &format!("waiting-{n}"), "waits"),
        );
    }
    fault::arm("parse", "", Action::Fail, 0, u32::MAX);
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        assert_eq!(engine.run_until_idle().unwrap().inputs_changed, 6);
    }
    fault::clear();
    fault::arm("parse", "", Action::Hold, 0, 1);
    fault::arm("parse", "", Action::Record, 0, u32::MAX);
    let mut run = running(&w, 1);
    assert!(fault::wait_held_within(Duration::from_secs(60)));
    run.tx.send(LoopMsg::Stop).unwrap();
    // The loop has taken the message and waits for the running parse.
    until("the loop to take the stop message", || run.tx.is_empty());
    fault::release();
    run.looping.take().unwrap().join().unwrap();
    let begun = fault::recorded("parse");
    drop(run);
    fault::clear();
    assert!(
        begun.len() <= 1,
        "parses were begun after the loop was told to stop: {begun:?}"
    );
}

/// The installed index covers the committed prefix before the worker
/// resumes. Later ranges must feed that generation through the live tail.
#[test]
fn a_new_index_serves_between_ranges_of_an_active_capture() {
    fault::clear();
    let w = ClaudeHome::new();
    w.append("kept.jsonl", &user("k1", "kept", "kept"));
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
    }
    w.append("long.jsonl", &long_session("long", 40));
    fault::arm("read.source_range", "long.jsonl", Action::Hold, 2, 1);
    let chunk = long_session("long", 1).len() as u64;
    let mut config = w.config(chunk);
    config.workers = 2;
    let (archive, lock) = Archive::open_or_create(&w.root).unwrap();
    let stop = archive.stop().clone();
    let mut engine = Engine::new(config, archive).unwrap();
    let (tx, rx) = crossbeam_channel::unbounded();
    let status = Arc::new(SharedLoopStatus::default());
    let looping = {
        let (tx, status) = (tx.clone(), Arc::clone(&status));
        std::thread::spawn(move || {
            let ended = engine.run(tx, rx, &status, Lifetime::UntilStopped, || {});
            drop(lock);
            ended
        })
    };
    assert!(
        fault::wait_held_within(Duration::from_secs(60)),
        "the long file's third range was never read"
    );
    let before = w.read(|reader| reader.read_position()).index_instance;
    let prefix = 2 * chunk;
    let (reply, answer) = std::sync::mpsc::sync_channel(1);
    tx.send(LoopMsg::NewIndex {
        parent: None,
        reply,
    })
    .unwrap();
    let result = answer.recv_timeout(Duration::from_secs(60));
    let selected = w.read(|reader| reader.read_position()).index_instance;
    let covered = parsed_of(&w, "long.jsonl");
    let visible = w.texts("long");
    fault::release();
    result
        .expect("selection waited for an uncommitted range")
        .unwrap();
    assert_ne!(selected, before);
    assert_eq!(covered, (prefix, prefix));
    assert_eq!(visible, ["line 0 ".repeat(24), "line 1 ".repeat(24)]);
    until("the whole file", || w.texts("long").len() == 40);
    stop.cancel();
    let summary = looping.join().unwrap().unwrap();
    fault::clear();
    assert!(
        summary.work.errors.is_empty(),
        "the capture failed on the way: {:?}",
        summary.work.errors
    );
}
