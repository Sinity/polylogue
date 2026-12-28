use super::*;
use polylogue_store::read::FileState;
use polylogue_testkit::{ClaudeHome, claude_user};
use std::collections::BTreeSet;
use std::io::Read;
use std::sync::Arc;

const POINTS: &[(&str, bool)] = &[
    ("write.archive_commit", false),
    ("capture.after_commit", true),
    ("write.index_commit", true),
];

#[test]
#[ignore = "child process of a_failed_write_step_loses_nothing"]
fn failed_write_child() {
    let base = std::path::PathBuf::from(std::env::var_os("POLYLOGUE_WRITE_BASE").unwrap());
    let point = std::env::var("POLYLOGUE_WRITE_POINT").unwrap();
    let mut w = ClaudeHome::new();
    w.home = base.join("home");
    w.root = base.join("archive");
    let (mut engine, _lock) = w.engine(64 << 20);
    if std::env::var("POLYLOGUE_WRITE_ACTION").unwrap() == "stop" {
        fault::arm(&point, "", Action::StopProcess, 0, 1);
        engine.run_until_idle().unwrap();
        panic!("the configured crash point was not reached: {point}");
    }
    // Every attempt fails, including the writer's attempts to split a group.
    fault::arm(&point, "", Action::Fail, 0, u32::MAX);
    let failed = engine.run_until_idle().unwrap();
    assert_eq!(
        fault::recorded(&point)
            .into_iter()
            .map(|(subject, _)| subject)
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([String::new()]),
        "{point}: the armed fault did not fire"
    );
    // The file's capture and the stored chain's catch-up parse in the same
    // pass may each meet the failing write.
    assert_eq!(
        failed
            .errors
            .iter()
            .map(|error| (error.cause, error.code))
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([(polylogue_model::Cause::Transient, polylogue_model::Code::Io)]),
        "{point}: a failed write must be reported: {:?}",
        failed.errors
    );
    // Exit without dropping the engine: no shutdown work may change the archive.
    std::process::exit(86);
}

#[allow(unsafe_code)]
pub(super) fn interrupt_write(w: &ClaudeHome, point: &str, fail: bool) {
    let mut child = polylogue_sandbox::die_with_parent(
        std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "faults::write_failures::failed_write_child",
                "--ignored",
                "--nocapture",
            ])
            .env("POLYLOGUE_WRITE_BASE", w.dir.path())
            .env("POLYLOGUE_WRITE_POINT", point)
            .env("POLYLOGUE_WRITE_ACTION", if fail { "fail" } else { "stop" }),
    )
    .spawn()
    .unwrap();
    if fail {
        assert_eq!(
            child.wait().unwrap().code(),
            Some(86),
            "{point}: failed-write child"
        );
        return;
    }
    let mut status = 0;
    // The child stops the whole process at the write boundary; no destructor runs.
    assert_eq!(
        unsafe { libc::waitpid(child.id() as libc::pid_t, &mut status, libc::WUNTRACED) },
        child.id() as libc::pid_t
    );
    assert_eq!(
        (libc::WIFSTOPPED(status), libc::WSTOPSIG(status)),
        (true, libc::SIGSTOP),
        "child exited before {point}: {status}"
    );
    child.kill().unwrap();
    use std::os::unix::process::ExitStatusExt;
    assert_eq!(child.wait().unwrap().signal(), Some(libc::SIGKILL));
}

fn stored_inputs(w: &ClaudeHome) -> Vec<(String, Vec<u8>)> {
    let pool = w.reads();
    let reader = pool.reader().unwrap();
    let blobs = Arc::new(polylogue_store::paths::HomePaths::of(&w.root).blobs());
    let mut inputs = reader
        .known_watched_inputs("test-machine")
        .unwrap()
        .into_iter()
        .map(|input| {
            let chain = reader
                .stored_chain(&input.input_id, input.chain.unwrap(), input.stored)
                .unwrap();
            let mut bytes = Vec::new();
            chain.reader(blobs.clone()).read_to_end(&mut bytes).unwrap();
            let name = std::path::Path::new(&input.path)
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .to_owned();
            (name, bytes)
        })
        .collect::<Vec<_>>();
    inputs.sort();
    inputs
}

#[test]
fn a_failed_write_step_loses_nothing() {
    check_reopened_archive(true);
}

#[test]
fn a_crash_at_a_write_boundary_loses_only_uncommitted_inputs() {
    check_reopened_archive(false);
}

fn check_reopened_archive(fail: bool) {
    for &(point, committed) in POINTS {
        let w = ClaudeHome::in_directory(
            tempfile::tempdir_in(polylogue_sandbox::disk_scratch()).unwrap(),
        );
        let first = claude_user("one", "first", "first committed body");
        let second = claude_user("two", "second", "second committed body");
        let pending = claude_user("three", "pending", "pending body");
        w.append("first.jsonl", &first);
        {
            let (mut engine, _lock) = w.engine(64 << 20);
            assert_eq!(engine.run_until_idle().unwrap().errors, []);
            w.append("second.jsonl", &second);
            assert_eq!(engine.run_until_idle().unwrap().errors, []);
        }
        w.append("pending.jsonl", &pending);
        let all_inputs = vec![
            ("first.jsonl".to_owned(), first.into_bytes()),
            ("pending.jsonl".to_owned(), pending.into_bytes()),
            ("second.jsonl".to_owned(), second.into_bytes()),
        ];
        let at_reopen = all_inputs
            .iter()
            .filter(|(name, _)| committed || name != "pending.jsonl")
            .cloned()
            .collect::<Vec<_>>();
        let mut uninterrupted = ClaudeHome::new();
        uninterrupted.home = w.home.clone();
        {
            let (mut engine, _lock) = uninterrupted.engine(64 << 20);
            assert_eq!(engine.run_until_idle().unwrap().errors, []);
        }
        let sessions = [
            "claude-code:first",
            "claude-code:second",
            "claude-code:pending",
        ];
        let expected = sessions.map(|id| uninterrupted.export(id));
        interrupt_write(&w, point, fail);
        let (mut engine, _lock) = w.engine(64 << 20);
        // Opening starts no update. Read the archive before the source is read again.
        assert_eq!(stored_inputs(&w), at_reopen, "{point}: archive at reopen");
        assert_eq!(engine.run_until_idle().unwrap().errors, []);
        assert_eq!(
            stored_inputs(&w),
            all_inputs,
            "{point}: archive after update"
        );
        assert_eq!(w.texts("first"), ["first committed body"]);
        assert_eq!(w.texts("second"), ["second committed body"]);
        assert_eq!(w.texts("pending"), ["pending body"]);
        assert_eq!(
            sessions.map(|id| w.export(id)),
            expected,
            "{point}: uninterrupted view"
        );
    }
}

/// On reopen after an interrupted index write, status still reflects the
/// published rows. The newly stored input is visible as work left to parse.
#[test]
fn status_is_correct_after_a_writer_killed_mid_transaction() {
    let w =
        ClaudeHome::in_directory(tempfile::tempdir_in(polylogue_sandbox::disk_scratch()).unwrap());
    w.append("first.jsonl", &claude_user("one", "first", "first body"));
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        assert_eq!(engine.run_until_idle().unwrap().errors, []);
    }

    let status = || w.read(|reader| reader.status());
    let files = |state| {
        w.read(|reader| reader.file_counts(&polylogue_engine::parser_contracts()))
            .total(state)
    };
    let figures = |status: &polylogue_store::read::Status| {
        (
            status.sessions,
            status.sessions_physical,
            status.totals.unwrap().messages,
            status.documents,
            status.totals.unwrap().tool_calls,
        )
    };
    let before = status();
    assert_eq!(figures(&before), (1, 1, 1, 0, 0));

    w.append("second.jsonl", &claude_user("two", "second", "second body"));
    interrupt_write(&w, "write.index_commit", false);

    let (mut engine, _lock) = w.engine(64 << 20);
    let reopened = status();
    assert_eq!(figures(&reopened), figures(&before));
    assert_eq!((files(FileState::Read), files(FileState::NotRead)), (1, 1));

    assert_eq!(engine.run_until_idle().unwrap().errors, []);
    let after = status();
    assert_eq!(figures(&after), (2, 2, 2, 0, 0));
    assert_eq!((files(FileState::Read), files(FileState::NotRead)), (2, 0));
    assert_eq!(w.texts("second"), ["second body"]);
}

/// The scenario every declared point is tried on: a watched file and an
/// imported ChatGPT export of several conversations, read in small batches.
fn kill_scenario(w: &ClaudeHome) -> std::path::PathBuf {
    w.append(
        "watched.jsonl",
        &claude_user("one", "watched", "watched body"),
    );
    // Tool output, which the full-text files hold; the prose index has the rest.
    let result = serde_json::json!({
        "type": "user", "uuid": "two", "parentUuid": "one", "sessionId": "watched",
        "timestamp": "2026-03-01T10:00:01Z",
        "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call", "content": "watched output"}
        ]}
    });
    w.append("watched.jsonl", &format!("{result}\n"));
    let export = w.dir.path().join("conversations.json");
    let conversations: Vec<_> = (0..6)
        .map(|n| {
            serde_json::json!({
                "id": format!("c{n}"), "conversation_id": format!("c{n}"), "title": "T",
                "create_time": 1_700_000_000.0 + f64::from(n), "current_node": "n1",
                "mapping": {"n1": {"id": "n1", "parent": null, "children": [], "message": {
                    "id": format!("c{n}-m1"), "author": {"role": "user"},
                    "create_time": 1_700_000_000.0 + f64::from(n),
                    "content": {"content_type": "text", "parts": [format!("conversation {n}")]},
                    "status": "finished_successfully", "recipient": "all", "metadata": {}
                }}}
            })
        })
        .collect();
    fs::write(&export, serde_json::to_vec(&conversations).unwrap()).unwrap();
    export
}

/// Runs the scenario: a pass, then the import and what it left to read, as
/// an import answers after a while whether or not it was read.
fn run_kill_scenario(engine: &mut polylogue_engine::Engine, export: &std::path::Path) {
    engine.run_until_idle().unwrap();
    import_and_settle(engine, export);
}

fn import_and_settle(engine: &mut polylogue_engine::Engine, export: &std::path::Path) {
    engine.import(&[export.to_path_buf()]).unwrap();
    engine.run_until_idle().unwrap();
}

/// What a reader sees of the scenario's sessions.
fn kill_scenario_view(w: &ClaudeHome) -> Vec<Vec<polylogue_model::bundle::Record>> {
    w.read(|reader| {
        std::iter::once("claude-code:watched".to_owned())
            .chain((0..6).map(|n| format!("chatgpt:c{n}")))
            .map(|id| {
                polylogue_testkit::session_bundle(
                    reader,
                    &polylogue_model::SessionId::parse(&id).unwrap(),
                )
            })
            .collect()
    })
}

/// What the archive holds after the scenario, apart from times and the
/// identities derived from where the home is: each archive file's commit
/// number, every revision's number, chain and length, every stored blob's
/// bytes, and the index's counts.
#[derive(Debug, PartialEq)]
struct ScenarioRecord {
    commit_numbers: Vec<(&'static str, Option<String>)>,
    revisions: Vec<(i64, i64, i64)>,
    blobs: Vec<Vec<u8>>,
    counts: (u64, u64, u64, u64),
    files: polylogue_store::read::FileCounts,
}

fn scenario_record(w: &ClaudeHome) -> ScenarioRecord {
    let paths = polylogue_store::paths::HomePaths::of(&w.root);
    let commit_numbers = [
        ("inputs", paths.inputs_db()),
        ("authored", paths.authored_db()),
        ("queries", paths.queries_db()),
        ("vectors", paths.vectors_db()),
    ]
    .into_iter()
    .map(|(name, path)| {
        let number = path.exists().then(|| {
            rusqlite::Connection::open_with_flags(&path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
                .unwrap()
                .query_row(
                    "SELECT value FROM meta WHERE key = 'commit_number'",
                    [],
                    |row| row.get::<_, String>(0),
                )
                .unwrap()
        });
        (name, number)
    })
    .collect();
    let inputs = rusqlite::Connection::open_with_flags(
        paths.inputs_db(),
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
    )
    .unwrap();
    // Numbers end with digits of each archive's own ID, so revisions and
    // chains are compared by their place in their input.
    let revisions = inputs
        .prepare(
            "SELECT (SELECT count(*) FROM revision w WHERE w.input = v.input AND w.number <= v.number),
                 (SELECT count(*) FROM chain c WHERE c.input = v.input AND c.number <= v.chain),
                 v.length
             FROM revision v ORDER BY v.length, 1, 2",
        )
        .unwrap()
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
        .unwrap()
        .collect::<rusqlite::Result<Vec<_>>>()
        .unwrap();
    let store = paths.blobs();
    // The blob catalog reads name the attached `inputs` schema.
    let catalog = rusqlite::Connection::open_in_memory().unwrap();
    catalog
        .execute(
            "ATTACH DATABASE ?1 AS inputs",
            [paths.inputs_db().to_str().unwrap()],
        )
        .unwrap();
    let blobs = inputs
        .prepare("SELECT hash FROM blob ORDER BY hash")
        .unwrap()
        .query_map([], |row| row.get::<_, Vec<u8>>(0))
        .unwrap()
        .map(|hash| {
            let hash = polylogue_model::BlobHash(hash.unwrap().try_into().unwrap());
            polylogue_store::blobs::read(&catalog, &store, &hash).unwrap()
        })
        .collect();
    let (status, files) = w.read(|reader| {
        Ok((
            reader.status()?,
            reader.file_counts(&polylogue_engine::parser_contracts())?,
        ))
    });
    ScenarioRecord {
        commit_numbers,
        revisions,
        blobs,
        counts: (
            status.sessions,
            status.totals.unwrap().messages,
            status.documents,
            status.totals.unwrap().tool_calls,
        ),
        files,
    }
}

#[test]
#[ignore = "child process of the restart tests"]
fn killed_child() {
    let base = std::path::PathBuf::from(std::env::var_os("POLYLOGUE_KILL_BASE").unwrap());
    let point = std::env::var("POLYLOGUE_KILL_POINT").unwrap();
    let mut w = ClaudeHome::new();
    w.home = base.join("home");
    w.root = base.join("archive");
    let export = base.join("conversations.json");
    // Stop with every imported message committed but no import summary
    // published. The watched file has its own, earlier summary.
    let before_summary = point == "summary.before_apply";
    let (mut engine, _lock) = w.engine(if before_summary { 1 << 20 } else { 512 });
    if before_summary {
        engine.run_until_idle().unwrap();
        fault::arm(&point, "", Action::StopProcess, 0, 1);
        import_and_settle(&mut engine, &export);
    } else {
        fault::arm(&point, "", Action::StopProcess, 0, 1);
        run_kill_scenario(&mut engine, &export);
    }
    // The scenario does not reach this point.
    std::process::exit(87);
}

// Partition every declared point, including new ones, so nextest can
// schedule the durable restart scenarios independently.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Area {
    Capture,
    Write,
    Commit,
    Search,
    Read,
    Other,
}

fn area(point: &str) -> Option<Area> {
    Some(match point.split_once('.').unwrap_or((point, "")) {
        // This wait races with shard publication. search_publication.rs
        // drives the contention deterministically.
        ("search", "waiting_for_snapshot") => return None,
        ("search", _) => Area::Search,
        ("capture" | "segment" | "summary", _) => Area::Capture,
        ("write", name)
            if name.ends_with("commit") || name.ends_with("sync") || name.ends_with("answered") =>
        {
            Area::Commit
        }
        ("write" | "index", _) => Area::Write,
        ("bytes" | "catch_up" | "parse" | "parser" | "read", _) => Area::Read,
        _ => Area::Other,
    })
}

#[test]
fn restart_after_kill_at_capture_points() {
    check_restarts(
        Area::Capture,
        &[
            "capture.after_commit",
            "capture.between_put_and_commit",
            "capture.writer_taken",
            "segment.after_append",
            "segment.after_sync",
            "summary.before_apply",
            "summary.computed",
            "summary.requested_computed",
        ],
    );
}

#[test]
fn restart_after_kill_at_write_points() {
    check_restarts(
        Area::Write,
        &[
            "write.catch_up_rows",
            "write.coverage",
            "write.enqueued",
            "write.input",
            "write.unit_rows",
        ],
    );
}

#[test]
fn restart_after_kill_at_commit_points() {
    check_restarts(
        Area::Commit,
        &[
            "write.archive_commit",
            "write.archive_sync",
            "write.batch_answered",
            "write.batch_commit",
            "write.index_commit",
        ],
    );
}

#[test]
fn restart_after_kill_at_search_points() {
    check_restarts(
        Area::Search,
        &[
            "search.before_apply",
            "search.before_pin",
            "search.before_queue",
            "search.read_queue",
            "search.sync",
            "search.wait_settle",
        ],
    );
}

#[test]
fn restart_after_kill_at_read_points() {
    check_restarts(
        Area::Read,
        &[
            "bytes.rows",
            "catch_up.list",
            "parse",
            "parser.checkpoint",
            "read.source_range",
            "read.watched_inputs",
        ],
    );
}

#[test]
fn restart_after_kill_at_other_points() {
    check_restarts(
        Area::Other,
        &[
            "export.delivery",
            "import.rows",
            "repo_lookup.refresh",
            "source.walk",
            "watch.event",
            "watch.roots",
        ],
    );
}

/// A process killed at any declared point the loop reaches leaves an
/// archive and index the next start continues from: running the scenario
/// again gives what an uninterrupted run gives.
#[allow(unsafe_code)]
fn check_restarts(group: Area, expected: &[&str]) {
    let clean = ClaudeHome::new();
    let export = kill_scenario(&clean);
    // The uninterrupted run records which points the scenario reaches. A
    // child stopped at any other point would only repeat that run.
    let included: Vec<&str> = fault::DECLARED_POINTS
        .iter()
        .copied()
        .filter(|point| area(point) == Some(group))
        .collect();
    for &point in &included {
        fault::arm(point, "", Action::Record, 0, 1);
    }
    {
        let (mut engine, _lock) = clean.engine(512);
        run_kill_scenario(&mut engine, &export);
    }
    let reachable: Vec<&str> = included
        .into_iter()
        .filter(|point| !fault::recorded(point).is_empty())
        .collect();
    fault::clear();
    let view = kill_scenario_view(&clean);
    assert!(view.iter().all(|records| !records.is_empty()));
    let polylogue_model::bundle::Record::Session(row) = &view[3][0] else {
        panic!("missing session");
    };
    assert_eq!(row.session.title.as_ref().unwrap().text, "T");
    assert_eq!(
        row.session.started,
        polylogue_model::Timestamp::from_unix_seconds(1_700_000_002)
    );
    let record = scenario_record(&clean);
    let mut reached = Vec::new();
    for point in reachable {
        let w = ClaudeHome::in_directory(
            tempfile::tempdir_in(polylogue_sandbox::disk_scratch()).unwrap(),
        );
        let export = kill_scenario(&w);
        let mut child = polylogue_sandbox::die_with_parent(
            std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "faults::write_failures::killed_child",
                    "--ignored",
                    "--nocapture",
                ])
                .env("POLYLOGUE_KILL_BASE", w.dir.path())
                .env("POLYLOGUE_KILL_POINT", point)
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null()),
        )
        .spawn()
        .unwrap();
        let mut status = 0;
        assert_eq!(
            unsafe { libc::waitpid(child.id() as libc::pid_t, &mut status, libc::WUNTRACED) },
            child.id() as libc::pid_t
        );
        if libc::WIFEXITED(status) {
            assert_eq!(libc::WEXITSTATUS(status), 87, "{point}: child failed");
            continue;
        }
        assert!(libc::WIFSTOPPED(status), "{point}: {status}");
        child.kill().unwrap();
        assert!(!child.wait().expect("reap killed child").success());
        reached.push(point);
        if point == "summary.before_apply" {
            let records = w.export("chatgpt:c2");
            let polylogue_model::bundle::Record::Session(row) = &records[0] else {
                panic!("missing session");
            };
            assert_eq!(row.session.title, None);
            assert_eq!(row.session.started, None);
            assert!(matches!(
                records[1],
                polylogue_model::bundle::Record::Message(_)
            ));
            assert_eq!(w.count("SELECT count(*) AS n FROM summary_pending"), 6);
            // Recovery must use only stored bytes, even without another import.
            fs::remove_file(&export).unwrap();
        }
        let (mut engine, _lock) = w.engine(512);
        if point == "summary.before_apply" {
            assert_eq!(engine.run_until_idle().unwrap().errors, []);
        } else {
            run_kill_scenario(&mut engine, &export);
        }
        assert_eq!(kill_scenario_view(&w), view, "{point}: after restart");
        assert_eq!(
            scenario_record(&w),
            record,
            "{point}: archive after restart"
        );
    }
    // Every point the scenario is known to reach is killed at: a point that
    // stops being reached, or a new one, changes what this test covers.
    reached.sort_unstable();
    assert_eq!(reached, expected, "the points a kill stops the scenario at");
}

/// Two requests reach the writer before the loop can start either walk.
/// The old rows remain readable, but neither origin can count as current.
#[test]
fn overlapping_rereads_survive_reopen_in_either_order() {
    use polylogue_engine::{Lifetime, LoopMsg, SharedLoopStatus};
    use polylogue_store::writer::Again;

    for origins in [["chatgpt", "claude-code"], ["claude-code", "chatgpt"]] {
        let w = ClaudeHome::new();
        let export = kill_scenario(&w);
        let (mut engine, mut lock) = w.engine(512);
        run_kill_scenario(&mut engine, &export);
        fs::remove_file(export).unwrap();
        let view = kill_scenario_view(&w);
        let record = scenario_record(&w);
        let waiting = || {
            w.read(|reader| reader.file_counts(&polylogue_engine::parser_contracts()))
                .counts
                .into_iter()
                .filter(|file| file.state == FileState::ReadAgain)
                .map(|file| (file.origin, file.count))
                .collect::<BTreeSet<_>>()
        };
        let expected = BTreeSet::from([("chatgpt".into(), 1), ("claude-code".into(), 1)]);
        for reopen in [false, true] {
            let (tx, rx) = crossbeam_channel::unbounded();
            for origin in origins {
                assert_eq!(
                    engine.writer().again(Again::Origin(origin.into())).unwrap(),
                    1
                );
                tx.send(LoopMsg::WalkAgain).unwrap();
            }
            assert_eq!(waiting(), expected);
            assert_eq!(kill_scenario_view(&w), view);
            // A restart loses both notifications. The ordinary opening walk
            // must find the same work as the two requests on the live loop.
            fault::arm("reparse.commit", "", Action::Record, 0, u32::MAX);
            let pass = if reopen {
                drop(engine);
                drop(lock);
                (engine, lock) = w.engine(512);
                assert_eq!(waiting(), expected);
                engine.run_until_idle().unwrap()
            } else {
                let status = Arc::new(SharedLoopStatus::default());
                engine
                    .run(tx, rx, &status, Lifetime::UntilIdle, || {})
                    .unwrap()
                    .work
            };
            assert_eq!(pass.errors, []);
            assert_eq!(pass.bytes_stored, 0);
            let replaced: BTreeSet<_> = fault::recorded("reparse.commit")
                .into_iter()
                .map(|(input, _)| input)
                .collect();
            fault::clear();
            assert_eq!(replaced.len(), 2);
            for origin in origins {
                assert_eq!(
                    engine
                        .writer()
                        .again(Again::OriginWaiting(origin.into()))
                        .unwrap(),
                    0
                );
            }
            assert_eq!(kill_scenario_view(&w), view);
            assert_eq!(scenario_record(&w), record);
        }
    }
}
