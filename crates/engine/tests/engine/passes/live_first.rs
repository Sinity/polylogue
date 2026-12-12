//! Live inputs during a long first build: a hook event or capture that
//! arrives while the backlog is being stored goes ahead of it.

use super::*;

/// Hold the only worker at the 21st backlog parse until the watcher has
/// seen the hook file. Its capture goes ahead of the waiting backlog, and
/// its session must appear within the allowance for queued work and one
/// commit group.
#[test]
fn a_spool_file_arriving_mid_pass_is_stored_before_the_backlog_ends() {
    use polylogue_store::fault::{self, Action};
    use std::io::Write;
    use std::time::{Duration, UNIX_EPOCH};

    let w = ClaudeHome::new();
    const BACKLOG: i64 = 200;
    const HELD_AT: u32 = 20;
    const POOL: u32 = 16;
    const GROUP: u32 = 100;

    // Activity is capped at the time of observation. With ClaudeHome's
    // fixed clock, host mtimes can all tie and leave parse order up to
    // the input IDs, which depend on the random temporary directory.
    let write_at = |path: &Path, text: &str, seconds| {
        let mut file = fs::File::create(path).unwrap();
        file.write_all(text.as_bytes()).unwrap();
        file.set_modified(UNIX_EPOCH + Duration::from_secs(seconds))
            .unwrap();
    };
    let mut lines = String::new();
    for i in 0..10 {
        lines.push_str(&user(
            &format!("u{i}"),
            "SESSION",
            &"backlog text ".repeat(40),
        ));
        lines.push_str(&assistant(
            &format!("a{i}"),
            "SESSION",
            &"answer text ".repeat(40),
        ));
    }
    for n in 0..BACKLOG {
        write_at(
            &w.file(&format!("b{n}.jsonl")),
            &lines.replace("SESSION", &format!("b{n}")),
            1,
        );
    }
    let mut config = w.config(64 << 20);
    config.workers = 1;
    let spool = config.spool_dir(polylogue_sources::hook_spool::ORIGIN);
    fs::create_dir_all(&spool).unwrap();
    // Backlog files end in `.jsonl`; the hook spool file does not.
    let (archive, lock) = Archive::open_or_create(&w.root).unwrap();
    fault::arm("parse", ".jsonl", Action::Hold, HELD_AT, 1);
    let mut engine = Engine::new(config, archive).unwrap();
    let pass = std::thread::spawn(move || {
        let pass = engine.run_until_idle();
        drop(lock);
        pass
    });
    let sessions = |w: &ClaudeHome| {
        w.count("SELECT count(*) AS n FROM session WHERE id LIKE 'claude-code:b%'")
    };
    fault::wait_held();
    assert!(sessions(&w) <= i64::from(HELD_AT));
    // Publish the complete file with its final mtime in one watch event.
    let hook = "4242.ndjson";
    let staged = w.dir.path().join(hook);
    write_at(
        &staged,
        r#"{"at_ns":"1790856000000000000","event":"UserPromptSubmit","harness_pid":4242,"provider":"claude-code","session_id":"live1","payload":{"session_id":"live1","cwd":"/x"}}
"#,
        2,
    );
    fault::arm("capture.writer_taken", "", Action::Record, 0, POOL + 1);
    fault::arm("watch.event", hook, Action::Record, 0, 1);
    fs::rename(staged, spool.join(hook)).unwrap();
    fault::wait_recorded("watch.event");
    fault::release();
    let done = pass.join().unwrap().unwrap();
    let captures = fault::recorded("capture.writer_taken");
    fault::clear();
    assert!(done.errors.is_empty(), "{:?}", done.errors);
    assert!(
        captures.iter().any(|(path, _)| path.ends_with(hook)),
        "more than {POOL} files went to the capture writer ahead of the hook after release"
    );
    // How many backlog sessions were stored before the hook event's, read
    // from the order rows were inserted in (the session key is never
    // reused and one writer inserts), not from when this thread looked.
    let ahead = w.count(
        "SELECT count(*) AS n FROM session WHERE id LIKE 'claude-code:b%' \
         AND pk < (SELECT pk FROM session WHERE id = 'claude-code:live1')",
    );
    assert_eq!(
        w.count("SELECT count(*) AS n FROM session WHERE id = 'claude-code:live1'"),
        1,
        "the hook event was stored"
    );
    assert!(
        ahead <= i64::from(HELD_AT + POOL + GROUP),
        "the hook event waited behind {ahead} of {BACKLOG} backlog sessions"
    );
    assert_eq!(sessions(&w), BACKLOG);
}
