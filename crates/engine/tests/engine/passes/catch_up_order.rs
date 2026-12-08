//! Catch-up parses stored chains newest first by each input's activity
//! time, across origins, whichever origin an input belongs to.

use super::*;
use polylogue_store::fault::{self, Action};

/// Sets a file's modification time, its activity time in catch-up order.
fn set_mtime(path: &Path, seconds: u64) {
    fs::OpenOptions::new()
        .write(true)
        .open(path)
        .unwrap()
        .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(seconds))
        .unwrap();
}

/// A Codex rollout of one user message under the home's sessions folder.
fn rollout(w: &ClaudeHome, id: &str, text: &str) -> std::path::PathBuf {
    let dir = w.home.join(".codex/sessions/2026/11/21");
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("rollout-2026-11-21T10-00-00-{id}.jsonl"));
    let meta = serde_json::json!({"type":"session_meta","payload":{"id":id,"timestamp":"2026-11-21T10:00:00Z","cwd":"/synthetic"}});
    let message = serde_json::json!({"type":"event_msg","timestamp":"2026-11-21T10:00:01Z","payload":{"type":"user_message","message":text}});
    fs::write(&path, format!("{meta}\n{message}\n")).unwrap();
    path
}

fn sessions(w: &ClaudeHome) -> std::collections::BTreeSet<String> {
    w.read(|reader| reader.query("SELECT id FROM session", &[]))
        .iter()
        .map(|row| row["id"].as_str().unwrap().to_owned())
        .collect()
}

/// The index is emptied and rebuilt by catch-up with one worker, held
/// before its fourth parse: every session readable by then is among the
/// three newest inputs, Claude Code and Codex alike. Released, catch-up
/// reads them all.
#[test]
fn catch_up_reads_the_newest_inputs_first_across_origins() {
    let w = ClaudeHome::new();
    // (activity time, session as the index names it), interleaved by origin.
    let mut inputs = Vec::new();
    for (n, time) in [(0u64, 1_000u64), (1, 4_000), (2, 7_000), (3, 9_000)] {
        let session = format!("c{n}");
        w.append(
            &format!("{session}.jsonl"),
            &(user(&format!("u{n}"), &session, "claude text")
                + &assistant(&format!("a{n}"), &session, "reply")),
        );
        set_mtime(&w.file(&format!("{session}.jsonl")), time);
        inputs.push((time, format!("claude-code:{session}")));
    }
    for (n, time) in [(0u64, 2_000u64), (1, 8_000), (2, 10_000)] {
        let id = format!("x{n}");
        let path = rollout(&w, &id, "codex text");
        set_mtime(&path, time);
        inputs.push((time, format!("codex:{id}")));
    }
    {
        let (mut engine, _lock) = w.engine(64 << 20);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    }
    let all = sessions(&w);
    assert_eq!(all.len(), inputs.len(), "{all:?}");
    delete_index(&w.root);

    inputs.sort_by_key(|(time, _)| std::cmp::Reverse(*time));
    let newest: std::collections::BTreeSet<_> =
        inputs.iter().take(3).map(|(_, id)| id.clone()).collect();
    let mut config = w.config(64 << 20);
    config.workers = 1;
    config.captures = false;
    let (archive, lock) = Archive::open_or_create(&w.root).unwrap();
    fault::clear();
    fault::arm("parse", "", Action::Hold, 3, 1);
    let mut engine = Engine::new(config, archive).unwrap();
    let pass = std::thread::spawn(move || {
        let pass = engine.run_until_idle();
        drop(lock);
        pass
    });
    assert!(
        fault::wait_held_within(std::time::Duration::from_secs(60)),
        "catch-up never reached its fourth parse"
    );
    let early = sessions(&w);
    assert!(
        early.is_subset(&newest),
        "readable before the older inputs: {early:?}, newest: {newest:?}"
    );
    fault::release();
    let done = pass.join().unwrap().unwrap();
    fault::clear();
    assert!(done.errors.is_empty(), "{:?}", done.errors);
    assert_eq!(sessions(&w), all);
}
