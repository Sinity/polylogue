//! The loop over files a test writes: first builds, appends, rewrites,
//! chunked reads, imports and export round trips.

use polylogue_engine::{Engine, ImportOptions};
use polylogue_model::{Message, SessionId};
use polylogue_store::{Archive, ReadPool};
use polylogue_testkit::{
    ClaudeHome, claude_assistant as assistant, claude_user as user, delete_index,
};
use std::fs;
use std::path::Path;

#[cfg(feature = "faults")]
mod capture_handoff;
mod catch_up_order;
mod codex_prompts;
mod compaction;
mod export_round_trip;
mod export_turns;
mod file_cases;
mod group_recompute;
mod growing_files;
mod hook_events;
mod import_reply;
mod large_sessions;
mod live_during_catch_up;
#[cfg(feature = "faults")]
mod live_first;
#[cfg(feature = "faults")]
mod live_work;
#[cfg(feature = "faults")]
mod new_index;
mod one_worker;
mod parse_version;
mod reference_links;
#[cfg(feature = "faults")]
mod refused_parts;
mod returning_files;
mod rewritten_documents;

#[test]
fn appends_verify_the_prefix_and_a_partial_line_waits() {
    let w = ClaudeHome::new();
    let first = user("u1", "s1", "one");
    w.append("s1.jsonl", &first);
    let (mut e, _lock) = w.engine(64 << 20);
    e.run_until_idle().unwrap();
    let second = user("u2", "s1", "two");
    let (head, rest) = second.split_at(10);
    w.append("s1.jsonl", head);
    let pass = e.run_until_idle().unwrap();
    assert_eq!(pass.bytes_read, (first.len() + 2 * head.len()) as u64);
    assert_eq!(pass.bytes_stored, head.len() as u64);
    assert_eq!(w.texts("s1"), ["one"]);
    w.append("s1.jsonl", rest);
    let pass = e.run_until_idle().unwrap();
    assert_eq!(
        pass.bytes_read,
        (first.len() + head.len() + rest.len() + second.len()) as u64,
        "the verified prefix, the captured tail, then the complete waiting line parsed from stored bytes"
    );
    assert_eq!(pass.bytes_stored, rest.len() as u64);
    assert_eq!(w.texts("s1"), ["one", "two"]);
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.revision"), 3);
    assert_eq!(
        w.count("SELECT SUM(length) AS n FROM inputs.extent"),
        (first.len() + second.len()) as i64
    );
}

/// A file is one changed input however many parts it is stored and parsed
/// in, and one more when it grows, by one revision for its one new part. While its last line
/// is still being written it is no work, nor after a restart.
#[test]
fn a_waiting_line_costs_nothing_until_it_grows() {
    let w = ClaudeHome::new();
    let records: String = (0..40)
        .map(|n| user(&format!("u{n}"), "s1", &format!("message {n}")))
        .collect();
    let (head, rest) = records.split_at(records.len() - 20);
    let revisions = || w.count("SELECT count(*) AS n FROM inputs.revision");
    w.append("s1.jsonl", head);
    {
        let (mut e, _lock) = w.engine(300);
        assert_eq!(e.run_until_idle().unwrap().inputs_changed, 1);
        assert_eq!(w.texts("s1").len(), 39);
        let quiet = e.run_until_idle().unwrap();
        assert_eq!((quiet.inputs_changed, quiet.bytes_read), (0, 0));
    }
    let before = revisions();
    let (mut e, _lock) = w.engine(300);
    let quiet = e.run_until_idle().unwrap();
    assert_eq!((quiet.inputs_changed, quiet.bytes_read), (0, 0));
    w.append("s1.jsonl", rest);
    assert_eq!(e.run_until_idle().unwrap().inputs_changed, 1);
    assert_eq!((w.texts("s1").len(), revisions()), (40, before + 1));
}

#[test]
fn after_restart_only_the_changed_input_resumes() {
    let w = ClaudeHome::new();
    let first = user("u1", "s1", "one");
    w.append("s1.jsonl", &first);
    w.append("s2.jsonl", &user("v1", "s2", "other"));
    let checkpoint = |engine: &Engine, path: &Path| {
        let pool = ReadPool::open(&engine.archive).unwrap();
        let reader = pool.reader().unwrap();
        let known = reader
            .known_inputs(&engine.config.machine)
            .unwrap()
            .into_iter()
            .find(|known| known.path_bytes.as_slice() == path.as_os_str().as_encoded_bytes())
            .unwrap();
        let chain = known.chain.unwrap();
        let stored = reader.chain_state(&known.input_id, chain).unwrap();
        assert!(stored.resume().is_some(), "the continuation is saved");
        (known.input_id, chain, stored)
    };
    let (before_changed, before_unchanged) = {
        let (mut e, _lock) = w.engine(64 << 20);
        let pass = e.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
        (
            checkpoint(&e, &w.file("s1.jsonl")),
            checkpoint(&e, &w.file("s2.jsonl")),
        )
    };
    assert_eq!(before_changed.2.parsed_to(), first.len() as u64);
    let (mut e, _lock) = w.engine(64 << 20);
    let quiet = e.run_until_idle().unwrap();
    assert!(quiet.errors.is_empty(), "{quiet:?}");
    assert_eq!(quiet.bytes_read, 0, "nothing is re-parsed at start-up");
    assert_eq!(quiet.bytes_stored, 0);
    assert_eq!(checkpoint(&e, &w.file("s1.jsonl")), before_changed);
    assert_eq!(checkpoint(&e, &w.file("s2.jsonl")), before_unchanged);
    let old_message = polylogue_model::MessageId::parse("claude-code:u1").unwrap();
    let original_commit = w
        .reads()
        .reader()
        .unwrap()
        .message_commit(&old_message)
        .unwrap()
        .unwrap();
    let line = user("u2", "s1", "two");
    w.append("s1.jsonl", &line);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    assert_eq!(
        pass.bytes_read,
        (first.len() + 2 * line.len()) as u64,
        "one prefix comparison, one capture read, and one stored-parse range"
    );
    assert_eq!(pass.bytes_stored, line.len() as u64);
    let after_changed = checkpoint(&e, &w.file("s1.jsonl"));
    assert_eq!(after_changed.0, before_changed.0);
    assert_eq!(after_changed.1, before_changed.1);
    assert_eq!(
        after_changed.2.parsed_to(),
        (first.len() + line.len()) as u64
    );
    assert_eq!(checkpoint(&e, &w.file("s2.jsonl")), before_unchanged);
    assert_eq!(
        w.reads()
            .reader()
            .unwrap()
            .message_commit(&old_message)
            .unwrap(),
        Some(original_commit)
    );
    assert_eq!(w.texts("s1"), ["one", "two"]);
    assert_eq!(w.texts("s2"), ["other"]);
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM message"), 3);
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.revision"), 3);
}

#[test]
fn a_vanished_file_is_observed_gone_and_its_messages_stay() {
    let w = ClaudeHome::new();
    w.append("s1.jsonl", &user("u1", "s1", "kept"));
    let (mut e, _lock) = w.engine(64 << 20);
    e.run_until_idle().unwrap();
    fs::remove_file(w.file("s1.jsonl")).unwrap();
    e.run_until_idle().unwrap();
    assert_eq!(w.texts("s1"), ["kept"]);
    assert_eq!(
        w.count("SELECT COUNT(*) AS n FROM inputs.observation WHERE kind = 'deleted'"),
        1
    );
}

#[test]
fn importing_the_same_bytes_twice_stores_them_once() {
    let w = ClaudeHome::new();
    let outside = w.dir.path().join("export/s9.jsonl");
    fs::create_dir_all(outside.parent().unwrap()).unwrap();
    fs::write(&outside, user("x1", "s9", "imported")).unwrap();
    let (mut e, _lock) = w.engine(64 << 20);
    let first = e
        .import_with_options(
            std::slice::from_ref(&outside),
            &ImportOptions {
                origin: Some("claude-code".into()),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(first.refused.is_empty(), "{first:?}");
    assert!(first.work.errors.is_empty(), "{first:?}");
    assert_eq!(first.imported, std::slice::from_ref(&outside));
    assert_eq!(w.texts("s9"), ["imported"]);
    let second = e
        .import_with_options(
            std::slice::from_ref(&outside),
            &ImportOptions {
                origin: Some("claude-code".into()),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(second.refused.is_empty(), "{second:?}");
    assert!(second.work.errors.is_empty(), "{second:?}");
    assert_eq!(second.already_stored, [outside]);
}

#[test]
fn import_without_final_newline_reads_last_record() {
    let w = ClaudeHome::new();
    let outside = w.dir.path().join("export/s8.jsonl");
    fs::create_dir_all(outside.parent().unwrap()).unwrap();
    let bytes = user("x1", "s8", "first") + &assistant("x2", "s8", "last");
    fs::write(&outside, bytes.trim_end_matches('\n')).unwrap();
    let (mut e, _lock) = w.engine(64 << 20);
    let report = e
        .import_with_options(
            std::slice::from_ref(&outside),
            &ImportOptions {
                origin: Some("claude-code".into()),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(report.refused.is_empty(), "{report:?}");
    assert!(report.work.errors.is_empty(), "{report:?}");
    assert_eq!(w.texts("s8"), ["first", "last"]);
    assert_eq!(
        w.count("SELECT COUNT(*) AS n FROM parse_state WHERE (state='parsed' AND waiting=0)"),
        1
    );
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM parse_state"), 1);
}

#[test]
fn importing_a_directory_imports_every_file_under_it() {
    let w = ClaudeHome::new();
    let spool = w.dir.path().join("old-spool");
    fs::create_dir_all(spool.join("nested")).unwrap();
    fs::write(spool.join("a.jsonl"), user("d1", "sa", "first")).unwrap();
    fs::write(spool.join("nested/b.jsonl"), user("d2", "sb", "second")).unwrap();
    let (mut e, _lock) = w.engine(64 << 20);
    let report = e
        .import_with_options(
            std::slice::from_ref(&spool),
            &ImportOptions {
                origin: Some("claude-code".into()),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(report.refused.is_empty(), "{report:?}");
    assert!(report.work.errors.is_empty(), "{report:?}");
    assert_eq!(
        report.imported,
        [spool.join("a.jsonl"), spool.join("nested/b.jsonl")]
    );
    assert_eq!(w.texts("sa"), ["first"]);
    assert_eq!(w.texts("sb"), ["second"]);
}

fn messages_of(root: &Path, session: &str) -> Vec<Message> {
    let pool = ReadPool::observe(&polylogue_store::paths::HomePaths::of(root)).unwrap();
    let id = SessionId::parse(session).unwrap();
    pool.reader().unwrap().messages(&id, false).unwrap()
}

fn chatgpt_conversation(id: &str, text: &str) -> serde_json::Value {
    serde_json::json!({
        "id": id, "conversation_id": id, "title": "T", "create_time": 1700000000.0,
        "current_node": "n1",
        "mapping": {
            "n1": {"id": "n1", "parent": null, "children": [], "message": {
                "id": format!("{id}-m1"), "author": {"role": "user"}, "create_time": 1700000000.0,
                "content": {"content_type": "multimodal_text", "parts": [
                    {"content_type": "image_asset_pointer", "asset_pointer": "file-service://file-Img"},
                    text
                ]},
                "status": "finished_successfully", "recipient": "all", "metadata": {}
            }}
        }
    })
}

#[test]
fn a_zip_export_imports_its_conversations_and_keeps_its_other_files() {
    use std::io::Write as _;
    let w = ClaudeHome::new();
    let zip_path = w.dir.path().join("chatgpt-data.zip");
    let mut zip = zip::ZipWriter::new(fs::File::create(&zip_path).unwrap());
    let opts = zip::write::SimpleFileOptions::default();
    zip.start_file("conversations-000.json", opts).unwrap();
    let convs = serde_json::json!([chatgpt_conversation("c1", "look at this")]);
    zip.write_all(&serde_json::to_vec(&convs).unwrap()).unwrap();
    zip.start_file("file-Img-photo.png", opts).unwrap();
    zip.write_all(b"\x89PNG not really").unwrap();
    zip.finish().unwrap();

    let (mut e, _lock) = w.engine(64 << 20);
    let report = e.import(std::slice::from_ref(&zip_path)).unwrap();
    assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
    // The zip's members are imported; the zip itself is recorded, not stored.
    assert_eq!(report.imported.len(), 2, "{:?}", report.imported);
    assert!(!report.imported.contains(&zip_path));
    let msgs = messages_of(&w.root, "chatgpt:c1");
    assert_eq!(msgs.len(), 1);
    assert_eq!(msgs[0].text(), "look at this");
    assert_eq!(
        w.count("SELECT COUNT(*) AS n FROM inputs.input WHERE origin = 'export-file'"),
        1,
        "the image is kept as bytes"
    );
    assert_eq!(
        w.count("SELECT COUNT(*) AS n FROM inputs.container WHERE format = 'zip'"),
        1,
        "the ZIP is recorded as a container"
    );
    let again = e.import(std::slice::from_ref(&zip_path)).unwrap();
    assert_eq!(again.already_stored.len(), 2);
    assert!(again.imported.is_empty());
}

fn capture_file(texts: &[&str]) -> Vec<u8> {
    let turns: Vec<serde_json::Value> = texts
        .iter()
        .enumerate()
        .map(|(i, t)| serde_json::json!({"provider_turn_id": format!("t{i}"), "role": "user", "text": t, "ordinal": i}))
        .collect();
    serde_json::to_vec_pretty(&serde_json::json!({
        "polylogue_capture_kind": "browser_llm_session",
        "schema_version": 1,
        "source": "browser-extension",
        "provenance": {"captured_at": "2026-02-01T00:00:00Z"},
        "provider_meta": {},
        "raw_provider_payload": {},
        "session": {"provider": "grok", "provider_session_id": "g1", "turns": turns}
    }))
    .unwrap()
}

mod otel_exports;

mod gemini_takeout;

mod empty_inputs;

mod hermes_state;

mod antigravity;

/// A rate-limit reading that returns to an earlier value is a new report in
/// its own place: appending it marks the session pending from the appended
/// rows, so the summary worker reads those rows, not the session from the
/// earlier report's place.
#[test]
fn a_repeated_rate_limit_reading_costs_the_appended_rows() {
    use std::io::Write as _;
    let w = ClaudeHome::new();
    let rollouts = w.home.join(".codex/sessions/2026/03/03");
    fs::create_dir_all(&rollouts).unwrap();
    let thread = "019a0000-0000-7000-8000-000000000003";
    let env = |n: u64, ty: &str, payload: serde_json::Value| {
        serde_json::json!({"timestamp": format!("2026-03-03T{:02}:{:02}:{:02}.000Z", n / 3600, n / 60 % 60, n % 60),
                           "type": ty, "payload": payload})
        .to_string()
            + "\n"
    };
    let limits = |used: f64| {
        serde_json::json!({"type": "token_count", "info": null,
            "rate_limits": {"primary": {"used_percent": used, "window_minutes": 300}}})
    };
    let prompt = |n: u64| {
        serde_json::json!({"type": "message", "role": "user",
            "content": [{"type": "input_text", "text": format!("prompt {n} of a long session")}]})
    };
    let mut codex = env(
        0,
        "session_meta",
        serde_json::json!({"id": thread, "timestamp": "2026-03-03T00:00:00.000Z", "cwd": "/work/q"}),
    );
    // The first parse, then 1,200 prompts with the limits moving on.
    codex += &env(1, "event_msg", limits(10.0));
    for n in 2..1_202 {
        codex += &env(n, "response_item", prompt(n));
        if n % 100 == 0 {
            codex += &env(n, "event_msg", limits(10.0 + n as f64 / 100.0));
        }
    }
    let path = rollouts.join(format!("rollout-2026-03-03T00-00-00-{thread}.jsonl"));
    fs::write(&path, &codex).unwrap();
    let (mut e, _lock) = w.engine(64 << 20);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    // A prompt and the first parse again.
    let appended =
        env(1_300, "response_item", prompt(1_300)) + &env(1_301, "event_msg", limits(10.0));
    fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(appended.as_bytes())
        .unwrap();
    let before = polylogue_store::summary::rows_summarized();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    let read = polylogue_store::summary::rows_summarized() - before;
    assert!(
        read <= 4,
        "the summary worker read {read} rows for an append of two"
    );
    let reports = w
        .reads()
        .reader()
        .unwrap()
        .query(
            "SELECT count(*) AS n FROM event WHERE kind = 'quota_report'",
            &[],
        )
        .unwrap();
    assert_eq!(reports, [serde_json::json!({"n": 14})]);
}
