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
mod group_recompute;
mod growing_files;
mod hook_events;
mod hook_originals;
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
#[cfg(feature = "faults")]
mod refused_parts;
mod returning_files;
mod rewritten_documents;

#[test]
fn a_build_stores_and_parses_and_a_second_pass_reads_nothing() {
    let w = ClaudeHome::new();
    w.append(
        "s1.jsonl",
        &(user("u1", "s1", "hello") + &assistant("a1", "s1", "hi")),
    );
    let (mut e, _lock) = w.engine(64 << 20);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    assert_eq!(pass.inputs_changed, 1);
    assert_eq!(w.texts("s1"), ["hello", "hi"]);
    let again = e.run_until_idle().unwrap();
    assert_eq!(again.inputs_changed, 0);
    assert_eq!(again.bytes_read, 0);
}

#[test]
fn an_unchanged_incomplete_tail_waits_without_rereading_stored_bytes() {
    let w = ClaudeHome::new();
    let partial = user("u2", "s1", "still being written");
    w.append("s1.jsonl", &(user("u1", "s1", "complete") + &partial[..20]));
    {
        let (mut e, _lock) = w.engine(64 << 20);
        e.run_until_idle().unwrap();
        assert_eq!(w.texts("s1"), ["complete"]);
        let quiet = e.run_until_idle().unwrap();
        assert_eq!(quiet.bytes_read, 0, "unchanged pending bytes are not work");
    }
    let (mut e, _lock) = w.engine(64 << 20);
    let quiet = e.run_until_idle().unwrap();
    assert_eq!(
        quiet.bytes_read, 0,
        "restart preserves the pending-tail wait"
    );
    w.append("s1.jsonl", &partial[20..]);
    let grown = e.run_until_idle().unwrap();
    assert!(grown.errors.is_empty(), "{:?}", grown.errors);
    assert_eq!(w.texts("s1"), ["complete", "still being written"]);
    let whole = ClaudeHome::new();
    whole.append("s1.jsonl", &(user("u1", "s1", "complete") + &partial));
    let (mut engine, _lock) = whole.engine(64 << 20);
    engine.run_until_idle().unwrap();
    assert_eq!(w.export("claude-code:s1"), whole.export("claude-code:s1"));
}

#[test]
fn waiting_tail_retries_after_the_source_changes() {
    let w = ClaudeHome::new();
    w.append("s1.jsonl", &(user("u1", "s1", "before") + "{\"type\":"));
    let (mut e, _lock) = w.engine(64 << 20);
    e.run_until_idle().unwrap();
    assert_eq!(e.run_until_idle().unwrap().bytes_read, 0);
    fs::write(w.file("s1.jsonl"), user("u1", "s1", "rewritten")).unwrap();
    e.run_until_idle().unwrap();
    assert_eq!(w.texts("s1"), ["rewritten"]);
}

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
fn a_rewritten_file_starts_a_new_chain_and_its_content_wins() {
    let w = ClaudeHome::new();
    w.append("s1.jsonl", &user("u1", "s1", "draft"));
    let (mut e, _lock) = w.engine(64 << 20);
    e.run_until_idle().unwrap();
    fs::write(w.file("s1.jsonl"), user("u1", "s1", "final text, longer")).unwrap();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    assert_eq!(w.texts("s1"), ["final text, longer"]);
    assert_eq!(
        w.count("SELECT COUNT(DISTINCT chain) AS n FROM inputs.revision"),
        2
    );
}

#[test]
fn large_files_go_in_chunks_and_a_record_longer_than_a_chunk_still_parses() {
    let w = ClaudeHome::new();
    let mut text = String::new();
    for i in 0..40 {
        text += &user(&format!("u{i}"), "s1", &format!("message {i}"));
    }
    text += &user("big", "s1", &"x".repeat(2000));
    w.append("s1.jsonl", &text);
    let (mut e, _lock) = w.engine(300);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    let mut expected: Vec<String> = (0..40).map(|i| format!("message {i}")).collect();
    expected.push("x".repeat(2000));
    assert_eq!(w.texts("s1"), expected);
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.revision"), 1);
    assert_eq!(
        w.count("SELECT SUM(length) AS n FROM inputs.extent"),
        text.len() as i64
    );
    assert_eq!(
        w.count("SELECT COUNT(*) AS n FROM parse_state WHERE (state='parsed' AND waiting=0)"),
        1
    );
}

/// A session that grows across range boundaries, with the file ending inside
/// a record that crosses one and the daemon restarted while it waits, stays
/// one chain: every range is stored as an append to it, each record is
/// parsed once, and nothing is left waiting once the record is complete.
#[test]
fn a_session_growing_across_range_boundaries_stays_one_chain() {
    const CHUNK: u64 = 1 << 10;
    let w = ClaudeHome::new();
    let records: Vec<String> = (0..24)
        .map(|n| {
            let text = format!("turn {n} {}", "growing session text ".repeat(n % 5 + 4));
            if n.is_multiple_of(2) {
                user(&format!("u{n}"), "grows", &text)
            } else {
                assistant(&format!("a{n}"), "grows", &text)
            }
        })
        .collect();
    let whole: String = records.concat();
    // Each step ends inside a record that crosses a range boundary.
    let mut cuts: Vec<usize> = (1..4)
        .map(|k| {
            let boundary = k * 3 * CHUNK as usize;
            let mut end = 0;
            for record in &records {
                end += record.len();
                if end > boundary {
                    break;
                }
            }
            end - 7
        })
        .collect();
    cuts.push(whole.len());
    let mut written = 0;
    for (step, cut) in cuts.iter().enumerate() {
        w.append("grows.jsonl", &whole[written..*cut]);
        written = *cut;
        // A new engine at every step but the first: a restart while the
        // last record waits.
        let (mut e, _lock) = w.engine(CHUNK);
        let pass = e.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "step {step}: {:?}", pass.errors);
    }
    let expected: Vec<String> = (0..24)
        .map(|n| format!("turn {n} {}", "growing session text ".repeat(n % 5 + 4)))
        .collect();
    assert_eq!(w.texts("grows"), expected);
    assert_eq!(
        w.count("SELECT count(DISTINCT chain) AS n FROM inputs.revision"),
        1
    );
    assert_eq!(
        w.count("SELECT SUM(length) AS n FROM inputs.extent"),
        whole.len() as i64
    );
    assert_eq!(
        w.count("SELECT count(*) AS n FROM parse_state WHERE NOT (state='parsed' AND waiting=0)"),
        0
    );
    assert_eq!(
        w.count("SELECT used+skipped+unreadable AS n FROM parse_state"),
        records.len() as i64
    );
    assert_eq!(
        w.count("SELECT count(*) AS n FROM message_parse"),
        records.len() as i64,
        "each record is read once"
    );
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
fn a_deleted_index_is_built_again_from_stored_bytes_even_when_the_files_are_gone() {
    let w = ClaudeHome::new();
    w.append("s1.jsonl", &user("u1", "s1", "first"));
    {
        let (mut e, _lock) = w.engine(64 << 20);
        e.run_until_idle().unwrap();
        // An append stored as its own new blob, so the chain has two extents.
        w.append("s1.jsonl", &assistant("a1", "s1", "second"));
        e.run_until_idle().unwrap();
    }
    fs::remove_file(w.file("s1.jsonl")).unwrap();
    delete_index(&w.root);
    let (mut e, _lock) = w.engine(64 << 20);
    e.run_until_idle().unwrap();
    assert_eq!(w.texts("s1"), ["first", "second"]);
}

#[test]
fn a_stored_input_is_parsed_from_its_stored_bytes_in_chunks() {
    let w = ClaudeHome::new();
    for i in 0..20 {
        w.append("s2.jsonl", &user(&format!("u{i}"), "s2", &format!("m{i}")));
    }
    {
        let (mut e, _lock) = w.engine(64 << 20);
        e.run_until_idle().unwrap();
    }
    fs::remove_file(w.file("s2.jsonl")).unwrap();
    delete_index(&w.root);
    // A chunk far smaller than the file: the stored bytes are read by range.
    let (mut e, _lock) = w.engine(300);
    e.run_until_idle().unwrap();
    let expected: Vec<String> = (0..20).map(|i| format!("m{i}")).collect();
    assert_eq!(w.texts("s2"), expected);
}

#[test]
fn importing_the_same_bytes_twice_stores_them_once() {
    let w = ClaudeHome::new();
    let outside = w.dir.path().join("export/s9.jsonl");
    fs::create_dir_all(outside.parent().unwrap()).unwrap();
    fs::write(&outside, user("x1", "s9", "imported")).unwrap();
    let (mut e, _lock) = w.installed_engine(64 << 20);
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
    let (mut e, _lock) = w.installed_engine(64 << 20);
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
fn growing_live_file_without_newline_still_waits() {
    let w = ClaudeHome::new();
    let bytes = user("u1", "s1", "first") + &assistant("a1", "s1", "last");
    w.append("s1.jsonl", bytes.trim_end_matches('\n'));
    let (mut e, _lock) = w.engine(64 << 20);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(w.texts("s1"), ["first"]);
    assert_eq!(
        w.count("SELECT COUNT(*) AS n FROM parse_state WHERE (state='parsed' AND waiting>0)"),
        1
    );
    w.append("s1.jsonl", "\n");
    e.run_until_idle().unwrap();
    assert_eq!(w.texts("s1"), ["first", "last"]);
}

#[test]
fn importing_a_directory_imports_every_file_under_it() {
    let w = ClaudeHome::new();
    let spool = w.dir.path().join("old-spool");
    fs::create_dir_all(spool.join("nested")).unwrap();
    fs::write(spool.join("a.jsonl"), user("d1", "sa", "first")).unwrap();
    fs::write(spool.join("nested/b.jsonl"), user("d2", "sb", "second")).unwrap();
    let (mut e, _lock) = w.installed_engine(64 << 20);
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

    let (mut e, _lock) = w.installed_engine(64 << 20);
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

#[test]
fn array_conversations_parse_when_the_chunk_is_smaller_than_one_record() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("conversations.json");
    let convs = serde_json::json!([
        chatgpt_conversation("c1", "one"),
        chatgpt_conversation("c2", "two")
    ]);
    fs::write(&path, serde_json::to_vec_pretty(&convs).unwrap()).unwrap();
    // The array path stores one conversation independently of the line chunk.
    let (mut e, _lock) = w.installed_engine(64);
    let report = e.import(std::slice::from_ref(&path)).unwrap();
    assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
    assert_eq!(messages_of(&w.root, "chatgpt:c1")[0].text(), "one");
    assert_eq!(messages_of(&w.root, "chatgpt:c2")[0].text(), "two");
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

#[test]
fn a_capture_rewritten_in_place_is_parsed_again_whole() {
    let w = ClaudeHome::new();
    let dir = w.home.join(".local/state/polylogue/browser-capture/grok");
    fs::create_dir_all(&dir).unwrap();
    let file = dir.join("g1.json");
    fs::write(&file, capture_file(&["one"])).unwrap();
    let (mut e, _lock) = w.engine(64 << 20);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    let texts = |root: &Path| -> Vec<String> {
        messages_of(root, "grok:g1")
            .iter()
            .map(Message::text)
            .collect()
    };
    assert_eq!(texts(&w.root), ["one"]);
    // The extension rewrites the whole file when it captures again.
    fs::write(&file, capture_file(&["one", "two"])).unwrap();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    assert_eq!(texts(&w.root), ["one", "two"]);
}

/// A parse declares one field shapes per record kind and path (docs/archive.md,
/// the wire-shape tables), and every declaration has a kind of its own. A
/// rollout read in small ranges, with a record nothing reads in an early
/// range and a response item of a type the parser does not know in a later
/// one, is read to its end; when both shared a kind the writer refused the
/// later range and the chain stayed short of its end.
#[test]
fn a_rollout_with_an_unread_record_and_an_unknown_item_is_read_to_its_end() {
    let w = ClaudeHome::new();
    let rollouts = w.home.join(".codex/sessions/2026/03/02");
    fs::create_dir_all(&rollouts).unwrap();
    let thread = "019a0000-0000-7000-8000-000000000002";
    let env = |n: u64, ty: &str, payload: serde_json::Value| {
        serde_json::json!({"timestamp": format!("2026-03-02T10:{:02}:{:02}.000Z", n / 60, n % 60),
                           "type": ty, "payload": payload})
        .to_string()
            + "\n"
    };
    let mut codex = env(
        0,
        "session_meta",
        serde_json::json!({"id": thread, "timestamp": "2026-03-02T10:00:00.000Z", "cwd": "/work/c"}),
    );
    // A 2025 turn-state marker: skipped, and no declaration reads it.
    codex += &env(1, "state", serde_json::json!({"turn": 1}));
    for n in 2..120 {
        codex += &env(
            n,
            "response_item",
            serde_json::json!({"type": "message", "role": "user",
                "content": [{"type": "input_text", "text": format!("prompt {n} of a long session")}]}),
        );
    }
    codex += &env(
        120,
        "response_item",
        serde_json::json!({"type": "ghost_snapshot", "ghost_commit": {"id": "c1"}}),
    );
    assert!(codex.len() > 3 * 4096);
    fs::write(
        rollouts.join(format!("rollout-2026-03-02T10-00-00-{thread}.jsonl")),
        &codex,
    )
    .unwrap();

    let (mut e, _lock) = w.engine(4 << 10);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    let reads = w.reads();
    let state = reads
        .reader()
        .unwrap()
        .query("SELECT CASE WHEN state='failed' AND failure_kind='refused' THEN 'refused' WHEN state='failed' THEN 'failed' WHEN waiting>0 THEN 'waiting' ELSE 'done' END AS status, parsed_length AS parsed_upto FROM parse_state", &[])
        .unwrap();
    assert_eq!(
        state,
        [serde_json::json!({"status": "done", "parsed_upto": codex.len()})]
    );
}

#[test]
fn gemini_and_codex_shell_and_file_calls_reach_failing_commands_and_files() {
    let w = ClaudeHome::new();
    let chats = w.home.join(".gemini/tmp/proj/chats");
    fs::create_dir_all(&chats).unwrap();
    let call = |id: &str, name: &str, args: serde_json::Value, status: &str| {
        serde_json::json!({"id": id, "name": name, "args": args, "status": status,
            "result": [{"functionResponse": {"id": id, "name": name,
                                             "response": {"output": "out"}}}]})
    };
    let gemini = serde_json::json!({
    "startTime": "2026-03-14T18:01:43Z", "directories": ["/work/g"],
    "messages": [
        {"id": "u1", "timestamp": "2026-03-14T18:01:43Z", "type": "user",
         "content": [{"text": "build it"}]},
        {"id": "m1", "timestamp": "2026-03-14T18:01:50Z", "type": "gemini", "content": "ok",
         "toolCalls": [
             call("c1", "run_shell_command", serde_json::json!({"command": "cargo build"}), "error"),
             call("c2", "read_file", serde_json::json!({"absolute_path": "/work/g/src/main.rs"}), "success"),
         ]},
    ]});
    // The file is recognized by its first key.
    let gemini = gemini.to_string().replacen('{', r#"{"sessionId":"g1","#, 1);
    fs::write(chats.join("session-g1.json"), gemini).unwrap();

    let rollouts = w.home.join(".codex/sessions/2026/03/01");
    fs::create_dir_all(&rollouts).unwrap();
    let thread = "019a0000-0000-7000-8000-000000000001";
    let env = |n: u64, ty: &str, payload: serde_json::Value| {
        serde_json::json!({"timestamp": format!("2026-03-01T10:00:{n:02}.000Z"),
                           "type": ty, "payload": payload})
        .to_string()
            + "\n"
    };
    let codex = env(
        1,
        "session_meta",
        serde_json::json!({"id": thread, "timestamp": "2026-03-01T10:00:00.000Z", "cwd": "/work/c"}),
    ) + &env(
        2,
        "response_item",
        serde_json::json!({"type": "message", "role": "user",
            "content": [{"type": "input_text", "text": "test it"}]}),
    ) + &env(
        3,
        "response_item",
        serde_json::json!({"type": "function_call",
            "name": "shell_command", "arguments": "{\"command\":\"cargo test\"}", "call_id": "k1"}),
    ) + &env(
        4,
        "response_item",
        serde_json::json!({"type": "function_call_output",
            "call_id": "k1", "output": "Exit code: 1\nWall time: 1 seconds\nOutput:\nfailed"}),
    );
    fs::write(
        rollouts.join(format!("rollout-2026-03-01T10-00-00-{thread}.jsonl")),
        codex,
    )
    .unwrap();

    let (mut e, _lock) = w.engine(64 << 20);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);

    let reads = w.reads();
    let reader = reads.reader().unwrap();
    let calls = reader
        .query(
            "SELECT tool, action, command_norm, path FROM tool_call ORDER BY tool",
            &[],
        )
        .unwrap();
    let row = |tool: &str| {
        calls
            .iter()
            .find(|r| r["tool"] == tool)
            .unwrap_or_else(|| panic!("no {tool} call in {calls:?}"))
            .clone()
    };
    for (tool, command) in [
        ("run_shell_command", "cargo build"),
        ("shell_command", "cargo test"),
    ] {
        assert_eq!(row(tool)["action"], "shell", "{tool}");
        assert_eq!(row(tool)["command_norm"], command, "{tool}: {calls:?}");
    }
    // The files unit counts calls whose action is a file action.
    assert_eq!(row("read_file")["action"], "file_read");
    assert_eq!(row("read_file")["path"], "/work/g/src/main.rs");

    let failing = polylogue_store::measure::tool_calls::failing_commands(
        &reader,
        &polylogue_store::measure::Selection::default(),
    )
    .unwrap();
    let repositories: Vec<&str> = failing.iter().map(|f| f.repository.as_str()).collect();
    assert!(repositories.contains(&"cwd:/work/g"), "{repositories:?}");
    assert!(repositories.contains(&"cwd:/work/c"), "{repositories:?}");
}

#[test]
fn equal_timestamps_order_by_input_and_position_through_a_rebuild() {
    let w = ClaudeHome::new();
    w.append(
        "a.jsonl",
        &(user("first", "s1", "First question") + &user("shared", "s1", "Shared question")),
    );
    w.append(
        "z.jsonl",
        &(user("shared", "s1", "Shared question") + &user("last", "s1", "Last question")),
    );
    let view = || {
        let reads = w.reads();
        let r = reads.reader().unwrap();
        let title = r
            .query(
                "SELECT prompt_title FROM session WHERE id = 'claude-code:s1'",
                &[],
            )
            .unwrap();
        (w.texts("s1"), title)
    };
    {
        let (mut engine, _lock) = w.engine(64);
        let captured = engine.run_until_idle().unwrap();
        assert!(captured.errors.is_empty(), "{:?}", captured.errors);
    }
    let before = view();
    fs::remove_file(w.file("a.jsonl")).unwrap();
    fs::remove_file(w.file("z.jsonl")).unwrap();
    delete_index(&w.root);
    {
        let (mut engine, _lock) = w.engine(64);
        let rebuilt = engine.run_until_idle().unwrap();
        assert!(rebuilt.errors.is_empty(), "{:?}", rebuilt.errors);
        assert!(rebuilt.bytes_read > 0);
    }
    // The three messages share one timestamp, so docs/sessions.md orders
    // them by a digest of the input's ID, then position in the input; the
    // shared message is placed by the earliest of its two parses.
    let reads = w.reads();
    let r = reads.reader().unwrap();
    let input_of = |native: &str| -> Vec<u8> {
        let rows = r
            .query(
                &format!(
                    "SELECT i.id FROM message m JOIN message_parse p ON p.pk=m.statement_pk
                     JOIN input_key i ON i.pk=p.input_pk
                     WHERE m.id LIKE '%:{native}'"
                ),
                &[],
            )
            .unwrap();
        let id = rows[0]["id"].as_str().unwrap().to_owned();
        blake3::hash(id.as_bytes()).as_bytes()[..16].to_vec()
    };
    let (in_a, in_z) = (input_of("first"), input_of("last"));
    let mut placed = vec![
        ((in_a.clone(), 0), "First question"),
        (
            std::cmp::min((in_a.clone(), 1), (in_z.clone(), 0)),
            "Shared question",
        ),
        ((in_z, 1), "Last question"),
    ];
    placed.sort();
    let expected: Vec<&str> = placed.into_iter().map(|(_, text)| text).collect();
    assert_eq!(before.0, expected);
    assert_eq!(view(), before);
}

mod otel_exports;

mod gemini_takeout;

mod empty_inputs;

mod hermes_state;

mod antigravity;

#[test]
fn copied_tool_history_keeps_items_after_restart() {
    use serde_json::json;
    const PARENT: &str = "019a0000-0000-7000-8000-000000000001";
    const FIRST: &str = "019a0000-0000-7000-8000-000000000002";
    const SECOND: &str = "019a0000-0000-7000-8000-000000000003";
    let home = ClaudeHome::new();
    let rollouts = home.home.join(".codex/sessions/2026/03/01");
    fs::create_dir_all(&rollouts).unwrap();
    let record = |n: u64, kind: &str, payload: serde_json::Value| {
        json!({"timestamp":format!("2026-03-01T10:00:{n:02}Z"),
               "ordinal":n,"type":kind,"payload":payload})
        .to_string()
            + "\n"
    };
    let message = |id: &str, role: &str, text: &str| {
        json!({"type":"message","id":id,"role":role,
            "content":[{"type":if role == "user" {"input_text"} else {"output_text"},"text":text}]})
    };
    let parent_header = json!({"id":PARENT,"session_id":PARENT,"source":"exec",
        "timestamp":"2026-03-01T10:00:00Z","cwd":"/work/synthetic"});
    let prefix = record(2, "session_meta", parent_header.clone())
        + &record(
            3,
            "response_item",
            message("parent-user", "user", "parent prompt"),
        )
        + &record(
            4,
            "response_item",
            message("parent-answer", "assistant", "parent answer"),
        )
        + &record(
            5,
            "response_item",
            json!({"type":"function_call","id":"parent-call",
            "call_id":"parent-tool","name":"exec_command","arguments":"{\"cmd\":\"printf synthetic\"}"}),
        )
        + &record(
            6,
            "response_item",
            json!({"type":"function_call_output", "id":"parent-result", "call_id":"parent-tool",
            "output":"parent synthetic result"}),
        );
    let child = |id: &str, suffix: &str| {
        record(
            1,
            "session_meta",
            json!({"id":id,"session_id":PARENT,
            "parent_thread_id":PARENT,"forked_from_id":PARENT,"thread_source":"subagent",
            "subagent_history_start_ordinal":7,"source":{"subagent":{"thread_spawn":{
                "parent_thread_id":PARENT,"depth":1}}}}),
        ) + &prefix
            + &record(
                7,
                "response_item",
                message(
                    &format!("user-{suffix}"),
                    "user",
                    &format!("child {suffix} prompt"),
                ),
            )
            + &record(
                8,
                "response_item",
                json!({"type":"function_call","id":format!("call-{suffix}"),
            "call_id":format!("tool-{suffix}"),"name":"exec_command","arguments":"{\"cmd\":\"printf synthetic\"}"}),
            )
            + &record(
                9,
                "response_item",
                json!({"type":"function_call_output","call_id":format!("tool-{suffix}"),"output":"synthetic result"}),
            )
            + &record(
                10,
                "response_item",
                message(
                    &format!("answer-{suffix}"),
                    "assistant",
                    &format!("child {suffix} answer"),
                ),
            )
    };
    let path = |id| rollouts.join(format!("rollout-2026-03-01T10-00-00-{id}.jsonl"));
    // The parent captured the call before it learned the earlier answer or
    // the result. The child's copied history fills those holes after reopen.
    let parent = record(1, "session_meta", parent_header)
        + &record(
            3,
            "response_item",
            message("parent-user", "user", "parent prompt"),
        )
        + &record(
            5,
            "response_item",
            json!({"type":"function_call","id":"parent-call",
            "call_id":"parent-tool","name":"exec_command","arguments":"{\"cmd\":\"printf synthetic\"}"}),
        );
    fs::write(path(PARENT), &parent).unwrap();
    {
        let (mut engine, _lock) = home.engine(4 << 20);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
    }
    let first = child(FIRST, "first");
    fs::write(path(FIRST), &first).unwrap();
    {
        let (mut engine, _lock) = home.engine(4 << 20);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
    }
    let second = child(SECOND, "second");
    fs::write(path(SECOND), &second).unwrap();
    {
        let (mut engine, _lock) = home.engine(4 << 20);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{pass:?}");
    }
    fs::write(path(PARENT), &parent).unwrap();
    let (mut engine, _lock) = home.engine(4 << 20);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    let reads = home.reads();
    let reader = reads.reader().unwrap();
    let states = reader
        .query(
            "SELECT CASE WHEN state='failed' AND failure_kind='refused' THEN 'refused' WHEN state='failed' THEN 'failed' WHEN waiting>0 THEN 'waiting' ELSE 'done' END AS status,parsed_length AS parsed_upto FROM parse_state ORDER BY parsed_length",
            &[],
        )
        .unwrap();
    let mut lengths = [first.len(), second.len(), parent.len()];
    lengths.sort();
    assert_eq!(
        states,
        lengths.map(|n| json!({"status":"done","parsed_upto":n}))
    );
    assert_eq!(
        reader
            .query("SELECT count(*) AS n FROM message", &[])
            .unwrap(),
        [json!({"n":12})]
    );
    assert_eq!(
        reader
            .query("SELECT count(*) AS n FROM tool_call", &[])
            .unwrap(),
        [json!({"n":3})]
    );
    assert_eq!(
        reader
            .query(
                "SELECT count(*) AS n FROM transcript_line WHERE message_pk IS NOT NULL",
                &[]
            )
            .unwrap(),
        [json!({"n":12})]
    );
    let sessions: Vec<_> = [PARENT, FIRST, SECOND]
        .map(|id| format!("codex:{id}"))
        .into();
    let (prose, _) = reader
        .prose_after(&Default::default(), 100, Some(&sessions))
        .unwrap();
    let mut texts: Vec<_> = prose
        .iter()
        .map(|text| reader.prose_text(text.id).unwrap())
        .collect();
    texts.sort();
    assert_eq!(
        texts,
        [
            "child first answer",
            "child first prompt",
            "child second answer",
            "child second prompt",
            "parent answer",
            "parent prompt"
        ]
    );
}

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
