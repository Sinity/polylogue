use super::*;
use polylogue_model::capture_log;

/// The class of each of the files' observations, oldest first, and which of
/// its input's chains the revision it names is of, counted from 1.
fn observed(w: &ClaudeHome) -> Vec<(String, Option<i64>)> {
    w.reads()
        .reader()
        .unwrap()
        .query(
            "SELECT o.kind, iif(r.chain IS NULL, NULL, (SELECT count(*) FROM inputs.chain c
                 WHERE c.input = r.input AND c.number <= r.chain)) AS chain
             FROM inputs.observation o
             LEFT JOIN inputs.revision r ON r.input = o.input AND r.number = o.revision
             ORDER BY o.id",
            &[],
        )
        .unwrap()
        .into_iter()
        .map(|row| {
            (
                row["kind"].as_str().unwrap().to_owned(),
                row["chain"].as_i64(),
            )
        })
        .collect()
}

fn chains(w: &ClaudeHome) -> i64 {
    w.count("SELECT count(DISTINCT chain) AS n FROM inputs.revision")
}

/// A file that disappears and comes back, or is replaced by another inode
/// with the same leading bytes, continues its chain: the same bytes are an
/// observation (`back`), more bytes are an append. Only changed stored bytes
/// start a new chain (docs/archive.md, stored inputs).
#[test]
fn a_returning_file_continues_its_chain_while_its_stored_bytes_remain() {
    let first = user("u1", "back", "first body");
    let more = assistant("a1", "back", "appended body");
    for case in ["gone and back", "gone and grown", "new inode", "changed"] {
        let w = ClaudeHome::new();
        w.append("back.jsonl", &first);
        let (mut engine, _lock) = w.engine(64 << 20);
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
        let path = w.file("back.jsonl");
        match case {
            "gone and back" | "gone and grown" => {
                fs::remove_file(&path).unwrap();
                assert!(engine.run_until_idle().unwrap().errors.is_empty());
                let bytes = if case == "gone and back" {
                    first.clone()
                } else {
                    first.clone() + &more
                };
                fs::write(&path, bytes).unwrap();
            }
            "new inode" => {
                let copy = w.file("back.copy");
                fs::write(&copy, &first).unwrap();
                fs::rename(&copy, &path).unwrap();
            }
            _ => {
                fs::write(&path, user("u1", "back", "first bodY")).unwrap();
            }
        }
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{case}: {:?}", pass.errors);
        let expected: Vec<(String, Option<i64>)> = match case {
            "gone and back" => vec![
                ("first".into(), Some(1)),
                ("deleted".into(), Some(1)),
                ("back".into(), Some(1)),
            ],
            "gone and grown" => vec![
                ("first".into(), Some(1)),
                ("deleted".into(), Some(1)),
                ("appended".into(), Some(1)),
            ],
            "new inode" => vec![("first".into(), Some(1)), ("back".into(), Some(1))],
            _ => vec![("first".into(), Some(1)), ("rewritten".into(), Some(2))],
        };
        assert_eq!(observed(&w), expected, "{case}");
        let texts = w.texts("back");
        match case {
            "gone and grown" => assert_eq!(texts, ["first body", "appended body"], "{case}"),
            "changed" => assert_eq!(texts, ["first bodY"], "{case}"),
            _ => assert_eq!(texts, ["first body"], "{case}"),
        }
        // Nothing further happens while the file stays as it is.
        let quiet = engine.run_until_idle().unwrap();
        assert_eq!(quiet.bytes_stored, 0, "{case}");
        assert_eq!(observed(&w).len(), expected.len(), "{case}");
        assert_eq!(chains(&w), if case == "changed" { 2 } else { 1 });
    }
}

#[test]
fn a_new_spelling_of_a_watched_path_reuses_only_unchanged_file_facts() {
    let first = user("u1", "alias", "first body");
    let rewritten = user("u1", "alias", "other body");
    for (replacement, body, kind, chain) in [
        (None, "first body", "back", 1),
        (Some(&first), "first body", "back", 1),
        (Some(&rewritten), "other body", "first", 2),
    ] {
        let w = ClaudeHome::new();
        w.append("alias.jsonl", &first);
        {
            let (mut engine, _lock) = w.engine(64 << 20);
            assert!(engine.run_until_idle().unwrap().errors.is_empty());
        }

        if let Some(bytes) = replacement {
            let copy = w.file("replacement.copy");
            fs::write(&copy, bytes).unwrap();
            fs::rename(&copy, w.file("alias.jsonl")).unwrap();
        }
        let alias = w.home.join("claude-alias");
        std::os::unix::fs::symlink(w.home.join(".claude"), &alias).unwrap();
        let mut config = w.config(64 << 20);
        config
            .roots
            .tool_dirs
            .insert("CLAUDE_CONFIG_DIR".into(), alias.clone());
        let (archive, lock) = Archive::open_or_create(&w.root).unwrap();
        let mut engine = Engine::new(config, archive).unwrap();
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
        assert_eq!(
            pass.file_capture.prefix_bytes,
            if replacement.is_none() {
                0
            } else {
                first.len() as u64
            },
        );
        assert_eq!(w.count("SELECT count(*) AS n FROM inputs.input"), 1);
        assert_eq!(w.count("SELECT count(*) AS n FROM inputs.revision"), chain);
        let paths = w.read(|reader| {
            reader.query(
                "SELECT CAST(path_bytes AS TEXT) AS path, kind,
                     (SELECT count(*) FROM inputs.revision r
                      WHERE r.input = o.input AND r.number <= o.revision) AS revision
                 FROM inputs.observation o WHERE kind <> 'deleted' ORDER BY id",
                &[],
            )
        });
        assert_eq!(paths.len(), 2);
        assert_eq!(
            paths[1]["path"],
            alias.join("projects/-proj/alias.jsonl").to_str().unwrap()
        );
        assert_eq!(paths[1]["kind"], kind);
        assert_eq!(paths[1]["revision"], chain);
        assert_eq!(w.texts("alias"), [body]);

        if replacement == Some(&first) {
            // The original spelling still has facts for the replaced inode.
            drop(engine);
            drop(lock);
            let (mut engine, _lock) = w.engine(64 << 20);
            let pass = engine.run_until_idle().unwrap();
            assert!(pass.errors.is_empty(), "{:?}", pass.errors);
            assert_eq!(pass.file_capture.prefix_bytes, 0);
            assert_eq!(w.count("SELECT count(*) AS n FROM inputs.revision"), 1);
            assert_eq!(observed(&w).last().unwrap(), &("back".into(), Some(1)),);
        }
    }
}

fn frame(payload: &serde_json::Value) -> Vec<u8> {
    let payload = serde_json::to_vec(payload).unwrap();
    let mut bytes = capture_log::Header::of(&payload).encode();
    bytes.extend(payload);
    bytes
}

fn capture(turns: &[&str]) -> serde_json::Value {
    serde_json::json!({
        "polylogue_capture_kind": "browser_llm_session", "schema_version": 1,
        "provenance": {"captured_at": "2026-10-01T00:00:00Z"},
        "session": {"provider": "gemini", "provider_session_id": "growing",
            "turns": turns.iter().enumerate().map(|(n, text)| serde_json::json!({
                "provider_turn_id": format!("t{n}"), "role": "user", "text": text,
            })).collect::<Vec<_>>()}
    })
}

/// The browser host appends each capture of a conversation to its log, so
/// the archive keeps one chain that grows by appends, read in several
/// ranges, across passes and across a restart (docs/extension.md).
#[test]
fn a_growing_capture_log_appends_to_one_chain() {
    let w = ClaudeHome::new();
    let path = w
        .config(256)
        .spool_dir("browser-capture")
        .join("gemini/growing.json");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let filler = "a capture of a growing conversation ".repeat(20);
    let mut log = capture_log::MAGIC.to_vec();
    let mut turns = Vec::new();
    for round in 0..4 {
        turns.push(format!("{filler}{round}"));
        let texts: Vec<&str> = turns.iter().map(String::as_str).collect();
        log.extend(frame(&capture(&texts)));
        fs::write(&path, &log).unwrap();
        // A restart between captures reloads the input's state.
        let (mut engine, _lock) = w.engine(256);
        let pass = engine.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{round}: {:?}", pass.errors);
    }
    let produced: Vec<String> = w
        .reads()
        .reader()
        .unwrap()
        .query("SELECT kind FROM inputs.revision ORDER BY number", &[])
        .unwrap()
        .into_iter()
        .map(|row| row["kind"].as_str().unwrap().to_owned())
        .collect();
    // Each capture is stored in parts, each part a revision.
    assert_eq!(produced[0], "first");
    assert!(produced[1..].iter().all(|kind| kind == "appended"));
    assert!(produced.len() >= 4, "{produced:?}");
    assert_eq!(chains(&w), 1);
    assert_eq!(
        w.count("SELECT sum(length) AS n FROM inputs.extent"),
        log.len() as i64
    );
    let reads = w.reads();
    let messages = reads
        .reader()
        .unwrap()
        .messages(&SessionId::parse("gemini-app:growing").unwrap(), false)
        .unwrap();
    assert_eq!(
        messages.iter().map(Message::text).collect::<Vec<_>>(),
        turns
    );
}

/// A capture log whose early range holds a capture read from the page's turns
/// and whose later range holds one read from the provider's own conversation
/// is read to its end, each with its own record kinds.
#[test]
fn capture_log_with_mixed_captures_is_read_to_its_end() {
    let w = ClaudeHome::new();
    let path = w
        .config(256)
        .spool_dir("browser-capture")
        .join("chatgpt/mixed.json");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let full_capture: serde_json::Value = serde_json::from_slice(
        &fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/sources/browser-capture/python-chatgpt-capture/input.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let mut from_turns = full_capture.clone();
    from_turns["raw_provider_payload"] = serde_json::json!({});
    from_turns["session"]
        .as_object_mut()
        .unwrap()
        .remove("attachments");
    let mut log = capture_log::MAGIC.to_vec();
    log.extend(frame(&from_turns));
    let later = log.len();
    log.extend(frame(&full_capture));
    assert!(
        log.len() - later > 256,
        "the full capture is in a later range"
    );
    fs::write(&path, &log).unwrap();

    let (mut engine, _lock) = w.engine(256);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    let state = w
        .reads()
        .reader()
        .unwrap()
        .query("SELECT CASE WHEN state='failed' AND failure_kind='refused' THEN 'refused' WHEN state='failed' THEN 'failed' WHEN waiting>0 THEN 'waiting' ELSE 'done' END AS status, parsed_length AS parsed_upto FROM parse_state", &[])
        .unwrap();
    assert_eq!(
        state,
        [serde_json::json!({"status": "done", "parsed_upto": log.len()})]
    );
}

/// A rewrite whose bytes are exactly those of an earlier chain of the same
/// input continues that chain with a revision of its own and no new extent:
/// the same bytes never make a second chain, and the segment log holds each
/// content once (docs/archive.md, stored inputs).
#[test]
fn a_rewrite_equal_to_an_earlier_chain_continues_it() {
    let w = ClaudeHome::new();
    let one = user("u1", "same", "the same body every time");
    let other = user("u1", "same", "a different body");
    let path = w.file("same.jsonl");
    let (mut engine, _lock) = w.engine(64 << 20);
    for (bytes, text) in [
        (&one, "the same body every time"),
        (&other, "a different body"),
        (&one, "the same body every time"),
        (&other, "a different body"),
        (&one, "the same body every time"),
    ] {
        fs::write(&path, bytes).unwrap();
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
        assert_eq!(w.texts("same"), [text]);
    }
    assert_eq!(chains(&w), 2);
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.revision"), 5);
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.extent"), 2);
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.blob"), 2);
    assert_eq!(
        w.count("SELECT sum(length) AS n FROM inputs.blob"),
        (one.len() + other.len()) as i64
    );
}

/// Codex continues a long thread in a second file that names the same
/// thread. Whichever arrives first and however the two grow in turn, each is
/// an input of its own that only grows, and the thread reads as one session.
#[test]
fn the_two_files_of_a_paginated_thread_only_grow_and_read_as_one_session() {
    const THREAD: &str = "019a0000-0000-7000-8000-000000000001";
    let record = |second: u64, ordinal: u64, kind: &str, payload: serde_json::Value| {
        let row = serde_json::json!({"timestamp": format!("2026-03-01T10:00:{second:02}.000Z"),
            "ordinal": ordinal, "type": kind, "payload": payload});
        format!("{row}\n")
    };
    let header = |second, extra: serde_json::Value| {
        let mut payload = serde_json::json!({"id": THREAD, "timestamp": "2026-03-01T10:00:00.000Z",
            "cwd": "/work", "history_mode": "paginated"});
        payload
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        record(second, 1, "session_meta", payload)
    };
    let prompt = |second, ordinal, text: &str| {
        record(
            second,
            ordinal,
            "response_item",
            serde_json::json!({"type": "message", "role": "user",
                "content": [{"type": "input_text", "text": text}]}),
        )
    };
    let first = [
        header(0, serde_json::json!({})) + &prompt(1, 2, "one"),
        prompt(2, 3, "two"),
    ];
    let base = serde_json::json!({"history_base": {"thread_id": THREAD,
        "end_ordinal_exclusive": 4, "end_byte_offset": first.concat().len()}});
    let page = [
        header(3, base) + &prompt(4, 2, "three"),
        prompt(5, 3, "four"),
    ];
    for page_first in [false, true] {
        let w = ClaudeHome::new();
        let directory = w.home.join(".codex/sessions/2026/03/01");
        fs::create_dir_all(&directory).unwrap();
        let file = |name: &str| directory.join(format!("rollout-2026-03-01T10-00-{name}.jsonl"));
        let mut files = [
            (file(&format!("00-{THREAD}")), &first),
            (
                file(&format!("03-{THREAD}_019a0000-0000-7000-8000-00000000ffff")),
                &page,
            ),
        ];
        if page_first {
            files.reverse();
        }
        let (mut engine, _lock) = w.engine(64 << 20);
        for part in 0..2 {
            for (path, parts) in &files {
                fs::write(path, parts[..=part].concat()).unwrap();
                assert!(engine.run_until_idle().unwrap().errors.is_empty());
            }
        }
        // Growth in place is a revision without an observation; a rewrite
        // would be observed and begin a second chain.
        let seen = ("first".to_owned(), Some(1));
        assert_eq!(
            observed(&w),
            [seen.clone(), seen],
            "page first: {page_first}"
        );
        assert_eq!(w.count("SELECT count(*) AS n FROM inputs.revision"), 4);
        assert_eq!(
            w.count("SELECT count(DISTINCT input) AS n FROM inputs.revision"),
            2
        );
        assert_eq!(w.count("SELECT count(*) AS n FROM session"), 1);
        let id = SessionId::parse(&format!("codex:{THREAD}")).unwrap();
        let texts: Vec<_> = w
            .read(|reader| reader.messages(&id, false))
            .iter()
            .map(Message::text)
            .collect();
        assert_eq!(texts, ["one", "two", "three", "four"]);
    }
}

#[test]
fn a_browser_rename_without_new_messages_follows_capture_time() {
    let titled = |title: &str, at: &str| {
        let mut item = capture(&["same question"]);
        item["session"]["title"] = serde_json::json!(title);
        item["provenance"]["captured_at"] = serde_json::json!(at);
        item
    };
    let old = titled("Z old", "2026-09-01T00:00:00Z");
    let new = titled("A current", "2026-10-01T00:00:00Z");
    for separate in [false, true] {
        for order in [[&old, &new], [&new, &old]] {
            let w = ClaudeHome::new();
            let dir = w.config(256).spool_dir("browser-capture").join("gemini");
            fs::create_dir_all(&dir).unwrap();
            let mut log = capture_log::MAGIC.to_vec();
            for (n, item) in order.into_iter().enumerate() {
                if separate {
                    fs::write(
                        dir.join(format!("{n}.json")),
                        serde_json::to_vec(item).unwrap(),
                    )
                    .unwrap();
                } else {
                    log.extend(frame(item));
                    fs::write(dir.join("growing.json"), &log).unwrap();
                }
                let (mut engine, _lock) = w.engine(256);
                let pass = engine.run_until_idle().unwrap();
                assert!(pass.errors.is_empty(), "{:?}", pass.errors);
            }
            assert_eq!(
                w.count("SELECT count(*) AS n FROM session WHERE id='gemini-app:growing' AND title='A current' AND last_active_at IS NULL"),
                1,
                "separate={separate}"
            );
        }
    }
}
