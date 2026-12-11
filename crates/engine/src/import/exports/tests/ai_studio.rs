use super::*;

#[test]
fn imported_ai_studio_branches_and_video_survive_index_rebuild() {
    const BRANCHES: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/sources/ai-studio/python-branching-session/input.json"
    ));
    const CURRENT: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/sources/ai-studio/python-current-export/input.json"
    ));
    for (name, source) in [("branches", BRANCHES), ("current", CURRENT)] {
        let w = ClaudeHome::new();
        let path = w.dir.path().join(format!("{name}.json"));
        let reordered;
        let source = if name == "branches" {
            let mut prompt: serde_json::Value = serde_json::from_slice(source).unwrap();
            prompt["chunkedPrompt"]["chunks"]
                .as_array_mut()
                .unwrap()
                .swap(1, 2);
            reordered = serde_json::to_vec(&prompt).unwrap();
            reordered.as_slice()
        } else {
            source
        };
        fs::write(&path, source).unwrap();

        for rebuild in [false, true] {
            if rebuild {
                polylogue_testkit::delete_index(&w.root);
            }
            let (mut e, _lock) = engine(&w, 8);
            if rebuild {
                let pass = e.run_until_idle().unwrap();
                assert!(pass.errors.is_empty(), "{:?}", pass.errors);
            } else {
                let report = e.import(std::slice::from_ref(&path)).unwrap();
                assert_eq!(report.imported.as_slice(), std::slice::from_ref(&path));
                assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
                fs::remove_file(&path).unwrap();
            }
            let reader = e.reads.reader().unwrap();
            let sessions = reader
                .query("SELECT id FROM session ORDER BY id", &[])
                .unwrap();
            assert_eq!(sessions.len(), 1);
            let sid =
                polylogue_model::SessionId::parse(sessions[0]["id"].as_str().unwrap()).unwrap();
            let messages = reader.messages(&sid, false).unwrap();
            let metadata = reader
                .events(&sid)
                .unwrap()
                .into_iter()
                .find(|event| event.kind == "prompt_metadata")
                .unwrap();
            if name == "branches" {
                let by_id = |id: &str| {
                    messages
                        .iter()
                        .find(|message| message.id.native().as_str().ends_with(id))
                        .unwrap()
                };
                let parent = &by_id(":chunk-user-1").id;
                for (id, url, title) in [
                    (
                        ":chunk-model-edit-1",
                        "https://example.invalid/first-answer",
                        "First answer source",
                    ),
                    (
                        ":chunk-model-edit-2",
                        "https://example.invalid/second-answer",
                        "Second answer source",
                    ),
                ] {
                    let answer = by_id(id);
                    assert_eq!(answer.parent.as_ref(), Some(parent));
                    assert_eq!(answer.attrs["branchParent"], json!({"id":"chunk-user-1"}));
                    assert_eq!(
                        answer.attrs["citations"],
                        json!([{"uri":url,"title":title}])
                    );
                }
                assert_eq!(
                    metadata.data["citations"],
                    json!([{"uri":"https://example.invalid/prompt-reference","title":"Prompt reference"}]),
                );
            } else {
                assert_eq!(messages.len(), 16);
                let video = messages
                    .iter()
                    .find(|message| {
                        matches!(&message.blocks[..], [polylogue_model::Block::File(attachment)]
                            if attachment.url.as_deref() == Some("https://example.invalid/synthetic"))
                    })
                    .unwrap();
                assert_eq!(video.attrs["videoMetadata"], json!({"startOffset":"0s"}));
                assert_eq!(
                    metadata.data["citations"],
                    json!([{"uri":"https://example.invalid/synthetic-citation"}]),
                );
            }
        }
    }
}

#[test]
fn stored_ai_studio_chunks_survive_source_deletion_and_index_rebuild() {
    let w = ClaudeHome::new();
    let path = w.dir.path().join("Electrons.json");
    // Settings follow chunks on the wire. Parsing cannot assume header order.
    let bytes = serde_json::to_vec(&json!({
        "chunkedPrompt":{"chunks":[
            {"role":"user","text":"Explain electrons","createTime":"2026-05-17T12:27:24Z",
             "branchParent":{"promptId":"Parent"},"driveDocument":{"id":"file-1"}},
            {"role":"model","parts":[{"text":"Considering charge.","thought":true,"thoughtSignature":"sig"}],"tokenCount":20},
            {"role":"model","id":"answer","text":"A lepton.","tokenCount":3,"finishReason":"STOP",
             "inlineImage":{"mimeType":"image/png","data":"aGVsbG8="}}
        ],"pendingInputs":[{"role":"user","text":"unsent"}]},
        "runSettings":{"model":"models/gemini-example","temperature":0.5},
        "systemInstruction":{"text":"Answer briefly."},"citations":[{"title":"reference"}]
    })).unwrap();
    fs::write(&path, &bytes).unwrap();
    {
        let (mut e, _lock) = engine(&w, 8);
        let captured = StagedImport::stream(&e.archive, fs::File::open(&path).unwrap()).unwrap();
        let origin = polylogue_sources::origin::by_name("ai-studio").unwrap();
        // Stop once the import is stored. The first parse must use stored bytes.
        e.import_pending(&path, origin, captured, None, &mut ImportReport::default())
            .unwrap()
            .unwrap();
    }
    fs::remove_file(&path).unwrap();
    let mut previous = None;
    for rebuild in [false, true] {
        if rebuild {
            polylogue_testkit::delete_index(&w.root);
        }
        let (mut e, _lock) = engine(&w, 8);
        let pass = e.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
        let r = e.reads.reader().unwrap();
        // An imported prompt carries no Drive file ID; it is named by its
        // first chunk (BLAKE3 of the tag, a zero byte and the chunk's
        // canonical JSON), and an ID-less chunk by its content.
        let sid =
            polylogue_model::SessionId::parse("ai-studio:content-712969f6f44e0e19c4f48ce5a97fad28")
                .unwrap();
        let messages = r.messages(&sid, false).unwrap();
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[0].text(), "Answer briefly.");
        assert_eq!(
            messages[1].id.to_string(),
            "ai-studio:content-712969f6f44e0e19c4f48ce5a97fad28~user-38fe0b0b74f66011-0"
        );
        assert_eq!(
            messages[3].id.to_string(),
            "ai-studio:40:content-712969f6f44e0e19c4f48ce5a97fad28#id:6:answer"
        );
        assert_eq!(messages[3].parent.as_ref(), Some(&messages[2].id));
        assert_eq!(messages[3].model.as_deref(), Some("gemini-example"));
        assert_eq!(messages[3].usage.output, Some(3));
        assert_eq!(messages[3].stop_reason.as_deref(), Some("STOP"));
        assert!(
            matches!(&messages[2].blocks[0],polylogue_model::Block::Thinking{signature:Some(s),..} if s=="sig")
        );
        assert!(
            matches!(&messages[3].blocks[1],polylogue_model::Block::Image(a) if a.blob.is_some())
        );
        assert_eq!(
            w.count("SELECT SUM(used+skipped+unreadable) AS n FROM parse_state"),
            4
        );
        assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.extent"), 1);
        let source_rows = r
            .query(
                "SELECT source_start,source_start+source_length AS source_end FROM message_parse WHERE source_start>0 \
                 ORDER BY source_start",
                &[],
            )
            .unwrap();
        let slices: Vec<serde_json::Value> = source_rows
            .iter()
            .map(|row| {
                let start = row["source_start"].as_u64().unwrap() as usize;
                let end = row["source_end"].as_u64().unwrap() as usize;
                serde_json::from_slice(&bytes[start..end]).unwrap()
            })
            .collect();
        let fixture: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let chunks = fixture["chunkedPrompt"]["chunks"].as_array().unwrap();
        assert_eq!(&slices, chunks);
        assert_eq!(
            r.session(&sid)
                .unwrap()
                .unwrap()
                .started
                .unwrap()
                .to_string(),
            "2026-05-17T12:27:24Z"
        );
        let settings = r
            .events(&sid)
            .unwrap()
            .into_iter()
            .find(|e| e.kind == "run_settings")
            .unwrap();
        assert_eq!(
            settings.data,
            json!({"model":"models/gemini-example","temperature":0.5})
        );
        let shown = serde_json::to_value(&messages).unwrap();
        if let Some(prior) = previous {
            assert_eq!(shown, prior);
        }
        previous = Some(shown);
    }
}

#[test]
fn watched_ai_studio_prompt_revisions_are_stored_before_chunk_parsing() {
    let w = ClaudeHome::new();
    let dir = w.config(8).spool_dir("ai-studio");
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("drive-id.json");
    let prompt = |text: &str| {
        serde_json::to_vec(&json!({"chunkedPrompt":{"chunks":[{"role":"user","text":text}]},"runSettings":{"model":"example"}})).unwrap()
    };
    let (mut e, _lock) = engine(&w, 8);
    for text in ["first revision", "edited second revision"] {
        let bytes = prompt(text);
        fs::write(&path, &bytes).unwrap();
        let pass = e.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
        assert_eq!(texts(&w, "ai-studio:drive-id"), [text]);
        assert!(pass.bytes_stored > 0);
        let settings = e
            .reads
            .reader()
            .unwrap()
            .events(&polylogue_model::SessionId::parse("ai-studio:drive-id").unwrap())
            .unwrap();
        assert_eq!(settings[0].range, Some((0, bytes.len() as u64)));
    }
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.revision"), 2);
    assert_eq!(w.count("SELECT COUNT(*) AS n FROM inputs.extent"), 2);
    assert_eq!(e.run_until_idle().unwrap().bytes_read, 0);
    drop(e);
    drop(_lock);
    fs::remove_file(&path).unwrap();
    polylogue_testkit::delete_index(&w.root);
    let (mut e, _lock) = engine(&w, 8);
    assert!(e.run_until_idle().unwrap().errors.is_empty());
    assert_eq!(texts(&w, "ai-studio:drive-id"), ["edited second revision"]);
}

#[test]
fn an_appended_ai_studio_suffix_reuses_the_stored_prefix_without_duplicate_bytes() {
    let w = ClaudeHome::new();
    let dir = w.config(8).spool_dir("ai-studio");
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("incomplete.json");
    let full = br#"{"chunkedPrompt":{"chunks":[{"role":"user","text":"now complete"}]}}"#;
    fs::write(&path, &full[..full.len() - 1]).unwrap();
    let (mut e, _lock) = engine(&w, 8);
    assert!(e.run_until_idle().unwrap().errors.is_empty());
    assert!(texts(&w, "ai-studio:incomplete").is_empty());
    let (input, old_chain, _) = watched_input(&e, &path);
    assert_eq!(
        e.capture.locations[&path].facts,
        Some(FileFacts::of(&fs::metadata(&path).unwrap()))
    );
    assert_eq!(e.capture.locations[&path].chain, Some(old_chain));
    assert_eq!(
        e.reads
            .reader()
            .unwrap()
            .chain_state(&input, old_chain)
            .unwrap()
            .parsed_to(),
        0
    );
    use std::io::Write;
    fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(b"}")
        .unwrap();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    assert_eq!(pass.bytes_stored, 1);
    assert!(pass.bytes_read >= full.len() as u64, "{pass:?}");
    let (_, chain, length) = watched_input(&e, &path);
    assert_eq!(chain, old_chain);
    assert_eq!(kept(&e, &input, chain, length), full);
    assert_eq!(texts(&w, "ai-studio:incomplete"), ["now complete"]);
    assert_eq!(
        w.count("SELECT SUM(length) AS n FROM inputs.extent"),
        full.len() as i64
    );
    assert_eq!(
        w.count("SELECT SUM(used+skipped+unreadable) AS n FROM parse_state"),
        2
    );
}

fn watched_input(engine: &Engine, path: &Path) -> (String, i64, u64) {
    let known = engine
        .reads
        .reader()
        .unwrap()
        .known_watched_input_at("test-machine", path.as_os_str().as_encoded_bytes())
        .unwrap()
        .unwrap();
    (known.input_id, known.chain.unwrap(), known.stored)
}

fn kept(engine: &Engine, input: &str, chain: i64, length: u64) -> Vec<u8> {
    engine
        .reads
        .reader()
        .unwrap()
        .stored_range(input, chain, 0, length, &engine.blobs)
        .unwrap()
}

#[test]
fn checked_export_append_stores_only_the_delta() {
    use std::io::Write;
    let w = ClaudeHome::new();
    let dir = w.config(8).spool_dir("ai-studio");
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("append-check.json");
    let text = "stored prefix ".repeat(1200);
    let full =
        serde_json::to_vec(&json!({"chunkedPrompt":{"chunks":[{"role":"user","text":text}]}}))
            .unwrap();
    assert!(full.len() > 2 * 4096);
    fs::write(&path, &full[..full.len() - 1]).unwrap();
    let (mut e, _lock) = engine(&w, 8);
    let first = e.run_until_idle().unwrap();
    assert!(first.errors.is_empty(), "{first:?}");
    let (input, old_chain, _) = watched_input(&e, &path);
    fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(b"}")
        .unwrap();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(pass.bytes_stored, 1);
    // One archived full scan plus the provider prefix and delta.
    assert!(pass.bytes_read >= 2 * full.len() as u64, "{pass:?}");
    let (_, chain, length) = watched_input(&e, &path);
    assert_eq!(chain, old_chain);
    assert_eq!(kept(&e, &input, chain, length), full);
    assert_eq!(texts(&w, "ai-studio:append-check"), [text]);
    assert_eq!(
        w.count("SELECT sum(length) AS n FROM inputs.extent"),
        full.len() as i64
    );
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.extent"), 2);
}

#[test]
fn early_rewrite_with_an_unchanged_tail_keeps_both_export_chains() {
    use std::io::Write;
    let w = ClaudeHome::new();
    let dir = w.config(8).spool_dir("ai-studio");
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("prefix.json");
    let original = serde_json::to_vec(&json!({"chunkedPrompt":{"chunks":[
        {"role":"user","text":format!("old {}", "x".repeat(8192))}]}}))
    .unwrap();
    let mut current = original.clone();
    let at = current
        .windows(4)
        .position(|bytes| bytes == b"old ")
        .unwrap();
    current[at..at + 3].copy_from_slice(b"new");
    let incomplete = &original[..original.len() - 1];
    assert_eq!(
        &current[current.len() - 1 - 4096..current.len() - 1],
        &incomplete[incomplete.len() - 4096..]
    );
    fs::write(&path, incomplete).unwrap();
    let (mut e, _lock) = engine(&w, 8);
    let first = e.run_until_idle().unwrap();
    assert!(first.errors.is_empty(), "{first:?}");
    let (input, old_chain, old_length) = watched_input(&e, &path);
    fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .write_all(&current)
        .unwrap();
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(pass.bytes_stored, current.len() as u64);
    let (new_input, chain, length) = watched_input(&e, &path);
    assert_eq!(input, new_input);
    assert_ne!(chain, old_chain);
    assert_eq!(kept(&e, &input, old_chain, old_length), incomplete);
    assert_eq!(kept(&e, &input, chain, length), current);
    assert_eq!(
        texts(&w, "ai-studio:prefix"),
        [format!("new {}", "x".repeat(8192))]
    );
    assert_eq!(
        w.count("SELECT sum(length) AS n FROM inputs.extent"),
        (incomplete.len() + current.len()) as i64
    );
}

#[test]
fn missing_stored_export_prefix_captures_a_full_rewrite() {
    let w = ClaudeHome::new();
    let dir = w.config(8).spool_dir("ai-studio");
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("missing.json");
    let full = br#"{"chunkedPrompt":{"chunks":[{"role":"user","text":"complete"}]}}"#;
    let incomplete = &full[..full.len() - 1];
    fs::write(&path, incomplete).unwrap();
    let (mut e, _lock) = engine(&w, 8);
    let first = e.run_until_idle().unwrap();
    assert!(first.errors.is_empty(), "{first:?}");
    let (input, old_chain, old_length) = watched_input(&e, &path);
    let stored = e
        .reads
        .reader()
        .unwrap()
        .stored_chain(&input, old_chain, old_length)
        .unwrap();
    let hash = stored.single_file_blob().unwrap();
    let extent = e.blobs.extent(&hashed_blobs::Hash(hash.0)).unwrap();
    let segment = e.blobs.root().join(&extent.segment);
    let held = segment.with_extension("held-prefix");
    fs::write(&path, full).unwrap();
    let facts = FileFacts::of(&fs::metadata(&path).unwrap());
    fs::rename(&segment, &held).unwrap();
    let mut capture = crate::CaptureTimes::default();
    let plan = e.capture.compare_with_archive(&path, facts, &mut capture);
    // The original bytes become readable again before the worker stores
    // and parses the replacement.
    fs::rename(&held, &segment).unwrap();
    let plan = plan.unwrap().unwrap();
    assert_eq!(plan.change, Change::Rewritten);
    let mut pass = Report::default();
    e.execute_captures(vec![plan], &mut pass).unwrap();
    assert!(pass.errors.is_empty(), "{pass:?}");
    assert_eq!(pass.bytes_stored, full.len() as u64);
    let (_, chain, length) = watched_input(&e, &path);
    assert_ne!(chain, old_chain);
    assert_eq!(kept(&e, &input, old_chain, old_length), incomplete);
    assert_eq!(kept(&e, &input, chain, length), full);
    assert_eq!(texts(&w, "ai-studio:missing"), ["complete"]);
    assert_eq!(
        w.count("SELECT sum(length) AS n FROM inputs.extent"),
        (incomplete.len() + full.len()) as i64
    );
}

#[test]
fn replacement_during_prefix_comparison_is_refused() {
    let scratch = tempfile::tempdir().unwrap();
    let path = scratch.path().join("provider");
    let replacement = scratch.path().join("replacement");
    let original = vec![b'x'; 128 << 10];
    fs::write(&path, &original).unwrap();
    fs::write(&replacement, &original).unwrap();
    let mut file = fs::File::open(&path).unwrap();
    let expected = FileFacts::of(&file.metadata().unwrap());
    let mut moved = false;
    let length = original.len() as u64;
    let result = read::prefix_matches(&mut file, &path, expected, length, |file| {
        read::compare_prefix(file, length, std::io::Cursor::new(&original), |_| {
            if !moved {
                fs::rename(&replacement, &path).unwrap();
                moved = true;
            }
        })
    });
    assert!(moved);
    assert!(
        result.is_err(),
        "the old descriptor cannot vouch for its replacement path"
    );
}

/// A prompt read from Drive and its Takeout copy are one session, named by
/// the Drive file ID, whichever arrives first and after a rebuild: the Drive
/// reading records the content key the copy is named by.
#[test]
fn drive_and_takeout_copy_give_one_session() {
    let bytes = serde_json::to_vec(&json!({
        "chunkedPrompt":{"chunks":[
            {"role":"user","text":"About rivers","createTime":"2026-03-01T10:00:00Z"},
            {"role":"model","text":"Rivers flow to the sea.","finishReason":"STOP"}
        ]},
        "runSettings":{"model":"models/gemini-example"}
    }))
    .unwrap();
    let mut shown = Vec::new();
    for drive_first in [true, false] {
        let w = ClaudeHome::new();
        let spool = w.config(8).spool_dir("ai-studio");
        fs::create_dir_all(&spool).unwrap();
        let takeout = w.dir.path().join("Takeout");
        let copy = takeout.join("Drive/Google AI Studio/Rivers");
        fs::create_dir_all(copy.parent().unwrap()).unwrap();
        fs::write(&copy, &bytes).unwrap();
        let (mut e, lock) = engine(&w, 8);
        let drive = |e: &mut Engine| {
            fs::write(spool.join("drive-id.json"), &bytes).unwrap();
            let pass = e.run_until_idle().unwrap();
            assert!(pass.errors.is_empty(), "{:?}", pass.errors);
        };
        if drive_first {
            drive(&mut e);
        }
        let report = e.import(std::slice::from_ref(&takeout)).unwrap();
        assert!(report.refused.is_empty(), "{report:?}");
        assert!(report.work.errors.is_empty(), "{report:?}");
        if !drive_first {
            drive(&mut e);
        }
        drop(e);
        drop(lock);
        for rebuild in [false, true] {
            if rebuild {
                polylogue_testkit::delete_index(&w.root);
                let (mut e, lock) = engine(&w, 8);
                let pass = e.run_until_idle().unwrap();
                assert!(pass.errors.is_empty(), "{:?}", pass.errors);
                drop(e);
                drop(lock);
            }
            assert_eq!(
                w.count("SELECT COUNT(*) AS n FROM session WHERE origin='ai-studio'"),
                1,
                "drive first {drive_first}, rebuild {rebuild}"
            );
            let messages = w
                .reads()
                .reader()
                .unwrap()
                .messages(
                    &polylogue_model::SessionId::parse("ai-studio:drive-id").unwrap(),
                    false,
                )
                .unwrap();
            assert_eq!(
                messages.iter().map(|m| m.text()).collect::<Vec<_>>(),
                ["About rivers", "Rivers flow to the sea."]
            );
            assert_eq!(
                w.count("SELECT COUNT(DISTINCT input_pk) AS n FROM message_parse"),
                2,
                "both copies are parses of the one session"
            );
            // The copy's settings are the session's settings, read twice.
            assert_eq!(
                w.count("SELECT COUNT(*) AS n FROM event WHERE kind='run_settings'"),
                1,
                "drive first {drive_first}, rebuild {rebuild}"
            );
            assert_eq!(
                w.count(
                    "SELECT COUNT(DISTINCT s.input_pk) AS n FROM event_parse s
                     JOIN session_name x ON x.stated_id=s.session_id JOIN session xs ON xs.pk=x.session_pk
                     WHERE s.kind='run_settings' AND xs.id='ai-studio:drive-id'"
                ),
                2,
                "drive first {drive_first}, rebuild {rebuild}"
            );
            shown.push(serde_json::to_value(&messages).unwrap());
        }
    }
    assert!(shown.windows(2).all(|pair| pair[0] == pair[1]));
}

/// The ai-studio sessions with their messages (ID and text) and events
/// (kind and the inputs that read them), and the tool calls with whether
/// each found its result.
fn ai_studio_rows(w: &ClaudeHome) -> serde_json::Value {
    let pool = w.reads();
    let reader = pool.reader().unwrap();
    let rows = |sql: &str| serde_json::Value::Array(reader.query(sql, &[]).unwrap());
    json!({
        "sessions": rows("SELECT id FROM session WHERE origin='ai-studio' ORDER BY id"),
        "messages": rows(
            "SELECT s.id AS session, m.id AS message,
                    1 + (SELECT COUNT(*) FROM message_other_parse v WHERE v.message_pk=m.pk) AS parses
             FROM message m JOIN session s ON s.pk=m.session_pk ORDER BY s.id, m.id"
        ),
        "events": rows(
            "SELECT s.id AS session, e.kind, e.id,
                    (SELECT COUNT(*) FROM event_parse x JOIN session_name st ON st.stated_id=x.session_id
                     WHERE st.session_pk=e.session_pk AND x.kind=e.kind AND x.hash=(SELECT y.hash FROM event_parse y
                     WHERE y.event_id=e.id AND y.input_pk=e.input_pk AND y.chain=e.source_chain)) AS parses
             FROM event e JOIN session s ON s.pk=e.session_pk ORDER BY s.id, e.kind, e.id"
        ),
        "calls": rows(
            "SELECT s.id AS session, c.call_id, c.result_message_id IS NOT NULL AS answered
             FROM tool_call c JOIN session s ON s.pk=c.session_pk ORDER BY s.id, c.call_id"
        ),
    })
}

#[test]
fn a_copy_whose_alias_a_second_prompt_records_is_its_own_session_in_any_order() {
    // A prompt copied in AI Studio: two Drive prompts with the same first
    // chunk record the same content name, which then names neither.
    let bytes = serde_json::to_vec(&json!({
        "chunkedPrompt":{"chunks":[
            {"role":"user","text":"About lakes","createTime":"2026-03-02T10:00:00Z"},
            {"role":"model","text":"Lakes hold still water.","finishReason":"STOP"}
        ]},
        "runSettings":{"model":"models/gemini-example"}
    }))
    .unwrap();
    let mut states = Vec::new();
    // Each arrival: the first Drive prompt, the second, or the Takeout copy;
    // two names in one step arrive in one pass.
    for order in [
        vec![vec!["a"], vec!["copy"], vec!["b"]],
        vec![vec!["copy"], vec!["a"], vec!["b"]],
        vec![vec!["a"], vec!["b"], vec!["copy"]],
        vec![vec!["copy"], vec!["a", "b"]],
    ] {
        let w = ClaudeHome::new();
        let spool = w.config(8).spool_dir("ai-studio");
        fs::create_dir_all(&spool).unwrap();
        let takeout = w.dir.path().join("Takeout");
        let copy = takeout.join("Drive/Google AI Studio/Lakes");
        fs::create_dir_all(copy.parent().unwrap()).unwrap();
        fs::write(&copy, &bytes).unwrap();
        let (mut e, lock) = engine(&w, 8);
        for arrival in &order {
            if arrival == &["copy"] {
                let report = e.import(std::slice::from_ref(&takeout)).unwrap();
                assert!(report.refused.is_empty(), "{report:?}");
                assert!(report.work.errors.is_empty(), "{report:?}");
                continue;
            }
            for name in arrival {
                fs::write(spool.join(format!("drive-{name}.json")), &bytes).unwrap();
            }
            let pass = e.run_until_idle().unwrap();
            assert!(pass.errors.is_empty(), "{:?}", pass.errors);
        }
        drop(e);
        drop(lock);
        for rebuild in [false, true] {
            if rebuild {
                polylogue_testkit::delete_index(&w.root);
                let (mut e, lock) = engine(&w, 8);
                let pass = e.run_until_idle().unwrap();
                assert!(pass.errors.is_empty(), "{:?}", pass.errors);
                drop(e);
                drop(lock);
            }
            let rows = ai_studio_rows(&w);
            assert_eq!(
                rows["sessions"].as_array().unwrap().len(),
                3,
                "{order:?}, rebuild {rebuild}: {rows}"
            );
            states.push((format!("{order:?}, rebuild {rebuild}"), rows));
        }
    }
    let (first, expected) = &states[0];
    let copy_session = expected["sessions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["id"].as_str().unwrap().contains("content-"))
        .expect("the copy keeps its own session")
        .clone();
    assert_eq!(
        expected["events"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|e| e["kind"] == "run_settings" && e["session"] == copy_session["id"])
            .count(),
        1,
        "{expected}"
    );
    for (state, rows) in &states {
        assert_eq!(rows, expected, "{state} differs from {first}");
    }
}

#[test]
fn a_copy_s_tool_calls_take_their_ids_in_the_drive_session() {
    let chunks = vec![
        json!({"role":"user","text":"Count to one","createTime":"2026-03-03T10:00:00Z"}),
        json!({"role":"model","text":"Counting.","finishReason":"STOP"}),
    ];
    let prompt = |chunks: &[serde_json::Value]| {
        serde_json::to_vec(&json!({
            "chunkedPrompt":{"chunks":chunks},
            "runSettings":{"model":"models/gemini-example"}
        }))
        .unwrap()
    };
    // The copy was taken after a later turn the collector never saw: a
    // code run named by its chunk, answered in the same chunk.
    let mut later = chunks.clone();
    later.push(json!({"id":"run","role":"model",
        "executableCode":{"language":"PYTHON","code":"print(1)"},
        "codeExecutionResult":{"outcome":"OUTCOME_OK","output":"1"}}));
    for drive_first in [true, false] {
        let w = ClaudeHome::new();
        let spool = w.config(8).spool_dir("ai-studio");
        fs::create_dir_all(&spool).unwrap();
        let takeout = w.dir.path().join("Takeout");
        let copy = takeout.join("Drive/Google AI Studio/Count");
        fs::create_dir_all(copy.parent().unwrap()).unwrap();
        fs::write(&copy, prompt(&later)).unwrap();
        let (mut e, lock) = engine(&w, 8);
        let drive = |e: &mut Engine| {
            fs::write(spool.join("drive-id.json"), prompt(&chunks)).unwrap();
            let pass = e.run_until_idle().unwrap();
            assert!(pass.errors.is_empty(), "{:?}", pass.errors);
        };
        if drive_first {
            drive(&mut e);
        }
        let report = e.import(std::slice::from_ref(&takeout)).unwrap();
        assert!(report.work.errors.is_empty(), "{report:?}");
        if !drive_first {
            drive(&mut e);
        }
        drop(e);
        drop(lock);
        for rebuild in [false, true] {
            if rebuild {
                polylogue_testkit::delete_index(&w.root);
                let (mut e, lock) = engine(&w, 8);
                let pass = e.run_until_idle().unwrap();
                assert!(pass.errors.is_empty(), "{:?}", pass.errors);
                drop(e);
                drop(lock);
            }
            // The call is named after the message it is in, as the message
            // is in the Drive session (`<length>:<session>#id:<length>:<id>`).
            assert_eq!(
                ai_studio_rows(&w)["calls"],
                json!([{"session":"ai-studio:drive-id","call_id":"8:drive-id#id:3:run:code1","answered":1}]),
                "drive first {drive_first}, rebuild {rebuild}"
            );
        }
    }
}

#[test]
fn takeout_attachment_evidence_uses_only_original_member_bytes_after_rebuild() {
    use polylogue_model::{BlobHash, Block, SessionId};
    use polylogue_store::assets::AttachmentState;
    use std::io::Write;

    let w = ClaudeHome::new();
    let original = w.dir.path().join("original.zip");
    let unrelated = w.dir.path().join("unrelated.zip");
    let evidence = w
        .dir
        .path()
        .join(polylogue_sources::ai_studio::assets::FILE);
    let second_dir = w.dir.path().join("second");
    fs::create_dir(&second_dir).unwrap();
    let second_evidence = second_dir.join(polylogue_sources::ai_studio::assets::FILE);
    // An attachment can itself be a ZIP. Keep its whole body so the
    // attachment opens the uploaded file, not the inner ZIP's members.
    let mut attachment = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    attachment
        .start_file("asset.txt", zip::write::SimpleFileOptions::default())
        .unwrap();
    attachment.write_all(b"synthetic attachment bytes").unwrap();
    let bytes = attachment.finish().unwrap().into_inner();
    let body = bytes.as_slice();
    let elsewhere = b"synthetic bytes stored only in a different archive";
    let write_takeout = |path: &Path, prompt: &str, members: &[(&str, &[u8])]| {
        let mut zip = zip::ZipWriter::new(fs::File::create(path).unwrap());
        let options = zip::write::SimpleFileOptions::default();
        let at = |name: &str| format!("Takeout/Drive/Google AI Studio/{name}");
        zip.start_file(at("Prompt"), options).unwrap();
        zip.write_all(
            &serde_json::to_vec(&json!({
                "chunkedPrompt":{"chunks":[
                    {"role":"user","text":prompt,"driveDocument":{"id":"file-exact"}},
                    {"role":"user","text":"Another file","driveDocument":{"id":"file-missing"}}
                ]}
            }))
            .unwrap(),
        )
        .unwrap();
        for (name, bytes) in members {
            zip.start_file(at(name), options).unwrap();
            zip.write_all(bytes).unwrap();
        }
        zip.finish().unwrap();
    };
    write_takeout(
        &original,
        "Original prompt",
        &[
            ("arbitrary.zip", body),
            ("copy.zip", body),
            ("file-exact.dat", b"filename decoy"),
            ("other/file-exact.dat", b"another filename decoy"),
        ],
    );
    let hash = BlobHash::of(body);
    let elsewhere_hash = BlobHash::of(elsewhere);
    let container = BlobHash::of(&fs::read(&original).unwrap());
    let original_evidence = format!(
        "{}\n{}\n{}\n",
        json!({"ai_studio_drive_assets":{"container":container}}),
        json!({"id":"file-exact","blob":hash,"size":body.len()}),
        json!({"id":"file-missing","blob":elsewhere_hash,"size":elsewhere.len()})
    );
    let wrong_evidence = format!(
        "{}\n{}\n",
        json!({"ai_studio_drive_assets":{"container":container}}),
        json!({"id":"file-missing","blob":hash,"size":body.len()})
    );
    let evidence_copy = format!("copy/{}", polylogue_sources::ai_studio::assets::FILE);
    write_takeout(
        &unrelated,
        "Unrelated prompt",
        &[
            ("also.bin", body),
            ("other.bin", elsewhere),
            (
                polylogue_sources::ai_studio::assets::FILE,
                wrong_evidence.as_bytes(),
            ),
            (&evidence_copy, original_evidence.as_bytes()),
        ],
    );
    fs::write(&evidence, original_evidence).unwrap();
    let second_container = BlobHash::of(&fs::read(&unrelated).unwrap());
    fs::write(
        &second_evidence,
        format!(
            "{}\n{}\n",
            json!({"ai_studio_drive_assets":{"container":second_container}}),
            json!({"id":"file-exact","blob":elsewhere_hash,"size":elsewhere.len()})
        ),
    )
    .unwrap();

    let verify = |engine: &Engine, original_available: bool, second_available: bool| {
        let reader = engine.reads.reader().unwrap();
        let sessions = reader.query("SELECT id FROM session", &[]).unwrap();
        assert_eq!(sessions.len(), 2, "{sessions:?}");
        let mut selected = None;
        for row in sessions {
            let sid = SessionId::parse(row["id"].as_str().unwrap()).unwrap();
            let messages = reader.messages(&sid, false).unwrap();
            let intended = messages[0].text() == "Original prompt";
            if intended {
                selected = Some(sid);
            }
            for message in messages {
                let (block, source) = message
                    .blocks
                    .iter()
                    .enumerate()
                    .find_map(|(i, block)| match block {
                        Block::File(attachment) => Some((i, attachment)),
                        _ => None,
                    })
                    .unwrap();
                let resolved = reader.attachment(&message.id, block, 0).unwrap();
                let (available, expected_hash, expected_bytes, expected_members) = if intended {
                    (original_available, hash, body, 2)
                } else {
                    (second_available, elsewhere_hash, elsewhere.as_slice(), 1)
                };
                if available && source.source_id.as_deref() == Some("file-exact") {
                    assert_eq!(resolved.state, AttachmentState::Available);
                    assert_eq!(resolved.matches.len(), 1);
                    assert_eq!(resolved.matches[0].blob, Some(expected_hash));
                    assert_eq!(resolved.matches[0].members.len(), expected_members);
                    assert!(resolved.matches[0].names.is_empty());
                    assert_eq!(
                        reader
                            .attachment_range(&resolved.matches[0], 0..expected_bytes.len() as u64)
                            .unwrap(),
                        expected_bytes
                    );
                    assert_eq!(resolved.source.blob, None);
                    let row = reader
                        .query(
                            "SELECT lower(hex(version_hash)) AS version FROM message WHERE id=?1",
                            &[polylogue_store::read::SqlValue::Text(
                                message.id.to_string(),
                            )],
                        )
                        .unwrap()
                        .pop()
                        .unwrap();
                    let version = serde_json::from_value(row["version"].clone()).unwrap();
                    let bindings = reader
                        .current_attachment_bindings(
                            &message.id,
                            version,
                            &[polylogue_model::attachment_binding::AttachmentSlot {
                                block: block as u64,
                                attachment: 0,
                                source_id: "file-exact".into(),
                                size: None,
                            }],
                        )
                        .unwrap();
                    assert_eq!(bindings[0].candidates[0].hash, expected_hash);
                } else {
                    assert_eq!(resolved.state, AttachmentState::Unavailable);
                    assert!(resolved.matches.is_empty());
                }
            }
        }
        reader
            .session_attachment_version(&selected.unwrap())
            .unwrap()
    };

    {
        let (mut engine, _lock) = engine(&w, 4);
        let report = engine
            .import(&[original.clone(), unrelated.clone()])
            .unwrap();
        assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
        let before = verify(&engine, false, false);
        let report = engine.import(std::slice::from_ref(&evidence)).unwrap();
        assert!(report.refused.is_empty(), "{:?}", report.refused);
        assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
        assert_ne!(verify(&engine, true, false), before);
        let report = engine
            .import(std::slice::from_ref(&second_evidence))
            .unwrap();
        assert!(report.refused.is_empty(), "{:?}", report.refused);
        assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
        verify(&engine, true, true);
    }
    for path in [original, unrelated, evidence, second_evidence] {
        fs::remove_file(path).unwrap();
    }
    polylogue_testkit::delete_index(&w.root);
    let (mut engine, _lock) = engine(&w, 4);
    let pass = engine.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    verify(&engine, true, true);
}

#[test]
fn watched_drive_assets_follow_the_shown_prompt_bytes_after_spool_removal() {
    use polylogue_model::{BlobHash, Block, SessionId};
    use polylogue_sources::ai_studio::drive_attachments::{AssetBody, PromptBody};
    use polylogue_store::assets::AttachmentState;

    let w = ClaudeHome::new();
    let spool = w.home.join(".local/state/polylogue/drive/ai-studio");
    fs::create_dir_all(&spool).unwrap();
    let prompt_path = spool.join("prompt.json");
    let prompt = |text| {
        serde_json::to_vec(&json!({
        "chunkedPrompt": {"chunks":[{"role":"user", "text":text, "driveDocument":{"id":"attachment"}}]}
    })).unwrap()
    };
    let first = prompt("First version");
    let second = prompt("Second version");
    let publish = |prompt: &[u8], revision: &str, bytes: &[u8], version: &str| {
        let path = AssetBody {
            prompt: PromptBody {
                id: "prompt".into(),
                revision: revision.into(),
                hash: BlobHash::of(prompt),
                size: prompt.len() as u64,
            },
            id: "attachment".into(),
            version: version.into(),
            mime: "application/octet-stream".into(),
            hash: BlobHash::of(bytes),
            size: bytes.len() as u64,
        }
        .path(&spool);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, bytes).unwrap();
        path
    };
    let session = SessionId::parse("ai-studio:prompt").unwrap();
    let check = |engine: &Engine, state: AttachmentState, bytes: Option<&[u8]>| {
        let reader = engine.reads.reader().unwrap();
        let messages = reader.messages(&session, false).unwrap();
        assert_eq!(messages.len(), 1);
        let message = &messages[0];
        let block = message
            .blocks
            .iter()
            .position(|block| matches!(block, Block::File(_)))
            .unwrap();
        let resolved = reader.attachment(&message.id, block, 0).unwrap();
        assert_eq!(resolved.state, state);
        if let Some(bytes) = bytes {
            assert_eq!(resolved.matches.len(), 1);
            let matched = &resolved.matches[0];
            assert_eq!(
                reader
                    .attachment_range(matched, 0..bytes.len() as u64)
                    .unwrap(),
                bytes
            );
        }
        reader.session_attachment_version(&session).unwrap()
    };

    fs::write(&prompt_path, &first).unwrap();
    let first_asset = publish(&first, "r1", b"first original bytes", "a1");
    {
        let (mut e, _lock) = engine(&w, 1024);
        let pass = e.run_until_idle().unwrap();
        assert!(pass.errors.is_empty(), "{:?}", pass.errors);
        let first_version = check(
            &e,
            AttachmentState::Available,
            Some(b"first original bytes"),
        );
        assert!(first_version.is_some());
        fs::remove_file(first_asset).unwrap();
        fs::write(&prompt_path, &second).unwrap();
        e.run_until_idle().unwrap();
        check(&e, AttachmentState::Unknown, None);
        let second_asset = publish(&second, "r2", b"second original bytes", "a2");
        e.run_until_idle().unwrap();
        assert_ne!(
            check(
                &e,
                AttachmentState::Available,
                Some(b"second original bytes")
            ),
            first_version
        );
        fs::remove_file(second_asset).unwrap();
        let conflicting = publish(&second, "different-revision", b"other original bytes", "a3");
        e.run_until_idle().unwrap();
        check(&e, AttachmentState::Ambiguous, None);
        fs::remove_file(conflicting).unwrap();
    }
    fs::remove_file(prompt_path).unwrap();
    polylogue_testkit::delete_index(&w.root);
    let (mut e, _lock) = engine(&w, 1024);
    let pass = e.run_until_idle().unwrap();
    assert!(pass.errors.is_empty(), "{:?}", pass.errors);
    check(&e, AttachmentState::Ambiguous, None);
}
