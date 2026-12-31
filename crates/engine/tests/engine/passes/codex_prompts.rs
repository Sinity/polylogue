use super::*;
use polylogue_model::Block;
use serde_json::json;
use std::io::Write as _;

#[test]
fn an_appended_codex_prompt_mirror_keeps_its_occurrence_and_rebuilds_identically() {
    let home = ClaudeHome::new();
    let dir = home.home.join(".codex/sessions/2026/03/01");
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("rollout-2026-03-01T10-00-00-mirrored-prompt.jsonl");
    let header = json!({"type": "session_meta", "payload": {"id": "mirrored-prompt"}});
    let event = json!({"type": "event_msg", "payload": {
        "type": "user_message", "message": "image probe", "images": [],
    }});
    let separator = json!({"type": "turn_context", "payload": {"model": "gpt-5"}});
    let item = json!({"type": "response_item", "payload": {
        "type": "message", "role": "user",
        "content": [
            {"type": "input_text", "text": "image probe"},
            {"type": "input_image", "image_url": concat!(
                "data:image/png;base64,",
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2ioAAAAASUVORK5CYII="
            )},
        ],
    }});
    let session = SessionId::parse("codex:mirrored-prompt").unwrap();
    let pass = |engine: &mut Engine| {
        let result = engine.run_until_idle().unwrap();
        assert!(result.errors.is_empty(), "{result:?}");
    };
    let read = || home.read(|reader| reader.messages(&session, false));
    {
        let mut file = fs::File::create(path).unwrap();
        writeln!(file, "{header}\n{event}\n{separator}\n{event}").unwrap();
        let (mut engine, _lock) = home.engine(1 << 20);
        pass(&mut engine);
        let early = read();
        assert_eq!(early.len(), 2);
        assert!(early.iter().all(|m| m.blocks.len() == 1));

        writeln!(file, "{item}\n{event}").unwrap();
        pass(&mut engine);
        let appended = read();
        assert_eq!(appended.len(), 3);
        assert_eq!(appended[0], early[0]);
        assert_eq!(appended[1].id, early[1].id);
        assert!(appended[2].id.native().as_str().ends_with("-2"));
        assert_eq!(appended[2].blocks, early[0].blocks);
        assert!(matches!(
            appended[1].blocks.as_slice(),
            [Block::Text { text }, Block::Image(image)]
                if text == "image probe" && image.size == Some(68)
        ));
        home.read(|reader| {
            let attachment = reader.attachment(&appended[1].id, 1, 0)?;
            let hash = attachment.inline_blob().expect("the mirror's stored bytes");
            reader
                .blob_reader()?
                .verify_plain::<polylogue_store::StoreError>(
                    &hashed_blobs::Hash(hash.0),
                    68,
                    |_| reader.check(),
                )?;
            Ok(())
        });

        drop(engine);
        drop(_lock);
        delete_index(&home.root);
        let (mut engine, _lock) = home.engine(1 << 20);
        engine.config.captures = false;
        pass(&mut engine);
        assert_eq!(read(), appended);
    }
}

#[test]
fn codex_delivery_changes_only_the_completed_submission_across_reopen_and_rebuild() {
    use polylogue_model::{PromptKind, WrittenBy};
    let home = ClaudeHome::new();
    let dir = home.home.join(".codex/sessions/2026/03/01");
    fs::create_dir_all(&dir).unwrap();
    let mut file = fs::File::create(dir.join("rollout-2026-03-01T10-00-00-inbox.jsonl")).unwrap();
    let session = SessionId::parse("codex:inbox").unwrap();
    let header = json!({"type":"session_meta","payload":{"id":"inbox","source":"cli"}});
    let text = "Message from agent:codex:peer (delivery:note-0, annotation:note):\nPlease review.";
    let prompt = |id: &str| {
        json!({"type":"response_item","payload":{
        "type":"message","role":"user","id":id,
        "internal_chat_message_metadata_passthrough":{"turn_id":"turn","content_item_kinds":["user.text"]},
        "content":[{"type":"input_text","text":text}]}})
    };
    let completion = |id: &str| {
        json!({"type":"event_msg","payload":{
        "type":"item_completed","thread_id":"inbox","turn_id":"turn",
        "item":{"type":"UserMessage","id":"different-item","client_id":id,
        "content":[{"type":"text","text":text}]},"completed_at_ms":42}})
    };
    writeln!(
        file,
        "{header}\n{}\n{}\n{}",
        prompt("paste"),
        completion("manual"),
        prompt("queued")
    )
    .unwrap();
    let read = |capture, sends: u64| {
        let (mut engine, _lock) = home.engine(1 << 20);
        engine.config.captures = capture;
        let result = engine.run_until_idle().unwrap();
        assert!(result.errors.is_empty(), "{result:?}");
        home.read(|reader| {
            let counts = reader.query(
                "SELECT message_count,human_prompt_count FROM session WHERE id='codex:inbox'",
                &[],
            )?;
            assert_eq!(
                counts,
                [json!({"message_count":2,"human_prompt_count":0})]
            );
            assert_eq!(reader.query("SELECT count(*) AS n FROM session_link WHERE reason='send' AND parent_id='codex:peer' AND child_id='codex:inbox'", &[])?, [json!({"n":sends})]);
            reader.messages(&session, false)
        })
    };
    let early = read(true, 0);
    assert_eq!(early.len(), 2);
    assert!(early.iter().all(|m| WrittenBy::of(m) == WrittenBy::Unknown));
    writeln!(file, "{}", completion("note-0")).unwrap();
    let after = read(true, 1);
    assert_eq!(after.len(), 2);
    assert_eq!(after[0], early[0]);
    assert_eq!(after[1].id, early[1].id);
    assert_eq!(after[1].prompt_kind, Some(PromptKind::Model));
    assert_eq!(after[1].attrs["delivery_id"], "note-0");
    assert_eq!(
        after.iter().map(WrittenBy::of).collect::<Vec<_>>(),
        [WrittenBy::Unknown, WrittenBy::Model]
    );
    delete_index(&home.root);
    assert_eq!(read(false, 1), after);
}

/// A new Codex parser version reads again only the files whose prompts it
/// can read otherwise, and leaves the index a build from empty gives.
#[test]
fn a_narrow_parser_change_reads_again_only_the_files_it_can_change() {
    let home = ClaudeHome::new();
    let dir = home.home.join(".codex/sessions/2026/03/01");
    fs::create_dir_all(&dir).unwrap();
    let write = |id: &str, text: &str| {
        let path = dir.join(format!("rollout-2026-03-01T10-00-00-{id}.jsonl"));
        let records = [
            json!({"type":"session_meta","payload":{"id":id,"source":"cli"}}),
            json!({"type":"response_item","payload":{"type":"message","role":"user","id":"prompt",
                "internal_chat_message_metadata_passthrough":{"turn_id":"turn"},
                "content":[{"type":"input_text","text":text}]}}),
            json!({"type":"event_msg","payload":{"type":"item_completed","thread_id":id,
                "turn_id":"turn","item":{"type":"UserMessage","client_id":"note-0",
                "content":[{"type":"text","text":text,"text_elements":[]}]}}}),
        ];
        let lines: String = records.iter().map(|record| format!("{record}\n")).collect();
        fs::write(&path, &lines).unwrap();
        lines.len() as u64
    };
    write("plain", "Please review the parser.");
    write(
        "quoting",
        "What does this mean?\nMessage from agent:codex:peer (delivery:note-0, annotation:note):",
    );
    let delivered = write(
        "delivered",
        "Message from agent:codex:peer (delivery:note-0, annotation:note):\nPlease review.",
    );
    let pass = |engine: &mut Engine| {
        let result = engine.run_until_idle().unwrap();
        assert!(result.errors.is_empty(), "{result:?}");
        engine.writer().flush().unwrap();
        result.bytes_read
    };
    {
        let (mut engine, _lock) = home.engine(1 << 20);
        pass(&mut engine);
    }
    {
        let (archive, _lock) = Archive::open_or_create(&home.root).unwrap();
        polylogue_store::fixture::parse_before_narrow_change(&archive, "codex").unwrap();
    }
    {
        let (mut engine, _lock) = home.engine(1 << 20);
        assert_eq!(pass(&mut engine), delivered);
        assert_eq!(pass(&mut engine), 0);
    }
    let fresh = tempfile::tempdir().unwrap();
    {
        let (archive, _lock) = Archive::open_or_create(fresh.path()).unwrap();
        let mut engine = Engine::new(home.config(1 << 20), archive).unwrap();
        pass(&mut engine);
    }
    let differences = polylogue_store::index_rows::compare(
        &home.index_db(),
        &fresh.path().join("index/index.db"),
        5,
    )
    .unwrap()
    .differences;
    assert!(differences.is_empty(), "{differences:?}");
}
