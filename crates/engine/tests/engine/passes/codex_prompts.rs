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
