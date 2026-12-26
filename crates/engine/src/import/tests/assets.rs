use super::*;
use polylogue_testkit::ClaudeHome;

fn conversation() -> Vec<u8> {
    conversation_with("asset-session", "asset-message", "file-Native")
}

fn conversation_with(session: &str, message: &str, file: &str) -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!([{
        "id":session, "title":"Attachment example", "mapping": {
            "node": {"id":"node","parent":null,"children":[],"message":{
                "id":message,"author":{"role":"user"},"create_time":1700000000,
                "content":{"content_type":"multimodal_text","parts":[{
                    "content_type":"image_asset_pointer","asset_pointer":format!("file-service://{file}")
                }]},"metadata":{}
            }}
        },"current_node":"node"
    }])).unwrap()
}

fn message_id() -> polylogue_model::MessageId {
    polylogue_model::MessageId::parse("chatgpt:asset-message").unwrap()
}

#[test]
fn admitted_package_resolves_sidecars_in_an_already_caught_up_index() {
    let w = ClaudeHome::new();
    let package = |directory: &str, attachment_name: &str| {
        let directory = w.dir.path().join(directory);
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join("conversations.json"), conversation()).unwrap();
        std::fs::write(directory.join("file-Native.dat"), b"native bytes").unwrap();
        std::fs::write(
            directory.join("conversation_asset_file_names.json"),
            serde_json::to_vec(&serde_json::json!({"file-Native.dat":attachment_name})).unwrap(),
        )
        .unwrap();
        directory
    };
    let (mut engine, _lock) = engine(&w, 1024);
    let first = engine.import(&[package("first", "first.png")]).unwrap();
    assert_eq!(first.readable, Readable::Now);
    engine.run_until_idle().unwrap();

    let mut accepted = engine
        .file_import()
        .accept(
            &[package("second", "named.png")],
            &ImportOptions::default(),
            || Ok(()),
            |group| {
                engine.received_files(group);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(
        accepted
            .report
            .members
            .iter()
            .filter(|member| member.accepted.is_some())
            .count(),
        3
    );
    assert_eq!(accepted.report.already_stored.len(), 2);
    // The index has taken in the archive commit and has a current parse of
    // the same transcript. This import's attachment namespace is still new.
    engine
        .writer
        .followed(accepted.report.position, None)
        .unwrap();
    assert!(!accepted.observe(&engine.reads.reader().unwrap()).unwrap());
    assert_eq!(accepted.report.packages[0].sessions, 1);
    assert!(matches!(
        &accepted.report.readable,
        Readable::Incomplete { .. }
    ));
    let mut work = Report::default();
    let through = accepted.report.position.inputs;
    engine
        .drive_catch_up(
            &mut work,
            Some(Instant::now() + Duration::from_secs(10)),
            |engine| Ok(engine.catch_up.caught_up(through)),
        )
        .unwrap();
    engine.flush(&mut work).unwrap();
    engine.writer.summarize().unwrap();
    assert!(work.errors.is_empty(), "{work:?}");

    let reader = engine.reads.reader().unwrap();
    assert!(accepted.observe(&reader).unwrap());
    assert_eq!(accepted.into_report().readable, Readable::Now);
    let resolution = reader.attachment(&message_id(), 0, 0).unwrap();
    assert_eq!(
        resolution.state,
        polylogue_store::assets::AttachmentState::Available
    );
    assert!(
        resolution.matches[0]
            .names
            .iter()
            .any(|name| name == "named.png")
    );
    assert_eq!(
        resolution.matches[0].blob,
        Some(polylogue_model::BlobHash::of(b"native bytes"))
    );
}

#[test]
fn source_scoped_assets_survive_provider_removal_and_rebuild_without_changing_messages() {
    let w = ClaudeHome::new();
    let directory = w.dir.path().join("account");
    std::fs::create_dir_all(&directory).unwrap();
    std::fs::write(directory.join("conversations.json"), conversation()).unwrap();
    std::fs::write(directory.join("file-Native.dat"), b"native bytes").unwrap();
    std::fs::write(directory.join("notes-file-Native.dat"), b"decoy bytes").unwrap();
    std::fs::write(directory.join("named.png"), b"basename decoy").unwrap();
    std::fs::write(
        directory.join("conversation_asset_file_names.json"),
        br#"{"file-Native.dat":"named.png"}"#,
    )
    .unwrap();
    let mut previous = None;
    for rebuild in [false, true] {
        if rebuild {
            std::fs::remove_dir_all(&directory).unwrap();
            polylogue_testkit::delete_index(&w.root);
        }
        let (mut engine, _lock) = engine(&w, 1024);
        let errors = if rebuild {
            engine.run_until_idle().unwrap().errors
        } else {
            engine
                .import(std::slice::from_ref(&directory))
                .unwrap()
                .work
                .errors
        };
        assert!(errors.is_empty(), "{errors:?}");
        let reader = engine.reads.reader().unwrap();
        let resolution = reader.attachment(&message_id(), 0, 0).unwrap();
        assert_eq!(
            resolution.state,
            polylogue_store::assets::AttachmentState::Available
        );
        assert_eq!(resolution.matches.len(), 1);
        assert_eq!(resolution.matches[0].names, ["named.png"]);
        assert_eq!(
            resolution.matches[0].blob,
            Some(polylogue_model::BlobHash::of(b"native bytes"))
        );
        assert_eq!(
            resolution.source.blob, None,
            "source Attachment must remain unchanged"
        );
        let hash = reader
            .query(
                "SELECT hex(p.hash) AS hash FROM message m
                 JOIN message_parse p ON p.pk=m.statement_pk WHERE m.id='chatgpt:asset-message'",
                &[],
            )
            .unwrap();
        if let Some(previous) = &previous {
            assert_eq!(previous, &hash);
        } else {
            previous = Some(hash);
        }
    }
}

#[test]
fn identical_conversations_in_conflicting_imports_do_not_pick_an_asset() {
    let w = ClaudeHome::new();
    let (mut engine, _lock) = engine(&w, 1024);
    for (directory, bytes) in [("one", b"first".as_slice()), ("two", b"second".as_slice())] {
        let directory = w.dir.path().join(directory);
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join("conversations.json"), conversation()).unwrap();
        std::fs::write(directory.join("file-Native.dat"), bytes).unwrap();
        let report = engine.import(&[directory]).unwrap();
        assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
    }
    let reader = engine.reads.reader().unwrap();
    let resolution = reader.attachment(&message_id(), 0, 0).unwrap();
    assert_eq!(
        resolution.state,
        polylogue_store::assets::AttachmentState::Ambiguous
    );
    assert_eq!(resolution.matches.len(), 2);
    assert_eq!(w.count("SELECT count(*) AS n FROM message"), 1);
}

#[test]
fn same_chatgpt_export_member_must_match_the_declared_attachment_size() {
    use polylogue_store::assets::AttachmentState;

    for (size, state) in [
        (Some(10), AttachmentState::Unavailable),
        (Some(3), AttachmentState::Available),
        (None, AttachmentState::Available),
    ] {
        let w = ClaudeHome::new();
        let directory = w.dir.path().join("export");
        std::fs::create_dir(&directory).unwrap();
        let mut data: serde_json::Value = serde_json::from_slice(&conversation()).unwrap();
        if let Some(size) = size {
            data[0]["mapping"]["node"]["message"]["content"]["parts"][0]["size_bytes"] =
                size.into();
        }
        std::fs::write(
            directory.join("conversations.json"),
            serde_json::to_vec(&data).unwrap(),
        )
        .unwrap();
        std::fs::write(directory.join("file-Native.dat"), b"abc").unwrap();
        let (mut engine, _lock) = engine(&w, 1024);
        let report = engine.import(&[directory]).unwrap();
        assert!(report.refused.is_empty(), "{report:?}");
        assert!(report.work.errors.is_empty(), "{report:?}");

        let reader = engine.reads.reader().unwrap();
        let id = message_id();
        let resolution = reader.attachment(&id, 0, 0).unwrap();
        assert_eq!(resolution.source.size, size);
        assert_eq!(resolution.state, state);
        if let Some(asset) = resolution.matches.first() {
            assert_eq!(
                reader.attachment_range(asset, 0..asset.size).unwrap(),
                b"abc"
            );
        } else {
            assert_eq!(state, AttachmentState::Unavailable);
        }
        let (message, shown) = reader.message_with_block_selection(&id).unwrap().unwrap();
        let export = reader
            .export_attachments(&message, shown.source_version, &shown.block_ordinals)
            .unwrap();
        assert_eq!(export.slots[&(0, 0)].binding, resolution.binding);
        assert_eq!(
            export.bodies.len(),
            usize::from(state == AttachmentState::Available)
        );
        let bindings = export.bindings;
        let [binding] = bindings.as_slice() else {
            panic!("expected one attachment namespace: {bindings:?}");
        };
        assert_eq!(
            binding.candidates.len(),
            usize::from(state == AttachmentState::Available)
        );
    }
}

#[test]
fn chatgpt_attachment_uses_only_compatible_current_export_sources() {
    use polylogue_store::assets::AttachmentState;

    let w = ClaudeHome::new();
    let (mut engine, _lock) = engine(&w, 1024);
    let package = |name: &str, session: &str, updated: u64, body: Option<&[u8]>| {
        let directory = w.dir.path().join(name);
        std::fs::create_dir(&directory).unwrap();
        let mut data: serde_json::Value =
            serde_json::from_slice(&conversation_with(session, "asset-message", "file-Native"))
                .unwrap();
        data[0]["update_time"] = updated.into();
        let raw = serde_json::to_vec(&data).unwrap();
        std::fs::write(directory.join("conversations.json"), &raw).unwrap();
        if let Some(body) = body {
            std::fs::write(directory.join("file-Native.dat"), body).unwrap();
        }
        (directory, blake3::hash(&raw).to_hex().to_string())
    };
    let (chosen, chosen_input) = package("new", "asset-session", 1_700_000_300, None);
    let (unrelated, _) = package(
        "other-conversation",
        "other-session",
        1_700_000_100,
        Some(b"must not be read"),
    );
    let report = engine.import(&[chosen, unrelated]).unwrap();
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
    assert_eq!(
        engine
            .reads
            .reader()
            .unwrap()
            .attachment(&message_id(), 0, 0)
            .unwrap()
            .state,
        AttachmentState::Unavailable
    );

    let bytes = b"earlier package bytes";
    let (compatible, _) = package("old", "asset-session", 1_700_000_200, Some(bytes));
    let report = engine.import(&[compatible]).unwrap();
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
    assert_eq!(
        w.count(&format!(
            "SELECT count(*) AS n FROM message m JOIN message_parse p ON p.pk=m.statement_pk
             JOIN input_key i ON i.pk=p.input_pk
             WHERE m.id='chatgpt:asset-message' AND i.id='{chosen_input}'"
        )),
        1,
        "the newer statement still supplies the shown message"
    );
    {
        let reader = engine.reads.reader().unwrap();
        let resolution = reader.attachment(&message_id(), 0, 0).unwrap();
        let [asset] = resolution.matches.as_slice() else {
            panic!("expected one compatible asset: {resolution:?}");
        };
        assert_eq!(resolution.state, AttachmentState::Available);
        assert_eq!(
            reader.attachment_range(asset, 0..asset.size).unwrap(),
            bytes
        );
        // An agreeing export can supply bytes locally without turning its
        // unrelated receiving namespace into a claim of the selected input.
        let (message, shown) = reader
            .message_with_block_selection(&message_id())
            .unwrap()
            .unwrap();
        let export = reader
            .export_attachments(&message, shown.source_version, &shown.block_ordinals)
            .unwrap();
        assert_eq!(export.slots[&(0, 0)].binding, resolution.binding);
        assert!(export.bodies.is_empty());
        assert_eq!(export.bindings.len(), 1);
        assert!(export.bindings[0].candidates.is_empty());
    }

    let (conflict, _) = package(
        "conflicting-old",
        "asset-session",
        1_700_000_250,
        Some(b"different archive bytes"),
    );
    let report = engine.import(&[conflict]).unwrap();
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
    let reader = engine.reads.reader().unwrap();
    let resolution = reader.attachment(&message_id(), 0, 0).unwrap();
    assert_eq!(resolution.state, AttachmentState::Ambiguous);
    assert_eq!(
        resolution
            .matches
            .iter()
            .map(|asset| asset.blob.unwrap().to_string())
            .collect::<std::collections::BTreeSet<_>>(),
        [bytes.as_slice(), b"different archive bytes"]
            .into_iter()
            .map(|body| polylogue_model::BlobHash::of(body).to_string())
            .collect::<std::collections::BTreeSet<_>>()
    );
}

#[test]
fn directory_import_keeps_attachment_bytes_after_the_source_file_is_removed() {
    let w = ClaudeHome::new();
    let directory = w.dir.path().join("account-export");
    std::fs::create_dir_all(&directory).unwrap();
    let bytes = b"synthetic stored attachment\0\xff";
    let path = directory.join("file-native.dat");
    std::fs::write(&path, bytes).unwrap();
    std::fs::write(directory.join("conversations.json"), conversation()).unwrap();
    let (mut engine, _lock) = engine(&w, 1024);
    let report = engine.import(&[directory]).unwrap();
    assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
    std::fs::remove_file(&path).unwrap();
    let reader = engine.reads.reader().unwrap();
    let id = blake3::hash(bytes).to_hex().to_string();
    let progress = reader.latest_chain(&id).unwrap();
    assert!(
        progress.is_some(),
        "directory attachment bytes were not stored"
    );
    let progress = progress.unwrap();
    assert_eq!(
        reader
            .stored_range(&id, progress.chain, 0, progress.stored, &engine.blobs)
            .unwrap(),
        bytes
    );
}

#[test]
fn duplicate_zip_member_content_keeps_each_member_association() {
    use std::io::Write;
    let w = ClaudeHome::new();
    let path = w.dir.path().join("export.zip");
    let mut zip = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
    for name in ["file-first.dat", "file-second.dat"] {
        zip.start_file(name, zip::write::SimpleFileOptions::default())
            .unwrap();
        zip.write_all(b"same stored bytes").unwrap();
    }
    zip.start_file(
        "conversations.json",
        zip::write::SimpleFileOptions::default(),
    )
    .unwrap();
    zip.write_all(&conversation()).unwrap();
    zip.finish().unwrap();
    let (mut engine, _lock) = engine(&w, 1024);
    let report = engine.import(&[path]).unwrap();
    assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
    // Two inputs (the equal attachments share one), one observation per
    // member, and the ZIP's three members recorded; the ZIP is no input.
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.input"), 2);
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.observation"), 3);
    assert_eq!(
        w.count("SELECT count(*) AS n FROM inputs.container_member"),
        3
    );
    // Each member keeps its own zip index and name, though two share bytes.
    for (index, name) in [
        (0, "file-first.dat"),
        (1, "file-second.dat"),
        (2, "conversations.json"),
    ] {
        assert_eq!(
            w.count(&format!(
                "SELECT count(*) AS n FROM inputs.container_member \
                 WHERE position = {index} AND path_bytes = CAST('{name}' AS BLOB)"
            )),
            1,
            "{name}"
        );
    }
}

#[test]
fn sharded_export_keeps_an_archive_attachment_without_importing_its_contents() {
    use std::io::Write;

    let w = ClaudeHome::new();
    let export = w.dir.path().join("export.zip");
    let attachment = "file_Native-example.tar.zst";
    let first = conversation_with("asset-session", "asset-message", "file_Native");
    let second = conversation_with("other-session", "other-message", "file_Other");
    let inside = conversation_with("nested-session", "nested-message", "file_Inside");
    let mut tar = tar::Builder::new(Vec::new());
    for (name, bytes) in [
        ("generated/table.csv", b"x,y\n1,2\n".as_slice()),
        ("other/conversations.json", inside.as_slice()),
    ] {
        let mut header = tar::Header::new_gnu();
        header.set_size(bytes.len() as u64);
        header.set_mode(0o600);
        header.set_cksum();
        tar.append_data(&mut header, name, bytes).unwrap();
    }
    let bytes = zstd::stream::encode_all(tar.into_inner().unwrap().as_slice(), 1).unwrap();
    let mut zip = zip::ZipWriter::new(std::fs::File::create(&export).unwrap());
    for (name, body) in [
        (attachment, bytes.as_slice()),
        ("conversations-000.json", first.as_slice()),
        ("conversations-001.json", second.as_slice()),
    ] {
        zip.start_file(name, zip::write::SimpleFileOptions::default())
            .unwrap();
        zip.write_all(body).unwrap();
    }
    zip.finish().unwrap();

    let (mut engine, _lock) = engine(&w, 1024);
    let report = engine.import(std::slice::from_ref(&export)).unwrap();
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
    assert_eq!(report.members.len(), 3);
    assert_eq!(w.count("SELECT count(*) AS n FROM message"), 2);
    let retry = engine.import(&[export]).unwrap();
    assert!(retry.refused.is_empty(), "{:?}", retry.refused);
    assert!(retry.imported.is_empty());
    assert_eq!(retry.already_stored.len(), 3);
    assert_eq!(w.count("SELECT count(*) AS n FROM message"), 2);

    let reader = engine.reads.reader().unwrap();
    let resolution = reader.attachment(&message_id(), 0, 0).unwrap();
    assert_eq!(
        resolution.state,
        polylogue_store::assets::AttachmentState::Available
    );
    assert_eq!(resolution.matches.len(), 1);
    let hash = resolution.matches[0].blob.unwrap();
    let input = hash.to_string();
    let progress = reader.latest_chain(&input).unwrap().unwrap();
    assert_eq!(
        reader
            .stored_range(&input, progress.chain, 0, progress.stored, &engine.blobs)
            .unwrap(),
        bytes
    );
    drop(reader);

    let path = w.dir.path().join(attachment);
    std::fs::write(&path, bytes).unwrap();
    let explicit = engine.import(&[path]).unwrap();
    assert_eq!(explicit.refused.len(), 1);
    assert!(explicit.refused[0].path.ends_with("generated/table.csv"));
    assert!(
        explicit.work.errors.is_empty(),
        "{:?}",
        explicit.work.errors
    );
    assert_eq!(w.count("SELECT count(*) AS n FROM message"), 3);
}

#[test]
fn sidecar_parsing_is_scoped_to_its_declared_role_in_each_import() {
    let w = ClaudeHome::new();
    let (mut engine, _lock) = engine(&w, 1024);
    let names = br#"{"file-Native.dat":"native-name.png"}"#;
    for (directory, sidecar, bytes) in [
        (
            "one",
            "conversation_asset_file_names.json",
            b"first".as_slice(),
        ),
        ("two", "unparsed.json", b"second".as_slice()),
        ("three", "library_files.json", b"third".as_slice()),
    ] {
        let directory = w.dir.path().join(directory);
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join("conversations.json"), conversation()).unwrap();
        std::fs::write(directory.join("file-Native.dat"), bytes).unwrap();
        std::fs::write(directory.join(sidecar), names).unwrap();
        let path = directory.join(sidecar);
        let report = engine.import(&[directory]).unwrap();
        if sidecar == "library_files.json" {
            // The index can expose the committed failure before the worker
            // reports its progress. Read the same receipt as the caller.
            let Readable::Incomplete { pending, failed } = &report.readable else {
                panic!("malformed library sidecar was reported readable: {report:?}");
            };
            assert!(pending.is_empty(), "{pending:?}");
            assert_eq!(failed.len(), 1, "{failed:?}");
            assert_eq!(failed[0].subject, path.display().to_string());
            assert!(
                failed[0].to_string().contains("asset sidecar"),
                "{failed:?}"
            );
        } else {
            assert_eq!(report.readable, Readable::Now);
            assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
        }
    }
    let reader = engine.reads.reader().unwrap();
    let resolution = reader.attachment(&message_id(), 0, 0).unwrap();
    assert_eq!(resolution.matches.len(), 3);
    let first_blob = Some(polylogue_model::BlobHash::of(b"first"));
    let first = resolution
        .matches
        .iter()
        .find(|asset| asset.blob == first_blob)
        .expect("the first import's asset");
    assert_eq!(first.names, ["native-name.png"]);
    for asset in resolution.matches.iter().filter(|a| a.blob != first_blob) {
        assert!(
            asset.names.is_empty(),
            "a filename role from another import must not be borrowed"
        );
    }
}

#[test]
fn claude_design_recovers_only_matching_current_attachment_bodies() {
    use polylogue_model::{BlobHash, MessageId};
    use polylogue_store::assets::AttachmentState;
    use serde_json::json;

    let w = ClaudeHome::new();
    let (mut engine, _lock) = engine(&w, 1024);
    let package = |name: &str, chat: &str, updated: &str, attachment| {
        let directory = w.dir.path().join(name).join("design_chats");
        std::fs::create_dir_all(&directory).unwrap();
        let raw = serde_json::to_vec(&json!({
            "uuid": chat,
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": updated,
            "messages": [{
                "uuid": "message",
                "role": "user",
                "created_at": "2026-01-01T00:00:00Z",
                "content": {"content": "prompt", "attachments": [attachment]}
            }]
        }))
        .unwrap();
        let path = directory.join("chat.json");
        std::fs::write(&path, raw).unwrap();
        path
    };
    let captured = |id: &str, data: &str| {
        json!({"id": id, "name": "file.txt", "type": "document",
               "source":{"type":"base64", "media_type":"text/plain", "data":data}})
    };
    let selected = package(
        "selected",
        "chat",
        "2026-01-03T00:00:00Z",
        json!({"id":"file-id", "name":"file.txt", "type":"file"}),
    );
    let other_file = package(
        "other-file",
        "chat",
        "2026-01-02T00:00:00Z",
        captured("other-id", "d3Jvbmc="),
    );
    let other_chat = package(
        "other-chat",
        "different-chat",
        "2026-01-02T00:00:00Z",
        captured("file-id", "d3Jvbmc="),
    );
    let recovered = package(
        "recovered",
        "chat",
        "2026-01-02T00:00:00Z",
        captured("file-id", "Ym9keQ=="),
    );
    let conflict = package(
        "conflict",
        "chat",
        "2026-01-02T00:00:00Z",
        captured("file-id", "b3RoZXI="),
    );

    let message = MessageId::parse("claude-design:message").unwrap();
    let report = engine.import(&[selected, other_file, other_chat]).unwrap();
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
    let resolve = |engine: &crate::Engine| {
        engine
            .reads
            .reader()
            .unwrap()
            .attachment(&message, 1, 0)
            .unwrap()
    };
    let before = resolve(&engine);
    assert_eq!(before.source.source_id.as_deref(), Some("file-id"));
    assert_eq!(before.inline_blob(), None);
    let report = engine.import(&[recovered]).unwrap();
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
    let after = resolve(&engine);
    assert_eq!(after.source, before.source);
    assert_eq!(after.inline_blob(), Some(BlobHash::of(b"body")));
    assert_eq!(after.state, AttachmentState::Available);
    assert_ne!(after.binding, before.binding);
    let report = engine.import(&[conflict]).unwrap();
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
    let ambiguous = resolve(&engine);
    assert_eq!(ambiguous.state, AttachmentState::Ambiguous);
    assert_eq!(ambiguous.inline_blob(), None);
}

#[test]
fn a_dry_run_of_an_export_zip_lists_what_the_import_then_does() {
    use std::io::Write;
    let w = ClaudeHome::new();
    let path = w.dir.path().join("export.zip");
    let mut zip = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
    for (name, body) in [
        ("conversations.json", conversation()),
        ("file-Native.png", b"synthetic image bytes".to_vec()),
        ("notes.bin", b"\x00\x01 not any declared structure".to_vec()),
    ] {
        zip.start_file(name, zip::write::SimpleFileOptions::default())
            .unwrap();
        zip.write_all(&body).unwrap();
    }
    zip.finish().unwrap();
    let (mut engine, _lock) = engine(&w, 1024);
    let dry = ImportOptions {
        dry_run: true,
        ..Default::default()
    };
    let outcome = |report: &ImportReport| {
        let classes: Vec<_> = report
            .members
            .iter()
            .map(|m| (m.path.clone(), m.class.clone(), m.origin.clone()))
            .collect();
        let mut imported = report.imported.clone();
        imported.sort();
        let mut already = report.already_stored.clone();
        already.sort();
        let refused: Vec<_> = report.refused.iter().map(|r| r.path.clone()).collect();
        (classes, imported, already, refused)
    };
    let planned = engine
        .import_with_options(std::slice::from_ref(&path), &dry)
        .unwrap();
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.input"), 0);
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.blob"), 0);
    assert_eq!(w.count("SELECT count(*) AS n FROM inputs.observation"), 0);
    assert!(!planned.imported.is_empty(), "{planned:?}");
    let done = engine
        .import_with_options(std::slice::from_ref(&path), &ImportOptions::default())
        .unwrap();
    assert_eq!(outcome(&planned), outcome(&done));
    // A dry run after the import says every member is already stored, as
    // the repeated import does.
    let planned_again = engine
        .import_with_options(std::slice::from_ref(&path), &dry)
        .unwrap();
    let repeated = engine
        .import_with_options(std::slice::from_ref(&path), &ImportOptions::default())
        .unwrap();
    assert!(planned_again.imported.is_empty(), "{planned_again:?}");
    assert_eq!(outcome(&planned_again), outcome(&repeated));
}

#[test]
fn a_package_keeps_its_conversation_its_declared_asset_and_its_malformed_member_apart() {
    use std::io::Write;
    let w = ClaudeHome::new();
    let path = w.dir.path().join("export.zip");
    let mut zip = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
    let malformed = br#"[{,"mapping":{}}]"#;
    for (name, body) in [
        ("conversations.json", conversation()),
        ("file-Native.png", b"synthetic image bytes".to_vec()),
        ("loose/broken.json", malformed.to_vec()),
    ] {
        zip.start_file(name, zip::write::SimpleFileOptions::default())
            .unwrap();
        zip.write_all(&body).unwrap();
    }
    zip.finish().unwrap();
    let (mut engine, _lock) = engine(&w, 1024);
    let report = engine.import(std::slice::from_ref(&path)).unwrap();
    let member = |name: &str| {
        report
            .members
            .iter()
            .find(|m| m.path.ends_with(name))
            .unwrap_or_else(|| panic!("{name} has no outcome: {report:?}"))
    };
    let conversation = member("conversations.json");
    assert_eq!(conversation.origin.as_deref(), Some("chatgpt"));
    assert!(conversation.accepted.is_some(), "{conversation:?}");
    let asset = member("file-Native.png");
    assert_eq!(asset.class, "asset");
    assert!(asset.accepted.is_some(), "{asset:?}");
    // Nothing claims it, so the package keeps its bytes as an asset rather
    // than losing it; strict.rs covers a refused member's syntax position.
    let broken = member("loose/broken.json");
    assert_eq!(broken.class, "asset");
    assert!(broken.accepted.is_some(), "{broken:?}");
    assert!(report.refused.iter().all(|r| r.path != broken.path));
    assert_eq!(report.members.len(), 3, "{report:?}");
}

/// Files no conversation shows: one the export holds, the same bytes under
/// another ID, and one it names without holding it. Importing again and
/// building the index again from the stored originals change nothing.
#[test]
fn library_files_are_read_without_a_conversation() {
    use polylogue_model::{BlobHash, DocumentId};
    use std::io::Write;

    let w = ClaudeHome::new();
    let export = w.dir.path().join("export.zip");
    let library = serde_json::to_vec(&serde_json::json!([
        {"id":"l1","file_id":"file_One","file_name":"plan.txt","mime_type":"text/plain",
         "origination_thread_id":"asset-session"},
        {"id":"l2","file_id":"file_Two","file_name":"copy.txt"},
        {"id":"l3","file_id":"file_Gone","file_name":"gone.txt","origination_message_id":"m9"},
    ]))
    .unwrap();
    let mut zip = zip::ZipWriter::new(std::fs::File::create(&export).unwrap());
    for (name, body) in [
        ("conversations-000.json", conversation().as_slice()),
        ("library_files.json", library.as_slice()),
        ("file_One.dat", b"the plan".as_slice()),
        ("file_Two.dat", b"the plan".as_slice()),
    ] {
        zip.start_file(name, zip::write::SimpleFileOptions::default())
            .unwrap();
        zip.write_all(body).unwrap();
    }
    zip.finish().unwrap();
    for round in ["import", "import again", "rebuild"] {
        if round == "rebuild" {
            std::fs::remove_file(&export).unwrap();
            polylogue_testkit::delete_index(&w.root);
        }
        let (mut engine, _lock) = engine(&w, 1024);
        if round != "rebuild" {
            let report = engine.import(std::slice::from_ref(&export)).unwrap();
            assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
        }
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
        let reader = engine.reads.reader().unwrap();
        let read = |entry: &str| {
            let id = DocumentId::parse(&format!("chatgpt:library:{entry}")).unwrap();
            let mut document = reader.document(&id).unwrap().expect(round);
            reader.find_document_files(&mut document).unwrap();
            document
        };
        let plan = Some(BlobHash::of(b"the plan"));
        let first = read("l1");
        assert_eq!(first.title.as_deref(), Some("plan.txt"), "{round}");
        assert_eq!(first.metadata["session"], "chatgpt:asset-session");
        assert_eq!(first.blocks[0].attachments()[0].blob, plan, "{round}");
        assert_eq!(read("l2").blocks[0].attachments()[0].blob, plan, "{round}");
        let gone = read("l3");
        assert_eq!(gone.title.as_deref(), Some("gone.txt"));
        assert_eq!(gone.metadata["message"], "chatgpt:m9");
        assert_eq!(gone.blocks[0].attachments()[0].blob, None, "{round}");
        assert_eq!(
            reader
                .query(
                    "SELECT count(*) AS n FROM document WHERE origin='chatgpt'",
                    &[]
                )
                .unwrap()[0]["n"],
            3,
            "{round}"
        );
        // The file with a reader is read; the two members, one input as
        // they hold the same bytes, are kept as they are.
        let files = reader.file_counts(&crate::parser_contracts()).unwrap();
        let total = |state| files.total(state);
        use polylogue_store::read::FileState;
        assert_eq!(total(FileState::Side), 1, "{round}");
        assert_eq!(total(FileState::NoReader), 0, "{round}");
    }
}

/// The same bytes under a name that is read and one that is not, in either
/// order: the import ends, and nothing waits.
#[test]
fn an_export_ends_when_its_empty_library_list_shares_its_bytes() {
    for names in [
        ["library_files.json", "other_files.bin"],
        ["other_files.bin", "library_files.json"],
    ] {
        let w = ClaudeHome::new();
        let (mut engine, _lock) = engine(&w, 1024);
        for name in names {
            let export = w.dir.path().join(format!("export-{name}"));
            std::fs::create_dir_all(&export).unwrap();
            std::fs::write(export.join("conversations.json"), conversation()).unwrap();
            std::fs::write(export.join(name), b"[]").unwrap();
            let report = engine.import(std::slice::from_ref(&export)).unwrap();
            assert!(report.work.errors.is_empty(), "{:?}", report.work.errors);
            assert!(matches!(report.readable, Readable::Now), "{names:?}");
        }
        assert!(engine.run_until_idle().unwrap().errors.is_empty());
    }
}
