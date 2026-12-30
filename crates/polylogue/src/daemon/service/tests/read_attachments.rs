use crate::test_daemon;
use base64::Engine as _;
use polylogue_model::{MessageId, SessionId, read::*};
use polylogue_store::{Reader, assets::AttachmentState};
use std::io::{Read, Seek, SeekFrom, Write};

fn item(reader: &Reader<'_>, message: &MessageId) -> ReadItem {
    let resolution = reader.attachment(message, 0, 0).unwrap();
    ReadItem {
        source: Source::block(
            message,
            &SessionId::parse("chatgpt:transport-session").unwrap(),
            0,
            false,
        ),
        kind: ItemKind::Attachment {
            attachment: Box::new(resolution.source),
            supplied_by: ValueState::default(),
            availability: ValueState::default(),
            link: None,
            inline_bytes: None,
            verified_hash: None,
            open: None,
        },
    }
}
fn prepared(daemon: &test_daemon::TestDaemon, message: &MessageId) -> ReadItem {
    let response = test_daemon::Call::new(
        "rows",
        serde_json::json!({"selection": format!("message:{message}"), "steps":[{"verb":"read"}]}),
    )
    .answer(&daemon.daemon);
    let page = crate::test_answers::read(response);
    page.document
        .items
        .into_iter()
        .find(|item| matches!(item.kind, ItemKind::Attachment { .. }))
        .expect("attachment in page")
}

#[test]
fn stored_attachment_metadata_keeps_the_original_descriptor() {
    for bytes in [Vec::new(), vec![b'Q'; 64 * 1024 + 17]] {
        let daemon = test_daemon::start("synthetic attachment facts");
        let message = MessageId::parse(test_daemon::assets::seed_bytes(&daemon, &bytes)).unwrap();
        let reader = daemon.daemon.reads.reader().unwrap();
        let original = item(&reader, &message);
        drop(reader);
        let prepared = prepared(&daemon, &message);
        assert_eq!(prepared.source, original.source);
        let (
            ItemKind::Attachment {
                attachment,
                availability,
                verified_hash,
                open,
                inline_bytes,
                ..
            },
            ItemKind::Attachment {
                attachment: before, ..
            },
        ) = (&prepared.kind, &original.kind)
        else {
            unreachable!()
        };
        assert_eq!(attachment, before);
        assert!(attachment.blob.is_none());
        assert_eq!(availability.value().map(String::as_str), Some("present"));
        assert!(verified_hash.is_none());
        assert!(inline_bytes.is_none());
        let call = open
            .as_ref()
            .expect("stored attachment bytes must be reachable");
        let request: command_surface::RunnableRequest = call.request.clone();
        assert_eq!(request.operation, "rows");
        let rows: crate::protocol::line::Rows = serde_json::from_value(request.arguments).unwrap();
        assert_eq!(
            rows.selection.as_deref(),
            Some(format!("attachment:{message}#0").as_str())
        );
        let [crate::protocol::verbs::Step::Read(read)] = rows.steps.as_slice() else {
            panic!("an attachment opens with one read: {:?}", rows.steps);
        };
        let reader = daemon.daemon.reads.reader().unwrap();
        let resolution = reader.attachment(&message, 0, 0).unwrap();
        assert_eq!(
            read.input.as_deref(),
            Some(resolution.matches[0].input.as_str())
        );
        assert!(read.cursor.is_some());
    }
}

#[test]
fn a_displayed_attachment_action_refuses_a_changed_or_removed_slot() {
    let daemon = test_daemon::start("synthetic changing attachment");
    let message = MessageId::parse("chatgpt:attachment-action-message").unwrap();
    let admit = |edition: u64, body: Option<&[u8]>| {
        let source = daemon.home.join(format!("attachment-edition-{edition}"));
        std::fs::create_dir_all(&source).unwrap();
        // The export uses hyphens after the alphanumeric ID as a filename separator.
        let file = format!("file-Edition{edition}");
        let content = if let Some(bytes) = body {
            std::fs::write(source.join(format!("{file}.dat")), bytes).unwrap();
            serde_json::json!({"content_type":"multimodal_text","parts":[{
                "content_type":"image_asset_pointer","asset_pointer":format!("file-service://{file}"),
                "size_bytes":bytes.len()
            }]})
        } else {
            serde_json::json!({"content_type":"text","parts":["the attachment was removed"]})
        };
        let conversation = serde_json::json!([{
            "id":"transport-session","update_time":1785578410 + edition,
            "mapping":{"n":{"id":"n","parent":null,"children":[],"message":{
                "id":"attachment-action-message","author":{"role":"user"},
                "create_time":1785578400,"content":content,"metadata":{}
            }}},
            "current_node":"n"
        }]);
        std::fs::write(source.join("conversations.json"), conversation.to_string()).unwrap();
        let imported = test_daemon::call(
            &daemon.daemon,
            "import",
            serde_json::json!({"paths":[source]}),
        );
        let imported = crate::test_answers::ok(imported);
        assert_eq!(
            imported["work"]["errors"],
            serde_json::json!([]),
            "{imported}"
        );
        assert_eq!(
            imported["packages"][0]["assets"],
            usize::from(body.is_some()),
            "{imported}"
        );
    };
    let open = || {
        let shown = prepared(&daemon, &message);
        let ItemKind::Attachment {
            open: Some(open), ..
        } = shown.kind
        else {
            panic!("the shown attachment has no action: {shown:?}");
        };
        test_daemon::Call::from_request(&open.request)
    };
    let current = || {
        test_daemon::Call::new(
            "rows",
            serde_json::json!({"selection":format!("attachment:{message}#0"),"steps":[{"verb":"read"}]}),
        )
    };
    let bytes = |mut call: test_daemon::Call| {
        call.request.arguments["steps"][0]["budget"] = serde_json::json!(3);
        let mut bytes = Vec::new();
        loop {
            let answer = call.clone().answer(&daemon.daemon);
            let page = crate::protocol::line::attachment_page(answer.value().unwrap());
            assert_eq!(page.offset, bytes.len() as u64);
            assert_eq!(page.descriptor.is_some(), bytes.is_empty());
            let part = base64::engine::general_purpose::STANDARD
                .decode(page.content_base64)
                .unwrap();
            assert!(!part.is_empty() && part.len() <= 9);
            bytes.extend(part);
            let Some(next) = page.next else { return bytes };
            call.request.arguments["steps"][0]["cursor"] = serde_json::json!(next);
        }
    };
    let refusal = |call: test_daemon::Call, code: &str| {
        let failure = crate::test_answers::refusal(call.answer(&daemon.daemon));
        assert_eq!(failure.code.as_deref(), Some(code), "{failure:?}");
        // There is no fresh page of the original bytes at this address.
        // Repeating the stale action would send the same input again.
        if code == "stale_cursor" {
            assert!(failure.suggestion().is_none(), "{failure:?}");
        }
    };

    admit(1, Some(b"original attachment"));
    let original = open();
    assert_eq!(bytes(original.clone()), b"original attachment");
    admit(2, Some(b"replacement attachment"));
    let replacement = open();
    assert_eq!(bytes(replacement.clone()), b"replacement attachment");
    assert_eq!(bytes(current()), b"replacement attachment");
    refusal(original, "stale_cursor");
    admit(3, None);
    refusal(replacement, "stale_cursor");
    refusal(current(), "not_found");
}

#[test]
fn page_read_never_touches_blob_bodies() {
    let daemon = test_daemon::start("synthetic corrupt attachment facts");
    let message = MessageId::parse(test_daemon::assets::seed(&daemon)).unwrap();
    let reader = daemon.daemon.reads.reader().unwrap();
    let original = item(&reader, &message);
    let resolution = reader.attachment(&message, 0, 0).unwrap();
    assert_eq!(resolution.state, AttachmentState::Available);
    let hash = reader.attachment_hash(&resolution.matches[0]).unwrap();
    let blobs = reader.blob_reader().unwrap();
    let extent = blobs.extent(&hashed_blobs::Hash(hash.0)).unwrap();
    let path = blobs.root().join(&extent.segment);
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    let offset = extent.offset + extent.len - 1;
    file.seek(SeekFrom::Start(offset)).unwrap();
    let mut byte = [0];
    file.read_exact(&mut byte).unwrap();
    file.seek(SeekFrom::Start(offset)).unwrap();
    file.write_all(&[byte[0] ^ 1]).unwrap();
    file.sync_all().unwrap();
    drop(reader);
    let response = test_daemon::Call::new(
        "rows",
        serde_json::json!({"selection": format!("message:{message}"), "steps":[{"verb":"read"}]}),
    )
    .answer(&daemon.daemon);
    let refused = crate::daemon::attachment::read(
        crate::daemon::attachment::Range {
            message: message.clone(),
            block: 0,
            attachment: 0,
            input: None,
            length: crate::daemon::attachment::PAGE_BYTES,
            cursor: None,
        },
        &daemon.daemon,
    );
    file.seek(SeekFrom::Start(offset)).unwrap();
    file.write_all(&byte).unwrap();
    file.sync_all().unwrap();
    let page = crate::test_answers::read(response);
    let attachment = page
        .document
        .items
        .iter()
        .find(|item| matches!(item.kind, ItemKind::Attachment { .. }))
        .expect("attachment in page");
    let ItemKind::Attachment {
        attachment: descriptor,
        availability,
        verified_hash,
        open,
        ..
    } = &attachment.kind
    else {
        unreachable!()
    };
    let ItemKind::Attachment {
        attachment: before, ..
    } = &original.kind
    else {
        unreachable!()
    };
    assert_eq!(descriptor, before);
    assert_eq!(availability.value().map(String::as_str), Some("present"));
    assert!(verified_hash.is_none());
    assert!(open.is_some());
    assert!(
        matches!(&refused.outcome, command_surface::Outcome::Error(error)
            if error.code.as_deref() == Some("blob_corrupt")),
        "{refused:?}"
    );
}
