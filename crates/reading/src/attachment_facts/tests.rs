use super::*;
use polylogue_model::{AttachmentFailure, Block, Role};
use polylogue_store::{
    ReadPool,
    fixture::writer::{WriterArchive, message, sid},
};

fn fixture() -> (WriterArchive, MessageId) {
    let mut writer = WriterArchive::new();
    let message = message(
        "file",
        "attachments",
        Role::User,
        1,
        vec![Block::File(Attachment {
            name: Some("sample.txt".into()),
            source_id: Some("file-Sample".into()),
            ..Attachment::default()
        })],
    );
    let id = message.id.clone();
    writer.write("attachments", vec![message]);
    (writer, id)
}

fn item(reader: &Reader<'_>, message: &MessageId) -> ReadItem {
    ReadItem {
        source: Source::block(message, &sid("attachments"), 0, false),
        kind: ItemKind::Attachment {
            attachment: Box::new(reader.attachment(message, 0, 0).unwrap().source),
            supplied_by: ValueState::default(),
            availability: ValueState::default(),
            link: None,
            inline_bytes: None,
            verified_hash: None,
            open: None,
        },
    }
}

#[test]
fn failed_attachment_reads_as_failed() {
    let mut writer = WriterArchive::new();
    let row = message(
        "file",
        "attachments",
        Role::User,
        1,
        vec![Block::File(Attachment {
            failure: Some(AttachmentFailure::InvalidBase64),
            ..Attachment::default()
        })],
    );
    let id = row.id.clone();
    writer.write("attachments", vec![row]);
    let pool = ReadPool::open(&writer.archive).unwrap();
    let reader = pool.reader().unwrap();
    let prepared = prepare(&reader, item(&reader, &id), 0, None, &|_| {
        panic!("an unreadable attachment has no open action")
    })
    .unwrap();
    let ItemKind::Attachment {
        availability,
        verified_hash,
        open,
        ..
    } = prepared.kind
    else {
        panic!("expected an attachment")
    };
    assert_eq!(
        availability,
        ValueState::known("failed: invalid inline base64".into())
    );
    assert_eq!(verified_hash, None);
    assert_eq!(open, None);
}

#[test]
fn changed_attachment_slot_is_unavailable() {
    let (writer, message) = fixture();
    let pool = ReadPool::open(&writer.archive).unwrap();
    let reader = pool.reader().unwrap();
    let original = item(&reader, &message);
    let mut changed = original.clone();
    if let ItemKind::Attachment { attachment, .. } = &mut changed.kind {
        attachment.source_id = Some("file-Unrelated".into());
    }
    let block = format!("{message} block 0");
    for (item, index, reason) in [
        (original, 1, format!("{block} has no attachment 1")),
        (
            changed,
            0,
            format!(
                "the attachment descriptor for {block} attachment 0 differs from the one its source records"
            ),
        ),
    ] {
        let prepared = prepare(&reader, item, index, None, &|_| {
            panic!("an unrelated slot must not receive an open action")
        })
        .unwrap();
        let ItemKind::Attachment {
            availability,
            verified_hash,
            open,
            ..
        } = prepared.kind
        else {
            unreachable!()
        };
        assert_eq!(availability, ValueState::Unavailable { reason });
        assert_eq!(verified_hash, None);
        assert_eq!(open, None);
    }
}

#[test]
fn attachment_metadata_obeys_cancellation() {
    use polylogue_store::{cancellation::Cancellation, read::limit::ReadLimit};
    let (writer, message) = fixture();
    let cancelled = Cancellation::default();
    ReadLimit::without_deadline(cancelled.clone()).scope(|| {
        let pool = ReadPool::open(&writer.archive).unwrap();
        let reader = pool.reader().unwrap();
        let original = item(&reader, &message);
        cancelled.cancel();
        let result = prepare(&reader, original, 0, None, &|_| {
            panic!("a cancelled read cannot prepare an attachment action")
        });
        assert!(matches!(
            result,
            Err(Error::Store(StoreError::ReadCancelled))
        ));
    });
}

#[test]
fn attachment_descriptor_mismatch_names_the_mismatch() {
    let (writer, message) = fixture();
    let pool = ReadPool::open(&writer.archive).unwrap();
    let reader = pool.reader().unwrap();
    let mut stated = reader.attachment(&message, 0, 0).unwrap().source;
    stated.source_id = Some("file-Unrelated".into());
    let Err(StoreError::Refused(reason)) = resolve(&reader, &message, 0, 0, &stated, None) else {
        panic!("a stated descriptor that differs from its source is refused")
    };
    assert_eq!(
        reason,
        polylogue_model::Reason::AttachmentDescriptorMismatch {
            message: message.to_string(),
            block: 0,
            attachment: 0,
        }
    );
    assert_eq!(
        reason.to_string(),
        format!(
            "the attachment descriptor for {message} block 0 attachment 0 differs from the one its source records"
        )
    );
}

#[test]
fn attachments_unit_lists_availability() {
    use polylogue_store::{fixture::options::query_options, query::compile};
    let mut writer = WriterArchive::new();
    let sizes = [None, Some(0), Some(17)];
    let files = sizes
        .into_iter()
        .enumerate()
        .map(|(i, size)| {
            Block::File(Attachment {
                name: Some(format!("report-{i}.txt")),
                size,
                failure: (i == 1).then_some(AttachmentFailure::InvalidBase64),
                blob: (i == 2).then(|| polylogue_model::BlobHash::of(b"not stored")),
                ..Attachment::default()
            })
        })
        .collect();
    let row = message("file", "attachments", Role::User, 1, files);
    let id = row.id.clone();
    writer.write("attachments", vec![row]);
    let pool = ReadPool::open(&writer.archive).unwrap();
    let reader = pool.reader().unwrap();
    let opts = query_options("2026-10-29T12:00:00Z", "Etc/UTC", 0, &["claude-code"]);
    let query = |text| {
        let program = compile(text, &opts).unwrap();
        let mut rows = vec![];
        reader
            .visit_query_values(&program, |row| {
                rows.push(row);
                Ok::<_, StoreError>(std::ops::ControlFlow::Continue(()))
            })
            .unwrap();
        rows
    };
    let rows = query("attachments");
    assert_eq!(rows.len(), 3);
    for (i, size) in sizes.into_iter().enumerate() {
        let mut read = item(&reader, &id);
        read.source.block = Some(i as u64);
        let ItemKind::Attachment { attachment, .. } = &mut read.kind else {
            unreachable!()
        };
        **attachment = reader.attachment(&id, i, 0).unwrap().source;
        let prepared = prepare(&reader, read, 0, None, &|_| panic!("no stored file")).unwrap();
        let ItemKind::Attachment {
            attachment,
            availability,
            ..
        } = prepared.kind
        else {
            unreachable!()
        };
        assert_eq!(attachment.size, size);
        assert_eq!(rows[i]["message"], id.to_string());
        assert_eq!(rows[i]["block"], i);
        assert_eq!(rows[i]["position"], 0);
        assert_eq!(rows[i]["size"], serde_json::json!(attachment.size));
        match i {
            0 => {
                assert!(matches!(availability, ValueState::Unknown { .. }));
                assert!(rows[i]["availability"].is_null());
            }
            1 => {
                assert_eq!(
                    availability,
                    ValueState::known("failed: invalid inline base64".into())
                );
                assert_eq!(rows[i]["availability"], "failed");
            }
            _ => {
                assert!(matches!(availability, ValueState::Unavailable { .. }));
                assert_eq!(rows[i]["availability"], "unavailable");
            }
        }
    }
    assert_eq!(query("attachments where size:unknown"), rows[..1]);
    assert_eq!(query("attachments where size = 0"), rows[1..2]);
    assert_eq!(query("attachments where NOT size = 0"), rows[2..]);
    assert_eq!(
        query("attachments where report availability:unknown"),
        rows[..1]
    );
}
