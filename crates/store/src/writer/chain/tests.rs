use super::*;
use crate::fixture::writer::{WriterArchive, message};
use polylogue_model::batch::{ExportDelivery, ExportDeliverySource};
use polylogue_model::{Attachment, IdKind, MessageRow, Role, Route};

fn callback(hash: BlobHash) -> ParsePart {
    let message = message(
        "note",
        "thread",
        Role::User,
        1,
        vec![
            Block::Text {
                text: "early text".into(),
            },
            Block::File(Attachment {
                blob: Some(hash),
                size: Some(42),
                ..Default::default()
            }),
        ],
    );
    let mut part = ParsePart::new(
        Output {
            messages: vec![MessageRow {
                message,
                offset: 0,
                end: 1,
                id_kind: IdKind::Native,
                page_text: false,
                response: None,
                attributes: Default::default(),
            }],
            ..Default::default()
        },
        RecordCounts::default(),
        0..0,
        false,
    );
    part.parse_version = "fixture=1".into();
    part
}

fn seal(part: &mut ParsePart) {
    part.seal_export(
        0,
        ExportDeliverySource::Item { start: 0, end: 1 },
        ExportDelivery::seed(),
    )
    .unwrap();
}

#[test]
fn export_seal_precedes_local_availability_and_cannot_be_reconstructed_from_it() {
    let hash = BlobHash::of(b"hello");
    let mut original = callback(hash);
    let source_version = original.output.messages[0].message.content_hash().unwrap();
    original.output.messages[0].attributes.block_selection =
        Some(polylogue_model::bundle::ShownBlocks {
            source_version,
            block_count: 2,
            block_ordinals: vec![0, 1],
        });
    seal(&mut original);
    for available in [None, Some(5)] {
        let prepared = original.clone().prepare(|_| Ok(available)).unwrap();
        assert_eq!(prepared.delivery, original.delivery);
        assert_eq!(prepared.rows.messages[0].1.hash, source_version.0);
        let message = prepared.rows.message_value(0).unwrap();
        let attachment = &message.blocks[1].attachments()[0];
        assert_eq!(attachment.blob, available.map(|_| hash));
        assert_eq!(attachment.size, available.or(Some(42)));
    }
    let mut changed = original.clone();
    changed.output.messages[0].message.blocks[1].attachments_mut()[0].size = Some(5);
    assert!(
        changed
            .prepare(|_| panic!("changed callback consulted the archive"))
            .is_err()
    );
    original.output.messages[0].message.blocks[1].attachments_mut()[0].blob = None;
    seal(&mut original);
    assert!(
        original.prepare(|_| Ok(None)).is_err(),
        "resealing cannot forge the imported version"
    );
}

#[test]
fn replacement_uses_one_catalog_snapshot_and_preserves_the_seal_on_disk() {
    let fixture = WriterArchive::new();
    let writer = fixture.writer.sender();
    let input = InputKey {
        id: "fixture".into(),
        format: "fixture".into(),
        route: Route::Export,
    };
    let (mut spool, _wait) = Replacement::of(&writer, input, 1, 2).unwrap();
    let mut first = callback(BlobHash::of(b"unavailable"));
    seal(&mut first);
    let prefix = first.delivery.unwrap().prefix_hash;
    spool.push(first).unwrap();
    let hash = writer
        .store_blob(fixture.archive.prepare_bytes(&b"hello"[..]).unwrap())
        .unwrap();
    let mut second = callback(hash);
    second.reset = false;
    second
        .seal_export(1, ExportDeliverySource::Item { start: 1, end: 2 }, prefix)
        .unwrap();
    let expected = second.delivery;
    spool.push(second.clone()).unwrap();
    spool.finish().unwrap();
    let mut seen = Vec::new();
    spool
        .read_parts(|part| {
            let message = part.rows.message_value(0)?;
            assert_eq!(
                message.blocks[0],
                Block::Text {
                    text: "early text".into()
                }
            );
            assert_eq!(message.blocks[1].attachments()[0].blob, None);
            seen.push(part.delivery);
            Ok(true)
        })
        .unwrap();
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[1], expected);

    let mut snapshot = attachments::Snapshot::default();
    let later = second
        .prepare(|hash| snapshot.available(Some(&writer), hash))
        .unwrap();
    assert_eq!(later.delivery, expected);
    let message = later.rows.message_value(0).unwrap();
    let file = &message.blocks[1].attachments()[0];
    assert_eq!((file.blob, file.size), (Some(hash), Some(5)));
}

#[test]
fn replacement_rejects_corrupt_frames_and_truncation_at_part_boundaries() {
    let mut spool = Replacement::new().unwrap();
    let part = callback(BlobHash::of(b"file"));
    spool.push(part.clone()).unwrap();
    let boundary = spool.file.as_mut().unwrap().stream_position().unwrap();
    spool.push(part).unwrap();
    spool.finish().unwrap();
    let bytes = std::fs::read(&spool.path).unwrap();
    let read = || spool.read_parts(|_| Ok(true));
    assert!(read().unwrap());
    for i in [8, bytes.len() - 1] {
        let mut damaged = bytes.clone();
        damaged[i] ^= 1;
        std::fs::write(&spool.path, damaged).unwrap();
        assert!(read().is_err());
    }
    for length in [0, boundary as usize, bytes.len() - 1] {
        std::fs::write(&spool.path, &bytes[..length]).unwrap();
        assert!(read().is_err());
    }
}
