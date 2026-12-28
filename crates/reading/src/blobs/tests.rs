use super::*;
use polylogue_model::{
    Author, MessageRow, Output, ReadPosition, Role, Session, SessionKind, Timestamp,
};
use polylogue_store::{
    ReadPool,
    fixture::writer::{WriterArchive, message, sid},
};

fn begin() -> ReadHeader {
    ReadHeader {
        target: "query:synthetic".into(),
        view: View::Transcript,
        title: ValueState::known("Synthetic".into()),
        kind: HeaderKind::Query {
            query: "sessions".into(),
        },
        figures: vec![],
        zone: None,
        snapshot: Some(Box::new(ReadSnapshot {
            selection: BundleSelection::Query {
                query: polylogue_model::BlobHash([170; 32]),
            },
            execution: None,
            selector: "sessions".into(),
            ran_at: Timestamp::from_unix_ms(1).unwrap(),
            read_position: ReadPosition {
                index_instance: "synthetic".into(),
                index: 1,
                inputs: 1,
                authored: 1,
                queries: 1,
            },
            missing: Vec::new(),
            enabled_alternates: vec![],
            author: Author::Operator,
            notes: vec![],
            incomplete: vec![],
        })),
        options: Some(Box::new(ReadOptions::default())),
    }
}

/// The streamed events, by name, with their data.
fn events(bytes: &[u8]) -> Vec<(String, serde_json::Value)> {
    String::from_utf8(bytes.to_vec())
        .unwrap()
        .split("\n\n")
        .filter(|frame| !frame.trim().is_empty())
        .map(|frame| {
            let mut name = String::new();
            let mut data = String::new();
            for line in frame.lines() {
                if let Some(rest) = line.strip_prefix("event: ") {
                    name = rest.to_owned();
                } else if let Some(rest) = line.strip_prefix("data: ") {
                    data.push_str(rest);
                }
            }
            (name, serde_json::from_str(&data).unwrap())
        })
        .collect()
}

#[test]
fn an_attachment_that_is_not_stored_is_unavailable_and_the_export_continues() {
    // The fixture stores each record as one byte and a newline ends the
    // input: the input's bytes are a stored blob the attachment can name.
    let bytes = b"r\n";
    let hash = BlobHash::of(bytes);
    let absent = BlobHash::of(b"never stored");
    let image = |blob, size| {
        Block::Image(Attachment {
            media_type: Some("image/png".into()),
            size: Some(size),
            blob: Some(blob),
            ..Attachment::default()
        })
    };
    let mut writer = WriterArchive::new();
    writer.write_output(
        "attachments",
        "claude-code",
        "/p/attachments",
        Output {
            sessions: vec![Session::new(sid("attachments"), SessionKind::Main)],
            messages: vec![MessageRow {
                response: None,
                page_text: false,
                id_kind: polylogue_model::IdKind::Native,
                offset: 0,
                end: 1,
                message: message("m", "attachments", Role::User, 1, vec![image(hash, 2)]),
                attributes: Default::default(),
            }],
            ..Output::default()
        },
        1,
    );
    let pool = ReadPool::open(&writer.archive).unwrap();
    let reader = pool.reader().unwrap();
    let check = || Ok(());
    let mut out = Vec::new();
    {
        let mut stream = Stream::begin(&mut out, &check, &begin()).unwrap();
        let mut blobs = Blobs::new(&reader).unwrap();
        // The read says that the first is missing and still delivers the
        // next, whose stated size is wrong: the hash names its bytes.
        blobs
            .blocks(&[image(absent, 2), image(hash, 9)], &mut stream, &check)
            .unwrap();
    }
    let events = events(&out);
    let names: Vec<_> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, ["begin", "record", "record", "blob"]);
    let omission: ReadRecord = serde_json::from_value(events[1].1.clone()).unwrap();
    assert_eq!(
        omission,
        ReadRecord::Presentation {
            parts: vec![ReadPart::Item(ReadItem {
                source: Source::record(format!("blob:{absent}")),
                kind: ItemKind::Omission {
                    count: ValueState::known(1),
                    unit: "attachment".into(),
                    why: format!("unavailable: the body it names is not stored: {absent}"),
                    continue_call: None,
                },
            })],
        }
    );
    let descriptor: ReadRecord = serde_json::from_value(events[2].1.clone()).unwrap();
    assert!(matches!(
        descriptor.record(),
        Some(Record::Blob(blob)) if blob.file.size == 2 && blob.file.hash == hash
    ));
    assert_eq!(events[3].1["offset"], 0);
    assert_eq!(events[3].1["base64"], "cgo=");
}

#[test]
fn cancellation_between_attachment_chunks_never_confirms_a_partial_blob() {
    use polylogue_store::{StoreError, cancellation::Cancellation, read::limit::ReadLimit};
    let mut archive = WriterArchive::new();
    archive.write(
        "attachments",
        vec![message(
            "a",
            "attachments",
            Role::User,
            1,
            vec![Block::File(Attachment::default())],
        )],
    );
    let pool = ReadPool::open(&archive.archive).unwrap();
    let cancelled = Cancellation::default();
    let mut output = Vec::new();
    ReadLimit::without_deadline(cancelled.clone()).scope(|| {
        let reader = pool.reader().unwrap();
        let mut transfer = Blobs::new(&reader).unwrap();
        let check = || crate::still_wanted(&reader);
        let mut stream = Stream::begin(&mut output, &check, &begin()).unwrap();
        let bytes = vec![7u8; CHUNK_BYTES + 1];
        let hash = BlobHash::of(&bytes);
        let mut body = bytes.as_slice();
        let result = transfer.write_blob(
            hash,
            bytes.len() as u64,
            |buffer| {
                let n = body.read(buffer)?;
                if body.is_empty() {
                    cancelled.cancel();
                }
                Ok(n)
            },
            &mut stream,
            &check,
        );
        assert!(matches!(
            result,
            Err(Error::Store(StoreError::ReadCancelled))
        ));
        assert!(!transfer.sent(hash).unwrap());
    });
    let frames = events(&output);
    assert_eq!(
        frames
            .iter()
            .map(|(kind, _)| kind.as_str())
            .collect::<Vec<_>>(),
        ["begin", "record", "blob"]
    );
    assert_eq!(frames[2].1["offset"], 0);
}
