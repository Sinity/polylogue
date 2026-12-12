use super::*;
use polylogue_model::bundle::{
    MessageRecord, StatedSource, TextFragment, TextFragmentRange, TextFragmentRecord,
    TextFragmentSource, TextSourceVersion, TextSpanOrigin,
};
use polylogue_model::{BlobHash, Message, Reference, SpanUnit};

fn fragment(version: BlobHash, text: &str, total: u64, source: &str) -> Record {
    let container = Reference::parse("message:codex:source").unwrap();
    let start = 2;
    let end = start + text.len() as u64;
    let fragment = TextFragment {
        container: container.clone(),
        source_version: TextSourceVersion::ContentHash {
            record: container.clone(),
            hash: version,
        },
        coverage: TextFragmentRange {
            start,
            end,
            total_bytes: Some(total),
        },
        text: text.into(),
        text_hash: BlobHash::of(text.as_bytes()),
        provenance: TextFragmentSource {
            spans: vec![TextSpanOrigin {
                reference: Reference::Span {
                    container: Box::new(container),
                    unit: SpanUnit::Bytes,
                    start,
                    end,
                },
                start,
                end,
            }],
            sources: vec![StatedSource {
                input: source.into(),
                source: "foreign-provider".into(),
                source_chain: 1,
                source_start: Some(0),
                source_end: Some(100),
            }],
            imports: vec![],
        },
    };
    Record::TextFragment(Box::new(TextFragmentRecord {
        reference: fragment.reference().to_string(),
        commit: 17,
        fragment,
    }))
}

#[test]
fn fragment_staging_keeps_conflicting_stated_fragments() {
    let message: Message = serde_json::from_value(serde_json::json!({
        "id":"codex:source", "session":"codex:session", "role":"user",
        "blocks":[{"type":"text","text":"xxAB canonical full source"}]
    }))
    .unwrap();
    let version = message.content_hash().unwrap();
    let message_record = Record::Message(Box::new(MessageRecord {
        reference: "message:codex:source".into(),
        commit: 17,
        owner: message.session.clone(),
        order: 0,
        source_version: version,
        block_count: 1,
        block_ordinals: vec![0],
        injections: vec![],
        bindings: vec![],
        copied_for: Vec::new(),
        message,
    }));
    let declarations = vec![
        fragment(version, "AB", 8, "claim-a"),
        fragment(BlobHash::of(b"another source version"), "AB", 8, "claim-a"),
        fragment(version, "CD", 8, "claim-a"),
        fragment(version, "AB", 9, "claim-a"),
        fragment(version, "AB", 8, "claim-b"),
    ];
    let mut staged = polylogue_store::export_items::ExportItems::new().unwrap();
    for (ordinal, record) in declarations
        .iter()
        .chain(std::iter::once(&message_record))
        .enumerate()
    {
        record.validate().unwrap();
        stage_record(
            &mut staged,
            ordinal as u64..ordinal as u64 + 1,
            record.clone(),
        )
        .unwrap();
    }
    stage_record(&mut staged, 100..101, declarations[0].clone()).unwrap();
    let mut counts = Counts::default();
    let mut kept = Vec::new();
    while let Some(item) = staged.next_item().unwrap() {
        let record: Record = serde_json::from_reader(item.reader).unwrap();
        counts.count_record(&record).unwrap();
        kept.push(record);
    }
    assert_eq!(counts.messages, 1);
    assert_eq!(counts.text_fragments, 5);
    assert_eq!(kept.len(), 6);
    assert!(kept.contains(&message_record));
    for declaration in declarations {
        assert!(kept.contains(&declaration));
    }
}

#[test]
fn imported_fragments_keep_originals_and_open_only_with_native_source() {
    use polylogue_model::bundle::{Format, SessionRecord};
    use serde_json::json;

    fn bundle(counts: Counts, records: &[Record]) -> Vec<u8> {
        let manifest = json!({"record":"manifest","data":{
            "format":"polylogue-bundle","version":3,
            "selection":{"kind":"query","query":"0".repeat(64)},"selector":"synthetic",
            "ran_at":"2026-01-01T00:00:00Z",
            "read_position":{"index_instance":"synthetic","index":100,"inputs":100,"authored":100,"queries":0},
            "counts":counts,"flags":{"format":Format::Jsonl,"with_blobs":false,"read":{"view":"transcript"}},
            "enabled_alternates":[],"author":"operator"
        }});
        let mut bytes = serde_json::to_vec(&manifest).unwrap();
        bytes.push(b'\n');
        for record in records {
            serde_json::to_writer(&mut bytes, record).unwrap();
            bytes.push(b'\n');
        }
        bytes
    }

    let original: Message = serde_json::from_value(json!({
        "id":"codex:source","session":"codex:session","role":"user",
        "blocks":[{"type":"text","text":"xxA first"}]
    }))
    .unwrap();
    let mut second = original.clone();
    second.blocks[0] = polylogue_model::Block::Text {
        text: "xxA later".into(),
    };
    let first_version = original.content_hash().unwrap();
    let bytes = bundle(
        Counts {
            text_fragments: 3,
            ..Counts::default()
        },
        &[
            fragment(first_version, "A", 9, "claim-a"),
            fragment(second.content_hash().unwrap(), "A", 9, "claim-a"),
            fragment(first_version, "A", 9, "claim-b"),
        ],
    );
    let w = polylogue_testkit::ClaudeHome::new();
    let path = w.dir.path().join("fragments.jsonl");
    std::fs::write(&path, &bytes).unwrap();
    let (mut engine, _lock) = crate::import::tests::engine(&w, 64);
    let report = engine.import(std::slice::from_ref(&path)).unwrap();
    assert!(report.refused.is_empty(), "{report:?}");
    assert!(report.work.errors.is_empty(), "{report:?}");
    assert_eq!(
        (report.packages[0].sessions, report.packages[0].documents),
        (0, 0)
    );
    assert_eq!(report.packages[0].original, Some(BlobHash::of(&bytes)));
    let receipt = report
        .members
        .iter()
        .find(|member| member.path == path)
        .and_then(|member| member.accepted.as_ref())
        .unwrap();
    let span = Reference::parse("span:message:codex:source#b=2-3").unwrap();
    {
        let reader = engine.reads.reader().unwrap();
        assert_eq!(receipt.bytes, bytes.len() as u64);
        assert_eq!(
            reader
                .stored_range(
                    &receipt.input,
                    receipt.chain,
                    0,
                    receipt.bytes,
                    &engine.blobs
                )
                .unwrap(),
            bytes
        );
        assert!(reader.reading_item(&span).unwrap().is_none());
        assert!(reader.reference_hash(&span).unwrap().is_none());
    }

    let source = w.dir.path().join("source.jsonl");
    let session =
        polylogue_model::Session::new(original.session.clone(), polylogue_model::SessionKind::Main);
    let message = original.id.clone();
    std::fs::write(
        &source,
        bundle(
            Counts {
                sessions: 1,
                messages: 1,
                ..Counts::default()
            },
            &[
                Record::Session(SessionRecord {
                    reference: format!("session:{}", session.id),
                    commit: 1,
                    session,
                    copy_sources: Vec::new(),
                }),
                Record::Message(Box::new(MessageRecord {
                    reference: "message:codex:source".into(),
                    commit: 2,
                    owner: original.session.clone(),
                    order: 0,
                    source_version: first_version,
                    block_count: 1,
                    block_ordinals: vec![0],
                    injections: Vec::new(),
                    bindings: Vec::new(),
                    copied_for: Vec::new(),
                    message: original,
                })),
            ],
        ),
    )
    .unwrap();
    let report = engine.import(&[source]).unwrap();
    assert!(report.refused.is_empty(), "{report:?}");
    assert!(report.work.errors.is_empty(), "{report:?}");
    assert_eq!(report.packages[0].sessions, 1);
    let reader = engine.reads.reader().unwrap();
    let anchor = reader.reading_item(&span).unwrap().unwrap();
    assert_eq!(anchor.reference, span.to_string());
    assert_eq!(anchor.message, Some(message));
    assert_eq!(anchor.block, Some(0));
    assert_eq!(
        reader.reference_hash(&span).unwrap(),
        Some(BlobHash::of(b"A"))
    );
}
