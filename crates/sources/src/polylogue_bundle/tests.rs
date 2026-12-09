use super::*;
use polylogue_model::{BlobHash, Message, Reference, SpanUnit, bundle::*, injection::*};
use serde_json::json;

fn message_record(id: &str, order: u64) -> MessageRecord {
    let message: Message = serde_json::from_value(json!({
        "id":format!("codex:{id}"), "session":"codex:session", "role":"system",
        "prompt_kind":"harness", "blocks":[{"type":"text","text":"context"}]
    }))
    .unwrap();
    let source_version = message.content_hash().unwrap();
    MessageRecord {
        reference: format!("message:codex:{id}"),
        commit: order,
        order,
        source_version,
        block_count: 1,
        block_ordinals: vec![0],
        bindings: vec![],
        copied_for: Vec::new(),
        injections: vec![InjectionEvidence {
            message: message.id.clone(),
            source_version,
            block: 0,
            observed: Some(StatedHookField {
                input: "other-input".into(),
                chain: 7,
                start: 10,
                end: 40,
                pointer: "/hookAdditionalContext/0".into(),
            }),
            declared: vec![],
        }],
        message,
    }
}

fn fragment_record() -> TextFragmentRecord {
    let container = Reference::parse("message:codex:source").unwrap();
    let fragment = TextFragment {
        container: container.clone(),
        source_version: TextSourceVersion::ContentHash {
            record: container.clone(),
            hash: BlobHash::of(b"complete source value"),
        },
        coverage: TextFragmentRange {
            start: 5,
            end: 8,
            total_bytes: Some(20),
        },
        text: "λZ".into(),
        text_hash: BlobHash::of("λZ".as_bytes()),
        provenance: TextFragmentSource {
            spans: vec![TextSpanOrigin {
                reference: Reference::Span {
                    container: Box::new(container),
                    unit: SpanUnit::Bytes,
                    start: 5,
                    end: 8,
                },
                start: 5,
                end: 8,
            }],
            sources: vec![StatedSource {
                input: "other-input".into(),
                source: "codex".into(),
                source_chain: 7,
                source_start: Some(10),
                source_end: Some(40),
            }],
            imports: vec![],
        },
    };
    TextFragmentRecord {
        reference: fragment.reference().to_string(),
        commit: 999,
        fragment,
    }
}

#[test]
fn bundle_import_keeps_stated_hook_fields_declared() {
    let records = [message_record("first", 21), message_record("second", 22)];
    let mut bytes = Vec::new();
    for record in &records {
        bytes.extend(serde_json::to_vec(&Record::Message(Box::new(record.clone()))).unwrap());
        bytes.push(b'\n');
    }
    let mut parser = open(std::path::Path::new("bundle.jsonl")).unwrap();
    let step = crate::export::fixture::parse(&mut parser, &bytes).unwrap();
    assert_eq!(step.output.messages.len(), 2);
    for (row, record) in step.output.messages.iter().zip(&records) {
        assert_eq!(row.message, record.message);
        assert_eq!(
            row.attributes.block_selection,
            Some(ShownBlocks {
                source_version: record.source_version,
                block_count: 1,
                block_ordinals: vec![0],
            })
        );
        assert_eq!(row.attributes.order, Some(record.order));
        assert!(row.attributes.hook_fields.is_empty());
        let [declared] = &row.attributes.declared_injections[..] else {
            panic!("one declared injection")
        };
        assert_eq!(*declared, record.injections[0].clone().into_declared());
        assert!(declared.observed.is_none());
    }
}

#[test]
fn imported_text_fragment_keeps_stated_sources() {
    let record = fragment_record();
    record.validate().unwrap();
    let bytes = serde_json::to_vec(&Record::TextFragment(Box::new(record.clone()))).unwrap();
    let range = 23..23 + bytes.len() as u64;
    let step = crate::export::parse_item(
        &mut Bundle,
        &bytes,
        range.clone(),
        &mut crate::export::MemoryState::default(),
    )
    .unwrap();
    let [row] = &step.output.fragments[..] else {
        panic!("one fragment")
    };
    assert_eq!((row.offset, row.end), (range.start, range.end));
    assert_eq!(row.record, record);
    assert!(step.output.messages.is_empty());
    assert!(step.output.documents.is_empty());
}

#[test]
fn imported_copy_members_keep_original_order_and_do_not_claim_other_parent_messages() {
    let mut copied = message_record("copied", 1);
    copied.copied_for.push(CopiedFor {
        parent: polylogue_model::SessionId::parse("codex:declared-parent").unwrap(),
        child: polylogue_model::SessionId::parse("codex:child").unwrap(),
        source: polylogue_model::PrefixSource {
            input: "original-child-input".into(),
            chain: 4,
            parse_version: "original-reading".into(),
        },
        position: [u64::MAX, u64::MAX - 1],
    });
    let later = message_record("later", 2);
    let mut bytes = serde_json::to_vec(&Record::Message(Box::new(copied))).unwrap();
    bytes.push(b'\n');
    bytes.extend(serde_json::to_vec(&Record::Message(Box::new(later))).unwrap());
    let mut parser = open(Path::new("bundle.jsonl")).unwrap();
    let step = crate::export::fixture::parse(&mut parser, &bytes).unwrap();
    assert_eq!(step.output.messages.len(), 2);
    let [member] = &step.output.prefix_members[..] else {
        panic!("only the observed copy")
    };
    assert_eq!(member.parent.to_string(), "codex:declared-parent");
    assert_eq!(member.child.to_string(), "codex:child");
    assert_eq!(member.message.to_string(), "codex:copied");
    assert_eq!(member.position, [u64::MAX, u64::MAX - 1]);
    let source = member.source.as_ref().unwrap();
    assert_eq!(
        (&*source.input, source.chain, &*source.parse_version),
        ("original-child-input", 4, "original-reading")
    );
}

#[test]
fn a_bundle_must_start_with_its_manifest() {
    const REFUSAL: &str = "a Polylogue bundle starts with its manifest";
    let first_message =
        serde_json::to_vec(&Record::Message(Box::new(message_record("m1", 1)))).unwrap();
    assert_eq!(manifest(first_message.as_slice()).unwrap_err(), REFUSAL);
    assert_eq!(manifest(&b""[..]).unwrap_err(), REFUSAL);
}

/// A message record states its message's time as the newest time; a record
/// without a time, and one of another kind, state none.
#[test]
fn a_message_record_states_its_time_as_the_newest_time() {
    let newest = Bundle.newest_time();
    let mut record = message_record("timed", 1);
    assert_eq!(
        newest(&serde_json::to_vec(&Record::Message(Box::new(record.clone()))).unwrap()),
        None
    );
    record.message.at = Some(polylogue_model::Timestamp::from_unix_ms(1_754_337_660_000).unwrap());
    assert_eq!(
        newest(&serde_json::to_vec(&Record::Message(Box::new(record))).unwrap()),
        Some(1_754_337_660_000)
    );
    assert_eq!(
        newest(&serde_json::to_vec(&Record::TextFragment(Box::new(fragment_record()))).unwrap()),
        None
    );
}
