use super::*;

fn fragment(start: u64, text: &str) -> TextFragment {
    let container = Reference::Message(crate::MessageId::parse("codex:source").unwrap());
    let end = start + text.len() as u64;
    TextFragment {
        source_version: TextSourceVersion::ContentHash {
            record: container.clone(),
            hash: BlobHash::of(b"source identity"),
        },
        coverage: TextFragmentRange {
            start,
            end,
            total_bytes: None,
        },
        text: text.into(),
        text_hash: BlobHash::of(text.as_bytes()),
        provenance: TextFragmentSource {
            spans: vec![TextSpanOrigin {
                reference: Reference::Span {
                    container: Box::new(container.clone()),
                    unit: SpanUnit::Bytes,
                    start,
                    end,
                },
                start,
                end,
            }],
            sources: vec![],
            imports: vec![],
        },
        container,
    }
}

#[test]
fn document_separator_fragment_retains_its_exact_declared_range() {
    let mut value = fragment(1, "\n\n");
    value.container = Reference::Document(crate::DocumentId::parse("codex:document").unwrap());
    value.source_version = TextSourceVersion::ContentHash {
        record: value.container.clone(),
        hash: BlobHash::of(b"document value identity"),
    };
    value.provenance.spans[0].reference = value.reference();
    assert_eq!(
        value.reference().to_string(),
        "span:document:codex:document#b=1-3"
    );
    let record = TextFragmentRecord {
        reference: value.reference().to_string(),
        commit: 99,
        fragment: value,
    };
    record.validate().unwrap();
    let encoded = serde_json::to_vec(&record).unwrap();
    assert_eq!(record, serde_json::from_slice(&encoded).unwrap());
}

#[test]
fn partial_selection_carries_no_unselected_body() {
    let mut value = fragment(7, "KEEP");
    value.text = "SECRET KEEP SECRET".into();
    value.coverage.start = 0;
    value.coverage.end = value.text.len() as u64;
    value.text_hash = BlobHash::of(value.text.as_bytes());
    assert_eq!(value.validate(), Err(TextFragmentError::Origin));
    let value = fragment(7, "KEEP");
    let encoded = serde_json::to_value(&value).unwrap();
    assert_eq!(encoded["coverage"].get("total_bytes"), None);
    assert_eq!(
        serde_json::from_value::<TextFragment>(encoded.clone()).unwrap(),
        value
    );
    let mut injected = encoded;
    injected
        .as_object_mut()
        .unwrap()
        .insert("verified".into(), serde_json::json!(true));
    assert_eq!(
        serde_json::from_value::<TextFragment>(injected)
            .unwrap_err()
            .to_string(),
        "unknown field `verified`, expected one of `container`, `source_version`, `coverage`, `text`, `text_hash`, `provenance`"
    );
}

#[test]
fn text_fragment_exact_revision_never_resolves_a_current_root() {
    let mut value = fragment(0, "x");
    value.container = Reference::Annotation(crate::RevisionReference {
        root: "annotation".into(),
        revision: None,
    });
    value.source_version = TextSourceVersion::ExactRevision {
        reference: value.container.clone(),
    };
    value.provenance.spans[0].reference = value.reference();
    assert_eq!(value.validate(), Err(TextFragmentError::SourceVersion));
    value.container = Reference::Annotation(crate::RevisionReference::exact(
        "annotation".into(),
        "revision".into(),
    ));
    value.source_version = TextSourceVersion::ExactRevision {
        reference: value.container.clone(),
    };
    value.provenance.spans[0].reference = value.reference();
    assert_eq!(value.validate(), Ok(()));
}

#[test]
fn portable_fragment_keeps_versioned_identity() {
    let selected = fragment(1, "😀");
    let record = crate::bundle::Record::TextFragment(Box::new(TextFragmentRecord {
        reference: selected.reference().to_string(),
        commit: 17,
        fragment: selected.clone(),
    }));
    record.validate().unwrap();
    assert_eq!(record.reference(), Some("span:message:codex:source#b=1-5"));
    assert_eq!(record.commit(), Some(17));
    let mut counts = crate::bundle::Counts::default();
    assert!(counts.count_output(&record).is_err());
    assert!(counts.is_empty());
    counts.count_record(&record).unwrap();
    assert_eq!(counts.text_fragments, 1);
    let wire = serde_json::to_value(&record).unwrap();
    assert_eq!(wire["record"], "text_fragment");
    assert_eq!(
        serde_json::from_value::<crate::bundle::Record>(wire).unwrap(),
        record
    );
    let mut with_total = selected.clone();
    with_total.coverage.total_bytes = Some(8);
    with_total.provenance.spans.clear();
    assert_eq!(with_total.content_key(), selected.content_key());
    let mut different_version = selected.clone();
    different_version.source_version = TextSourceVersion::ContentHash {
        record: selected.container.clone(),
        hash: BlobHash::of(b"another complete source"),
    };
    assert_ne!(different_version.content_key(), selected.content_key());
    let conflict = fragment(1, "xxxx");
    assert_ne!(conflict.content_key(), selected.content_key());
}
