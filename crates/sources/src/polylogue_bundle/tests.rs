use super::*;
use polylogue_model::{CopyMode, CopyRun, Message, bundle::*, injection::*};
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
        owner: message.session.clone(),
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

#[test]
fn bundle_import_keeps_stated_hook_fields_declared() {
    let mut records = [message_record("first", 21), message_record("second", 22)];
    records[0].owner = polylogue_model::SessionId::parse("codex:owner").unwrap();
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
        assert_eq!(row.session(), &record.owner);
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
fn imported_copy_members_keep_original_order_and_do_not_claim_other_parent_messages() {
    let mut copied = message_record("copied", 1);
    copied.commit = 2;
    let run = CopyRun {
        parent: polylogue_model::SessionId::parse("codex:declared-parent").unwrap(),
        child: polylogue_model::SessionId::parse("codex:child").unwrap(),
        mode: CopyMode::FromChain,
        source: polylogue_model::PrefixSource {
            input: "original-child-input".into(),
            chain: 4,
            parse_version: "original-reading".into(),
        },
    };
    copied.copied_for.push(CopiedFor {
        run: run.clone(),
        position: [u64::MAX, u64::MAX - 1],
        agreeing_blocks: None,
    });
    let later = message_record("later", 2);
    let listed = CopyRun {
        mode: CopyMode::Listed,
        source: polylogue_model::PrefixSource {
            input: "original-listed-input".into(),
            ..run.source.clone()
        },
        ..run.clone()
    };
    let session = Record::Session(SessionRecord {
        reference: "session:codex:child".into(),
        commit: 1,
        session: polylogue_model::Session::new(
            run.child.clone(),
            polylogue_model::SessionKind::Main,
        ),
        copy_sources: vec![
            CopyDeclaration {
                run: listed.clone(),
                expected_members: Some(0),
            },
            CopyDeclaration {
                run: run.clone(),
                expected_members: Some(2),
            },
        ],
    });
    let mut bytes = serde_json::to_vec(&session).unwrap();
    bytes.push(b'\n');
    bytes.extend(serde_json::to_vec(&Record::Message(Box::new(copied))).unwrap());
    bytes.push(b'\n');
    bytes.extend(serde_json::to_vec(&Record::Message(Box::new(later))).unwrap());
    let mut parser = open(Path::new("bundle.jsonl")).unwrap();
    let step = crate::export::fixture::parse(&mut parser, &bytes).unwrap();
    assert_eq!(step.output.messages.len(), 2);
    assert_eq!(
        step.output.copies,
        [
            CopyObservation::Source {
                run: listed.map_source(Some),
                expected_members: Some(0)
            },
            CopyObservation::Source {
                run: run.clone().map_source(Some),
                expected_members: Some(2)
            },
            CopyObservation::Member {
                run: run.map_source(Some),
                message: polylogue_model::MessageId::parse("codex:copied").unwrap(),
                position: [u64::MAX, u64::MAX - 1],
                agreeing_blocks: None,
            },
        ]
    );
}

#[test]
fn link_import_uses_its_recorded_hint() {
    let link = polylogue_model::Link {
        kind: polylogue_model::LinkKind::Fork,
        copies_prefix: true,
        reason: None,
        parent: polylogue_model::SessionId::parse("codex:parent").unwrap(),
        child: polylogue_model::SessionId::parse("codex:child").unwrap(),
        branch_point: Some(polylogue_model::MessageId::parse("codex:point").unwrap()),
        call_id: None,
        evidence: "observed fork".into(),
    };
    for recorded_copy in [false, true] {
        let record = Record::Link(LinkRecord {
            reference: LinkRecord::reference(&link),
            commit: 1,
            link: link.clone(),
            recorded_copy,
        });
        let bytes = serde_json::to_vec(&record).unwrap();
        let mut parser = open(Path::new("bundle.jsonl")).unwrap();
        let step = crate::export::fixture::parse(&mut parser, &bytes).unwrap();
        let mut expected = link.clone();
        expected.copies_prefix = recorded_copy;
        assert_eq!(step.output.links, [expected]);
        assert!(step.output.copies.is_empty());
    }
}

#[test]
fn a_bundle_must_start_with_its_manifest() {
    let first_message =
        serde_json::to_vec(&Record::Message(Box::new(message_record("m1", 1)))).unwrap();
    assert!(manifest(first_message.as_slice()).is_none());
    assert!(manifest(&b""[..]).is_none());
}

#[test]
fn a_manifest_reports_its_unsupported_version_before_decoding_its_body() {
    for version in [
        polylogue_model::bundle::VERSION - 1,
        polylogue_model::bundle::VERSION + 1,
    ] {
        let bytes = serde_json::to_vec(&serde_json::json!({
            "record":"manifest",
            "data":{"format":"polylogue-bundle", "version":version, "old_or_future_field":true}
        }))
        .unwrap();
        assert_eq!(
            manifest(bytes.as_slice()).unwrap().unwrap_err(),
            polylogue_model::bundle::BundleError::UnsupportedVersion { found: version }.to_string()
        );
    }
}

/// A message record states its message's time as the newest time; a record
/// without a time, and one of another kind, state none.
#[test]
fn a_message_record_states_its_time_as_the_newest_time() {
    let mut record = message_record("timed", 1);
    let untimed = Record::Message(Box::new(record.clone()));
    record.message.at = Some(polylogue_model::Timestamp::from_unix_ms(1_754_337_660_000).unwrap());
    record.message.at_quality = polylogue_model::TimeQuality::Intrinsic;
    record.message.at_precision = Some(polylogue_model::Precision::Second);
    record.source_version = record.message.content_hash().unwrap();
    record.injections[0].source_version = record.source_version;
    for (record, expected) in [
        (untimed, None),
        (Record::Message(Box::new(record)), Some(1_754_337_660_000)),
        (
            Record::TextFragment(Box::new(TextFragmentRecord {
                reference: "span:message:codex:source#b=5-8".into(),
                commit: 999,
                fragment: json!({}),
            })),
            None,
        ),
    ] {
        let bytes = serde_json::to_vec(&record).unwrap();
        let mut sink = crate::export::fixture::Counter::default();
        let stats = Bundle(None)
            .scan("synthetic", &mut std::io::Cursor::new(bytes), &mut sink)
            .unwrap();
        assert_eq!((stats.elements, sink.newest_at), (1, expected));
    }
}

/// A bundle names a message by the ID it was shown with, and no bundle
/// record states how that ID was made: a message spelled like a content
/// name or a scoped ID imports as the exporter's own ID and is never
/// rebound by the importing archive's session aliases.
#[test]
fn a_bundle_message_imports_under_its_exported_id_whatever_it_is_spelled_like() {
    let records = [
        message_record("session~user-0123456789abcdef-0", 1),
        message_record("7:session#id:1:x", 2),
    ];
    let mut bytes = Vec::new();
    for record in &records {
        // A bundle written before IDs had kinds: the record has no such field.
        let value = serde_json::to_value(Record::Message(Box::new(record.clone()))).unwrap();
        assert!(!value.to_string().contains("id_kind"));
        bytes.extend(serde_json::to_vec(&value).unwrap());
        bytes.push(b'\n');
    }
    let mut parser = open(std::path::Path::new("bundle.jsonl")).unwrap();
    let step = crate::export::fixture::parse(&mut parser, &bytes).unwrap();
    let found: Vec<_> = step
        .output
        .messages
        .iter()
        .map(|row| (row.message.id.to_string(), row.id_kind))
        .collect();
    assert_eq!(
        found,
        [
            (
                "codex:session~user-0123456789abcdef-0".to_owned(),
                polylogue_model::IdKind::Native
            ),
            (
                "codex:7:session#id:1:x".to_owned(),
                polylogue_model::IdKind::Native
            ),
        ]
    );
}

/// An empty list of evicted messages in a bundle says that the source
/// recorded none of them; a list that names messages is kept.
#[test]
fn a_bundled_compaction_with_an_empty_evicted_list_imports_as_not_recorded() {
    let record = |id: &str, evicted: serde_json::Value| {
        serde_json::to_string(&json!({"record":"event", "data":{
            "ref":format!("event:{id}"), "commit":1,
            "identity":{"id":id, "sources":[
                {"input":"original", "source":"codex", "source_chain":1}
            ]},
            "event":{"session":"codex:session", "kind":"compaction", "data":{"evicted":evicted}}
        }}))
        .unwrap()
    };
    let bytes = format!(
        "{}\n{}\n",
        record("empty", json!([])),
        record("named", json!(["codex:gone"]))
    );
    let mut parser = open(std::path::Path::new("bundle.jsonl")).unwrap();
    let step = crate::export::fixture::parse(&mut parser, bytes.as_bytes()).unwrap();
    let evicted: Vec<_> = step
        .output
        .events
        .iter()
        .map(|row| row.event.data["evicted"].clone())
        .collect();
    assert_eq!(evicted, [json!(null), json!(["codex:gone"])]);
}

#[test]
fn unsupported_stored_bundle_record_reports_malformed_not_callback() {
    let bytes = serde_json::to_vec(&serde_json::json!({
        "record": "manifest",
        "data": {
            "format": "polylogue-bundle",
            "version": 2,
            "query": "query:synthetic"
        }
    }))
    .unwrap();
    let mut sink = crate::export::fixture::Counter::default();
    let error = Bundle(None)
        .scan("synthetic", &mut std::io::Cursor::new(bytes), &mut sink)
        .unwrap_err();
    assert!(matches!(error, ScanError::Malformed(_)), "{error:?}");
    assert!(error.to_string().contains("query"), "{error}");
    let valid = serde_json::to_vec(&Record::Message(Box::new(message_record("m1", 1)))).unwrap();
    let callback = visit(&mut std::io::Cursor::new(valid), |_, _, _| {
        Err("sink failed".into())
    })
    .unwrap_err();
    assert!(
        matches!(callback, ScanError::Callback(ref message) if message == "sink failed"),
        "{callback:?}"
    );
}

#[test]
fn archived_annotations_replay_without_reimporting_or_losing_the_query() {
    let identity = "ab".repeat(32);
    let mut header = json!({"record":"manifest","data":{
        "format":"polylogue-bundle","version":2,
        "query":format!("query:{identity}"),"query_text":"annotations where kind:note",
        "ran_at":"2026-01-02T03:04:05.678Z",
        "read_position":{"index_instance":"archive","index":1,"inputs":2,"authored":3,"queries":4},
        "counts":{"sessions":0,"messages":0,"documents":0,"events":0,"links":0,
            "authored":0,"runs":0,"annotations":1,"alternates":0,"alternate_parts":0,
            "text_fragments":0,"blobs":0},
        "flags":{"format":"jsonl","with_blobs":false,"read":{}},
        "enabled_alternates":[],"author":"operator"
    }});
    let note = json!({"record":"annotation","data":{"ref":"annotation:n@n","annotation":{
        "id":"n","root":"n","kind":"note","key":null,"value":"Original note",
        "author":"operator","via":"import","machine":"archive",
        "created_at":"2025-01-02T03:04:05.678Z","valid_until":null,
        "links":[{"role":"about","reference":"session:codex:example","seen_hash":null}]
    }}});
    let input = format!("{header}\n{note}\n");
    assert!(manifest(input.as_bytes()).unwrap().is_err());
    assert!(visit(&mut input.as_bytes(), |_, _, _| Ok(())).is_err());
    let converted = archived::convert(header.to_string().as_bytes()).unwrap();
    assert_eq!(
        converted.selection,
        BundleSelection::Query {
            query: polylogue_model::BlobHash([0xab; 32])
        }
    );
    assert_eq!(converted.selector, "annotations where kind:note");
    assert_eq!(converted.read_position.to_string(), "archive:1:2:3:4");
    assert_eq!(converted.ran_at.unix_ms(), 1_767_323_045_678);
    assert_eq!(converted.execution, None);
    let mut parser = open(Path::new("bundle.jsonl")).unwrap();
    let rejected = crate::export::fixture::parse(&mut parser, input.as_bytes()).unwrap();
    assert!(!rejected.counts.unreadable.is_empty());
    let bytes = migrate_header(input.as_bytes()).unwrap().unwrap();
    let mut parser = Parse::Export(Box::new(with_manifest(bytes)));
    let step = crate::export::fixture::parse(&mut parser, input.as_bytes()).unwrap();
    assert_eq!(step.counts.used["manifest"], 1);
    assert_eq!(
        step.counts.skipped["authored: historical state restored by import"],
        1
    );
    assert!(step.counts.unreadable.is_empty());
    let message =
        serde_json::to_string(&Record::Message(Box::new(message_record("m", 1)))).unwrap();
    for other in [
        String::new(),
        "[]".into(),
        header.to_string(),
        format!("{input}{note}"),
        format!("{header}\n{message}"),
        format!("{header}\n{{"),
    ] {
        assert!(migrate_header(other.as_bytes()).unwrap().is_none());
    }
    header["data"]["future"] = json!(true);
    assert!(
        migrate_header(format!("{header}\n{note}").as_bytes())
            .unwrap()
            .is_none()
    );
    struct Broken;
    impl std::io::Read for Broken {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("broken storage"))
        }
    }
    assert!(migrate_header(Broken).is_err());
}
