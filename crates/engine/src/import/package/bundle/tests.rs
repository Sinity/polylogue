use super::*;
use polylogue_model::bundle::{Format, SessionRecord, TextFragmentRecord};
use serde_json::json;

fn fragment(text: &str) -> Record {
    Record::TextFragment(Box::new(TextFragmentRecord {
        reference: "span:message:codex:source#b=2-3".into(),
        commit: 17,
        fragment: json!({"container": "message:codex:source", "text": text}),
    }))
}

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

#[test]
fn a_bundle_with_text_fragments_imports_its_other_records() {
    let session = polylogue_model::Session::new(
        polylogue_model::SessionId::parse("codex:session").unwrap(),
        polylogue_model::SessionKind::Main,
    );
    let bytes = bundle(
        Counts {
            sessions: 1,
            text_fragments: 2,
            ..Counts::default()
        },
        &[
            Record::Session(SessionRecord {
                reference: format!("session:{}", session.id),
                commit: 1,
                session,
                copy_sources: Vec::new(),
            }),
            fragment("A"),
            fragment("B"),
        ],
    );
    let w = polylogue_testkit::ClaudeHome::new();
    let path = w.dir.path().join("fragments.jsonl");
    std::fs::write(&path, &bytes).unwrap();
    let (mut engine, _lock) = crate::import::tests::engine(&w, 64);
    let report = engine.import(&[path]).unwrap();
    assert!(report.refused.is_empty(), "{report:?}");
    assert!(report.work.errors.is_empty(), "{report:?}");
    assert_eq!(report.packages[0].sessions, 1);
    assert_eq!(
        w.count("SELECT sum(count) AS n FROM parse_unused WHERE item GLOB '*text_fragment*'"),
        2
    );
}
