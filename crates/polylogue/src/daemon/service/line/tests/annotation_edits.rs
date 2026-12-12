use super::*;
use crate::protocol::line::StepAnswer;
use polylogue_model::{Reference, annotation::AnnotationFact};

fn import_claim(d: &TestDaemon, value: &Value) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("claim.jsonl");
    let about = json!({"role":"about","reference":"session:claude-code:claim-subject"});
    let records = [
        json!({"record":"manifest","data":{
            "format":"polylogue-bundle","version":3,
            "selection":{"kind":"query","query":"0".repeat(64)},"selector":"synthetic claim",
            "ran_at":"2026-01-01T00:00:00Z",
            "read_position":{"index_instance":"synthetic","index":100,"inputs":100,"authored":100,"queries":0},
            "counts":{"sessions":1,"messages":0,"documents":0,"events":0,"links":0,"authored":1,"annotations":0,"text_fragments":0,"alternates":0,"alternate_parts":0,"blobs":0},
            "flags":{"format":"jsonl","with_blobs":false,"read":{"view":"transcript"}},
            "enabled_alternates":[],"author":"operator"
        }}),
        json!({"record":"session","data":{
            "ref":"session:claude-code:claim-subject","commit":1,
            "session":{"id":"claude-code:claim-subject","kind":"main","cwd":[]}
        }}),
        json!({"record":"authored","data":{
            "ref":"request:checked-claim","commit":2,"prepared":{
                "request":{"id":"checked-claim","machine":"exported-machine","at":"2026-01-01T00:00:00Z",
                    "authorship":{"author":"operator","via":"cli"},
                    "write":{"write":"assert","annotations":[{"kind":"claim","key":"clock","value":value,
                        "valid_until":null,"links":[about]}]}},
                "outcome":{"id":"checked-claim","repeat":false},
                "effect":{"annotations":[{"id":"checked-claim","root":"checked-claim","kind":"claim",
                    "key":"clock","value":value,"author":"operator","via":"cli","machine":"exported-machine",
                    "created_at":"2026-01-01T00:00:00Z","valid_until":null,"links":[about]}],
                    "alternates":{"alternates":[],"alternate_parts":[]},"saved_rows":[],"deliveries":[],"chats":[],"import_jobs":[]}
            }
        }}),
    ];
    let jsonl = records.map(|record| record.to_string()).join("\n");
    std::fs::write(&path, format!("{jsonl}\n")).unwrap();
    crate::test_answers::ok(
        Call::new("import", json!({"paths":[path]}))
            .id("import-checked-claim")
            .answer(&d.daemon),
    );
}

fn fact(d: &TestDaemon, address: &str) -> AnnotationFact {
    let Reference::Annotation(reference) = Reference::parse(address).unwrap() else {
        panic!("expected an annotation reference");
    };
    d.daemon
        .reads
        .reader()
        .unwrap()
        .annotation(&reference)
        .unwrap()
        .unwrap()
        .fact
}

#[test]
fn edit_preserves_imported_claim_fields_and_root_retries_keep_their_receipt() {
    let d = test_daemon::start("synthetic input");
    let original = json!({
        "text":"A measurement is present",
        "check":{"query":"sessions","expect":"rows"},
        "outcomes":[{"observation":"a session exists","implies":"the measurement can be repeated"}]
    });
    import_claim(&d, &original);
    let root = "annotation:checked-claim";
    let exact = "annotation:checked-claim@checked-claim";
    assert_eq!(fact(&d, exact).value.as_ref(), Some(&original));
    let edit = |text: &str| {
        json!({
            "selection":root,
            "steps":[{"verb":"edit","text":text,"key":"measurement"}]
        })
    };
    let run = |id: &str, text: &str| {
        let written = crate::test_answers::step(line(&d, id, edit(text)));
        let StepAnswer::Wrote(outcome) = written else {
            panic!("expected edit receipt, got {written:?}");
        };
        outcome
    };

    let first = run("edit-claim", "A measurement is available");
    assert!(!first.repeat);
    let current = fact(&d, root);
    let mut expected = original.clone();
    expected["text"] = json!("A measurement is available");
    assert_eq!(current.value, Some(expected));
    assert_eq!(current.key.as_deref(), Some("measurement"));
    assert_eq!(current.id, first.id);
    assert_eq!(fact(&d, exact).value, Some(original));

    let second = run("edit-claim-again", "The measurement can be repeated");
    let replay = run("edit-claim", "A measurement is available");
    assert_eq!(replay.id, first.id);
    assert!(replay.repeat);
    assert_eq!(fact(&d, root).id, second.id);
    let changed = line(&d, "edit-claim", edit("Different intent"));
    assert_eq!(changed.failure().unwrap().code.as_deref(), Some("conflict"));
}

#[test]
fn edit_refuses_a_structured_value_without_editable_text() {
    let d = test_daemon::start("synthetic input");
    let tagged = crate::test_answers::step(line(
        &d,
        "tag-release",
        json!({"selection":"session:claude-code:s1","steps":[{"verb":"tag","name":"release:ready"}]}),
    ));
    let StepAnswer::WroteEach(tagged) = tagged else {
        panic!("expected tag receipt, got {tagged:?}");
    };
    let root = format!("annotation:{}", tagged.id.unwrap());
    let before = fact(&d, &root);
    let report = steps(
        &d,
        "edit-tag",
        json!({"selection":root,"steps":[{"verb":"edit","text":"new label"}]}),
    );
    assert_eq!(report[0]["outcome"]["status"], "failed");
    assert_eq!(report[0]["outcome"]["error"]["code"], "bad_value");
    assert_eq!(fact(&d, &root), before);
}
