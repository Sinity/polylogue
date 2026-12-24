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
        let StepAnswer::Revised(outcome) = written else {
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

#[test]
fn annotation_targets_are_distinct_while_the_line_keeps_each_occurrence() {
    use polylogue_model::user::UserWrite;
    let d = two_sessions();
    let a = "session:claude-code:s1";
    let b = "session:claude-code:s2";
    let tag = |id: &str| {
        let reply = crate::test_answers::step(line(
            &d,
            id,
            json!({"references":[b,a,b], "steps":[{"verb":"tag","name":"verified"}]}),
        ));
        let StepAnswer::WroteEach(outcome) = reply else {
            panic!("expected a tag receipt, got {reply:?}");
        };
        outcome
    };
    let first = tag("tag-occurrences");
    assert_eq!((first.targets, first.written), (2, 2));
    assert!(first.already.is_empty());
    let repeat = tag("tag-occurrences");
    assert!(repeat.repeat);
    assert_eq!(repeat.id, first.id);
    assert_eq!((repeat.targets, repeat.written), (2, 2));
    let existing = tag("same-tag");
    assert_eq!((existing.targets, existing.written), (2, 0));
    assert_eq!(existing.already, [b, a]);

    let reader = d.daemon.reads.reader().unwrap();
    let request = reader.user_request("tag-occurrences").unwrap().unwrap();
    let UserWrite::ResolveLine {
        resolved: Some(positions),
        ..
    } = request.write
    else {
        panic!("expected the fixed line");
    };
    assert_eq!(
        positions
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        [b, a, b]
    );
}

#[test]
fn bulk_edit_preserves_independent_checks_and_reads_evaluate_current_rows() {
    let d = test_daemon::start("synthetic input");
    let create = |id: &str, expect: &str| {
        let reply = crate::test_answers::step(line(
            &d,
            id,
            json!({
                "selection":"session:claude-code:s1",
                "steps":[{"verb":"note","as":"claim","text":"Before","check":"sessions","expect":expect}]
            }),
        ));
        let StepAnswer::WroteEach(outcome) = reply else {
            panic!("{reply:?}")
        };
        format!("annotation:{}", outcome.id.unwrap())
    };
    let a = create("positive", "rows");
    let b = create("negative", "no_rows");
    let edit = json!({"references":[a,b],"steps":[{"verb":"edit","text":"After"}]});
    for repeated in [false, true] {
        let reply = crate::test_answers::step(line(&d, "both", edit.clone()));
        let StepAnswer::Revised(outcome) = reply else {
            panic!("{reply:?}")
        };
        assert_eq!((outcome.written, outcome.repeat), (2, repeated));
    }
    for (address, expect, state) in [(&a, "rows", "holds"), (&b, "no_rows", "fails")] {
        let current = fact(&d, address);
        assert_eq!(
            current.value,
            Some(json!({"text":"After","check":{"query":"sessions","expect":expect}}))
        );
        let reply = crate::test_answers::step(line(
            &d,
            &format!("read-{expect}"),
            json!({
                "selection":address,"steps":[{"verb":"read"}]
            }),
        ));
        let StepAnswer::Read(page) = reply else {
            panic!("{reply:?}")
        };
        let result = page
            .document
            .items
            .iter()
            .find_map(|item| match &item.kind {
                polylogue_model::read::ItemKind::Other { data, .. } => data.get("checks"),
                _ => None,
            })
            .unwrap();
        assert_eq!(result[&current.id]["state"], state);
    }
}

#[test]
fn annotation_lines_isolate_bad_input_and_undo_once() {
    let d = two_sessions();
    let input = [
        r#"{"kind":"note","value":"first","links":[{"role":"about","reference":"session:claude-code:s1"}]}"#,
        r#"{"kind":"note","author":"operator","value":"refused-private","links":[]}"#,
        r#"{"kind":"outcome","value":"invalid","links":[{"role":"about","reference":"session:claude-code:s1"}]}"#,
        r#"{"kind":"finding","value":"second","links":[{"role":"about","reference":"session:claude-code:s2"}]}"#,
    ].join("\n");
    let request = json!({"steps":[{"verb":"import-lines","lines":input}]});
    for repeat in [false, true] {
        let result = steps(&d, "import-lines", request.clone());
        let outcome = &result[0]["outcome"];
        assert_eq!(outcome["status"], "done", "{result:?}");
        assert_eq!(outcome["undo"].as_array().unwrap().len(), 1);
        let reply = &outcome["reply"]["reply"];
        assert_eq!(reply["accepted"], json!([1, 4]));
        assert_eq!(reply["refused"][0]["line"], 2);
        assert_eq!(reply["refused"][1]["line"], 3);
        assert_eq!(reply["outcome"]["repeat"], repeat);
    }
    let reader = d.daemon.reads.reader().unwrap();
    for id in ["import-lines", "import-lines-1"] {
        let written = reader.user_request(id).unwrap().unwrap();
        assert!(
            !serde_json::to_string(&written)
                .unwrap()
                .contains("refused-private")
        );
    }
    drop(reader);
    assert_eq!(count(&d, "annotations where kind:note"), 1);
    assert_eq!(count(&d, "annotations where kind:finding"), 1);
}

#[test]
fn a_line_links_to_the_record_of_an_earlier_line() {
    let d = two_sessions();
    let input = [
        r#"{"kind":"claim","value":"The clock drifts","links":[{"role":"about","reference":"session:claude-code:s1"}]}"#,
        r#"{"kind":"finding","author":"operator","value":"refused","links":[]}"#,
        r#"{"kind":"finding","value":"It drifts by a second","links":[{"role":"about","reference":"session:claude-code:s1"},{"role":"supports","reference":"line:1"}]}"#,
        r#"{"kind":"finding","value":"It does not","links":[{"role":"about","reference":"session:claude-code:s1"},{"role":"challenges","reference":"line:3"}]}"#,
        r#"{"kind":"finding","value":"Built on nothing","links":[{"role":"about","reference":"session:claude-code:s1"},{"role":"supports","reference":"line:2"}]}"#,
    ].join("\n");
    let result = steps(
        &d,
        "linked",
        json!({"steps":[{"verb":"import-lines","lines":input}]}),
    );
    let reply = &result[0]["outcome"]["reply"]["reply"];
    assert_eq!(reply["accepted"], json!([1, 3, 4]), "{result:?}");
    assert_eq!(reply["refused"][1]["line"], 5);
    assert!(
        reply["refused"][1]["reason"]
            .as_str()
            .unwrap()
            .contains("line:2")
    );
    assert_eq!(
        count(&d, "annotations where links_to:annotation:linked-1.1"),
        1
    );
    assert_eq!(count(&d, "annotations where standing:challenged"), 1);
}
