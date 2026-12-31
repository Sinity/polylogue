//! `first_seen` and `seen_by`: what Polylogue had, and when.

use super::*;
use polylogue_testkit::{ClaudeHome, claude_user};

fn query(home: &ClaudeHome, text: &str) -> Result<Value, Failure> {
    let pool = home.reads();
    let reader = pool.reader().unwrap();
    let mut request = ask(text);
    let fields = vec!["id".into(), "first_seen".into()];
    request.fields = &fields;
    request.page_size = Some(100);
    run(&reader, request)
}

#[test]
fn seen_by_reads_the_rows_polylogue_had_then() {
    let home = ClaudeHome::new();
    home.append("a.jsonl", &claude_user("a1", "a", "first prompt"));
    let (mut engine, lock) = home.engine(64 << 20);
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let first = query(&home, "messages | sort by first_seen").unwrap();
    let then = first["rows"][0]["first_seen"].as_str().unwrap().to_owned();
    // Each capture receives an explicit observation clock; elapsed wall time
    // does not advance the clock captured by the previous engine.
    drop(engine);
    drop(lock);
    let mut config = home.config(64 << 20);
    config.clock = polylogue_model::WallClock::fixed("2026-10-07T10:00:01Z".parse().unwrap());
    let (archive, _lock) = polylogue_store::Archive::open_or_create(&home.root).unwrap();
    let mut engine = polylogue_engine::Engine::new(config, archive).unwrap();
    home.append("a.jsonl", &claude_user("a2", "a", "second prompt"));
    assert!(engine.run_until_idle().unwrap().errors.is_empty());
    let all = query(&home, "messages | sort by first_seen").unwrap();
    assert_eq!(all["count"], 2);
    assert_eq!(all["rows"][0]["first_seen"], then.as_str(), "{all}");
    assert_eq!(
        all["rows"][1]["first_seen"], "2026-10-07T10:00:01Z",
        "{all}"
    );
    let until_then = query(&home, &format!("messages where seen_by:{then}")).unwrap();
    assert_eq!(until_then["count"], 1, "{until_then}");
    assert_eq!(until_then["rows"][0]["id"], first["rows"][0]["id"]);
    let session = query(&home, "sessions | sort by first_seen").unwrap();
    assert_eq!(session["rows"][0]["first_seen"], then.as_str());
    let refused = query(&home, &format!("sessions where seen_by:{then}")).unwrap_err();
    assert_eq!(refused.code(), "invalid_query");
}

/// A note written and then withdrawn, read as of between the two: as it
/// stood then, current and not withdrawn, in its membership, its
/// projected standing and a condition on it alike.
#[test]
fn an_annotation_read_as_of_a_time_stands_as_it_stood_then() {
    let w = morrow();
    // The fixture's requests are a millisecond apart: read as of the
    // note's own time, before its withdrawal.
    w.note(
        "note",
        None,
        Some("an early note"),
        "session:claude-code:7f3a2c10-0002-4000-8000-000000000002",
    );
    let note = q(&w, "annotations where kind:note")["rows"][0].clone();
    let reference = note["reference"].as_str().unwrap().to_owned();
    let written = note["created_at"].as_str().unwrap().to_owned();
    w.user(polylogue_model::user::UserWrite::WithdrawAnnotations {
        targets: vec![polylogue_model::Reference::parse(&reference).unwrap()],
        reason: None,
    })
    .unwrap();
    assert_eq!(q(&w, "annotations where kind:note")["outcome"], "empty");
    let then = format!("annotations where kind:note seen_by:{written}");
    let v = q(
        &w,
        &format!("{then} | fields reference, current, withdrawn"),
    );
    assert_eq!(
        v["rows"],
        json!([{"reference": reference, "current": true, "withdrawn": false}]),
        "{v}"
    );
    assert_eq!(q(&w, &format!("{then} current:true"))["count"], 1);
    assert_eq!(q(&w, &format!("{then} withdrawn:true"))["outcome"], "empty");
}

#[test]
fn old_wording_keeps_its_hit_and_attaches_only_reachable_current_links() {
    use polylogue_model::{
        RevisionReference,
        annotation::{
            AnnotationKind, AnnotationPatch, Change, LinkRole, NewAnnotation, NewAnnotationLink,
        },
        user::UserWrite,
    };
    let w = morrow();
    let target = "session:claude-code:7f3a2c10-0002-4000-8000-000000000002";
    w.note("note", None, Some("retired wording"), target);
    let initial = q(&w, "annotations where kind:note");
    let note = &initial["rows"][0];
    let id = note["id"].as_str().unwrap();
    let written = note["created_at"].as_str().unwrap();
    let revise = |base: &str, text: &str| {
        w.user(UserWrite::ReviseAnnotations {
            bases: vec![RevisionReference::exact(id.to_owned(), base.to_owned())],
            patch: AnnotationPatch {
                value: Change::Set(Value::String(text.to_owned())),
                ..Default::default()
            },
            patches: Vec::new(),
            additions: Vec::new(),
        })
        .unwrap()
    };
    let middle = revise(id, "intermediate");
    let last = revise(&middle, "adopted");
    w.note("note", None, Some("independent"), target);
    let selection = "annotations where kind:note current:* value:retired";
    let related = "with links(record,role,target,record_value)";
    let hit = q(&w, selection);
    let enriched = q(&w, &format!("{selection} {related}"));
    assert_eq!(enriched["count"], hit["count"]);
    assert_eq!(enriched["rows"][0]["id"], id);
    assert_eq!(
        enriched["rows"][0]["links"],
        json!([{
            "record": format!("annotation:{id}@{last}"),
            "record_value":"adopted",
            "role":"revises",
            "target": format!("annotation:{id}@{middle}")
        }]),
        "{enriched}"
    );
    let current = format!("annotation:{id}@{last}");
    let objection = w
        .user(UserWrite::Assert {
            annotations: vec![NewAnnotation {
                kind: AnnotationKind::Note,
                key: None,
                value: Some("contrary evidence".into()),
                valid_until: None,
                links: vec![NewAnnotationLink {
                    role: LinkRole::Challenges,
                    reference: polylogue_model::Reference::parse(&current).unwrap(),
                }],
            }],
        })
        .unwrap();
    let both = q(&w, &format!("{selection} {related}"));
    let links = both["rows"][0]["links"].as_array().unwrap();
    assert_eq!(links.len(), 2);
    assert!(links.contains(&enriched["rows"][0]["links"][0]));
    let objection = format!("annotation:{objection}@{objection}");
    assert!(links.contains(&json!({"record":objection,"role":"challenges","target":current,"record_value":"contrary evidence"})));
    w.user(UserWrite::WithdrawAnnotations {
        targets: vec![polylogue_model::Reference::parse(&objection).unwrap()],
        reason: None,
    })
    .unwrap();
    let after = q(&w, &format!("{selection} {related}"));
    assert_eq!(after["rows"], enriched["rows"]);
    let then = q(
        &w,
        &format!("annotations where kind:note seen_by:{written} {related}"),
    );
    assert_eq!(then["rows"][0]["id"], id);
    assert_eq!(then["rows"][0]["links"], json!([]), "{then}");
}

#[test]
fn old_wording_shows_both_current_branches_and_the_targets_of_a_resolution() {
    use polylogue_model::{
        RevisionReference, Timestamp,
        annotation::{AnnotationPatch, Change},
        authorship::Channel,
        user::UserWrite,
    };
    let w = morrow();
    let root = w.note(
        "note",
        None,
        Some("retired wording"),
        "session:claude-code:7f3a2c10-0002-4000-8000-000000000002",
    );
    let selection = "annotations where kind:note current:* value:retired";
    let related = format!("{selection} with links(record,role,target,record_value)");
    let revise = |bases: &[&str], value: &str| UserWrite::ReviseAnnotations {
        bases: bases
            .iter()
            .map(|base| RevisionReference::exact(root.clone(), (*base).to_owned()))
            .collect(),
        patch: AnnotationPatch {
            value: Change::Set(value.into()),
            ..Default::default()
        },
        patches: Vec::new(),
        additions: Vec::new(),
    };
    let first = w.user(revise(&[&root], "keep")).unwrap();
    // An independently edited markup document can legitimately fork.
    let mut request = polylogue_store::fixture::authored::operator_request(
        "other-branch".into(),
        revise(&[&root], "remove"),
    );
    request.authorship.via = Channel::Markup;
    request.at = Timestamp::from_unix_ms(3).unwrap();
    let second = w.writer.archive().user(request).unwrap().id;
    let edge = |from: &str, to: &str, value: &str| {
        json!({
            "record": format!("annotation:{root}@{from}"),
            "role": "revises",
            "target": format!("annotation:{root}@{to}"),
            "record_value": value
        })
    };
    let branches = q(&w, &related);
    let links = branches["rows"][0]["links"].as_array().unwrap();
    assert_eq!(branches["count"], 1);
    assert_eq!(links.len(), 2);
    for (id, value) in [(&first, "keep"), (&second, "remove")] {
        assert!(links.contains(&edge(id, &root, value)), "{branches}");
    }
    let keep = || {
        let pool = w.reads().unwrap();
        save_rows(&pool.reader().unwrap(), ask(&related)).unwrap()
    };
    let saved = keep();
    let final_id = w.user(revise(&[&first, &second], "replace")).unwrap();
    let resolved = q(&w, &related);
    let links = resolved["rows"][0]["links"].as_array().unwrap();
    assert_eq!(links.len(), 2);
    for id in [&first, &second] {
        assert!(
            links.contains(&edge(&final_id, id, "replace")),
            "{resolved}"
        );
    }
    // The parent and count are unchanged, but each saved answer must
    // retain the exact evidence at its own cut.
    let later = keep();
    assert_eq!(saved["rows"], branches["rows"]);
    assert_eq!(later["rows"], resolved["rows"]);
    assert_ne!(saved["rows"], later["rows"]);
    let compact = q(&w, &format!("{selection} with links()"));
    assert!(
        compact["rows"][0]["links"]
            .as_array()
            .unwrap()
            .iter()
            .all(|l| l.get("record_value").is_none())
    );
}
