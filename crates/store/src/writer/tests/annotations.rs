use super::*;
use polylogue_model::{
    Author, Reference,
    annotation::{AnnotationFact, AnnotationKind, AnnotationLink, LinkRole},
};

fn fact(root: &str, id: &str, kind: AnnotationKind, links: &[(LinkRole, &str)]) -> AnnotationFact {
    AnnotationFact {
        id: id.into(),
        root: root.into(),
        kind,
        key: None,
        value: Some(serde_json::json!(id)),
        author: Author::Unattributed,
        via: polylogue_model::authorship::Channel::Import,
        machine: "synthetic-host".into(),
        created_at: Some(polylogue_model::Timestamp::from_unix_ms(1).unwrap()),
        valid_until: None,
        links: links
            .iter()
            .map(|(role, reference)| AnnotationLink {
                role: *role,
                reference: Reference::parse(reference).unwrap(),
                seen_hash: None,
                quote: None,
                reading_version: None,
            })
            .collect(),
    }
}

fn restore(archive: &TestArchive, fact: AnnotationFact) {
    archive
        .writer
        .archive()
        .restore_annotation(fact, None)
        .unwrap();
}

fn selected(reader: &crate::Reader<'_>, text: &str) -> Vec<String> {
    let options =
        crate::fixture::options::query_options("2026-10-29T12:00:00Z", "UTC", 4, &["codex"]);
    let selection = reader.prepare_query_selection(text, &options).unwrap();
    let program = selection.program();
    let mut ids: Vec<_> = reader
        .query_rows(program)
        .unwrap()
        .into_iter()
        .map(|row| row["id"].as_str().unwrap().to_owned())
        .collect();
    ids.sort();
    ids
}

#[test]
fn quoted_span_citations_must_match_the_source_before_the_note_is_written() {
    use polylogue_model::{
        annotation::{AnnotationPatch, Change, NewAnnotation, NewAnnotationLink},
        user::UserWrite,
    };

    let archive = test_archive();
    let writer = archive.writer.archive();
    let write_note = |id: &str, text: &str| {
        writer.user(crate::fixture::authored::operator_request(
            id.into(),
            UserWrite::Assert {
                annotations: vec![NewAnnotation {
                    kind: AnnotationKind::Note,
                    key: None,
                    value: Some(serde_json::json!(text)),
                    valid_until: None,
                    links: vec![NewAnnotationLink {
                        role: LinkRole::About,
                        reference: Reference::parse("repo:synthetic").unwrap(),
                    }],
                }],
            },
        ))
    };
    let source = "the valve was closed";
    let span = "span:annotation:source@source#c=0-20";
    write_note("source", source).unwrap();
    let exact = format!("Claim.[^1]\n\n[^1]: \"{source}\" <{span}>");
    write_note("matching", &exact).unwrap();

    for (id, text) in [
        (
            "contradiction",
            format!("Claim.[^1]\n\n[^1]: \"the valve was open\" <{span}>"),
        ),
        (
            "contradiction-after-match",
            format!("{exact}\n[^2]: \"the valve was open\" <{span}>\n\nSecond claim.[^2]"),
        ),
    ] {
        assert!(matches!(
            write_note(id, &text),
            Err(StoreError::Selection {
                code: polylogue_model::Code::BadValue,
                message,
            }) if message.contains(span)
        ));
    }
    let label = format!("[\"ordinary label\"]({span}).[^1]\n\n[^1]: [\"footnote label\"]({span})");
    write_note("labeled", &label).unwrap();
    let waiting_span = "span:annotation:pending@pending#c=0-20";
    let waiting = format!("Waiting claim.[^1]\n\n[^1]: \"{source}\" <{waiting_span}>");
    write_note("waiting", &waiting).unwrap();
    let expires = Timestamp::parse_rfc3339("2030-01-01T00:00:00Z").unwrap();
    let revised = writer
        .user(crate::fixture::authored::operator_request(
            "waiting-revision".into(),
            UserWrite::ReviseAnnotations {
                bases: vec![polylogue_model::RevisionReference::exact(
                    "waiting".into(),
                    "waiting".into(),
                )],
                patch: AnnotationPatch {
                    valid_until: Change::Set(expires),
                    ..Default::default()
                },
                patches: Vec::new(),
                additions: Vec::new(),
            },
        ))
        .unwrap();

    let reads = ReadPool::open(&archive.archive).unwrap();
    let reader = reads.reader().unwrap();
    assert_eq!(
        selected(&reader, "annotations"),
        ["labeled", "matching", "source", revised.id.as_str()]
    );
    for id in ["matching", "labeled"] {
        let stored = reader
            .annotation(&polylogue_model::RevisionReference::exact(
                id.into(),
                id.into(),
            ))
            .unwrap()
            .unwrap();
        let mut citations = stored
            .fact
            .links
            .iter()
            .filter(|link| link.role == LinkRole::Cites);
        let citation = citations.next().unwrap();
        assert_eq!(citation.reference.to_string(), span);
        assert_eq!(citation.quote.as_ref().unwrap().exact, source);
        assert!(citation.seen_hash.is_some());
        assert!(citations.next().is_none());
    }
    let stored = reader
        .annotation(&polylogue_model::RevisionReference::exact(
            "waiting".into(),
            revised.id,
        ))
        .unwrap()
        .unwrap();
    assert_eq!(stored.fact.value, Some(serde_json::json!(waiting)));
    assert_eq!(stored.fact.valid_until, Some(expires));
    let citation = stored
        .fact
        .links
        .iter()
        .find(|link| link.role == LinkRole::Cites)
        .unwrap();
    assert_eq!(citation.reference.to_string(), waiting_span);
    assert!(citation.quote.is_none());
    assert!(citation.seen_hash.is_none());
}

#[test]
fn query_and_typed_about_share_forks_and_withdrawal() {
    let archive = test_archive();
    let about = (LinkRole::About, "session:codex:subject");
    // The base arrives last; its larger local commit position cannot replace heads.
    for id in ["right", "left"] {
        restore(
            &archive,
            fact(
                "family",
                id,
                AnnotationKind::Note,
                &[about, (LinkRole::Revises, "annotation:family@base")],
            ),
        );
    }
    restore(
        &archive,
        fact("family", "base", AnnotationKind::Note, &[about]),
    );
    let reads = ReadPool::open(&archive.archive).unwrap();
    let pinned = reads.reader().unwrap();
    assert_eq!(selected(&pinned, "annotations"), ["left", "right"]);
    assert_eq!(
        selected(&pinned, "annotations where conflict:true"),
        ["left", "right"]
    );
    let mut associated = Vec::new();
    let flow = pinned
        .visit_annotation_references_linked(
            &Reference::parse(about.1).unwrap(),
            &[polylogue_model::annotation::LinkRole::About],
            |row| {
                associated.push(row.revision.expect("linked revisions are exact"));
                Ok(std::ops::ControlFlow::Continue(()))
            },
        )
        .unwrap();
    assert!(matches!(flow, std::ops::ControlFlow::Continue(())));
    assert_eq!(associated, ["left", "right"]);
    restore(
        &archive,
        fact(
            "withdrawal",
            "withdrawal",
            AnnotationKind::Withdrawal,
            &[(LinkRole::Withdraws, "annotation:family@left")],
        ),
    );
    assert_eq!(selected(&pinned, "annotations"), ["left", "right"]);
    drop(pinned);
    let fresh = reads.reader().unwrap();
    assert_eq!(selected(&fresh, "annotations"), ["right"]);
    assert!(selected(&fresh, "annotations where conflict:true").is_empty());
    let mut associated = Vec::new();
    let flow = fresh
        .visit_annotation_references_linked(
            &Reference::parse(about.1).unwrap(),
            &[polylogue_model::annotation::LinkRole::About],
            |row| {
                associated.push(row.revision.expect("linked revisions are exact"));
                Ok(std::ops::ControlFlow::Continue(()))
            },
        )
        .unwrap();
    assert!(matches!(flow, std::ops::ControlFlow::Continue(())));
    assert_eq!(associated, ["right"]);
    let exact = fresh
        .annotation(&polylogue_model::RevisionReference::exact(
            "family".into(),
            "left".into(),
        ))
        .unwrap()
        .unwrap();
    assert_eq!(exact.fact.created_at, Timestamp::from_unix_ms(1));
    assert_eq!(exact.fact.author, Author::Unattributed);
    assert_eq!(exact.fact.value, Some(serde_json::json!("left")));
}

#[test]
fn no_effect_request_exports_its_outcome_and_source() {
    use polylogue_model::{
        annotation::NewAnnotation,
        authorship::{Authorship, Channel},
        user::{UserRequest, UserWrite},
    };
    let archive = test_archive();
    let request = |id: &str| UserRequest {
        id: id.into(),
        machine: "requesting-machine".into(),
        at: Timestamp::from_unix_ms(1).unwrap(),
        authorship: Authorship {
            author: Author::Operator,
            via: Channel::Cli,
        },
        write: UserWrite::Assert {
            annotations: vec![NewAnnotation {
                kind: AnnotationKind::Tag,
                key: Some("synthetic-tag".into()),
                value: None,
                valid_until: None,
                links: vec![polylogue_model::annotation::NewAnnotationLink {
                    role: LinkRole::About,
                    reference: Reference::parse("session:claude-code:synthetic").unwrap(),
                }],
            }],
        },
    };
    archive.writer.archive().user(request("tag-base")).unwrap();
    let original = request("no:effect@#..request");
    archive.writer.archive().user(original.clone()).unwrap();
    let pool = ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let reference = Reference::Request(original.id.clone());
    let Some(crate::read::authored_read::AuthoredRead::Local { selected, record }) =
        reader.authored_record(&reference).unwrap()
    else {
        panic!("no-effect accepted request missing")
    };
    assert_eq!(selected, reference);
    assert_eq!(record.prepared.request, original);
    assert!(record.prepared.effect.annotations.is_empty());
    assert_eq!(record.prepared.outcome.id, "tag-base");
    let wire = polylogue_model::bundle::Record::Authored(record.clone());
    wire.validate().unwrap();
    let decoded: polylogue_model::bundle::Record =
        serde_json::from_slice(&serde_json::to_vec(&wire).unwrap()).unwrap();
    assert_eq!(decoded, wire);
    let other = test_archive();
    other
        .writer
        .archive()
        .restore_authored(record.prepared.clone())
        .unwrap();
    let pool = ReadPool::open(&other.archive).unwrap();
    let reader = pool.reader().unwrap();
    let Some(crate::read::authored_read::AuthoredRead::Local { record: copied, .. }) =
        reader.authored_record(&reference).unwrap()
    else {
        panic!("import lost the no-effect request")
    };
    assert_eq!(copied.prepared, record.prepared);
}

#[test]
fn unknown_authored_time_keeps_current_revision_queries() {
    use polylogue_model::{RevisionReference, authored::ImportAttribution};
    let archive = test_archive();
    let mut undated = fact(
        "undated",
        "undated",
        AnnotationKind::Note,
        &[(LinkRole::About, "session:codex:subject")],
    );
    undated.created_at = None;
    let ingress = |input: &str, at: i64| ImportAttribution {
        input: input.into(),
        chain: 1,
        machine: "receiving-host".into(),
        actor: Author::Unattributed,
        at: Timestamp::from_unix_ms(at).unwrap(),
    };
    assert!(
        !archive
            .writer
            .archive()
            .restore_annotation(undated.clone(), Some(ingress("input-one", 50)))
            .unwrap()
            .repeat
    );
    assert!(
        archive
            .writer
            .archive()
            .restore_annotation(undated.clone(), Some(ingress("input-two", 60)))
            .unwrap()
            .repeat
    );
    assert!(
        archive
            .writer
            .archive()
            .restore_annotation(undated.clone(), Some(ingress("input-one", 70)))
            .unwrap()
            .repeat
    );
    let mut dated = undated.clone();
    dated.id = "dated".into();
    dated.root = "dated".into();
    dated.created_at = Timestamp::from_unix_ms(5);
    archive
        .writer
        .archive()
        .restore_annotation(dated.clone(), None)
        .unwrap();
    let mut conflicting = dated.clone();
    conflicting.created_at = None;
    assert!(matches!(
        archive.writer.archive().restore_annotation(conflicting, None),
        Err(StoreError::Conflict(id)) if id == "dated"
    ));
    let reads = ReadPool::open(&archive.archive).unwrap();
    let reader = reads.reader().unwrap();
    assert_eq!(selected(&reader, "annotations"), ["dated", "undated"]);
    assert_eq!(
        selected(&reader, "annotations where created_at:unknown"),
        ["undated"]
    );
    assert_eq!(
        selected(&reader, "annotations where created_at:known"),
        ["dated"]
    );
    let reference = RevisionReference::exact("undated".into(), "undated".into());
    let restored = reader.annotation(&reference).unwrap().unwrap();
    assert_eq!(restored.fact, undated);
    let ingresses = reader.annotation_imports(&reference).unwrap().unwrap();
    assert_eq!(
        ingresses,
        [ingress("input-one", 50), ingress("input-two", 60)]
    );
    assert_eq!(
        reader
            .annotation(&RevisionReference::exact("dated".into(), "dated".into()))
            .unwrap()
            .unwrap()
            .fact,
        dated
    );
}

/// A bundle of annotations alone states no request; a later bundle of the
/// same archive can bring the one that wrote them.
#[test]
fn an_annotation_reads_with_its_request_once_that_is_known() {
    use crate::read::authored_read::{AuthoredRead, AuthoredReadIssue};
    use polylogue_model::{RevisionReference, user::UserWrite};
    let source = test_archive();
    source
        .writer
        .archive()
        .user(crate::fixture::authored::operator_request(
            "kept".into(),
            UserWrite::Assert {
                annotations: ["first", "second"]
                    .map(|text| polylogue_model::annotation::NewAnnotation {
                        kind: AnnotationKind::Note,
                        key: None,
                        value: Some(serde_json::json!(text)),
                        valid_until: None,
                        links: vec![polylogue_model::annotation::NewAnnotationLink {
                            role: LinkRole::About,
                            reference: Reference::parse("repo:synthetic").unwrap(),
                        }],
                    })
                    .into(),
            },
        ))
        .unwrap();
    let exact = RevisionReference::exact("kept.2".into(), "kept.2".into());
    let reference = Reference::Annotation(exact.clone());
    let read = |archive: &TestArchive| {
        let pool = ReadPool::open(&archive.archive).unwrap();
        let reader = pool.reader().unwrap();
        let fact = reader.annotation(&exact).unwrap().map(|found| found.fact);
        (fact, reader.authored_record(&reference).unwrap())
    };
    let (Some(fact), Some(AuthoredRead::Local { record, .. })) = read(&source) else {
        panic!("the source archive holds the note and its request");
    };

    let archive = test_archive();
    restore(&archive, fact);
    assert!(matches!(
        read(&archive).1,
        Some(AuthoredRead::Incomplete {
            issue: AuthoredReadIssue::MissingAssociation
        })
    ));
    archive
        .writer
        .archive()
        .restore_authored(record.prepared.clone())
        .unwrap();
    let Some(AuthoredRead::Local { record: found, .. }) = read(&archive).1 else {
        panic!("the restored request is found");
    };
    assert_eq!(found.prepared, record.prepared);
}
