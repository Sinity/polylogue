use super::*;
use polylogue_model::{Alternate, AlternateEffect, AlternateKind, Json};

fn r(text: &str) -> Reference {
    Reference::parse(text).unwrap()
}
fn annotation(
    root: &str,
    id: &str,
    kind: AnnotationKind,
    links: &[(LinkRole, &str)],
) -> AnnotationFact {
    let mut fact = AnnotationFact {
        id: id.into(),
        root: root.into(),
        kind,
        key: None,
        value: Some(Json::String(format!("text {id}"))),
        author: Author::Unattributed,
        via: Channel::Import,
        machine: "synthetic".into(),
        created_at: Some(Timestamp::parse_rfc3339("2026-01-02T03:04:05.123456789Z").unwrap()),
        valid_until: None,
        links: links
            .iter()
            .map(|(role, reference)| AnnotationLink {
                role: *role,
                reference: r(reference),
                seen_hash: role.uses_text_hash().then_some(BlobHash([3; 32])),
                quote: None,
                reading_version: None,
            })
            .collect(),
    };
    if kind.spec().about == polylogue_model::annotation::About::Anything
        && !fact.links.iter().any(|link| link.role == LinkRole::About)
    {
        fact.links.push(AnnotationLink {
            role: LinkRole::About,
            reference: r("session:codex:subject"),
            seen_hash: None,
            quote: None,
            reading_version: None,
        });
    }
    fact
}
fn archive() -> Connection {
    crate::authored_records::test_db::archive()
}

#[test]
fn saved_annotations_replay_facts_and_first_commit() {
    let conn = archive();
    let mut original = annotation(
        "first",
        "first",
        AnnotationKind::Claim,
        &[
            (LinkRole::About, "session:codex:session"),
            (LinkRole::Evidence, "message:codex:evidence"),
            (LinkRole::About, "block:codex:message#0"),
        ],
    );
    original.author = Author::AgentOrigin(polylogue_model::Origin::new("codex").unwrap());
    original.valid_until = original.created_at;
    original.value =
        Some(serde_json::json!({"text":"exact text","check":{"query":"messages","expect":"rows"}}));
    apply(&conn, std::slice::from_ref(&original), 7).unwrap();
    original.links.reverse();
    apply(&conn, std::slice::from_ref(&original), 2).unwrap();
    let actual = get(&conn, "first").unwrap().unwrap();
    original = canonical_fact(&original).unwrap();
    assert_eq!(actual.fact, original);
    assert_eq!(actual.commit_number, 7);
    original.value = Some(Json::String("changed".into()));
    assert!(matches!(
        apply(&conn, &[original], 8),
        Err(StoreError::Conflict(_))
    ));
    assert_eq!(get(&conn, "first").unwrap().unwrap(), actual);
}
#[test]
fn annotation_graph_shows_forks_in_every_import_order() {
    let facts = [
        annotation("family", "first", AnnotationKind::Note, &[]),
        annotation(
            "family",
            "left",
            AnnotationKind::Note,
            &[(LinkRole::Revises, "annotation:family@first")],
        ),
        annotation(
            "family",
            "right",
            AnnotationKind::Note,
            &[(LinkRole::Revises, "annotation:family@first")],
        ),
        annotation(
            "withdraw",
            "withdraw",
            AnnotationKind::Withdrawal,
            &[
                (LinkRole::Withdraws, "annotation:family@left"),
                (LinkRole::Withdraws, "annotation:family@right"),
            ],
        ),
        annotation(
            "restore",
            "restore",
            AnnotationKind::Withdrawal,
            &[(LinkRole::Withdraws, "annotation:withdraw")],
        ),
    ];
    for order in [[0, 1, 2], [2, 1, 0], [1, 0, 2]] {
        let conn = archive();
        for n in order {
            apply(&conn, std::slice::from_ref(&facts[n]), 9 - n as i64).unwrap();
        }
        assert_eq!(
            heads(&conn, &r("annotation:family")).unwrap(),
            vec![r("annotation:family@left"), r("annotation:family@right")]
        );
        apply(&conn, std::slice::from_ref(&facts[3]), 1).unwrap();
        assert_eq!(
            heads(&conn, &r("annotation:family")).unwrap(),
            vec![r("annotation:family@first")]
        );
        apply(&conn, std::slice::from_ref(&facts[4]), 0).unwrap();
        assert_eq!(
            heads(&conn, &r("annotation:family")).unwrap(),
            vec![r("annotation:family@left"), r("annotation:family@right")]
        );
    }
}

#[test]
fn restore_checks_the_kind_of_a_base_that_arrives_after_its_revision() {
    use polylogue_model::Reason;
    let fixture = crate::fixture::writer::WriterArchive::new();
    let writer = fixture.writer.archive();
    let child = annotation(
        "base",
        "child",
        AnnotationKind::Note,
        &[(LinkRole::Revises, "annotation:base@base")],
    );
    writer.restore_annotation(child, None).unwrap();
    let wrong = annotation("base", "base", AnnotationKind::Claim, &[]);
    let outcome = writer.restore_annotation(wrong, None);
    assert!(
        matches!(
            outcome,
            Err(StoreError::Refused(Reason::RevisionChangesKind {}))
        ),
        "{outcome:?}"
    );

    let base = annotation("base", "base", AnnotationKind::Note, &[]);
    writer.restore_annotation(base, None).unwrap();
    let reads = fixture.reads().unwrap();
    let current = reads
        .reader()
        .unwrap()
        .annotation_family_state(&RevisionReference {
            root: "base".into(),
            revision: None,
        })
        .unwrap()
        .unwrap();
    assert_eq!(current.heads, vec![r("annotation:base@child")]);
}

#[test]
fn either_endpoint_can_expose_a_wrong_base_family() {
    // Only the first unescaped '@' separates root and edition. Neither
    // extra separators nor a matching suffix can stand in for an edition.
    let root = "base@family#%40";
    let id = "edition@part#%23";
    let target = exact(root, id).to_string();
    let child = annotation(
        "merged",
        "child",
        AnnotationKind::Note,
        &[(LinkRole::Revises, &target)],
    );
    let other = annotation("elsewhere", id, AnnotationKind::Note, &[]);
    for child_first in [false, true] {
        let fixture = crate::fixture::writer::WriterArchive::new();
        let writer = fixture.writer.archive();
        let (first, second) = if child_first {
            (&child, &other)
        } else {
            (&other, &child)
        };
        writer.restore_annotation(first.clone(), None).unwrap();
        let refused = writer.restore_annotation(second.clone(), None);
        assert!(
            matches!(
                &refused,
                Err(StoreError::Refused(polylogue_model::Reason::BadAnnotation { problem }))
                    if problem.contains("stored in family elsewhere")
            ),
            "{refused:?}"
        );
        // A refusal binds neither the ID nor its links. Cross-family merges
        // are fine when the child's reference names the actual family.
        let corrected = if child_first {
            writer
                .restore_annotation(
                    annotation("another", "part#%23", AnnotationKind::Claim, &[]),
                    None,
                )
                .unwrap();
            annotation(root, id, AnnotationKind::Note, &[])
        } else {
            annotation(
                "merged",
                "child",
                AnnotationKind::Note,
                &[(LinkRole::Revises, &other.reference().to_string())],
            )
        };
        writer.restore_annotation(corrected, None).unwrap();
        writer.restore_annotation(first.clone(), None).unwrap();
    }
}

#[test]
fn a_revision_cannot_name_itself_under_a_different_root() {
    let conn = archive();
    let fact = annotation(
        "here",
        "same",
        AnnotationKind::Note,
        &[(LinkRole::Revises, "annotation:elsewhere@same")],
    );
    assert!(matches!(
        apply(&conn, &[fact], 1),
        Err(StoreError::Refused(
            polylogue_model::Reason::BadAnnotation { .. }
        ))
    ));
    assert!(get(&conn, "same").unwrap().is_none());
}

#[test]
fn restore_refuses_the_link_that_would_close_a_revision_cycle() {
    use polylogue_model::Reason;
    let fixture = crate::fixture::writer::WriterArchive::new();
    let writer = fixture.writer.archive();
    let first = annotation(
        "first",
        "first",
        AnnotationKind::Note,
        &[(LinkRole::Revises, "annotation:first@last")],
    );
    writer.restore_annotation(first, None).unwrap();
    let middle = annotation(
        "first",
        "middle",
        AnnotationKind::Note,
        &[(LinkRole::Revises, "annotation:first@first")],
    );
    writer.restore_annotation(middle, None).unwrap();
    let last = annotation(
        "first",
        "last",
        AnnotationKind::Note,
        &[(LinkRole::Revises, "annotation:first@middle")],
    );
    assert!(matches!(
        writer.restore_annotation(last, None),
        Err(StoreError::Refused(Reason::BadAnnotation { problem })) if problem.contains("form a cycle")
    ));

    let last = annotation("first", "last", AnnotationKind::Note, &[]);
    writer.restore_annotation(last, None).unwrap();
    let reads = fixture.reads().unwrap();
    let current = reads
        .reader()
        .unwrap()
        .annotation_family_state(&RevisionReference {
            root: "first".into(),
            revision: None,
        })
        .unwrap()
        .unwrap();
    assert_eq!(current.heads, vec![r("annotation:first@middle")]);
}
#[test]
fn restoring_a_withdrawal_brings_back_a_merge_base_in_another_family() {
    let fixture = crate::fixture::writer::WriterArchive::new();
    let writer = fixture.writer.archive();
    let about = (LinkRole::About, "session:codex:subject");
    for fact in [
        annotation("left", "left", AnnotationKind::Title, &[about]),
        annotation("right", "right", AnnotationKind::Title, &[about]),
        annotation(
            "left",
            "merge",
            AnnotationKind::Title,
            &[
                about,
                (LinkRole::Revises, "annotation:left@left"),
                (LinkRole::Revises, "annotation:right@right"),
            ],
        ),
    ] {
        writer.restore_annotation(fact, None).unwrap();
    }
    let reads = fixture.reads().unwrap();
    let right = RevisionReference {
        root: "right".into(),
        revision: None,
    };
    let heads = || {
        reads
            .reader()
            .unwrap()
            .annotation_family_state(&right)
            .unwrap()
            .unwrap()
            .heads
    };
    assert!(heads().is_empty());

    let withdrawal = annotation(
        "withdraw",
        "withdraw",
        AnnotationKind::Withdrawal,
        &[(LinkRole::Withdraws, "annotation:left@merge")],
    );
    writer.restore_annotation(withdrawal, None).unwrap();
    assert_eq!(heads(), vec![r("annotation:right@right")]);

    let reinstatement = annotation(
        "reinstate",
        "reinstate",
        AnnotationKind::Withdrawal,
        &[(LinkRole::Withdraws, "annotation:withdraw@withdraw")],
    );
    writer.restore_annotation(reinstatement, None).unwrap();
    assert!(heads().is_empty());
}

#[test]
fn withdrawals_cover_alternate_roots_and_restore_together() {
    let conn = archive();
    let alternate = Alternate {
        id: "v1".into(),
        root: "v1".into(),
        base: None,
        source: "message:codex:source".into(),
        source_hash: BlobHash([1; 32]),
        kind: AlternateKind::Translation,
        from_lang: Some("en".into()),
        to_lang: Some("pl".into()),
        author: Author::Operator,
        via: "mcp".into(),
        method: None,
        machine: "original".into(),
        created_at: Timestamp::from_unix_ms(1).unwrap(),
        commit_number: 90,
    };
    apply_revisions(
        &conn,
        &[],
        &AlternateEffect {
            alternates: vec![alternate],
            alternate_parts: Vec::new(),
        },
        9,
    )
    .unwrap();
    assert_eq!(
        heads(&conn, &r("alternate:v1")).unwrap(),
        vec![r("alternate:v1@v1")]
    );
    let withdrawal = annotation(
        "withdraw",
        "withdraw",
        AnnotationKind::Withdrawal,
        &[(LinkRole::Withdraws, "alternate:v1")],
    );
    apply(&conn, &[withdrawal], 1).unwrap();
    assert!(heads(&conn, &r("alternate:v1")).unwrap().is_empty());
    let restore = annotation(
        "restore",
        "restore",
        AnnotationKind::Withdrawal,
        &[(LinkRole::Withdraws, "annotation:withdraw@withdraw")],
    );
    apply(&conn, &[restore], 0).unwrap();
    assert_eq!(
        heads(&conn, &r("alternate:v1")).unwrap(),
        vec![r("alternate:v1@v1")]
    );
}

fn states(conn: &Connection, root: &str) -> Vec<(String, bool, bool)> {
    conn.prepare(
        "SELECT id,state='current',state='withdrawn' FROM authored.revision_standing WHERE kind='annotation' AND root=?1 ORDER BY id",
    )
    .unwrap()
    .query_map([root], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
    .unwrap()
    .collect::<rusqlite::Result<_>>()
    .unwrap()
}

#[test]
fn stored_heads_keep_forks_and_follow_withdrawals() {
    let conn = archive();
    apply(
        &conn,
        &[
            annotation("family", "first", AnnotationKind::Note, &[]),
            annotation(
                "family",
                "left",
                AnnotationKind::Note,
                &[(LinkRole::Revises, "annotation:family@first")],
            ),
            annotation(
                "family",
                "right",
                AnnotationKind::Note,
                &[(LinkRole::Revises, "annotation:family@first")],
            ),
            annotation("other", "other", AnnotationKind::Note, &[]),
        ],
        1,
    )
    .unwrap();
    assert_eq!(
        states(&conn, "family"),
        vec![
            ("first".into(), false, false),
            ("left".into(), true, false),
            ("right".into(), true, false)
        ]
    );
    assert_eq!(states(&conn, "other"), vec![("other".into(), true, false)]);
    apply(
        &conn,
        &[annotation(
            "withdraw",
            "withdraw",
            AnnotationKind::Withdrawal,
            &[
                (LinkRole::Withdraws, "annotation:family@left"),
                (LinkRole::Withdraws, "annotation:family@right"),
            ],
        )],
        2,
    )
    .unwrap();
    assert_eq!(
        states(&conn, "family"),
        vec![
            ("first".into(), true, false),
            ("left".into(), false, true),
            ("right".into(), false, true)
        ]
    );
    // Withdrawing the withdrawal, by its root, reaches the family it named.
    apply(
        &conn,
        &[annotation(
            "restore",
            "restore",
            AnnotationKind::Withdrawal,
            &[(LinkRole::Withdraws, "annotation:withdraw")],
        )],
        3,
    )
    .unwrap();
    assert_eq!(
        states(&conn, "family"),
        vec![
            ("first".into(), false, false),
            ("left".into(), true, false),
            ("right".into(), true, false)
        ]
    );
    assert_eq!(
        states(&conn, "withdraw"),
        vec![("withdraw".into(), false, true)]
    );
}

#[test]
fn an_annotation_applied_before_its_rubric_occupies_one_slot() {
    let conn = archive();
    let mut annotation = annotation(
        "answer",
        "answer",
        AnnotationKind::RubricValue,
        &[
            (LinkRole::About, "message:codex:row"),
            (LinkRole::DerivedFrom, "annotation:rubric@rubric"),
        ],
    );
    annotation.key = Some("clear".into());
    annotation.value = Some(serde_json::json!({"value": true}));
    apply(&conn, std::slice::from_ref(&annotation), 1).unwrap();
    let slots: i64 = conn
        .query_row(
            "SELECT count(*) FROM authored.annotation_key WHERE id='answer'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(slots, 1);
}

#[test]
fn annotation_links_store_and_read_their_reference_text() {
    let conn = archive();
    let mut fact = annotation("note", "note", AnnotationKind::Note, &[]);
    fact.links = vec![AnnotationLink {
        role: LinkRole::About,
        reference: Reference::parse("annotation:target@revision").unwrap(),
        seen_hash: None,
        quote: None,
        reading_version: None,
    }];
    apply(&conn, &[fact], 1).unwrap();
    let stored: String = conn
        .query_row(
            "SELECT ref FROM authored.annotation_link WHERE annotation='note'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(stored, "annotation:target@revision");
    let read = get(&conn, "note").unwrap().unwrap();
    assert_eq!(
        read.fact.links[0].reference.to_string(),
        "annotation:target@revision"
    );
    assert_eq!(
        serde_json::to_value(&read.fact.links[0].reference).unwrap(),
        serde_json::json!(stored)
    );
}

#[test]
fn recorded_revisions_keep_their_base_kind_and_family() {
    let conn = archive();
    apply(
        &conn,
        &[annotation("base", "base", AnnotationKind::Note, &[])],
        1,
    )
    .unwrap();
    let same = annotation(
        "base",
        "next",
        AnnotationKind::Note,
        &[(LinkRole::Revises, "annotation:base@base")],
    );
    let other_kind = annotation(
        "base",
        "claimed",
        AnnotationKind::Claim,
        &[(LinkRole::Revises, "annotation:base@base")],
    );
    let wrong_root = annotation(
        "elsewhere",
        "moved",
        AnnotationKind::Note,
        &[(LinkRole::Revises, "annotation:elsewhere@base")],
    );
    assert!(matches!(
        apply(&conn, &[other_kind], 2),
        Err(StoreError::Refused(
            polylogue_model::Reason::RevisionChangesKind {}
        ))
    ));
    assert!(matches!(
        apply(&conn, &[wrong_root], 2),
        Err(StoreError::Refused(
            polylogue_model::Reason::BadAnnotation { .. }
        ))
    ));
    assert!(get(&conn, "claimed").unwrap().is_none());
    assert!(get(&conn, "moved").unwrap().is_none());
    // A base that has not arrived yet is not judged; the revision waits in
    // its family like any fork.
    let early = annotation(
        "later",
        "early",
        AnnotationKind::Note,
        &[(LinkRole::Revises, "annotation:later@later")],
    );
    apply(&conn, &[early], 3).unwrap();
    apply(&conn, &[same], 4).unwrap();
    assert_eq!(
        current_revisions::stored_heads(&conn, Entity::Annotation, "base").unwrap(),
        vec![r("annotation:base@next")]
    );
}

#[test]
fn a_revision_has_one_stored_standing_and_an_unknown_one_is_refused() {
    use current_revisions::Standing;
    assert_eq!(Standing::of(true, false).unwrap(), Standing::Current);
    assert_eq!(Standing::of(false, false).unwrap(), Standing::Superseded);
    assert_eq!(Standing::of(false, true).unwrap(), Standing::Withdrawn);
    assert!(Standing::of(true, true).is_err());
    let conn = archive();
    apply(
        &conn,
        &[
            annotation("family", "first", AnnotationKind::Note, &[]),
            annotation(
                "family",
                "second",
                AnnotationKind::Note,
                &[(LinkRole::Revises, "annotation:family@first")],
            ),
        ],
        1,
    )
    .unwrap();
    let stored: Vec<(String, String)> = conn
        .prepare(
            "SELECT id,state FROM authored.revision_standing WHERE kind='annotation' ORDER BY id",
        )
        .unwrap()
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    assert_eq!(
        stored,
        [
            ("first".to_owned(), "superseded".to_owned()),
            ("second".to_owned(), "current".to_owned())
        ]
    );
    conn.execute(
        "UPDATE authored.revision_standing SET state='retired' WHERE kind='annotation' AND id='first'",
        [],
    )
    .unwrap();
    let read: rusqlite::Result<Standing> = conn.query_row(
        "SELECT state FROM authored.revision_standing WHERE kind='annotation' AND id='first'",
        [],
        |row| crate::row::Columns::name(row, 0),
    );
    assert!(
        read.is_err(),
        "an unknown standing is not read as any of the three"
    );
}

/// The stable view's `conflict` column and the query predicate are one rule:
/// two current revisions of one family, and two families holding one
/// single-value key, are conflicts in both.
#[test]
fn the_annotation_view_and_queries_agree_on_conflicts() {
    let conn = archive();
    let title = |root: &str| {
        annotation(
            root,
            root,
            AnnotationKind::Title,
            &[(LinkRole::About, "session:codex:titled")],
        )
    };
    let facts = [
        annotation("family", "first", AnnotationKind::Note, &[]),
        annotation(
            "family",
            "left",
            AnnotationKind::Note,
            &[(LinkRole::Revises, "annotation:family@first")],
        ),
        annotation(
            "family",
            "right",
            AnnotationKind::Note,
            &[(LinkRole::Revises, "annotation:family@first")],
        ),
        annotation("alone", "alone", AnnotationKind::Note, &[]),
        title("title-here"),
        title("title-there"),
    ];
    // Each written where the other was not yet seen, then merged.
    for (n, fact) in facts.iter().enumerate() {
        apply(&conn, std::slice::from_ref(fact), n as i64 + 1).unwrap();
    }
    let (_, view) = crate::sql_views::VIEWS
        .iter()
        .find(|(name, _)| *name == "v1_annotations")
        .unwrap();
    conn.execute_batch(&format!(
        "CREATE TEMP VIEW v1_annotations AS {}",
        crate::sql_views::filled(view)
    ))
    .unwrap();
    let read = |sql: &str| -> Vec<(String, bool)> {
        conn.prepare(sql)
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap()
    };
    let view = read("SELECT id, conflict FROM v1_annotations ORDER BY id");
    let query = read(&format!(
        "SELECT a.id, {} FROM authored.annotation a ORDER BY a.id",
        sql::in_conflict("a")
    ));
    assert_eq!(view, query);
    let conflicting: Vec<&str> = view
        .iter()
        .filter(|(_, conflict)| *conflict)
        .map(|(id, _)| id.as_str())
        .collect();
    // Every revision of a family with several current revisions is in
    // conflict, the revision they both revise too.
    assert_eq!(
        conflicting,
        ["first", "left", "right", "title-here", "title-there"]
    );
}

#[test]
fn a_conflict_check_finds_a_revisions_keys_through_an_index() {
    let conn = archive();
    let plan: Vec<String> = conn
        .prepare(&format!(
            "EXPLAIN QUERY PLAN SELECT a.id FROM authored.annotation a WHERE {}",
            sql::in_conflict("a")
        ))
        .unwrap()
        .query_map([], |row| row.get(3))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    assert!(
        plan.iter().any(|line| line.contains("annotation_key_id")),
        "{plan:#?}"
    );
    assert!(
        !plan
            .iter()
            .any(|line| line.starts_with("SCAN") && line.contains("annotation_key")),
        "{plan:#?}"
    );
}

// A numeric tag's slot digest is stored in authored.annotation_key, so the
// digest of each value is fixed; the hex values were captured from the
// stored rows when the test was written.
#[test]
fn a_numeric_tag_keeps_its_stored_slot_digest() {
    let conn = archive();
    let cases = [
        (
            "0",
            "fd1e591f84383cd183c79e2234ab848ae3f93e37df73c6fc8614b5844beff612",
        ),
        (
            "-1",
            "097c1b972c80f3d3666b76e6e10dc62b7accbc96ad4dc93b0f196ecdb10b4d9a",
        ),
        (
            "1.50",
            "a0cd3434b677c2b2ead5a8723c4c311e0f318b5333638272291c240120f44575",
        ),
        (
            "100",
            "96c68e62b8417b8af7c3d85aad30321c437ee86c76990612bd7c5a82f72bb4fb",
        ),
        (
            "0.001",
            "dc51741a744694d2506740b58186da4ec464e460975c48d90bcba1a62e3c569b",
        ),
        (
            "-2.5E+3",
            "e545ad63a86a3e466b5b23dff8d43af7ce2eac96949cc119f9c109293a312bc3",
        ),
        (
            "1e400",
            "8aa9c1946c4977f224dd481d300791cb57b01ab66b5d6aa602d7c774b9441a84",
        ),
    ];
    for (index, (value, _)) in cases.iter().enumerate() {
        let mut tag = annotation(
            &format!("tag{index}"),
            &format!("tag{index}"),
            AnnotationKind::Tag,
            &[(LinkRole::About, "message:codex:row")],
        );
        tag.key = Some("score".into());
        tag.value = Some(serde_json::from_str(&format!(r#"{{"value":{value}}}"#)).unwrap());
        apply(&conn, std::slice::from_ref(&tag), index as i64 + 1).unwrap();
    }
    let stored: Vec<(&str, String)> = cases
        .iter()
        .enumerate()
        .map(|(index, (value, _))| {
            let digest: Vec<u8> = conn
                .query_row(
                    "SELECT key_hash FROM authored.annotation_key WHERE id=?1",
                    [format!("tag{index}")],
                    |row| row.get(0),
                )
                .unwrap();
            (
                *value,
                digest.iter().map(|byte| format!("{byte:02x}")).collect(),
            )
        })
        .collect();
    let expected: Vec<(&str, String)> = cases
        .iter()
        .map(|(value, digest)| (*value, digest.to_string()))
        .collect();
    assert_eq!(stored, expected);
}

#[test]
fn graph_keys_name_any_stored_id_as_a_valid_revision() {
    for id in ["plain", "a@b", "%40", "%2", "x%25@%", "uuid.1"] {
        for entity in [Entity::Annotation, Entity::Alternate] {
            let revision = entity.revision(id, id);
            assert!(!revision.rev.contains('@'), "{id}");
            let (split, native) = Entity::split(&revision.rev);
            assert!(split == entity && native == id, "{id}");
        }
    }
}
