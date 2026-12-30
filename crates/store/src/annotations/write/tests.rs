use super::*;

fn unavailable_saved(_: SavedInput<'_>) -> Result<values::SavedQuery> {
    Err(StoreError::ReferenceUnavailable {
        reference: "saved query text".into(),
        reason: "trusted query preparation context is missing".into(),
    })
}

pub(crate) fn write(
    conn: &Connection,
    request: &UserRequest,
    statements: &[NewAnnotation],
    counter: i64,
    hash: &Hash<'_>,
) -> Result<UserOutcome> {
    write_preparing(
        conn,
        statements,
        WriteContext {
            request,
            counter,
            hash,
            pin: &|_, _| panic!("a quotation needs a source snapshot"),
            quote: &|_| Ok(None),
            reading: &|_| Ok(None),
            facts: &mut Vec::new(),
            reused_page: None,
        },
        &mut unavailable_saved,
    )
}

pub(crate) fn revise(
    conn: &Connection,
    request: &UserRequest,
    bases: &[RevisionReference],
    patch: &AnnotationPatch,
    counter: i64,
    hash: &Hash<'_>,
) -> Result<UserOutcome> {
    revise_preparing(
        conn,
        bases,
        patch,
        &[],
        &[],
        WriteContext {
            request,
            counter,
            hash,
            pin: &|_, _| panic!("a quotation needs a source snapshot"),
            quote: &|_| Ok(None),
            reading: &|_| Ok(None),
            facts: &mut Vec::new(),
            reused_page: None,
        },
        &mut unavailable_saved,
    )
}

use polylogue_model::Json;
use polylogue_model::authorship::{Authorship, Channel};
use polylogue_model::user::UserWrite;
use serde_json::json;

fn db() -> Connection {
    crate::authored_records::test_db::archive()
}
fn reference(value: &str) -> Reference {
    Reference::parse(value).unwrap()
}
fn request(id: &str) -> UserRequest {
    UserRequest {
        id: id.into(),
        machine: "accepting-machine".into(),
        at: Timestamp::parse_rfc3339("2026-01-02T03:04:05.123456789Z").unwrap(),
        authorship: Authorship {
            author: Author::Operator,
            via: Channel::Cli,
        },
        write: UserWrite::Assert {
            annotations: vec![],
        },
    }
}
fn statement(
    kind: AnnotationKind,
    key: Option<&str>,
    value: Json,
    target: Option<&str>,
) -> NewAnnotation {
    NewAnnotation {
        kind,
        key: key.map(str::to_owned),
        value: Some(value),
        valid_until: None,
        links: target
            .into_iter()
            .map(|target| NewAnnotationLink {
                role: LinkRole::About,
                reference: reference(target),
            })
            .collect(),
    }
}
fn write_one(conn: &Connection, id: &str, annotation: NewAnnotation, seq: i64) -> UserOutcome {
    write(conn, &request(id), &[annotation], seq, &|_| {
        Ok(Some(BlobHash([5; 32])))
    })
    .unwrap()
}
#[test]
fn cardinality_and_stale_base_use_graph_after_each_change() {
    let conn = db();
    let title = |value: &str| {
        statement(
            AnnotationKind::Title,
            None,
            json!(value),
            Some("session:codex:subject"),
        )
    };
    write_one(&conn, "first", title("original"), 1);
    write_one(&conn, "second", title("replacement"), 2);
    let second = get(&conn, "second").unwrap().unwrap().fact;
    assert_eq!(second.root, "first");
    assert!(
        second
            .links
            .iter()
            .any(|link| link.role == LinkRole::Revises
                && link.reference == reference("annotation:first@first"))
    );
    let stale = revise(
        &conn,
        &request("third"),
        &[RevisionReference {
            root: "first".into(),
            revision: Some("first".into()),
        }],
        &AnnotationPatch::default(),
        3,
        &|_| Ok(None),
    );
    assert!(
        matches!(stale,Err(StoreError::Stale {current,..}) if current==vec!["annotation:first@second"])
    );
    let withdrawal = NewAnnotation {
        kind: AnnotationKind::Withdrawal,
        key: None,
        value: None,
        valid_until: None,
        links: vec![NewAnnotationLink {
            role: LinkRole::Withdraws,
            reference: reference("annotation:first@second"),
        }],
    };
    write_one(&conn, "withdraw", withdrawal, 3);
    assert_eq!(
        heads(&conn, &reference("annotation:first")).unwrap(),
        vec![reference("annotation:first@first")]
    );
    revise(
        &conn,
        &request("restored-base"),
        &[RevisionReference {
            root: "first".into(),
            revision: Some("first".into()),
        }],
        &AnnotationPatch {
            value: Change::Set(json!("from exposed older base")),
            ..Default::default()
        },
        4,
        &|_| Ok(None),
    )
    .unwrap();
    assert_eq!(
        heads(&conn, &reference("annotation:first")).unwrap(),
        vec![reference("annotation:first@restored-base")]
    );
}
#[test]
fn duplicate_tag_uses_mathematical_value_and_keeps_original_hash() {
    let conn = db();
    let first = statement(
        AnnotationKind::Tag,
        Some("priority"),
        json!({"value":1,"confidence":0.5}),
        Some("session:codex:subject"),
    );
    write_one(&conn, "one", first, 1);
    let second = statement(
        AnnotationKind::Tag,
        Some("priority"),
        serde_json::from_str(r#"{"value":1e0,"confidence":1}"#).unwrap(),
        Some("session:codex:subject"),
    );
    let repeated = write(&conn, &request("two"), &[second], 2, &|_| {
        Ok(Some(BlobHash([9; 32])))
    })
    .unwrap();
    assert!(repeated.repeat);
    assert_eq!(repeated.id, "one");
    assert!(get(&conn, "two").unwrap().is_none());
    assert_eq!(
        get(&conn, "one").unwrap().unwrap().fact.links[0].seen_hash,
        Some(BlobHash([5; 32]))
    );
}
#[test]
fn recorded_apply_keeps_forks_until_the_next_live_write() {
    let conn = db();
    let title = statement(
        AnnotationKind::Title,
        None,
        json!("title"),
        Some("session:codex:subject"),
    );
    write_one(&conn, "one", title.clone(), 1);
    let mut concurrent = get(&conn, "one").unwrap().unwrap().fact;
    concurrent.id = "other".into();
    concurrent.root = "other".into();
    // Apply keeps the second family in the slot as written elsewhere.
    apply(&conn, &[concurrent], 2).unwrap();
    // A live write into the slot revises every head of both families
    // (docs/annotations.md, several families in one slot).
    write(&conn, &request("three"), &[title], 3, &|_| Ok(None)).unwrap();
    let three = get(&conn, "three").unwrap().unwrap().fact;
    assert_eq!(three.root, "one");
    let mut revised: Vec<String> = three
        .links
        .iter()
        .filter(|link| link.role == LinkRole::Revises)
        .map(|link| link.reference.to_string())
        .collect();
    revised.sort();
    assert_eq!(revised, ["annotation:one@one", "annotation:other@other"]);
}
#[test]
fn sinex_fact_keeps_its_captured_source_and_hash() {
    let conn = db();
    let note = statement(
        AnnotationKind::Note,
        None,
        json!("waiting"),
        Some("message:codex:future"),
    );
    write(&conn, &request("waiting"), &[note], 1, &|_| Ok(None)).unwrap();
    let fact = get(&conn, "waiting").unwrap().unwrap().fact;
    assert_eq!(fact.via, Channel::Cli);
    assert_eq!(fact.machine, "accepting-machine");
    // Stored to the millisecond (`created_at INTEGER`, docs/annotations.md).
    assert_eq!(
        fact.created_at,
        Timestamp::from_unix_ms(request("waiting").at.unix_ms())
    );
    assert_eq!(fact.links[0].seen_hash, None);
    apply(&conn, std::slice::from_ref(&fact), 20).unwrap();
    assert_eq!(get(&conn, "waiting").unwrap().unwrap().fact, fact);
}
#[test]
fn an_answer_is_checked_against_its_field_before_it_is_stored() {
    let conn = db();
    let field = statement(
        AnnotationKind::Field,
        Some("review/grade"),
        json!({"type":"integer","minimum":1,"maximum":3,"on":["messages"],"instruction":"Grade it."}),
        None,
    );
    write_one(&conn, "field", field, 1);
    let answer = |value: Json| {
        statement(
            AnnotationKind::Value,
            Some("review/grade"),
            json!({"value":value}),
            Some("message:codex:subject"),
        )
    };
    write_one(&conn, "allowed", answer(json!("2")), 2);
    let stored = get(&conn, "allowed").unwrap().unwrap().fact;
    assert_eq!(
        stored.value,
        Some(json!({"value":2})),
        "a typed text is its value"
    );
    assert!(
        stored
            .links
            .iter()
            .any(|link| link.role == LinkRole::DerivedFrom
                && link.reference == reference("annotation:field@field")),
        "{stored:?}"
    );
    let refuse =
        |statement: NewAnnotation| match write(&conn, &request("refused"), &[statement], 3, &|_| {
            Ok(None)
        }) {
            Err(StoreError::Refused(reason)) => reason,
            other => panic!("{other:?}"),
        };
    assert!(matches!(
        refuse(answer(json!(4))),
        Reason::AnswerDoesNotFit { .. }
    ));
    let mut elsewhere = answer(json!(2));
    elsewhere.links[0].reference = reference("session:codex:subject");
    assert!(matches!(
        refuse(elsewhere),
        Reason::AnswerForOtherUnit { .. }
    ));
    let mut unknown = answer(json!(2));
    unknown.key = Some("review/other".into());
    assert!(matches!(refuse(unknown), Reason::UnknownAnswerField { .. }));
    assert!(get(&conn, "refused").unwrap().is_none());
}
#[test]
fn bulk_tag_keeps_existing_target_and_writes_each_untagged_target() {
    let conn = db();
    let tag = statement(
        AnnotationKind::Tag,
        Some("research"),
        json!({}),
        Some("session:codex:one"),
    );
    write_one(&conn, "first", tag.clone(), 1);
    let mut bulk = tag;
    bulk.links.push(NewAnnotationLink {
        role: LinkRole::About,
        reference: reference("session:codex:two"),
    });
    let outcome = write(&conn, &request("bulk"), &[bulk], 2, &|_| Ok(None)).unwrap();
    assert!(!outcome.repeat);
    // Writes of one request are numbered from one; the first target was
    // already tagged and wrote nothing.
    assert!(get(&conn, "bulk.1").unwrap().is_none());
    let second = get(&conn, "bulk.2").unwrap().unwrap().fact;
    assert_eq!(
        second.about().cloned().collect::<Vec<_>>(),
        vec![reference("session:codex:two")]
    );
}

#[test]
fn only_the_operator_can_withdraw_or_restore_a_protected_setting() {
    let mut conn = db();
    write_one(
        &conn,
        "protected-setting",
        statement(
            AnnotationKind::Setting,
            Some("browser.actions"),
            serde_json::to_value(values::Setting {
                machine: None,
                value: polylogue_model::settings::Value::Boolean(true),
            })
            .unwrap(),
            None,
        ),
        1,
    );
    let mut withdraw = |id: &str, target: &str, operator: bool, seq| {
        let mut request = request(id);
        if !operator {
            request.authorship.author = Author::Agent(None);
            request.authorship.via = Channel::Mcp;
        }
        request.write = UserWrite::WithdrawAnnotations {
            targets: vec![reference(target)],
            reason: None,
        };
        let tx = conn.transaction().unwrap();
        let result = crate::user_writes::tests::apply(&tx, &request, seq);
        if result.is_ok() {
            tx.commit().unwrap();
        }
        result
    };
    for (id, target, seq) in [
        ("agent-root", "annotation:protected-setting", 2),
        (
            "agent-revision",
            "annotation:protected-setting@protected-setting",
            3,
        ),
    ] {
        assert!(matches!(
            withdraw(id, target, false, seq),
            Err(StoreError::Refused(Reason::OperatorOnlySetting { key, .. })) if key == "browser.actions"
        ));
    }
    withdraw(
        "operator-withdraws",
        "annotation:protected-setting",
        true,
        4,
    )
    .unwrap();
    assert!(matches!(
        withdraw("agent-restores", "annotation:operator-withdraws", false, 5),
        Err(StoreError::Refused(Reason::OperatorOnlySetting { key, .. })) if key == "browser.actions"
    ));
    withdraw(
        "operator-restores",
        "annotation:operator-withdraws",
        true,
        6,
    )
    .unwrap();
    assert_eq!(
        heads(&conn, &reference("annotation:protected-setting")).unwrap(),
        vec![reference("annotation:protected-setting@protected-setting")]
    );
}

#[test]
fn withdrawal_of_conflicted_or_already_withdrawn_root_needs_no_text_winner() {
    let mut conn = db();
    write_one(
        &conn,
        "first",
        statement(
            AnnotationKind::Note,
            None,
            json!("original"),
            Some("session:codex:subject"),
        ),
        1,
    );
    let first = get(&conn, "first").unwrap().unwrap().fact;
    for id in ["left", "right"] {
        let mut fork = first.clone();
        fork.id = id.into();
        fork.links.push(AnnotationLink {
            role: LinkRole::Revises,
            reference: reference("annotation:first@first"),
            seen_hash: Some(BlobHash([4; 32])),
            quote: None,
            reading_version: None,
        });
        apply(&conn, &[fork], 2).unwrap();
    }
    assert_eq!(
        heads(&conn, &reference("annotation:first")).unwrap().len(),
        2
    );
    for (id, seq) in [("withdraw-root", 3), ("already-withdrawn", 4)] {
        let mut r = request(id);
        r.write = UserWrite::WithdrawAnnotations {
            targets: vec![reference("annotation:first")],
            reason: None,
        };
        let tx = conn.transaction().unwrap();
        crate::user_writes::tests::apply(&tx, &r, seq).unwrap();
        let prepared = crate::authored_records::known_request(&tx, &r)
            .unwrap()
            .unwrap();
        assert_eq!(prepared.effect.annotations.len(), 1);
        assert_eq!(
            prepared.effect.annotations[0].links[0].reference,
            reference("annotation:first")
        );
        assert_eq!(prepared.effect.annotations[0].links[0].seen_hash, None);
        tx.commit().unwrap();
        assert!(
            heads(&conn, &reference("annotation:first"))
                .unwrap()
                .is_empty()
        );
    }
}

#[test]
fn identity_withdrawal_checks_existence_without_calling_the_text_resolver() {
    let conn = db();
    write_one(
        &conn,
        "first",
        statement(
            AnnotationKind::Note,
            None,
            json!("text"),
            Some("session:codex:subject"),
        ),
        1,
    );
    let withdrawal = |target: &str| NewAnnotation {
        kind: AnnotationKind::Withdrawal,
        key: None,
        value: None,
        valid_until: None,
        links: vec![NewAnnotationLink {
            role: LinkRole::Withdraws,
            reference: reference(target),
        }],
    };
    assert!(matches!(
        write(
            &conn,
            &request("missing"),
            &[withdrawal("annotation:missing")],
            2,
            &|_| panic!("identity-only withdrawal requested text"),
        ),
        Err(StoreError::NotFound(_))
    ));
    assert!(get(&conn, "missing").unwrap().is_none());
    // Neither an annotation root nor an exact annotation is evidence
    // for the same name in the alternate namespace.
    for target in ["alternate:first", "alternate:first@first"] {
        assert!(matches!(
            write(
                &conn,
                &request("missing"),
                &[withdrawal(target)],
                2,
                &|_| panic!("identity-only withdrawal requested text"),
            ),
            Err(StoreError::NotFound(_))
        ));
    }
    write(
        &conn,
        &request("withdrawal"),
        &[withdrawal("annotation:first")],
        2,
        &|_| panic!("identity-only withdrawal requested text"),
    )
    .unwrap();
    assert!(
        heads(&conn, &reference("annotation:first"))
            .unwrap()
            .is_empty()
    );
}

#[test]
fn unavailable_text_link_stores_no_unbound_fact() {
    let conn = db();
    let annotation = statement(
        AnnotationKind::Note,
        None,
        json!("text"),
        Some("message:codex:unavailable"),
    );
    let result = write(
        &conn,
        &request("unavailable"),
        &[annotation],
        1,
        &|target| {
            Err(StoreError::ReferenceUnavailable {
                reference: target.to_string(),
                reason: "source unavailable".into(),
            })
        },
    );
    assert!(matches!(
        result,
        Err(StoreError::ReferenceUnavailable { .. })
    ));
    assert!(get(&conn, "unavailable").unwrap().is_none());
}

#[test]
fn accepting_withdrawal_refuses_a_cycle_closed_by_an_imported_forward_link() {
    let mut conn = db();
    let imported = AnnotationFact::from_request(
        "imported".into(),
        "imported".into(),
        NewAnnotation {
            kind: AnnotationKind::Withdrawal,
            key: None,
            value: None,
            valid_until: None,
            links: vec![],
        },
        vec![AnnotationLink {
            role: LinkRole::Withdraws,
            reference: reference("annotation:local"),
            seen_hash: None,
            quote: None,
            reading_version: None,
        }],
        &request("imported"),
    );
    apply(&conn, std::slice::from_ref(&imported), 1).unwrap();
    {
        let tx = conn.transaction().unwrap();
        let mut local = request("local");
        local.write = UserWrite::WithdrawAnnotations {
            targets: vec![reference("annotation:imported")],
            reason: None,
        };
        assert!(matches!(
            crate::user_writes::tests::apply(&tx, &local, 2),
            Err(StoreError::Refused(Reason::WithdrawalCycle { .. }))
        ));
        // The accepting writer rolls back the request and every proposed fact.
    }
    assert!(get(&conn, "local").unwrap().is_none());
    assert_eq!(
        get(&conn, "imported").unwrap().unwrap().fact,
        canonical_fact(&imported).unwrap()
    );
    assert!(
        !conn
            .prepare("SELECT 1 FROM authored.request WHERE id='local'")
            .unwrap()
            .exists([])
            .unwrap()
    );
}

#[test]
fn normal_revision_of_an_undated_record_uses_its_own_request_time_and_slot() {
    let conn = db();
    let req = request("undated-source");
    let statement = statement(
        AnnotationKind::Field,
        Some("synthetic/category"),
        json!({"instruction":"Classify","type":"text","on":["sessions"]}),
        None,
    );
    let mut original =
        AnnotationFact::from_request("undated".into(), "undated".into(), statement, vec![], &req);
    original.created_at = None;
    apply(&conn, std::slice::from_ref(&original), 1).unwrap();
    let patch = AnnotationPatch {
        value: Change::Set(
            json!({"instruction":"Revised","type":"text","on":["sessions"],"meaning":"same"}),
        ),
        ..Default::default()
    };
    let request = request("dated-revision");
    let outcome = revise(
        &conn,
        &request,
        &[RevisionReference::exact("undated".into(), "undated".into())],
        &patch,
        2,
        &|_| Ok(None),
    )
    .unwrap();
    assert!(!outcome.repeat);
    let revised = get(&conn, &outcome.id).unwrap().unwrap().fact;
    assert_eq!(
        revised.created_at,
        Some(Timestamp::from_unix_ms(request.at.unix_ms()).unwrap())
    );
    assert_eq!(revised.root, original.root);
    assert_eq!(get(&conn, "undated").unwrap().unwrap().fact, original);
    assert_eq!(
        head_ids(&conn, Entity::Annotation, "undated").unwrap(),
        [outcome.id]
    );
}

#[test]
fn text_links_written_with_note_keep_other_links_and_source_hashes() {
    let conn = db();
    let text = "See [one](message:codex:one) and [again](message:codex:one).\n\
        ![detail](message:codex:three \"card\")\n\
        Source[^source].\n\n[^source]: [source](message:codex:two)";
    let mut note = statement(
        AnnotationKind::Note,
        None,
        json!(text),
        Some("session:codex:s"),
    );
    note.links.extend([
        NewAnnotationLink {
            role: LinkRole::Evidence,
            reference: reference("message:codex:recorded"),
        },
        NewAnnotationLink {
            role: LinkRole::Mentions,
            reference: reference("message:codex:stale"),
        },
    ]);
    write_one(&conn, "linked-note", note, 1);
    let stored = get(&conn, "linked-note").unwrap().unwrap().fact;
    let links: BTreeSet<_> = stored
        .links
        .iter()
        .map(|link| (link.role, link.reference.to_string()))
        .collect();
    assert_eq!(
        links,
        BTreeSet::from([
            (LinkRole::About, "session:codex:s".into()),
            (LinkRole::Evidence, "message:codex:recorded".into()),
            (LinkRole::Mentions, "message:codex:one".into()),
            (LinkRole::Cites, "message:codex:two".into()),
            (LinkRole::Embeds, "message:codex:three".into()),
        ])
    );
    assert_eq!(stored.links.len(), 5);
    assert!(
        stored
            .links
            .iter()
            .all(|link| link.seen_hash == Some(BlobHash([5; 32])))
    );
    assert_eq!(stored.value, Some(json!(text)));
}

#[test]
fn edit_rewrites_text_links_and_clearing_text_keeps_other_roles() {
    let conn = db();
    let mut note = statement(
        AnnotationKind::Note,
        None,
        json!("[first](message:codex:first)"),
        Some("session:codex:s"),
    );
    note.links.push(NewAnnotationLink {
        role: LinkRole::Evidence,
        reference: reference("message:codex:recorded"),
    });
    write_one(&conn, "text-note", note, 1);
    for (counter, id, base, text, expected) in [
        (
            2,
            "text-edit",
            "text-note",
            "[next](message:codex:next)",
            vec!["message:codex:next"],
        ),
        (
            3,
            "text-clear",
            "text-edit",
            "No links in this revision.",
            vec![],
        ),
    ] {
        revise(
            &conn,
            &request(id),
            &[RevisionReference {
                root: "text-note".into(),
                revision: Some(base.into()),
            }],
            &AnnotationPatch {
                value: Change::Set(json!(text)),
                ..Default::default()
            },
            counter,
            &|_| Ok(Some(BlobHash([5; 32]))),
        )
        .unwrap();
        let stored = get(&conn, id).unwrap().unwrap().fact;
        let mentions: Vec<_> = stored
            .links
            .iter()
            .filter(|link| link.role == LinkRole::Mentions)
            .map(|link| link.reference.to_string())
            .collect();
        assert_eq!(mentions, expected);
        for (role, target) in [
            (LinkRole::About, "session:codex:s"),
            (LinkRole::Evidence, "message:codex:recorded"),
        ] {
            assert!(
                stored
                    .links
                    .iter()
                    .any(|link| link.role == role && link.reference == reference(target))
            );
        }
        assert_eq!(stored.value, Some(json!(text)));
    }
}

#[test]
fn invalid_text_links_refuse_the_whole_write_with_their_typed_reason() {
    for (id, text, expected) in [
        (
            "bad-reference",
            "[invalid](message:)",
            polylogue_model::Code::BadValue,
        ),
        (
            "session-citation",
            "Source[^source].\n\n[^source]: [session](session:codex:s)",
            polylogue_model::Code::NotBuilt,
        ),
    ] {
        let conn = db();
        let annotations = [
            statement(
                AnnotationKind::Note,
                None,
                json!("A valid first statement."),
                Some("session:codex:s"),
            ),
            statement(
                AnnotationKind::Note,
                None,
                json!(text),
                Some("session:codex:s"),
            ),
        ];
        let result = {
            let tx = conn.unchecked_transaction().unwrap();
            write(&tx, &request(id), &annotations, 1, &|_| Ok(None))
        };
        match result {
            Err(StoreError::Selection { code, .. }) => assert_eq!(code, expected),
            other => panic!("the Markdown refusal must retain its code: {other:?}"),
        }
        assert!(
            get(&conn, &format!("{id}.1")).unwrap().is_none(),
            "the transaction must leave no earlier statement"
        );
    }
}

fn page_record(name: &str, title: &str, layout: &str) -> NewAnnotation {
    statement(
        AnnotationKind::Page,
        Some(name),
        json!({"title": title, "layout": layout, "brief": "full"}),
        None,
    )
}
fn slot_on(page: &str, position: &str) -> NewAnnotation {
    NewAnnotation {
        kind: AnnotationKind::Slot,
        key: None,
        value: Some(json!({"position": position, "mode": "current"})),
        valid_until: None,
        links: [
            (LinkRole::SlotOf, page),
            (LinkRole::About, "session:codex:subject"),
        ]
        .into_iter()
        .map(|(role, target)| NewAnnotationLink {
            role,
            reference: reference(target),
        })
        .collect(),
    }
}
fn written(
    conn: &Connection,
    id: &str,
    statements: &[NewAnnotation],
    seq: i64,
) -> Result<UserOutcome> {
    write(conn, &request(id), statements, seq, &|_| Ok(None))
}
fn page_named(conn: &Connection, name: &str) -> pages::StoredPage {
    let Reference::Page(page) = reference(&format!("page:{name}")) else {
        unreachable!()
    };
    pages::lookup(conn, &page).unwrap().unwrap()
}
fn slots_on(conn: &Connection, root: &str) -> Vec<String> {
    pages::slots(conn, root)
        .unwrap()
        .into_iter()
        .map(|slot| slot.fact.id)
        .collect()
}
/// Every `slot_of` link in the archive, with whether it names a page root.
fn slot_links(conn: &Connection) -> Vec<(String, String, bool)> {
    conn.prepare(
        "SELECT l.annotation,l.ref,EXISTS(SELECT 1 FROM authored.annotation p
           WHERE p.kind='page' AND p.id=p.root AND 'page:'||p.id=l.ref)
         FROM authored.annotation_link l WHERE l.role='slot_of' ORDER BY l.annotation",
    )
    .unwrap()
    .query_map([], |row| <(String, String, bool)>::try_from(row))
    .unwrap()
    .collect::<rusqlite::Result<_>>()
    .unwrap()
}

#[test]
fn resolving_a_page_edit_only_reads_the_graph() {
    let conn = db();
    written(&conn, "first", &[page_record("work", "First", "linear")], 1).unwrap();
    let context = WriteContext {
        request: &request("edit"),
        counter: 2,
        hash: &|_| Ok(None),
        pin: &|_, _| panic!("no quotation"),
        quote: &|_| Ok(None),
        reading: &|_| Ok(None),
        facts: &mut Vec::new(),
        reused_page: None,
    };
    let edit = page_record("work", "Second", "linear");
    let value = shape(&edit).unwrap();
    conn.pragma_update(None, "query_only", true).unwrap();
    let resolved = context
        .resolve(&conn, "edit".into(), edit, value, HashMap::new())
        .unwrap();
    let record = resolved.record.unwrap();
    assert_eq!(record.body.root, "first");
    assert_eq!(record.header.revises, header(&record.body).revises);
    assert!(
        record
            .body
            .links
            .iter()
            .any(|link| link.role == LinkRole::Revises
                && link.reference == reference("annotation:first@first"))
    );
    assert_eq!(page_named(&conn, "work").record.fact.id, "first");
}

#[test]
fn a_late_refusal_rolls_back_the_page_its_slot_and_the_receipt() {
    let world = crate::fixture::writer::WriterArchive::new();
    let accept = |annotations| {
        world
            .writer
            .archive()
            .user(crate::fixture::authored::operator_request(
                "attempt".into(),
                UserWrite::Assert { annotations },
            ))
    };
    let statements = vec![
        page_record("work", "Work", "linear"),
        slot_on("page:attempt.1", "V"),
    ];
    let mut invalid = statements.clone();
    invalid.push(slot_on("page:absent", "k"));
    assert!(
        matches!(accept(invalid), Err(StoreError::Refused(Reason::SlotOfNoPage { reference })) if reference == "page:absent")
    );
    let conn = crate::authored_records::test_db::writer(&world.archive.paths);
    assert!(get(&conn, "attempt.1").unwrap().is_none());
    assert!(get(&conn, "attempt.2").unwrap().is_none());
    assert!(
        crate::authored_records::stored_request(&conn, "attempt")
            .unwrap()
            .is_none()
    );
    assert!(!accept(statements).unwrap().repeat);
    assert_eq!(slots_on(&conn, "attempt.1"), ["attempt.2"]);
}

/// Both callers saw an absent name. The creator whose write commits first supplies the actual
/// title and layout, and the other creator reserves its skipped header ordinal.
#[test]
fn a_concurrent_creator_places_on_the_page_that_exists() {
    let conn = db();
    written(
        &conn,
        "r1",
        &[
            page_record("foo", "Set by the first writer", "board"),
            slot_on("page:r1.1", "V"),
        ],
        1,
    )
    .unwrap();
    use polylogue_model::page::{Append, Destination, Display, Items};
    let tx = conn.unchecked_transaction().unwrap();
    let (annotations, reused) = pages::append(
        &tx,
        "r2",
        Append {
            origin: None,
            destination: Destination::Ensure("foo".into()),
            section: None,
            items: Items::Rows(vec![(reference("page:other"), None); 2], Display::default()),
        },
    )
    .unwrap();
    let mut child = request("r2");
    child.write = UserWrite::Assert { annotations };
    let result = crate::user_writes::apply_resolving(
        &tx,
        &tx,
        &child,
        2,
        crate::user_writes::Preparation {
            reused_page: reused.as_deref(),
            ..crate::user_writes::Preparation::plain(None)
        },
    )
    .unwrap();
    tx.commit().unwrap();
    assert_eq!(
        result.written,
        [
            reference("annotation:r2.2@r2.2"),
            reference("annotation:r2.3@r2.3")
        ]
    );
    let receipt = crate::authored_records::stored_request(&conn, "r2")
        .unwrap()
        .unwrap();
    assert_eq!(receipt.request, child);
    assert_eq!(
        receipt.effect.annotations,
        ["r2.2", "r2.3"].map(|id| get(&conn, id).unwrap().unwrap().fact)
    );
    let placed = pages::slots(&conn, "r1.1")
        .unwrap()
        .into_iter()
        .map(|slot| {
            polylogue_model::page::PlacedSlot::new(slot)
                .unwrap()
                .slot
                .position
        })
        .collect::<Vec<_>>();
    assert!(placed[0] < placed[1] && placed[1] < placed[2]);
    // The second page record was not written: one family has the name, and
    // it says what its writer said.
    assert_eq!(get(&conn, "r2.1").unwrap(), None);
    let page = page_named(&conn, "foo");
    assert_eq!(page.root, "r1.1");
    assert_eq!(page.record.fact.id, "r1.1");
    assert_eq!(
        page.record.fact.value,
        Some(json!({"title": "Set by the first writer", "layout": "board", "brief": "full"}))
    );
    // All three slots are on that page, and no slot names anything else.
    assert_eq!(slots_on(&conn, "r1.1"), ["r1.2", "r2.2", "r2.3"]);
    assert_eq!(
        slot_links(&conn),
        [
            ("r1.2".into(), "page:r1.1".into(), true),
            ("r2.2".into(), "page:r1.1".into(), true),
            ("r2.3".into(), "page:r1.1".into(), true),
        ]
    );
    // A deliberate retitle remains a revision even with a following slot.
    written(
        &conn,
        "r3",
        &[
            page_record("foo", "Retitled", "linear"),
            slot_on("page:r3.1", "s"),
        ],
        3,
    )
    .unwrap();
    let page = page_named(&conn, "foo");
    assert_eq!(
        (page.root.as_str(), page.record.fact.id.as_str()),
        ("r1.1", "r3.1")
    );
    // A record that deliberately revises the page and is followed by a slot
    // naming it: the slot names the page's root, not the revision.
    let mut revision = page_record("foo", "Retitled again", "linear");
    revision.links.push(NewAnnotationLink {
        role: LinkRole::Revises,
        reference: reference("annotation:r1.1@r3.1"),
    });
    written(&conn, "r4", &[revision, slot_on("page:r4.1", "t")], 4).unwrap();
    assert_eq!(page_named(&conn, "foo").record.fact.id, "r4.1");
    assert_eq!(
        slots_on(&conn, "r1.1"),
        ["r1.2", "r2.2", "r2.3", "r3.2", "r4.2"]
    );
    assert!(
        slot_links(&conn)
            .iter()
            .all(|(_, page, root)| page == "page:r1.1" && *root)
    );
}

#[test]
fn a_slot_is_stored_only_on_a_page_root() {
    let conn = db();
    written(&conn, "p1", &[page_record("foo", "Foo", "linear")], 1).unwrap();
    written(&conn, "p2", &[page_record("foo", "Foo again", "linear")], 2).unwrap();
    written(
        &conn,
        "n1",
        &[statement(
            AnnotationKind::Note,
            None,
            json!("a note"),
            Some("session:codex:s"),
        )],
        3,
    )
    .unwrap();
    for (id, target) in [
        // No such record.
        ("s1", "page:nowhere"),
        // The page's name: a stored reference holds its root.
        ("s2", "page:foo"),
        // A later revision of the page record.
        ("s3", "page:p2"),
        // A record that is not a page.
        ("s4", "page:n1"),
    ] {
        assert!(
            matches!(
                written(&conn, id, &[slot_on(target, "V")], 4),
                Err(StoreError::Refused(Reason::SlotOfNoPage { reference })) if reference == target
            ),
            "{target}"
        );
        assert_eq!(get(&conn, id).unwrap(), None, "{target}");
    }
    // One revision of the record is never a place: the kind's rules refuse it.
    assert!(matches!(
        written(&conn, "s5", &[slot_on("page:p1@p2", "V")], 4),
        Err(StoreError::Refused(Reason::BadAnnotationLinks { .. }))
    ));
    written(&conn, "s6", &[slot_on("page:p1", "V")], 4).unwrap();
    assert_eq!(slot_links(&conn), [("s6".into(), "page:p1".into(), true)]);

    // A restored record was accepted where it was written; its page may
    // arrive after it, and what is present is still checked.
    let restored = |id: &str,
                    kind: AnnotationKind,
                    key: Option<&str>,
                    value: Json,
                    links: &[(LinkRole, &str)]| AnnotationFact {
        id: id.into(),
        root: id.into(),
        kind,
        key: key.map(str::to_owned),
        value: Some(value),
        author: Author::Operator,
        via: Channel::Cli,
        machine: "elsewhere".into(),
        created_at: None,
        valid_until: None,
        links: links
            .iter()
            .map(|(role, target)| AnnotationLink {
                role: *role,
                reference: reference(target),
                seen_hash: None,
                quote: None,
                reading_version: None,
            })
            .collect(),
    };
    let slot = |id: &str, page: &str| {
        restored(
            id,
            AnnotationKind::Slot,
            None,
            json!({"position": "V", "mode": "current"}),
            &[(LinkRole::SlotOf, page)],
        )
    };
    for page in ["page:p2", "page:n1"] {
        assert!(
            matches!(
                apply(&conn, &[slot("a1", page)], 5),
                Err(StoreError::Refused(Reason::SlotOfNoPage { reference })) if reference == page
            ),
            "{page}"
        );
    }
    apply(&conn, &[slot("a2", "page:later")], 5).unwrap();
    assert!(matches!(
        apply(
            &conn,
            &[restored("later", AnnotationKind::Note, None, json!("not a page"), &[(LinkRole::About, "session:codex:s")])],
            6
        ),
        Err(StoreError::Refused(Reason::SlotOfNoPage { reference })) if reference == "page:later"
    ));
    apply(
        &conn,
        &[restored(
            "later",
            AnnotationKind::Page,
            Some("later"),
            json!({"title": "Later", "layout": "linear", "brief": "off"}),
            &[],
        )],
        6,
    )
    .unwrap();
    assert_eq!(slots_on(&conn, "later"), ["a2"]);
}

#[test]
fn receipt_witnesses_only_admitted_editions_at_each_ordinal() {
    let conn = db();
    let note =
        |target: &str| statement(AnnotationKind::Note, None, json!("evidence"), Some(target));
    let tag = statement(
        AnnotationKind::Tag,
        Some("status"),
        json!({"value":"set"}),
        Some("page:home"),
    );
    let mut batch = request("ordered");
    batch.write = UserWrite::Assert {
        annotations: vec![
            note("annotation:ordered.4"),
            tag.clone(),
            tag,
            note("page:home"),
            note("annotation:ordered.4"),
            note("annotation:ordered.3"),
        ],
    };
    let tx = conn.unchecked_transaction().unwrap();
    let outcome = crate::user_writes::tests::apply(&tx, &batch, 1).unwrap();
    tx.commit().unwrap();
    assert!(!outcome.repeat);
    let receipt = crate::authored_records::stored_request(&conn, "ordered")
        .unwrap()
        .unwrap();
    let facts = receipt.effect.annotations;
    assert_eq!(
        facts.iter().map(|f| f.id.as_str()).collect::<Vec<_>>(),
        [
            "ordered.1",
            "ordered.2",
            "ordered.4",
            "ordered.5",
            "ordered.6"
        ]
    );
    assert!(get(&conn, "ordered.3").unwrap().is_none());
    assert_eq!(facts[0].links[0].seen_hash, None);
    assert_eq!(
        facts[3].links[0].seen_hash,
        Some(BlobHash(*blake3::hash(b"evidence").as_bytes()))
    );
    assert_eq!(facts[4].links[0].seen_hash, None);
    for fact in facts {
        assert_eq!(get(&conn, &fact.id).unwrap().unwrap().fact, fact);
    }
}

#[test]
fn repeated_revisions_bind_the_last_text_and_leave_one_current_head() {
    let conn = db();
    let mut statements = (1..=48)
        .map(|index| {
            statement(
                AnnotationKind::Title,
                None,
                json!(format!("title {index}")),
                Some("session:codex:subject"),
            )
        })
        .collect::<Vec<_>>();
    statements.push(statement(
        AnnotationKind::Note,
        None,
        json!("after"),
        Some("annotation:chain.1"),
    ));
    let tx = conn.unchecked_transaction().unwrap();
    let hash = |target: &Reference| {
        if matches!(target, Reference::Session(_)) {
            return Ok(None);
        }
        Ok(match crate::reference::link_hash(&tx, &tx, target)? {
            crate::reference::LinkHash::Text(hash) => Some(hash),
            _ => None,
        })
    };
    write(&tx, &request("chain"), &statements, 1, &hash).unwrap();
    tx.commit().unwrap();
    assert_eq!(
        heads(&conn, &reference("annotation:chain.1")).unwrap(),
        [reference("annotation:chain.1@chain.48")]
    );
    assert_eq!(
        get(&conn, "chain.49").unwrap().unwrap().fact.links[0].seen_hash,
        Some(BlobHash(*blake3::hash(b"title 48").as_bytes()))
    );
}

#[test]
fn a_stale_row_is_refused_alone_and_the_other_rows_commit() {
    let conn = db();
    let note = |text: &str| {
        statement(
            AnnotationKind::Note,
            None,
            json!(text),
            Some("session:codex:subject"),
        )
    };
    write_one(&conn, "a", note("first"), 1);
    write_one(&conn, "b", note("second"), 2);
    let base = |root: &str| RevisionReference::exact(root.into(), root.into());
    let edit = |id: &str, bases: &[RevisionReference], seq| {
        revise(
            &conn,
            &request(id),
            bases,
            &AnnotationPatch {
                value: Change::Set(json!("edited")),
                ..AnnotationPatch::default()
            },
            seq,
            &|_| Ok(None),
        )
    };
    edit("a-moved", &[base("a")], 3).unwrap();
    // a@a is no longer current; b@b is.
    let outcome = edit("both", &[base("a"), base("b")], 4).unwrap();
    assert!(!outcome.repeat);
    assert!(get(&conn, "both.1").unwrap().is_none());
    let revised = get(&conn, "both.2").unwrap().unwrap().fact;
    assert_eq!(revised.root, "b");
    assert_eq!(revised.value, Some(json!("edited")));
    // When every row is stale the request is refused, naming the current revision.
    let refused = edit("none", &[base("a")], 5);
    assert!(
        matches!(refused, Err(StoreError::Stale { current, .. }) if current == vec!["annotation:a@a-moved"]),
    );
    assert_eq!(
        StoreError::Stale {
            reference: String::new(),
            current: vec![]
        }
        .code(),
        polylogue_model::Code::Conflict
    );
}
