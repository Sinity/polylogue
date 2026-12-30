use super::*;
use polylogue_model::Json;

fn fact(
    root: &str,
    id: &str,
    kind: AnnotationKind,
    key: Option<&str>,
    value: Option<Json>,
    links: &[(LinkRole, &str)],
) -> AnnotationFact {
    AnnotationFact {
        id: id.into(),
        root: root.into(),
        kind,
        key: key.map(str::to_owned),
        value,
        author: Author::Operator,
        via: Channel::Cli,
        machine: "synthetic".into(),
        created_at: Some(Timestamp::parse_rfc3339("2026-01-02T03:04:05Z").unwrap()),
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

fn page(
    root: &str,
    id: &str,
    name: &str,
    title: &str,
    bases: &[(LinkRole, &str)],
) -> AnnotationFact {
    fact(
        root,
        id,
        AnnotationKind::Page,
        Some(name),
        Some(serde_json::json!({"title": title, "layout": "linear", "brief": "contents"})),
        bases,
    )
}

fn slot(id: &str, page: &str, position: &str) -> AnnotationFact {
    fact(
        id,
        id,
        AnnotationKind::Slot,
        None,
        Some(serde_json::json!({"position": position, "mode": "current"})),
        &[
            (LinkRole::SlotOf, page),
            (LinkRole::About, "session:codex:subject"),
        ],
    )
}

fn withdrawal(id: &str, target: &str) -> AnnotationFact {
    fact(
        id,
        id,
        AnnotationKind::Withdrawal,
        None,
        None,
        &[(LinkRole::Withdraws, target)],
    )
}

fn named(conn: &Connection, text: &str) -> Result<Option<StoredPage>> {
    let Reference::Page(reference) = Reference::parse(text).unwrap() else {
        panic!("{text} is not a page reference")
    };
    lookup(conn, &reference)
}

fn archive(facts: &[AnnotationFact]) -> Connection {
    let conn = crate::authored_records::test_db::archive();
    apply(&conn, facts, 1).unwrap();
    conn
}

#[test]
fn a_page_resolves_by_root_by_name_and_by_the_name_it_carried_before_a_rename() {
    let conn = archive(&[
        page("p1", "p1", "flaky-ci", "Flaky CI", &[]),
        page(
            "p1",
            "p2",
            "friday-ci",
            "Friday CI",
            &[(LinkRole::Revises, "annotation:p1@p1")],
        ),
    ]);
    let current = named(&conn, "page:friday-ci").unwrap().unwrap();
    assert_eq!(current.root, "p1");
    assert_eq!(current.record.fact.id, "p2");
    assert_eq!(current.name(), "friday-ci");
    assert_eq!(current.earlier_name, None);
    // The stored form: a reference by root resolves whatever the name is.
    assert_eq!(named(&conn, "page:p1").unwrap().unwrap(), current);
    let earlier = named(&conn, "page:flaky-ci").unwrap().unwrap();
    assert_eq!(earlier.root, "p1");
    assert_eq!(earlier.record.fact.id, "p2");
    assert_eq!(earlier.earlier_name.as_deref(), Some("flaky-ci"));
    // One revision of the record itself.
    let first = named(&conn, "page:p1@p1").unwrap().unwrap();
    assert_eq!(first.record.fact.key.as_deref(), Some("flaky-ci"));
    assert_eq!(first.current.unwrap().fact.id, "p2");
    assert!(matches!(
        named(&conn, "page:p1@nowhere"),
        Err(StoreError::NotFound(reference)) if reference == "page:p1@nowhere"
    ));
    assert_eq!(named(&conn, "page:not-yet").unwrap(), None);
}

#[test]
fn a_current_page_wins_a_name_another_page_carried_earlier() {
    let conn = archive(&[
        page("p1", "p1", "flaky-ci", "Flaky CI", &[]),
        page(
            "p1",
            "p2",
            "friday-ci",
            "Friday CI",
            &[(LinkRole::Revises, "annotation:p1@p1")],
        ),
        page("q1", "q1", "flaky-ci", "A second page", &[]),
    ]);
    let found = named(&conn, "page:flaky-ci").unwrap().unwrap();
    assert_eq!(found.root, "q1");
    assert_eq!(found.earlier_name, None);
}

#[test]
fn a_withdrawn_page_still_resolves_and_two_pages_of_one_name_are_ambiguous() {
    let conn = archive(&[
        page("p1", "p1", "flaky-ci", "Flaky CI", &[]),
        withdrawal("w1", "annotation:p1"),
    ]);
    let withdrawn = named(&conn, "page:flaky-ci").unwrap().unwrap();
    assert_eq!(withdrawn.root, "p1");
    assert_eq!(withdrawn.current, None);
    assert_eq!(withdrawn.record.fact.id, "p1");
    assert_eq!(withdrawn.name(), "flaky-ci");

    // Two hosts each made the first page of a name: neither is chosen.
    let conn = archive(&[
        page("p1", "p1", "flaky-ci", "Here", &[]),
        page("q1", "q1", "flaky-ci", "There", &[]),
    ]);
    assert!(matches!(
        named(&conn, "page:flaky-ci"),
        Err(StoreError::Ambiguous { reference, candidates })
            if reference == "page:flaky-ci" && candidates == ["page:p1", "page:q1"]
    ));
    assert_eq!(named(&conn, "page:q1").unwrap().unwrap().root, "q1");
}

/// Two edits from one base fork the page record: the page itself names
/// neither, and each exact revision the refusal offers reads that revision.
#[test]
fn a_forked_page_refuses_its_name_and_reads_each_exact_revision() {
    let conn = archive(&[
        page("p1", "p1", "flaky-ci", "Flaky CI", &[]),
        page(
            "p1",
            "p2",
            "flaky-ci",
            "Here",
            &[(LinkRole::Revises, "annotation:p1@p1")],
        ),
        page(
            "p1",
            "p3",
            "flaky-ci",
            "There",
            &[(LinkRole::Revises, "annotation:p1@p1")],
        ),
    ]);
    let offered = ["page:p1@p2", "page:p1@p3"];
    for name in ["page:flaky-ci", "page:p1"] {
        assert!(matches!(
            named(&conn, name),
            Err(StoreError::Ambiguous { candidates, .. }) if candidates == offered
        ));
    }
    for (exact, id) in offered.into_iter().zip(["p2", "p3"]) {
        let found = named(&conn, exact).unwrap().unwrap();
        assert_eq!(found.record.fact.id, id);
        assert_eq!(found.current, None);
        assert_eq!(found.competing, ["p2", "p3"]);
    }
    let base = named(&conn, "page:p1@p1").unwrap().unwrap();
    assert_eq!(base.record.fact.id, "p1");
    assert_eq!(base.competing, ["p2", "p3"]);
}

#[test]
fn a_page_places_its_current_slots_and_a_withdrawn_slot_leaves_it() {
    let conn = archive(&[
        page("p1", "p1", "flaky-ci", "Flaky CI", &[]),
        page("q1", "q1", "other", "Other", &[]),
        slot("s1", "page:p1", "V"),
        slot("s2", "page:p1", "k"),
        slot("s3", "page:q1", "V"),
        withdrawal("w1", "annotation:s2"),
    ]);
    let ids = |root: &str| -> Vec<String> {
        slots(&conn, root)
            .unwrap()
            .into_iter()
            .map(|slot| slot.fact.id)
            .collect()
    };
    assert_eq!(ids("p1"), ["s1"]);
    assert_eq!(ids("q1"), ["s3"]);
    assert_eq!(ids("nowhere"), Vec::<String>::new());
}

#[test]
fn competing_appends_share_the_section_but_undo_only_their_own_occurrences() {
    use crate::user_writes::{Preparation, apply_resolving};
    use polylogue_model::page::{Append, Destination, Display, Items, PlacedSlot, slot_reference};
    use polylogue_model::user::UserWrite;
    let conn = archive(&[]);
    let command = |title: &str| Append {
        origin: None,
        destination: Destination::Ensure("work".into()),
        section: Some(title.into()),
        items: Items::Rows(
            vec![(Reference::parse("page:subject").unwrap(), None)],
            Display::default(),
        ),
    };
    let first = command("Evidence");
    let second = command("EVIDENCE");
    let place = |id: &str, cmd, seq| {
        let tx = conn.unchecked_transaction().unwrap();
        let (annotations, reused) = append(&tx, id, cmd).unwrap();
        let request = crate::fixture::authored::operator_request(
            id.into(),
            UserWrite::Assert { annotations },
        );
        let result = apply_resolving(
            &tx,
            &tx,
            &request,
            seq,
            Preparation {
                reused_page: reused.as_deref(),
                ..Preparation::plain(None)
            },
        )
        .unwrap();
        tx.commit().unwrap();
        result.written
    };
    assert_eq!(place("a", first, 1).len(), 3);
    let undo = place("b", second, 2);
    assert_eq!(
        undo.iter().map(ToString::to_string).collect::<Vec<_>>(),
        ["annotation:b.2@b.2"]
    );
    let placed = slots(&conn, "a.1")
        .unwrap()
        .into_iter()
        .map(|row| PlacedSlot::new(row).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(placed.len(), 3);
    assert_eq!(placed[1].slot.parent, Some(slot_reference("a.2")));
    assert_eq!(placed[2].slot.parent, Some(slot_reference("a.2")));
    assert!(placed[1].slot.position < placed[2].slot.position);

    let withdraw = crate::fixture::authored::operator_request(
        "undo".into(),
        UserWrite::WithdrawAnnotations {
            targets: undo,
            reason: None,
        },
    );
    let tx = conn.unchecked_transaction().unwrap();
    crate::user_writes::tests::apply(&tx, &withdraw, 3).unwrap();
    tx.commit().unwrap();
    assert_eq!(
        slots(&conn, "a.1").unwrap(),
        [placed[0].annotation.clone(), placed[1].annotation.clone()]
    );
    assert_eq!(named(&conn, "page:work").unwrap().unwrap().root, "a.1");
}

#[test]
fn a_bound_append_follows_its_root_through_name_reuse_and_refuses_withdrawal() {
    use polylogue_model::page::{Append, Destination, Items};
    let conn = archive(&[
        page("first", "first", "work", "Original", &[]),
        page(
            "first",
            "renamed",
            "moved",
            "Same Page",
            &[(LinkRole::Revises, "annotation:first@first")],
        ),
        page("other", "other", "work", "Replacement", &[]),
    ]);
    let bound = || Append {
        origin: None,
        destination: Destination::Existing("first".into()),
        section: None,
        items: Items::Heading(polylogue_model::annotation::values::Heading {
            text: "New heading".into(),
            level: 2,
        }),
    };
    let (statements, reused) = append(&conn, "append", bound()).unwrap();
    assert_eq!(reused, None);
    assert_eq!(statements[0].links[0].reference.to_string(), "page:first");
    apply(&conn, &[withdrawal("gone", "annotation:first")], 2).unwrap();
    assert!(matches!(
        append(&conn, "late", bound()),
        Err(StoreError::Selection {
            code: polylogue_model::Code::Refused,
            ..
        })
    ));
    assert!(slots(&conn, "other").unwrap().is_empty());
}

/// Two edits of one page revision: the first commits, the second is told
/// which revision is current. A retry adds nothing, and an archive restored
/// from the accepted requests holds the same page and history.
#[test]
fn of_two_edits_to_one_page_revision_the_first_is_kept_and_restored() {
    use crate::authored_records::{restore, stored_request};
    use crate::fixture::authored::operator_request;
    use crate::fixture::writer::WriterArchive;
    use polylogue_model::annotation::{AnnotationPatch, Change};
    use polylogue_model::user::UserWrite;
    let world = WriterArchive::new();
    let writer = world.writer.archive();
    let accept = |id: &str, write| writer.user(operator_request(id.into(), write));
    let rename = |base: &str, name: &str| UserWrite::ReviseAnnotations {
        bases: vec![RevisionReference::exact("page".into(), base.into())],
        patch: AnnotationPatch {
            key: Change::Set(name.into()),
            ..AnnotationPatch::default()
        },
        patches: Vec::new(),
        additions: Vec::new(),
    };
    let made = UserWrite::Assert {
        annotations: vec![polylogue_model::page::default_page("draft")],
    };
    accept("page", made).unwrap();
    let start = std::sync::Barrier::new(2);
    let edit = |name| {
        start.wait();
        accept(name, rename("page", name))
    };
    let (left, right) = std::thread::scope(|scope| {
        let left = scope.spawn(|| edit("left"));
        let right = edit("right");
        (left.join().unwrap(), right)
    });
    let (winner, loser, current) = match (left, right) {
        (Ok(accepted), Err(StoreError::Stale { current, .. })) => (accepted.id, "right", current),
        (Err(StoreError::Stale { current, .. }), Ok(accepted)) => (accepted.id, "left", current),
        results => panic!("expected exactly one accepted edit and one stale edit: {results:?}"),
    };
    assert_eq!(current, [format!("annotation:page@{winner}")]);
    let conn = crate::authored_records::test_db::writer(&world.archive.paths);
    assert!(stored_request(&conn, loser).unwrap().is_none());
    assert!(matches!(
        accept("absent", rename("never", "x")),
        Err(StoreError::NotFound(_))
    ));
    let again = accept(&winner, rename("page", &winner)).unwrap();
    assert!(again.repeat);
    assert_eq!(again.id, winner);

    let copy = archive(&[]);
    for (id, seq) in [(winner.as_str(), 1), ("page", 2)] {
        let tx = copy.unchecked_transaction().unwrap();
        restore(&tx, &stored_request(&conn, id).unwrap().unwrap(), seq).unwrap();
        tx.commit().unwrap();
    }
    let page = |conn: &Connection| {
        let reference = RevisionReference {
            root: "draft".into(),
            revision: None,
        };
        let page = lookup(conn, &reference).unwrap().unwrap();
        let first = get(conn, "page").unwrap().unwrap().fact;
        (page.root, page.current.unwrap().fact, first)
    };
    let (root, current, _) = page(&conn);
    assert_eq!(root, "page");
    assert_eq!(current.key.as_deref(), Some(winner.as_str()));
    assert_eq!(current.author, Author::Operator);
    assert_eq!(current.via, Channel::Cli);
    assert_eq!(current.machine, "synthetic-machine");
    let before = page(&conn);
    assert_eq!(page(&copy), before);
    drop(conn);

    let instance = |world: &WriterArchive| {
        let index = crate::archive::open_read(&world.archive.paths.index_db()).unwrap();
        crate::meta_get(&index, "index_instance").unwrap().unwrap()
    };
    let original = instance(&world);
    let reopened = crate::fixture::arrivals::reopen_with_changed_rule(world, "parse");
    assert_ne!(instance(&reopened), original);
    let again = reopened
        .writer
        .archive()
        .user(operator_request(winner.clone(), rename("page", &winner)))
        .unwrap();
    assert!(again.repeat);
    assert_eq!(again.id, winner);
    let fresh = crate::authored_records::test_db::writer(&reopened.archive.paths);
    assert_eq!(page(&fresh), before);
}
