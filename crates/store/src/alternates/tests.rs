use super::*;
use crate::annotations::apply_revisions;
use polylogue_model::{NewAlternatePart, user::UserWrite};

fn request(id: &str, base: Option<&str>, text: &str) -> UserRequest {
    UserRequest {
        authorship: polylogue_model::authorship::Authorship {
            author: polylogue_model::Author::Agent(None),
            via: polylogue_model::authorship::Channel::Mcp,
        },
        id: id.into(),
        machine: "machine".into(),
        at: Timestamp::from_unix_ms(1).unwrap(),
        write: UserWrite::Alternate {
            alternate: NewAlternate {
                base: base.map(Into::into),
                source: "message:codex:source".into(),
                source_hash: BlobHash([1; 32]),
                kind: AlternateKind::Translation,
                from_lang: Some("en".into()),
                to_lang: Some("pl".into()),
                method: Some("translation".into()),
                parts: vec![NewAlternatePart {
                    of: "block:codex:source#0".into(),
                    of_hash: BlobHash([2; 32]),
                    relation: AlternateRelation::Translates,
                    body: text.into(),
                }],
            },
        },
    }
}
fn write_request(conn: &mut Connection, r: &UserRequest, counter: i64) {
    let tx = conn.transaction().unwrap();
    crate::user_writes::tests::apply(&tx, r, counter).unwrap();
    tx.commit().unwrap();
}
fn archive() -> Connection {
    crate::authored_records::test_db::archive()
}
#[test]
fn alternate_revisions_follow_the_graph_and_keep_parts() {
    let mut conn = archive();
    let first = request("first", None, "Pierwszy");
    write_request(&mut conn, &first, 9);
    let correction = request("correction", Some("first"), "Poprawiony");
    write_request(&mut conn, &correction, 2);
    assert_eq!(
        heads(&conn, "first")
            .unwrap()
            .iter()
            .map(|v| v.id.as_str())
            .collect::<Vec<_>>(),
        vec!["correction"]
    );
    let mut body = String::new();
    rows::parts(&conn, "correction", |part| {
        assert_eq!(part.n, 0);
        assert_eq!(part.of_hash, BlobHash([2; 32]));
        body = part.body;
        Ok(())
    })
    .unwrap();
    assert_eq!(body, "Poprawiony");
    let stale = request("stale", Some("first"), "Stary");
    let tx = conn.transaction().unwrap();
    assert!(matches!(
        crate::user_writes::tests::apply(&tx, &stale, 10),
        Err(StoreError::Stale { .. })
    ));
    drop(tx);
    assert!(rows::get(&conn, "stale").unwrap().is_none());
}
#[test]
fn alternate_application_keeps_forks_and_restores_base() {
    let mut from = archive();
    let first = request("first", None, "Pierwszy");
    write_request(&mut from, &first, 1);
    let first_effect = capture(&from, &first, 1).unwrap();
    let correction = request("correction", Some("first"), "Poprawiony");
    write_request(&mut from, &correction, 2);
    let mut effect = capture(&from, &correction, 2).unwrap();
    let mut fork = effect.alternates[0].clone();
    fork.id = "fork".into();
    effect.alternates.push(fork);
    let mut part = effect.alternate_parts[0].clone();
    part.alternate = "fork".into();
    effect.alternate_parts.push(part);
    let to = archive();
    apply_revisions(&to, &[], &first_effect, 10).unwrap();
    apply_revisions(&to, &[], &effect, 4).unwrap();
    let sql_heads = |root: &str| {
        let predicate = current_sql("v");
        to.prepare(&format!(
            "SELECT v.id FROM authored.alternate v WHERE v.root=?1 AND {predicate} ORDER BY v.id"
        ))
        .unwrap()
        .query_map([root], |row| row.get::<_, String>(0))
        .unwrap()
        .collect::<rusqlite::Result<Vec<_>>>()
        .unwrap()
    };
    let graph_heads = |root: &str| {
        heads(&to, root)
            .unwrap()
            .iter()
            .map(|v| v.id.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(sql_heads("first"), graph_heads("first"));
    // A restored revision cannot move its known base to another family.
    let mut unrelated = effect.clone();
    unrelated.alternates.truncate(1);
    unrelated.alternate_parts.truncate(1);
    unrelated.alternates[0].id = "unrelated".into();
    unrelated.alternates[0].root = "another-root".into();
    unrelated.alternate_parts[0].alternate = "unrelated".into();
    assert!(matches!(
        apply_revisions(&to, &[], &unrelated, 5),
        Err(StoreError::Refused(
            polylogue_model::Reason::AlternateRevisionChanges {}
        ))
    ));
    unrelated.alternates[0].base = None;
    apply_revisions(&to, &[], &unrelated, 5).unwrap();
    assert_eq!(sql_heads("first"), graph_heads("first"));
    assert_eq!(sql_heads("another-root"), graph_heads("another-root"));
    assert_eq!(sql_heads("first"), ["correction", "fork"]);
    assert_eq!(sql_heads("another-root"), ["unrelated"]);

    assert_eq!(heads(&to, "first").unwrap().len(), 2);
    let withdraw = |id: &str, targets: &[&str], counter| {
        use polylogue_model::{
            Author, Reference,
            annotation::{AnnotationFact, AnnotationKind, AnnotationLink, LinkRole},
        };
        let fact = AnnotationFact {
            id: id.into(),
            root: id.into(),
            kind: AnnotationKind::Withdrawal,
            key: None,
            value: None,
            author: Author::Operator,
            via: polylogue_model::authorship::Channel::Cli,
            machine: "machine".into(),
            created_at: Some(Timestamp::from_unix_ms(1).unwrap()),
            valid_until: None,
            links: targets
                .iter()
                .map(|reference| AnnotationLink {
                    role: LinkRole::Withdraws,
                    reference: Reference::parse(reference).unwrap(),
                    seen_hash: None,
                    quote: None,
                    reading_version: None,
                })
                .collect(),
        };
        crate::annotations::apply(&to, &[fact], counter).unwrap();
    };
    withdraw(
        "withdraw",
        &["alternate:first@correction", "alternate:first@fork"],
        20,
    );
    let remaining = heads(&to, "first").unwrap();
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].id, "first");
    assert_eq!(sql_heads("first"), graph_heads("first"));
    withdraw("restore", &["annotation:withdraw@withdraw"], 21);
    assert_eq!(heads(&to, "first").unwrap().len(), 2);
    assert_eq!(sql_heads("first"), graph_heads("first"));
}
#[test]
fn alternate_source_binding_cannot_be_changed_by_a_revision() {
    type Change = fn(&mut NewAlternate);
    let changes: [(&str, Change); 5] = [
        ("source", |v| v.source = "message:codex:other".into()),
        ("source_hash", |v| v.source_hash = BlobHash([3; 32])),
        ("kind", |v| v.kind = AlternateKind::Summary),
        ("from_lang", |v| v.from_lang = Some("de".into())),
        ("to_lang", |v| v.to_lang = Some("de".into())),
    ];
    for (field, change) in changes {
        let mut conn = archive();
        write_request(&mut conn, &request("first", None, "Text"), 1);
        let mut changed = request("changed", Some("first"), "Text");
        let UserWrite::Alternate { alternate } = &mut changed.write else {
            unreachable!()
        };
        change(alternate);
        let tx = conn.transaction().unwrap();
        assert!(
            matches!(
                crate::user_writes::tests::apply(&tx, &changed, 2),
                Err(StoreError::Refused(
                    polylogue_model::Reason::AlternateRevisionChanges {}
                ))
            ),
            "changing {field} must be refused"
        );
    }
    let mut conn = archive();
    write_request(&mut conn, &request("first", None, "Text"), 1);
    let same = request("same", Some("first"), "Corrected");
    let tx = conn.transaction().unwrap();
    crate::user_writes::tests::apply(&tx, &same, 2).unwrap();
}

#[test]
fn alternate_text_is_derived_and_tracks_source_lifecycle() {
    let mut standalone = archive();
    let request = request("first", None, "Tłumaczenie uniquely searchable");
    write_request(&mut standalone, &request, 1);
    let effect = capture(&standalone, &request, 1).unwrap();
    let index = archive();
    crate::schema::create_index(&index).unwrap();
    apply_revisions(&index, &[], &effect, 7).unwrap();
    project(&index).unwrap();
    project(&index).unwrap();
    let count: i64 = index
        .query_row(
            "SELECT count(*) FROM alternate_fts WHERE alternate_fts MATCH 'uniquely'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(count, 1);
    assert_eq!(
        index
            .query_row("SELECT count(*) FROM alternate_text", [], |row| row
                .get::<_, i64>(0))
            .unwrap(),
        1
    );
    index
        .execute("DELETE FROM authored.alternate_part", [])
        .unwrap();
    index.execute("DELETE FROM authored.alternate", []).unwrap();
    project(&index).unwrap();
    assert_eq!(
        index
            .query_row(
                "SELECT count(*) FROM alternate_fts WHERE alternate_fts MATCH 'uniquely'",
                [],
                |row| row.get::<_, i64>(0)
            )
            .unwrap(),
        0
    );
}

#[test]
fn alternate_restoration_is_idempotent_and_refuses_changed_facts() {
    let mut original = archive();
    let mut request = request("first", None, "Original");
    request.at = Timestamp::parse_rfc3339("2026-01-02T03:04:05.123456789Z").unwrap();
    write_request(&mut original, &request, 1);
    let effect = capture(&original, &request, 1).unwrap();
    // Stored at millisecond precision.
    assert_eq!(
        effect.alternates[0].created_at,
        Timestamp::from_unix_ms(request.at.unix_ms()).unwrap()
    );
    let restored = archive();
    apply_revisions(&restored, &[], &effect, 10).unwrap();
    apply_revisions(&restored, &[], &effect, 11).unwrap();
    let stored = rows::get(&restored, "first").unwrap().unwrap();
    assert_eq!(stored.id, "first");
    assert_eq!(stored.root, "first");
    assert_eq!(stored.base, None);
    assert_eq!(stored.source, "message:codex:source");
    assert_eq!(stored.source_hash, BlobHash([1; 32]));
    assert_eq!(stored.kind, AlternateKind::Translation);
    assert_eq!(stored.from_lang.as_deref(), Some("en"));
    assert_eq!(stored.to_lang.as_deref(), Some("pl"));
    assert_eq!(stored.method.as_deref(), Some("translation"));
    assert_eq!(stored.machine, "machine");
    assert_eq!(stored.created_at, effect.alternates[0].created_at);
    assert_eq!(stored.commit_number, 10);
    let mut expected = effect.alternates[0].clone();
    expected.commit_number = 10;
    assert_eq!(rows::get(&restored, "first").unwrap(), Some(expected));
    let mut changed = effect.clone();
    changed.alternate_parts[0].body = "Changed".into();
    assert!(matches!(
        apply_revisions(&restored, &[], &changed, 12),
        Err(StoreError::Conflict(_))
    ));
    let mut body = String::new();
    rows::parts(&restored, "first", |part| {
        body = part.body;
        Ok(())
    })
    .unwrap();
    assert_eq!(body, "Original");
}

#[test]
fn an_applied_alternate_keeps_authorship() {
    let mut origin = archive();
    let request = request("first", None, "Original");
    write_request(&mut origin, &request, 1);
    let effect = capture(&origin, &request, 1).unwrap();
    let target = archive();
    apply_revisions(&target, &[], &effect, 2).unwrap();
    let original = rows::get(&target, "first").unwrap().unwrap();
    assert_eq!(original.author, Author::Agent(None));
    assert_eq!(original.machine, "machine");
}

#[test]
fn alternate_early_stop_precedes_later_body_decode() {
    let mut conn = archive();
    let mut request = request("early-stop", None, "first");
    let UserWrite::Alternate { alternate } = &mut request.write else {
        unreachable!()
    };
    alternate.parts.push(NewAlternatePart {
        of: "block:codex:source#1".into(),
        of_hash: BlobHash([3; 32]),
        relation: AlternateRelation::Translates,
        body: "later".into(),
    });
    write_request(&mut conn, &request, 10);
    conn.execute(
        "UPDATE authored.alternate_part SET body=?1 WHERE alternate='early-stop' AND position=1",
        [vec![255u8]],
    )
    .unwrap();
    let mut numbers = Vec::new();
    rows::parts_while(&conn, "early-stop", |part| {
        numbers.push(part.n);
        Ok(false)
    })
    .unwrap();
    assert_eq!(numbers, vec![0]);
    assert!(rows::parts(&conn, "early-stop", |_| Ok(())).is_err());
}

#[test]
fn live_alternate_reads_use_one_source_snapshot_and_search_the_committed_text() {
    // A reader keeps its snapshot across a write in the installed index's
    // WAL (docs/architecture.md, Durability).
    let archive = crate::fixture::writer::WriterArchive::new();
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let before = pool.reader().unwrap();
    assert!(before.alternate("first").unwrap().is_none());
    let mut first = request("first", None, "uniqueword");
    let UserWrite::Alternate { alternate } = &mut first.write else {
        unreachable!()
    };
    alternate.parts.extend([
        NewAlternatePart {
            of: "block:codex:source#1".into(),
            of_hash: BlobHash([4; 32]),
            relation: AlternateRelation::Translates,
            body: "different source".into(),
        },
        NewAlternatePart {
            of: "block:codex:source#0".into(),
            of_hash: BlobHash([2; 32]),
            relation: AlternateRelation::Translates,
            body: "second alternate part".into(),
        },
    ]);
    archive.writer.archive().user(first).unwrap();
    assert!(before.alternate("first").unwrap().is_none());
    drop(before);
    // Its text is searchable once the index writer has followed the commit.
    archive.writer.flush_rows().unwrap();
    let reader = pool.reader().unwrap();
    assert!(reader.alternate("first").unwrap().is_some());
    let alternate = reader.alternate("first").unwrap().unwrap();
    assert_eq!(alternate.author, Author::Agent(None));
    assert_eq!(alternate.via, "mcp");
    let enabled = vec!["translation:pl".into()];
    assert_eq!(
        reader
            .selected_alternate("message:codex:source", BlobHash([1; 32]), &enabled, false)
            .unwrap()
            .unwrap()
            .id,
        "first"
    );
    assert!(
        reader
            .selected_alternate("message:codex:source", BlobHash([9; 32]), &enabled, false)
            .unwrap()
            .is_none()
    );
    assert_eq!(
        reader
            .selected_alternate("message:codex:source", BlobHash([9; 32]), &enabled, true)
            .unwrap()
            .unwrap()
            .id,
        "first",
    );
    let mut hits = Vec::new();
    reader
        .visit_alternate_search("uniqueword", Some("pl"), |hit| {
            hits.push(hit.part.body);
            Ok(())
        })
        .unwrap();
    assert_eq!(hits, ["uniqueword"]);
    let mut hits = 0;
    reader
        .visit_alternate_search("uniqueword", Some("en"), |_| {
            hits += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(hits, 0);
    drop(reader);
    archive
        .writer
        .archive()
        .user(request("second-root", None, "otherword"))
        .unwrap();
    let reader = pool.reader().unwrap();
    assert!(matches!(
        reader.selected_alternate("message:codex:source", BlobHash([1; 32]), &enabled, false),
        Err(StoreError::Ambiguous { .. })
    ));
    assert!(matches!(
        reader.selected_alternate("message:codex:source", BlobHash([9; 32]), &enabled, true),
        Err(StoreError::Ambiguous { .. })
    ));
    drop(reader);
    let mut fresh = request("fresh-root", None, "freshword");
    let UserWrite::Alternate { alternate } = &mut fresh.write else {
        unreachable!()
    };
    alternate.source_hash = BlobHash([9; 32]);
    archive.writer.archive().user(fresh).unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        reader
            .selected_alternate("message:codex:source", BlobHash([9; 32]), &enabled, true)
            .unwrap()
            .unwrap()
            .id,
        "fresh-root"
    );
}

fn edition(id: &str, base: Option<&str>) -> Alternate {
    Alternate {
        id: id.into(),
        root: "a".into(),
        base: base.map(str::to_owned),
        source: "message:codex:source".into(),
        source_hash: BlobHash([1; 32]),
        kind: AlternateKind::Translation,
        from_lang: Some("en".into()),
        to_lang: Some("pl".into()),
        author: Author::Operator,
        via: "cli".into(),
        method: None,
        machine: "original".into(),
        created_at: Timestamp::from_unix_ms(1).unwrap(),
        commit_number: 1,
    }
}

fn restore(conn: &Connection, alternates: Vec<Alternate>) -> Result<()> {
    apply_revisions(
        conn,
        &[],
        &AlternateEffect {
            alternates,
            alternate_parts: Vec::new(),
        },
        1,
    )
}

fn withdrawal(conn: &Connection, id: &str, target: &str) {
    use polylogue_model::{
        Reference,
        annotation::{AnnotationFact, AnnotationKind, AnnotationLink, LinkRole},
    };
    crate::annotations::apply(
        conn,
        &[AnnotationFact {
            root: id.into(),
            id: id.into(),
            kind: AnnotationKind::Withdrawal,
            key: None,
            value: None,
            author: Author::Operator,
            via: polylogue_model::authorship::Channel::Import,
            machine: "original".into(),
            created_at: Some(Timestamp::from_unix_ms(1).unwrap()),
            valid_until: None,
            links: vec![AnnotationLink {
                role: LinkRole::Withdraws,
                reference: Reference::parse(target).unwrap(),
                seen_hash: None,
                quote: None,
                reading_version: None,
            }],
        }],
        2,
    )
    .unwrap();
}

#[test]
fn missing_base_reconnects_through_withdrawn_intermediate_in_either_order() {
    for reverse in [false, true] {
        let conn = archive();
        let mut d = edition("d", None);
        d.root = "d".into();
        restore(&conn, vec![d]).unwrap();
        let current = || current_revisions::head_ids(&conn, Entity::Alternate, "a").unwrap();
        if reverse {
            withdrawal(&conn, "e", "annotation:d@d");
            withdrawal(&conn, "d", "alternate:a@c");
            withdrawal(&conn, "w", "alternate:a@b");
        }
        restore(&conn, vec![edition("c", Some("b")), edition("a", None)]).unwrap();
        assert_eq!(current(), ["a", "c"]);
        restore(&conn, vec![edition("b", Some("a"))]).unwrap();
        assert_eq!(current(), ["c"]);
        if !reverse {
            withdrawal(&conn, "w", "alternate:a@b");
            assert_eq!(current(), ["c"]);
            withdrawal(&conn, "d", "alternate:a@c");
            assert_eq!(current(), ["a"]);
            withdrawal(&conn, "e", "annotation:d@d");
        }
        assert_eq!(current(), ["c"]);
        assert_eq!(heads(&conn, "d").unwrap()[0].id, "d");
        assert!(
            current_revisions::head_ids(&conn, Entity::Annotation, "d")
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            crate::annotations::get(&conn, "d")
                .unwrap()
                .unwrap()
                .fact
                .root,
            "d"
        );
    }
}

#[test]
fn either_endpoint_checks_alternate_binding_and_the_edge_closing_a_cycle() {
    let changes: [fn(&mut Alternate); 6] = [
        |v| v.root = "other".into(),
        |v| v.source = "message:codex:other".into(),
        |v| v.source_hash = BlobHash([2; 32]),
        |v| v.kind = AlternateKind::Summary,
        |v| v.from_lang = None,
        |v| v.to_lang = Some("de".into()),
    ];
    for change in changes {
        for reverse in [false, true] {
            let conn = archive();
            let mut child = edition("b", Some("a"));
            change(&mut child);
            let mut pair = [edition("a", None), child];
            if reverse {
                pair.reverse()
            }
            let [first, last] = pair;
            restore(&conn, vec![first.clone()]).unwrap();
            assert!(matches!(
                restore(&conn, vec![last.clone()]),
                Err(StoreError::Refused(
                    polylogue_model::Reason::AlternateRevisionChanges {}
                ))
            ));
            assert!(rows::get(&conn, &last.id).unwrap().is_none());
            assert_eq!(heads(&conn, &first.root).unwrap(), [first]);
        }
    }
    let conn = archive();
    restore(
        &conn,
        vec![edition("a", Some("c")), edition("c", Some("b"))],
    )
    .unwrap();
    for closing in [edition("b", Some("a")), edition("x", Some("x"))] {
        let error = restore(&conn, vec![closing.clone()]).unwrap_err();
        assert!(error.to_string().contains("cycle"), "{error}");
        assert!(rows::get(&conn, &closing.id).unwrap().is_none());
    }
}

#[test]
fn family_seeks_and_an_unrelated_note_ignore_the_size_of_the_alternate_graph() {
    use polylogue_model::annotation::{AnnotationFact, AnnotationKind, AnnotationLink, LinkRole};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let mut costs = Vec::new();
    for size in [8, 1000] {
        let conn = archive();
        let mut family = vec![edition("a", None)];
        for n in 1..size {
            let base = family.last().unwrap().id.clone();
            family.push(edition(&format!("v{n}"), Some(&base)));
        }
        let mut independent = edition("independent", None);
        independent.root = "independent".into();
        family.push(independent);
        restore(&conn, family).unwrap();
        // Only two alternate standings change when the last edition is withdrawn.
        let before = conn.total_changes();
        withdrawal(&conn, "remove", &format!("alternate:a@v{}", size - 1));
        assert_eq!(conn.total_changes() - before, 5); // fact, link, its standing and two alternate changes
        assert_eq!(heads(&conn, "a").unwrap()[0].id, format!("v{}", size - 2));
        withdrawal(&conn, "undo", "annotation:remove");
        assert_eq!(heads(&conn, "a").unwrap()[0].id, format!("v{}", size - 1));

        let steps = Arc::new(AtomicUsize::new(0));
        let measured = Arc::clone(&steps);
        conn.progress_handler(
            1,
            Some(move || {
                measured.fetch_add(1, Ordering::Relaxed);
                false
            }),
        )
        .unwrap();
        assert_eq!(heads(&conn, "independent").unwrap()[0].id, "independent");
        let seek = steps.swap(0, Ordering::Relaxed);
        crate::annotations::apply(
            &conn,
            &[AnnotationFact {
                root: "note".into(),
                id: "note".into(),
                kind: AnnotationKind::Note,
                key: None,
                value: Some(serde_json::json!("unrelated")),
                author: Author::Operator,
                via: polylogue_model::authorship::Channel::Import,
                machine: "original".into(),
                created_at: None,
                valid_until: None,
                links: vec![AnnotationLink {
                    role: LinkRole::About,
                    reference: polylogue_model::Reference::parse("session:codex:other").unwrap(),
                    seen_hash: None,
                    quote: None,
                    reading_version: None,
                }],
            }],
            3,
        )
        .unwrap();
        conn.progress_handler(0, None::<fn() -> bool>).unwrap();
        costs.push([seek, steps.load(Ordering::Relaxed)]);
    }
    for work in 0..2 {
        assert!(
            costs[1][work] < 2 * costs[0][work],
            "SQLite steps for head lookup and note at 8 and 1000 revisions: {costs:?}"
        );
    }
}

#[test]
fn standing_upgrade_preserves_facts_and_refuses_contradictions_atomically() {
    use crate::index::file::ArchiveId;
    use crate::schema::{AUTHORED, ArchiveFile, archive_file};
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("authored.db");
    let id = ArchiveId("0123456789abcdef0123456789abcdef".into());
    let connect = || {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute("ATTACH DATABASE ?1 AS authored", [path.to_str().unwrap()])
            .unwrap();
        conn
    };
    let conn = connect();
    let old = ArchiveFile {
        additions: &AUTHORED.additions[..4],
        ..AUTHORED
    };
    assert_eq!(archive_file::open(&conn, &old, None, &id).unwrap(), 5);
    conn.execute_batch(
        "INSERT INTO authored.annotation(id,root,kind,author,via,machine,commit_number)
             VALUES('a','a','withdrawal','operator','cli','original',4);
         INSERT INTO authored.annotation_link(annotation,role,ref) VALUES('a','withdraws','alternate:a@b');
         INSERT INTO authored.annotation_current VALUES('a','a','withdrawn');
         INSERT INTO authored.request(id,content_hash,created_at,request,outcome,effect,commit_number)
             VALUES('payload',zeroblob(32),1,x'0010',x'20',x'30ff',3);"
    ).unwrap();
    let a = edition("a", None);
    let b = edition("b", Some("a"));
    rows::insert(&conn, &a, 1).unwrap();
    rows::insert(&conn, &b, 2).unwrap();
    let upgrade = || archive_file::open(&conn, &AUTHORED, Some(5), &id);
    assert!(upgrade().is_err());
    assert!(archive_file::check(&conn, &old).unwrap().is_none());
    conn.execute("UPDATE authored.annotation_current SET state='current'", [])
        .unwrap();
    conn.execute(
        "UPDATE authored.alternate SET root='wrong' WHERE id='b'",
        [],
    )
    .unwrap();
    let error = upgrade().unwrap_err();
    assert!(error.to_string().contains("alternate:a@a"), "{error}");
    assert!(archive_file::check(&conn, &old).unwrap().is_none());
    conn.execute("UPDATE authored.alternate SET root='a' WHERE id='b'", [])
        .unwrap();
    assert_eq!(upgrade().unwrap(), AUTHORED.format());
    drop(conn);
    let conn = connect();
    let changes = conn.total_changes();
    archive_file::open(&conn, &AUTHORED, Some(AUTHORED.format()), &id).unwrap();
    assert_eq!(conn.total_changes(), changes);
    assert_eq!(heads(&conn, "a").unwrap(), [a]);
    assert_eq!(
        current_revisions::head_ids(&conn, Entity::Annotation, "a").unwrap(),
        ["a"]
    );
    assert_eq!(
        conn.query_row(
            "SELECT state FROM authored.revision_standing WHERE kind='alternate' AND id='b'",
            [],
            |r| r.get::<_, String>(0)
        )
        .unwrap(),
        "withdrawn"
    );
    assert_eq!(
        rows::get(&conn, "b").unwrap().unwrap(),
        Alternate {
            commit_number: 2,
            ..b
        }
    );
    let payload:String=conn.query_row(
        "SELECT hex(request)||hex(outcome)||hex(effect) FROM authored.request WHERE id='payload'",
        [],|r|r.get(0)
    ).unwrap();
    assert_eq!(payload, "00102030FF");
}

#[test]
fn a_withdrawal_finds_its_target_among_revisions_of_the_named_kind() {
    use polylogue_model::{Reference, annotation::AnnotationKind};
    let mut conn = archive();
    let with = |id: &str, write: UserWrite| UserRequest {
        id: id.into(),
        write,
        ..request(id, None, "")
    };
    let withdraw = |id: &str, target: &str| {
        with(
            id,
            UserWrite::WithdrawAnnotations {
                targets: vec![Reference::parse(target).unwrap()],
                reason: None,
            },
        )
    };
    crate::annotations::apply(
        &conn,
        &[polylogue_model::annotation::AnnotationFact {
            root: "note".into(),
            id: "note".into(),
            kind: AnnotationKind::Note,
            key: None,
            value: Some("text".into()),
            author: Author::Operator,
            via: polylogue_model::authorship::Channel::Import,
            machine: "original".into(),
            created_at: Some(Timestamp::from_unix_ms(1).unwrap()),
            valid_until: None,
            links: vec![polylogue_model::annotation::AnnotationLink {
                role: polylogue_model::annotation::LinkRole::About,
                reference: Reference::parse("session:codex:subject").unwrap(),
                seen_hash: None,
                quote: None,
                reading_version: None,
            }],
        }],
        1,
    )
    .unwrap();
    write_request(&mut conn, &request("translation", None, "tekst"), 2);
    // Each raw ID exists only in the other kind.
    for (id, target) in [
        ("w1", "alternate:note"),
        ("w2", "alternate:note@note"),
        ("w3", "annotation:translation"),
        ("w4", "annotation:translation@translation"),
    ] {
        let tx = conn.transaction().unwrap();
        let refused = crate::user_writes::tests::apply(&tx, &withdraw(id, target), 3).unwrap_err();
        assert!(
            matches!(&refused, StoreError::NotFound(reference) if reference == target),
            "{target}: {refused:?}"
        );
    }
    write_request(&mut conn, &withdraw("w5", "alternate:translation"), 4);
    assert!(heads(&conn, "translation").unwrap().is_empty());
    assert_eq!(
        current_revisions::head_ids(&conn, Entity::Annotation, "note").unwrap(),
        vec!["note".to_owned()]
    );
}

#[test]
fn variant_with_two_heads_is_ambiguous() {
    // Two current revisions of one root: naming the root by reference is
    // ambiguous, and selecting an alternate for its source is too.
    // A fork arises when another machine's revision of the same base is
    // restored next to the local one.
    let archive = crate::fixture::writer::WriterArchive::new();
    for r in [
        request("first", None, "one"),
        request("left", Some("first"), "two"),
    ] {
        archive.writer.archive().user(r).unwrap();
    }
    let conn = Connection::open_in_memory().unwrap();
    conn.execute(
        "ATTACH ?1 AS authored",
        [archive.archive.paths.authored_db().to_str().unwrap()],
    )
    .unwrap();
    let mut right = edition("right", Some("first"));
    right.root = "first".into();
    restore(&conn, vec![right]).unwrap();
    drop(conn);
    archive.writer.flush_rows().unwrap();
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let enabled = vec!["translation:pl".into()];
    let Err(StoreError::Ambiguous { mut candidates, .. }) =
        reader.selected_alternate("message:codex:source", BlobHash([1; 32]), &enabled, false)
    else {
        panic!("a root with two heads is ambiguous");
    };
    candidates.sort();
    assert_eq!(
        candidates,
        [
            reference_string("first", "left"),
            reference_string("first", "right")
        ]
    );
}
