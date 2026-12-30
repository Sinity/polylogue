//! Tests of the stored current-revision index and the annotation write path, run
//! through the real writer on a standalone archive.
use crate::fixture::authored::{operator_request, request};
use crate::fixture::writer::WriterArchive;
use crate::{ReadPool, StoreError};
use authored::{Header, History, Revision, Target};
use polylogue_model::{
    Alternate, AlternateEffect, AlternateKind, Author, BlobHash, Reference, RevisionReference,
    Timestamp,
    annotation::{
        AnnotationFact, AnnotationKind, AnnotationLink, AnnotationPatch, Change, LinkRole,
        NewAnnotation, NewAnnotationLink,
    },
    authorship::{Authorship, Channel},
    user::{UserOutcome, UserWrite},
};
use proptest::prelude::*;
use rusqlite::Connection;

fn r(text: &str) -> Reference {
    Reference::parse(text).unwrap()
}

fn statement(kind: AnnotationKind, key: Option<&str>, value: serde_json::Value) -> NewAnnotation {
    NewAnnotation {
        kind,
        key: key.map(str::to_owned),
        value: Some(value),
        valid_until: None,
        links: vec![NewAnnotationLink {
            role: LinkRole::About,
            reference: r("session:codex:subject"),
        }],
    }
}

struct World {
    archive: WriterArchive,
    next: u32,
}

impl World {
    fn new() -> Self {
        Self {
            archive: WriterArchive::new(),
            next: 0,
        }
    }
    fn id(&mut self) -> String {
        self.next += 1;
        format!("request-{:03}", self.next)
    }
    fn write(&mut self, write: UserWrite) -> crate::Result<UserOutcome> {
        let id = self.id();
        self.archive
            .writer
            .archive()
            .user(operator_request(id, write))
    }
    fn write_via(&mut self, via: Channel, write: UserWrite) -> crate::Result<UserOutcome> {
        let id = self.id();
        self.archive.writer.archive().user(request(
            id,
            write,
            Authorship {
                author: Author::Operator,
                via,
            },
        ))
    }
    fn note(&mut self, text: &str) -> String {
        self.write(UserWrite::Assert {
            annotations: vec![statement(AnnotationKind::Note, None, text.into())],
        })
        .unwrap()
        .id
    }
    fn revise(&mut self, root: &str, base: &str, text: &str) -> crate::Result<UserOutcome> {
        self.write(UserWrite::ReviseAnnotations {
            bases: vec![RevisionReference::exact(root.into(), base.into())],
            patch: AnnotationPatch {
                value: Change::Set(text.into()),
                ..Default::default()
            },
            patches: Vec::new(),
            additions: Vec::new(),
        })
    }
    fn withdraw(&mut self, target: &str) -> String {
        self.write(UserWrite::WithdrawAnnotations {
            targets: vec![r(target)],
            reason: None,
        })
        .unwrap()
        .id
    }
    fn heads(&self, root: &str) -> Vec<String> {
        let reads = ReadPool::open(&self.archive.archive).unwrap();
        let reader = reads.reader().unwrap();
        reader
            .annotation_family_heads(root)
            .unwrap()
            .unwrap_or_default()
    }
    fn archive_db(&self) -> Connection {
        crate::authored_records::test_db::writer(&self.archive.archive.paths)
    }
    fn count(&self, table: &str) -> i64 {
        self.archive_db()
            .query_row(
                &format!("SELECT count(*) FROM authored.{table}"),
                [],
                |row| row.get(0),
            )
            .unwrap()
    }
}

#[test]
fn withdrawing_a_middle_revision_leaves_the_newest_current_without_a_conflict() {
    let mut world = World::new();
    let r1 = world.note("first");
    let r2 = world.revise(&r1, &r1, "second").unwrap().id;
    let r3 = world.revise(&r1, &r2, "third").unwrap().id;
    assert_eq!(world.heads(&r1), vec![r3.clone()]);
    let withdraw_r2 = world.withdraw(&format!("annotation:{r1}@{r2}"));
    assert_eq!(world.heads(&r1), vec![r3.clone()]);
    // Withdrawing the withdrawal of R2 changes nothing visible: R3 stays.
    world.withdraw(&format!("annotation:{withdraw_r2}@{withdraw_r2}"));
    assert_eq!(world.heads(&r1), vec![r3.clone()]);
    // With R3 withdrawn, R2 is current again; with R2 withdrawn too, R1.
    world.withdraw(&format!("annotation:{r1}@{r3}"));
    assert_eq!(world.heads(&r1), vec![r2.clone()]);
    world.withdraw(&format!("annotation:{r1}@{r2}"));
    assert_eq!(world.heads(&r1), vec![r1.clone()]);
    // Withdrawing the root withdraws every revision.
    world.withdraw(&format!("annotation:{r1}"));
    assert!(world.heads(&r1).is_empty());
}

#[test]
fn a_command_on_a_stale_base_is_refused_and_a_forking_channel_makes_a_visible_conflict() {
    let mut world = World::new();
    let r1 = world.note("first");
    let r2 = world.revise(&r1, &r1, "second").unwrap().id;
    let before = world.count("annotation");
    match world.revise(&r1, &r1, "stale") {
        Err(StoreError::Stale { reference, current }) => {
            assert_eq!(reference, format!("annotation:{r1}@{r1}"));
            assert_eq!(current, vec![format!("annotation:{r1}@{r2}")]);
        }
        other => panic!("expected a stale refusal, got {other:?}"),
    }
    assert_eq!(world.count("annotation"), before);
    let fork = world
        .write_via(
            Channel::Markup,
            UserWrite::ReviseAnnotations {
                bases: vec![RevisionReference::exact(r1.clone(), r1.clone())],
                patch: AnnotationPatch {
                    value: Change::Set("forked".into()),
                    ..Default::default()
                },
                patches: Vec::new(),
                additions: Vec::new(),
            },
        )
        .unwrap()
        .id;
    let mut heads = vec![r2.clone(), fork.clone()];
    heads.sort();
    assert_eq!(world.heads(&r1), heads);
    let resolved = world
        .write(UserWrite::ReviseAnnotations {
            bases: vec![
                RevisionReference::exact(r1.clone(), r2),
                RevisionReference::exact(r1.clone(), fork),
            ],
            patch: AnnotationPatch {
                value: Change::Set("resolved".into()),
                ..Default::default()
            },
            patches: Vec::new(),
            additions: Vec::new(),
        })
        .unwrap()
        .id;
    assert_eq!(world.heads(&r1), vec![resolved]);
}

#[test]
fn revision_receipt_keeps_stale_bases_in_request_order_on_retry() {
    let mut world = World::new();
    let first = world.note("first");
    let middle = world.note("middle");
    let last = world.note("last");
    world.revise(&first, &first, "edited").unwrap();
    world.revise(&last, &last, "edited").unwrap();
    let original = |root: &String| RevisionReference::exact(root.clone(), root.clone());
    let request = operator_request(
        world.id(),
        UserWrite::ReviseAnnotations {
            bases: vec![original(&last), original(&middle), original(&first)],
            patch: AnnotationPatch {
                value: Change::Set("bulk edit".into()),
                ..Default::default()
            },
            patches: Vec::new(),
            additions: Vec::new(),
        },
    );
    let writer = world.archive.writer.archive();
    let accepted = writer.submit(request.clone(), None).unwrap().outcome;
    assert_eq!(accepted.written.len(), 1);
    assert_eq!(
        accepted.unrevised,
        Some(vec![original(&last), original(&first)])
    );
    let replay = writer.submit(request, None).unwrap().outcome;
    assert!(replay.outcome.repeat);
    assert_eq!(replay.written, accepted.written);
    assert_eq!(replay.unrevised, accepted.unrevised);
}

#[test]
fn a_second_write_into_a_held_slot_revises_and_an_equal_tag_is_already_there() {
    let mut world = World::new();
    let title = |text: &str| UserWrite::Assert {
        annotations: vec![statement(AnnotationKind::Title, None, text.into())],
    };
    let first = world.write(title("first title")).unwrap();
    let second = world.write(title("second title")).unwrap();
    assert!(!second.repeat);
    assert_ne!(first.id, second.id);
    assert_eq!(world.heads(&first.id), vec![second.id.clone()]);
    let root: String = world
        .archive_db()
        .query_row(
            "SELECT root FROM authored.annotation WHERE id=?1",
            [&second.id],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(root, first.id);
    let tag = |value: serde_json::Value| UserWrite::Assert {
        annotations: vec![statement(
            AnnotationKind::Tag,
            Some("flaky"),
            serde_json::json!({ "value": value }),
        )],
    };
    let tagged = world.write(tag(1.into())).unwrap();
    let before = world.count("annotation");
    let again = world.write(tag(serde_json::json!(1.0))).unwrap();
    assert!(again.repeat);
    assert_eq!(again.id, tagged.id);
    assert_eq!(world.count("annotation"), before);
    let other = world.write(tag(2.into())).unwrap();
    assert!(!other.repeat);
    assert_eq!(world.heads(&other.id), vec![other.id.clone()]);
    assert_eq!(world.heads(&tagged.id), vec![tagged.id.clone()]);
    // After its withdrawal the slot is free again.
    world.withdraw(&format!("annotation:{}", tagged.id));
    let rewritten = world.write(tag(1.into())).unwrap();
    assert!(!rewritten.repeat);
    assert_eq!(world.heads(&rewritten.id), vec![rewritten.id.clone()]);
}

#[test]
fn a_single_valued_mark_over_several_rows_is_refused_and_writes_nothing() {
    let mut world = World::new();
    let outcome = |resolved: Vec<Reference>| UserWrite::AssertQuery {
        query: "sessions".into(),
        annotation: NewAnnotation {
            kind: AnnotationKind::Outcome,
            key: None,
            value: Some("solved".into()),
            valid_until: None,
            links: Vec::new(),
        },
        resolved,
    };
    let before = world.count("annotation");
    match world.write(outcome(vec![r("session:codex:a"), r("session:codex:b")])) {
        Err(StoreError::Refused(reason)) => assert_eq!(
            reason,
            polylogue_model::Reason::SingleValuedBulk {
                kind: "outcome".into(),
                rows: 2,
            }
        ),
        other => panic!("expected single_valued_bulk, got {other:?}"),
    }
    assert_eq!(world.count("annotation"), before);
    let first = world.write(outcome(vec![r("session:codex:a")])).unwrap();
    let second = world.write(outcome(vec![r("session:codex:a")])).unwrap();
    assert_eq!(world.heads(&first.id), vec![second.id]);
}

#[test]
fn a_request_commits_all_of_its_writes_or_none_and_numbers_them_from_one() {
    let mut world = World::new();
    let base = world.note("base");
    let newer = world.revise(&base, &base, "newer").unwrap().id;
    let before = world.count("annotation");
    let mut stale = statement(AnnotationKind::Note, None, "third".into());
    stale.links.push(NewAnnotationLink {
        role: LinkRole::Revises,
        reference: r(&format!("annotation:{base}@{base}")),
    });
    let refused = world.write(UserWrite::Assert {
        annotations: vec![
            statement(AnnotationKind::Note, None, "one".into()),
            statement(AnnotationKind::Note, None, "two".into()),
            stale,
        ],
    });
    assert!(
        matches!(refused, Err(StoreError::Stale { .. })),
        "{refused:?}"
    );
    assert_eq!(world.count("annotation"), before);
    assert_eq!(world.heads(&base), vec![newer]);
    let id = world.id();
    let outcome = world
        .archive
        .writer
        .archive()
        .user(operator_request(
            id.clone(),
            UserWrite::Assert {
                annotations: vec![
                    statement(AnnotationKind::Note, None, "one".into()),
                    statement(AnnotationKind::Note, None, "two".into()),
                    statement(AnnotationKind::Note, None, "three".into()),
                ],
            },
        ))
        .unwrap();
    assert_eq!(outcome.id, format!("{id}.1"));
    let written: Vec<String> = world
        .archive_db()
        .prepare("SELECT id FROM authored.annotation WHERE id LIKE ?1 ORDER BY id")
        .unwrap()
        .query_map([format!("{id}.%")], |row| row.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    assert_eq!(
        written,
        vec![format!("{id}.1"), format!("{id}.2"), format!("{id}.3")]
    );
}

#[test]
fn a_relation_also_points_about_the_same_revision() {
    let mut world = World::new();
    let claim = world.note("a claim");
    let challenge = world
        .write(UserWrite::Assert {
            annotations: vec![NewAnnotation {
                kind: AnnotationKind::Note,
                key: None,
                value: Some("it does not hold".into()),
                valid_until: None,
                links: vec![NewAnnotationLink {
                    role: LinkRole::Challenges,
                    reference: r(&format!("annotation:{claim}@{claim}")),
                }],
            }],
        })
        .unwrap()
        .id;
    let roles: Vec<(String, String)> = world
        .archive_db()
        .prepare("SELECT role,ref FROM authored.annotation_link WHERE annotation=?1 ORDER BY role")
        .unwrap()
        .query_map([&challenge], |row| Ok((row.get(0)?, row.get(1)?)))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    let target = format!("annotation:{claim}@{claim}");
    assert_eq!(
        roles,
        vec![
            ("about".into(), target.clone()),
            ("challenges".into(), target)
        ]
    );
}

#[test]
fn every_stored_annotation_has_author_channel_and_machine() {
    let mut world = World::new();
    world.note("noted");
    let db = world.archive_db();
    for (column, row) in [
        ("author", "NULL,'cli','host',1"),
        ("via", "'operator',NULL,'host',1"),
        ("machine", "'operator','cli',NULL,1"),
    ] {
        let refused = db.execute(
            &format!(
                "INSERT INTO authored.annotation(id,root,kind,author,via,machine,created_at,commit_number) VALUES('x','x','note',{row},1)"
            ),
            [],
        );
        assert!(refused.is_err(), "a null {column} was stored");
    }
}

#[test]
fn reading_current_annotations_about_a_target_uses_indexes_only() {
    let conn = crate::authored_records::test_db::archive();
    let sql = format!(
        "EXPLAIN QUERY PLAN SELECT n.id FROM authored.annotation_link l JOIN authored.annotation n ON n.id=l.annotation \
         WHERE l.ref='session:codex:s' AND l.role='about' AND n.kind='note' AND {}",
        crate::annotations::sql::current_annotation("n")
    );
    let plan: Vec<String> = conn
        .prepare(&sql)
        .unwrap()
        .query_map([], |row| row.get::<_, String>(3))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    assert!(
        plan.iter().all(|step| !step.starts_with("SCAN")),
        "{plan:?}"
    );
}

fn fact(header: &Header) -> AnnotationFact {
    mixed_fact(header, &[])
}

/// The namespace the n-th withdrawal target of a generated record names.
fn target_kind(alternate_targets: &[bool], n: usize) -> &'static str {
    if alternate_targets.get(n).copied().unwrap_or(false) {
        "alternate"
    } else {
        "annotation"
    }
}

/// An annotation for a generated record. Its n-th withdrawal target names an
/// alternate when `alternate_targets[n]` is set, otherwise an annotation.
fn mixed_fact(header: &Header, alternate_targets: &[bool]) -> AnnotationFact {
    let withdrawal = header.kind == authored_generator::WITHDRAWAL;
    let mut links = Vec::new();
    if withdrawal {
        for (n, target) in header.withdraws.iter().enumerate() {
            let kind = target_kind(alternate_targets, n);
            links.push(AnnotationLink {
                role: LinkRole::Withdraws,
                reference: r(&match target {
                    Target::Root(root) => format!("{kind}:{root}"),
                    Target::Revision(revision) => {
                        format!("{kind}:{}@{}", revision.root, revision.rev)
                    }
                }),
                seen_hash: None,
                quote: None,
                reading_version: None,
            });
        }
    } else {
        links.push(AnnotationLink {
            role: LinkRole::About,
            reference: r("session:codex:subject"),
            seen_hash: None,
            quote: None,
            reading_version: None,
        });
        for base in &header.revises {
            links.push(AnnotationLink {
                role: LinkRole::Revises,
                reference: r(&format!("annotation:{}@{}", base.root, base.rev)),
                seen_hash: None,
                quote: None,
                reading_version: None,
            });
        }
    }
    AnnotationFact {
        id: header.rev.clone(),
        root: header.root.clone(),
        kind: if withdrawal {
            AnnotationKind::Withdrawal
        } else {
            AnnotationKind::Note
        },
        key: None,
        value: (!withdrawal).then(|| format!("text {}", header.rev).into()),
        author: Author::Operator,
        via: Channel::Cli,
        machine: "synthetic".into(),
        created_at: header.at.and_then(Timestamp::from_unix_ms),
        valid_until: None,
        links,
    }
}

fn stored(conn: &Connection) -> Vec<(String, String, bool, bool)> {
    conn.prepare(
        "SELECT root,id,state='current',state='withdrawn' FROM authored.revision_standing WHERE kind='annotation' ORDER BY root,id",
    )
    .unwrap()
    .query_map([], |row| {
        Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
    })
    .unwrap()
    .collect::<rusqlite::Result<_>>()
    .unwrap()
}

fn expected(history: &mut History) -> Vec<(String, String, bool, bool)> {
    history
        .states()
        .unwrap()
        .into_iter()
        .flat_map(|state| {
            state.revisions.into_iter().map(|revision| {
                let Revision { root, rev } = revision.revision;
                (root, rev, revision.current, revision.withdrawn)
            })
        })
        .collect()
}

fn archive() -> Connection {
    crate::authored_records::test_db::archive()
}

fn qualified(kind: &str, revision: &Revision) -> Revision {
    Revision::new(
        format!("{kind}:{}", revision.root),
        format!("{kind}:{}", revision.rev),
    )
    .unwrap()
}

/// A generated record as one annotation, and, when it has at most one base
/// and withdraws nothing, also as an alternate with the same raw IDs. Each
/// comes with its header in kind-qualified names, the form the full
/// recomputation reads.
fn both_kinds(
    header: &Header,
    alternate_targets: &[bool],
) -> (AnnotationFact, Header, Option<(Alternate, Header)>) {
    let annotation = Header {
        root: format!("annotation:{}", header.root),
        rev: format!("annotation:{}", header.rev),
        revises: header
            .revises
            .iter()
            .map(|base| qualified("annotation", base))
            .collect(),
        withdraws: header
            .withdraws
            .iter()
            .enumerate()
            .map(|(n, target)| {
                let kind = target_kind(alternate_targets, n);
                match target {
                    Target::Root(root) => Target::Root(format!("{kind}:{root}")),
                    Target::Revision(revision) => Target::Revision(qualified(kind, revision)),
                }
            })
            .collect(),
        ..header.clone()
    };
    let alternate = (header.withdraws.is_empty() && header.revises.len() <= 1).then(|| {
        let base = header.revises.first();
        let record = Alternate {
            id: header.rev.clone(),
            root: header.root.clone(),
            base: base.map(|base| base.rev.clone()),
            source: "message:codex:source".into(),
            source_hash: BlobHash([1; 32]),
            kind: AlternateKind::Translation,
            from_lang: Some("en".into()),
            to_lang: Some("pl".into()),
            author: Author::Operator,
            via: "cli".into(),
            method: None,
            machine: "synthetic".into(),
            created_at: Timestamp::from_unix_ms(header.at.unwrap_or(0)).unwrap(),
            commit_number: 0,
        };
        let qualified_header = Header {
            root: format!("alternate:{}", header.root),
            rev: format!("alternate:{}", header.rev),
            kind: "translation".into(),
            revises: base
                .map(|base| qualified("alternate", base))
                .into_iter()
                .collect(),
            withdraws: Default::default(),
            ..header.clone()
        };
        (record, qualified_header)
    });
    (mixed_fact(header, alternate_targets), annotation, alternate)
}

/// Every stored standing of either kind, in kind-qualified names.
fn stored_qualified(conn: &Connection) -> Vec<(String, String, bool, bool)> {
    conn.prepare(
        "SELECT kind||':'||root,kind||':'||id,state='current',state='withdrawn'
         FROM authored.revision_standing ORDER BY 1,2",
    )
    .unwrap()
    .query_map([], |row| {
        Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
    })
    .unwrap()
    .collect::<rusqlite::Result<_>>()
    .unwrap()
}

#[test]
fn concurrent_revisions_are_both_current_in_either_write_order() {
    for order in [["left", "right"], ["right", "left"]] {
        let mut world = World::new();
        let root = world.note("root");
        for id in order {
            world
                .archive
                .writer
                .archive()
                .user(request(
                    id.into(),
                    UserWrite::ReviseAnnotations {
                        bases: vec![RevisionReference::exact(root.clone(), root.clone())],
                        patch: AnnotationPatch {
                            value: Change::Set(id.into()),
                            ..Default::default()
                        },
                        patches: Vec::new(),
                        additions: Vec::new(),
                    },
                    Authorship {
                        author: Author::Operator,
                        via: Channel::Markup,
                    },
                ))
                .unwrap();
        }
        // Neither head has a live descendant; clocks and arrival order choose neither.
        assert_eq!(world.heads(&root), vec!["left", "right"]);
    }
}

#[test]
fn withdrawing_a_root_leaves_no_current_revision() {
    let mut world = World::new();
    let root = world.note("root");
    let revision = world.revise(&root, &root, "revision").unwrap().id;
    assert_eq!(world.heads(&root), vec![revision]);
    world.withdraw(&format!("annotation:{root}"));
    // A root withdrawal names all of its revisions.
    assert_eq!(world.heads(&root), Vec::<String>::new());
}

#[test]
fn a_revision_of_a_withdrawn_revision_is_current() {
    let mut world = World::new();
    let root = world.note("root");
    let middle = world.revise(&root, &root, "middle").unwrap().id;
    world.withdraw(&format!("annotation:{root}@{middle}"));
    let newest = world
        .write_via(
            Channel::Markup,
            UserWrite::ReviseAnnotations {
                bases: vec![RevisionReference::exact(root.clone(), middle)],
                patch: AnnotationPatch {
                    value: Change::Set("newest".into()),
                    ..Default::default()
                },
                patches: Vec::new(),
                additions: Vec::new(),
            },
        )
        .unwrap()
        .id;
    // Withdrawn revisions are transparent to the transitive descendant rule.
    assert_eq!(world.heads(&root), vec![newest]);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn the_stored_index_equals_the_rule_after_every_write(
        generated in authored_generator::history(24),
        batch_size in 1usize..=6,
    ) {
        let conn = archive();
        let mut prefix = History::new();
        for (counter, headers) in generated.records().chunks(batch_size).enumerate() {
            let facts: Vec<_> = headers.iter().map(fact).collect();
            let tx = conn.unchecked_transaction().unwrap();
            crate::annotations::apply(&tx, &facts, counter as i64 + 1).unwrap();
            tx.commit().unwrap();
            for header in headers {
                prefix.push(header.clone(), Vec::new());
            }
            prop_assert_eq!(stored(&conn), expected(&mut prefix));
        }
    }

    #[test]
    fn stored_heads_ignore_arrival_order_and_clocks(
        generated in authored_generator::history(24),
        batch_size in 1usize..=6,
        order in proptest::collection::vec(any::<u32>(), 24),
        clocks in proptest::collection::vec(0i64..4_000_000_000_000, 24),
    ) {
        let mut full = generated.clone();
        let mut records: Vec<(u32, Header)> = generated
            .records()
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, mut header)| {
                header.at = Some(clocks[index % clocks.len()]);
                (order[index % order.len()], header)
            })
            .collect();
        records.sort_by_key(|(key, header)| (*key, header.rev.clone()));
        let conn = archive();
        for (counter, headers) in records.chunks(batch_size).enumerate() {
            let facts: Vec<_> = headers.iter().map(|(_, header)| fact(header)).collect();
            let tx = conn.unchecked_transaction().unwrap();
            crate::annotations::apply(&tx, &facts, counter as i64 + 1).unwrap();
            tx.commit().unwrap();
        }
        prop_assert_eq!(stored(&conn), expected(&mut full));
    }
    /// Annotations and alternates share raw IDs; annotation withdrawals name
    /// either kind. Restored in any order, a child before its parent, the
    /// incrementally maintained standing equals a full recomputation of what
    /// has been restored so far after every batch.
    #[test]
    fn incremental_standing_of_both_kinds_equals_a_full_recomputation(
        generated in authored_generator::history(24),
        batch_size in 1usize..=6,
        order in proptest::collection::vec(any::<u32>(), 24),
        alternate_targets in proptest::collection::vec(proptest::collection::vec(any::<bool>(), 4), 24),
    ) {
        let mut records: Vec<(u32, Header)> = generated
            .records()
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, header)| (order[index % order.len()], header))
            .collect();
        records.sort_by_key(|(key, header)| (*key, header.rev.clone()));
        let conn = archive();
        let mut prefix = History::new();
        for (counter, batch) in records.chunks(batch_size).enumerate() {
            let mut facts = Vec::new();
            let mut alternates = AlternateEffect::default();
            for (_, header) in batch {
                let index: usize = header.rev[1..].parse().unwrap();
                let (fact, annotation, alternate) =
                    both_kinds(header, &alternate_targets[index % alternate_targets.len()]);
                facts.push(fact);
                prefix.push(annotation, Vec::new());
                if let Some((alternate, header)) = alternate {
                    alternates.alternates.push(alternate);
                    prefix.push(header, Vec::new());
                }
            }
            let tx = conn.unchecked_transaction().unwrap();
            crate::annotations::apply_revisions(&tx, &facts, &alternates, counter as i64 + 1)
                .unwrap();
            tx.commit().unwrap();
            prop_assert_eq!(stored_qualified(&conn), expected(&mut prefix));
        }
    }
}

#[test]
fn verb_title_beats_marker() {
    let mut world = World::new();
    let title = |text: &str| UserWrite::Assert {
        annotations: vec![statement(AnnotationKind::Title, None, text.into())],
    };
    let first = world.write(title("Chosen title")).unwrap();
    let later = world
        .write_via(Channel::Markup, title("Generated title"))
        .unwrap();
    assert!(later.repeat);
    assert_eq!(world.heads(&first.id), vec![first.id]);
}

#[test]
fn latest_marker_wins_among_markers() {
    let mut world = World::new();
    let title = |text: &str| UserWrite::Assert {
        annotations: vec![statement(AnnotationKind::Title, None, text.into())],
    };
    let first = world.write_via(Channel::Markup, title("Earlier")).unwrap();
    let later = world.write_via(Channel::Markup, title("Later")).unwrap();
    assert_eq!(world.heads(&first.id), vec![later.id]);
}
