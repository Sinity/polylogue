use super::*;
use crate::archive::{cache, open_write};
use crate::fixture::writer::{WriterArchive, event, link, message_in};
use polylogue_model::{
    Block, LinkKind, Message, Output, ReferenceReason, Role, Session, SessionKind,
};
use rusqlite::params;

mod growth;

fn session(id: &str) -> Session {
    Session::new(SessionId::parse(id).unwrap(), SessionKind::Main)
}
/// The user's message number `n` of the session `id`.
fn said(id: &str, n: u32) -> Message {
    message_in(
        id,
        &format!("{id}-m{n}"),
        Role::User,
        1_000 + i64::from(n),
        vec![Block::Text {
            text: format!("step {n}"),
        }],
    )
}
fn kind(name: &str) -> LinkKind {
    match name {
        "spawn" => LinkKind::Spawn,
        "fork" => LinkKind::Fork,
        "continuation" => LinkKind::Continuation,
        "resume" => LinkKind::Resume,
        "reference" => LinkKind::Reference,
        other => panic!("no link kind {other}"),
    }
}
fn reason(name: &str) -> ReferenceReason {
    match name {
        "mention" => ReferenceReason::Mention,
        "briefing" => ReferenceReason::Briefing,
        other => panic!("no reference reason {other}"),
    }
}
/// The input a session's own writes go to.
fn input(id: &str) -> String {
    format!("input-{}", SessionId::parse(id).unwrap().native().as_str())
}
fn read(f: &WriterArchive, id: &str) -> SessionLineage {
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let session = SessionId::parse(id).unwrap();
    let lineage = reader.lineage_root(&session).unwrap().unwrap();
    assert_eq!(
        &reader.logical_root(&session).unwrap(),
        lineage.root.as_ref().unwrap_or(&session)
    );
    lineage
}
fn rooted(root: &str, depth: u64) -> SessionLineage {
    SessionLineage {
        root: Some(SessionId::parse(root).unwrap()),
        depth: Some(depth),
        root_pending: false,
        issue: None,
    }
}
fn db(f: &WriterArchive) -> Connection {
    open_write(&f.archive.index_db(), cache::SETUP).unwrap()
}

#[test]
fn newest_continuation_excludes_forks_and_spawned_sessions() {
    let mut fixture = WriterArchive::new();
    fixture.write_session(session("test:source"), vec![said("test:source", 0)]);
    for (link_kind, parent, child, time) in [
        (LinkKind::Continuation, "test:source", "test:old", 1),
        (LinkKind::Resume, "test:old", "test:latest", 4),
        (LinkKind::Resume, "test:source", "test:older", 2),
        (LinkKind::Fork, "test:source", "test:fork", 8),
        (LinkKind::Spawn, "test:source", "test:worker", 9),
        (LinkKind::Continuation, "test:fork", "test:fork-resumed", 10),
    ] {
        fixture.links = vec![link(link_kind, parent, child)];
        fixture.write_session(session(child), vec![said(child, time)]);
    }
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        reader
            .latest_continuation(&SessionId::parse("test:source").unwrap())
            .unwrap(),
        Some(SessionId::parse("test:latest").unwrap())
    );
    assert_eq!(
        reader
            .latest_continuation(&SessionId::parse("test:latest").unwrap())
            .unwrap(),
        None
    );
}

#[test]
fn arrival_order_permutation_oracle() {
    for order in [[0, 1, 2, 3], [3, 2, 1, 0], [1, 3, 0, 2], [2, 0, 3, 1]] {
        let mut f = WriterArchive::new();
        for id in [
            "test:root",
            "test:spawn",
            "test:fork",
            "test:continuation",
            "test:resume",
            "test:reference",
        ] {
            f.write_session(session(id), vec![said(id, 0)]);
        }
        // A copy of the root's message: a copied prefix with no relation.
        f.write_session(
            session("test:copy"),
            vec![said("test:root", 0), said("test:copy", 0)],
        );
        let edges = [
            ("test:root", "test:spawn", "spawn"),
            ("test:spawn", "test:fork", "fork"),
            ("test:fork", "test:continuation", "continuation"),
            ("test:continuation", "test:resume", "resume"),
        ];
        // Each link arrives with a later step of its child's input.
        for i in order {
            let (p, c, k) = edges[i];
            f.links = vec![link(kind(k), p, c)];
            f.write_session(session(c), vec![said(c, i as u32 + 1)]);
        }
        let mut mention = link(LinkKind::Reference, "test:root", "test:reference");
        mention.reason = Some(ReferenceReason::Mention);
        f.links = vec![mention];
        f.write_session(session("test:reference"), vec![said("test:reference", 1)]);
        for (id, depth) in [
            ("root", 0),
            ("spawn", 1),
            ("fork", 2),
            ("continuation", 3),
            ("resume", 4),
        ] {
            assert_eq!(read(&f, &format!("test:{id}")), rooted("test:root", depth));
        }
        for id in ["test:reference", "test:copy"] {
            assert_eq!(read(&f, id), rooted(id, 0));
        }
        f.writer.summarize().unwrap();
        assert_eq!(read(&f, "test:resume"), rooted("test:root", 4));
    }
}

#[test]
fn missing_parent_arrival_stub_resolution_and_retraction_invalidate_descendants() {
    let mut f = WriterArchive::new();
    f.links = vec![link(LinkKind::Fork, "test:parent", "test:child")];
    f.write_session(session("test:child"), vec![said("test:child", 0)]);
    f.links = vec![link(LinkKind::Resume, "test:child", "test:leaf")];
    f.write_session(session("test:leaf"), vec![said("test:leaf", 0)]);
    let missing_count = |archive: &WriterArchive| {
        archive
            .reads()
            .unwrap()
            .reader()
            .unwrap()
            .status()
            .unwrap()
            .sessions_missing_ancestors
    };
    let missing = SessionLineage {
        root: None,
        depth: None,
        root_pending: true,
        issue: Some(LineageIssue::MissingParent {
            child: SessionId::parse("test:child").unwrap(),
            parent: SessionId::parse("test:parent").unwrap(),
        }),
    };
    assert_eq!(read(&f, "test:leaf"), missing);
    assert_eq!(missing_count(&f), 2);
    f.write_from_underived(
        &input("test:parent"),
        session("test:parent"),
        vec![said("test:parent", 0)],
    );
    // Current reads resolve before the background derive step catches up.
    assert_eq!(read(&f, "test:leaf"), rooted("test:parent", 2));
    assert_eq!(missing_count(&f), 0);
    f.writer.summarize().unwrap();
    // The parent's input parsed again states only an event of it: the
    // parent turns to a stub, which ends the walk at the child, exactly as
    // a missing one does.
    f.reparse_output(
        &input("test:parent"),
        Output {
            events: vec![event("test:parent", "synthetic", 1_000, None)]
                .into_iter()
                .map(Into::into)
                .collect(),
            ..Output::default()
        },
        false,
    );
    assert_eq!(read(&f, "test:leaf"), missing);
    assert_eq!(missing_count(&f), 2);
    f.reparse_session_underived(
        &input("test:parent"),
        session("test:parent"),
        vec![said("test:parent", 0)],
    );
    assert_eq!(read(&f, "test:leaf"), rooted("test:parent", 2));
    assert_eq!(missing_count(&f), 0);
    // The child's input parsed again no longer states the fork.
    f.reparse_session_underived(
        &input("test:child"),
        session("test:child"),
        vec![said("test:child", 0)],
    );
    assert_eq!(read(&f, "test:leaf"), rooted("test:child", 1));
    f.writer.summarize().unwrap();
    assert_eq!(read(&f, "test:leaf"), rooted("test:child", 1));
}

#[test]
fn depth_cycle_reported() {
    let mut f = WriterArchive::new();
    f.links = vec![link(LinkKind::Resume, "test:b", "test:a")];
    f.write_session(session("test:a"), vec![said("test:a", 0)]);
    f.links = vec![link(LinkKind::Spawn, "test:a", "test:b")];
    f.write_session(session("test:b"), vec![said("test:b", 0)]);
    f.links = vec![link(LinkKind::Fork, "test:b", "test:tail")];
    f.write_from_underived(
        &input("test:tail"),
        session("test:tail"),
        vec![said("test:tail", 0)],
    );
    let value = read(&f, "test:tail");
    assert_eq!(value.root, None);
    assert_eq!(value.depth, None);
    assert!(!value.root_pending);
    // The walk climbs tail, b, a and stops where it meets b again.
    assert_eq!(
        value.issue,
        Some(LineageIssue::Cycle {
            session: SessionId::parse("test:b").unwrap()
        })
    );
    f.writer.summarize().unwrap();
    assert_eq!(read(&f, "test:tail"), value);
}

#[test]
fn conflicting_parents_choose_neither_and_keep_one_structural_parent() {
    let mut f = WriterArchive::new();
    for id in ["test:a", "test:b"] {
        f.write_session(session(id), vec![said(id, 0)]);
    }
    // One fork stated with two branch points: two relations to one parent.
    let fork_at = |point: &str| {
        let mut fork = link(LinkKind::Fork, "test:a", "test:child");
        fork.branch_point = Some(polylogue_model::MessageId::parse(point).unwrap());
        fork
    };
    f.links = vec![fork_at("test:one"), fork_at("test:two")];
    f.write_session(session("test:child"), vec![said("test:child", 0)]);
    f.links = vec![link(LinkKind::Resume, "test:child", "test:leaf")];
    f.write_session(session("test:leaf"), vec![said("test:leaf", 0)]);
    assert_eq!(read(&f, "test:leaf"), rooted("test:a", 2));
    assert_eq!(
        db(&f)
            .query_row(
                "SELECT count(*) FROM session_link WHERE child_id='test:child'",
                [],
                |r| r.get::<_, i64>(0)
            )
            .unwrap(),
        2
    );
    // A second parent arrives with a later step of b's input.
    f.links = vec![link(LinkKind::Spawn, "test:b", "test:child")];
    f.write_session(session("test:b"), vec![said("test:b", 1)]);
    let value = read(&f, "test:leaf");
    assert_eq!(value.root, None);
    assert_eq!(value.depth, None);
    assert_eq!(
        value.issue,
        Some(LineageIssue::ConflictingParents {
            child: SessionId::parse("test:child").unwrap(),
            parents: vec![
                SessionId::parse("test:a").unwrap(),
                SessionId::parse("test:b").unwrap()
            ]
        })
    );
    // b's input parsed again no longer states it.
    f.reparse_session(
        &input("test:b"),
        session("test:b"),
        vec![said("test:b", 0), said("test:b", 1)],
    );
    assert_eq!(read(&f, "test:leaf"), rooted("test:a", 2));
}

#[test]
fn lineage_has_no_silent_depth_limit_and_unrelated_components_are_not_dirtied() {
    let mut f = WriterArchive::new();
    f.write_session(session("test:unrelated"), vec![said("test:unrelated", 0)]);
    let unrelated = f.session_pk("test:unrelated");
    // One input states 1006 sessions, each continuing the one before it
    // from `first` on.
    let chain = |first: usize| Output {
        sessions: (0..=1005).map(|n| session(&format!("test:{n}"))).collect(),
        links: (first..=1005)
            .map(|n| {
                link(
                    LinkKind::Continuation,
                    &format!("test:{}", n - 1),
                    &format!("test:{n}"),
                )
            })
            .collect(),
        ..Output::default()
    };
    f.write_output("input-chain", "claude-code", "/p/chain", chain(1), 1);
    assert_eq!(read(&f, "test:1005"), rooted("test:0", 1005));
    // The chain parsed again without its first link.
    f.reparse_output("input-chain", chain(2), false);
    assert_eq!(
        db(&f)
            .query_row(
                "SELECT count(*) FROM summary_pending WHERE session_pk=?1",
                params![unrelated],
                |r| r.get::<_, i64>(0)
            )
            .unwrap(),
        0
    );
    assert_eq!(read(&f, "test:1005"), rooted("test:1", 1004));
}

#[test]
fn family_entries_keep_known_parents_and_cycles_without_a_root() {
    let mut f = WriterArchive::new();
    for id in [
        "test:root",
        "test:cycle",
        "test:other",
        "test:fork",
        "test:tail",
    ] {
        f.write_session(session(id), vec![said(id, 0)]);
    }
    f.links = [
        ("test:root", "test:fork", "fork"),
        ("test:cycle", "test:fork", "spawn"),
        ("test:cycle", "test:other", "continuation"),
        ("test:other", "test:cycle", "resume"),
        ("test:fork", "test:tail", "resume"),
    ]
    .into_iter()
    .map(|(parent, child, k)| link(kind(k), parent, child))
    .collect();
    let mut mention = link(LinkKind::Reference, "test:reference", "test:tail");
    mention.reason = Some(ReferenceReason::Mention);
    f.links.push(mention);
    f.write_session(session("test:reference"), vec![said("test:reference", 0)]);
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let tail = SessionId::parse("test:tail").unwrap();
    assert_eq!(reader.lineage_root(&tail).unwrap().unwrap().root, None);
    assert_eq!(
        reader
            .lineage_starting_sessions(&tail)
            .unwrap()
            .into_iter()
            .map(|id| id.to_string())
            .collect::<std::collections::BTreeSet<_>>(),
        ["test:root".to_owned(), "test:cycle".to_owned()]
            .into_iter()
            .collect()
    );
    assert_eq!(
        reader
            .lineage_starting_sessions(&SessionId::parse("test:root").unwrap())
            .unwrap(),
        vec![SessionId::parse("test:root").unwrap()]
    );
}

/// The statements of one relation resolve to its relations
/// (docs/sessions.md, session links): statements whose coordinates agree
/// are one link, a coordinate recorded with several values gives a link for
/// each, and a partial statement another completes is not a link. The
/// reader reads them back as rows, with their inherited prefixes.
#[test]
fn link_statements_resolve_to_relations() {
    let mut f = WriterArchive::new();
    for id in ["test:p", "test:q", "test:a", "test:b", "test:c", "test:d"] {
        f.write_session(session(id), vec![said(id, 0)]);
    }
    type Coordinates = (Option<&'static str>, Option<&'static str>);
    // A parent, a child, a kind and reason; the statements of that relation
    // with whether each copies the prefix; the relations they give.
    type Case<'a> = (
        &'a str,
        &'a str,
        &'a str,
        Option<&'a str>,
        &'a [(Option<&'a str>, Option<&'a str>, bool)],
        &'a [Coordinates],
    );
    let cases: &[Case<'_>] = &[
        (
            "test:p",
            "test:a",
            "spawn",
            None,
            &[(None, None, false)],
            &[(None, None)],
        ),
        (
            "test:p",
            "test:a",
            "fork",
            None,
            &[
                (Some("test:m1"), None, false),
                (None, Some("c1"), true),
                (None, None, false),
            ],
            &[(Some("test:m1"), Some("c1"))],
        ),
        (
            "test:p",
            "test:b",
            "fork",
            None,
            &[
                (Some("test:m1"), None, false),
                (Some("test:m2"), None, false),
                (None, Some("c1"), false),
            ],
            &[(Some("test:m1"), Some("c1")), (Some("test:m2"), Some("c1"))],
        ),
        (
            "test:p",
            "test:c",
            "spawn",
            None,
            &[
                (None, Some("c2"), false),
                (None, Some("c1"), false),
                (Some("test:m1"), None, false),
            ],
            &[(Some("test:m1"), Some("c1")), (Some("test:m1"), Some("c2"))],
        ),
        (
            "test:p",
            "test:d",
            "spawn",
            None,
            &[
                (Some("test:m1"), Some("c1"), false),
                (Some("test:m2"), Some("c2"), false),
                (Some("test:m1"), None, false),
                (None, Some("c2"), false),
                (None, None, false),
                (Some("test:m3"), None, false),
                (None, Some("c3"), false),
            ],
            &[
                (None, Some("c3")),
                (Some("test:m1"), Some("c1")),
                (Some("test:m2"), Some("c2")),
                (Some("test:m3"), None),
            ],
        ),
        (
            "test:p",
            "test:d",
            "reference",
            Some("mention"),
            &[(None, None, false)],
            &[(None, None)],
        ),
        (
            "test:p",
            "test:d",
            "reference",
            Some("briefing"),
            &[(None, Some("c9"), false)],
            &[(None, Some("c9"))],
        ),
        (
            "test:q",
            "test:d",
            "resume",
            None,
            &[(None, None, false)],
            &[(None, None)],
        ),
        (
            "test:q",
            "test:b",
            "continuation",
            None,
            &[(None, None, false)],
            &[(None, None)],
        ),
    ];
    let mut expected_links: Vec<SessionLink> = Vec::new();
    // Statement number n of every relation is stated by input `links-n`;
    // the writer resolves each relation from its statements.
    let mut stated_by: Vec<Vec<polylogue_model::Link>> = vec![vec![]; 7];
    for (parent, child, kind_name, reason_name, statements, expected) in cases {
        let stated: Vec<LinkStatement> = statements
            .iter()
            .enumerate()
            .map(|(n, (point, call, copies))| LinkStatement {
                branch_point: point.map(str::to_owned),
                spawning_call: call.map(str::to_owned),
                copies_prefix: *copies,
                evidence: format!("field.{n}"),
                source_chain: n as i64,
                input_pk: 1,
            })
            .collect();
        let resolved = relations(&stated);
        let owned = |(point, call): (Option<&str>, Option<&str>)| {
            (point.map(str::to_owned), call.map(str::to_owned))
        };
        let coordinates: Vec<_> = resolved
            .iter()
            .map(|r| (r.branch_point.clone(), r.spawning_call.clone()))
            .collect();
        let expected: Vec<_> = expected.iter().map(|c| owned(*c)).collect();
        assert_eq!(
            coordinates, expected,
            "{parent} {child} {kind_name} {reason_name:?}"
        );
        let copies = statements.iter().any(|(_, _, copies)| *copies);
        for (n, (point, call, copies)) in statements.iter().enumerate() {
            let mut statement = link(kind(kind_name), parent, child);
            statement.reason = reason_name.map(reason);
            statement.branch_point =
                point.map(|point| polylogue_model::MessageId::parse(point).unwrap());
            statement.call_id = call.map(str::to_owned);
            statement.copies_prefix = *copies;
            statement.evidence = format!("field.{n}");
            stated_by[n].push(statement);
        }
        for relation in &resolved {
            assert_eq!(relation.evidence, "field.0");
            assert_eq!(relation.copies_prefix, copies);
            expected_links.push(SessionLink {
                parent: (*parent).into(),
                child: (*child).into(),
                kind: (*kind_name).into(),
                reason: reason_name.map(str::to_owned),
                copies_prefix: copies || (*parent, *child) == ("test:q", "test:b"),
                branch_point: relation.branch_point.clone(),
                spawning_call: relation.spawning_call.clone(),
            });
        }
    }
    for (n, links) in stated_by.into_iter().enumerate() {
        f.write_output(
            &format!("links-{n}"),
            "claude-code",
            &format!("/p/links-{n}"),
            Output {
                links,
                ..Output::default()
            },
            1,
        );
    }
    // b's input repeats q's message, and a's repeats c's: copied prefixes,
    // the second of which no link records.
    f.write_session(session("test:b"), vec![said("test:q", 0)]);
    f.write_session(session("test:a"), vec![said("test:c", 0)]);
    let conn = db(&f);
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let sorted = |mut links: Vec<SessionLink>| {
        links.sort_by(|a, b| {
            (
                &a.parent,
                &a.child,
                &a.kind,
                &a.reason,
                &a.branch_point,
                &a.spawning_call,
            )
                .cmp(&(
                    &b.parent,
                    &b.child,
                    &b.kind,
                    &b.reason,
                    &b.branch_point,
                    &b.spawning_call,
                ))
        });
        links
    };
    let some = |text: &str| Some(text.to_owned());
    // A parent, its branch point and whether the prefix is copied.
    type Prefix = (String, Option<String>, bool);
    let expected_prefixes: &[(&str, Vec<Prefix>)] = &[
        ("test:p", vec![]),
        ("test:q", vec![]),
        (
            "test:a",
            vec![
                ("test:c".into(), None, true),
                ("test:p".into(), some("test:m1"), true),
            ],
        ),
        (
            "test:b",
            vec![
                ("test:p".into(), some("test:m1"), false),
                ("test:p".into(), some("test:m2"), false),
                ("test:q".into(), None, true),
            ],
        ),
        ("test:c", vec![]),
        ("test:d", vec![("test:q".into(), None, false)]),
    ];
    for (id, prefixes) in expected_prefixes {
        let session = SessionId::parse(id).unwrap();
        let of = |keep: &dyn Fn(&SessionLink) -> bool| {
            sorted(expected_links.iter().filter(|l| keep(l)).cloned().collect())
        };
        assert_eq!(
            sorted(reader.child_links(&session).unwrap()),
            of(&|l| l.parent == *id),
            "children of {id}"
        );
        assert_eq!(
            sorted(reader.parent_links(&session).unwrap()),
            of(&|l| l.child == *id),
            "parents of {id}"
        );
        assert_eq!(
            &inherited_prefixes(&conn, id).unwrap(),
            prefixes,
            "prefixes of {id}"
        );
        let mut viewed: Vec<(String, Option<String>, bool)> = conn
            .prepare("SELECT parent_id, branch_point, copies_prefix FROM session_prefix WHERE child_id = ?1")
            .unwrap()
            .query_map([id], |row| <(_, _, _)>::try_from(row))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        viewed.sort();
        assert_eq!(&viewed, prefixes, "prefix view of {id}");
    }
    assert_eq!(expected_links.len(), 14);
}

#[test]
fn spawn_windows_follow_call_replacement_and_link_deletion() {
    use crate::fixture::writer::{WriterArchive, bash, link, sid};
    let mut w = WriterArchive::new();
    let mut spawn = link(
        polylogue_model::LinkKind::Spawn,
        "claude-code:root",
        "claude-code:child",
    );
    spawn.call_id = Some("t1".into());
    w.links.push(spawn);
    w.write("root", bash("root", 1, 100, "true", true, "done"));
    let pool = w.reads().unwrap();
    let parent = sid("root");
    let links = |range| {
        pool.reader()
            .unwrap()
            .reading_links(&parent, range, true)
            .unwrap()
    };
    let initial = links(0..100);
    assert_eq!(initial.len(), 1);
    let at = usize::try_from(initial[0].position.unwrap()).unwrap();
    assert!(links(0..at).is_empty());
    assert_eq!(links(at..at + 1), initial);
    assert!(
        pool.reader()
            .unwrap()
            .reading_links(&parent, 0..100, false)
            .unwrap()
            .is_empty()
    );
    let conn = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    conn.execute_batch(
        "CREATE TEMP TABLE saved AS SELECT * FROM transcript_line;
        DELETE FROM transcript_line;",
    )
    .unwrap();
    let missing = links(0..at);
    assert_eq!(missing.len(), 1);
    assert_eq!(missing[0].position, None);
    conn.execute_batch("INSERT INTO transcript_line SELECT * FROM saved")
        .unwrap();
    assert_eq!(links(at..at + 1), initial);
    conn.execute_batch("DELETE FROM session_link").unwrap();
    assert!(links(0..100).is_empty());
}
