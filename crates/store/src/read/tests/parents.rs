use super::*;
use crate::fixture::writer::{WriterArchive, link, message};
use polylogue_model::{Block, Link, LinkKind, Message, Role};
use std::ops::ControlFlow;

/// The user messages `texts` of the session `name`, IDs `claude-code:{name}-{i}`.
fn messages(name: &str, texts: &[&str]) -> Vec<Message> {
    texts
        .iter()
        .enumerate()
        .map(|(i, text)| {
            message(
                &i.to_string(),
                name,
                Role::User,
                0,
                vec![Block::Text {
                    text: (*text).into(),
                }],
            )
        })
        .collect()
}

/// A `kind` link from `parent` to `child` (names) at `branch_point`.
fn linked(kind: LinkKind, parent: &str, child: &str, branch_point: Option<&str>) -> Link {
    let mut l = link(
        kind,
        &format!("claude-code:{parent}"),
        &format!("claude-code:{child}"),
    );
    l.branch_point = branch_point.map(|point| MessageId::parse(point).unwrap());
    l
}

/// Writes the session `name` with `texts`, stating the source's `links`.
fn session(f: &mut WriterArchive, name: &str, texts: &[&str], links: Vec<Link>) {
    f.links.extend(links);
    f.write(name, messages(name, texts));
}

fn fork(parent: &str, child: &str, branch_point: Option<&str>) -> Link {
    linked(LinkKind::Fork, parent, child, branch_point)
}

fn recorded_messages(
    writer: &mut crate::fixture::writer::WriterArchive,
    session: &str,
    bodies: &[&str],
    copied: &[polylogue_model::Message],
) -> Vec<polylogue_model::Message> {
    let messages: Vec<_> = bodies
        .iter()
        .enumerate()
        .map(|(ordinal, body)| {
            crate::fixture::writer::message(
                &ordinal.to_string(),
                session,
                polylogue_model::Role::User,
                0,
                vec![polylogue_model::Block::Text {
                    text: (*body).into(),
                }],
            )
        })
        .collect();
    writer.write(session, copied.iter().chain(&messages).cloned().collect());
    messages
}

fn recorded_link(
    kind: polylogue_model::LinkKind,
    parent: &str,
    child: &str,
) -> polylogue_model::Link {
    polylogue_model::Link {
        kind,
        copies_prefix: kind == polylogue_model::LinkKind::Resume,
        reason: None,
        parent: crate::fixture::writer::sid(parent),
        child: crate::fixture::writer::sid(child),
        branch_point: None,
        call_id: None,
        evidence: "recorded source relation".into(),
    }
}

fn copied_source(
    writer: &mut crate::fixture::writer::WriterArchive,
    child: &str,
    parents: &[&str],
    messages: Vec<polylogue_model::Message>,
) {
    writer.links.extend(
        parents
            .iter()
            .map(|parent| recorded_link(polylogue_model::LinkKind::Resume, parent, child)),
    );
    writer.write_from(
        &format!("copied-{child}"),
        polylogue_model::Session::new(
            crate::fixture::writer::sid(child),
            polylogue_model::SessionKind::Main,
        ),
        messages,
    );
}

fn texts(selected: &MessageSelection<'_, '_>) -> Vec<String> {
    let mut out = Vec::new();
    selected
        .visit(Default::default(), |m| {
            out.push(m.text());
            ControlFlow::Continue(())
        })
        .unwrap();
    out
}

#[test]
fn a_1030_session_chain_has_no_depth_or_call_stack_cutoff() {
    let mut f = WriterArchive::new();
    f.write_many_linked(
        (0..1030)
            .map(|i| {
                let name = format!("s{i}");
                let links = if i > 0 {
                    vec![fork(
                        &format!("s{}", i - 1),
                        &name,
                        Some(&format!("claude-code:s{}-0", i - 1)),
                    )]
                } else {
                    vec![]
                };
                let mut rows = messages(&name, &[&format!("message {i}")]);
                if i == 0 {
                    // Only the far end of the chain carries a price.
                    rows[0].role = Role::Assistant;
                    rows[0].prompt_kind = None;
                    rows[0].model = Some("claude-3-haiku-20240307".into());
                    rows[0].usage.input = Some(4);
                    rows[0].usage.output = Some(0);
                }
                (
                    polylogue_model::Session::new(
                        crate::fixture::writer::sid(&name),
                        polylogue_model::SessionKind::Main,
                    ),
                    rows,
                    links,
                )
            })
            .collect(),
    );
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let id = SessionId::parse("claude-code:s1029").unwrap();
    let selected = r.select_messages(&id, true).unwrap();
    assert!(selected.parents().complete());
    assert_eq!(
        texts(&selected),
        (0..1030)
            .map(|i| format!("message {i}"))
            .collect::<Vec<_>>()
    );
    assert_eq!(r.message_keys_with_parents(&id).unwrap().len(), 1030);
    let sql = format!(
        "SELECT {} AS cost FROM session s WHERE s.id='claude-code:s1029'",
        crate::session_sql::cost_with_parents("s")
    );
    assert_eq!(r.query(&sql, &[]).unwrap()[0]["cost"], 1_000);
}

#[test]
fn branch_point_in_inherited_prefix_excludes_its_tail() {
    let mut f = WriterArchive::new();
    session(
        &mut f,
        "a",
        &["grandparent first", "grandparent later"],
        vec![],
    );
    session(
        &mut f,
        "b",
        &["parent tail"],
        vec![fork("a", "b", Some("claude-code:a-1"))],
    );
    session(
        &mut f,
        "c",
        &["child tail"],
        vec![fork("b", "c", Some("claude-code:a-0"))],
    );
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let selected = r
        .select_messages(&SessionId::parse("claude-code:c").unwrap(), true)
        .unwrap();
    assert!(selected.parents().complete());
    assert_eq!(texts(&selected), ["grandparent first", "child tail"]);
}

#[test]
fn unknown_branch_points_never_substitute_the_full_parent() {
    for branch_point in [None, Some("claude-code:absent")] {
        let mut f = WriterArchive::new();
        session(&mut f, "a", &["unproven parent content"], vec![]);
        session(
            &mut f,
            "b",
            &["available child"],
            vec![fork("a", "b", branch_point)],
        );
        let pool = f.reads().unwrap();
        let r = pool.reader().unwrap();
        let id = SessionId::parse("claude-code:b").unwrap();
        let selected = r.select_messages(&id, true).unwrap();
        assert!(!selected.parents().complete());
        assert!(
            matches!(&selected.parents().issues[..], [ParentIssue::MissingBranchPoint { branch_point: got, .. }] if got.as_deref() == branch_point)
        );
        assert_eq!(texts(&selected), ["available child"]);
        assert!(matches!(
            r.messages(&id, true),
            Err(StoreError::IncompleteParents(_))
        ));
        assert!(matches!(
            r.message_keys_with_parents(&id),
            Err(StoreError::IncompleteParents(_))
        ));
        assert_eq!(r.messages(&id, false).unwrap()[0].text(), "available child");
    }
}

#[test]
fn missing_parents_and_session_cycles_report_their_boundary() {
    let mut f = WriterArchive::new();
    session(
        &mut f,
        "a",
        &["a"],
        vec![fork("b", "a", Some("claude-code:b-0"))],
    );
    session(
        &mut f,
        "b",
        &["b"],
        vec![fork("a", "b", Some("claude-code:a-0"))],
    );
    session(
        &mut f,
        "orphan",
        &["orphan"],
        vec![fork("missing", "orphan", Some("claude-code:missing-0"))],
    );
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let cycle = r
        .select_messages(&SessionId::parse("claude-code:a").unwrap(), true)
        .unwrap();
    assert_eq!(texts(&cycle), ["b", "a"]);
    assert!(
        matches!(&cycle.parents().issues[..], [ParentIssue::Cycle { session }] if session.to_string() == "claude-code:a")
    );
    let orphan = r
        .select_messages(&SessionId::parse("claude-code:orphan").unwrap(), true)
        .unwrap();
    assert_eq!(texts(&orphan), ["orphan"]);
    assert!(matches!(
        &orphan.parents().issues[..],
        [ParentIssue::MissingParent { .. }]
    ));
}

#[test]
fn a_copied_prefix_from_an_unstored_session_is_no_parent_issue() {
    let mut f = WriterArchive::new();
    let mut copying = fork("missing", "copy", None);
    copying.copies_prefix = true;
    session(&mut f, "copy", &["copy"], vec![copying]);
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let copy = r
        .select_messages(&SessionId::parse("claude-code:copy").unwrap(), true)
        .unwrap();
    assert_eq!(texts(&copy), ["copy"]);
    assert!(copy.parents().issues.is_empty());
}

#[test]
fn a_shared_ancestor_is_deduplicated_without_becoming_a_session_cycle() {
    let mut writer = crate::fixture::writer::WriterArchive::new();
    let p = recorded_messages(&mut writer, "p", &["p"], &[]);
    writer
        .links
        .push(recorded_link(polylogue_model::LinkKind::Resume, "p", "a"));
    let a = recorded_messages(&mut writer, "a", &["a"], &p);
    writer
        .links
        .push(recorded_link(polylogue_model::LinkKind::Resume, "p", "b"));
    let b = recorded_messages(&mut writer, "b", &["b"], &p);
    let child = crate::fixture::writer::message(
        "0",
        "child",
        polylogue_model::Role::User,
        0,
        vec![polylogue_model::Block::Text {
            text: "child".into(),
        }],
    );
    // The child really repeats the common ancestor and both branches in this
    // source order. Links alone do not supply an ordering between the branches.
    copied_source(
        &mut writer,
        "child",
        &["p", "a", "b"],
        vec![p[0].clone(), a[0].clone(), b[0].clone(), child],
    );
    let pool = ReadPool::open(&writer.archive).unwrap();
    let r = pool.reader().unwrap();
    let selected = r
        .select_messages(&SessionId::parse("claude-code:child").unwrap(), true)
        .unwrap();
    assert!(selected.parents().complete());
    assert_eq!(texts(&selected), ["p", "a", "b", "child"]);
    assert_eq!(
        r.query(
            "SELECT COUNT(*) AS n FROM message WHERE id='claude-code:p-0'",
            &[]
        )
        .unwrap()[0]["n"],
        1
    );
}

#[test]
fn source_checkpoint_skips_prefix_hydration_in_physical_and_logical_order() {
    let mut fixture = WriterArchive::new();
    session(
        &mut fixture,
        "prefix",
        &["prefix one", "prefix two"],
        vec![],
    );
    session(
        &mut fixture,
        "tail",
        &["tail visible"],
        vec![fork("prefix", "tail", Some("claude-code:prefix-1"))],
    );
    let conn =
        crate::archive::open_write(&fixture.archive.index_db(), crate::archive::cache::SETUP)
            .unwrap();
    crate::content::poison_bodies(
        &conn,
        "block",
        "message_pk=(SELECT pk FROM message WHERE id='claude-code:prefix-0')",
        [],
    )
    .unwrap();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    for (id, with_parents, from, expected) in [
        ("claude-code:prefix", false, 1, vec!["prefix two"]),
        (
            "claude-code:tail",
            true,
            1,
            vec!["prefix two", "tail visible"],
        ),
        ("claude-code:tail", true, 2, vec!["tail visible"]),
    ] {
        let selected = reader
            .select_messages(&SessionId::parse(id).unwrap(), with_parents)
            .unwrap();
        assert!(
            selected
                .visit(Default::default(), |_| ControlFlow::Continue(()))
                .is_err(),
            "the reference case must try the corrupt prefix body"
        );
        let mut actual = Vec::new();
        selected
            .visit(
                MessagePosition {
                    message: from,
                    key: None,
                },
                |message| {
                    actual.push(message.text());
                    ControlFlow::Continue(())
                },
            )
            .unwrap();
        assert_eq!(actual, expected);
    }
}

#[test]
fn previous_indices_include_hidden_messages_in_own_and_parent_selections() {
    // The middle message is a system message, hidden from reading.
    let mut f = WriterArchive::new();
    let mut written = messages("a", &["first", "hidden", "last"]);
    written[1].role = Role::System;
    written[1].prompt_kind = None;
    f.write("a", written);
    session(
        &mut f,
        "b",
        &["child"],
        vec![fork("a", "b", Some("claude-code:a-2"))],
    );
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    for (id, parents) in [("claude-code:a", false), ("claude-code:b", true)] {
        let selected = r
            .select_messages(&SessionId::parse(id).unwrap(), parents)
            .unwrap();
        let at = selected
            .locate(Some(&MessageId::parse("claude-code:a-2").unwrap()))
            .unwrap()
            .unwrap();
        let previous = selected
            .previous(at, &[polylogue_model::BlockKind::Text], true)
            .unwrap()
            .unwrap();
        assert_eq!(previous.message, 0);
        let mut found = Vec::new();
        selected
            .for_blocks(&[polylogue_model::BlockKind::Text], true)
            .visit(previous, |m| {
                found.push(m.text());
                ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(found[0], "first");
        assert_eq!(found[1], "");
    }
}

#[test]
fn incompatible_recorded_forks_report_both_references_without_choosing_a_prefix() {
    let mut f = WriterArchive::new();
    session(&mut f, "a", &["left parent"], vec![]);
    session(&mut f, "b", &["right parent"], vec![]);
    session(
        &mut f,
        "child",
        &["own child"],
        vec![
            fork("a", "child", Some("claude-code:a-0")),
            fork("b", "child", Some("claude-code:b-0")),
        ],
    );
    let pool = f.reads().unwrap();
    let reader = pool.reader().unwrap();
    let selected = reader
        .select_messages(&SessionId::parse("claude-code:child").unwrap(), true)
        .unwrap();
    assert!(!selected.parents().complete());
    assert!(
        matches!(&selected.parents().issues[..], [ParentIssue::ConflictingParents { child, first, first_branch_point, second, second_branch_point }]
        if child.to_string() == "claude-code:child" && first.to_string() == "claude-code:a" && first_branch_point == "claude-code:a-0" && second.to_string() == "claude-code:b" && second_branch_point == "claude-code:b-0")
    );
    assert_eq!(texts(&selected), ["own child"]);
}

#[test]
fn continuation_and_resume_use_the_recorded_branch_point() {
    for kind in [LinkKind::Continuation, LinkKind::Resume] {
        // The same relation stated with its branch point, and without one.
        for branch_point in [Some("claude-code:p-1"), None] {
            let mut fixture = WriterArchive::new();
            session(
                &mut fixture,
                "p",
                &["first", "branch_point", "uncopied tail"],
                vec![],
            );
            session(
                &mut fixture,
                "c",
                &["own"],
                vec![linked(kind, "p", "c", branch_point)],
            );
            let pool = fixture.reads().unwrap();
            let reader = pool.reader().unwrap();
            let selected = reader
                .select_messages(&crate::fixture::writer::sid("c"), true)
                .unwrap();
            if branch_point.is_some() {
                selected.require_complete().unwrap();
                assert_eq!(texts(&selected), ["first", "branch_point", "own"]);
            } else {
                assert!(matches!(
                    selected.parents().issues.as_slice(),
                    [ParentIssue::MissingBranchPoint {
                        branch_point: None,
                        ..
                    }]
                ));
                assert_eq!(texts(&selected), ["own"]);
            }
        }
    }
}

/// Exercise a single connected history at two database sizes. An append
/// beyond the fork cannot change any inherited prefix.
#[test]
#[ignore = "large index qualification"]
fn a_hundred_thousand_linked_messages_keep_append_work_local() {
    use crate::fixture::writer::{prose, sid};
    use polylogue_model::{Session, SessionKind};
    fn cost(sessions: u32) -> u64 {
        let mut w = WriterArchive::new();
        for start in (0..sessions).step_by(5) {
            w.write_many_linked(
                (start..start + 5)
                    .map(|i| {
                        let name = format!("branch{i}");
                        let links = if i == 0 {
                            Vec::new()
                        } else {
                            vec![fork(
                                &format!("branch{}", i - 1),
                                &name,
                                Some(&format!("claude-code:branch{}-p999", i - 1)),
                            )]
                        };
                        let rows = (0..1000)
                            .flat_map(|j| prose(&name, j, i64::from(i * 1000 + j), "question"))
                            .collect();
                        (Session::new(sid(&name), SessionKind::Main), rows, links)
                    })
                    .collect(),
            );
        }
        let pool = w.reads().unwrap();
        let leaf = sid(&format!("branch{}", sessions - 1));
        let inherited = || {
            let reader = pool.reader().unwrap();
            let selected = reader.select_messages(&leaf, true).unwrap();
            assert!(selected.parents().complete());
            let mut n = 0;
            selected
                .visit(Default::default(), |m| {
                    assert_eq!(m.text(), "question");
                    n += 1;
                    ControlFlow::Continue(())
                })
                .unwrap();
            assert_eq!(n, sessions * 1000);
        };
        inherited();
        let before = crate::writer::record().vm_steps;
        w.write("branch0", prose("branch0", 1000, 200_000, "after fork"));
        let steps = crate::writer::record().vm_steps - before;
        inherited();
        assert_eq!(
            w.rows("SELECT count(*) AS n FROM message")[0]["n"],
            sessions * 1000 + 1
        );
        steps
    }
    let small = cost(10);
    let large = cost(100);
    assert!(
        small > 0 && large <= small * 2,
        "{small} versus {large} steps"
    );
}
