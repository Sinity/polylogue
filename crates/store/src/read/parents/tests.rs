//! History selection and portable observations share both indexed lookups.
use super::*;
use crate::fixture::writer::{WriterArchive, link, message, sid};
use crate::read::tests::statement_plans::plan;
use polylogue_model::{CopyMode, CopyObservation, CopyRun, LinkKind, Output, Role};

#[test]
fn direct_observations_seek_by_child_and_by_message() {
    for lookup in [copies::Lookup::Child, copies::Lookup::Message] {
        for chatgpt in [false, true] {
            let steps = plan(&lookup.statement(chatgpt).sql().replace("?1", "'chatgpt:x'"));
            assert!(
                !steps.iter().any(|step| step.starts_with("SCAN ")),
                "{steps:#?}"
            );
        }
    }
}

#[test]
fn a_through_point_suppresses_an_incomplete_copy_only_while_present() {
    let mut archive = WriterArchive::new();
    let first = message("first", "parent", Role::User, 1, Vec::new());
    let later = message("later", "parent", Role::Assistant, 2, Vec::new());
    let own = message("own", "child", Role::User, 3, Vec::new());
    archive.write("parent", vec![first.clone(), later.clone()]);
    archive.write("child", vec![own.clone()]);
    let mut fork = link(LinkKind::Fork, "claude-code:parent", "claude-code:child");
    fork.branch_point = Some(first.id.clone());
    archive.write_output(
        "point",
        "claude-code",
        "/synthetic/point",
        Output {
            links: vec![fork],
            ..Output::default()
        },
        1,
    );
    let run = CopyRun {
        parent: sid("parent"),
        child: sid("child"),
        mode: CopyMode::FromChain,
        source: Some(PrefixSource {
            input: "original".into(),
            chain: 4,
            parse_version: "example=1".into(),
        }),
    };
    let member = |message: MessageId, position| CopyObservation::Member {
        run: run.clone(),
        message,
        position: [u64::MAX, position],
        agreeing_blocks: None,
    };
    archive.write_output(
        "subset",
        "polylogue-bundle",
        "/synthetic/subset",
        Output {
            copies: vec![
                CopyObservation::Source {
                    run: run.clone(),
                    expected_members: Some(2),
                },
                member(later.id.clone(), 0),
            ],
            ..Output::default()
        },
        1,
    );
    let read = || {
        let pool = archive.reads().unwrap();
        let reader = pool.reader().unwrap();
        assert_eq!(
            reader.copy_sources(&sid("child")).unwrap()[0].expected_members,
            Some(2)
        );
        assert_eq!(
            reader.copied_for(&later.id).unwrap()[0].position,
            [u64::MAX, 0]
        );
        reader
            .messages(&sid("child"), true)
            .unwrap()
            .into_iter()
            .map(|m| m.id)
            .collect::<Vec<_>>()
    };
    assert_eq!(read(), [first.id.clone(), own.id.clone()]);
    archive.reparse_output("point", Output::default(), true);
    {
        let pool = archive.reads().unwrap();
        let reader = pool.reader().unwrap();
        let selected = reader.select_messages(&sid("child"), true).unwrap();
        assert!(matches!(
            selected.parents().issues.as_slice(),
            [ParentIssue::IncompleteCopy {
                expected: 2,
                available: 1,
                ..
            }]
        ));
        assert!(selected.require_complete().is_err());
    }
    // A repeated member from another transfer is still one observation.
    archive.write_output(
        "rest",
        "polylogue-bundle",
        "/synthetic/rest",
        Output {
            copies: vec![member(later.id.clone(), 0), member(first.id.clone(), 1)],
            ..Output::default()
        },
        1,
    );
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let selected = reader.select_messages(&sid("child"), true).unwrap();
    selected.require_complete().unwrap();
    let mut places = Vec::new();
    selected
        .visit_with_sources(Default::default(), |m, parse| {
            places.push((m.id, parse.ordinal, parse.inherited));
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(
        places,
        [(later.id, 1, true), (first.id, 0, true), (own.id, 0, false)]
    );
}

#[test]
fn a_restated_call_needs_matching_blocks_even_after_replacement() {
    use crate::fixture::writer::{message_in, shell_block};
    use crate::read::tool_pairs::call_source;
    use polylogue_model::SessionKind;

    let mut archive = WriterArchive::new();
    let owner = SessionId::parse("chatgpt:owner").unwrap();
    let child = SessionId::parse("chatgpt:child").unwrap();
    let call = |command| {
        message_in(
            "chatgpt:owner",
            "chatgpt:shared",
            Role::Assistant,
            1,
            vec![shell_block("shared", command)],
        )
    };
    let original = call("first");
    archive.write_from(
        "owner",
        Session::new(owner.clone(), SessionKind::Main),
        vec![original.clone()],
    );
    archive.write_session(
        Session::new(child.clone(), SessionKind::Main),
        vec![message_in(
            "chatgpt:child",
            "chatgpt:own",
            Role::User,
            2,
            Vec::new(),
        )],
    );
    archive.write_output(
        "bundle",
        "polylogue-bundle",
        "/synthetic/restated",
        Output {
            copies: vec![CopyObservation::Member {
                run: CopyRun {
                    parent: owner.clone(),
                    child: child.clone(),
                    mode: CopyMode::Restated,
                    source: Some(PrefixSource {
                        input: "foreign".into(),
                        chain: 1,
                        parse_version: "example=1".into(),
                    }),
                },
                message: original.id.clone(),
                position: [3, 0],
                agreeing_blocks: original.blocks_hash().unwrap(),
            }],
            ..Output::default()
        },
        1,
    );

    let check = |archive: &WriterArchive, supported| {
        let pool = archive.reads().unwrap();
        let reader = pool.reader().unwrap();
        assert!(reader.parent_links(&child).unwrap().is_empty());
        assert_eq!(
            reader.message_session(&original.id).unwrap().as_ref(),
            Some(&owner)
        );
        assert_eq!(reader.messages(&child, true).unwrap()[0].id, original.id);
        assert_eq!(
            reader.copied_for(&original.id).unwrap()[0].agreeing_blocks,
            original.blocks_hash().unwrap()
        );
        assert_eq!(
            call_source(reader.conn().unwrap(), &child, "shared")
                .unwrap()
                .is_some(),
            supported
        );
    };
    check(&archive, true);
    archive.reparse_session(
        "owner",
        Session::new(owner.clone(), SessionKind::Main),
        vec![call("second")],
    );
    check(&archive, false);
}

#[test]
fn a_nested_cut_uses_the_reading_conversations_active_leaf() {
    use crate::fixture::writer::{event, message_in};
    use polylogue_model::SessionKind;
    let mut archive = WriterArchive::new();
    for (child, id, parent) in [
        ("chatgpt:a", "chatgpt:x", None),
        ("chatgpt:b", "chatgpt:y", Some(("chatgpt:a", "chatgpt:x"))),
        ("chatgpt:c", "chatgpt:z", Some(("chatgpt:b", "chatgpt:y"))),
    ] {
        if let Some((source, point)) = parent {
            let mut fork = link(LinkKind::Fork, source, child);
            fork.branch_point = Some(MessageId::parse(point).unwrap());
            archive.links.push(fork);
        }
        let leaf = if child == "chatgpt:c" {
            "chatgpt:x"
        } else {
            id
        };
        archive
            .events
            .push(event(child, "active_leaf", 4, Some(leaf)));
        archive.write_session(
            Session::new(SessionId::parse(child).unwrap(), SessionKind::Main),
            vec![message_in(
                child,
                id,
                Role::User,
                1,
                vec![Block::Text { text: id.into() }],
            )],
        );
    }
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let child = SessionId::parse("chatgpt:c").unwrap();
    let mut selected = Vec::new();
    reader
        .select_messages(&child, true)
        .unwrap()
        .visit_with_sources(Default::default(), |message, source| {
            selected.push((
                message.id.to_string(),
                source.inherited,
                source.on_active_path,
            ));
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(
        selected,
        [
            ("chatgpt:x".into(), true, Some(true)),
            ("chatgpt:y".into(), true, Some(false)),
            ("chatgpt:z".into(), false, Some(false)),
        ]
    );
}

/// A child with one valid and one malformed parent link keeps the valid
/// parent's prefix and reports the malformed parent beside it.
#[test]
fn a_malformed_parent_is_reported_beside_the_valid_one() {
    let mut archive = WriterArchive::new();
    let first = message("first", "parent", Role::User, 1, Vec::new());
    let own = message("own", "child", Role::User, 3, Vec::new());
    archive.write("parent", vec![first.clone()]);
    archive.write("child", vec![own]);
    let mut fork = link(LinkKind::Fork, "claude-code:parent", "claude-code:child");
    fork.branch_point = Some(first.id.clone());
    archive.write_output(
        "point",
        "claude-code",
        "/synthetic/point",
        Output {
            links: vec![fork],
            ..Output::default()
        },
        1,
    );
    // No writer produces a malformed parent: it is stored-data damage.
    {
        let index = rusqlite::Connection::open(archive.archive.paths.index_db()).unwrap();
        let columns: Vec<String> = index
            .prepare("SELECT name FROM pragma_table_info('session_link') WHERE pk = 0")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        let list = columns.join(",");
        let values = columns
            .iter()
            .map(|c| {
                if c == "parent_id" {
                    "'malformed'"
                } else {
                    c.as_str()
                }
            })
            .collect::<Vec<_>>()
            .join(",");
        let copied = index
            .execute(
                &format!("INSERT INTO session_link({list}) SELECT {values} FROM session_link WHERE child_id='claude-code:child'"),
                [],
            )
            .unwrap();
        assert_eq!(copied, 1);
    }
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let conn = reader.conn().unwrap();
    let child = sid("child");
    let pk: i64 = conn
        .query_row(
            "SELECT pk FROM session WHERE id=?1",
            [child.to_string()],
            |row| row.get(0),
        )
        .unwrap();
    let (keys, issues, _) =
        parent_keys(conn, crate::row::SessionPk(pk), &child, KeyScope::Inherited).unwrap();
    assert!(
        keys.iter().any(|key| key.session == sid("parent")),
        "the valid parent's prefix is kept ({} keys)",
        keys.len()
    );
    assert!(
        issues.iter().any(|issue| matches!(issue,
            ParentIssue::InvalidParent { parent, .. } if parent == "malformed")),
        "{issues:?}"
    );
}
