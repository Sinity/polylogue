use crate::ReadPool;

fn copied_archive() -> (
    crate::fixture::writer::WriterArchive,
    polylogue_model::MessageId,
) {
    use crate::fixture::writer::{WriterArchive, message};
    use polylogue_model::{Block, Role};
    let mut archive = WriterArchive::new();
    let first = message(
        "first",
        "parent",
        Role::User,
        1,
        vec![Block::Text {
            text: "Synthetic copied prompt".into(),
        }],
    );
    let last = message(
        "later",
        "parent",
        Role::Assistant,
        2,
        vec![Block::Text {
            text: "Synthetic later reply".into(),
        }],
    );
    archive.write("parent", vec![first.clone(), last]);
    archive.write("copy", vec![first.clone()]);
    (archive, first.id)
}

#[test]
fn bundle_witnesses_keep_empty_and_mixed_copy_sources() {
    use crate::fixture::writer::{WriterArchive, message, sid};
    use polylogue_model::{
        Block, CopyMode, CopyObservation, CopyRun, Link, LinkKind, Output, PrefixSource, Role,
    };
    let mut archive = WriterArchive::new();
    let text = |text: &str| vec![Block::Text { text: text.into() }];
    let through = message("through", "parent", Role::User, 1, text("through"));
    let tail = message("tail", "parent", Role::Assistant, 2, text("beyond point"));
    archive.write("parent", vec![through.clone(), tail]);
    for child in ["absent", "empty", "mixed"] {
        archive.links.push(Link {
            kind: LinkKind::Fork,
            copies_prefix: false,
            reason: None,
            parent: sid("parent"),
            child: sid(child),
            branch_point: Some(through.id.clone()),
            call_id: None,
            evidence: "synthetic observed point".into(),
        });
        let own = message("own", child, Role::User, 3, text("own"));
        if child == "mixed" {
            archive.write(child, vec![through.clone(), own]);
        } else {
            archive.write(child, vec![own]);
        }
        if child == "absent" {
            continue;
        }
        let input = format!("{child}-list");
        let run = CopyRun {
            parent: sid("parent"),
            child: sid(child),
            mode: CopyMode::Listed,
            source: Some(PrefixSource {
                input: input.clone(),
                chain: 4,
                parse_version: "source=1".into(),
            }),
        };
        let mut copies = vec![CopyObservation::Source {
            run: run.clone(),
            expected_members: Some(u64::from(child == "mixed")),
        }];
        if child == "mixed" {
            copies.push(CopyObservation::Member {
                run,
                message: through.id.clone(),
                position: [u64::MAX, 7],
                agreeing_blocks: None,
            });
        }
        let output = Output {
            copies,
            ..Default::default()
        };
        archive.write_output(
            &input,
            "claude-code",
            &format!("/synthetic/{input}"),
            output,
            1,
        );
    }

    let pool = ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    for (child, expected) in [
        ("absent", &["through", "own"][..]),
        ("empty", &["own"][..]),
        ("mixed", &["through", "own"][..]),
    ] {
        let selected = reader.select_messages(&sid(child), true).unwrap();
        assert!(
            selected.parents().complete(),
            "{child}: {:?}",
            selected.parents()
        );
        let mut actual = Vec::new();
        selected
            .visit(Default::default(), |message| {
                actual.push(message.text());
                std::ops::ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(actual, expected, "{child}");
    }
    assert!(reader.copy_sources(&sid("absent")).unwrap().is_empty());
    let empty = reader.copy_sources(&sid("empty")).unwrap();
    let [empty] = empty.as_slice() else {
        panic!("one empty list")
    };
    assert_eq!(empty.run.mode, CopyMode::Listed);
    assert_eq!(empty.run.parent, sid("parent"));
    assert_eq!(empty.expected_members, Some(0));
    let members = reader.copied_for(&through.id).unwrap();
    assert_eq!(
        members
            .iter()
            .map(|member| (member.run.source.input.as_str(), member.run.mode))
            .collect::<std::collections::BTreeSet<_>>(),
        [
            ("input-mixed", CopyMode::FromChain),
            ("mixed-list", CopyMode::Listed)
        ]
        .into_iter()
        .collect()
    );
    assert_eq!(
        members
            .iter()
            .find(|member| member.run.mode == CopyMode::Listed)
            .unwrap()
            .position,
        [u64::MAX, 7]
    );
}

#[test]
fn copied_witnesses_do_not_require_their_message_to_be_stored() {
    use crate::fixture::writer::{WriterArchive, sid};
    use polylogue_model::bundle::CopiedFor;
    use polylogue_model::{CopyMode, CopyObservation, CopyRun, MessageId, Output, PrefixSource};
    let mut archive = WriterArchive::new();
    let message = MessageId::parse("claude-code:missing").unwrap();
    let run = CopyRun {
        parent: sid("parent"),
        child: sid("child"),
        mode: CopyMode::Listed,
        source: PrefixSource {
            input: "original-reading".into(),
            chain: 5,
            parse_version: "source=1".into(),
        },
    };
    archive.write_output(
        "bundle-input",
        "polylogue-bundle",
        "/synthetic/bundle",
        Output {
            copies: vec![CopyObservation::Member {
                run: run.clone().map_source(Some),
                message: message.clone(),
                position: [91, 2],
                agreeing_blocks: None,
            }],
            ..Default::default()
        },
        1,
    );
    let pool = ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        reader.copied_for(&message).unwrap(),
        [CopiedFor {
            run,
            position: [91, 2],
            agreeing_blocks: None,
        }]
    );
}

#[test]
fn copied_witnesses_skip_unrelated_prefix_edges() {
    use std::sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    };
    let (archive, id) = copied_archive();
    let index = crate::archive::open_write(&archive.archive.index_db(), 64).unwrap();
    let reads = ReadPool::open(&archive.archive).unwrap();
    let measure = || {
        let reader = reads.reader().unwrap();
        let conn = reader.conn().unwrap();
        conn.flush_prepared_statement_cache();
        let steps = Arc::new(AtomicU64::new(0));
        let count = Arc::clone(&steps);
        conn.progress_handler(
            1,
            Some(move || {
                count.fetch_add(1, Ordering::Relaxed);
                false
            }),
        )
        .unwrap();
        let result = reader.copied_for(&id).unwrap();
        conn.progress_handler(0, None::<fn() -> bool>).unwrap();
        (result, steps.load(Ordering::Relaxed))
    };
    let (expected, before) = measure();
    assert_eq!(expected.len(), 1);
    assert_eq!(expected[0].run.child.to_string(), "claude-code:copy");
    index.execute("WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n WHERE x<2000)
        INSERT INTO shared_prefix(input_pk,chain,parent_id,child_id,source_input,source_chain,source_version,mode)
        SELECT (SELECT min(pk) FROM input_key),1,'claude-code:other-parent-'||x,'claude-code:other-child-'||x,'synthetic',1,'source=1','from_chain' FROM n", []).unwrap();
    let (actual, after) = measure();
    assert_eq!(actual, expected);
    assert!(
        after <= before + 500,
        "selected copy witnesses grew from {before} to {after} VM steps"
    );
}
