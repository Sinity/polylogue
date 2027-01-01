use super::*;
use polylogue_model::{CopyMode, CopyObservation, CopyRun};

fn relationship_version(w: &TestArchive) -> polylogue_model::BlobHash {
    let pool = ReadPool::open(&w.archive).unwrap();
    pool.reader().unwrap().lineage_version().unwrap()
}

#[test]
fn chain_replacement_keeps_the_relationship_revision_but_retraction_changes_it() {
    let w = test_archive();
    let mut original = batch(
        "relations",
        Route::Live,
        0,
        vec![row(
            0,
            text_message("m1", "child", Role::User, "hello", None),
        )],
        &["parent", "child"],
    );
    original.parse[0].output.links.push(polylogue_model::Link {
        parent: sid("parent"),
        child: sid("child"),
        kind: LinkKind::Continuation,
        copies_prefix: false,
        reason: None,
        branch_point: None,
        call_id: None,
        evidence: "synthetic explicit marker".into(),
    });
    let empty = relationship_version(&w);
    let stored = w
        .store_reading(original.clone(), Some(&SOURCE_RECORD))
        .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let before = relationship_version(&w);
    assert_ne!(before, empty);
    let mut replacement = original.clone();
    let mut parse = Replacement::new().unwrap();
    parse.push(replacement.parse.remove(0)).unwrap();
    w.writer
        .replace_chain(replacement.input, stored.chain, replacement.length, parse)
        .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    assert_eq!(
        relationship_version(&w),
        before,
        "an identical reparse keeps link cursors"
    );
    let mut removed = original;
    removed.parse[0].output.links.clear();
    let mut parse = Replacement::new().unwrap();
    parse.push(removed.parse.remove(0)).unwrap();
    w.writer
        .replace_chain(removed.input, stored.chain, removed.length, parse)
        .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    assert_ne!(relationship_version(&w), before);
}

fn relation(parent: &str, child: &str) -> polylogue_model::Link {
    polylogue_model::Link {
        parent: sid(parent),
        child: sid(child),
        kind: LinkKind::Continuation,
        copies_prefix: false,
        reason: None,
        branch_point: None,
        call_id: None,
        evidence: "synthetic explicit marker".into(),
    }
}

fn child_relations(w: &TestArchive, parent: &str) -> Vec<crate::lineage::SessionLink> {
    let pool = ReadPool::open(&w.archive).unwrap();
    pool.reader().unwrap().child_links(&sid(parent)).unwrap()
}

#[test]
fn replacing_a_non_copy_link_updates_both_ends_and_preserves_the_other_origin() {
    use crate::lineage::SessionLink;

    let w = test_archive();
    let anchor = text_message("anchor", "parent", Role::User, "continue here", None);
    let unrelated = text_message("unrelated", "other", Role::User, "still here", None);
    let mut origin = batch(
        "origin",
        Route::Live,
        0,
        vec![row(0, anchor.clone())],
        &["parent", "child", "new-parent", "new-child"],
    );
    origin.parse[0]
        .output
        .links
        .push(relation("parent", "child"));
    let stored_origin = w
        .store_reading(origin.clone(), Some(&SOURCE_RECORD))
        .unwrap();
    let source = batch(
        "second-origin",
        Route::Live,
        0,
        vec![row(0, unrelated.clone())],
        &["other"],
    );
    let stored_source = w.store_reading(source.clone(), Some(&[b's'; 100])).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());

    let pool = ReadPool::open(&w.archive).unwrap();
    let check = |old: &[SessionLink], new: &[SessionLink]| {
        let reader = pool.reader().unwrap();
        for (parent, child, expected) in
            [("parent", "child", old), ("new-parent", "new-child", new)]
        {
            assert_eq!(reader.child_links(&sid(parent)).unwrap(), expected);
            assert_eq!(reader.parent_links(&sid(child)).unwrap(), expected);
        }
        assert_eq!(
            reader.messages(&sid("other"), false).unwrap(),
            std::slice::from_ref(&unrelated)
        );
    };
    let replace = |batch: &Batch, chain, links| {
        let mut part = batch.parse[0].clone();
        part.output.links = links;
        let mut replacement = Replacement::new().unwrap();
        replacement.push(part).unwrap();
        w.writer
            .replace_chain(batch.input.clone(), chain, batch.length, replacement)
            .unwrap();
        assert!(w.writer.flush().unwrap().errors.is_empty());
    };

    let original = SessionLink {
        parent: "claude-code:parent".into(),
        child: "claude-code:child".into(),
        kind: "continuation".into(),
        reason: None,
        copies_prefix: false,
        branch_point: None,
        spawning_call: None,
    };
    let original_only = std::slice::from_ref(&original);
    check(original_only, &[]);

    let mut refined = relation("parent", "child");
    refined.branch_point = Some(anchor.id);
    replace(&source, stored_source.chain, vec![refined]);
    check(
        &[SessionLink {
            branch_point: Some("claude-code:anchor".into()),
            ..original.clone()
        }],
        &[],
    );

    replace(
        &source,
        stored_source.chain,
        vec![relation("new-parent", "new-child")],
    );
    check(
        original_only,
        &[SessionLink {
            parent: "claude-code:new-parent".into(),
            child: "claude-code:new-child".into(),
            ..original.clone()
        }],
    );

    replace(&source, stored_source.chain, vec![]);
    check(original_only, &[]);
    replace(&origin, stored_origin.chain, vec![]);
    check(&[], &[]);
}

#[test]
fn status_session_totals_follow_transcripts_links_and_hidden_notes() {
    use polylogue_model::{
        Author, Reference,
        annotation::{AnnotationKind, LinkRole, NewAnnotation, NewAnnotationLink},
        authorship::{Authorship, Channel},
        user::{UserRequest, UserWrite},
    };

    let w = test_archive();
    let pool = ReadPool::open(&w.archive).unwrap();
    let totals = |reader: &crate::Reader<'_>| {
        let status = reader.status().unwrap();
        (status.sessions, status.sessions_physical)
    };
    let current = || totals(&pool.reader().unwrap());
    let revision = || {
        let reader = pool.reader().unwrap();
        let conn = reader.conn().unwrap();
        crate::meta_get(conn, crate::read::session_counts::LINKS_REVISION).unwrap()
    };
    assert_eq!(current(), (0, 0));

    let mut source = batch("lineage", Route::Live, 0, vec![], &["child"]);
    source.parse[0]
        .output
        .links
        .push(relation("parent", "child"));
    let stored = w
        .store_reading(source.clone(), Some(&SOURCE_RECORD))
        .unwrap();
    w.writer.flush().unwrap();
    let pinned = pool.reader().unwrap();
    assert_eq!(totals(&pinned), (1, 1));
    let before = revision();

    let mut event = batch("hooks", Route::Recorded, 0, vec![], &[]);
    event.input.format = "hook-spool".into();
    event.parse[0].output.push_event(polylogue_model::Event {
        session: Some(sid("parent")),
        kind: "hook_run".into(),
        at: None,
        at_quality: polylogue_model::TimeQuality::Unknown,
        at_until: None,
        at_precision: None,
        after: None,
        range: Some((0, 100)),
        data: Json::Null,
    });
    w.store_reading(event, Some(&SOURCE_RECORD)).unwrap();
    w.writer.flush().unwrap();
    assert_eq!(revision(), before, "an event-only session is still a stub");
    assert_eq!(current(), (1, 1));

    let parent = batch(
        "parent",
        Route::Live,
        0,
        vec![row(
            10,
            text_message("p", "parent", Role::User, "a visible prompt", None),
        )],
        &["parent"],
    );
    w.store_reading(parent, Some(&SOURCE_RECORD)).unwrap();
    w.writer.flush().unwrap();
    assert_ne!(revision(), before);
    assert_eq!(current(), (1, 2));
    let messages = || {
        pool.reader()
            .unwrap()
            .status()
            .unwrap()
            .totals
            .unwrap()
            .messages
    };
    assert_eq!(messages(), 1);
    assert_eq!(totals(&pinned), (1, 1), "the older read stays pinned");
    drop(pinned);

    source.parse[0].output.links.clear();
    let mut replacement = Replacement::new().unwrap();
    replacement.push(source.parse[0].clone()).unwrap();
    w.writer
        .replace_chain(source.input, stored.chain, source.length, replacement)
        .unwrap();
    assert_eq!(current(), (2, 2));

    // Chain replacement commits the links before the worker publishes counts.
    // Settle those counts before testing the immediate effect of hiding a session.
    w.writer.summarize().unwrap();
    assert_eq!(messages(), 1);
    let before = revision();
    w.writer
        .archive()
        .user(UserRequest {
            id: "hide-parent".into(),
            machine: "test-host".into(),
            at: Timestamp::from_unix_ms(1).unwrap(),
            authorship: Authorship {
                author: Author::Operator,
                via: Channel::Cli,
            },
            write: UserWrite::Assert {
                annotations: vec![NewAnnotation {
                    kind: AnnotationKind::Hidden,
                    key: None,
                    value: None,
                    valid_until: None,
                    links: vec![NewAnnotationLink {
                        role: LinkRole::About,
                        reference: Reference::parse("session:claude-code:parent").unwrap(),
                    }],
                }],
            },
        })
        .unwrap();
    assert_eq!(revision(), before, "visibility is read from authored rows");
    assert_eq!(current(), (1, 1));
    assert_eq!(messages(), 0);

    let unlinked = batch("unlinked", Route::Live, 0, vec![], &["unlinked"]);
    w.store_reading(unlinked, Some(&SOURCE_RECORD)).unwrap();
    w.writer.flush().unwrap();
    assert_eq!(revision(), before);
    assert_eq!(current(), (2, 2));
}

#[test]
fn status_totals_subtract_overlapping_hides_once_until_the_last_withdrawal() {
    use crate::fixture::writer::{bash, prose};
    use polylogue_model::{Reference, RevisionReference, user::UserWrite};

    let mut w = test_archive();
    w.write("shown", prose("shown", 0, 1, "visible"));
    w.write("other", bash("other", 0, 10, "true", true, ""));
    w.writer.summarize().unwrap();
    let pool = ReadPool::open(&w.archive).unwrap();
    let counts = |r: &crate::Reader<'_>| {
        let s = r.status().unwrap();
        let totals = s.totals.unwrap();
        (
            s.sessions,
            s.sessions_physical,
            totals.messages,
            totals.tool_calls,
        )
    };
    let target = "session:claude-code:other";
    let before = pool.reader().unwrap();
    let index = before.read_position().unwrap().index;
    assert_eq!(counts(&before), (2, 2, 3, 1));
    let a = w.note("hidden", None, None, target);
    // Two independent heads. A second local assertion would revise the first.
    let b = w.restore_note("hidden", None, None, target);
    let hidden = pool.reader().unwrap();
    assert_eq!(counts(&hidden), (1, 1, 1, 0));
    assert_eq!(hidden.sources(&[], 0).unwrap()[0].sessions, 2);
    assert_eq!(counts(&before), (2, 2, 3, 1));
    drop(before);
    let withdraw = |id: String| {
        w.user(UserWrite::WithdrawAnnotations {
            targets: vec![Reference::Annotation(RevisionReference::exact(
                id.clone(),
                id,
            ))],
            reason: None,
        })
        .unwrap();
        let r = pool.reader().unwrap();
        assert_eq!(r.read_position().unwrap().index, index);
        counts(&r)
    };
    assert_eq!(withdraw(a), (1, 1, 1, 0));
    assert_eq!(withdraw(b), (2, 2, 3, 1));
    assert_eq!(counts(&hidden), (1, 1, 1, 0));
}

#[test]
fn status_totals_retraction_still_publishes_removed_sessions_in_the_feed() {
    let w = test_archive();
    let mut source = batch("source", Route::Live, 0, vec![], &["gone"]);
    let stored = w
        .store_reading(source.clone(), Some(&SOURCE_RECORD))
        .unwrap();
    w.writer.flush().unwrap();
    w.writer.summarize().unwrap();
    let pool = ReadPool::open(&w.archive).unwrap();
    let before = pool.reader().unwrap();
    let position = before.read_position().unwrap();
    assert_eq!(before.status().unwrap().sessions_physical, 1);
    source.parse[0].output.sessions.clear();
    let mut replacement = Replacement::new().unwrap();
    replacement.push(source.parse.remove(0)).unwrap();
    w.writer
        .replace_chain(source.input, stored.chain, source.length, replacement)
        .unwrap();
    let after = pool.reader().unwrap();
    assert_eq!(after.status().unwrap().sessions_physical, 0);
    assert!(
        after
            .sources(&[], 0)
            .unwrap()
            .iter()
            .all(|row| row.sessions == 0)
    );
    let mut options =
        crate::fixture::options::query_options("2026-01-01T00:00:00Z", "UTC", 0, &["claude-code"]);
    options.fields = vec!["kind".into(), "ref".into()];
    let feed = crate::query::compile(&format!("feed where after:{position}"), &options).unwrap();
    let rows = after.query_rows(&feed).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["kind"], "removed");
    assert_eq!(rows[0]["ref"], "claude-code:gone");
    assert_eq!(before.status().unwrap().sessions_physical, 1);
}

#[test]
fn copied_prefix_enrichment_changes_visible_relations_and_the_cursor_version() {
    let w = test_archive();
    let mut original = batch("edge", Route::Live, 0, vec![], &["parent", "child"]);
    original.parse[0]
        .output
        .links
        .push(relation("parent", "child"));
    w.store_reading(original, Some(&SOURCE_RECORD)).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let before = relationship_version(&w);
    assert!(!child_relations(&w, "parent")[0].copies_prefix);
    let mut copied = batch("physical-copy", Route::Live, 0, vec![], &[]);
    copied.parse[0].output.copies.push(CopyObservation::Source {
        run: CopyRun {
            parent: sid("parent"),
            child: sid("child"),
            mode: CopyMode::FromChain,
            source: None,
        },
        expected_members: None,
    });
    w.store_reading(copied, Some(&SOURCE_RECORD)).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    assert!(child_relations(&w, "parent")[0].copies_prefix);
    assert_ne!(relationship_version(&w), before);
}

#[test]
fn alias_reidentification_changes_visible_relations_and_the_cursor_version() {
    let w = test_archive();
    let mut original = batch("copy-edge", Route::Live, 0, vec![], &["copy", "child"]);
    original.parse[0]
        .output
        .links
        .push(relation("copy", "child"));
    w.store_reading(original, Some(&SOURCE_RECORD)).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let before = relationship_version(&w);
    assert_eq!(
        child_relations(&w, "copy")[0].parent,
        sid("copy").to_string()
    );
    let mut named = batch("native-name", Route::Live, 0, vec![], &["known"]);
    named.parse[0].output.sessions[0].aliases.push(sid("copy"));
    w.store_reading(named, Some(&SOURCE_RECORD)).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    assert!(child_relations(&w, "copy").is_empty());
    let links = child_relations(&w, "known");
    assert_eq!(links.len(), 1);
    assert_eq!(
        (&links[0].parent, &links[0].child),
        (&sid("known").to_string(), &sid("child").to_string())
    );
    assert_ne!(relationship_version(&w), before);
}

#[test]
fn relations_read_in_coordinate_order_whatever_was_stored_first() {
    let w = test_archive();
    let mut partial = batch("partial", Route::Live, 0, vec![], &["root", "a"]);
    partial.parse[0].output.links.push(relation("root", "a"));
    let stored = w
        .store_reading(partial.clone(), Some(&SOURCE_RECORD))
        .unwrap();
    let mut other = batch("other", Route::Live, 0, vec![], &["root", "b"]);
    other.parse[0].output.links.push(relation("root", "b"));
    w.store_reading(other, Some(&SOURCE_RECORD)).unwrap();
    let mut precise = batch("precise", Route::Live, 0, vec![], &["root", "a"]);
    let mut anchored = relation("root", "a");
    anchored.branch_point = Some(MessageId::parse("claude-code:anchor").unwrap());
    precise.parse[0].output.links.push(anchored);
    w.store_reading(precise, Some(&SOURCE_RECORD)).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let before = relationship_version(&w);
    let links = child_relations(&w, "root");
    assert_eq!(
        links.iter().map(|l| l.child.as_str()).collect::<Vec<_>>(),
        ["claude-code:a", "claude-code:b"]
    );
    partial.parse[0].output.links.clear();
    let mut parse = Replacement::new().unwrap();
    parse.push(partial.parse[0].clone()).unwrap();
    w.writer
        .replace_chain(partial.input, stored.chain, partial.length, parse)
        .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    // The anchored statement of root -> a remains; the relations and their
    // order are the coordinates', not the order the rows were stored in.
    assert_eq!(child_relations(&w, "root"), links);
    // The remaining statement gives the same visible relation in the same place.
    assert_eq!(relationship_version(&w), before);
}

/// Spawn links without a call take their numbers in the order they arrive.
/// The rows that carry such a number are compared by the link they stand
/// for, so two arrival orders give the same index.
#[test]
fn spawn_links_numbered_in_another_order_compare_as_the_same_index() {
    let stored_in = |parents: [&str; 2]| {
        let w = test_archive();
        for parent in parents {
            let child = format!("{parent}-child");
            let mut reading = batch(
                parent,
                Route::Live,
                0,
                vec![row(
                    0,
                    text_message(&format!("{parent}-m"), parent, Role::User, "hello", None),
                )],
                &[parent, &child],
            );
            reading.parse[0].output.links.push(polylogue_model::Link {
                kind: LinkKind::Spawn,
                ..relation(parent, &child)
            });
            w.store_reading(reading, Some(&SOURCE_RECORD)).unwrap();
        }
        assert!(w.writer.flush().unwrap().errors.is_empty());
        w
    };
    let numbers = |w: &TestArchive| -> Vec<(String, i64)> {
        crate::archive::open_read(&w.archive.index_db())
            .unwrap()
            .prepare("SELECT parent_id, link FROM spawn_card ORDER BY parent_id")
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap()
    };
    let (one, other) = (stored_in(["a", "b"]), stored_in(["b", "a"]));
    let (first, second) = (numbers(&one), numbers(&other));
    assert_eq!(first.len(), 2);
    assert_ne!(first, second, "the two orders number the links differently");
    let compared =
        crate::index_rows::compare(&one.archive.index_db(), &other.archive.index_db(), 5).unwrap();
    assert!(
        compared.differences.is_empty(),
        "{:?}",
        compared.differences
    );
}

#[test]
fn withdrawing_one_branch_keeps_its_inferred_sibling() {
    let w = test_archive();
    let mut b = batch("origin", Route::Live, 0, vec![], &["parent", "child"]);
    let link =
        || polylogue_model::Link::new(LinkKind::Spawn, sid("parent"), sid("child"), "source");
    let mut call = link();
    call.call_id = Some("call".into());
    b.parse[0].output.links.push(call);
    for id in ["one", "two"] {
        let mut point = link();
        point.branch_point = Some(text_message(id, "parent", Role::User, id, None).id);
        b.parse[0].output.links.push(point);
    }
    let stored = w.store_reading(b.clone(), Some(&SOURCE_RECORD)).unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    let first = child_relations(&w, "parent");
    assert_eq!(first.len(), 2);
    assert!(
        first
            .iter()
            .all(|l| l.spawning_call.as_deref() == Some("call"))
    );
    let db = rusqlite::Connection::open(w.archive.index_db()).unwrap();
    db.execute_batch(
        "CREATE TRIGGER keep_first BEFORE DELETE ON session_link
         WHEN old.branch_point='claude-code:one'
         BEGIN SELECT RAISE(ABORT, 'replaced an unchanged sibling'); END;",
    )
    .unwrap();
    b.parse[0].output.links.pop();
    let mut replacement = Replacement::new().unwrap();
    replacement.push(b.parse.remove(0)).unwrap();
    w.writer
        .replace_chain(b.input, stored.chain, b.length, replacement)
        .unwrap();
    assert!(w.writer.flush().unwrap().errors.is_empty());
    assert_eq!(child_relations(&w, "parent"), first[..1]);
}
