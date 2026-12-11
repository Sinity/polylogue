use super::*;
use polylogue_model::{Block, LinkKind, Role, Session, SessionKind};
use polylogue_store::fixture::writer::{WriterArchive, link, message_in};

/// The session `test:child` with one message of its own, written with the
/// parser link `parent_link` states.
fn child_with(parent_link: polylogue_model::Link) -> WriterArchive {
    let mut archive = WriterArchive::new();
    archive.links.push(parent_link);
    archive.write_session(
        Session::new(SessionId::parse("test:child").unwrap(), SessionKind::Main),
        vec![message_in(
            "test:child",
            "test:own",
            Role::User,
            1_000,
            vec![Block::Text {
                text: "own words".into(),
            }],
        )],
    );
    archive
}

#[test]
fn a_copy_from_an_unstored_session_reads_as_own_with_its_marker() {
    let mut copying = link(LinkKind::Fork, "test:missing", "test:child");
    copying.copies_prefix = true;
    let archive = child_with(copying);
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let (parts, parents, unstored) = reader
        .parent_parts(&SessionId::parse("test:child").unwrap())
        .unwrap();
    assert!(unstored);
    assert!(parents.issues.is_empty());
    assert!(parts.is_empty());
}

#[test]
fn a_link_that_copies_nothing_is_never_the_unstored_copy_marker() {
    let archive = child_with(link(LinkKind::Continuation, "test:missing", "test:child"));
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let (parts, parents, unstored) = reader
        .parent_parts(&SessionId::parse("test:child").unwrap())
        .unwrap();
    assert!(!unstored);
    assert!(parts.is_empty());
    assert!(
        matches!(&parents.issues[..], [ParentIssue::MissingBranchPoint { parent, branch_point: None, .. }] if parent.to_string()=="test:missing")
    );
}

#[test]
fn transcript_and_store_compose_the_same_copied_prefix() {
    use polylogue_testkit::{Morrow, MorrowSet, session};
    let archive = Morrow::build(MorrowSet::Main);
    let pool = archive.reads();
    let reader = pool.reader().unwrap();
    let id = session(4);
    let mut expected = Vec::new();
    let selection = reader.select_messages(&id, true).unwrap();
    selection
        .visit(Default::default(), |message| {
            expected.push(message.id.clone());
            std::ops::ControlFlow::Continue(())
        })
        .unwrap();
    let (mut parts, parents, unstored) = reader.parent_parts(&id).unwrap();
    assert!(parents.issues.is_empty());
    assert!(!unstored);
    parts.push(CompositionPart {
        session: id.clone(),
        start: 0,
        end: reader.item_state(&id).unwrap().unwrap().entries as usize,
        inherited: false,
        inherited_branch: None,
        joined_by: None,
    });
    let mut actual = Vec::new();
    for part in parts {
        let items = reader.item_index(&part.session).unwrap().unwrap();
        for entry in &items.entries[part.start..part.end] {
            if entry.kind == EntryKind::Header {
                actual.push(entry.key.message().unwrap().clone());
            }
        }
    }
    assert_eq!(actual, expected);
    assert_eq!(actual.len(), 29);
}

mod long_answer;
mod recorded_request;
