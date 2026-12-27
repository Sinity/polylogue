use super::*;
use polylogue_model::{Block, LinkKind, Role, Session, SessionKind};
use polylogue_store::fixture::writer::{WriterArchive, link, message_in};

#[test]
fn joint_export_shows_the_credited_header_but_exports_the_original_message() {
    use polylogue_model::{IdKind, MessageRow, Output, Timestamp};
    let mut body = message_in(
        "chatgpt:original",
        "chatgpt:shared",
        Role::Assistant,
        0,
        vec![Block::Text {
            text: "answer".into(),
        }],
    );
    body.set_time(None);
    let mut donor = message_in(
        "chatgpt:branch",
        "chatgpt:shared",
        Role::Assistant,
        5_000,
        vec![],
    );
    donor.model = Some("recorded-model".into());
    let mut archive = WriterArchive::new();
    let mut output = Output::default();
    for (offset, message) in [(0, body.clone()), (1, donor)] {
        output
            .sessions
            .push(Session::new(message.session.clone(), SessionKind::Main));
        output.messages.push(MessageRow {
            response: None,
            page_text: false,
            id_kind: IdKind::Native,
            offset,
            end: offset + 1,
            message,
            attributes: Default::default(),
        });
    }
    archive.write_output("joint", "chatgpt", "/p/joint", output, 2);
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let services = long_answer::Services {
        requests: polylogue_model::user::RequestMetadata::new(
            "test-machine".into(),
            polylogue_model::WallClock::fixed("2026-10-07T10:00:00Z".parse().unwrap()),
        ),
    };
    let page = long_answer::read(&reader, &services, "original", ReadBudget::Unlimited);
    let header = page
        .document
        .items
        .iter()
        .find_map(|item| match &item.kind {
            ItemKind::MessageHeader { header } => Some(header),
            _ => None,
        })
        .unwrap();
    assert_eq!(header.time.at, Timestamp::from_unix_ms(5_000));
    assert_eq!(header.model, ValueState::known("recorded-model".to_owned()));

    for target in [
        ReadTarget::Session(body.session.clone()),
        ReadTarget::Message(body.id.clone()),
    ] {
        let mut originals = Vec::new();
        crate::records::reference(&reader, &target, &ReadOptions::default(), &mut |row, _| {
            if let crate::records::SelectedRecord::Original(record) = row
                && let Record::Message(original) = *record
            {
                original.validate().unwrap();
                originals.push(original.message);
            }
            Ok(true)
        })
        .unwrap();
        assert_eq!(originals.as_slice(), std::slice::from_ref(&body));
    }
}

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

mod long_answer;
mod snapshot;

#[test]
fn unplaced_spawn_is_reported_in_the_reading() {
    let mut spawn = link(LinkKind::Spawn, "test:parent", "test:child");
    spawn.call_id = Some("absent".into());
    let mut archive = child_with(spawn);
    let id = SessionId::parse("test:parent").unwrap();
    archive.write_session(
        Session::new(id.clone(), SessionKind::Main),
        vec![message_in(
            "test:parent",
            "test:prompt",
            Role::User,
            100,
            vec![Block::Text {
                text: "start".into(),
            }],
        )],
    );
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let scope = Scope {
        session: id,
        range: None,
        logical: true,
        selected: vec![],
    };
    let composed = compose::compose(
        &reader,
        &scope,
        &ReadOptions::default(),
        Neighbours::default(),
        None,
    )
    .unwrap();
    assert!(
        composed
            .issues
            .iter()
            .any(|issue| issue.to_string().contains("test:child"))
    );
}
