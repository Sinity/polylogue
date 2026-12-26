use super::*;
use crate::records::SelectedRecord;
use polylogue_model::SessionId;
use polylogue_model::read::ReadTarget;
use polylogue_model::{Block, LinkKind, Role, Session, SessionKind};
use polylogue_store::fixture::writer::{WriterArchive, link, message_in};

/// A main session `id` holding one user message `message` with `text`.
fn one_message(archive: &mut WriterArchive, id: &str, message: &str, text: &str) {
    archive.write_session(
        Session::new(SessionId::parse(id).unwrap(), SessionKind::Main),
        vec![message_in(
            id,
            message,
            Role::User,
            1_000,
            vec![Block::Text { text: text.into() }],
        )],
    );
}

/// Every record of `target`: its kind, and what it names.
fn records(
    reader: &Reader<'_>,
    target: &str,
    options: &ReadOptions,
) -> Vec<(ReadRecordKind, String)> {
    let target = ReadTarget::try_from(polylogue_model::Reference::parse(target).unwrap()).unwrap();
    let mut records = Vec::new();
    crate::records::reference(reader, &target, options, &mut |record, _| {
        use polylogue_model::bundle::Record;
        let kind = record.kind();
        let name = match record {
            SelectedRecord::LinkIssue { session, issue } => {
                assert!(matches!(
                    *issue,
                    polylogue_model::read::ParentIssue::MissingBranchPoint { .. }
                ));
                session.to_string()
            }
            SelectedRecord::Original(record) => match *record {
                Record::Event(event) => format!("notice {}", event.event.data["notice"]),
                record => record.reference().unwrap_or_default().to_owned(),
            },
        };
        records.push((kind, name));
        Ok(true)
    })
    .unwrap();
    records
}
#[test]
fn a_sessions_records_follow_their_stored_order() {
    use ReadRecordKind::{Event, Link, Message, Session};
    use polylogue_model::{
        Block, Event as StoredEvent, IdKind, Link as StoredLink, LinkKind, MessageId, MessageRow,
        Output, Role, Session as StoredSession, SessionKind, TimeQuality,
    };
    use polylogue_store::{
        ReadPool,
        fixture::writer::{WriterArchive, message},
    };

    let mut fixture = WriterArchive::new();
    let target = SessionId::parse("test:target").unwrap();
    let child = SessionId::parse("test:child").unwrap();
    let messages = ["test:second", "test:first"]
        .into_iter()
        .enumerate()
        .map(|(ordinal, id)| {
            let mut message = message(
                id,
                "target",
                Role::User,
                ordinal as i64 + 1,
                vec![Block::Text {
                    text: "record body".into(),
                }],
            );
            message.id = MessageId::parse(id).unwrap();
            message.session = target.clone();
            MessageRow {
                response: None,
                page_text: false,
                id_kind: IdKind::Native,
                offset: ordinal as u64,
                end: ordinal as u64 + 1,
                message,
                attributes: Default::default(),
            }
        })
        .collect();
    let events = (2..4)
        .map(|offset| StoredEvent {
            session: Some(target.clone()),
            kind: "notice".into(),
            at: None,
            at_quality: TimeQuality::Unknown,
            at_precision: None,
            at_until: None,
            after: None,
            range: Some((offset, offset + 1)),
            data: serde_json::json!({"notice": offset - 1}),
        })
        .map(Into::into)
        .collect();
    fixture.write_output(
        "row-input",
        "claude-code",
        "/synthetic/rows.jsonl",
        Output {
            sessions: vec![
                StoredSession::new(target.clone(), SessionKind::Main),
                StoredSession::new(child.clone(), SessionKind::Main),
            ],
            messages,
            events,
            links: vec![StoredLink {
                kind: LinkKind::Fork,
                copies_prefix: false,
                reason: None,
                parent: target.clone(),
                child,
                branch_point: None,
                call_id: None,
                evidence: "fork marker".into(),
            }],
            ..Default::default()
        },
        4,
    );
    fixture.writer.summarize().unwrap();
    let pool = ReadPool::open(&fixture.archive).unwrap();
    let reader = pool.reader().unwrap();
    // With no timestamps the last notice in display order wins.
    let notice = reader
        .latest_session_event(&target, "notice")
        .unwrap()
        .unwrap();
    assert_eq!(notice.data["notice"], 2);
    assert!(
        reader
            .latest_session_event(&target, "registry_hosted_ended")
            .unwrap()
            .is_none()
    );
    // Messages in stored offset order (not id order), events in offset order.
    let mut seen = records(&reader, "session:test:target", &ReadOptions::default());
    let link = seen.pop().unwrap();
    assert_eq!(link.0, Link);
    assert_eq!(
        seen,
        [
            (Session, "session:test:target".to_owned()),
            (Message, "message:test:second".to_owned()),
            (Message, "message:test:first".to_owned()),
            (Event, "notice 1".to_owned()),
            (Event, "notice 2".to_owned()),
        ]
    );
}

#[test]
fn a_missing_parent_is_named_before_messages_regardless_of_inheritance() {
    let mut fixture = WriterArchive::new();
    fixture
        .links
        .push(link(LinkKind::Fork, "test:missing", "test:child"));
    one_message(&mut fixture, "test:child", "test:own", "own body");
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let kinds = |options: &ReadOptions| -> Vec<_> {
        records(&reader, "session:test:child", options)
            .into_iter()
            .map(|(kind, _)| kind)
            .collect()
    };
    use ReadRecordKind::{Link, LinkIssue, Message, Session};
    assert_eq!(
        kinds(&ReadOptions::default()),
        [Session, LinkIssue, Message, Link]
    );
    let inherited = ReadOptions {
        show: vec!["inherited".into()],
        ..ReadOptions::default()
    };
    assert_eq!(kinds(&inherited), [Session, LinkIssue, Message, Link]);
}

#[test]
fn a_null_column_is_an_unknown_figure() {
    let figures = figures(&serde_json::json!({"cost": null, "count": 0}));
    assert_eq!(figures.len(), 2);
    assert_eq!(figures[0].name, "cost");
    assert_eq!(figures[0].value, ValueState::Unknown { reason: None });
    assert_eq!(figures[1].name, "count");
    assert_eq!(figures[1].value, ValueState::known(serde_json::json!(0)));
}
