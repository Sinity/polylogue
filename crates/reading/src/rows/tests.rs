use super::*;
use crate::records::{SelectedRecord, families};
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

fn last_record(
    reader: &Reader<'_>,
    target: &ReadTarget,
    options: &ReadOptions,
) -> Result<Option<ReadRecordLocator>, Error> {
    match families(reader, target, options)? {
        Some(families) => families.before(None),
        None => Ok(None),
    }
}
fn previous_record(
    reader: &Reader<'_>,
    target: &ReadTarget,
    options: &ReadOptions,
    from: &ReadRecordLocator,
) -> Result<Option<ReadRecordLocator>, Error> {
    match families(reader, target, options)? {
        Some(families) => families.before(Some(from)),
        None => Err(Error::stale_cursor("the session is not stored")),
    }
}
/// Every record of `target` from its start, with its position.
fn forward_records(
    reader: &Reader<'_>,
    target: &ReadTarget,
) -> Vec<(ReadRecordLocator, SelectedRecord)> {
    let mut records = Vec::new();
    crate::records::reference(reader, target, &own(), None, &mut |record, _, position| {
        records.push((position, record));
        Ok(true)
    })
    .unwrap();
    records
}
fn read_target(text: &str) -> Result<ReadTarget, polylogue_model::read::NotReadTarget> {
    ReadTarget::try_from(polylogue_model::Reference::parse(text).unwrap())
}
fn own() -> ReadOptions {
    ReadOptions::default()
}
fn with_inherited() -> ReadOptions {
    ReadOptions {
        show: vec!["inherited".into()],
        ..ReadOptions::default()
    }
}
fn at(kind: ReadRecordKind, ordinal: u64) -> ReadRecordLocator {
    ReadRecordLocator { kind, ordinal }
}
#[test]
fn previous_coordinates_invert_the_existing_session_family_order() {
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
                parent: target,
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
    let reference = ReadTarget::Session(SessionId::parse("test:target").unwrap());
    let mut current = last_record(&reader, &reference, &own()).unwrap();
    let mut seen = Vec::new();
    while let Some(position) = current {
        seen.push(position);
        current = previous_record(&reader, &reference, &own(), &position).unwrap();
    }
    assert_eq!(
        seen,
        vec![
            at(Link, 0),
            at(Event, 1),
            at(Event, 0),
            at(Message, 1),
            at(Message, 0),
            at(Session, 0)
        ]
    );
    let forward: Vec<_> = forward_records(&reader, &reference)
        .into_iter()
        .map(|(position, _)| position)
        .collect();
    assert_eq!(
        forward,
        vec![
            at(Session, 0),
            at(Message, 0),
            at(Message, 1),
            at(Event, 0),
            at(Event, 1),
            at(Link, 0)
        ]
    );
    // Each locator names the record the fixture put there: messages in
    // stored offset order (not id order), events in offset order.
    let mut named = Vec::new();
    crate::records::reference(
        &reader,
        &reference,
        &own(),
        None,
        &mut |record, _, position| {
            if let SelectedRecord::Original(record) = record {
                match *record {
                    polylogue_model::bundle::Record::Message(message) => {
                        named.push((position, message.reference));
                    }
                    polylogue_model::bundle::Record::Event(event) => {
                        named.push((position, format!("notice {}", event.event.data["notice"])));
                    }
                    _ => {}
                }
            }
            Ok(true)
        },
    )
    .unwrap();
    assert_eq!(
        named,
        [
            (at(Message, 0), "message:test:second".to_string()),
            (at(Message, 1), "message:test:first".to_string()),
            (at(Event, 0), "notice 1".to_string()),
            (at(Event, 1), "notice 2".to_string()),
        ]
    );
    for stale in [at(Message, 2), at(ReadRecordKind::Blob, 0)] {
        assert_eq!(
            previous_record(&reader, &reference, &own(), &stale)
                .unwrap_err()
                .code(),
            polylogue_model::Code::StaleCursor
        );
    }
}
#[test]
fn singleton_and_empty_session_edges_have_no_shifted_fallback() {
    use ReadRecordKind::{Message, Session};
    let mut fixture = WriterArchive::new();
    // A session its source states without any message.
    fixture.write_session(
        polylogue_model::Session::new(SessionId::parse("test:empty").unwrap(), SessionKind::Main),
        vec![],
    );
    one_message(&mut fixture, "test:other", "test:present", "record");
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let reference = read_target("session:test:empty").unwrap();
    assert_eq!(
        last_record(&reader, &reference, &own()).unwrap(),
        Some(at(Session, 0))
    );
    assert_eq!(
        previous_record(&reader, &reference, &own(), &at(Session, 0)).unwrap(),
        None
    );
    assert_eq!(
        last_record(
            &reader,
            &read_target("session:test:absent").unwrap(),
            &own()
        )
        .unwrap(),
        None
    );
    assert_eq!(
        previous_record(
            &reader,
            &read_target("session:test:absent").unwrap(),
            &own(),
            &at(Session, 0)
        )
        .unwrap_err()
        .code(),
        polylogue_model::Code::StaleCursor
    );
    let direct = read_target("message:test:present").unwrap();
    assert_eq!(
        last_record(&reader, &direct, &own()).unwrap(),
        Some(at(Message, 0))
    );
    assert_eq!(
        previous_record(&reader, &direct, &own(), &at(Message, 0)).unwrap(),
        None
    );
    assert_eq!(
        previous_record(&reader, &direct, &own(), &at(Message, 1))
            .unwrap_err()
            .code(),
        polylogue_model::Code::StaleCursor
    );
}

#[test]
fn lineage_issue_coordinates_resume_and_reverse_at_both_family_boundaries() {
    use ReadRecordKind::{LinkIssue, Message, Session};
    let mut fixture = WriterArchive::new();
    fixture
        .links
        .push(link(LinkKind::Fork, "test:missing", "test:child"));
    one_message(&mut fixture, "test:child", "test:own", "own body");
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let reference = read_target("session:test:child").unwrap();
    assert_eq!(
        previous_record(&reader, &reference, &with_inherited(), &at(Message, 0)).unwrap(),
        Some(at(LinkIssue, 0))
    );
    assert_eq!(
        previous_record(&reader, &reference, &with_inherited(), &at(LinkIssue, 0)).unwrap(),
        Some(at(Session, 0))
    );
    assert_eq!(
        previous_record(&reader, &reference, &own(), &at(LinkIssue, 0))
            .unwrap_err()
            .code(),
        polylogue_model::Code::StaleCursor
    );
    let mut observed = Vec::new();
    crate::records::reference(&reader, &reference, &with_inherited(), Some(&at(LinkIssue, 0)), &mut |record, _, position| {
        let SelectedRecord::LinkIssue { session, issue } = record else { panic!("issue coordinate resolved another family") };
        assert_eq!(session.to_string(), "test:child");
        assert!(matches!(*issue, polylogue_model::read::ParentIssue::MissingBranchPoint { parent, branch_point: None, .. } if parent.to_string() == "test:missing"));
        observed.push(position);
        Ok(false)
    }).unwrap();
    assert_eq!(observed, [at(LinkIssue, 0)]);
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

/// A session `test:{name}` with two messages, `events` events after them
/// and one fork link to `test:{name}-child`.
fn session_with_events(fixture: &mut WriterArchive, name: &str, event_count: u64) -> ReadTarget {
    use polylogue_model::{
        Event as StoredEvent, IdKind, Link as StoredLink, MessageId, MessageRow, Output,
        TimeQuality,
    };
    let target = SessionId::parse(&format!("test:{name}")).unwrap();
    let child = SessionId::parse(&format!("test:{name}-child")).unwrap();
    let messages = (0..2)
        .map(|ordinal| {
            let mut message = polylogue_store::fixture::writer::message(
                &format!("test:{name}-{ordinal}"),
                name,
                Role::User,
                ordinal + 1,
                vec![Block::Text {
                    text: "record body".into(),
                }],
            );
            message.id = MessageId::parse(&format!("test:{name}-{ordinal}")).unwrap();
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
    let events = (2..2 + event_count)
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
        &format!("{name}-input"),
        "claude-code",
        &format!("/synthetic/{name}.jsonl"),
        Output {
            sessions: vec![
                Session::new(target.clone(), SessionKind::Main),
                Session::new(child.clone(), SessionKind::Main),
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
        2 + event_count,
    );
    ReadTarget::Session(target)
}

/// The original records of a backward walk from `start`, until `wanted`
/// have been visited, and the SQLite steps the walk ran, in thousands.
fn walk_back(
    pool: &polylogue_store::ReadPool,
    target: &ReadTarget,
    start: Option<&ReadRecordLocator>,
    wanted: usize,
) -> (
    Vec<(ReadRecordLocator, polylogue_model::bundle::Record)>,
    u64,
) {
    use polylogue_store::read::limit::ReadLimit;
    let limit = ReadLimit::new(std::time::Duration::from_secs(60), Default::default());
    let records = limit.scope(|| {
        let reader = pool.reader().unwrap();
        let mut records = Vec::new();
        let finished =
            crate::records::backward(&reader, target, &own(), start, &mut |record, _, at| {
                if let SelectedRecord::Original(record) = record {
                    records.push((at, *record));
                }
                Ok(records.len() < wanted)
            })
            .unwrap();
        assert!(finished.is_some());
        records
    });
    (records, limit.sqlite_steps() / 1000)
}

#[test]
fn a_backward_walk_reads_the_forward_records_reversed_in_linear_work() {
    let mut fixture = WriterArchive::new();
    let small = session_with_events(&mut fixture, "small", 200);
    let large = session_with_events(&mut fixture, "large", 1_600);
    fixture.writer.summarize().unwrap();
    let pool = polylogue_store::ReadPool::open(&fixture.archive).unwrap();
    let reader = pool.reader().unwrap();
    for target in [&small, &large] {
        let mut forward: Vec<_> = forward_records(&reader, target)
            .into_iter()
            .filter_map(|(at, record)| match record {
                SelectedRecord::Original(record) => Some((at, *record)),
                SelectedRecord::LinkIssue { .. } => None,
            })
            .collect();
        forward.reverse();
        let (backward, _) = walk_back(&pool, target, None, usize::MAX);
        assert_eq!(backward, forward);
        // From the middle of the events, the rest of the order before it.
        let middle = forward.len() / 2;
        let (rest, _) = walk_back(&pool, target, Some(&forward[middle].0), usize::MAX);
        assert_eq!(rest, forward[middle..]);
    }
    // Reaching the last message passes every event and link once.
    // Eight times the events, so linear work is about eight times the
    // steps and work growing with their square about sixty-four.
    let (_, small_steps) = walk_back(&pool, &small, None, 204);
    let (_, large_steps) = walk_back(&pool, &large, None, 1_604);
    assert!(
        large_steps <= 12 * small_steps,
        "1,600 events took {large_steps} thousand SQLite steps, 200 took {small_steps} thousand"
    );
}
