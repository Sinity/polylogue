use super::*;
use crate::StoreError;
use crate::{
    ReadPool,
    fixture::writer::{WriterArchive, link},
};
use polylogue_model::{Event, LinkKind, Output, Session, SessionKind};

/// A notice of `session` (full ID) at `at` ms.
fn notice(session: &str, at: i64) -> Event {
    Event {
        session: Some(SessionId::parse(session).unwrap()),
        kind: "notice".into(),
        at: polylogue_model::Timestamp::from_unix_ms(at),
        at_quality: polylogue_model::TimeQuality::Intrinsic,
        at_precision: Some(polylogue_model::Precision::Instant),
        at_until: None,
        after: None,
        range: None,
        data: serde_json::Value::Null,
    }
}
use rusqlite::hooks::{AuthAction, AuthContext, Authorization};

#[test]
fn physical_family_counts_match_membership_without_reading_payload_columns() {
    let mut fixture = WriterArchive::new();
    for (id, events, links) in [
        ("test:other", vec![notice("test:other", 1)], vec![]),
        (
            "test:target",
            vec![notice("test:target", 1), notice("test:target", 2)],
            vec![link(LinkKind::Fork, "test:other", "test:target")],
        ),
        (
            "test:child",
            vec![],
            vec![
                link(LinkKind::Fork, "test:target", "test:child"),
                link(LinkKind::Fork, "test:other", "test:child"),
            ],
        ),
        ("test:empty", vec![], vec![]),
    ] {
        let records = events.len() as u64 + 1;
        fixture.write_output(
            &format!("input-{id}"),
            "claude-code",
            &format!("/p/{id}"),
            Output {
                sessions: vec![Session::new(
                    SessionId::parse(id).unwrap(),
                    SessionKind::Main,
                )],
                events: events.into_iter().map(Into::into).collect(),
                links,
                ..Output::default()
            },
            records,
        );
    }
    let pool = ReadPool::open(&fixture.archive).unwrap();
    let reader = pool.reader().unwrap();
    reader
        .conn()
        .unwrap()
        .authorizer(Some(|context: AuthContext<'_>| {
            if matches!(
                context.action,
                AuthAction::Read {
                    table_name: "event",
                    column_name: "data" | "fields"
                } | AuthAction::Read {
                    table_name: "session_link",
                    column_name: "evidence"
                }
            ) {
                Authorization::Deny
            } else {
                Authorization::Allow
            }
        }))
        .unwrap();
    assert_eq!(
        reader
            .physical_record_counts(&SessionId::parse("test:target").unwrap())
            .unwrap(),
        Some(PhysicalRecordCounts {
            events: 2,
            links: 2
        })
    );
    assert_eq!(
        reader
            .physical_record_counts(&SessionId::parse("test:empty").unwrap())
            .unwrap(),
        Some(PhysicalRecordCounts {
            events: 0,
            links: 0
        })
    );
    assert_eq!(
        reader
            .physical_record_counts(&SessionId::parse("test:absent").unwrap())
            .unwrap(),
        None
    );
    assert!(
        reader
            .visit_links(&SessionId::parse("test:target").unwrap(), 0, |_| {
                std::ops::ControlFlow::Break(())
            })
            .is_err()
    );
    fixture.archive.state.scope.begin_reset().unwrap();
    assert!(matches!(
        reader.physical_record_counts(&SessionId::parse("test:target").unwrap()),
        Err(StoreError::ScopeChanged)
    ));
    fixture.archive.state.scope.finish_reset();
}
