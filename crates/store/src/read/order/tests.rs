use super::*;
use crate::fixture::steps;
use crate::fixture::writer::{WriterArchive, message_in};
use polylogue_model::{Block, Role, Session, SessionKind};

/// A session (full ID) of assistant messages `ids`, each saying "body".
fn written(fixture: &mut WriterArchive, session: &str, ids: &[&str]) {
    fixture.write_session(
        Session::new(SessionId::parse(session).unwrap(), SessionKind::Main),
        ids.iter()
            .map(|id| {
                message_in(
                    session,
                    id,
                    Role::Assistant,
                    0,
                    vec![Block::Text {
                        text: "body".into(),
                    }],
                )
            })
            .collect(),
    );
}

#[test]
fn message_session_lookup_never_hydrates_the_endpoint_body() {
    let mut fixture = WriterArchive::new();
    written(
        &mut fixture,
        "codex:opaque:session",
        &["codex:unrelated:message"],
    );
    let message =
        fixture.rows("SELECT pk FROM message WHERE id='codex:unrelated:message'")[0]["pk"]
            .as_i64()
            .unwrap();
    let connection =
        crate::archive::open_write(&fixture.archive.index_db(), crate::archive::cache::SETUP)
            .unwrap();
    crate::content::poison_bodies(&connection, "block", "message_pk=?1", [message]).unwrap();
    drop(connection);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let id = MessageId::parse("codex:unrelated:message").unwrap();
    assert_eq!(
        reader.message_session(&id).unwrap(),
        Some(SessionId::parse("codex:opaque:session").unwrap())
    );
    assert_eq!(
        reader
            .message_session(&MessageId::parse("codex:absent").unwrap())
            .unwrap(),
        None
    );
}

#[test]
fn message_ordinal_seek_uses_stored_physical_order() {
    let mut fixture = WriterArchive::new();
    written(
        &mut fixture,
        "codex:ordinal",
        &["codex:z", "codex:a", "codex:m"],
    );
    let session = fixture.session_pk("codex:ordinal");
    let connection =
        crate::archive::open_write(&fixture.archive.index_db(), crate::archive::cache::SETUP)
            .unwrap();
    crate::content::poison_bodies(&connection, "block", "session_pk=?1", [session]).unwrap();
    drop(connection);
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let selected = reader
        .select_messages(&SessionId::parse("codex:ordinal").unwrap(), false)
        .unwrap();
    for (ordinal, id) in ["codex:z", "codex:a", "codex:m"].into_iter().enumerate() {
        let expected = selected
            .locate(&MessageId::parse(id).unwrap())
            .unwrap()
            .unwrap();
        let located = selected.locate_ordinal(ordinal as u64).unwrap().unwrap();
        assert_eq!(located, expected);
        assert_eq!(
            reader
                .message_order(&MessageId::parse(id).unwrap())
                .unwrap(),
            Some(ordinal as u64)
        );
    }
    assert_eq!(selected.locate_ordinal(3).unwrap(), None);
    assert_eq!(selected.locate_ordinal(u64::MAX).unwrap(), None);
    assert!(
        reader
            .messages(&SessionId::parse("codex:ordinal").unwrap(), false)
            .is_err()
    );
}

#[test]
fn message_ordinal_is_the_count_before_it_and_costs_the_same_in_any_session() {
    let mut fixture = WriterArchive::new();
    let small: Vec<String> = (0..4).map(|n| format!("codex:small-{n:04}")).collect();
    // IDs out of time order, so reading order is not ID order.
    let large: Vec<String> = (0..1_200)
        .map(|n| format!("codex:large-{:04}", (n * 7919) % 1_200))
        .collect();
    for (session, ids) in [("codex:small", &small), ("codex:large", &large)] {
        fixture.write_session(
            Session::new(SessionId::parse(session).unwrap(), SessionKind::Main),
            ids.iter()
                .enumerate()
                .map(|(at, id)| {
                    message_in(
                        session,
                        id,
                        if at % 2 == 0 {
                            Role::User
                        } else {
                            Role::Assistant
                        },
                        1_000 + at as i64,
                        vec![Block::Text {
                            text: format!("body {at}"),
                        }],
                    )
                })
                .collect(),
        );
    }
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let sampled = large.iter().enumerate().step_by(97);
    for (order, id) in small.iter().enumerate().chain(sampled) {
        assert_eq!(
            reader
                .message_order(&MessageId::parse(id).unwrap())
                .unwrap(),
            Some(order as u64),
            "{id}"
        );
    }
    assert_eq!(
        reader
            .message_order(&MessageId::parse("codex:absent").unwrap())
            .unwrap(),
        None
    );
    let conn = reader.conn().unwrap();
    let last = |ids: &[String]| MessageId::parse(ids.last().unwrap()).unwrap();
    let (order, small_steps) = steps(conn, |_| reader.message_order(&last(&small)).unwrap());
    assert_eq!(order, Some(3));
    let (order, large_steps) = steps(conn, |_| reader.message_order(&last(&large)).unwrap());
    assert_eq!(order, Some(1_199));
    assert!(
        large_steps <= small_steps + 200,
        "the last of 1,200 messages took {large_steps} steps, of 4 {small_steps}"
    );
}
