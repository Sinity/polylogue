use super::*;
use crate::fixture::{
    authored::operator_request,
    writer::{WriterArchive, event, message_in},
};
use polylogue_model::user::{Delivery, UserWrite};

#[test]
fn pending_notices_are_selected_by_directory_scope_and_acknowledgement() {
    let archive = WriterArchive::new();
    let deliver = |id: &str, cwd: Option<&str>| {
        archive
            .writer
            .archive()
            .user(operator_request(
                id.into(),
                UserWrite::Deliver(Delivery {
                    recipient_kind: "operator".into(),
                    recipient_id: None,
                    sender: polylogue_model::DeliverySender::Signal,
                    event: polylogue_model::DeliveryEvent::Signal,
                    cwd: cwd.map(str::to_owned),
                    text: format!("{id} {}", "body".repeat(10000)),
                    refs: vec![],
                    left_out: vec![],
                    read_position: None,
                    channel: None,
                    control: None,
                    chat: None,
                }),
            ))
            .unwrap();
    };
    deliver("old-pending", Some("/work/proj/child"));
    deliver("sibling", Some("/work/project"));
    deliver("acknowledged", Some("/work/proj"));
    deliver("unknown-scope", None);
    archive
        .writer
        .archive()
        .user(operator_request(
            "ack-old".into(),
            UserWrite::DeliveryEvent {
                delivery: "acknowledged".into(),
                outcome: polylogue_model::DeliveryOutcome::Delivered,
                channel: None,
                reason: None,
                detail: None,
            },
        ))
        .unwrap();
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let (candidates, inspect_count) = reader
        .pending_notice_candidates(&["/work/proj".into()], None)
        .unwrap();
    assert_eq!(inspect_count, 1);
    assert_eq!(
        candidates
            .iter()
            .map(|candidate| candidate.id.as_str())
            .collect::<Vec<_>>(),
        ["old-pending"]
    );
    for (directory, expected) in [
        ("/work/proj/", vec!["old-pending"]),
        ("/", vec!["old-pending", "sibling"]),
    ] {
        let (scoped, _) = reader
            .pending_notice_candidates(&[directory.into()], None)
            .unwrap();
        let mut ids: Vec<_> = scoped.iter().map(|row| row.id.as_str()).collect();
        ids.sort();
        assert_eq!(ids, expected);
    }
    assert_eq!(candidates[0].at, Timestamp::from_unix_ms(1).unwrap());
    assert_eq!(
        reader.delivery(&candidates[0].id).unwrap().unwrap().1,
        format!("old-pending {}", "body".repeat(10000))
    );
}

#[test]
fn latest_request_keeps_unknown_authorship_and_skips_injection_commands_and_old_branches() {
    use polylogue_model::{Block, MessageId, PromptKind, Role, Session, SessionId, SessionKind};
    // human -> unknown-user -> injected -> command is the active path, its
    // leaf marked; `branch` is an abandoned sibling of `command`.
    let mut fixture = WriterArchive::new();
    let session = "codex:requests";
    let messages = [
        (
            "codex:human",
            None,
            Some(PromptKind::Prose),
            "original human text",
        ),
        (
            "codex:unknown-user",
            Some("codex:human"),
            // A user message whose source says nothing of who wrote it.
            None,
            "current observed user text\nPreserve these spaces.  ",
        ),
        (
            "codex:injected",
            Some("codex:unknown-user"),
            Some(PromptKind::Harness),
            "injected context is not a request",
        ),
        (
            "codex:branch",
            Some("codex:injected"),
            Some(PromptKind::Prose),
            "off-branch request is not current",
        ),
        (
            "codex:command",
            Some("codex:injected"),
            Some(PromptKind::Command),
            "/an-observed-command",
        ),
    ]
    .into_iter()
    .map(|(id, parent, kind, text)| {
        let mut m = message_in(
            session,
            id,
            Role::User,
            1_000,
            vec![Block::Text { text: text.into() }],
        );
        m.prompt_kind = kind;
        m.parent = parent.map(|p| MessageId::parse(p).unwrap());
        m
    })
    .collect();
    fixture.events = vec![event(session, "active_leaf", 2_000, Some("codex:command"))];
    fixture.write_session(
        Session::new(SessionId::parse(session).unwrap(), SessionKind::Main),
        messages,
    );
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let prompt = reader.latest_prompt("codex:requests").unwrap().unwrap();
    assert_eq!(prompt.message_id, "codex:unknown-user");
    assert_eq!(prompt.written_by, "unknown");
    assert_eq!(
        prompt.text,
        "current observed user text\nPreserve these spaces.  "
    );
    drop(reader);
    let hidden = fixture.note("hidden", None, None, "session:codex:requests");
    assert!(
        pool.reader()
            .unwrap()
            .latest_prompt(session)
            .unwrap()
            .is_none()
    );
    fixture
        .user(UserWrite::WithdrawAnnotations {
            targets: vec![
                polylogue_model::Reference::parse(&format!("annotation:{hidden}@{hidden}"))
                    .unwrap(),
            ],
            reason: None,
        })
        .unwrap();
    assert_eq!(
        pool.reader()
            .unwrap()
            .latest_prompt(session)
            .unwrap()
            .unwrap()
            .message_id,
        prompt.message_id
    );
}

#[test]
fn open_items_are_worded_once_in_flag_order() {
    let open = OpenItems {
        unanswered_prompt: true,
        open_tool_call: true,
        todo: Some("write docs".into()),
        waiting_on: Some("permission".into()),
    };
    assert_eq!(
        open.phrases(),
        [
            "the last prompt has no answer",
            "a tool call never finished",
            "todo in progress: write docs",
            "waiting on permission"
        ]
    );
    assert!(OpenItems::default().phrases().is_empty());
}

/// A stored delivery whose sender or event is outside its closed set is
/// refused as unreadable stored data, never read as a free string.
#[test]
fn delivery_sender_and_event_refuse_unknown_values() {
    let archive = WriterArchive::new();
    archive
        .writer
        .archive()
        .user(operator_request(
            "to-session".into(),
            UserWrite::Deliver(Delivery {
                recipient_kind: "session".into(),
                recipient_id: Some("claude-code:s1".into()),
                sender: polylogue_model::DeliverySender::Send,
                event: polylogue_model::DeliveryEvent::Message,
                cwd: None,
                text: "hello".into(),
                refs: vec![],
                left_out: vec![],
                read_position: None,
                channel: None,
                control: None,
                chat: None,
            }),
        ))
        .unwrap();
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let row = pool
        .reader()
        .unwrap()
        .deliveries_to("claude-code:s1")
        .unwrap();
    assert_eq!(row[0].sender, polylogue_model::DeliverySender::Send);
    assert_eq!(row[0].event, polylogue_model::DeliveryEvent::Message);
    let register = rusqlite::Connection::open_in_memory().unwrap();
    crate::source::attach_writable(
        &register,
        &archive.archive.paths,
        crate::source::ArchiveSchema::Authored,
    )
    .unwrap();
    for (column, value) in [("sender", "pager"), ("event", "takeover")] {
        register
            .execute(
                "UPDATE authored.delivery SET sender='send', event='message' WHERE id='to-session'",
                [],
            )
            .unwrap();
        register
            .execute(
                &format!("UPDATE authored.delivery SET {column}=?1 WHERE id='to-session'"),
                [value],
            )
            .unwrap();
        let error = pool
            .reader()
            .unwrap()
            .deliveries_to("claude-code:s1")
            .unwrap_err();
        assert!(
            matches!(error, crate::StoreError::StoredValue { .. }),
            "{column}: {error:?}"
        );
    }
}

/// A delivery keeps the read position its content was prepared at, in its
/// row and in its recorded request and effect; one written without it reads
/// as unknown.
#[test]
fn a_delivery_keeps_the_read_position_it_was_prepared_at() {
    let archive = WriterArchive::new();
    let deliver = |id: &str, read_position| {
        archive
            .writer
            .archive()
            .user(operator_request(
                id.into(),
                UserWrite::Deliver(Delivery {
                    recipient_kind: "session".into(),
                    recipient_id: Some("claude-code:s1".into()),
                    sender: polylogue_model::DeliverySender::Hook,
                    event: polylogue_model::DeliveryEvent::SessionStart,
                    cwd: None,
                    text: "brief".into(),
                    refs: vec![],
                    left_out: vec![],
                    read_position,
                    channel: None,
                    control: None,
                    chat: None,
                }),
            ))
            .unwrap();
    };
    let prepared = polylogue_model::ReadPosition {
        index_instance: "synthetic".into(),
        index: 2,
        inputs: 3,
        authored: 5,
        queries: 1,
    };
    deliver("prepared", Some(prepared.clone()));
    deliver("unrecorded", None);
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let reader = pool.reader().unwrap();
    let rows = reader.deliveries_to("claude-code:s1").unwrap();
    let position = |id: &str| {
        rows.iter()
            .find(|row| row.id == id)
            .unwrap()
            .read_position
            .clone()
    };
    assert_eq!(
        (position("prepared"), position("unrecorded")),
        (Some(prepared.clone()), None)
    );
    let conn = reader.conn().unwrap();
    let stored = crate::authored_records::stored_request(conn, "prepared")
        .unwrap()
        .unwrap();
    let UserWrite::Deliver(delivery) = &stored.request.write else {
        panic!("a delivery")
    };
    assert_eq!(delivery.read_position.as_ref(), Some(&prepared));
    assert_eq!(
        stored.effect.deliveries[0].delivery.prepared.read_position,
        Some(prepared)
    );
}

#[test]
fn last_answer_skips_blank_model_text_and_reads_back_only_that_far() {
    use polylogue_model::{Block, Role, SessionId};
    let mut archive = WriterArchive::new();
    let text = |text: &str| vec![Block::Text { text: text.into() }];
    for (session, earlier) in [("short", 2), ("long", 1_200)] {
        let id = format!("claude-code:{session}");
        let mut messages: Vec<_> = (0..earlier)
            .map(|n| {
                message_in(
                    &id,
                    &format!("{id}-{n}"),
                    Role::Assistant,
                    1_000 + n,
                    text("old"),
                )
            })
            .collect();
        messages.push(message_in(
            &id,
            &format!("{id}-answer"),
            Role::Assistant,
            5_000,
            text("the answer"),
        ));
        messages.push(message_in(
            &id,
            &format!("{id}-blank"),
            Role::Assistant,
            5_001,
            text("  \n"),
        ));
        messages.push(message_in(
            &id,
            &format!("{id}-prompt"),
            Role::User,
            5_002,
            text("thanks"),
        ));
        archive.write(session, messages);
    }
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let answer = |session: &str| {
        let id = SessionId::parse(session).unwrap();
        crate::fixture::steps(reader.conn().unwrap(), |_| {
            let pk = reader.session_pk(&id).unwrap().unwrap();
            reader
                .last_answer_of(pk.0)
                .unwrap()
                .map(|answer| answer.text)
        })
    };
    let (short, short_steps) = answer("claude-code:short");
    let (long, long_steps) = answer("claude-code:long");
    assert_eq!(short.as_deref(), Some("the answer"));
    assert_eq!(long.as_deref(), Some("the answer"));
    assert!(
        long_steps <= short_steps + 100,
        "{long_steps} SQLite steps after 1,200 earlier messages, {short_steps} after 2"
    );
    assert_eq!(
        reader
            .session_summary(&SessionId::parse("claude-code:absent").unwrap())
            .unwrap(),
        None
    );
}

/// Every read of deliveries that feeds an act or a brief sees only those
/// accepted here: the same deliveries marked restored (history) are seen by
/// none of them, and by the history reads still.
#[test]
fn reads_that_feed_acts_and_briefs_see_only_deliveries_accepted_here() {
    use polylogue_model::{DeliveryEvent as E, DeliverySender as S};
    let archive = WriterArchive::new();
    let deliver = |id: &str, sender: S, event: E, text: &str, refs: Vec<String>| {
        archive
            .writer
            .archive()
            .user(operator_request(
                id.into(),
                UserWrite::Deliver(Delivery {
                    recipient_kind: "session".into(),
                    recipient_id: Some("claude-code:s1".into()),
                    sender,
                    event,
                    cwd: Some("/work/proj".into()),
                    text: text.into(),
                    refs,
                    left_out: vec![],
                    read_position: None,
                    channel: Some(polylogue_model::live::channel::Channel::Hook),
                    control: (event == E::Control).then(|| {
                        polylogue_model::delivery::Control::Answer {
                            request: "request:claude-code:s1#1".into(),
                            approve: true,
                            text: None,
                            standing: true,
                            tool: Some("Bash".into()),
                            input: serde_json::json!({}),
                        }
                    }),
                    chat: None,
                }),
            ))
            .unwrap();
    };
    deliver("message", S::Send, E::Message, "hello", vec![]);
    deliver("notice", S::Signal, E::Notice, "a notice", vec![]);
    deliver("answer", S::Act, E::Control, "", vec![]);
    deliver(
        "start",
        S::Act,
        E::FirstTurn,
        "delivery:start\nreview",
        vec!["role:reviewer".into()],
    );
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let seen = || {
        let reader = pool.reader().unwrap();
        (
            archive
                .writer
                .archive()
                .pending_mail(false, None)
                .unwrap()
                .len(),
            reader.sessions_started_with("role:reviewer").unwrap().len(),
            reader
                .pending_notice_candidates(&["/work/proj".into()], Some("claude-code:s1"))
                .unwrap()
                .0
                .len(),
        )
    };
    assert_eq!(seen(), (2, 1, 1));
    let register = rusqlite::Connection::open_in_memory().unwrap();
    crate::source::attach_writable(
        &register,
        &archive.archive.paths,
        crate::source::ArchiveSchema::Authored,
    )
    .unwrap();
    register
        .execute("UPDATE authored.delivery SET execution='historical'", [])
        .unwrap();
    assert_eq!(seen(), (0, 0, 0));
    assert_eq!(
        pool.reader()
            .unwrap()
            .deliveries_to("claude-code:s1")
            .unwrap()
            .len(),
        4,
        "history reads still list them"
    );
}

/// A previous answer whose send is uncertain prevents another send. A
/// later answer known to have failed to reach the recipient does not, and
/// restored history never supplies a live answer.
#[test]
fn earlier_answer_uses_the_deciding_outcome_of_live_deliveries() {
    use polylogue_model::{DeliveryEvent, DeliveryOutcome, DeliverySender, delivery::Control};

    let archive = WriterArchive::new();
    let writer = archive.writer.archive();
    let session = "claude-code:s1";
    let request = "request:claude-code:s1#1";
    let deliver = |id: &str, standing| {
        writer
            .user(operator_request(
                id.into(),
                UserWrite::Deliver(Delivery {
                    recipient_kind: "session".into(),
                    recipient_id: Some(session.into()),
                    sender: DeliverySender::Act,
                    event: DeliveryEvent::Control,
                    cwd: None,
                    text: String::new(),
                    refs: vec![],
                    left_out: vec![],
                    read_position: None,
                    channel: None,
                    control: Some(Control::Answer {
                        request: request.into(),
                        approve: false,
                        text: None,
                        standing,
                        tool: None,
                        input: serde_json::Value::Null,
                    }),
                    chat: None,
                }),
            ))
            .unwrap();
    };
    let record = |id: &str, outcome| {
        writer
            .user(operator_request(
                format!("{id}-outcome"),
                UserWrite::DeliveryEvent {
                    delivery: id.into(),
                    outcome,
                    channel: None,
                    reason: None,
                    detail: None,
                },
            ))
            .unwrap();
    };
    let pool = crate::ReadPool::open(&archive.archive).unwrap();
    let selected = || {
        earlier_answer(
            pool.reader().unwrap().conn().unwrap(),
            session,
            request,
            false,
        )
        .unwrap()
    };

    deliver("uncertain", false);
    record("uncertain", DeliveryOutcome::Unknown);
    deliver("not-sent", false);
    record("not-sent", DeliveryOutcome::NotSent);
    deliver("standing", true);
    assert_eq!(selected().as_deref(), Some("uncertain"));

    deliver("prepared", false);
    assert_eq!(selected().as_deref(), Some("prepared"));

    let register = rusqlite::Connection::open_in_memory().unwrap();
    crate::source::attach_writable(
        &register,
        &archive.archive.paths,
        crate::source::ArchiveSchema::Authored,
    )
    .unwrap();
    register
        .execute(
            "UPDATE authored.delivery SET execution='historical' WHERE id IN ('uncertain','prepared')",
            [],
        )
        .unwrap();
    assert_eq!(selected(), None);
}

/// The last answer is the one the session's active path ends with, as the
/// last prompt is: a later answer on an abandoned branch is not it. Before
/// both read the shown-message rule, the answer read every branch.
#[test]
fn the_last_answer_is_on_the_active_path() {
    use polylogue_model::{Block, MessageId, Role, Session, SessionId, SessionKind};
    let mut fixture = WriterArchive::new();
    let session = "claude-code:branches";
    let messages = [
        ("claude-code:ask", None, Role::User, 1_000, "the question"),
        (
            "claude-code:kept",
            Some("claude-code:ask"),
            Role::Assistant,
            1_001,
            "the answer kept",
        ),
        (
            "claude-code:abandoned",
            Some("claude-code:ask"),
            Role::Assistant,
            1_002,
            "an answer on an abandoned branch",
        ),
    ]
    .into_iter()
    .map(|(id, parent, role, at, text)| {
        let mut m = message_in(
            session,
            id,
            role,
            at,
            vec![Block::Text { text: text.into() }],
        );
        m.parent = parent.map(|p| MessageId::parse(p).unwrap());
        m
    })
    .collect();
    fixture.events = vec![event(
        session,
        "active_leaf",
        2_000,
        Some("claude-code:kept"),
    )];
    fixture.write_session(
        Session::new(SessionId::parse(session).unwrap(), SessionKind::Main),
        messages,
    );
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        reader
            .last_answer_of(
                reader
                    .session_pk(&SessionId::parse(session).unwrap())
                    .unwrap()
                    .unwrap()
                    .0
            )
            .unwrap()
            .map(|answer| answer.text)
            .as_deref(),
        Some("the answer kept")
    );
}

/// The turns next to a message are the nearest prose on each side in
/// session order: tool results, commands and harness notices between them
/// are passed over, and the prompt before an agent's message is the last
/// one a person submitted.
#[test]
fn neighbouring_passages_pass_over_what_is_not_prose() {
    use polylogue_model::{Block, PromptKind, Role};
    let mut archive = WriterArchive::new();
    let text = |text: &str| vec![Block::Text { text: text.into() }];
    let mut command = message_in(
        "test:s1",
        "test:command",
        Role::User,
        3_000,
        text("/compact"),
    );
    command.prompt_kind = Some(PromptKind::Command);
    let mut notice = message_in(
        "test:s1",
        "test:notice",
        Role::User,
        5_000,
        text("<task-notification>done</task-notification>"),
    );
    notice.prompt_kind = Some(PromptKind::Harness);
    archive.write_session(
        polylogue_model::Session::new(
            polylogue_model::SessionId::parse("test:s1").unwrap(),
            polylogue_model::SessionKind::Main,
        ),
        vec![
            message_in(
                "test:s1",
                "test:prompt",
                Role::User,
                1_000,
                text("build the index"),
            ),
            message_in(
                "test:s1",
                "test:reply",
                Role::Assistant,
                2_000,
                text("Building it now."),
            ),
            command,
            message_in(
                "test:s1",
                "test:result",
                Role::User,
                4_000,
                vec![crate::fixture::writer::result_block(
                    "call-1",
                    polylogue_model::ToolOutcome::Ok,
                    "ok",
                )],
            ),
            notice,
            message_in(
                "test:s1",
                "test:done",
                Role::Assistant,
                6_000,
                text("The index is built."),
            ),
        ],
    );
    let pool = archive.reads().unwrap();
    let reader = pool.reader().unwrap();
    let near = |message: &str, which| {
        reader
            .neighbouring_passage(message, which)
            .unwrap()
            .map(Rc::unwrap_or_clone)
            .map(|p| (p.message, p.written_by, p.text))
    };
    let found = |message: &str, written_by: &str, text: &str| {
        Some((message.to_owned(), written_by.to_owned(), text.to_owned()))
    };
    assert_eq!(
        near("test:done", Neighbour::Before),
        found("test:reply", "model", "Building it now.")
    );
    assert_eq!(
        near("test:done", Neighbour::PromptBefore),
        found("test:prompt", "human", "build the index")
    );
    assert_eq!(
        near("test:reply", Neighbour::After),
        found("test:done", "model", "The index is built.")
    );
    assert_eq!(near("test:prompt", Neighbour::Before), None);
    assert_eq!(near("test:done", Neighbour::After), None);
    let whole = reader.passage("test:reply").unwrap().unwrap();
    assert_eq!(
        (
            whole.session.as_str(),
            whole.role.as_str(),
            whole.text.as_str()
        ),
        ("test:s1", "assistant", "Building it now.")
    );
    assert_eq!(reader.passage("test:absent").unwrap(), None);
    let same = reader
        .neighbouring_passage("test:done", Neighbour::Before)
        .unwrap()
        .unwrap();
    assert!(Rc::ptr_eq(&whole, &same));
    reader.restart().unwrap();
    let fresh = reader.passage("test:reply").unwrap().unwrap();
    assert_eq!(whole, fresh);
    assert!(!Rc::ptr_eq(&whole, &fresh));
}

/// The whole batch rolls back on failure. A later close covers only
/// its snapshot, and a lost claim reply cannot spend newer work.
#[test]
fn mailbox_rollback_close_and_replayed_claim() {
    use crate::user_writes::{MailRequest, Mailbox};
    use polylogue_model::{SessionId, delivery::NotSentReason, live::channel::Channel};
    let archive = WriterArchive::new();
    let writer = archive.writer.archive();
    let session = SessionId::parse("claude-code:receiver").unwrap();
    let deliver = |id: &str, channel| {
        let mut request = operator_request(
            id.into(),
            UserWrite::Deliver(Delivery {
                recipient_kind: "session".into(),
                recipient_id: Some(session.to_string()),
                sender: polylogue_model::DeliverySender::Send,
                event: polylogue_model::DeliveryEvent::Message,
                cwd: None,
                text: format!("body {id}"),
                refs: vec![],
                left_out: vec![],
                read_position: None,
                channel,
                control: None,
                chat: None,
            }),
        );
        request.at = polylogue_model::Timestamp::from_unix_ms(10).unwrap();
        writer.user(request).unwrap();
    };
    let take = |id: &str, action| {
        let mut request = operator_request(id.into(), UserWrite::MarkSeen { marks: vec![] })
            .map_write(|_| MailRequest {
                session: session.clone(),
                action,
            });
        request.authorship.via = polylogue_model::authorship::Channel::Hook;
        writer.consume(request, None)
    };
    let mail = || Mailbox::Mail {
        anchor: None,
        unanswered: vec![],
    };
    deliver("b", Some(Channel::Hook));
    deliver("a", Some(Channel::Hook));
    deliver("declined", None);
    deliver("resume", Some(Channel::Resume));
    deliver("direct", Some(Channel::Inbox));
    crate::fault::arm(
        "write.before_publication",
        "mailbox-rollback",
        crate::fault::Action::Fail,
        0,
        1,
    );
    assert!(take("mailbox-rollback", mail()).is_err());
    for id in ["a", "b"] {
        assert!(writer.delivery_events(id).unwrap().is_empty());
    }
    deliver("c", Some(Channel::Hook));
    let closed = take(
        "close",
        Mailbox::Close {
            expected: vec!["b".into(), "resume".into()],
            reason: NotSentReason::SessionMissing,
        },
    )
    .unwrap();
    assert_eq!(closed.changed, ["b"]);
    assert!(closed.still_pending);
    assert_eq!(
        take("lost", mail()).unwrap().mail,
        [("a".into(), "body a".into()), ("c".into(), "body c".into())]
    );
    deliver("later", Some(Channel::Hook));
    assert!(take("lost", mail()).is_err());
    assert_eq!(take("fresh", mail()).unwrap().changed, ["later"]);
    assert!(
        take(
            "late-close",
            Mailbox::Close {
                expected: vec!["a".into()],
                reason: NotSentReason::SessionMissing
            }
        )
        .unwrap()
        .changed
        .is_empty()
    );
    for id in ["declined", "resume", "direct"] {
        assert!(writer.delivery_events(id).unwrap().is_empty());
    }
}

#[test]
fn prompts_exclude_duplicates_and_off_path() {
    use polylogue_model::{Block, MessageId, PromptKind, Role, Session, SessionId, SessionKind};
    // first -> copy -> last is the active path; `copy` is then marked a
    // captured duplicate of `first`, and `branch` is an abandoned sibling
    // of `last`.
    let mut fixture = WriterArchive::new();
    let session = "codex:prompts";
    let messages = [
        ("codex:first", None, "first request"),
        ("codex:copy", Some("codex:first"), "first request"),
        ("codex:branch", Some("codex:copy"), "abandoned request"),
        ("codex:last", Some("codex:copy"), "last request"),
    ]
    .into_iter()
    .map(|(id, parent, text)| {
        let mut m = message_in(
            session,
            id,
            Role::User,
            1_000,
            vec![Block::Text { text: text.into() }],
        );
        m.prompt_kind = Some(PromptKind::Prose);
        m.parent = parent.map(|p| MessageId::parse(p).unwrap());
        m
    })
    .collect();
    fixture.events = vec![event(session, "active_leaf", 2_000, Some("codex:last"))];
    fixture.write_session(
        Session::new(SessionId::parse(session).unwrap(), SessionKind::Main),
        messages,
    );
    crate::archive::open_write(&fixture.archive.index_db(), 64)
        .unwrap()
        .execute_batch(
            "UPDATE message SET duplicate_of='codex:first',duplicate_reason='capture' WHERE id='codex:copy'",
        )
        .unwrap();
    let pool = fixture.reads().unwrap();
    let reader = pool.reader().unwrap();
    let prompts = reader.prompts(session).unwrap();
    let ids: Vec<_> = prompts.iter().map(|p| p.message_id.as_str()).collect();
    assert_eq!(ids, ["codex:first", "codex:last"]);
    assert_eq!(
        reader.latest_prompt(session).unwrap().unwrap().message_id,
        "codex:last"
    );
}

#[test]
fn finding_a_prompt_skips_long_runs_of_model_responses() {
    use crate::fixture::writer::{message, prose};
    use polylogue_model::{PromptKind, Role};
    let mut f = WriterArchive::new();
    let mut messages = prose("s", 0, 0, "question");
    for i in 1..=512 {
        messages.push(message(&format!("r{i}"), "s", Role::Assistant, i, vec![]));
    }
    let mut delegated = prose("s", 1, 513, "model instructions");
    delegated[0].prompt_kind = Some(PromptKind::Model);
    messages.extend(delegated);
    messages.push(message("last", "s", Role::Assistant, 514, vec![]));
    f.write("s", messages);
    let pool = f.reads().unwrap();
    let r = pool.reader().unwrap();
    let lookup = |id| {
        crate::fixture::steps(r.conn().unwrap(), |_| {
            r.neighbouring_passage(id, Neighbour::PromptBefore)
                .unwrap()
                .unwrap()
                .message
                .clone()
        })
    };
    let (first, close) = lookup("claude-code:s-r1");
    let (last, far) = lookup("claude-code:s-last");
    assert_eq!(first, "claude-code:s-p0");
    assert_eq!(first, last);
    assert!(far < close * 2, "{close} near vs {far} far");
}

#[test]
fn matching_prompts_filters_a_whole_rank_and_counts_each_message_once() {
    use crate::fixture::writer::message;
    use polylogue_model::{Block, Role, SessionId};
    let mut w = WriterArchive::new();
    let text = || Block::Text {
        text: "walrus harbor".into(),
    };
    for name in ["hidden", "outside", "visible"] {
        let messages = (0..64)
            .rev()
            .map(|n| {
                message(
                    &format!("p{n:02}"),
                    name,
                    Role::User,
                    500,
                    vec![text(), text()],
                )
            })
            .chain([message("model", name, Role::Assistant, 600, vec![text()])])
            .collect();
        w.write(name, messages);
    }
    assert!(w.writer.flush().unwrap().errors.is_empty());
    assert!(
        !w.note("hidden", None, None, "session:claude-code:hidden")
            .is_empty()
    );
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    let words = ["walrus".to_owned(), "harbor".to_owned()];
    let excluded = [SessionId::parse("claude-code:outside").unwrap()];
    for limit in [0, 3, 80] {
        let expected = (0..limit.min(64))
            .map(|n| {
                (
                    "claude-code:visible".to_owned(),
                    format!("claude-code:visible-p{n:02}"),
                )
            })
            .collect::<Vec<_>>();
        let got = reader
            .matching_prompts(&words, 2, &excluded, limit)
            .unwrap();
        assert_eq!(got, expected);
    }
}
