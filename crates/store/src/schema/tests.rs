use super::*;
use crate::index::file::ArchiveId;
use rusqlite::Connection;

fn id() -> ArchiveId {
    ArchiveId("0123456789abcdef0123456789abcdef".into())
}

fn attached(dir: &std::path::Path, schema: ArchiveSchema) -> Connection {
    let conn = Connection::open_in_memory().unwrap();
    let path = dir.join(format!("{}.db", schema.name()));
    conn.execute(
        "ATTACH DATABASE ?1 AS ?2",
        rusqlite::params![path.to_str().unwrap(), schema.name()],
    )
    .unwrap();
    conn
}

#[test]
fn every_declared_file_and_group_loads() {
    for file in ARCHIVE_FILES {
        declared_rows(&[file.base]).unwrap();
    }
    let all: Vec<&str> = GROUPS.iter().map(|g| g.sql).collect();
    declared_rows(&all).unwrap();
    Connection::open_in_memory()
        .unwrap()
        .execute_batch(SEARCH)
        .unwrap();
}

/// The text of each `CHECK (…)` constraint in `sql`, parentheses balanced.
fn check_constraints(sql: &str) -> Vec<&str> {
    let mut found = Vec::new();
    let mut from = 0;
    while let Some(at) = sql[from..].find("CHECK (") {
        let start = from + at + "CHECK (".len();
        let mut depth = 1;
        let mut end = start;
        for (offset, c) in sql[start..].char_indices() {
            match c {
                '(' => depth += 1,
                ')' => depth -= 1,
                _ => {}
            }
            if depth == 0 {
                end = start + offset;
                break;
            }
        }
        found.push(&sql[start..end]);
        from = end;
    }
    found
}

#[test]
fn every_table_is_strict_and_no_check_lists_enum_values() {
    let mut sql: Vec<&str> = GROUPS.iter().map(|g| g.sql).collect();
    for file in ARCHIVE_FILES {
        let rows = declared_rows(&[file.base]).unwrap();
        sql.push(file.base);
        for (kind, name, text) in rows {
            if kind == "table" {
                assert!(
                    text.ends_with("STRICT") || text.contains("STRICT,"),
                    "{name}"
                );
            }
        }
    }
    sql.push(SEARCH);
    // Row codecs check the closed sets; a CHECK holds ranges, JSON validity
    // and 0/1 flags, never a list of names.
    for part in sql {
        for check in check_constraints(part) {
            assert!(!check.contains("IN ('"), "{check}");
        }
    }
}

#[test]
fn an_archive_file_is_created_reopened_and_refused_when_newer() {
    let dir = tempfile::tempdir().unwrap();
    let conn = attached(dir.path(), ArchiveSchema::Queries);
    assert_eq!(archive_file::open(&conn, &QUERIES, None, &id()).unwrap(), 2);
    assert_eq!(
        archive_file::open(&conn, &QUERIES, Some(2), &id()).unwrap(),
        2
    );
    conn.pragma_update(Some("queries"), "user_version", 3)
        .unwrap();
    assert!(matches!(
        archive_file::open(&conn, &QUERIES, None, &id()),
        Err(StoreError::NewerSchema {
            found: 3,
            current: 2,
            ..
        })
    ));
}

#[test]
fn an_archive_file_gains_an_addition_and_keeps_its_rows() {
    const BEFORE: ArchiveFile = ArchiveFile {
        additions: &[],
        ..WITH
    };
    const WITH: ArchiveFile = ArchiveFile {
        schema: ArchiveSchema::Queries,
        base: include_str!("queries.sql"),
        additions: &["CREATE TABLE extra (\n  a INTEGER\n) STRICT;"],
        conversions: &[],
    };
    let dir = tempfile::tempdir().unwrap();
    let conn = attached(dir.path(), ArchiveSchema::Queries);
    archive_file::open(&conn, &BEFORE, None, &id()).unwrap();
    conn.execute(
        "INSERT INTO queries.query(hash, normal_form, definition, commit_number) VALUES (?1, '{}', x'00', 1)",
        ["a".repeat(64)],
    )
    .unwrap();
    let error = archive_file::open(&conn, &WITH, Some(2), &id()).unwrap_err();
    assert!(error.to_string().contains("the file is at 1"), "{error}");
    assert_eq!(archive_file::open(&conn, &WITH, Some(1), &id()).unwrap(), 2);
    let kept: i64 = conn
        .query_row("SELECT count(*) FROM queries.query", [], |r| r.get(0))
        .unwrap();
    assert_eq!(kept, 1);
}

/// Before format 8 a long session file could be appended to after a look at
/// its end alone, and nothing said so.
#[test]
fn an_upgraded_archive_marks_long_files_appended_to_in_its_last_day() {
    const BEFORE: ArchiveFile = ArchiveFile {
        additions: INPUTS.additions.split_at(6).0,
        ..INPUTS
    };
    let dir = tempfile::tempdir().unwrap();
    let conn = attached(dir.path(), ArchiveSchema::Inputs);
    archive_file::open(&conn, &BEFORE, None, &id()).unwrap();
    let day = 24 * 3600 * 1000;
    for (input, origin, length, at) in [
        ("recent", "claude-code", 5 << 20, 2 * day),
        ("short", "claude-code", 1 << 20, 2 * day),
        ("old", "claude-code", 5 << 20, day / 2),
        ("rollout", "codex", 5 << 20, 2 * day),
    ] {
        conn.execute(
            "INSERT INTO inputs.input(id, origin) VALUES (?1, ?2)",
            [input, origin],
        )
        .unwrap();
        for (number, kind) in [(1, "first"), (2, "appended"), (3, "appended")] {
            conn.execute(
                "INSERT INTO inputs.revision(input, number, kind, chain, length, seen_at, commit_number)
                 VALUES (?1, ?2, ?3, 1, ?4, ?5, 1)",
                rusqlite::params![input, number, kind, length + number, at],
            )
            .unwrap();
        }
    }
    assert_eq!(
        archive_file::open(&conn, &INPUTS, Some(7), &id()).unwrap(),
        8
    );
    let marked: String = conn
        .query_row(
            "SELECT group_concat(input || number || '=' || compared_length)
             FROM inputs.revision WHERE compared_length IS NOT NULL",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(marked, "recent3=0");
}

#[test]
fn an_archive_file_of_another_archive_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let conn = attached(dir.path(), ArchiveSchema::Inputs);
    archive_file::open(&conn, &INPUTS, None, &id()).unwrap();
    let other = ArchiveId("f".repeat(32));
    assert!(matches!(
        archive_file::open(&conn, &INPUTS, Some(INPUTS.format()), &other),
        Err(StoreError::OtherArchive { database: "inputs" })
    ));
}

#[test]
fn a_changed_rule_recreates_that_group_and_its_dependents_only() {
    let conn = Connection::open_in_memory().unwrap();
    crate::sql_functions::register(&conn).unwrap();
    for group in GROUPS {
        conn.execute_batch(group.sql).unwrap();
    }
    let mut versions: std::collections::BTreeMap<String, GroupIdentity> = GROUPS
        .iter()
        .map(|g| (g.name.to_owned(), identity(g)))
        .collect();
    crate::meta_set(
        &conn,
        "group_versions",
        serde_json::to_string(&versions).unwrap(),
    )
    .unwrap();
    assert_eq!(check_groups(&conn).unwrap(), GroupCheck::Current);
    conn.execute("INSERT INTO input_key(id) VALUES ('kept')", [])
        .unwrap();
    versions.get_mut("summary").unwrap().rule += 1;
    crate::meta_set(
        &conn,
        "group_versions",
        serde_json::to_string(&versions).unwrap(),
    )
    .unwrap();
    assert_eq!(
        check_groups(&conn).unwrap(),
        GroupCheck::Recompute(vec!["summary", "work_indexes"])
    );
    let kept: i64 = conn
        .query_row("SELECT count(*) FROM input_key", [], |r| r.get(0))
        .unwrap();
    assert_eq!(kept, 1);
    assert_eq!(
        crate::meta_get(&conn, "recompute_queue")
            .unwrap()
            .as_deref(),
        Some(r#"["summary"]"#)
    );
}

/// A changed `parse` group starts an empty index: every group but `base`
/// depends on it, and dropping its tables would free most of the index's pages one by one. The open path leaves the file as
/// it was, every row and identity in place.
#[test]
fn a_changed_parse_group_starts_the_index_empty_and_leaves_the_file_alone() {
    let conn = Connection::open_in_memory().unwrap();
    crate::sql_functions::register(&conn).unwrap();
    for group in GROUPS {
        conn.execute_batch(group.sql).unwrap();
    }
    let mut versions: std::collections::BTreeMap<String, GroupIdentity> = GROUPS
        .iter()
        .map(|g| (g.name.to_owned(), identity(g)))
        .collect();
    conn.execute_batch(
        "INSERT INTO content_group(id, hash, length, body) VALUES (1, randomblob(32), 1, x'00');",
    )
    .unwrap();
    versions.get_mut("parse").unwrap().rule += 1;
    let recorded = serde_json::to_string(&versions).unwrap();
    crate::meta_set(&conn, "group_versions", &recorded).unwrap();
    let schema_before = schema_rows(&conn, "main").unwrap();
    let before = conn.total_changes();
    assert_eq!(check_groups(&conn).unwrap(), GroupCheck::StartEmpty);
    assert_eq!(conn.total_changes(), before);
    assert_eq!(schema_rows(&conn, "main").unwrap(), schema_before);
    assert_eq!(
        crate::meta_get(&conn, "group_versions").unwrap(),
        Some(recorded)
    );
}

#[test]
fn a_changed_base_group_starts_the_index_empty() {
    let conn = Connection::open_in_memory().unwrap();
    conn.execute_batch(GROUPS[0].sql).unwrap();
    crate::meta_set(&conn, "group_versions", "{}").unwrap();
    assert_eq!(check_groups(&conn).unwrap(), GroupCheck::StartEmpty);
}

#[test]
fn qualified_sql_creates_in_the_attached_file_and_compares_unqualified() {
    let dir = tempfile::tempdir().unwrap();
    let conn = attached(dir.path(), ArchiveSchema::Vectors);
    conn.execute_batch(&qualified(VECTORS.base, "vectors"))
        .unwrap();
    assert!(schema_rows(&conn, "main").unwrap().is_empty());
    assert!(same_schema(&conn, "vectors", &[VECTORS.base]).unwrap());
}

mod evolution;

#[test]
fn observations_gain_the_host_name_their_machine_table_proves() {
    let dir = tempfile::tempdir().unwrap();
    let conn = attached(dir.path(), ArchiveSchema::Inputs);
    let before_hosts = ArchiveFile {
        additions: &INPUTS.additions[..1],
        ..INPUTS
    };
    assert_eq!(
        archive_file::open(&conn, &before_hosts, None, &id()).unwrap(),
        2
    );
    conn.execute_batch(
        "INSERT INTO inputs.input(id, origin) VALUES ('i', 'codex');
         INSERT INTO inputs.machine(id, host, first_seen_at) VALUES
             ('m1', 'alpha', 100), ('m2', 'beta', 100), ('m2', 'gamma', 300);
         INSERT INTO inputs.observation(id, input, machine, kind, polylogue_version, seen_at,
             commit_number, path_bytes) VALUES
             ('o1', 'i', 'm1', 'first', 'v', 150, 1, x'61'),
             ('o2', 'i', 'm2', 'first', 'v', 200, 1, x'62'),
             ('o3', 'i', 'm2', 'deleted', 'v', 400, 2, x'62');",
    )
    .unwrap();
    assert_eq!(
        archive_file::open(&conn, &INPUTS, Some(2), &id()).unwrap(),
        INPUTS.format()
    );
    let hosts: Vec<(String, Option<String>)> = conn
        .prepare("SELECT id, host FROM inputs.observation ORDER BY id")
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    // `o3` was made after `m2` had been seen as both beta and gamma, and
    // which one it was made under was never recorded.
    assert_eq!(
        hosts,
        [
            ("o1".to_owned(), Some("alpha".to_owned())),
            ("o2".to_owned(), Some("beta".to_owned())),
            ("o3".to_owned(), None),
        ]
    );
}

/// Deliveries recorded before the file said where each was accepted were
/// all accepted by its own writer (a restored one ran as live too), so the
/// addition marks them live: a message or standing answer still pending
/// when this build first opens the file is taken by its session as before
/// (session-control.md, One accepted act).
#[test]
fn pending_deliveries_from_before_the_execution_column_stay_live() {
    const BEFORE: ArchiveFile = ArchiveFile {
        schema: ArchiveSchema::Authored,
        base: include_str!("authored.sql"),
        additions: &[],
        conversions: &[],
    };
    let dir = tempfile::tempdir().unwrap();
    let conn = attached(dir.path(), ArchiveSchema::Authored);
    assert_eq!(archive_file::open(&conn, &BEFORE, None, &id()).unwrap(), 1);
    for (id, event, sender) in [
        ("message-a", "message", "send"),
        ("answer-a", "control", "act"),
    ] {
        conn.execute(
            "INSERT INTO authored.delivery(id,recipient_kind,recipient_id,sender,event,at,content_hash,bytes,body,refs_json,commit_number)
             VALUES(?1,'session','claude-code:s1',?3,?2,1,x'00',0,x'00','[]',1)",
            [id, event, sender],
        )
        .unwrap();
    }
    let with_execution = ArchiveFile {
        additions: &AUTHORED.additions[..1],
        ..AUTHORED
    };
    assert_eq!(
        archive_file::open(&conn, &with_execution, Some(1), &id()).unwrap(),
        2
    );
    let executions: Vec<String> = conn
        .prepare("SELECT execution FROM authored.delivery ORDER BY id")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    assert_eq!(executions, ["live", "live"]);
}

/// An authored file at format 2 holding `deliveries` as format-2 builds
/// wrote them.
fn authored_before_typed_facts(
    dir: &std::path::Path,
    deliveries: &[crate::fixture::old_deliveries::OldDelivery<'_>],
) -> Connection {
    let conn = attached(dir, ArchiveSchema::Authored);
    crate::fixture::old_deliveries::create_format_two(&conn, &id()).unwrap();
    crate::fixture::old_deliveries::write(&conn, deliveries).unwrap();
    conn
}

/// Every stored copy of each converted record says what its rows say: each
/// request still passes the checks a bundle's records pass, and every
/// delivery and event an effect carries equals the stored row.
fn assert_one_shape(conn: &Connection) {
    let ids: Vec<String> = conn
        .prepare("SELECT id FROM authored.request ORDER BY id")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    for id in ids {
        let prepared = crate::authored_records::stored_request(conn, &id)
            .unwrap()
            .unwrap();
        crate::authored_records::validate(&prepared).unwrap();
        for change in &prepared.effect.deliveries {
            let stored = crate::authored_records::delivery_from(conn, &change.delivery.id).unwrap();
            assert_eq!(change.delivery.prepared, stored.prepared, "{id}");
            for event in change.delivery.events.iter().chain(&change.added_events) {
                let row = stored
                    .events
                    .iter()
                    .find(|e| e.request == event.request)
                    .unwrap();
                assert_eq!(event, row, "{id}");
            }
        }
    }
}

/// The conversion to typed delivery facts sets them once from the forms
/// earlier builds wrote, where the text decides them and nowhere else; the
/// text stays as each event's note (agent-context.md, Deliveries). The
/// expected facts are written from the forms, not from the reader.
#[test]
fn delivery_facts_written_as_text_become_typed_once() {
    use crate::fixture::old_deliveries::OldDelivery;
    use polylogue_model::DeliveryEvent::{FirstTurn, Message, Notice, SessionStart};
    use polylogue_model::DeliveryOutcome::*;
    use polylogue_model::DeliverySender;
    use polylogue_model::authored::DeliveryFacts;
    use polylogue_model::delivery::NotSentReason;
    use polylogue_model::live::LiveState;
    use polylogue_model::live::channel::Channel;
    let not_sent =
        |reason: Option<NotSentReason>, channel: Option<Channel>, detail: &str| DeliveryFacts {
            outcome: NotSent,
            channel,
            reason,
            detail: Some(detail.into()),
            chat: None,
        };
    /// A delivery as a format-2 build wrote it, its expected channel and its
    /// events' expected facts.
    type Case = (OldDelivery<'static>, Option<Channel>, Vec<DeliveryFacts>);
    let message = |id, sender, events| OldDelivery {
        id,
        sender,
        event: Message,
        text: "Message from operator:\nhello",
        hook_written: false,
        events,
    };
    let cases: Vec<Case> = vec![
        (
            message(
                "inbox-seen",
                DeliverySender::Act,
                &[
                    (
                        Unknown,
                        "inbox: written to the session's inbox socket, which acknowledges nothing",
                    ),
                    (InConversation, "in the recipient's transcript"),
                ],
            ),
            Some(Channel::Inbox),
            vec![
                DeliveryFacts::new(
                    Unknown,
                    Some(Channel::Inbox),
                    "inbox: written to the session's inbox socket, which acknowledges nothing",
                ),
                DeliveryFacts::new(InConversation, None, "in the recipient's transcript"),
            ],
        ),
        (
            message(
                "inbox-gone",
                DeliverySender::Act,
                &[(NotSent, "inbox: failed(the session's inbox is gone)")],
            ),
            Some(Channel::Inbox),
            vec![not_sent(
                Some(NotSentReason::Failed {
                    message: "the session's inbox is gone".into(),
                }),
                Some(Channel::Inbox),
                "inbox: failed(the session's inbox is gone)",
            )],
        ),
        (
            message(
                "refused",
                DeliverySender::Act,
                &[(NotSent, "unsupported: waking is for the operator")],
            ),
            None,
            vec![not_sent(
                Some(NotSentReason::Unsupported {
                    message: "waking is for the operator".into(),
                }),
                None,
                "unsupported: waking is for the operator",
            )],
        ),
        (
            message(
                "hosted",
                DeliverySender::Act,
                &[(Delivered, "sent over the hosted connection")],
            ),
            Some(Channel::Protocol),
            vec![DeliveryFacts::new(
                Delivered,
                Some(Channel::Protocol),
                "sent over the hosted connection",
            )],
        ),
        (
            message(
                "hosted-failed",
                DeliverySender::Act,
                &[(NotSent, "failed(the connection closed)")],
            ),
            Some(Channel::Protocol),
            vec![not_sent(
                Some(NotSentReason::Failed {
                    message: "the connection closed".into(),
                }),
                Some(Channel::Protocol),
                "failed(the connection closed)",
            )],
        ),
        (
            message(
                "hosted-unconfirmed",
                DeliverySender::Act,
                &[(Unknown, "submission could not be confirmed: timed out")],
            ),
            Some(Channel::Protocol),
            vec![DeliveryFacts::new(
                Unknown,
                Some(Channel::Protocol),
                "submission could not be confirmed: timed out",
            )],
        ),
        (
            message(
                "resumed",
                DeliverySender::Send,
                &[
                    (Delivered, "resumed headlessly (claude pid 7)"),
                    (Failed, "exit status: 1"),
                ],
            ),
            Some(Channel::Resume),
            vec![
                DeliveryFacts::new(
                    Delivered,
                    Some(Channel::Resume),
                    "resumed headlessly (claude pid 7)",
                ),
                DeliveryFacts::new(Failed, None, "exit status: 1"),
            ],
        ),
        (
            message(
                "resume-not-started",
                DeliverySender::Send,
                &[(NotSent, "failed(the resume worker stopped: gone)")],
            ),
            Some(Channel::Resume),
            vec![not_sent(
                Some(NotSentReason::Failed {
                    message: "the resume worker stopped: gone".into(),
                }),
                Some(Channel::Resume),
                "failed(the resume worker stopped: gone)",
            )],
        ),
        // Builds of late November stored every message as `send`, so a
        // failed `send` message names no channel.
        (
            message(
                "send-failed",
                DeliverySender::Send,
                &[(NotSent, "failed(the connection closed)")],
            ),
            None,
            vec![not_sent(
                Some(NotSentReason::Failed {
                    message: "the connection closed".into(),
                }),
                None,
                "failed(the connection closed)",
            )],
        ),
        (
            message(
                "no-directory",
                DeliverySender::Send,
                &[(NotSent, "directory_missing(/home/op/gone)")],
            ),
            Some(Channel::Resume),
            vec![not_sent(
                Some(NotSentReason::DirectoryMissing {
                    path: "/home/op/gone".into(),
                }),
                Some(Channel::Resume),
                "directory_missing(/home/op/gone)",
            )],
        ),
        (
            message(
                "claimed",
                DeliverySender::Send,
                &[
                    (
                        Unknown,
                        "claimed by the session's hook; its receipt has not arrived",
                    ),
                    (Delivered, "written to the harness hook output"),
                ],
            ),
            // A claim proves the message waited in the mailbox, where a
            // resume no longer queued waits too: not the channel it chose.
            None,
            vec![
                DeliveryFacts::new(
                    Unknown,
                    Some(Channel::Hook),
                    "claimed by the session's hook; its receipt has not arrived",
                ),
                DeliveryFacts::new(
                    Delivered,
                    Some(Channel::Hook),
                    "written to the harness hook output",
                ),
            ],
        ),
        // Only the sweep of a stopped session's mailbox wrote the short
        // form; the mailbox does not name the channel chosen.
        (
            message("swept", DeliverySender::Send, &[(NotSent, "session_ended")]),
            None,
            vec![not_sent(
                Some(NotSentReason::SessionNotLive {
                    state: LiveState::Ended,
                }),
                None,
                "session_ended",
            )],
        ),
        (
            message(
                "skipped",
                DeliverySender::Send,
                &[(NotSent, "session_not_live: the session is stale")],
            ),
            None,
            vec![not_sent(
                Some(NotSentReason::SessionNotLive {
                    state: LiveState::Stale,
                }),
                None,
                "session_not_live: the session is stale",
            )],
        ),
        // Written both when a send was refused and by the sweep: the text
        // does not decide the channel.
        (
            message(
                "missing",
                DeliverySender::Send,
                &[(NotSent, "session_missing")],
            ),
            None,
            vec![not_sent(
                Some(NotSentReason::SessionMissing),
                None,
                "session_missing",
            )],
        ),
        (
            message(
                "unknown-state",
                DeliverySender::Send,
                &[(NotSent, "session_not_live: the session is asleep")],
            ),
            None,
            vec![not_sent(
                None,
                None,
                "session_not_live: the session is asleep",
            )],
        ),
        (
            OldDelivery {
                id: "first-turn",
                sender: DeliverySender::Act,
                event: FirstTurn,
                text: "delivery:first-turn\nwork",
                hook_written: false,
                events: &[(Unknown, "the first turn could not be confirmed: timed out")],
            },
            Some(Channel::Protocol),
            vec![DeliveryFacts::new(
                Unknown,
                Some(Channel::Protocol),
                "the first turn could not be confirmed: timed out",
            )],
        ),
        (
            OldDelivery {
                id: "brief",
                sender: DeliverySender::Hook,
                event: SessionStart,
                text: "brief",
                hook_written: true,
                events: &[],
            },
            None,
            vec![DeliveryFacts::new(
                Delivered,
                Some(Channel::Hook),
                "written to the harness hook output",
            )],
        ),
        (
            OldDelivery {
                id: "notice",
                sender: DeliverySender::Signal,
                event: Notice,
                text: "notice",
                hook_written: false,
                events: &[(
                    Unknown,
                    "claimed by the session's hook; its receipt has not arrived",
                )],
            },
            None,
            vec![DeliveryFacts::new(
                Unknown,
                Some(Channel::Hook),
                "claimed by the session's hook; its receipt has not arrived",
            )],
        ),
        // The reasons only an answer's events carried, and text that names
        // no reason exactly.
        (
            OldDelivery {
                id: "reasons",
                sender: DeliverySender::Act,
                event: FirstTurn,
                text: "delivery:reasons\nwork",
                hook_written: false,
                events: &[
                    (
                        NotSent,
                        "permission request cancelled: no matching option (offered: [\"reject_once\", \"reject_always\"])",
                    ),
                    (NotSent, "already_answered by delivery:winner-1"),
                    (NotSent, "session_unsettled"),
                    (
                        NotSent,
                        "permission request cancelled: no matching option (offered: [\"a\\u{1b}b\"])",
                    ),
                    (NotSent, "something no reason names"),
                ],
            },
            Some(Channel::Protocol),
            vec![
                not_sent(
                    Some(NotSentReason::Cancelled {
                        options: vec!["reject_once".into(), "reject_always".into()],
                    }),
                    None,
                    "permission request cancelled: no matching option (offered: [\"reject_once\", \"reject_always\"])",
                ),
                not_sent(
                    Some(NotSentReason::AlreadyAnswered {
                        delivery: "winner-1".into(),
                    }),
                    None,
                    "already_answered by delivery:winner-1",
                ),
                not_sent(
                    Some(NotSentReason::SessionUnsettled),
                    None,
                    "session_unsettled",
                ),
                not_sent(
                    None,
                    None,
                    "permission request cancelled: no matching option (offered: [\"a\\u{1b}b\"])",
                ),
                not_sent(None, None, "something no reason names"),
            ],
        ),
    ];
    let olds: Vec<_> = cases.iter().map(|(old, _, _)| old.clone()).collect();
    let dir = tempfile::tempdir().unwrap();
    let conn = authored_before_typed_facts(dir.path(), &olds);
    assert_eq!(
        archive_file::open(&conn, &AUTHORED, Some(2), &id()).unwrap(),
        AUTHORED.format()
    );
    for (old, channel, facts) in cases {
        let stored = crate::authored_records::delivery_from(&conn, old.id).unwrap();
        assert_eq!(stored.prepared.channel, channel, "{}", old.id);
        assert_eq!(stored.prepared.text, old.text, "{}", old.id);
        assert_eq!(
            stored
                .events
                .into_iter()
                .map(|e| e.facts)
                .collect::<Vec<_>>(),
            facts,
            "{}",
            old.id
        );
    }
    assert_one_shape(&conn);
}

/// A control delivery's act, which earlier builds kept as JSON in its
/// compressed body, becomes its typed act with the channel it chose; the
/// body keeps the JSON (agent-context.md, Deliveries).
#[test]
fn answers_and_interrupts_written_as_json_become_typed_acts() {
    use crate::fixture::old_deliveries::OldDelivery;
    use polylogue_model::DeliveryEvent::Control as ControlEvent;
    use polylogue_model::DeliveryOutcome::*;
    use polylogue_model::DeliverySender;
    use polylogue_model::delivery::Control;
    use polylogue_model::live::channel::Channel;
    let hosted = r#"{"request":"request:claude-code:s1#5","decision":"approve","text":null,"standing":false,"tool":null,"input":null,"channel":"protocol"}"#;
    let standing = r#"{"request":"request:claude-code:s1#1700","decision":"deny","text":"use the other file","standing":true,"tool":"Bash","input":{"command":"ls"}}"#;
    let unanswered = r#"{"request":"request:claude-code:s1#9","decision":"approve","text":null,"standing":false,"tool":null,"input":null}"#;
    let interrupt = r#"{"interrupt":true}"#;
    let control = |id, text, events| OldDelivery {
        id,
        sender: DeliverySender::Act,
        event: ControlEvent,
        text,
        hook_written: false,
        events,
    };
    let dir = tempfile::tempdir().unwrap();
    let conn = authored_before_typed_facts(
        dir.path(),
        &[
            control(
                "hosted",
                hosted,
                &[(Delivered, "answered over the hosted connection")],
            ),
            control(
                "standing",
                standing,
                &[(
                    Unknown,
                    "claimed by the session's hook; its receipt has not arrived",
                )],
            ),
            control("unclaimed", standing, &[]),
            control("unanswered", unanswered, &[]),
            control(
                "interrupt",
                interrupt,
                &[(Delivered, "interrupted over the hosted connection")],
            ),
        ],
    );
    assert_eq!(
        archive_file::open(&conn, &AUTHORED, Some(2), &id()).unwrap(),
        AUTHORED.format()
    );
    let standing_answer = Control::Answer {
        request: "request:claude-code:s1#1700".into(),
        approve: false,
        text: Some("use the other file".into()),
        standing: true,
        tool: Some("Bash".into()),
        input: serde_json::json!({"command": "ls"}),
    };
    let expected = [
        (
            "hosted",
            hosted,
            Some(Channel::Protocol),
            Control::Answer {
                request: "request:claude-code:s1#5".into(),
                approve: true,
                text: None,
                standing: false,
                tool: None,
                input: serde_json::Value::Null,
            },
        ),
        (
            "standing",
            standing,
            Some(Channel::Hook),
            standing_answer.clone(),
        ),
        // An answer with no event and no stored channel names none, a
        // standing one included: no row records where it waited.
        ("unclaimed", standing, None, standing_answer),
        (
            "unanswered",
            unanswered,
            None,
            Control::Answer {
                request: "request:claude-code:s1#9".into(),
                approve: true,
                text: None,
                standing: false,
                tool: None,
                input: serde_json::Value::Null,
            },
        ),
        (
            "interrupt",
            interrupt,
            Some(Channel::Protocol),
            Control::Interrupt,
        ),
    ];
    for (id, text, channel, control) in expected {
        let stored = crate::authored_records::delivery_from(&conn, id).unwrap();
        assert_eq!(stored.prepared.channel, channel, "{id}");
        assert_eq!(stored.prepared.control, Some(control), "{id}");
        assert_eq!(stored.prepared.text, text, "{id}");
    }
    assert_one_shape(&conn);
}

/// A control body that is neither an answer nor an interrupt is refused,
/// naming the delivery, and the file stays at its format with every row as
/// it was, readable by the build that wrote it.
#[test]
fn a_control_body_that_cannot_be_read_is_refused_by_its_delivery() {
    use crate::fixture::old_deliveries::OldDelivery;
    let dir = tempfile::tempdir().unwrap();
    let conn = authored_before_typed_facts(
        dir.path(),
        &[OldDelivery {
            id: "odd-control",
            sender: polylogue_model::DeliverySender::Act,
            event: polylogue_model::DeliveryEvent::Control,
            text: r#"{"interrupt":false}"#,
            hook_written: false,
            events: &[],
        }],
    );
    let refused = archive_file::open(&conn, &AUTHORED, Some(2), &id()).unwrap_err();
    assert!(
        matches!(&refused, StoreError::ConversionRefused { database: "authored", row, .. } if row == "delivery odd-control"),
        "{refused}"
    );
    let version: i64 = conn
        .query_row("PRAGMA authored.user_version", [], |r| r.get(0))
        .unwrap();
    assert_eq!(version, 2);
    let columns: Vec<String> = conn
        .prepare("SELECT name FROM pragma_table_info('delivery', 'authored')")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    assert!(!columns.iter().any(|c| c == "control"), "{columns:?}");
}

/// Web-chat turns from before they were deliveries are refused by the first
/// one's ID, and their file stays at its format with the turn in it. A file
/// without any opens, and its tables for them are gone.
#[test]
fn separate_chat_turns_are_refused_and_never_dropped() {
    let open = |turn: bool| {
        let dir = tempfile::tempdir().unwrap();
        let conn = authored_before_typed_facts(dir.path(), &[]);
        if turn {
            conn.execute_batch(
                "INSERT INTO authored.chat_action(id,request_key,request_hash,request_json,
                     stage_only,needs_approval,created_at,commit_number)
                 VALUES('old-turn','key',x'00','{}',1,0,1,1)",
            )
            .unwrap();
        }
        let opened = archive_file::open(&conn, &AUTHORED, Some(2), &id());
        let tables: i64 = conn
            .query_row(
                "SELECT count(*) FROM authored.sqlite_schema WHERE type='table' AND name LIKE 'chat_action%'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        (opened, tables)
    };
    let (refused, tables) = open(true);
    let refused = refused.unwrap_err();
    assert!(
        matches!(&refused, StoreError::ConversionRefused { row, .. } if row == "chat_action old-turn"),
        "{refused}"
    );
    assert_eq!(tables, 3);
    let (opened, tables) = open(false);
    assert_eq!(opened.unwrap(), AUTHORED.format());
    assert_eq!(tables, 0);
}

/// Inserts a request that wrote nothing of its own but whose stored effect
/// is `effect`, as a notice commit carries the deliveries it reports on.
fn effect_only_request(conn: &Connection, id: &str, effect: &impl serde::Serialize) {
    let request = crate::fixture::authored::operator_request(
        id.into(),
        polylogue_model::user::UserWrite::Assert {
            annotations: Vec::new(),
        },
    );
    conn.execute(
        "INSERT INTO authored.request(id,content_hash,created_at,request,outcome,effect,commit_number)
         VALUES(?1,?2,1,?3,?4,?5,999)",
        rusqlite::params![
            id,
            &crate::authored_records::request_hash(&request).unwrap()[..],
            crate::authored_records::pack(&request).unwrap(),
            crate::authored_records::pack(&serde_json::json!({"id": id, "repeat": false})).unwrap(),
            crate::authored_records::pack(effect).unwrap(),
        ],
    )
    .unwrap();
}

/// A stored effect this build cannot read is refused naming its request,
/// and the file stays at its format.
#[test]
fn an_effect_that_cannot_be_read_is_refused_by_its_request() {
    let dir = tempfile::tempdir().unwrap();
    let conn = authored_before_typed_facts(dir.path(), &[]);
    effect_only_request(
        &conn,
        "odd-effect",
        &serde_json::json!({"deliveries": [{"unknown": 1}]}),
    );
    let refused = archive_file::open(&conn, &AUTHORED, Some(2), &id()).unwrap_err();
    assert!(
        matches!(&refused, StoreError::ConversionRefused { row, .. } if row == "request odd-effect"),
        "{refused}"
    );
    let version: i64 = conn
        .query_row("PRAGMA authored.user_version", [], |r| r.get(0))
        .unwrap();
    assert_eq!(version, 2);
}

/// A request whose effect carries a delivery record it did not write (a
/// notice commit that wrote only notice events) gets the typed facts in
/// that copy too. The request here is a stand-in that carries the effect,
/// not a valid notice commit, so only its effect is compared.
#[test]
fn an_effect_that_only_carries_a_delivery_gets_its_typed_facts() {
    use crate::fixture::old_deliveries::OldDelivery;
    use polylogue_model::DeliveryOutcome::Unknown;
    use polylogue_model::live::channel::Channel;
    let dir = tempfile::tempdir().unwrap();
    let conn = authored_before_typed_facts(
        dir.path(),
        &[OldDelivery {
            id: "claimed",
            sender: polylogue_model::DeliverySender::Signal,
            event: polylogue_model::DeliveryEvent::Notice,
            text: "notice",
            hook_written: false,
            events: &[(
                Unknown,
                "claimed by the session's hook; its receipt has not arrived",
            )],
        }],
    );
    let carried = crate::authored_records::stored_request(&conn, "claimed-event-0")
        .unwrap()
        .unwrap()
        .effect;
    effect_only_request(&conn, "reporter", &carried);
    archive_file::open(&conn, &AUTHORED, Some(2), &id()).unwrap();
    let effect = crate::authored_records::stored_request(&conn, "reporter")
        .unwrap()
        .unwrap()
        .effect;
    let channels: Vec<_> = effect.deliveries[0]
        .added_events
        .iter()
        .map(|event| event.facts.channel)
        .collect();
    assert_eq!(channels, [Some(Channel::Hook)]);
}
