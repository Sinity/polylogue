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
    assert_eq!(archive_file::open(&conn, &QUERIES, None, &id()).unwrap(), 1);
    assert_eq!(
        archive_file::open(&conn, &QUERIES, Some(1), &id()).unwrap(),
        1
    );
    conn.pragma_update(Some("queries"), "user_version", 2)
        .unwrap();
    assert!(matches!(
        archive_file::open(&conn, &QUERIES, None, &id()),
        Err(StoreError::NewerSchema {
            found: 2,
            current: 1,
            ..
        })
    ));
}

#[test]
fn an_archive_file_gains_an_addition_and_keeps_its_rows() {
    const WITH: ArchiveFile = ArchiveFile {
        schema: ArchiveSchema::Queries,
        base: include_str!("queries.sql"),
        additions: &["CREATE TABLE extra (\n  a INTEGER\n) STRICT;"],
    };
    let dir = tempfile::tempdir().unwrap();
    let conn = attached(dir.path(), ArchiveSchema::Queries);
    archive_file::open(&conn, &QUERIES, None, &id()).unwrap();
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
        GroupCheck::Recompute(vec!["summary"])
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
/// and `capture_facts` depends on it, and dropping its tables would free
/// most of the index's pages one by one. The open path leaves the file as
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

/// An authored file at format 2: deliveries whose facts lived only in their
/// events' text.
fn authored_before_typed_facts(dir: &std::path::Path) -> Connection {
    let conn = attached(dir, ArchiveSchema::Authored);
    let before = ArchiveFile {
        additions: &AUTHORED.additions[..1],
        ..AUTHORED
    };
    assert_eq!(archive_file::open(&conn, &before, None, &id()).unwrap(), 2);
    conn
}

fn old_delivery(conn: &Connection, id: &str, sender: &str, event: &str, details: &[(&str, &str)]) {
    conn.execute(
        "INSERT INTO authored.delivery(id,recipient_kind,recipient_id,sender,event,at,content_hash,bytes,body,refs_json,commit_number,execution)
         VALUES(?1,'session','claude-code:s1',?2,?3,1,x'00',0,x'00','[]',1,'live')",
        [id, sender, event],
    )
    .unwrap();
    for (n, (outcome, detail)) in details.iter().enumerate() {
        conn.execute(
            "INSERT INTO authored.delivery_event(delivery,outcome,at,detail,request,commit_number)
             VALUES(?1,?2,?3,?4,?5,1)",
            rusqlite::params![
                id,
                outcome,
                10 + n as i64,
                detail,
                format!("{id}-event-{n}")
            ],
        )
        .unwrap();
    }
}

/// The addition that gives deliveries their typed facts sets them once from
/// the text earlier builds wrote, for every form those builds wrote; the
/// text stays as each event's note (agent-context.md, Deliveries). The
/// expected facts are written from the forms, not from the reader.
#[test]
fn delivery_facts_written_as_text_become_typed_once() {
    use polylogue_model::DeliveryOutcome::*;
    use polylogue_model::authored::DeliveryFacts;
    use polylogue_model::delivery::NotSentReason;
    use polylogue_model::live::LiveState;
    use polylogue_model::live::channel::Channel;
    let dir = tempfile::tempdir().unwrap();
    let conn = authored_before_typed_facts(dir.path());
    /// A delivery's ID, sender and event, its events' outcome and text as
    /// earlier builds wrote them, and the channel and event facts expected.
    type Case = (
        &'static str,
        &'static str,
        &'static str,
        Vec<(&'static str, &'static str)>,
        Option<Channel>,
        Vec<DeliveryFacts>,
    );
    let cases: Vec<Case> = vec![
        (
            "inbox-seen",
            "act",
            "message",
            vec![
                (
                    "unknown",
                    "inbox: written to the session's inbox socket, which acknowledges nothing",
                ),
                ("in_conversation", "in the recipient's transcript"),
            ],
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
            "inbox-gone",
            "act",
            "message",
            vec![("not_sent", "inbox: failed(the session's inbox is gone)")],
            Some(Channel::Inbox),
            vec![DeliveryFacts {
                detail: Some("inbox: failed(the session's inbox is gone)".into()),
                ..DeliveryFacts::not_sent(
                    NotSentReason::Failed {
                        message: "the session's inbox is gone".into(),
                    },
                    Some(Channel::Inbox),
                )
            }],
        ),
        (
            "refused",
            "act",
            "message",
            vec![("not_sent", "unsupported: waking is for the operator")],
            None,
            vec![DeliveryFacts {
                detail: Some("unsupported: waking is for the operator".into()),
                ..DeliveryFacts::not_sent(
                    NotSentReason::Unsupported {
                        message: "waking is for the operator".into(),
                    },
                    None,
                )
            }],
        ),
        (
            "hosted",
            "act",
            "message",
            vec![("delivered", "sent over the hosted connection")],
            Some(Channel::Protocol),
            vec![DeliveryFacts::new(
                Delivered,
                Some(Channel::Protocol),
                "sent over the hosted connection",
            )],
        ),
        (
            "resumed",
            "send",
            "message",
            vec![
                ("delivered", "resumed headlessly (claude pid 7)"),
                ("failed", "failed(exit status: 1)"),
            ],
            Some(Channel::Resume),
            vec![
                DeliveryFacts::new(
                    Delivered,
                    Some(Channel::Resume),
                    "resumed headlessly (claude pid 7)",
                ),
                DeliveryFacts::new(Failed, None, "failed(exit status: 1)"),
            ],
        ),
        (
            "no-directory",
            "send",
            "message",
            vec![("not_sent", "directory_missing(/home/op/gone)")],
            Some(Channel::Resume),
            vec![DeliveryFacts {
                detail: Some("directory_missing(/home/op/gone)".into()),
                ..DeliveryFacts::not_sent(
                    NotSentReason::DirectoryMissing {
                        path: "/home/op/gone".into(),
                    },
                    None,
                )
            }],
        ),
        (
            "claimed",
            "send",
            "message",
            vec![
                (
                    "unknown",
                    "claimed by the session's hook; its receipt has not arrived",
                ),
                ("delivered", "written to the harness hook output"),
            ],
            Some(Channel::Hook),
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
        (
            "swept",
            "send",
            "message",
            vec![("not_sent", "session_ended")],
            Some(Channel::Hook),
            vec![DeliveryFacts {
                detail: Some("session_ended".into()),
                ..DeliveryFacts::not_sent(
                    NotSentReason::SessionNotLive {
                        state: LiveState::Ended,
                    },
                    None,
                )
            }],
        ),
        (
            "skipped",
            "send",
            "message",
            vec![("not_sent", "session_not_live: the session is stale")],
            None,
            vec![DeliveryFacts {
                detail: Some("session_not_live: the session is stale".into()),
                ..DeliveryFacts::not_sent(
                    NotSentReason::SessionNotLive {
                        state: LiveState::Stale,
                    },
                    None,
                )
            }],
        ),
        (
            "missing",
            "send",
            "message",
            vec![("not_sent", "session_missing")],
            None,
            vec![DeliveryFacts {
                detail: Some("session_missing".into()),
                ..DeliveryFacts::not_sent(NotSentReason::SessionMissing, None)
            }],
        ),
        (
            "first-turn",
            "act",
            "first_turn",
            vec![(
                "unknown",
                "the first turn could not be confirmed: timed out",
            )],
            Some(Channel::Protocol),
            vec![DeliveryFacts::new(
                Unknown,
                None,
                "the first turn could not be confirmed: timed out",
            )],
        ),
        (
            "brief",
            "hook",
            "session_start",
            vec![("delivered", "written to the harness hook output")],
            None,
            vec![DeliveryFacts::new(
                Delivered,
                Some(Channel::Hook),
                "written to the harness hook output",
            )],
        ),
    ];
    for (id, sender, event, details, _, _) in &cases {
        old_delivery(&conn, id, sender, event, details);
    }
    // The answer reasons only a control delivery's events carried, on a
    // delivery of another event: the addition refuses control deliveries.
    old_delivery(
        &conn,
        "answer-reasons",
        "act",
        "first_turn",
        &[
            (
                "not_sent",
                "permission request cancelled: no matching option (offered: [\"reject_once\", \"reject_always\"])",
            ),
            ("not_sent", "already_answered by delivery:winner-1"),
            ("not_sent", "session_unsettled"),
            ("not_sent", "directory_unknown"),
            ("not_sent", "something no reason names"),
        ],
    );
    assert_eq!(
        archive_file::open(&conn, &AUTHORED, Some(2), &id()).unwrap(),
        AUTHORED.format()
    );
    for (id, _, _, _, channel, facts) in cases {
        let stored: Option<String> = conn
            .query_row(
                "SELECT channel FROM authored.delivery WHERE id = ?1",
                [id],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(stored.as_deref(), channel.map(|c| c.as_str()), "{id}");
        let events = crate::authored_records::delivery_events_from(&conn, id, None).unwrap();
        assert_eq!(
            events.into_iter().map(|e| e.facts).collect::<Vec<_>>(),
            facts,
            "{id}"
        );
    }
    let reasons: Vec<Option<NotSentReason>> =
        crate::authored_records::delivery_events_from(&conn, "answer-reasons", None)
            .unwrap()
            .into_iter()
            .map(|e| e.facts.reason)
            .collect();
    assert_eq!(
        reasons,
        [
            Some(NotSentReason::Cancelled {
                options: vec!["reject_once".into(), "reject_always".into()]
            }),
            Some(NotSentReason::AlreadyAnswered {
                delivery: "winner-1".into()
            }),
            Some(NotSentReason::SessionUnsettled),
            Some(NotSentReason::DirectoryUnknown),
            Some(NotSentReason::Failed {
                message: "something no reason names".into()
            }),
        ]
    );
}

/// A control delivery's act was inside its compressed body, which the
/// addition cannot read: a file holding one is refused, and stays at its
/// format with every row as it was, readable by the build that wrote it.
#[test]
fn a_file_with_untyped_control_deliveries_is_refused_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let conn = authored_before_typed_facts(dir.path());
    old_delivery(
        &conn,
        "answer",
        "act",
        "control",
        &[("delivered", "answered over the hosted connection")],
    );
    assert!(archive_file::open(&conn, &AUTHORED, Some(2), &id()).is_err());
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
