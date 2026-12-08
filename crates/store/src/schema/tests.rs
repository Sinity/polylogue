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
    versions.get_mut("parse").unwrap().rule += 1;
    crate::meta_set(
        &conn,
        "group_versions",
        serde_json::to_string(&versions).unwrap(),
    )
    .unwrap();
    assert_eq!(
        check_groups(&conn).unwrap(),
        GroupCheck::Recompute(vec!["parse", "summary", "active_path", "live", "search"])
    );
    let kept: i64 = conn
        .query_row("SELECT count(*) FROM input_key", [], |r| r.get(0))
        .unwrap();
    assert_eq!(kept, 1);
    assert_eq!(
        crate::meta_get(&conn, "recompute_queue")
            .unwrap()
            .as_deref(),
        Some(r#"["parse","summary","active_path","live","search"]"#)
    );
}

/// A recompute of the `parse` group empties the import tables and starts
/// their scan of import observations over, so the next refresh takes every
/// import member in again; capture facts keep their rows.
#[test]
fn a_parse_recompute_starts_the_import_scan_over() {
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
        "INSERT INTO import_member VALUES ('obs', 'import', 'input', 'member', NULL, NULL);
         INSERT INTO file_walk(machine, observed_at, payload_json) VALUES ('m', 1, '{}');",
    )
    .unwrap();
    crate::meta_set(&conn, crate::assets::IMPORT_SCAN, "7").unwrap();
    versions.get_mut("parse").unwrap().rule += 1;
    crate::meta_set(
        &conn,
        "group_versions",
        serde_json::to_string(&versions).unwrap(),
    )
    .unwrap();
    assert_eq!(
        check_groups(&conn).unwrap(),
        GroupCheck::Recompute(vec!["parse", "summary", "active_path", "live", "search"])
    );
    let count = |sql: &str| conn.query_row(sql, [], |r| r.get::<_, i64>(0)).unwrap();
    assert_eq!(count("SELECT count(*) FROM import_member"), 0);
    assert_eq!(count("SELECT count(*) FROM file_walk"), 1);
    assert_eq!(
        crate::meta_get(&conn, crate::assets::IMPORT_SCAN).unwrap(),
        None
    );
}

/// Recreating a group drops its tables whole: no row of them is deleted
/// one by one (with foreign keys on, `DROP TABLE` deletes every row first,
/// checking each against the tables that reference it, whose indexes may
/// already be gone: a time quadratic in the group's size), and nothing
/// outside the group is left referring to its rows.
#[test]
fn a_recreated_group_drops_its_tables_without_deleting_their_rows() {
    let conn = Connection::open_in_memory().unwrap();
    conn.pragma_update(None, "foreign_keys", true).unwrap();
    crate::sql_functions::register(&conn).unwrap();
    for group in GROUPS {
        conn.execute_batch(group.sql).unwrap();
    }
    let mut versions: std::collections::BTreeMap<String, GroupIdentity> = GROUPS
        .iter()
        .map(|g| (g.name.to_owned(), identity(g)))
        .collect();
    const ROWS: i64 = 3_000;
    conn.execute_batch(&format!(
        "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<{ROWS})
         INSERT INTO content_group(id, hash, length, body) SELECT i, randomblob(32), 1, x'00' FROM n;
         INSERT INTO text(hash, group_id, start, length) SELECT randomblob(32), id, 0, 1 FROM content_group;"
    ))
    .unwrap();
    versions.get_mut("parse").unwrap().rule += 1;
    crate::meta_set(
        &conn,
        "group_versions",
        serde_json::to_string(&versions).unwrap(),
    )
    .unwrap();
    let before = conn.total_changes();
    assert_eq!(
        check_groups(&conn).unwrap(),
        GroupCheck::Recompute(vec!["parse", "summary", "active_path", "live", "search"])
    );
    let changed = conn.total_changes() - before;
    assert!(
        changed < ROWS as u64,
        "recreating the group changed {changed} rows of the {} it held",
        2 * ROWS
    );
    let foreign_keys: bool = conn
        .pragma_query_value(None, "foreign_keys", |r| r.get(0))
        .unwrap();
    assert!(foreign_keys, "foreign keys are on again");
    let dangling: i64 = conn
        .query_row("SELECT count(*) FROM pragma_foreign_key_check", [], |r| {
            r.get(0)
        })
        .unwrap();
    assert_eq!(dangling, 0);
}

#[test]
fn a_changed_base_group_starts_the_index_empty() {
    let conn = Connection::open_in_memory().unwrap();
    conn.execute_batch(GROUPS[0].sql).unwrap();
    crate::meta_set(&conn, "group_versions", "{}").unwrap();
    assert_eq!(check_groups(&conn).unwrap(), GroupCheck::BaseChanged);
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
    assert_eq!(
        archive_file::open(&conn, &AUTHORED, Some(1), &id()).unwrap(),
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
