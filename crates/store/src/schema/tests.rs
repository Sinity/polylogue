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

#[test]
fn every_table_is_strict_and_no_check_lists_enum_values() {
    let mut sql: Vec<&str> = GROUPS.iter().map(|g| g.sql).collect();
    for file in ARCHIVE_FILES {
        let rows = declared_rows(&[file.base]).unwrap();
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
    for part in sql {
        assert!(!part.contains("@names("));
    }
}

#[test]
fn an_archive_file_is_created_reopened_and_refused_when_newer() {
    let dir = tempfile::tempdir().unwrap();
    let conn = attached(dir.path(), ArchiveSchema::Authored);
    assert_eq!(
        archive_file::open(&conn, &AUTHORED, None, &id()).unwrap(),
        1
    );
    assert_eq!(
        archive_file::open(&conn, &AUTHORED, Some(1), &id()).unwrap(),
        1
    );
    conn.pragma_update(Some("authored"), "user_version", 2)
        .unwrap();
    assert!(matches!(
        archive_file::open(&conn, &AUTHORED, None, &id()),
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
    versions.get_mut("session").unwrap().rule += 1;
    crate::meta_set(
        &conn,
        "group_versions",
        serde_json::to_string(&versions).unwrap(),
    )
    .unwrap();
    assert_eq!(
        check_groups(&conn).unwrap(),
        GroupCheck::Recompute(vec!["session", "summary", "live", "search"])
    );
    let kept: i64 = conn
        .query_row("SELECT count(*) FROM input_key", [], |r| r.get(0))
        .unwrap();
    assert_eq!(kept, 1);
    assert_eq!(
        crate::meta_get(&conn, "recompute_queue")
            .unwrap()
            .as_deref(),
        Some(r#"["session","summary","live","search"]"#)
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
        GroupCheck::Recompute(vec!["parse", "session", "summary", "live", "search"])
    );
    let count = |sql: &str| conn.query_row(sql, [], |r| r.get::<_, i64>(0)).unwrap();
    assert_eq!(count("SELECT count(*) FROM import_member"), 0);
    assert_eq!(count("SELECT count(*) FROM file_walk"), 1);
    assert_eq!(
        crate::meta_get(&conn, crate::assets::IMPORT_SCAN).unwrap(),
        None
    );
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
