//! Every recorded schema snapshot opens with this build (docs/archive.md,
//! "How the stored layout changes"). A snapshot is the declared SQL of the
//! four archive files and of every index group as one release had it, with
//! the files' format numbers and the groups' rule versions, under
//! `src/schema/snapshots/<n>/`. SQL is carried forward for files and groups
//! that are present in both snapshots and have no new declaration.
//! The suite opens every distinct archive file layout and every recorded
//! combination of index groups with the current code:
//!
//! - every archive file opens, gains this build's additions in place, keeps
//!   its rows, and then equals a file this build creates;
//! - only the index groups whose rule version moved (and the groups that
//!   depend on them) are recomputed, and the index then equals a fresh one;
//! - any other change fails, naming the table, index or column.
//!
//! The newest snapshot must also equal the current declarations, so a schema
//! edit is recorded as a snapshot: run `record_the_schema_snapshot` (the
//! command is in docs/archive.md).
use super::*;
use crate::index::file::ArchiveId;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// The command that records the current schema as a snapshot.
const RECORD: &str = "cargo test -p polylogue-store --lib --features fixture -- --ignored --exact \
     schema::tests::evolution::record_the_schema_snapshot";

/// The directory holding the snapshots, one numbered directory each.
fn snapshots_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src/schema/snapshots")
}

/// One recorded snapshot.
struct Snapshot {
    number: u32,
    /// Archive file name to (format, the file's whole SQL at that format).
    files: BTreeMap<String, (u32, String)>,
    /// Group name to (rule version, its SQL), in creation order.
    groups: Vec<(String, u32, String)>,
}

impl Snapshot {
    fn same_layout(&self, other: &Self) -> bool {
        self.files == other.files && self.groups == other.groups
    }

    fn file_sql(&self, name: &str) -> Option<&str> {
        self.files.get(name).map(|(_, sql)| sql.as_str())
    }

    fn group_sql(&self, name: &str) -> Option<&str> {
        self.groups
            .iter()
            .find(|(group, _, _)| group == name)
            .map(|(_, _, sql)| sql.as_str())
    }

    fn numbers(&self) -> Numbers {
        Numbers {
            formats: self
                .files
                .iter()
                .map(|(name, (format, _))| (name.clone(), *format))
                .collect(),
            rules: self
                .groups
                .iter()
                .map(|(name, rule, _)| (name.clone(), *rule))
                .collect(),
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Numbers {
    formats: BTreeMap<String, u32>,
    rules: Vec<(String, u32)>,
}

/// The SQL an archive file of this build holds at its current format.
fn current_file_sql(file: &ArchiveFile) -> String {
    std::iter::once(file.base)
        .chain(file.additions.iter().copied())
        .collect::<Vec<_>>()
        .join("\n")
}

/// The current declarations, as a snapshot would record them.
fn current() -> Snapshot {
    Snapshot {
        number: 0,
        files: ARCHIVE_FILES
            .iter()
            .map(|file| {
                (
                    file.schema.name().to_owned(),
                    (file.format(), current_file_sql(file)),
                )
            })
            .collect(),
        groups: GROUPS
            .iter()
            .map(|group| (group.name.to_owned(), group.rule, group.sql.to_owned()))
            .collect(),
    }
}

fn read_sql(path: &Path, previous: Option<&str>) -> String {
    match std::fs::read_to_string(path) {
        Ok(sql) => sql,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => previous
            .unwrap_or_else(|| panic!("{} has no SQL declaration", path.display()))
            .to_owned(),
        Err(error) => panic!("cannot read {}: {error}", path.display()),
    }
}

fn read_snapshot(dir: &Path, number: u32, previous: Option<&Snapshot>) -> Snapshot {
    let numbers: Numbers =
        serde_json::from_str(&std::fs::read_to_string(dir.join("numbers.json")).unwrap()).unwrap();
    let files = numbers
        .formats
        .iter()
        .map(|(name, format)| {
            let sql = read_sql(
                &dir.join("archive").join(format!("{name}.sql")),
                previous.and_then(|snapshot| snapshot.file_sql(name)),
            );
            (name.clone(), (*format, sql))
        })
        .collect();
    let groups = numbers
        .rules
        .iter()
        .map(|(name, rule)| {
            let sql = read_sql(
                &dir.join("index").join(format!("{name}.sql")),
                previous.and_then(|snapshot| snapshot.group_sql(name)),
            );
            (name.clone(), *rule, sql)
        })
        .collect();
    Snapshot {
        number,
        files,
        groups,
    }
}

fn snapshots(dir: &Path) -> Vec<Snapshot> {
    let mut dirs: Vec<(u32, PathBuf)> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| {
            let path = entry.unwrap().path();
            let number = path
                .file_name()
                .and_then(|name| name.to_str())
                .and_then(|name| name.parse().ok())
                .unwrap_or_else(|| panic!("{} is not a numbered snapshot", path.display()));
            (number, path)
        })
        .collect();
    dirs.sort_by_key(|(number, _)| *number);
    let mut all = Vec::with_capacity(dirs.len());
    for (number, path) in dirs {
        all.push(read_snapshot(&path, number, all.last()));
    }
    all
}

fn archive_id() -> ArchiveId {
    ArchiveId("0123456789abcdef0123456789abcdef".into())
}

/// How the tables of `schema` on `conn` differ from those of `fresh` on
/// `other`, column by column: what a refusal names.
fn columns_differ(conn: &Connection, schema: &str, other: &Connection, fresh: &str) -> String {
    let tables = |conn: &Connection, schema: &str| -> BTreeMap<String, Vec<(String, String)>> {
        let names: Vec<String> = conn
            .prepare(&format!(
                "SELECT name FROM \"{schema}\".sqlite_master WHERE type = 'table'
                 AND name NOT LIKE 'sqlite~_%' ESCAPE '~'"
            ))
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        names
            .into_iter()
            .map(|name| {
                let columns = conn
                    .prepare("SELECT name, type FROM pragma_table_info(?1, ?2)")
                    .unwrap()
                    .query_map([&name, &schema.to_owned()], |r| Ok((r.get(0)?, r.get(1)?)))
                    .unwrap()
                    .collect::<rusqlite::Result<_>>()
                    .unwrap();
                (name, columns)
            })
            .collect()
    };
    let (stored, declared) = (tables(conn, schema), tables(other, fresh));
    let mut out = Vec::new();
    for (table, columns) in &declared {
        let Some(had) = stored.get(table) else {
            out.push(format!("table {table} is new"));
            continue;
        };
        for (column, kind) in columns {
            match had.iter().find(|(name, _)| name == column) {
                None => out.push(format!("column {table}.{column} is new")),
                Some((_, was)) if was != kind => out.push(format!(
                    "column {table}.{column} changed from {was} to {kind}"
                )),
                Some(_) => {}
            }
        }
        for (column, _) in had {
            if !columns.iter().any(|(name, _)| name == column) {
                out.push(format!("column {table}.{column} is gone"));
            }
        }
    }
    for table in stored.keys().filter(|table| !declared.contains_key(*table)) {
        out.push(format!("table {table} is gone"));
    }
    out.join("; ")
}

/// Every row of every table of `schema`, as text.
fn all_rows(conn: &Connection, schema: &str) -> BTreeMap<String, Vec<String>> {
    let names: Vec<String> = conn
        .prepare(&format!(
            "SELECT name FROM \"{schema}\".sqlite_master WHERE type = 'table'
             AND name NOT LIKE 'sqlite~_%' ESCAPE '~'"
        ))
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    names
        .into_iter()
        .map(|table| {
            let mut statement = conn
                .prepare(&format!("SELECT * FROM \"{schema}\".\"{table}\""))
                .unwrap();
            let width = statement.column_count();
            let mut rows: Vec<String> = statement
                .query_map([], |row| {
                    Ok((0..width)
                        .map(|n| format!("{:?}", row.get_ref(n).unwrap()))
                        .collect::<Vec<_>>()
                        .join("|"))
                })
                .unwrap()
                .collect::<rusqlite::Result<_>>()
                .unwrap();
            rows.sort();
            (table, rows)
        })
        .collect()
}

/// An archive file written by the snapshot's SQL opens with this build,
/// keeps its rows and equals a file this build creates. `Err` names what
/// differs.
fn archive_file_opens(
    snapshot: &Snapshot,
    file: &ArchiveFile,
    dir: &Path,
) -> std::result::Result<(), String> {
    let name = file.schema.name();
    let Some((format, sql)) = snapshot.files.get(name) else {
        return Err(format!("{name}.db is not in snapshot {}", snapshot.number));
    };
    let path = dir.join(format!("{name}-{}.db", snapshot.number));
    let conn = Connection::open_in_memory().unwrap();
    conn.execute(
        "ATTACH DATABASE ?1 AS ?2",
        rusqlite::params![path.to_str().unwrap(), name],
    )
    .unwrap();
    conn.execute_batch(&qualified(sql, name)).unwrap();
    conn.pragma_update(Some(name), "application_id", FORMAT_ID)
        .unwrap();
    conn.pragma_update(Some(name), "user_version", format)
        .unwrap();
    conn.execute(
        &format!(
            "INSERT INTO {name}.meta(key, value) VALUES ('archive_id', ?1), ('commit_number', '3'),
             ('snapshot-row', 'kept')"
        ),
        [&archive_id().0],
    )
    .unwrap();
    let rows = all_rows(&conn, name);

    let fresh_path = dir.join(format!("{name}-fresh.db"));
    let created = fresh_path.exists();
    let fresh = Connection::open_in_memory().unwrap();
    fresh
        .execute(
            "ATTACH DATABASE ?1 AS ?2",
            rusqlite::params![fresh_path.to_str().unwrap(), name],
        )
        .unwrap();
    if !created {
        archive_file::open(&fresh, file, None, &archive_id()).unwrap();
    }

    let opened = archive_file::open(&conn, file, Some(*format), &archive_id());
    let explain = |what: String| {
        let columns = columns_differ(&conn, name, &fresh, name);
        let detail = if columns.is_empty() {
            what
        } else {
            format!("{what} ({columns})")
        };
        format!(
            "{name}.db of schema snapshot {} does not open with this build: {detail}. \
             Append to `{}.additions` in crates/store/src/schema.rs and record the next \
             snapshot with `{RECORD}`.",
            snapshot.number,
            name.to_uppercase(),
        )
    };
    match opened {
        Ok(now) if now == file.format() => {}
        Ok(now) => return Err(explain(format!("it opened at format {now}"))),
        Err(error) => return Err(explain(error.to_string())),
    }
    let stored = schema_rows(&conn, name).unwrap();
    let declared = schema_rows(&fresh, name).unwrap();
    if stored != declared {
        return Err(explain(nearest_difference(&stored, &[declared])));
    }
    let mut after = all_rows(&conn, name);
    for table in rows.keys() {
        let kept = after.remove(table).unwrap_or_default();
        if kept != rows[table] {
            return Err(format!(
                "{name}.db of schema snapshot {}: the rows of table {table} changed when it opened",
                snapshot.number
            ));
        }
    }
    Ok(())
}

/// The groups that must be recomputed when going from `snapshot` to this
/// build: those whose rule version moved, and those depending on them.
fn moved_groups(snapshot: &Snapshot) -> BTreeSet<&'static str> {
    let mut moved = BTreeSet::new();
    for group in GROUPS {
        let rule_moved = snapshot
            .groups
            .iter()
            .find(|(name, _, _)| name == group.name)
            .is_none_or(|(_, rule, _)| *rule != group.rule);
        if rule_moved || group.depends_on.iter().any(|d| moved.contains(d)) {
            moved.insert(group.name);
        }
    }
    moved
}

/// An index created by the snapshot's group SQL opens with this build:
/// exactly the groups whose rule version moved are recomputed, rows of the
/// others stay, and the index then equals a fresh one. `Err` names what
/// differs.
fn index_opens(snapshot: &Snapshot) -> std::result::Result<(), String> {
    let conn = Connection::open_in_memory().unwrap();
    crate::sql_functions::register(&conn).unwrap();
    let mut versions = BTreeMap::new();
    for (name, rule, sql) in &snapshot.groups {
        conn.execute_batch(sql).unwrap();
        let recorded = Group {
            name: Box::leak(name.clone().into_boxed_str()),
            sql: Box::leak(sql.clone().into_boxed_str()),
            rule: *rule,
            depends_on: &[],
        };
        versions.insert(name.clone(), identity(&recorded));
    }
    conn.pragma_update(None, "application_id", FORMAT_ID)
        .unwrap();
    crate::meta_set(
        &conn,
        "group_versions",
        serde_json::to_string(&versions).unwrap(),
    )
    .unwrap();
    crate::meta_set(&conn, "snapshot-row", "kept").unwrap();
    conn.execute(
        "INSERT INTO input_key(pk, id) VALUES (1, 'snapshot-input')",
        [],
    )
    .unwrap();

    let fresh = Connection::open_in_memory().unwrap();
    crate::sql_functions::register(&fresh).unwrap();
    for group in GROUPS {
        fresh.execute_batch(group.sql).unwrap();
    }

    let moved = moved_groups(snapshot);
    let base_moved = moved.contains(GROUPS[0].name);
    // Read before the check recreates any group.
    let columns = columns_differ(&conn, "main", &fresh, "main");
    let named = |group: &str| {
        format!(
            "index group `{group}` of schema snapshot {} changed without a new rule version or an \
             in-place step{}. Raise its rule version in crates/store/src/schema/groups.rs or add \
             a step to crates/store/src/schema/steps.rs, then record the next snapshot with `{RECORD}`.",
            snapshot.number,
            if columns.is_empty() {
                String::new()
            } else {
                format!(" ({columns})")
            },
        )
    };
    let check = check_groups(&conn).map_err(|error| error.to_string())?;
    match check {
        GroupCheck::BaseChanged if base_moved => return Ok(()),
        GroupCheck::BaseChanged => return Err(named(GROUPS[0].name)),
        GroupCheck::Current => {
            if let Some(group) = moved.first() {
                return Err(format!(
                    "index group `{group}` of schema snapshot {} has another rule version but was \
                     not recomputed",
                    snapshot.number
                ));
            }
        }
        GroupCheck::Recompute(recomputed) => {
            if let Some(group) = recomputed.iter().find(|group| !moved.contains(*group)) {
                return Err(named(group));
            }
            if let Some(group) = moved.iter().find(|group| !recomputed.contains(group)) {
                return Err(format!(
                    "index group `{group}` of schema snapshot {} has another rule version but was \
                     not recomputed",
                    snapshot.number
                ));
            }
        }
    }
    let stored = schema_rows(&conn, "main").unwrap();
    let declared = schema_rows(&fresh, "main").unwrap();
    if stored != declared {
        return Err(format!(
            "the index of schema snapshot {} differs from a fresh one after opening: {}",
            snapshot.number,
            nearest_difference(&stored, &[declared])
        ));
    }
    let kept = crate::meta_get(&conn, "snapshot-row").unwrap();
    let input: i64 = conn
        .query_row("SELECT count(*) FROM input_key", [], |r| r.get(0))
        .unwrap();
    if kept.as_deref() != Some("kept") || input != 1 {
        return Err(format!(
            "the index of schema snapshot {} lost rows of its base group when it opened",
            snapshot.number
        ));
    }
    Ok(())
}

#[test]
fn every_recorded_schema_snapshot_opens_with_this_build() {
    let dir = tempfile::tempdir().unwrap();
    let mut failures = Vec::new();
    let mut opened = BTreeSet::new();
    let all = snapshots(&snapshots_dir());
    for snapshot in &all {
        for file in ARCHIVE_FILES {
            let name = file.schema.name();
            if let Some((format, sql)) = snapshot.files.get(name)
                && !opened.insert((name, *format, sql.as_str()))
            {
                continue;
            }
            if let Err(failure) = archive_file_opens(snapshot, file, dir.path()) {
                failures.push(failure);
            }
        }
        if let Err(failure) = index_opens(snapshot) {
            failures.push(failure);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn message_source_upgrade_keeps_the_parse_named_by_the_old_byte_range() {
    let old = snapshots(&snapshots_dir())
        .into_iter()
        .find(|s| s.number == 12)
        .unwrap();
    let conn = Connection::open_in_memory().unwrap();
    crate::sql_functions::register(&conn).unwrap();
    conn.pragma_update(None, "foreign_keys", true).unwrap();
    for (_, _, sql) in old.groups {
        conn.execute_batch(&sql).unwrap();
    }
    conn.execute_batch(
        "INSERT INTO input_key(pk, id) VALUES (1, 'capture');
         INSERT INTO session(pk, id, origin, native_id, kind, commit_number)
            VALUES (1, 'codex:shown', 'codex', 'shown', 'main', 1);
         INSERT INTO session_alias(input_pk, chain, session_id, alias)
            VALUES (1, 1, 'codex:shown', 'codex:original');
         INSERT INTO content_group(id, hash, length, body) VALUES (1, X'AB', 1, X'00');
         INSERT INTO message_parse(input_pk, chain, message_id, session_id, source_start, source_length,
             position, record_position, route, finish_state, id_kind, hash, layout, content_group,
             content_start, content_length)
         VALUES (1, 1, 'codex:original~answer', 'codex:original', 10, 3, 1, 1, 'live', 'complete', 'native', X'01', X'', 1, 0, 1),
                (1, 1, 'codex:shown~answer', 'codex:shown', 20, 3, 2, 2, 'live', 'complete', 'native', X'01', X'', 1, 0, 1),
                (1, 1, 'codex:ordinary', 'codex:shown', 20, 3, 3, 3, 'live', 'complete', 'native', X'02', X'', 1, 0, 1),
                (1, 1, 'codex:8:original#answer', 'codex:original', 40, 3, 4, 4, 'live', 'complete', 'native', X'03', X'', 1, 0, 1);
         INSERT INTO message(pk, id, session_pk, session_order, role, written_by, input_pk,
             version_hash, source_chain, source_start, source_length)
         VALUES (1, 'codex:shown~answer', 1, X'00', 'user', 'human', 1, X'01', 1, 10, 3),
                (2, 'codex:ordinary', 1, X'01', 'user', 'human', 1, X'02', 1, 20, 3),
                (3, 'codex:5:shown#answer', 1, X'02', 'user', 'human', 1, X'03', 1, 40, 3);",
    )
    .unwrap();
    conn.execute_batch(include_str!("../index/message_source.sql"))
        .unwrap();
    let selected = conn
        .prepare(
            "SELECT m.source_message_id, p.message_id, p.source_start
             FROM message m JOIN message_parse p ON p.input_pk=m.input_pk AND p.chain=m.source_chain
                AND p.message_id=coalesce(m.source_message_id, m.id) AND p.hash=m.version_hash
             ORDER BY m.pk",
        )
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
        .unwrap()
        .collect::<rusqlite::Result<Vec<(Option<String>, String, i64)>>>()
        .unwrap();
    assert_eq!(
        selected,
        [
            (
                Some("codex:original~answer".into()),
                "codex:original~answer".into(),
                10
            ),
            (None, "codex:ordinary".into(), 20),
            (
                Some("codex:8:original#answer".into()),
                "codex:8:original#answer".into(),
                40
            ),
        ],
    );
}

#[test]
fn the_newest_snapshot_is_the_current_schema() {
    let mut all = snapshots(&snapshots_dir());
    let newest = all.pop().expect("no schema snapshot is recorded");
    assert!(
        newest.same_layout(&current()),
        "the schema files differ from schema snapshot {}. Make the change an addition, a raised \
         rule version or a step, then record the next snapshot with `{RECORD}` (docs/archive.md, \
         \"How the stored layout changes\").",
        newest.number,
    );
}

/// Appends a snapshot when the recorded declarations and versions change.
fn record_snapshot(dir: &Path, now: &Snapshot) -> Option<u32> {
    std::fs::create_dir_all(dir).unwrap();
    let existing = snapshots(dir);
    let previous = existing.last();
    if previous.is_some_and(|snapshot| snapshot.same_layout(now)) {
        return None;
    }

    let number = previous.map_or(1, |snapshot| snapshot.number + 1);
    // Publish the directory only after all its files have been written.
    let pending = tempfile::tempdir_in(dir.parent().unwrap()).unwrap();
    let write_sql = |kind: &str, name: &str, sql: &str, before: Option<&str>| {
        if before != Some(sql) {
            let part = pending.path().join(kind);
            std::fs::create_dir_all(&part).unwrap();
            std::fs::write(part.join(format!("{name}.sql")), sql).unwrap();
        }
    };
    for (name, (_, sql)) in &now.files {
        write_sql(
            "archive",
            name,
            sql,
            previous.and_then(|snapshot| snapshot.file_sql(name)),
        );
    }
    for (name, _, sql) in &now.groups {
        write_sql(
            "index",
            name,
            sql,
            previous.and_then(|snapshot| snapshot.group_sql(name)),
        );
    }
    std::fs::write(
        pending.path().join("numbers.json"),
        serde_json::to_string_pretty(&now.numbers()).unwrap() + "\n",
    )
    .unwrap();
    std::fs::rename(pending.path(), dir.join(number.to_string())).unwrap();
    Some(number)
}

#[test]
#[ignore = "writes a schema snapshot; run on demand"]
fn record_the_schema_snapshot() {
    let dir = snapshots_dir();
    if let Some(number) = record_snapshot(&dir, &current()) {
        println!("recorded schema snapshot {number} in {}", dir.display());
    } else {
        println!("the newest schema snapshot already is the current schema");
    }
}

#[test]
fn recorder_appends_changed_sql_and_preserves_the_previous_layout() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("snapshots");
    let mut next = Snapshot {
        number: 0,
        files: BTreeMap::from([("inputs".into(), (1, "CREATE TABLE inputs(id);".into()))]),
        groups: vec![
            ("parse".into(), 1, "CREATE TABLE parses(id);".into()),
            ("search".into(), 1, "CREATE TABLE search(id);".into()),
        ],
    };
    assert_eq!(record_snapshot(&root, &next), Some(1));
    let first = snapshots(&root).pop().unwrap();
    assert!(first.same_layout(&next));

    next.files.get_mut("inputs").unwrap().0 += 1;
    next.groups.pop();
    next.groups[0].2 = "CREATE TABLE parses(id, content);".into();
    assert_eq!(record_snapshot(&root, &next), Some(2));
    assert!(!root.join("2/archive").exists());
    assert!(root.join("2/index/parse.sql").exists());
    assert!(!root.join("2/index/search.sql").exists());
    let two = snapshots(&root);
    assert!(two[0].same_layout(&first));
    assert!(two[1].same_layout(&next));
    assert_eq!(record_snapshot(&root, &next), None);

    // A reintroduced group needs its SQL again even if an older snapshot had it.
    next.groups.insert(0, first.groups[1].clone());
    assert_eq!(record_snapshot(&root, &next), Some(3));
    assert!(root.join("3/index/search.sql").exists());
    assert!(!root.join("3/index/parse.sql").exists());
    assert!(snapshots(&root)[2].same_layout(&next));
}

#[test]
fn block_layout_upgrade_preserves_source_positions_and_unsigned_counts() {
    let snapshot = snapshots(&snapshots_dir())
        .into_iter()
        .find(|snapshot| snapshot.number == 13)
        .unwrap();
    let conn = Connection::open_in_memory().unwrap();
    crate::sql_functions::register(&conn).unwrap();
    let mut versions = BTreeMap::new();
    for (name, rule, sql) in snapshot.groups {
        conn.execute_batch(&sql).unwrap();
        versions.insert(
            name.clone(),
            GroupIdentity {
                sql: blake3::hash(statement(&sql).as_bytes()).to_hex()[..32].to_owned(),
                rule,
            },
        );
    }
    crate::meta_set(
        &conn,
        "group_versions",
        serde_json::to_string(&versions).unwrap(),
    )
    .unwrap();
    conn.execute_batch(
        "INSERT INTO input_key(pk,id) VALUES (1,'capture');
         INSERT INTO session(pk,id,origin,native_id,kind,commit_number)
            VALUES (1,'codex:s','codex','s','main',1);
         INSERT INTO content_group(id,hash,length,body) VALUES (1,X'01',1,X'00');
         INSERT INTO message_parse(input_pk,chain,message_id,session_id,source_start,source_length,
             position,record_position,route,finish_state,id_kind,hash,layout,content_group,content_start,content_length)
         VALUES (1,1,'codex:a','codex:s',0,1,0,0,'live','complete','native',X'02',CAST('[2,[0,1]]' AS BLOB),1,0,1),
                (1,1,'codex:b','codex:s',1,1,1,0,'live','complete','native',X'03',CAST('[18446744073709551615,[18446744073709551614]]' AS BLOB),1,0,1);
         INSERT INTO message(pk,id,session_pk,session_order,role,written_by,input_pk,layout)
         VALUES (1,'codex:a',1,X'00','user','human',1,NULL),
                (2,'codex:b',1,X'01','user','human',1,CAST('[18446744073709551615,[18446744073709551614]]' AS BLOB));
         INSERT INTO block(message_pk,session_pk,position,kind,content_group,content_start,content_length,source_position)
         VALUES (2,1,0,'text',1,0,1,'18446744073709551614');",
    )
    .unwrap();
    assert_eq!(check_groups(&conn).unwrap(), GroupCheck::Current);
    let dense: i64 = conn
        .query_row(
            "SELECT block_shape FROM message_parse WHERE message_id='codex:a'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(dense, 2);
    let sparse: crate::encoding::ParseLayout = conn
        .query_row(
            "SELECT block_shape FROM message_parse WHERE message_id='codex:b'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    let shown =
        crate::ordered_blocks::selection(&conn, 2, &[1; 32], Some("18446744073709551615"), 1, true)
            .unwrap();
    assert_eq!(sparse.selection(&[1; 32]).unwrap(), shown);
    let count: String = conn
        .query_row(
            "SELECT original_blocks FROM message WHERE pk=2",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(count, u64::MAX.to_string());
}
