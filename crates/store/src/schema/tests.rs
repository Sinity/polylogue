use super::*;
use crate::index::file::ArchiveId;
use archive_file::inspect;
use rusqlite::Connection;
use std::collections::BTreeMap;
use std::path::Path;

mod earlier;

fn id() -> ArchiveId {
    ArchiveId("0123456789abcdef0123456789abcdef".into())
}

fn open(path: &Path, file: &ArchiveFile, listed: bool) -> Result<Connection> {
    inspect(path, file, listed, &id())?.finish(&id())
}

#[test]
fn every_declared_file_and_group_loads() {
    for file in ARCHIVE_FILES {
        declared_rows(file.steps).unwrap();
    }
    declared_rows(&groups::sql(GROUPS)).unwrap();
    Connection::open_in_memory()
        .unwrap()
        .execute_batch(SEARCH)
        .unwrap();
}

/// The numbered SQL files in `directory`, counted as `nix/build.nix` does.
fn numbered(directory: &Path) -> usize {
    std::fs::read_dir(directory)
        .unwrap()
        .filter(|entry| {
            let name = entry.as_ref().unwrap().file_name();
            let name = name.to_str().unwrap();
            name.ends_with(".sql") && name.as_bytes()[..4].iter().all(u8::is_ascii_digit)
        })
        .count()
}

/// The index groups of this build whose files in `index` are not as many as
/// it runs.
fn miscounted(index: &Path) -> Vec<&'static str> {
    GROUPS
        .iter()
        .filter(|group| numbered(&index.join(group.name)) != group.steps.len())
        .map(|group| group.name)
        .collect()
}

/// The release states the number of numbered files (`durable` and `index` in
/// its `formats.json`) and `index/rules.json` (`rebuild`); they say what this
/// build does.
#[test]
fn the_files_and_rules_the_release_tools_read_are_this_builds() {
    let schema = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/schema");
    for file in ARCHIVE_FILES {
        assert_eq!(numbered(&schema.join(file.schema.name())), file.steps.len());
    }
    let rules: BTreeMap<String, u32> =
        serde_json::from_str(include_str!("index/rules.json")).unwrap();
    assert_eq!(
        rules,
        GROUPS.iter().map(|g| (g.name.to_owned(), g.rule)).collect()
    );
    assert!(miscounted(&schema.join("index")).is_empty());
}

/// A file too many or too few in a group is found, and one without a number
/// is not a step.
#[test]
fn a_group_with_another_number_of_files_is_found() {
    let index = tempfile::tempdir().unwrap();
    for group in GROUPS {
        let directory = index.path().join(group.name);
        std::fs::create_dir(&directory).unwrap();
        for step in 1..=group.steps.len() {
            std::fs::write(directory.join(format!("{step:04}-step.sql")), "").unwrap();
        }
        std::fs::write(directory.join("files.sql"), "").unwrap();
    }
    assert!(miscounted(index.path()).is_empty());
    let parse = GROUPS.iter().find(|group| group.name == "parse").unwrap();
    let next = format!("parse/{:04}-next.sql", parse.steps.len() + 1);
    std::fs::write(index.path().join(next), "").unwrap();
    std::fs::remove_file(index.path().join("live/0001-step.sql")).unwrap();
    assert_eq!(miscounted(index.path()), ["parse", "live"]);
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
    let mut sql = groups::sql(GROUPS);
    for file in ARCHIVE_FILES {
        let conn = laid_out(file.steps).unwrap();
        let loose: Option<String> = conn
            .query_row(
                "SELECT group_concat(name) FROM pragma_table_list
                 WHERE schema='main' AND type='table' AND name NOT GLOB 'sqlite_*' AND NOT strict",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(loose, None, "{}", file.schema.name());
        sql.extend(file.steps);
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

const ONE: ArchiveFile = ArchiveFile {
    schema: ArchiveSchema::Queries,
    application_id: 0x504c_7465,
    steps: &[
        "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) STRICT;
              CREATE TABLE kept (a INTEGER NOT NULL) STRICT;",
    ],
};
const TWO: ArchiveFile = ArchiveFile {
    steps: &[
        ONE.steps[0],
        "ALTER TABLE kept ADD COLUMN doubled INTEGER;
         UPDATE kept SET doubled = 2 * a;
         CREATE INDEX kept_doubled ON kept(doubled);",
    ],
    ..ONE
};

#[test]
fn both_inputs_layouts_advance_atomically_to_one_definition() {
    let second = ArchiveFile {
        steps: &INPUTS.steps[..2],
        ..INPUTS
    };
    for indexed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("inputs.db");
        let conn = open(&path, &second, false).unwrap();
        if indexed {
            conn.execute_batch(INPUTS.steps[2]).unwrap();
        }
        let before = schema_rows(&conn, "main").unwrap();
        drop(conn);
        crate::fault::arm("archive.step", "inputs", crate::fault::Action::Fail, 0, 1);
        open(&path, &INPUTS, true).unwrap_err();
        crate::fault::clear();
        let conn = Connection::open(&path).unwrap();
        assert_eq!(user_version(&conn, "main").unwrap(), 2);
        assert_eq!(schema_rows(&conn, "main").unwrap(), before);
        drop(conn);
        let conn = open(&path, &INPUTS, true).unwrap();
        assert_eq!(
            schema_rows(&conn, "main").unwrap(),
            declared_rows(INPUTS.steps).unwrap()
        );
        assert_eq!(
            crate::meta_get(&conn, "commit_number").unwrap().as_deref(),
            Some("0")
        );
        assert!(matches!(
            inspect(&path, &second, true, &id()),
            Err(StoreError::NewerSchema { .. })
        ));
        conn.execute_batch("DROP INDEX extent_long_end").unwrap();
        assert!(matches!(
            inspect(&path, &INPUTS, true, &id()),
            Err(StoreError::SchemaDiffers { .. })
        ));
    }
}

#[test]
fn inputs_refuse_a_different_definition_before_advancing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("inputs.db");
    let second = ArchiveFile {
        steps: &INPUTS.steps[..2],
        ..INPUTS
    };
    let conn = open(&path, &second, false).unwrap();
    let reader = Connection::open_in_memory().unwrap();
    reader
        .execute("ATTACH ?1 AS inputs", [path.to_str().unwrap()])
        .unwrap();
    for other in [
        "CREATE INDEX extent_long_end ON extent(input, chain, chain_offset + length) WHERE length > 262145",
        "CREATE UNIQUE INDEX extent_long_end ON extent(input, chain, chain_offset + length) WHERE length > 262144",
        "CREATE INDEX extent_long_end ON extent(blob)",
    ] {
        conn.execute_batch(other).unwrap();
        assert!(matches!(
            inspect(&path, &INPUTS, true, &id()),
            Err(StoreError::SchemaDiffers { .. })
        ));
        assert!(archive_file::check(&reader, &INPUTS).unwrap().is_some());
        conn.execute_batch("DROP INDEX extent_long_end").unwrap();
    }
}

#[test]
fn a_quoted_column_cannot_stand_in_for_two_declared_columns() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("queries.db");
    let declared = ArchiveFile {
        steps: &[
            "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) STRICT;
                 CREATE TABLE kept (a INTEGER, b TEXT) STRICT;",
        ],
        ..ONE
    };
    let conn = open(&path, &declared, false).unwrap();
    conn.execute_batch(
        r#"DROP TABLE kept;
           CREATE TABLE kept ("a INTEGER,b" TEXT) STRICT;
           INSERT INTO kept VALUES ('still here');"#,
    )
    .unwrap();
    assert!(matches!(
        inspect(&path, &declared, true, &id()),
        Err(StoreError::SchemaDiffers { .. })
    ));
    assert_eq!(
        conn.query_row("SELECT * FROM kept", [], |row| row.get::<_, String>(0))
            .unwrap(),
        "still here"
    );
}

#[test]
fn sqlite_quoting_a_renamed_table_does_not_change_its_layout() {
    let conn =
        laid_out(&["CREATE TABLE first(a INTEGER) STRICT; ALTER TABLE first RENAME TO kept;"])
            .unwrap();
    assert_eq!(
        schema_rows(&conn, "main").unwrap(),
        declared_rows(&["CREATE TABLE kept(a INTEGER) STRICT;"]).unwrap()
    );
}

/// A new version's step keeps the rows, a stop inside it leaves the version
/// before it, and the version before refuses the file it advanced.
#[test]
fn a_later_step_keeps_the_rows_and_a_stop_inside_it_changes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("queries.db");
    let conn = open(&path, &ONE, false).unwrap();
    conn.execute("INSERT INTO kept VALUES (21)", []).unwrap();
    drop(conn);

    crate::fault::arm("archive.step", "", crate::fault::Action::Fail, 0, 1);
    assert!(inspect(&path, &TWO, true, &id()).unwrap().is_older());
    open(&path, &TWO, true).unwrap_err();
    crate::fault::clear();
    drop(open(&path, &ONE, true).unwrap());

    let conn = open(&path, &TWO, true).unwrap();
    let kept: (i64, i64) = conn
        .query_row("SELECT a, doubled FROM kept", [], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })
        .unwrap();
    assert_eq!(kept, (21, 42));
    assert_eq!(
        schema_rows(&conn, "main").unwrap(),
        declared_rows(TWO.steps).unwrap()
    );
    drop(conn);
    let before = std::fs::read(&path).unwrap();
    drop(open(&path, &TWO, true).unwrap());
    assert_eq!(std::fs::read(&path).unwrap(), before);
    assert!(matches!(
        open(&path, &ONE, true),
        Err(StoreError::NewerSchema {
            found: 2,
            current: 1,
            ..
        })
    ));
}

/// Each archive file has its own application ID and the archive's ID, so
/// neither another archive's file nor another kind of file passes for it.
#[test]
fn an_archive_file_of_another_archive_or_kind_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("inputs.db");
    drop(open(&path, &INPUTS, false).unwrap());
    let other = ArchiveId("f".repeat(32));
    assert!(matches!(
        inspect(&path, &INPUTS, true, &other),
        Err(StoreError::OtherArchive { database: "inputs" })
    ));
    assert!(matches!(
        inspect(&path, &AUTHORED, true, &id()),
        Err(StoreError::OtherFormat {
            database: "authored",
            ..
        })
    ));
}

/// An index with every group, and what it records of them.
fn index() -> (Connection, BTreeMap<String, GroupVersion>) {
    let conn = Connection::open_in_memory().unwrap();
    crate::sql_functions::register(&conn).unwrap();
    for group in GROUPS {
        group.run(&conn, 0).unwrap();
    }
    let versions = GROUPS
        .iter()
        .map(|g| (g.name.to_owned(), g.version()))
        .collect();
    record(&conn, &versions);
    (conn, versions)
}

fn record(conn: &Connection, versions: &BTreeMap<String, GroupVersion>) {
    let json = serde_json::to_string(versions).unwrap();
    crate::meta_set(conn, "group_versions", json).unwrap();
}

/// Remove the objects created by this step. Later index removals can
/// safely run again when this fixture opens.
fn take_back(
    conn: &Connection,
    versions: &mut BTreeMap<String, GroupVersion>,
    group: &str,
    step: &str,
) {
    for line in step.lines().filter(|line| line.starts_with("CREATE ")) {
        let mut words = line.split(' ').skip(1);
        let (kind, name) = (words.next().unwrap(), words.next().unwrap());
        conn.execute_batch(&format!("DROP {kind} {name}")).unwrap();
    }
    let declared = GROUPS.iter().find(|g| g.name == group).unwrap();
    versions.get_mut(group).unwrap().steps =
        declared.steps.iter().position(|sql| *sql == step).unwrap() as u32;
    record(conn, versions);
}

/// An SQL file the index lacks under the same rule runs in place, even in the
/// `parse` group, whose recreation would start the index empty.
#[test]
fn a_group_gains_a_later_file_and_keeps_its_rows() {
    let (fresh, mut versions) = index();
    let whole = schema_rows(&fresh, "main").unwrap();
    let conn = Connection::open_in_memory().unwrap();
    crate::sql_functions::register(&conn).unwrap();
    for group in GROUPS {
        let version = versions.get_mut(group.name).unwrap();
        version.steps = match group.name {
            "parse" => 5,
            "summary" => 3,
            "work_indexes" => 1,
            "capture_facts" => 2,
            "places" => 1,
            "live" => 2,
            _ => version.steps,
        };
        for step in &group.steps[..version.steps as usize] {
            conn.execute_batch(step).unwrap();
        }
    }
    record(&conn, &versions);
    conn.execute_batch(
        r#"INSERT INTO session(pk,id,origin,native_id,kind,cwd,commit_number,tool_error_counts)
             VALUES (1,'claude-code:s','claude-code','s','main','/src',1,'[["read",2]]');
           INSERT INTO checkout(path,ordinal,from_at,until_at,repository,holds_git)
             VALUES ('/src',1,NULL,50,'before',1),('/src',2,50,NULL,'after',1);
           INSERT INTO live_interval(session_pk,aspect,value,started_at,ended_at,closed_by,closed)
             VALUES (1,'activity','working',40,60,'event',x'01');
           INSERT INTO side_file(input,origin,kind,session_id,file,revision)
             VALUES ('output','claude-code','tool output','claude-code:s','claude-code:s/out',7);"#,
    )
    .unwrap();
    // The checkout at the start of the interval differs from the one at
    // its end. The old error pairs survive the rename until summarized.
    let answer = |counts: &str| {
        conn.query_row(
            &format!(
                "SELECT json_array(s.id, c.repository, l.value, l.ended_at - l.started_at,
                                   f.file, f.revision, json(s.{counts}))
                 FROM session s JOIN live_interval l ON l.session_pk = s.pk
                 JOIN checkout c ON c.path = s.cwd
                    AND (c.from_at IS NULL OR c.from_at <= l.started_at)
                    AND (c.until_at IS NULL OR l.started_at < c.until_at)
                 JOIN side_file f ON f.session_id = s.id"
            ),
            [],
            |r| r.get::<_, String>(0),
        )
        .unwrap()
    };
    let before = answer("tool_error_counts");
    assert_eq!(
        before,
        r#"["claude-code:s","before","working",20,"claude-code:s/out",7,[["read",2]]]"#
    );
    assert_ne!(schema_rows(&conn, "main").unwrap(), whole);
    assert_eq!(check_groups(&conn).unwrap(), GroupCheck::Current);
    assert_eq!(schema_rows(&conn, "main").unwrap(), whole);
    assert_eq!(answer("tool_counts"), before);
    let changes = conn.total_changes();
    assert_eq!(check_groups(&conn).unwrap(), GroupCheck::Current);
    assert_eq!(conn.total_changes(), changes);
}

#[test]
fn adding_or_losing_the_key_cache_never_requeues_inputs() {
    let (conn, mut versions) = index();
    conn.execute("INSERT INTO input_key(id) VALUES ('kept')", [])
        .unwrap();
    versions.remove("key_blocks");
    record(&conn, &versions);
    // First upgrade, then a rollback which dropped undeclared tables
    // while leaving their version stamps.
    for _ in 0..2 {
        conn.execute_batch("DROP TABLE row_key_block").unwrap();
        assert_eq!(
            check_groups(&conn).unwrap(),
            GroupCheck::Recompute(vec!["key_blocks"])
        );
        assert_eq!(
            crate::meta_get(&conn, "recompute_queue")
                .unwrap()
                .as_deref(),
            Some("[]")
        );
        assert_eq!(check_groups(&conn).unwrap(), GroupCheck::Current);
        assert!(
            conn.query_row("SELECT id='kept' FROM input_key", [], |row| row
                .get::<_, bool>(0))
                .unwrap()
        );
    }
}

#[test]
fn a_changed_rule_recreates_that_group_and_its_dependents_only() {
    let (conn, mut versions) = index();
    assert_eq!(check_groups(&conn).unwrap(), GroupCheck::Current);
    conn.execute("INSERT INTO input_key(id) VALUES ('kept')", [])
        .unwrap();
    versions.get_mut("summary").unwrap().rule += 1;
    record(&conn, &versions);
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

/// Another rule of `base` or `parse` starts an empty index: the other groups
/// depend on them, and dropping their tables would free most of the index's
/// pages one by one. So does a file with more steps than this build has. The
/// open path leaves the file as it was, every row and version in place.
#[test]
fn a_changed_base_or_parse_group_starts_the_index_empty_and_leaves_the_file_alone() {
    type Change = fn(&mut GroupVersion);
    let changes: [(&str, Change); 3] = [
        ("base", |v| v.rule += 1),
        ("parse", |v| v.rule += 1),
        ("parse", |v| v.steps += 1),
    ];
    for (group, change) in changes {
        let (conn, mut versions) = index();
        change(versions.get_mut(group).unwrap());
        record(&conn, &versions);
        let recorded = crate::meta_get(&conn, "group_versions").unwrap();
        let schema_before = schema_rows(&conn, "main").unwrap();
        let before = conn.total_changes();
        assert_eq!(check_groups(&conn).unwrap(), GroupCheck::StartEmpty);
        assert_eq!(conn.total_changes(), before);
        assert_eq!(schema_rows(&conn, "main").unwrap(), schema_before);
        assert_eq!(crate::meta_get(&conn, "group_versions").unwrap(), recorded);
    }
    let conn = Connection::open_in_memory().unwrap();
    GROUPS[0].run(&conn, 0).unwrap();
    crate::meta_set(&conn, "group_versions", "{}").unwrap();
    assert_eq!(check_groups(&conn).unwrap(), GroupCheck::StartEmpty);
}

#[test]
fn checking_a_byte_position_does_not_read_the_parser_payload() {
    use crate::parse_state::Read;
    use polylogue_model::chain::{ChainState, Outcomes, ParserState};
    let dir = tempfile::tempdir().unwrap();
    let conn = Connection::open(dir.path().join("index.db")).unwrap();
    crate::sql_functions::register(&conn).unwrap();
    for group in GROUPS {
        group.run(&conn, 0).unwrap();
    }
    conn.execute_batch("INSERT INTO input_key(pk,id,origin) VALUES (1,'rollout','codex')")
        .unwrap();
    let calls = (0..8192)
        .map(|id| (format!("call-{id}"), serde_json::json!({"answered":true})))
        .collect::<serde_json::Map<_, _>>();
    let state = ChainState::Parsed {
        version: "one".into(),
        parsed_to: 50,
        seen_to: 70,
        resume: Some(ParserState(Some(serde_json::json!({"calls":calls})))),
        counts: Outcomes::default(),
    };
    crate::parse_state::write(&conn, 1, 1, &state, None, 1).unwrap();
    let measure = |read: Read| {
        conn.execute_batch("PRAGMA shrink_memory").unwrap();
        let _ = crate::memory::take_page_reads(&conn);
        let value = read.recorded(&conn, "rollout", 1).unwrap();
        (value, crate::memory::take_page_reads(&conn).unwrap())
    };
    let (position, small) = measure(Read::Position);
    let (full, large) = measure(Read::Complete);
    assert_eq!(full, state);
    assert_eq!((position.parsed_to(), position.seen_to()), (50, 70));
    assert_eq!(position.version(), full.version());
    assert_eq!(position.counts(), full.counts());
    eprintln!("checkpoint page reads {large} to {small}");
    assert!(large > small);
}

#[test]
fn requesting_a_reread_keeps_the_visible_parser_provenance() {
    let conn = Connection::open_in_memory().unwrap();
    crate::sql_functions::register(&conn).unwrap();
    for group in GROUPS {
        group.run(&conn, 0).unwrap();
    }
    conn.execute_batch(
        "INSERT INTO input_key(pk,id,origin) VALUES (1,'multiplexed','browser-capture');
         INSERT INTO parse_state(input_pk,chain,state,parser_version,parsed_length,waiting,force_reparse)
         VALUES (1,1,'parsed','previous',50,0,1);",
    )
    .unwrap();
    let recorded = crate::parse_state::state_of_input(&conn, "multiplexed", 1).unwrap();
    assert_eq!(recorded.version(), Some("previous"));
    let scheduled = crate::parse_state::Read::Complete
        .scheduled(&conn, 1, 1)
        .unwrap();
    assert_eq!(
        polylogue_model::chain::parse_need(
            &scheduled,
            &polylogue_model::chain::ChainFacts {
                not_expanded: None,
                stored: 50,
                parser: Some("previous".to_owned()),
                finished: true,
            },
        ),
        polylogue_model::chain::ParseNeed::Whole,
    );
    crate::parse_state::write(&conn, 1, 1, &recorded, None, 1).unwrap();
    assert_eq!(
        crate::parse_state::Read::Complete
            .scheduled(&conn, 1, 1)
            .unwrap(),
        recorded
    );
}

/// An index from before side files were counted as they are written and the
/// changes of quota reports were counted: opening it runs the two files it
/// lacks, keeps every row and its identity, queues no work, and status has
/// the right figures at once and after the next write.
#[test]
fn an_index_from_before_the_status_totals_is_kept_and_counts_at_once() {
    use crate::fixture::writer::{WriterArchive, event, prose};
    use crate::measure::quota::{CurrentUse, current_cached};
    use polylogue_model::{QuotaLimit, QuotaReport, QuotaSample, QuotaWindow, Timestamp};

    const T0: i64 = 1_790_000_000_000;
    const HOUR: i64 = 3_600_000;
    let report = |at: i64, used: f64| {
        let mut stated = event("claude-code:watched", "quota_report", at, None);
        stated.data = serde_json::to_value(QuotaReport {
            report_id: format!("report-{at}"),
            sample: QuotaSample {
                windows: vec![QuotaWindow {
                    limit: QuotaLimit {
                        limit: "seven_day".into(),
                        minutes: polylogue_model::WEEK_MINUTES,
                        from_first_response: false,
                    },
                    used_percent: Some(used),
                    resets_at: Timestamp::from_unix_ms(T0 + 24 * HOUR),
                    status: None,
                }],
                ..Default::default()
            },
            measured_at: None,
        })
        .unwrap();
        stated
    };
    let side_files = |conn: &Connection, sql: &str| {
        conn.execute_batch(&format!(
            "INSERT INTO side_file(input,origin,kind,session_id) VALUES {sql}"
        ))
        .unwrap();
    };
    let status = |archive: &WriterArchive| {
        let reads = archive.reads().unwrap();
        let reader = reads.reader().unwrap();
        let side: Vec<_> = reader
            .side_files()
            .unwrap()
            .into_iter()
            .map(|side| (side.origin, side.kind, side.count, side.in_sessions))
            .collect();
        let used: Vec<_> = current_cached(&reader, T0 + HOUR, &[], &mut Default::default())
            .unwrap()
            .into_iter()
            .map(|window| match window.state {
                CurrentUse::Measured { used_percent, .. } => used_percent,
                other => panic!("no reading: {other:?}"),
            })
            .collect();
        (side, used)
    };
    let kept = |path: &Path| {
        let conn = crate::archive::open_read(path).unwrap();
        let counts: Vec<i64> = ["side_file", "event", "event_parse", "message", "session"]
            .iter()
            .map(|table| {
                conn.query_row(&format!("SELECT count(*) FROM {table}"), [], |r| r.get(0))
                    .unwrap()
            })
            .collect();
        (counts, crate::meta_get(&conn, "index_instance").unwrap())
    };

    let mut archive = WriterArchive::new();
    archive.events = vec![report(T0, 20.0), report(T0 - HOUR, 90.0)];
    archive.write("watched", prose("watched", 0, T0, "a question"));
    let before = std::cell::RefCell::new(None);
    let mut archive = archive.reopen_after(|path| {
        let conn = crate::archive::open_write(path, 16).unwrap();
        side_files(
            &conn,
            "('a','codex','task',NULL),('b','codex','task','codex:s'),('c','codex','plan',NULL)",
        );
        let stored = crate::meta_get(&conn, "group_versions").unwrap().unwrap();
        let mut versions = serde_json::from_str(&stored).unwrap();
        crate::sql_functions::register(&conn).unwrap();
        conn.execute_batch("ALTER TABLE session RENAME COLUMN tool_counts TO tool_error_counts")
            .unwrap();
        conn.execute_batch(
            "DROP TRIGGER capture_minute; DROP INDEX capture_newest;
            ALTER TABLE catch_up_order DROP COLUMN seen_at; DROP TRIGGER output_file_named;",
        )
        .unwrap();
        for (group, step) in [
            (
                "capture_facts",
                include_str!("index/capture_facts/0002-side_file_totals.sql"),
            ),
            ("parse", include_str!("index/parse/0011-path-probes.sql")),
            (
                "parse",
                include_str!("index/parse/0010-session-headers.sql"),
            ),
            ("parse", include_str!("index/parse/0005-quota_reports.sql")),
        ] {
            take_back(&conn, &mut versions, group, step);
        }
        let left: i64 = conn
            .query_row(
                "SELECT count(*) FROM sqlite_schema
                 WHERE name LIKE 'side_file_totals%' OR name LIKE 'quota_report%'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(left, 0);
        drop(conn);
        *before.borrow_mut() = Some(kept(path));
    });

    let index = archive.archive.paths().index_db();
    assert_eq!(Some(kept(&index)), before.take());
    let started: (i64, bool) = crate::archive::open_read(&index)
        .unwrap()
        .query_row(
            "SELECT count(seen_at), max(seen_at) = max(observed_at) / 60000 * 60000
             FROM catch_up_order WHERE format='claude-code'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap();
    assert_eq!(
        started,
        (1, true),
        "only the newest input states an admission"
    );
    let rows = kept(&index).0;
    assert!(rows[0] == 3 && rows[1..].iter().all(|n| *n > 0), "{rows:?}");
    let conn = crate::archive::open_read(&index).unwrap();
    let queue = crate::meta_get(&conn, groups::RECOMPUTE_QUEUE).unwrap();
    assert_eq!(queue.as_deref(), Some("[]"));
    assert_eq!(check_groups(&conn).unwrap(), GroupCheck::Current);
    drop(conn);
    let task = |count, in_sessions| ("codex".to_owned(), "task".to_owned(), count, in_sessions);
    let plan = ("codex".to_owned(), "plan".to_owned(), 1, 0);
    assert_eq!(
        status(&archive),
        (vec![task(2, 1), plan.clone()], vec![20.0])
    );

    side_files(
        &crate::archive::open_write(&index, 16).unwrap(),
        "('d','codex','task','codex:s')",
    );
    archive.events = vec![report(T0 + 1, 30.0)];
    archive.write("watched", prose("watched", 1, T0 + 1, "another"));
    assert_eq!(status(&archive), (vec![task(3, 2), plan], vec![30.0]));
}

/// A file that states two messages under the same foreign parent can lend
/// it only to the message without a local parent. The endpoint arrives
/// after the upgrade, then the owner drops its other claim.
#[test]
fn existing_shared_messages_keep_their_parent_dependencies_on_upgrade() {
    use crate::fixture::writer::{WriterArchive, prose, sid};
    use polylogue_model::{Session, SessionKind};

    let mut w = WriterArchive::new();
    let local = prose("s", 0, 1000, "local").remove(0);
    let foreign = prose("r", 0, 1100, "foreign").remove(0);
    let mut first = prose("s", 1, 1200, "first").remove(0);
    first.parent = Some(local.id.clone());
    let second = prose("s", 2, 1300, "second").remove(0);
    w.write("s", vec![local, first.clone(), second.clone()]);
    let other = || Session::new(sid("r"), SessionKind::Subagent);
    let mut shared = vec![first.clone(), second];
    for message in &mut shared {
        message.session = sid("r");
        message.parent = Some(foreign.id.clone());
    }
    w.write_session(other(), shared);
    let claims = |w: &WriterArchive| {
        w.rows(
            "SELECT p.apart,m.parent_id FROM message_parse p JOIN message m ON m.pk=p.message_pk
         WHERE p.session_id='claude-code:r' AND p.message_id GLOB 'claude-code:s-*' ORDER BY m.id",
        )
    };
    let before = claims(&w);
    assert_eq!(before[0]["apart"], 2);
    assert_eq!(before[1]["apart"], 1);
    assert!(before[1]["parent_id"].is_null());
    let mut w = w.reopen_after(|path| {
        let conn = crate::archive::open_write(path, 16).unwrap();
        let stored = crate::meta_get(&conn, "group_versions").unwrap().unwrap();
        let mut versions = serde_json::from_str(&stored).unwrap();
        conn.execute(
            "UPDATE message_parse SET apart=2 WHERE session_id='claude-code:r'",
            [],
        )
        .unwrap();
        for step in [
            include_str!("index/parse/0011-path-probes.sql"),
            include_str!("index/parse/0010-session-headers.sql"),
            include_str!("index/parse/0008-parent_readers.sql"),
        ] {
            take_back(&conn, &mut versions, "parse", step);
        }
    });
    assert_eq!(claims(&w), before);
    let pool = w.reads().unwrap();
    let reader = pool.reader().unwrap();
    assert_eq!(
        reader.shown_elsewhere(&sid("r")).unwrap().0,
        vec![(sid("s"), 2)]
    );
    drop(reader);
    drop(pool);
    w.write_session(other(), vec![foreign.clone()]);
    let now = claims(&w);
    assert_eq!(now[0], before[0]);
    assert_eq!(now[1]["parent_id"], foreign.id.to_string());
    first.parent = None;
    w.write_snapshot_at("s", 1, vec![first]);
    assert_eq!(claims(&w)[0], now[1]);
}

#[test]
fn claude_copy_upgrade_rereads_only_imports_and_chains_with_overlapping_responses() {
    use crate::fixture::writer::{WriterArchive, message, row, shell_block, sid};
    use polylogue_model::{Alias, Output, Role, Session, SessionKind};
    use serde_json::json;

    let mut archive = WriterArchive::new();
    let statement = |name: &str| {
        let mut record = row(
            0,
            message(
                name,
                "agent-child",
                Role::Assistant,
                1000,
                vec![shell_block("check", "cargo test")],
            ),
        );
        record.response = Some("response".into());
        record.end = 1;
        Output {
            sessions: vec![Session::new(sid("agent-child"), SessionKind::Subagent)],
            messages: vec![record],
            ..Default::default()
        }
    };
    let partial = statement("part");
    let mut whole = statement("first");
    whole.aliases.push(Alias {
        offset: 1,
        end: 2,
        name: partial.messages[0].message.id.clone(),
        target: Some(whole.messages[0].message.id.clone()),
    });
    let count = |archive: &WriterArchive| {
        archive
            .rows("SELECT tool_call_count AS calls FROM session WHERE id='claude-code:agent-child'")
    };
    archive.write_output("parent", "claude-code", "/p/parent", partial, 1);
    archive.write_output("child", "claude-code", "/p/child", whole.clone(), 2);
    assert_eq!(count(&archive), [json!({"calls":1})]);
    {
        let conn = crate::archive::open_write(&archive.archive.index_db(), 64).unwrap();
        conn.execute_batch(
            "INSERT INTO input_key(id,origin,route) VALUES ('import','claude-code','copy'),('unrelated','codex','copy');
             INSERT INTO parse_state(input_pk,chain,state,parser_version,parsed_length,waiting)
             SELECT pk,1,'parsed','previous',20,0 FROM input_key WHERE route='copy';"
        ).unwrap();
        conn.execute_batch(include_str!("index/parse/0009-claude_copies.sql"))
            .unwrap();
        let pending: Vec<String> = conn
            .prepare(
                "SELECT k.id FROM parse_state p JOIN input_key k ON k.pk=p.input_pk
             WHERE p.force_reparse=1 ORDER BY k.id",
            )
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        assert_eq!(pending, ["child", "import"]);
    }
    // A replacement may change only the alias, leaving both bodies intact.
    archive.reparse_output("child", statement("first"), true);
    assert_eq!(count(&archive), [json!({"calls":2})]);
    archive.reparse_output("child", whole, true);
    assert_eq!(count(&archive), [json!({"calls":1})]);
}

#[test]
fn dropping_a_retired_group_forgets_its_stamp_and_queue_entry_together() {
    let (conn, mut versions) = index();
    let current = crate::meta_get(&conn, "group_versions").unwrap();
    conn.execute_batch("CREATE TABLE obsolete(id INTEGER);")
        .unwrap();
    versions.insert("obsolete".into(), GroupVersion { rule: 1, steps: 1 });
    record(&conn, &versions);
    crate::meta_set(&conn, "recompute_queue", r#"["obsolete","summary"]"#).unwrap();
    assert_eq!(check_groups(&conn).unwrap(), GroupCheck::Current);
    assert!(!conn.table_exists(None, "obsolete").unwrap());
    assert_eq!(crate::meta_get(&conn, "group_versions").unwrap(), current);
    assert_eq!(
        crate::meta_get(&conn, "recompute_queue")
            .unwrap()
            .as_deref(),
        Some(r#"["summary"]"#)
    );
    let before = conn.total_changes();
    assert_eq!(check_groups(&conn).unwrap(), GroupCheck::Current);
    assert_eq!(conn.total_changes(), before);
}

#[test]
fn splitting_link_publication_is_atomic_and_preserves_pending_edits() {
    let conn = Connection::open_in_memory().unwrap();
    crate::sql_functions::register(&conn).unwrap();
    for group in GROUPS {
        if group.name == "summary" {
            conn.execute_batch(&group.steps[..2].concat()).unwrap();
        } else {
            group.run(&conn, 0).unwrap();
        }
    }
    let mut versions: BTreeMap<_, _> = GROUPS
        .iter()
        .map(|g| (g.name.to_owned(), g.version()))
        .collect();
    versions.get_mut("summary").unwrap().steps = 2;
    record(&conn, &versions);
    conn.execute_batch(
        "INSERT INTO session(pk,id,origin,native_id,kind,commit_number) VALUES
          (1,'claude-code:a','claude-code','a','main',7),
          (2,'claude-code:b','claude-code','b','main',8),
          (3,'claude-code:c','claude-code','c','main',9);
         INSERT INTO summary_state VALUES
          ('ordered',1,'ordered-cd128ab3d2323263'),('session',1,'8'),
          ('ordered',2,'ordered-cd128ab3d2323263'),
          ('ordered',3,'unrelated');
         INSERT INTO summary_pending(session_pk,from_order,marked) VALUES(2,X'04',3);
         INSERT INTO summary_resume VALUES (1,X'02',1,X'04');
         CREATE TRIGGER interrupt BEFORE UPDATE OF version ON summary_state
           BEGIN SELECT raise(ABORT,'simulated stop'); END;",
    )
    .unwrap();
    let stamps = || {
        conn.query_row("SELECT group_concat(name||'='||version,',' ORDER BY name) FROM summary_state WHERE session_pk=1",[],|row| row.get::<_,String>(0)).unwrap()
    };
    assert!(check_groups(&conn).is_err());
    assert_eq!(stamps(), "ordered=ordered-cd128ab3d2323263,session=8");
    conn.execute_batch("DROP TRIGGER interrupt").unwrap();
    assert_eq!(check_groups(&conn).unwrap(), GroupCheck::Current);
    assert_eq!(
        stamps(),
        "counts=4,inputs=8,links=5,live=3,session_span=7,title=1,values=4,work=2"
    );
    let evidence: (i64, i64, String, String) = conn
        .query_row(
            "SELECT (SELECT count(*) FROM summary_state WHERE name='links'),
           (SELECT count(*) FROM summary_state WHERE name='inputs' OR session_pk=3),
           (SELECT hex(state) FROM summary_resume WHERE session_pk=1),
           (SELECT marked||'-'||hex(from_order) FROM summary_pending WHERE session_pk=2)",
            [],
            |row| <(_, _, _, _)>::try_from(row),
        )
        .unwrap();
    assert_eq!(evidence, (2, 1, "04".into(), "3-04".into()));
    assert!(
        conn.query_row(
            "SELECT message_from=X'' FROM summary_pending WHERE session_pk=2",
            [],
            |r| r.get::<_, bool>(0)
        )
        .unwrap()
    );
    let before = conn.total_changes();
    assert_eq!(check_groups(&conn).unwrap(), GroupCheck::Current);
    assert_eq!(conn.total_changes(), before);
}
