//! The fixtures hold rows the releases before these formats wrote, with
//! invented content.
use super::super::{AUTHORED, ArchiveFile, Conversion, QUERIES, archive_file};
use super::*;
use crate::StoreError;
use crate::authored_records::{known_request, pack};
use crate::index::file::ArchiveId;
use crate::query_objects::{lookup_run, query_object_on};
use polylogue_query::plan::query_id_from_reference;
use rusqlite::types::Value as Cell;
use serde_json::json;

/// The query an earlier build stored as this JSON, in its present form.
pub(crate) fn present(stored: &str) -> QueryObject {
    let id = serde_json::from_str::<Value>(stored).unwrap()["id"].clone();
    let StoredQuery { root, .. } = serde_json::from_str(stored).unwrap();
    root.object(serde_json::from_value(id).unwrap()).unwrap()
}

fn id() -> ArchiveId {
    ArchiveId("0123456789abcdef0123456789abcdef".into())
}

fn attached(path: &std::path::Path, schema: &str) -> Connection {
    let conn = Connection::open_in_memory().unwrap();
    conn.execute(
        "ATTACH DATABASE ?1 AS ?2",
        params![path.to_str().unwrap(), schema],
    )
    .unwrap();
    conn
}

/// Writes the rows of one table, records packed as the builds packed them.
fn insert(conn: &Connection, table: &str, rows: &Value) {
    for row in rows.as_array().unwrap() {
        let row = row.as_object().unwrap();
        let names: Vec<&str> = row.keys().map(String::as_str).collect();
        let marks = vec!["?"; names.len()].join(",");
        let cells = row.iter().map(|(name, value)| match value {
            Value::Null => Cell::Null,
            Value::Number(number) => Cell::Integer(number.as_i64().unwrap()),
            Value::String(text) if name != "definition" && !name.ends_with("_record") => {
                Cell::Text(text.clone())
            }
            record => Cell::Blob(pack(record).unwrap()),
        });
        conn.execute(
            &format!(
                "INSERT INTO queries.{table}({}) VALUES ({marks})",
                names.join(",")
            ),
            rusqlite::params_from_iter(cells),
        )
        .unwrap();
    }
}

/// Every cell of a table, in key order.
fn cells(conn: &Connection, columns: &str, table: &str) -> Vec<Vec<Cell>> {
    let mut statement = conn
        .prepare(&format!("SELECT {columns} FROM {table} ORDER BY 1, 2"))
        .unwrap();
    let count = statement.column_count();
    statement
        .query_map([], |row| (0..count).map(|n| row.get(n)).collect())
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap()
}

fn fixture() -> Value {
    serde_json::from_str(include_str!("../tests/fixtures/queries-before-text.json")).unwrap()
}

/// A `queries.db` as the last release left it.
fn queries_before_text(path: &std::path::Path) -> Connection {
    const BEFORE: ArchiveFile = ArchiveFile {
        additions: &[],
        conversions: &[],
        ..QUERIES
    };
    let conn = attached(path, "queries");
    archive_file::open(&conn, &BEFORE, None, &id()).unwrap();
    let rows = fixture();
    for table in ["query", "query_dependency", "query_run"] {
        insert(&conn, table, &rows[table]);
    }
    conn
}

fn unreadable(conn: &Connection, table: &str) -> Vec<Vec<Cell>> {
    cells(
        conn,
        "unreadable, count(*)",
        &format!("queries.{table} WHERE unreadable IS NOT NULL GROUP BY unreadable"),
    )
}

#[test]
fn queries_of_the_last_release_are_read_and_run_from_their_text() {
    let dir = tempfile::tempdir().unwrap();
    let conn = queries_before_text(&dir.path().join("queries.db"));
    const RUN: &str = "id,binding_hash,run_hash,query,query_reference,started_at,read_position,author,via,outcome,count,exact,finished_at,outcome_record,commit_number";
    let runs = cells(&conn, RUN, "queries.query_run");
    let definitions = cells(&conn, "hash,definition", "queries.query");
    let begun = cells(
        &conn,
        "id,begin_record",
        "queries.query_run WHERE query IS NOT NULL",
    );
    assert_eq!(
        archive_file::open(&conn, &QUERIES, Some(1), &id()).unwrap(),
        2
    );

    let fixture = fixture();
    let labels = &fixture["labels"];
    let hash = |label: &str| labels[label].as_str().unwrap().to_owned();
    let object = |hash: &str| query_object_on(&conn, hash).unwrap().unwrap();
    let named = |label: &str| match &object(&hash(label)).edges[..] {
        [polylogue_model::query_objects::QueryEdge::Saved { query }] => query.to_string(),
        edges => panic!("{edges:?}"),
    };
    let nested = named("named");
    assert_eq!(
        object(&hash("named")).text,
        format!("query:{nested} | limit 5")
    );
    // A saved query a definition names was stored only inside it.
    let [polylogue_model::query_objects::QueryEdge::Saved { query: project }] =
        object(&nested).edges[..]
    else {
        panic!("the nested query names one saved query");
    };
    assert_eq!(
        object(&nested).text,
        format!("query:{project} | sort by title asc")
    );
    for label in ["plain", "word", "named", "inline", "field", "changed"] {
        let plan = crate::selection::stored_plan(
            &conn,
            &conn,
            None,
            query_id_from_reference(&format!("query:{}", hash(label))).unwrap(),
        )
        .unwrap()
        .unwrap();
        assert_eq!(plan.query_id().to_string(), hash(label), "{label}");
    }
    assert_eq!(
        object(&hash("result")).text,
        "result:\"kept\" | where title:\"synthetic\""
    );

    // What was asked, when, by whom and with which result is as it was.
    assert_eq!(cells(&conn, RUN, "queries.query_run"), runs);
    let mut readable = 0;
    for row in fixture["query_run"].as_array().unwrap() {
        let id = polylogue_model::RunId::parse(row["id"].as_str().unwrap()).unwrap();
        let before = &row["begin_record"];
        if before["binding"]["kind"] != "original" {
            continue;
        }
        let run = lookup_run(&conn, &id).unwrap().unwrap();
        let execution = run.binding.original().unwrap();
        let replay = &before["binding"]["execution"]["replay"];
        assert_eq!(execution.replay.original_text, replay["original_text"]);
        assert_eq!(
            execution.replay.definitions.len(),
            replay["definitions"].as_array().unwrap().len()
        );
        assert_eq!(
            execution.query_options.here.as_ref().unwrap().repositories,
            [format!("root:{}", "a".repeat(40))]
        );
        readable += 1;
    }
    assert_eq!(readable, 9);

    // A question about a unit that is gone keeps its runs and its bytes.
    let removed = query_object_on(&conn, &hash("removed")).unwrap_err();
    assert!(
        removed
            .to_string()
            .contains("it uses a unit or field that no longer exists"),
        "{removed}"
    );
    assert_eq!(
        unreadable(&conn, "query"),
        [vec![Cell::Text("no_text".into()), Cell::Integer(1)]]
    );
    assert!(unreadable(&conn, "query_run").is_empty());
    assert_eq!(
        cells(&conn, "hash,definition", "queries.query_before_text"),
        definitions
    );
    assert_eq!(
        cells(&conn, "id,begin_record", "queries.query_run_before_text"),
        begun
    );

    let changes = conn.total_changes();
    archive_file::open(&conn, &QUERIES, Some(2), &id()).unwrap();
    assert_eq!(conn.total_changes(), changes);
}

#[test]
fn records_that_cannot_be_converted_keep_their_bytes_and_the_file_opens() {
    let dir = tempfile::tempdir().unwrap();
    let conn = queries_before_text(&dir.path().join("queries.db"));
    let fixture = fixture();
    let hash = |label: &str| fixture["labels"][label].as_str().unwrap().to_owned();
    // The stored form reads as another query under this build.
    let mut other = fixture["query"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["hash"] == hash("inline"))
        .unwrap()["definition"]
        .clone();
    other["normal_form"] = json!({"meant": "something else"});
    let meant: identity::QueryId = identity::query_id_from_normal_form(
        &other["normal_form"],
        &serde_json::from_value(other["parameters"].clone()).unwrap(),
    )
    .unwrap();
    other["id"] = serde_json::to_value(meant).unwrap();
    insert(
        &conn,
        "query",
        &json!([{"hash": meant.to_string(), "normal_form": "{}", "definition": other, "commit_number": 90}]),
    );
    let run = fixture["query_run"][0]["id"].as_str().unwrap();
    let damaged = b"not a record";
    conn.execute(
        "UPDATE queries.query SET definition=?2 WHERE hash=?1",
        params![hash("word"), damaged],
    )
    .unwrap();
    conn.execute(
        "UPDATE queries.query_run SET begin_record=?2 WHERE id=?1",
        params![run, damaged],
    )
    .unwrap();
    archive_file::open(&conn, &QUERIES, Some(1), &id()).unwrap();

    let counted = |why: &str| vec![Cell::Text(why.into()), Cell::Integer(1)];
    assert_eq!(
        unreadable(&conn, "query"),
        ["damaged", "no_text", "other_meaning"].map(counted)
    );
    assert_eq!(unreadable(&conn, "query_run"), [counted("damaged")]);
    let kept: (Vec<u8>, Vec<u8>) = conn
        .query_row(
            "SELECT r.begin_record, q.definition FROM queries.query_run r, queries.query_before_text q
             WHERE r.id=?1 AND q.hash=?2",
            [run, &hash("word")],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(kept, (damaged.to_vec(), damaged.to_vec()));
    let id = polylogue_model::RunId::parse(run).unwrap();
    for error in [
        lookup_run(&conn, &id).unwrap_err(),
        query_object_on(&conn, &hash("word")).unwrap_err(),
        query_object_on(&conn, &meant.to_string()).unwrap_err(),
    ] {
        assert!(
            matches!(error, StoreError::ReferenceUnavailable { .. }),
            "{error}"
        );
    }

    // Asked again, the question is stored in its present form.
    let object = polylogue_query::plan::prepare("\"pages\"", &Bindings::default())
        .unwrap()
        .query_object()
        .unwrap();
    assert_eq!(object.id.to_string(), hash("word"));
    crate::query_objects::apply_objects(&conn, std::slice::from_ref(&object), 99).unwrap();
    assert_eq!(
        query_object_on(&conn, &hash("word")).unwrap().unwrap(),
        object
    );
}

#[test]
fn an_interrupted_conversion_leaves_the_file_at_its_format() {
    fn stopped(conn: &Connection, schema: &str) -> Result<()> {
        queries(conn, schema)?;
        Err(StoreError::internal("stopped before the commit"))
    }
    const STOPPED: ArchiveFile = ArchiveFile {
        conversions: &[Conversion {
            format: 2,
            run: stopped,
        }],
        ..QUERIES
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("queries.db");
    let conn = queries_before_text(&path);
    let tables = ["queries.query", "queries.query_run"];
    let before = tables.map(|table| cells(&conn, "*", table));
    archive_file::open(&conn, &STOPPED, Some(1), &id()).unwrap_err();
    drop(conn);
    let conn = attached(&path, "queries");
    assert_eq!(tables.map(|table| cells(&conn, "*", table)), before);
    assert_eq!(
        archive_file::open(&conn, &QUERIES, Some(1), &id()).unwrap(),
        2
    );
}

#[test]
fn a_line_request_repeated_after_the_conversion_gets_its_first_receipt() {
    const BEFORE: ArchiveFile = ArchiveFile {
        additions: AUTHORED.additions.split_at(9).0,
        ..AUTHORED
    };
    let fixture: Value = serde_json::from_str(include_str!(
        "../tests/fixtures/line-request-before-text.json"
    ))
    .unwrap();
    let mut line: Value =
        serde_json::from_str(fixture["original_request"].as_str().unwrap()).unwrap();
    line["write"]["retained"]["binding"]["query_options"]["here"] =
        json!({"paths": ["/home/op/morrow"], "repo_roots": ["a".repeat(40)]});
    // One of a form this build does not know, and one that holds no line.
    let mut odd = line.clone();
    odd["id"] = json!("odd");
    odd["write"]["retained"]["binding"]["replay"]["later"] = json!(1);
    let note = crate::fixture::authored::operator_request(
        "note".into(),
        polylogue_model::user::UserWrite::Assert {
            annotations: vec![],
        },
    );
    let note = serde_json::to_value(note).unwrap();

    let dir = tempfile::tempdir().unwrap();
    let conn = attached(&dir.path().join("authored.db"), "authored");
    crate::sql_functions::register(&conn).unwrap();
    assert_eq!(archive_file::open(&conn, &BEFORE, None, &id()).unwrap(), 10);
    let hash = polylogue_model::BlobHash::parse(fixture["request_hash"].as_str().unwrap()).unwrap();
    for request in [&line, &odd, &note] {
        let id = request["id"].as_str().unwrap();
        conn.execute(
            "INSERT INTO authored.request(id,content_hash,created_at,request,outcome,effect,commit_number)
             VALUES (?1,?2,1,?3,?4,?5,1)",
            params![
                id,
                &hash.0[..],
                pack(request).unwrap(),
                pack(&json!({"id": id, "repeat": false})).unwrap(),
                pack(&polylogue_model::authored::AuthoredEffect::default()).unwrap()
            ],
        )
        .unwrap();
    }
    let before = cells(&conn, "*", "authored.request");
    archive_file::open(&conn, &AUTHORED, Some(10), &id()).unwrap();

    let after = cells(&conn, "*", "authored.request");
    let changed: Vec<_> = before
        .iter()
        .zip(&after)
        .filter(|(before, after)| before != after)
        .collect();
    let [(was, is)] = changed[..] else {
        panic!("one request changes, not {}", changed.len());
    };
    assert_eq!(was[0], Cell::Text("f4-save-0".into()));
    assert_eq!(
        cells(&conn, "*", "authored.request_before_text"),
        [vec![was[0].clone(), was[3].clone()]]
    );
    // Only the named fields differ, and the identity hash stays.
    assert_eq!((&was[..3], &was[4..]), (&is[..3], &is[4..]));
    let binding = &mut line["write"]["retained"]["binding"];
    let replay = binding["replay"].as_object_mut().unwrap();
    replay.remove("bound_ast").unwrap();
    replay.remove("source_outputs").unwrap();
    binding["query_options"]["here"] =
        json!({"paths": ["/home/op/morrow"], "repositories": [format!("root:{}", "a".repeat(40))]});
    let Cell::Blob(record) = &is[3] else {
        panic!("a request is stored packed");
    };
    let stored: Value = crate::encoding::unpack_json(record).unwrap();
    assert_eq!(stored, line);

    // The caller repeats its request without what the first answer resolved.
    let mut repeated: UserRequest = serde_json::from_value(line).unwrap();
    repeated.write = repeated.write.intent();
    let receipt = known_request(&conn, &repeated).unwrap().unwrap();
    assert_eq!(receipt.outcome.id, "f4-save-0");
    repeated.machine = "another-machine".into();
    assert!(matches!(
        known_request(&conn, &repeated),
        Err(StoreError::Conflict(_))
    ));

    // The run it was answered from was accepted under other declarations.
    let polylogue_model::user::UserWrite::ResolveLine { retained, .. } = receipt.request.write
    else {
        panic!("a line request");
    };
    assert!(matches!(
        plan::check_declarations(&retained.unwrap().binding.replay),
        Err(polylogue_query::QueryError::StaleCursor { .. })
    ));
}
