//! Test connections laid out as the authored and query writers' are: main
//! `:memory:`, with in-memory archive files attached under their schema names
//! (`inputs`, `authored`, `queries`) and created from the shipped schema.
use rusqlite::Connection;

/// Attaches an in-memory `file` without rows under its schema name.
pub(crate) fn attach(conn: &Connection, file: &crate::schema::ArchiveFile) {
    let schema = file.schema.name();
    conn.execute_batch(&format!("ATTACH DATABASE ':memory:' AS {schema}"))
        .unwrap();
    conn.execute_batch(&qualified(&current(file), schema))
        .unwrap();
}

/// A connection with empty `inputs`, `authored` and `queries` files attached.
pub(crate) fn archive() -> Connection {
    let conn = Connection::open_in_memory().unwrap();
    conn.pragma_update(None, "foreign_keys", true).unwrap();
    crate::sql_functions::register(&conn).unwrap();
    attach(&conn, &crate::schema::INPUTS);
    attach(&conn, &crate::schema::AUTHORED);
    attach(&conn, &crate::schema::QUERIES);
    conn
}

/// The statements that create what a file at this build's version holds,
/// whatever steps led there.
fn current(file: &crate::schema::ArchiveFile) -> String {
    let conn = crate::schema::laid_out(file.steps).unwrap();
    let mut statements = conn
        .prepare("SELECT sql || ';' FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite~_%' ESCAPE '~' ORDER BY rowid")
        .unwrap();
    let statements = statements
        .query_map([], |row| row.get::<_, String>(0))
        .unwrap()
        .collect::<rusqlite::Result<Vec<_>>>()
        .unwrap();
    statements.join("\n")
}

/// SQL written unqualified, made to create its objects in `schema`: each
/// `CREATE TABLE|INDEX|UNIQUE INDEX|VIEW|TRIGGER` and `ALTER TABLE` at the
/// start of a line names `schema`. The schema files start each statement on
/// its own line.
fn qualified(sql: &str, schema: &str) -> String {
    let mut out = String::with_capacity(sql.len() + 64);
    for line in sql.lines() {
        let mut done = false;
        for head in [
            "CREATE TABLE ",
            "CREATE UNIQUE INDEX ",
            "CREATE INDEX ",
            "CREATE VIEW ",
            "CREATE TRIGGER ",
            "CREATE VIRTUAL TABLE ",
            "ALTER TABLE ",
            "DROP TABLE ",
            "INSERT INTO ",
            "UPDATE ",
        ] {
            if let Some(rest) = line.strip_prefix(head) {
                out.push_str(head);
                out.push_str(schema);
                out.push('.');
                out.push_str(rest);
                done = true;
                break;
            }
        }
        if !done {
            out.push_str(line);
        }
        out.push('\n');
    }
    out
}

/// A connection with `authored` attached from the file at `path`, created
/// from the schema when new, and empty in-memory `inputs` and `queries`.
pub(crate) fn archive_at(path: &std::path::Path) -> Connection {
    let conn = Connection::open_in_memory().unwrap();
    conn.pragma_update(None, "foreign_keys", true).unwrap();
    crate::sql_functions::register(&conn).unwrap();
    attach(&conn, &crate::schema::INPUTS);
    let new = !path.exists();
    conn.execute("ATTACH DATABASE ?1 AS authored", [path.to_str().unwrap()])
        .unwrap();
    if new {
        conn.execute_batch(&qualified(&current(&crate::schema::AUTHORED), "authored"))
            .unwrap();
    }
    attach(&conn, &crate::schema::QUERIES);
    conn
}

/// A writing connection on an archive home's files, laid out as the
/// authored and query writers' connections are: main `:memory:`, with
/// inputs.db, authored.db and queries.db attached under their schema names.
pub(crate) fn writer(paths: &crate::paths::HomePaths) -> Connection {
    let conn = Connection::open_in_memory().unwrap();
    conn.pragma_update(None, "foreign_keys", true).unwrap();
    crate::sql_functions::register(&conn).unwrap();
    for (schema, path) in [
        ("inputs", paths.inputs_db()),
        ("authored", paths.authored_db()),
        ("queries", paths.queries_db()),
    ] {
        conn.execute(
            &format!("ATTACH DATABASE ?1 AS {schema}"),
            [path.to_str().unwrap()],
        )
        .unwrap();
    }
    conn
}
