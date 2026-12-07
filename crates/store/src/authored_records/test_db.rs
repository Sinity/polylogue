//! Test connections laid out as the authored and query writers' are: main
//! `:memory:`, with in-memory archive files attached under their schema names
//! (`inputs`, `authored`, `queries`) and created from the shipped schema.
use rusqlite::Connection;

/// The schema's statements with each created table and index named in
/// `schema`, as a file attached under that name needs them.
fn qualified(sql: &str, schema: &str) -> String {
    sql.lines()
        .map(|line| {
            for prefix in [
                "CREATE TABLE ",
                "CREATE UNIQUE INDEX ",
                "CREATE INDEX ",
                "ALTER TABLE ",
                "UPDATE ",
            ] {
                if let Some(rest) = line.strip_prefix(prefix) {
                    return format!("{prefix}{schema}.{rest}");
                }
            }
            line.to_owned()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Attaches an empty in-memory file as `schema` and creates `sql` in it.
pub(crate) fn attach(conn: &Connection, schema: &str, sql: &str) {
    conn.execute_batch(&format!("ATTACH DATABASE ':memory:' AS {schema}"))
        .unwrap();
    conn.execute_batch(&qualified(sql, schema)).unwrap();
}

/// A connection with empty `inputs`, `authored` and `queries` files attached.
pub(crate) fn archive() -> Connection {
    let conn = Connection::open_in_memory().unwrap();
    conn.pragma_update(None, "foreign_keys", true).unwrap();
    crate::sql_functions::register(&conn).unwrap();
    attach(&conn, "inputs", &current(&crate::schema::INPUTS));
    attach(&conn, "authored", &current(&crate::schema::AUTHORED));
    attach(&conn, "queries", &current(&crate::schema::QUERIES));
    conn
}

/// A file's schema at this build's format: its base and every addition.
fn current(file: &crate::schema::ArchiveFile) -> String {
    std::iter::once(file.base)
        .chain(file.additions.iter().copied())
        .collect::<Vec<_>>()
        .join("\n")
}

/// A connection with `authored` attached from the file at `path`, created
/// from the schema when new, and empty in-memory `inputs` and `queries`.
pub(crate) fn archive_at(path: &std::path::Path) -> Connection {
    let conn = Connection::open_in_memory().unwrap();
    conn.pragma_update(None, "foreign_keys", true).unwrap();
    crate::sql_functions::register(&conn).unwrap();
    attach(&conn, "inputs", &current(&crate::schema::INPUTS));
    let new = !path.exists();
    conn.execute("ATTACH DATABASE ?1 AS authored", [path.to_str().unwrap()])
        .unwrap();
    if new {
        conn.execute_batch(&qualified(&current(&crate::schema::AUTHORED), "authored"))
            .unwrap();
    }
    attach(&conn, "queries", &current(&crate::schema::QUERIES));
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
