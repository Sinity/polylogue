//! The stored layouts. An archive file's layout is its numbered SQL files,
//! run in order; its `user_version` is how many of them it has, and nothing
//! else records that ([`archive_file`]). The index's tables are in groups,
//! each with numbered files of its own and a rule version ([`groups`]).
//!
//! A numbered file is never edited once a release has it: a change is the
//! next file. `xtask schema-history` refuses anything else.
use crate::source::ArchiveSchema;
use crate::{Result, StoreError};
use rusqlite::Connection;
use std::collections::HashSet;

pub mod archive_file;
pub mod groups;

pub use groups::{
    BASE_VERSION, CAPTURE_FACTS_VERSION, GROUPS, Group, GroupCheck, GroupVersion, LIVE_VERSION,
    PARSE_ROWS_VERSION, SEARCH_VERSION, SUMMARY_TABLES_VERSION, check_groups, create_index,
};

/// The index's `application_id`, "PLix". Each archive file has its own, so
/// one put in another's place is refused.
pub const INDEX_ID: i32 = 0x504c_6978;

/// The full-text files' tables.
pub const SEARCH: &str = include_str!("schema/index/search/files.sql");

/// One archive file and the SQL files that make it.
pub struct ArchiveFile {
    pub schema: ArchiveSchema,
    pub application_id: i32,
    pub steps: &'static [&'static str],
}

impl ArchiveFile {
    /// The version this build writes, and the newest it reads.
    pub const fn version(&self) -> u32 {
        self.steps.len() as u32
    }
}

/// "PLin".
pub const INPUTS: ArchiveFile = ArchiveFile {
    schema: ArchiveSchema::Inputs,
    application_id: 0x504c_696e,
    steps: &[
        include_str!("schema/inputs/0001.sql"),
        include_str!("schema/inputs/0002-entries.sql"),
    ],
};
/// "PLau".
pub const AUTHORED: ArchiveFile = ArchiveFile {
    schema: ArchiveSchema::Authored,
    application_id: 0x504c_6175,
    steps: &[
        include_str!("schema/authored/0001.sql"),
        include_str!("schema/authored/0002-chain_numbers.sql"),
    ],
};
/// "PLqu".
pub const QUERIES: ArchiveFile = ArchiveFile {
    schema: ArchiveSchema::Queries,
    application_id: 0x504c_7175,
    steps: &[include_str!("schema/queries/0001.sql")],
};
/// "PLve".
pub const VECTORS: ArchiveFile = ArchiveFile {
    schema: ArchiveSchema::Vectors,
    application_id: 0x504c_7665,
    steps: &[
        include_str!("schema/vectors/0001.sql"),
        include_str!("schema/vectors/0002-recorder.sql"),
    ],
};
pub const ARCHIVE_FILES: [&ArchiveFile; 4] = [&INPUTS, &AUTHORED, &QUERIES, &VECTORS];

/// Creates the index in an empty file, or brings an existing one to this
/// build's groups ([`check_groups`]), then attaches its full-text files. A
/// changed `base` or `parse` group is [`StoreError::IndexStartsEmpty`]: the
/// caller starts an empty index in its place.
pub fn ensure_index(conn: &Connection) -> Result<GroupCheck> {
    // ALTER TABLE validates views that read packed bodies through these functions.
    crate::sql_functions::register(conn)?;
    let empty = schema_rows(conn, "main")?.is_empty();
    let check = if empty {
        let tx =
            rusqlite::Transaction::new_unchecked(conn, rusqlite::TransactionBehavior::Immediate)?;
        groups::create_groups(&tx)?;
        tx.commit()?;
        GroupCheck::Current
    } else {
        // The index leaves `user_version` at 0: its groups' versions are in
        // meta. Any other pair is a file this layout did not make.
        if application_id(conn, "main")? != INDEX_ID || user_version(conn, "main")? != 0 {
            return Err(StoreError::IndexStartsEmpty);
        }
        match check_groups(conn)? {
            GroupCheck::StartEmpty => return Err(StoreError::IndexStartsEmpty),
            check => check,
        }
    };
    crate::search::files::attach(conn)?;
    Ok(check)
}

/// The `application_id` of one attached schema: 0 for an empty file.
fn application_id(conn: &Connection, schema: &str) -> Result<i32> {
    Ok(conn.pragma_query_value(Some(schema), "application_id", |r| r.get(0))?)
}

/// The `user_version` of one attached schema: 0 for an empty file.
fn user_version(conn: &Connection, schema: &str) -> Result<u32> {
    Ok(conn.pragma_query_value(Some(schema), "user_version", |r| r.get(0))?)
}

/// The rows of `sqlite_schema` that `sql` creates, normalized.
fn declared_rows(sql: &[&str]) -> Result<Vec<(String, String, String)>> {
    schema_rows(&laid_out(sql)?, "main")
}

/// An empty database in memory with the tables `sql` creates.
pub(crate) fn laid_out(sql: &[&str]) -> Result<Connection> {
    let conn = Connection::open_in_memory()?;
    crate::sql_functions::register(&conn)?;
    archive_file::attach_no_inputs(&conn)?;
    for part in sql {
        conn.execute_batch(part)?;
    }
    Ok(conn)
}

/// How `stored` differs from `declared`, as "table x differs; index y is
/// missing; table z is not declared". Empty when it does not.
fn difference(
    stored: &[(String, String, String)],
    declared: &[(String, String, String)],
) -> String {
    let mut out = Vec::new();
    for (kind, name, sql) in declared {
        match stored
            .iter()
            .find(|item| item.0 == *kind && item.1 == *name)
        {
            None => out.push(format!("{kind} {name} is missing")),
            Some(item) if item.2 != *sql => out.push(format!("{kind} {name} differs")),
            Some(_) => {}
        }
    }
    for (kind, name, _) in stored {
        if !declared
            .iter()
            .any(|item| item.0 == *kind && item.1 == *name)
        {
            out.push(format!("{kind} {name} is not declared"));
        }
    }
    out.join("; ")
}

/// The objects of one schema as `(type, name, normalized sql)`, sorted. SQLite
/// stores a schema-qualified `CREATE` without its qualifier, so an attached
/// file compares equal to the same SQL run unqualified.
fn schema_rows(conn: &Connection, schema: &str) -> Result<Vec<(String, String, String)>> {
    Ok(conn
        .prepare(&format!(
            "SELECT type, name, sql FROM \"{schema}\".sqlite_master
             WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite~_%' ESCAPE '~'
             ORDER BY type, name"
        ))?
        .query_map([], |r| {
            Ok((r.get(0)?, r.get(1)?, statement(&r.get::<_, String>(2)?)))
        })?
        .collect::<rusqlite::Result<_>>()?)
}

/// A statement without its comments, and with space only where it separates
/// two words. Quoted text is kept as written; quoted names lose their quotes.
fn statement(sql: &str) -> String {
    let mut out = String::with_capacity(sql.len());
    let mut chars = sql.chars().peekable();
    let mut space = false;
    let word = |c: char| c.is_alphanumeric() || c == '_';
    while let Some(c) = chars.next() {
        match c {
            '-' if chars.peek() == Some(&'-') => {
                for c in chars.by_ref() {
                    if c == '\n' {
                        break;
                    }
                }
                space = true;
            }
            '/' if chars.peek() == Some(&'*') => {
                chars.next();
                let mut star = false;
                for c in chars.by_ref() {
                    if star && c == '/' {
                        break;
                    }
                    star = c == '*';
                }
                space = true;
            }
            c if c.is_whitespace() => space = true,
            '\'' | '"' | '`' | '[' => {
                if space && out.chars().last().is_some_and(word) {
                    out.push(' ');
                }
                space = false;
                // Text keeps its quotes; a quoted name (SQLite quotes a
                // renamed table's) compares as the bare name.
                let text = c == '\'';
                let close = if c == '[' { ']' } else { c };
                if text {
                    out.push(c);
                }
                for c in chars.by_ref() {
                    if c == close {
                        if text {
                            out.push(c);
                        }
                        break;
                    }
                    out.push(c);
                }
            }
            c => {
                if space && word(c) && out.chars().last().is_some_and(word) {
                    out.push(' ');
                }
                space = false;
                out.push(c);
            }
        }
    }
    out
}

/// Tables in the index and their column names.
pub(crate) fn index_columns(i: &Connection) -> Result<Vec<(String, HashSet<String>)>> {
    let names: Vec<String> = i
        .prepare(
            "SELECT name FROM main.sqlite_master WHERE type = 'table' AND sql NOT LIKE 'CREATE VIRTUAL%'
             AND name NOT LIKE 'sqlite_%' AND name NOT LIKE '%_fts%' AND name NOT LIKE 'fts_%'
             AND name NOT LIKE 'tool_call_trigram%'",
        )?
        .query_map([], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    let mut out = Vec::new();
    for name in names {
        let cols: HashSet<String> = i
            .prepare(&format!("SELECT name FROM pragma_table_info('{name}')"))?
            .query_map([], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        out.push((name, cols));
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
