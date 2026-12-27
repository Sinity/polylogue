//! Table declarations and how a file is brought to them.
//!
//! The four archive files (`inputs`, `authored`, `queries`, `vectors`) hold
//! what cannot be rebuilt. Each is a base schema followed by an ordered list of
//! additions; its format is how many it has applied, recorded in
//! `archive.json`. Opening applies the additions a file lacks, in place; any
//! other schema is refused and the file left as it was ([`archive_file`]).
//!
//! The index is derived. Its tables are in groups ([`groups`]), each with an
//! identity of its SQL and a rule version kept in the index's meta. Opening
//! drops and recreates a group whose identity differs (with the groups that
//! depend on it), and queues its recompute while the other groups keep
//! serving. A stored group is never converted in place. A changed base group starts
//! the index empty. No CHECK lists enum values: the row codecs check them.

use crate::source::ArchiveSchema;
use crate::{Result, StoreError};
use rusqlite::Connection;
use std::collections::HashSet;

pub mod archive_file;
mod delivery_facts;
pub mod groups;
pub(crate) mod query_text;

pub use groups::{
    BASE_VERSION, CAPTURE_FACTS_VERSION, GROUPS, Group, GroupCheck, GroupIdentity, LIVE_VERSION,
    PARSE_ROWS_VERSION, SEARCH_VERSION, SUMMARY_TABLES_VERSION, check_groups, create_index,
    identity,
};

/// The SQLite `application_id` of every Polylogue file ("PLG1").
pub const FORMAT_ID: i32 = 0x504c_4731;

/// The schema of the full-text files (`index/search/<set>/N.db`).
pub const SEARCH: &str = include_str!("schema/search.sql");

/// One archive file: its base schema and the additions appended since. A
/// released addition is never edited; a change appends one. It may replace
/// a derived index in the opening transaction, preserving the facts it indexes.
pub struct ArchiveFile {
    pub schema: ArchiveSchema,
    pub base: &'static str,
    pub additions: &'static [&'static str],
    /// Steps in Rust that finish an addition on a file that already holds
    /// rows, where SQL cannot read what is converted.
    pub conversions: &'static [Conversion],
}

/// A step that runs, in the opening transaction, right after the addition
/// that brings a file holding rows to `format`. It may set the columns that
/// addition added and rewrite the stored copies of the same facts (a
/// request's own write and its effect), so the file holds the one shape
/// this build writes; it refuses a row it cannot convert, naming it, and
/// the whole open rolls back. `run` gets the connection and the file's
/// schema name.
pub struct Conversion {
    pub format: u32,
    pub run: fn(&Connection, &str) -> Result<()>,
}

impl ArchiveFile {
    /// The format this build writes: the base plus every addition.
    pub const fn format(&self) -> u32 {
        1 + self.additions.len() as u32
    }
}

pub const INPUTS: ArchiveFile = ArchiveFile {
    schema: ArchiveSchema::Inputs,
    base: include_str!("schema/inputs.sql"),
    additions: &[
        "CREATE INDEX extent_commit_number ON extent(commit_number);",
        // The machine's host name when the observation was made. Each
        // observation before this column wrote its host name's first sighting
        // into `machine`, so one whose machine had been seen under exactly one
        // name by then was made under that name; after a rename it is unknown.
        // The subqueries name this file's own tables: no other file has them.
        "ALTER TABLE observation ADD COLUMN host TEXT;
UPDATE observation SET host = (SELECT m.host FROM machine m WHERE m.id = observation.machine AND m.first_seen_at <= observation.seen_at) WHERE (SELECT count(*) FROM machine m WHERE m.id = observation.machine AND m.first_seen_at <= observation.seen_at) = 1;",
        "CREATE TABLE hook_original_admission (
            input TEXT PRIMARY KEY REFERENCES input(id),
            commit_number INTEGER NOT NULL
        ) STRICT, WITHOUT ROWID;
CREATE INDEX hook_original_admission_commit_number ON hook_original_admission(commit_number);
CREATE TABLE hook_carrier_selection (
            input TEXT PRIMARY KEY REFERENCES input(id),
            excluded_ranges TEXT NOT NULL,
            commit_number INTEGER NOT NULL
        ) STRICT, WITHOUT ROWID;
CREATE INDEX hook_carrier_selection_commit_number ON hook_carrier_selection(commit_number);",
        // Seal committed cuts without changing the meaning of earlier formats.
        crate::archive::commit_identity::SCHEMA,
        include_str!("schema/import_reading.sql"),
        // The recovery of original hook files these served was never run.
        "DROP TABLE hook_carrier_selection;
DROP TABLE hook_original_admission;",
        // How many bytes of its chain had been compared whole with the file
        // when the revision was stored after a look at the end alone. A whole
        // comparison that agrees later sets it to the length. NULL: all of
        // them were compared, or only Polylogue writes the file.
        // Earlier formats did not record which long session files they had
        // appended to that way. Those of the last day are marked for the
        // comparison that a restart made of them until now.
        "ALTER TABLE revision ADD COLUMN compared_length INTEGER;
UPDATE revision SET compared_length = 0
WHERE kind = 'appended' AND length > 4194304
  AND seen_at > (SELECT max(seen_at) FROM revision) - 86400000
  AND number = (SELECT max(n.number) FROM revision n WHERE n.input = revision.input)
  AND (SELECT i.origin FROM input i WHERE i.id = revision.input) IN ('claude-code', 'claude-code-side', 'gemini-cli');",
    ],
    conversions: &[],
};
pub const AUTHORED: ArchiveFile = ArchiveFile {
    schema: ArchiveSchema::Authored,
    base: include_str!("schema/authored.sql"),
    additions: &[
        // Whether the delivery's act runs on this host (`live`: it was
        // accepted here) or is history a bundle carried (`historical`). Every
        // delivery before this column was accepted by the file's own writer
        // or restored as if it were; both ran as live, so they stay live.
        "ALTER TABLE delivery ADD COLUMN execution TEXT;
UPDATE delivery SET execution = 'live';",
        // The typed facts a delivery and its events hold: the channel an act
        // chose (`delivery.channel`), its control act as JSON
        // (`delivery.control`), the channel that handed an event over
        // (`delivery_event.channel`) and why a `not_sent` event was not sent,
        // as JSON (`delivery_event.reason`). Earlier rows held these only as
        // text; `delivery_facts::convert` sets them once.
        "ALTER TABLE delivery ADD COLUMN channel TEXT;
ALTER TABLE delivery ADD COLUMN control TEXT;
ALTER TABLE delivery_event ADD COLUMN channel TEXT;
ALTER TABLE delivery_event ADD COLUMN reason TEXT;",
        // New line requests require an owner result from acceptance.
        // Each bound step is committed with its concrete authored effect.
        "CREATE TABLE line_receipt_owner (
  line TEXT PRIMARY KEY REFERENCES request(id),
  continues_here INTEGER NOT NULL CHECK(continues_here IN (0, 1))
) STRICT, WITHOUT ROWID;
CREATE TABLE line_step_receipt (
  line TEXT NOT NULL REFERENCES line_receipt_owner(line),
  ordinal INTEGER NOT NULL CHECK(ordinal > 0 AND ordinal <= 4294967295),
  digest BLOB NOT NULL CHECK(length(digest) = 32),
  PRIMARY KEY(line, ordinal)
) STRICT, WITHOUT ROWID;",
        crate::archive::commit_identity::SCHEMA,
        // Revises targets are exact canonical annotation references. Index
        // the encoded edition alone so a wrong family cannot hide a link
        // when its base arrives later. BLOB operations preserve embedded NULs.
        "CREATE INDEX annotation_link_base ON annotation_link(
  substr(CAST(ref AS BLOB),instr(CAST(ref AS BLOB),x'40'))
) WHERE role='revises';
CREATE INDEX alternate_base ON alternate(base,root,id);
CREATE TABLE revision_standing (
  kind TEXT NOT NULL,
  id TEXT NOT NULL,
  root TEXT NOT NULL,
  state TEXT NOT NULL,
  PRIMARY KEY(kind,id)
) STRICT, WITHOUT ROWID;
CREATE INDEX revision_standing_root ON revision_standing(kind,root,state,id);
INSERT INTO revision_standing(kind,id,root,state)
  SELECT 'annotation',id,root,state FROM annotation_current;
DROP TABLE annotation_current;",
        // A citation records the parser version of the cited message's text
        // when written (`reading_version`), so a reader can tell a re-parse
        // from a changed source. Earlier links have none: unknown.
        "ALTER TABLE annotation_link ADD COLUMN reading_version TEXT;",
        // A turn for a web chat is a delivery through the browser extension:
        // what it carries besides its text (`delivery.chat`) and the step an
        // event records (`delivery_event.chat`), each as JSON.
        // `refuse_separate_chat_turns` stops here at a file whose turns are in the
        // tables the next addition drops.
        "ALTER TABLE delivery ADD COLUMN chat TEXT;
ALTER TABLE delivery_event ADD COLUMN chat TEXT;
CREATE INDEX delivery_chat ON delivery(at, id) WHERE chat IS NOT NULL;",
        "DROP TABLE chat_action_event;
DROP TABLE chat_action_attachment;
DROP TABLE chat_action;",
        // Every current answer by field and row, derived from the `value`
        // annotations in the transaction that writes them
        // (`annotations::fields`). No such annotation is older than this
        // table, so it starts empty. `origin_json` names the program and the
        // inputs of a result whose rows came from outside.
        "CREATE TABLE value_cell (
  field      TEXT NOT NULL,
  target     TEXT NOT NULL,
  annotation TEXT NOT NULL REFERENCES annotation(id),
  author     TEXT NOT NULL,
  state      TEXT NOT NULL,
  value      ANY,
  PRIMARY KEY (field, target, annotation)
) STRICT, WITHOUT ROWID;
ALTER TABLE saved_result ADD COLUMN origin_json TEXT;",
        // The bytes of each request `query_text::requests` changes, as they
        // were accepted.
        "CREATE TABLE request_before_text (
  id      TEXT PRIMARY KEY REFERENCES request(id),
  request BLOB NOT NULL
) STRICT, WITHOUT ROWID;",
    ],
    conversions: &[
        Conversion {
            format: 3,
            run: delivery_facts::convert,
        },
        Conversion {
            format: 6,
            run: crate::annotations::current_revisions::convert,
        },
        Conversion {
            format: 8,
            run: refuse_separate_chat_turns,
        },
        Conversion {
            format: 11,
            run: query_text::requests,
        },
    ],
};

/// Web-chat turns stored before they were deliveries have no reader: the
/// file stays at its format, whole, for the build that wrote them.
fn refuse_separate_chat_turns(conn: &Connection, schema: &str) -> Result<()> {
    use crate::helpers::ConnExt as _;
    let turn: Option<String> = conn.scalar_optional(
        &format!("SELECT id FROM {schema}.chat_action ORDER BY created_at, id LIMIT 1"),
        [],
    )?;
    match turn {
        None => Ok(()),
        Some(id) => Err(StoreError::ConversionRefused {
            database: "authored",
            row: format!("chat_action {id}"),
            problem: "it is a web-chat turn from before turns were deliveries, which this build cannot read"
                .into(),
        }),
    }
}

pub const QUERIES: ArchiveFile = ArchiveFile {
    schema: ArchiveSchema::Queries,
    base: include_str!("schema/queries.sql"),
    additions: &[
        // A query is stored as its text (`query.text`), which names saved
        // queries by their identity, with the archive's fields it reads
        // (`query.parameters`, JSON). `definition` held its syntax tree, and
        // so did each run. The `_before_text` tables keep the bytes of every
        // record `query_text::queries` changes. `unreadable` says why a
        // record of that form has no present one (`Unreadable`).
        "CREATE TABLE query_before_text (
  hash       TEXT PRIMARY KEY REFERENCES query(hash),
  definition BLOB NOT NULL
) STRICT, WITHOUT ROWID;
INSERT INTO query_before_text SELECT hash, definition FROM query;
CREATE TABLE query_run_before_text (
  id           TEXT PRIMARY KEY REFERENCES query_run(id),
  begin_record BLOB NOT NULL
) STRICT, WITHOUT ROWID;
INSERT INTO query_run_before_text SELECT id, begin_record FROM query_run WHERE query IS NOT NULL AND begin_record IS NOT NULL;
ALTER TABLE query DROP COLUMN definition;
ALTER TABLE query ADD COLUMN text TEXT;
ALTER TABLE query ADD COLUMN parameters TEXT;
ALTER TABLE query ADD COLUMN unreadable TEXT;
ALTER TABLE query_run ADD COLUMN unreadable TEXT;",
    ],
    conversions: &[Conversion {
        format: 2,
        run: query_text::queries,
    }],
};
pub const VECTORS: ArchiveFile = ArchiveFile {
    schema: ArchiveSchema::Vectors,
    base: include_str!("schema/vectors.sql"),
    additions: &[
        // One request sent to a paid embedding provider and what it cost.
        // The tokens a model has been sent since the archive began and the
        // month's spending are sums over these rows, so they survive every
        // index. `reported` is 0 when the answer was lost and `tokens` is the
        // request's upper bound instead of the provider's count. `free_tokens`
        // of `tokens` fell inside the model's free allowance; `cost_nusd` is
        // the rest at the model's price when the request was sent.
        "CREATE TABLE provider_call (
  id            INTEGER PRIMARY KEY AUTOINCREMENT,
  sent_at       INTEGER NOT NULL,
  provider      TEXT NOT NULL,
  model         TEXT NOT NULL,
  input_type    TEXT NOT NULL,
  inputs        INTEGER NOT NULL,
  tokens        INTEGER NOT NULL,
  reported      INTEGER NOT NULL,
  free_tokens   INTEGER NOT NULL,
  cost_nusd     INTEGER NOT NULL
) STRICT;",
    ],
    conversions: &[],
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
        // This layout's index carries Polylogue's format id and leaves
        // `user_version` at 0: its groups' identities are in meta. Any other
        // pair is a file this layout did not make.
        if format_id(conn, "main")? != FORMAT_ID || user_version(conn, "main")? != 0 {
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

fn format_id(conn: &Connection, schema: &str) -> Result<i32> {
    Ok(conn.pragma_query_value(Some(schema), "application_id", |r| r.get(0))?)
}

/// The `user_version` of one attached schema: 0 for an empty file.
fn user_version(conn: &Connection, schema: &str) -> Result<u32> {
    Ok(conn.pragma_query_value(Some(schema), "user_version", |r| r.get(0))?)
}

/// Whether the schema `schema` of `conn` holds exactly the tables, indexes,
/// views and triggers that `sql` creates. Comments and spacing do not count.
#[cfg(test)]
pub(crate) fn same_schema(conn: &Connection, schema: &str, sql: &[&str]) -> Result<bool> {
    Ok(schema_rows(conn, schema)? == declared_rows(sql)?)
}

/// The rows of `sqlite_schema` that `sql` creates, normalized.
fn declared_rows(sql: &[&str]) -> Result<Vec<(String, String, String)>> {
    let expected = Connection::open_in_memory()?;
    crate::sql_functions::register(&expected)?;
    for part in sql {
        expected.execute_batch(part)?;
    }
    schema_rows(&expected, "main")
}

/// How `stored` differs from the schema in `schemas` it is closest to, as
/// "table x differs; index y is missing; table z is not declared".
fn nearest_difference(
    stored: &[(String, String, String)],
    schemas: &[Vec<(String, String, String)>],
) -> String {
    let differences = |schema: &Vec<(String, String, String)>| {
        let mut out = Vec::new();
        for (kind, name, sql) in schema {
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
            if !schema.iter().any(|item| item.0 == *kind && item.1 == *name) {
                out.push(format!("{kind} {name} is not declared"));
            }
        }
        out
    };
    schemas
        .iter()
        .map(differences)
        .min_by_key(Vec::len)
        .unwrap_or_default()
        .join("; ")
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

/// SQL written unqualified, made to create its objects in `schema`: each
/// `CREATE TABLE|INDEX|UNIQUE INDEX|VIEW|TRIGGER` and `ALTER TABLE` at the
/// start of a line names `schema`. The schema files start each statement on
/// its own line.
pub(crate) fn qualified(sql: &str, schema: &str) -> String {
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
