//! An index's contents as rows that do not depend on how it was built: two
//! indexes built from the same archive inputs give the same rows here
//! whatever order the inputs arrived in, however their rows were divided
//! into transactions and whichever code wrote them. Row IDs are replaced by
//! what they name (a message's ID, a text's hash), and the few values that
//! follow the run instead of the inputs are left out ([`IGNORED`]).
//!
//! [`compare`] reads two indexes and reports, per table, the rows only one
//! of them holds. It is how a change to the write path is shown to keep the
//! index's contents.

use crate::ConnExt as _;
use crate::Result;
use rusqlite::Connection;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

/// One value or table left out of the comparison, and why it may differ
/// between two builds of the same inputs.
pub struct Ignored {
    pub table: &'static str,
    /// `*` for the whole table.
    pub column: &'static str,
    pub reason: &'static str,
}

const ROW_ID: &str = "a row ID, assigned in the order rows were written; rows naming it are compared by what it names";
const COMMIT: &str =
    "a commit counter, which follows how the writes were divided into transactions";

/// Everything the comparison leaves out.
pub const IGNORED: &[Ignored] = &[
    Ignored {
        table: "*",
        column: "pk",
        reason: ROW_ID,
    },
    Ignored {
        table: "*",
        column: "commit_number, summary_commit_number, live_commit_number",
        reason: COMMIT,
    },
    Ignored {
        table: "text",
        column: "id",
        reason: ROW_ID,
    },
    Ignored {
        table: "text",
        column: "group_id, start",
        reason: "a text is stored in the content group of the first parse that brought it, which follows arrival order; its hash, length and stored bytes are compared",
    },
    Ignored {
        table: "text_key, content_group_key, event_key, row_key_state",
        column: "*",
        reason: "which texts and content groups are merged into their key tables follows when rounds ran; that each hash has one row is seen in the rows that name texts and groups",
    },
    Ignored {
        table: "content_group",
        column: "*",
        reason: "content is packed into one group per parsed part, and a text into the group of the first parse that brought it, so which groups exist follows how files were divided and in which order they arrived; every row that names a piece of a group is compared by the piece's bytes instead",
    },
    Ignored {
        table: "block, event, event_other_parse, message, message_other_parse",
        column: "content_group, content_start",
        reason: "where the piece lies in its group; the bytes there are compared",
    },
    Ignored {
        table: "field_shape_occurrence",
        column: "*",
        reason: "one row per parsed part, with the inputs.db commit and observation ID of the run",
    },
    Ignored {
        table: "field_shape_parse",
        column: "state; first and last positions inside shapes",
        reason: "the state holds the inputs.db commit numbers and observation IDs of the run, and a shape's positions count the parts its chain was parsed in; each shape's kind, path, counts and types are compared",
    },
    Ignored {
        table: "field_shape_parse",
        column: "rows with active = 0",
        reason: "the shapes an earlier parse of the chain counted, by another parser version or before a parse that failed at its start: a record of what was parsed before, which one build of the final parses does not have",
    },
    Ignored {
        table: "import_member",
        column: "observation",
        reason: "an observation ID holds its inputs.db commit number and a random part",
    },
    Ignored {
        table: "summary_state",
        column: "append_seq and rewrite_version in the state of transcript_lines",
        reason: "they count how often lines were added and rewritten, which follows how the rows arrived; the state's line count, counts and links are compared as `transcript totals`",
    },
    Ignored {
        table: "session_field_count",
        column: "rows with count 0",
        reason: "a value a session no longer has keeps a row with count 0, so Tab completion sees the removal; whether the session ever showed the value follows arrival order",
    },
    Ignored {
        table: "summary_pending",
        column: "marked, waiting_since",
        reason: "how often and when a session was marked follows the transactions; both are empty once summaries are done",
    },
    Ignored {
        table: "summary_resume",
        column: "*",
        reason: "saved fold states sit where each summary run ended, which follows how the rows arrived; the summaries they produce are compared",
    },
    Ignored {
        table: "meta",
        column: "*",
        reason: "the index's own identity, secrets and commit positions",
    },
    Ignored {
        table: "stage_run",
        column: "*",
        reason: "durations of the run",
    },
    Ignored {
        table: "file_walk, file_census",
        column: "*",
        reason: "snapshots of the file walk stamped with the time of the run",
    },
    Ignored {
        table: "vanished_session",
        column: "*",
        reason: "sessions that existed for a while and left, which follows arrival order",
    },
    Ignored {
        table: "tool_call_trigram, alternate_fts",
        column: "row IDs",
        reason: "an entry is under its row's ID; the indexes are compared by their terms, with how many rows and occurrences each has",
    },
    Ignored {
        table: "search files",
        column: "which file holds an entry",
        reason: "entries are split among the files by text row ID; the entries of all files are compared together by text hash and token counts, and the terms of all files with how many texts and occurrences each has",
    },
];

/// Tables left out whole.
const SKIPPED_TABLES: &[&str] = &[
    "meta",
    "stage_run",
    "file_walk",
    "file_census",
    "summary_resume",
    "vanished_session",
    "content_group",
    "text_key",
    "content_group_key",
    "event_key",
    "row_key_state",
    "field_shape_occurrence",
];

/// Virtual tables and the tables SQLite keeps for them.
fn is_full_text(table: &str) -> bool {
    table.starts_with("tool_call_trigram") || table.starts_with("alternate_fts")
}

/// How one column enters a row: left out, or as this SQL expression over
/// the table aliased `t`.
fn column_expression(table: &str, column: &str) -> Option<String> {
    let named = |sql: &str| Some(sql.replace("{c}", column));
    match (table, column) {
        (_, "commit_number" | "summary_commit_number" | "live_commit_number") => None,
        (_, "pk") => None,
        ("text", "id" | "group_id" | "start") => None,
        (
            "block" | "event" | "event_other_parse" | "message" | "message_other_parse",
            "content_group" | "content_start",
        ) => None,
        ("field_shape_parse", "state") => None,
        ("field_shape_parse", "shapes") => Some(
            "(SELECT json_group_array(json_array(s.value ->> '$.k', s.value ->> '$.p',
                  s.value ->> '$.t', s.value ->> '$.uk', s.value ->> '$.ut', s.value ->> '$.u',
                  (SELECT json_group_array(json_array(ty.key, ty.value ->> '$[0]'))
                   FROM json_each(s.value, '$.ty') ty)))
              FROM json_each(t.shapes) s)"
                .to_owned(),
        ),
        ("import_member", "observation") => None,
        ("summary_state", "state") => {
            Some("(CASE WHEN t.name = 'transcript_lines' THEN NULL ELSE t.state END)".to_owned())
        }
        ("summary_pending", "marked" | "waiting_since") => None,
        (_, "input_pk") => named("(SELECT id FROM input_key WHERE pk = t.{c})"),
        (_, "session_pk") => named("(SELECT id FROM session WHERE pk = t.{c})"),
        (_, "message_pk") => named("(SELECT id FROM message WHERE pk = t.{c})"),
        (_, "event_pk") => named("(SELECT id FROM event WHERE pk = t.{c})"),
        (_, "document_pk") => named("(SELECT id FROM document WHERE pk = t.{c})"),
        (_, "text_id") => named("(SELECT hex(hash) FROM text WHERE id = t.{c})"),
        ("message" | "message_other_parse" | "document_parse", "text_keys") => named(
            "(SELECT json_group_object(k.key, hex(x.hash) ORDER BY CAST(k.key AS INTEGER))
              FROM json_each(t.{c}) k LEFT JOIN text x ON x.id=k.value)",
        ),
        (_, "content_group" | "group_id") => {
            named("(SELECT hex(hash) FROM content_group WHERE id = t.{c})")
        }
        (_, "call_block_pk" | "evidence_block_pk") => named(
            "(SELECT (SELECT id FROM message WHERE pk = b.message_pk) || '#' || b.position
              FROM block b WHERE b.pk = t.{c})",
        ),
        _ => Some(format!("t.\"{column}\"")),
    }
}

/// The bytes of the piece a row of `table` names in a content group, as SQL
/// over the table aliased `t`.
fn content_expression(table: &str) -> Option<&'static str> {
    match table {
        "block" | "event" | "event_other_parse" => Some(
            "(SELECT pl_content(pl_group_body(body, at, length), t.content_start, t.content_length + coalesce(t.data_length, 0))
              FROM content_group WHERE id = t.content_group)",
        ),
        "message" | "message_other_parse" => Some(
            "(SELECT pl_content(pl_group_body(body, at, length), t.content_start, t.content_length)
              FROM content_group WHERE id = t.content_group)",
        ),
        "text" => Some(
            "(SELECT pl_content(pl_group_body(body, at, length), t.start, t.length) FROM content_group WHERE id = t.group_id)",
        ),
        _ => None,
    }
}

/// One table's rows: each as text, and the bytes of the content piece it
/// names when it names one.
fn table_query(conn: &Connection, table: &str) -> Result<String> {
    let columns: Vec<String> = conn
        .prepare(&format!("SELECT name FROM pragma_table_info('{table}')"))?
        .query_map([], |row| row.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    let parts: Vec<String> = columns
        .iter()
        .filter_map(|column| {
            column_expression(table, column)
                .map(|expression| format!("'{column}=' || quote({expression})"))
        })
        .collect();
    let rows = match table {
        "session_field_count" => " WHERE t.count > 0",
        "field_shape_parse" => " WHERE t.active = 1",
        _ => "",
    };
    Ok(format!(
        "SELECT {}, {} FROM \"{table}\" t{rows}",
        parts.join(" || ' ' || "),
        content_expression(table).unwrap_or("NULL")
    ))
}

type Digest = [u8; 16];

fn digest(row: &str) -> Digest {
    let mut out = [0; 16];
    out.copy_from_slice(&blake3::hash(row.as_bytes()).as_bytes()[..16]);
    out
}

/// One index opened for comparison, with its full-text files attached.
struct Opened {
    conn: Connection,
    tables: Vec<String>,
}

impl Opened {
    fn open(index_db: &Path) -> Result<Self> {
        let conn = crate::archive::open_read(index_db)?;
        crate::sql_functions::register(&conn)?;
        crate::search::files::attach(&conn)?;
        let tables: Vec<String> = conn
            .prepare(
                "SELECT name FROM sqlite_master WHERE type = 'table'
                   AND name NOT LIKE 'sqlite_%' ORDER BY name",
            )?
            .query_map([], |row| row.get(0))?
            .collect::<rusqlite::Result<Vec<String>>>()?
            .into_iter()
            .filter(|name| !SKIPPED_TABLES.contains(&name.as_str()) && !is_full_text(name))
            .collect();
        Ok(Self { conn, tables })
    }

    /// Calls `each` with every row of `table`, a table of the index or one
    /// of the names [`FULL_TEXT_AND_TOTALS`] gives the full-text entries.
    fn rows(&self, table: &str, mut each: impl FnMut(&str)) -> Result<()> {
        if table == "transcript totals" {
            return self.transcript_totals(each);
        }
        if let Some(index) = table.strip_suffix(" terms") {
            return self.terms(index, each);
        }
        if FULL_TEXT_AND_TOTALS.contains(&table) {
            return self.search_rows(table, each);
        }
        let mut statement = self.conn.prepare(&table_query(&self.conn, table)?)?;
        let mut rows = statement.query([])?;
        while let Some(row) = rows.next()? {
            let mut text: String = row.get(0)?;
            if let Some(content) = row.get::<_, Option<Vec<u8>>>(1)? {
                text.push_str(" content=");
                text.push_str(&blake3::hash(&content).to_hex()[..32]);
            }
            each(&text);
        }
        Ok(())
    }

    /// Each session's transcript totals: how many lines it has, the counts
    /// over all of them, and the identity of the links that compose it.
    fn transcript_totals(&self, mut each: impl FnMut(&str)) -> Result<()> {
        let mut statement = self.conn.prepare(
            "SELECT (SELECT id FROM session WHERE pk = t.session_pk), t.state
             FROM summary_state t WHERE t.name = 'transcript_lines' AND t.state IS NOT NULL",
        )?;
        let mut rows = statement.query([])?;
        while let Some(row) = rows.next()? {
            let session: Option<String> = row.get(0)?;
            let state: Vec<u8> = row.get(1)?;
            let state = <crate::summary::lines::LineState as crate::row::Row>::from_bytes(
                &mut state.as_slice(),
            )?;
            each(&format!(
                "session={} entries={} counts={} links={}",
                session.as_deref().unwrap_or("no session row"),
                state.entries,
                blake3::hash(&state.counts).to_hex(),
                blake3::hash(&state.links).to_hex(),
            ));
        }
        Ok(())
    }

    /// The terms of one full-text index, over all its files when it is one
    /// of the search files' indexes: each with how many rows hold it and
    /// how often it occurs.
    fn terms(&self, index: &str, mut each: impl FnMut(&str)) -> Result<()> {
        let schemas: Vec<String> = match index.strip_prefix("search ") {
            Some(_) if !crate::search::files::attached(&self.conn)? => return Ok(()),
            Some(_) => (0..crate::search::files::FILES)
                .map(crate::search::files::schema)
                .collect(),
            None => vec!["main".to_owned()],
        };
        let fts = index.trim_start_matches("search ");
        let mut terms = BTreeMap::<String, (i64, i64)>::new();
        for schema in &schemas {
            let vocabulary = format!("terms_{schema}_{fts}");
            self.conn.execute_batch(&format!(
                "CREATE VIRTUAL TABLE IF NOT EXISTS temp.{vocabulary}
                 USING fts5vocab({schema}, {fts}, 'row')"
            ))?;
            let mut statement = self
                .conn
                .prepare(&format!("SELECT term, doc, cnt FROM temp.{vocabulary}"))?;
            let mut rows = statement.query([])?;
            while let Some(row) = rows.next()? {
                let term = terms.entry(row.get(0)?).or_default();
                term.0 += row.get::<_, i64>(1)?;
                // An index that keeps no positions counts no occurrences.
                term.1 += row.get::<_, Option<i64>>(2)?.unwrap_or(0);
            }
        }
        for (term, (rows, occurrences)) in terms {
            each(&format!(
                "term={term:?} rows={rows} occurrences={occurrences}"
            ));
        }
        Ok(())
    }

    /// The entries of one full-text index over all its files, each as its
    /// text's hash and token counts; or the files' totals added up.
    fn search_rows(&self, table: &str, mut each: impl FnMut(&str)) -> Result<()> {
        if !crate::search::files::attached(&self.conn)? {
            return Ok(());
        }
        let schemas: Vec<String> = (0..crate::search::files::FILES)
            .map(crate::search::files::schema)
            .collect();
        if table == "search totals" {
            let mut totals = BTreeMap::<String, (i64, i64)>::new();
            for schema in &schemas {
                let mut statement = self.conn.prepare(&format!(
                    "SELECT name, entries, tokens FROM {schema}.totals"
                ))?;
                let mut rows = statement.query([])?;
                while let Some(row) = rows.next()? {
                    let total = totals.entry(row.get(0)?).or_default();
                    total.0 += row.get::<_, i64>(1)?;
                    total.1 += row.get::<_, i64>(2)?;
                }
            }
            for (name, (entries, tokens)) in totals {
                each(&format!("name={name} entries={entries} tokens={tokens}"));
            }
            return Ok(());
        }
        let fts = table.trim_start_matches("search ");
        let mut hashes = HashMap::<i64, String>::new();
        {
            let mut statement = self.conn.prepare("SELECT id, hex(hash) FROM text")?;
            let mut rows = statement.query([])?;
            while let Some(row) = rows.next()? {
                hashes.insert(row.get(0)?, row.get(1)?);
            }
        }
        for schema in &schemas {
            let mut statement = self.conn.prepare(&format!(
                "SELECT id, hex(sz) FROM {schema}.{fts}_docsize WHERE id <> 0"
            ))?;
            let mut rows = statement.query([])?;
            while let Some(row) = rows.next()? {
                let id: i64 = row.get(0)?;
                let text = hashes
                    .get(&id)
                    .map_or_else(|| format!("no text row {id}"), Clone::clone);
                each(&format!("text={text} tokens={}", row.get::<_, String>(1)?));
            }
        }
        Ok(())
    }

    fn all_tables(&self) -> Vec<String> {
        self.tables
            .iter()
            .cloned()
            .chain(FULL_TEXT_AND_TOTALS.iter().map(|name| (*name).to_owned()))
            .collect()
    }
}

/// What is compared beside the tables' rows, under names no table of the
/// index has: the full-text entries and terms, and the transcripts' totals.
const FULL_TEXT_AND_TOTALS: &[&str] = &[
    "search text_fts",
    "search output_fts",
    "search totals",
    "search text_fts terms",
    "search output_fts terms",
    "tool_call_trigram terms",
    "alternate_fts terms",
    "transcript totals",
];

/// The rows of one table only one of two indexes holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Difference {
    pub table: String,
    /// Rows the table holds in each index.
    pub rows: (u64, u64),
    /// Rows only the first or only the second index holds.
    pub only: (u64, u64),
    /// Some of those rows, as text.
    pub examples: (Vec<String>, Vec<String>),
}

impl std::fmt::Display for Difference {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(
            f,
            "{}: {} and {} rows; {} only in the first, {} only in the second",
            self.table, self.rows.0, self.rows.1, self.only.0, self.only.1
        )?;
        for row in &self.examples.0 {
            writeln!(f, "  first:  {row}")?;
        }
        for row in &self.examples.1 {
            writeln!(f, "  second: {row}")?;
        }
        Ok(())
    }
}

/// What a comparison read: the tables compared with their row counts in
/// the first index, and where the two differ.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Comparison {
    pub tables: Vec<(String, u64)>,
    pub differences: Vec<Difference>,
}

/// Compares the indexes at two `index/index.db` paths table by table,
/// keeping up to `examples` differing rows of each side per table.
pub fn compare(first: &Path, second: &Path, examples: usize) -> Result<Comparison> {
    let (a, b) = (Opened::open(first)?, Opened::open(second)?);
    let mut names = a.all_tables();
    for name in b.all_tables() {
        if !names.contains(&name) {
            names.push(name);
        }
    }
    names.sort();
    let mut tables = Vec::new();
    let mut differences = Vec::new();
    for table in names {
        let digests = |index: &Opened| -> Result<Vec<Digest>> {
            let mut rows = Vec::new();
            if index.all_tables().contains(&table) {
                index.rows(&table, |row| rows.push(digest(row)))?;
            }
            rows.sort_unstable();
            Ok(rows)
        };
        let (left, right) = (digests(&a)?, digests(&b)?);
        tables.push((table.clone(), left.len() as u64));
        if left == right {
            continue;
        }
        let (only_left, only_right) = unmatched(&left, &right);
        let pick = |index: &Opened, only: &HashMap<Digest, u64>| -> Result<Vec<String>> {
            let mut found = Vec::new();
            if !only.is_empty() && index.all_tables().contains(&table) {
                index.rows(&table, |row| {
                    if found.len() < examples && only.contains_key(&digest(row)) {
                        found.push(row.to_owned());
                    }
                })?;
            }
            found.sort();
            Ok(found)
        };
        let examples = (pick(&a, &only_left)?, pick(&b, &only_right)?);
        differences.push(Difference {
            table,
            rows: (left.len() as u64, right.len() as u64),
            only: (only_left.values().sum(), only_right.values().sum()),
            examples,
        });
    }
    Ok(Comparison {
        tables,
        differences,
    })
}

/// The rows of each sorted list the other does not hold, with how many
/// times more it holds each.
fn unmatched(left: &[Digest], right: &[Digest]) -> (HashMap<Digest, u64>, HashMap<Digest, u64>) {
    let mut counts = HashMap::<Digest, i64>::new();
    for row in left {
        *counts.entry(*row).or_default() += 1;
    }
    for row in right {
        *counts.entry(*row).or_default() -= 1;
    }
    let mut only = (HashMap::new(), HashMap::new());
    for (row, count) in counts {
        match count {
            0 => {}
            n if n > 0 => {
                only.0.insert(row, n as u64);
            }
            n => {
                only.1.insert(row, n.unsigned_abs());
            }
        }
    }
    only
}

/// Whether the index at `index_db` still has work queued: sessions waiting
/// for their summaries or texts waiting for their full-text entries. Two
/// indexes are compared once neither has.
pub fn pending(index_db: &Path) -> Result<(u64, u64)> {
    let conn = crate::archive::open_read(index_db)?;
    Ok((
        conn.scalar::<i64>("SELECT count(*) FROM summary_pending", [])?
            .max(0) as u64,
        conn.scalar::<i64>("SELECT count(*) FROM search_pending", [])?
            .max(0) as u64,
    ))
}
