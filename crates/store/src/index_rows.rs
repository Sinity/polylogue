//! An index's contents as rows that do not depend on how it was built: two
//! indexes built from the same archive inputs give the same rows here
//! whatever order the inputs arrived in, however their rows were divided
//! into transactions and whichever code wrote them. Row IDs are replaced by
//! what they name (a message's ID, a text's hash), and the few values that
//! follow the run instead of the inputs are left out ([`SKIPPED_TABLES`],
//! `column_expression`, `table_query`).
//!
//! An entry's number is its time, raised above its input's newest, so two
//! archives of the same files number their chains and revisions differently.
//! Two indexes of one archive must name the same numbers; those of different
//! archives are compared by each chain's place ([`Entries`]).
//!
//! [`compare`] reads two indexes and reports, per table, the rows only one
//! of them holds. It is how a change to the write path is shown to keep the
//! index's contents.

use crate::ConnExt as _;
use crate::Result;
use rusqlite::Connection;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

/// Tables left out whole, because their rows follow the run rather than the
/// inputs.
const SKIPPED_TABLES: &[&str] = &[
    // The index's own identity, secrets and commit positions.
    "meta",
    // Saved fold states sit where each summary run ended; the summaries they
    // produce are compared.
    "summary_resume",
    // Marks of pending sessions by count, kept only until a summary write.
    "summary_mark",
    // Sessions that existed for a while and left, which follows arrival order.
    "vanished_session",
    // Content is packed into one group per parsed part, and a text into the
    // group of the first parse that brought it, so which groups exist follows
    // how files were divided and their arrival order; every row that names a
    // piece of a group is compared by the piece's bytes instead.
    "content_group",
    // Which texts and groups are merged into the key tables follows when the
    // merges ran; that each hash has one row is seen in the rows naming them.
    "text_key",
    "content_group_key",
    "event_key",
    "event_parse_key",
    "row_key_state",
    // A declaration no chain's row names any more stays; the rows that name
    // one are compared by what it declares.
    "field_declaration",
];

/// Virtual tables and the tables SQLite keeps for them.
fn is_full_text(table: &str) -> bool {
    table.starts_with("tool_call_trigram") || table.starts_with("alternate_fts")
}

/// How a comparison names an input's chains and revisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Entries {
    /// By number: both indexes are of one archive.
    Numbers,
    /// By the place of a chain among the chains of its input, and a revision
    /// by its presence alone: the indexes are of different archives.
    Places,
}

impl Entries {
    /// The chain `chain` of the input in row `input_pk`; both are SQL
    /// expressions. Places count from 1.
    fn chain(self, input_pk: &str, chain: &str) -> String {
        match self {
            Self::Numbers => chain.to_owned(),
            Self::Places => format!(
                "(SELECT count(*) FROM parse_state s WHERE s.input_pk = {input_pk} AND s.chain <= {chain})"
            ),
        }
    }
}

impl Entries {
    /// The name of the event in the row of `event_parse` aliased `p`. The ID
    /// of an event about its input holds the number of the chain.
    fn event(self, p: &str) -> String {
        match self {
            Self::Numbers => format!("{p}.event_id"),
            Self::Places => format!(
                "iif({p}.session_id IS NOT NULL, {p}.event_id,
                     json_array((SELECT id FROM input_key WHERE pk = {p}.input_pk), {},
                         {p}.position, {p}.source_start, {p}.source_length, {p}.kind, hex({p}.hash)))",
                self.chain(&format!("{p}.input_pk"), &format!("{p}.chain"))
            ),
        }
    }
}

/// How one column enters a row: left out, or as this SQL expression over
/// the table aliased `t`.
fn column_expression(table: &str, column: &str, entries: Entries) -> Option<String> {
    let named = |sql: &str| Some(sql.replace("{c}", column));
    match (table, column) {
        // Commit counters follow how the writes were divided into transactions.
        (_, "commit_number" | "summary_commit_number" | "live_commit_number") => None,
        // Row IDs are assigned in write order; rows naming one are compared
        // by what it names.
        (_, "pk") => None,
        // A text lies in the group of the first parse that brought it; its
        // hash, length and bytes are compared.
        ("text", "id" | "group_id" | "start") => None,
        // Where a piece lies in its group; the bytes there are compared.
        ("block" | "event_parse" | "message_parse", "content_group" | "content_start") => None,
        ("held_field", "declaration") => {
            named("(SELECT fields FROM field_declaration WHERE hash = t.{c})")
        }
        // An observation ID holds its inputs.db commit number and a random part.
        ("import_member", "observation") => None,
        // The transcript lines' state counts how often lines were added and
        // rewritten; its totals are compared as `transcript totals`.
        ("transcript_state", "state") => None,
        // How often and when a session was marked follows the transactions.
        ("summary_pending", "marked" | "waiting_since") => None,
        (
            "import_member" | "import_asset_metadata" | "import_asset_sidecar",
            "revision" | "chain",
        )
        | ("parse_state", "latest_revision")
        | ("side_file", "revision")
            if entries == Entries::Places =>
        {
            named("(t.{c} IS NOT NULL)")
        }
        ("stored_chain", "chain") if entries == Entries::Places => named(
            "(SELECT count(*) FROM stored_chain c WHERE c.input = t.input AND c.chain <= t.{c})",
        ),
        ("shared_prefix", "source_chain") => named(&entries.chain(
            "(SELECT pk FROM input_key WHERE id = t.source_input)",
            "t.{c}",
        )),
        (_, "chain" | "source_chain") => named(&entries.chain("t.input_pk", "t.{c}")),
        ("message" | "message_route", "statement_pk") => named(&format!(
            "(SELECT json_array(i.id,{},p.message_id,p.session_id)
               FROM message_parse p JOIN input_key i ON i.pk=p.input_pk WHERE p.pk=t.{{c}})",
            entries.chain("p.input_pk", "p.chain")
        )),
        ("event", "statement_pk") => named(&format!(
            "(SELECT json_array(i.id,{},{})
               FROM event_parse p JOIN input_key i ON i.pk=p.input_pk WHERE p.pk=t.{{c}})",
            entries.chain("p.input_pk", "p.chain"),
            entries.event("p")
        )),
        ("event_parse", "event_id") => Some(entries.event("t")),
        ("event", "id") => Some(format!(
            "coalesce((SELECT {} FROM event_parse p WHERE p.pk = t.statement_pk), t.id)",
            entries.event("p")
        )),
        (_, "prefix_pk") => named(&format!(
            "(SELECT json_array(i.id,{},p.parent_id,p.child_id,p.mode,
                       p.source_input,{},p.source_version)
               FROM shared_prefix p JOIN input_key i ON i.pk=p.input_pk WHERE p.pk=t.{{c}})",
            entries.chain("p.input_pk", "p.chain"),
            entries.chain(
                "(SELECT pk FROM input_key WHERE id = p.source_input)",
                "p.source_chain"
            )
        )),
        ("spawn_card", "link") => named(
            "(SELECT json_array(l.parent_id,l.child_id,l.kind) FROM session_link l WHERE l.pk=t.{c})",
        ),
        (_, "input_pk") => named("(SELECT id FROM input_key WHERE pk = t.{c})"),
        (_, "session_pk") => named("(SELECT id FROM session WHERE pk = t.{c})"),
        (_, "message_pk") => named("(SELECT id FROM message WHERE pk = t.{c})"),
        (_, "event_pk") => named(&format!(
            "(SELECT coalesce((SELECT {} FROM event_parse p WHERE p.pk = e.statement_pk), e.id)
              FROM event e WHERE e.pk = t.{{c}})",
            entries.event("p")
        )),
        (_, "document_pk") => named("(SELECT id FROM document WHERE pk = t.{c})"),
        (_, "text_id") => named("(SELECT hex(hash) FROM text WHERE id = t.{c})"),
        ("message_parse" | "document_parse", "text_keys") => named(
            "(SELECT json_group_object(k.key, hex(x.hash) ORDER BY CAST(k.key AS INTEGER))
              FROM json_each(t.{c}) k LEFT JOIN text x ON x.id=k.value)",
        ),
        (_, "content_group" | "group_id") => {
            named("(SELECT hex(hash) FROM content_group WHERE id = t.{c})")
        }
        (_, "block_pk" | "call_block_pk" | "evidence_block_pk") => named(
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
        "block" | "event_parse" => Some(
            "(SELECT pl_content(pl_group_body(body, at, length), t.content_start, t.content_length + coalesce(t.data_length, 0))
              FROM content_group WHERE id = t.content_group)",
        ),
        "message_parse" => Some(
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
fn table_query(conn: &Connection, table: &str, entries: Entries) -> Result<String> {
    let columns: Vec<String> = conn
        .prepare(&format!("SELECT name FROM pragma_table_info('{table}')"))?
        .query_map([], |row| row.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    let parts: Vec<String> = columns
        .iter()
        .filter_map(|column| {
            column_expression(table, column, entries)
                .map(|expression| format!("'{column}=' || quote({expression})"))
        })
        .collect();
    Ok(format!(
        "SELECT {}, {} FROM \"{table}\" t",
        parts.join(" || ' ' || "),
        content_expression(table).unwrap_or("NULL")
    ))
}

type Digest = [u8; 16];

fn digest(row: &str) -> Digest {
    term_key(row.as_bytes())
}

pub(crate) fn term_key(bytes: &[u8]) -> Digest {
    let mut out = [0; 16];
    out.copy_from_slice(&blake3::hash(bytes).as_bytes()[..16]);
    out
}

/// Both readers visit a document's postings in dictionary order and
/// increasing position within a term. Chain fixed-width records so memory
/// per document stays small even for very long outputs.
#[derive(Clone, Copy, Default)]
pub(crate) struct Postings(Digest);

impl std::fmt::Display for Postings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:032x}", u128::from_be_bytes(self.0))
    }
}

impl Postings {
    pub(crate) fn push(&mut self, term: Digest, position: u32) {
        let mut record = [0; 36];
        record[..16].copy_from_slice(&self.0);
        record[16..32].copy_from_slice(&term);
        record[32..].copy_from_slice(&position.to_le_bytes());
        self.0 = term_key(&record);
    }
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

    fn archive_id(&self) -> Result<String> {
        self.conn
            .scalar("SELECT value FROM meta WHERE key = 'archive_id'", [])
    }

    /// Calls `each` with every row of `table`, a table of the index or one
    /// of the names [`FULL_TEXT_AND_TOTALS`] gives the full-text entries.
    fn rows(&self, table: &str, entries: Entries, mut each: impl FnMut(&str)) -> Result<()> {
        if table == "transcript totals" {
            return self.transcript_totals(each);
        }
        if let Some(index) = table.strip_suffix(" terms") {
            return self.terms(index, each);
        }
        if FULL_TEXT_AND_TOTALS.contains(&table) {
            return self.search_rows(table, each);
        }
        let mut statement = self
            .conn
            .prepare(&table_query(&self.conn, table, entries)?)?;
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
             FROM transcript_state t",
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

    /// The auxiliary indexes have only vocabulary comparisons.
    fn terms(&self, index: &str, mut each: impl FnMut(&str)) -> Result<()> {
        self.conn.execute_batch(&format!(
            "CREATE VIRTUAL TABLE IF NOT EXISTS temp.terms_{index}
             USING fts5vocab(main, {index}, 'row')"
        ))?;
        let mut statement = self.conn.prepare(&format!(
            "SELECT term, doc, coalesce(cnt,0) FROM temp.terms_{index}"
        ))?;
        let mut rows = statement.query([])?;
        while let Some(row) = rows.next()? {
            let term: String = row.get(0)?;
            let count: i64 = row.get(1)?;
            let occurrences: i64 = row.get(2)?;
            each(&format!(
                "term={term:?} rows={count} occurrences={occurrences}"
            ));
        }
        Ok(())
    }

    /// The entries of one full-text index over all its files, each as its
    /// text's hash, token counts and positional postings; or the files' totals added up.
    fn search_rows(&self, table: &str, mut each: impl FnMut(&str)) -> Result<()> {
        if !crate::search::files::attached(&self.conn)? {
            return Ok(());
        }
        if table == "search prose" {
            return self.prose_rows(each);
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
            // FTS5 streams instances in term, document, offset order. Keep
            // only a digest per document in this file, never all instances.
            self.conn.execute_batch(&format!(
                "CREATE VIRTUAL TABLE IF NOT EXISTS temp.instances_{schema}
                 USING fts5vocab({schema}, {fts}, 'instance')"
            ))?;
            let mut postings = HashMap::<i64, Postings>::new();
            let mut instances = self.conn.prepare(&format!(
                "SELECT term, doc, offset FROM temp.instances_{schema}"
            ))?;
            let mut rows = instances.query([])?;
            let mut previous = Vec::new();
            let mut key = [0; 16];
            while let Some(row) = rows.next()? {
                let term = row
                    .get_ref(0)?
                    .as_bytes()
                    .map_err(|e| crate::StoreError::stored(0, e.to_string()))?;
                if previous != term {
                    previous.clear();
                    previous.extend_from_slice(term);
                    key = term_key(term);
                }
                postings
                    .entry(row.get(1)?)
                    .or_default()
                    .push(key, row.get(2)?);
            }
            let mut statement = self
                .conn
                .prepare(&format!("SELECT id, hex(sz) FROM {schema}.{fts}_docsize"))?;
            let mut rows = statement.query([])?;
            while let Some(row) = rows.next()? {
                let id: i64 = row.get(0)?;
                let text = if id == 0 {
                    "statistics".to_owned()
                } else {
                    hashes
                        .get(&id)
                        .map_or_else(|| format!("no text row {id}"), Clone::clone)
                };
                let words = postings.remove(&id).unwrap_or_default();
                each(&format!(
                    "text={text} tokens={} postings={words}",
                    row.get::<_, String>(1)?
                ));
            }
            for (id, words) in postings {
                each(&format!(
                    "missing docsize for {:?} postings={words}",
                    hashes.get(&id)
                ));
            }
        }
        Ok(())
    }

    /// Resolve physical keys only after accumulating positions, once per
    /// live entry. Segment, document and database row numbers can all change.
    fn prose_rows(&self, mut each: impl FnMut(&str)) -> Result<()> {
        let Some(prose) = crate::search::files::prose(&self.conn)? else {
            return Ok(());
        };
        let mut statement = self.conn.prepare(
            "SELECT ?1, CASE WHEN ?1 = 3 THEN (SELECT id FROM document WHERE pk = ?3)
                      ELSE (SELECT id FROM message WHERE pk = ?3) END,
                    CASE WHEN ?1 = 3 THEN ?2
                      ELSE (SELECT position FROM block WHERE pk = ?2) END,
                    (SELECT id FROM session WHERE pk = ?4), ?5, ?6, ?7, ?8, ?9",
        )?;
        prose.snapshot()?.entries(|values, words| {
            let fields = statement.query_row(rusqlite::params_from_iter(values), |row| {
                (0..9)
                    .map(|at| Ok(format!("{:?}", row.get::<_, rusqlite::types::Value>(at)?)))
                    .collect::<rusqlite::Result<Vec<_>>>()
            })?;
            each(&format!("{} postings={words}", fields.join(" ")));
            Ok(())
        })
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
    "search prose",
    "search output_fts",
    "search totals",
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
    pub entries: Entries,
    pub tables: Vec<(String, u64)>,
    pub differences: Vec<Difference>,
}

impl std::fmt::Display for Comparison {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(
            f,
            "{}",
            match self.entries {
                Entries::Numbers => "one archive: chains and revisions compared by number",
                Entries::Places => "two archives: chains compared by place, not by number",
            }
        )?;
        self.differences
            .iter()
            .try_for_each(|difference| difference.fmt(f))
    }
}

/// Compares the indexes at two `index/index.db` paths table by table,
/// keeping up to `examples` differing rows of each side per table.
pub fn compare(first: &Path, second: &Path, examples: usize) -> Result<Comparison> {
    let (a, b) = (Opened::open(first)?, Opened::open(second)?);
    let entries = if a.archive_id()? == b.archive_id()? {
        Entries::Numbers
    } else {
        Entries::Places
    };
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
                index.rows(&table, entries, |row| rows.push(digest(row)))?;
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
                index.rows(&table, entries, |row| {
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
        entries,
        tables,
        differences,
    })
}

/// The rows of `table`, by a name [`Comparison::tables`] gives, of the index
/// at `index_db`, sorted.
pub fn rows(index_db: &Path, table: &str) -> Result<Vec<String>> {
    let mut rows = Vec::new();
    Opened::open(index_db)?.rows(table, Entries::Numbers, |row| rows.push(row.to_owned()))?;
    rows.sort_unstable();
    Ok(rows)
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

/// The work an index still has queued: sessions waiting for their summaries, and texts
/// waiting for their full-text entries. Two indexes are compared once
/// neither has any.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Queued {
    pub summaries: u64,
    pub search: u64,
}

impl Queued {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// The work the index at `index_db` still has queued.
pub fn pending(index_db: &Path) -> Result<Queued> {
    let conn = crate::archive::open_read(index_db)?;
    let count = |table: &str| -> Result<u64> {
        Ok(conn
            .scalar::<i64>(&format!("SELECT count(*) FROM {table}"), [])?
            .max(0) as u64)
    };
    Ok(Queued {
        summaries: count("summary_pending")?,
        search: count("output_pending")? + count("prose_pending")?,
    })
}
