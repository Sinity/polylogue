//! What a chain can state and the names and keys affected by replacing
//! a parse or changing which of an input's chains is most recent.
//!
//! Every table that holds rows of a chain is declared here once
//! ([`TABLES`]): what its rows are, which columns name the input, the
//! chain and the sessions a row is about, and whether a replaced parse's
//! rows are removed. A [`ReplacedChain`] keeps the previous message and
//! event keys for withdrawal. The writer handles changes to these rows
//! as they arrive, just as for an append. For changes outside the rows,
//! including input recency, [`Named`] supplies the wider scope.
//! Readers asking which sessions an input states use the same declaration
//! ([`sessions_of_selected_inputs`]). A
//! test reads the schema and fails for a table that refers to an input or
//! to a declared table and is not declared.

use super::parses::{ChangedNames, touch_copy};
use crate::Result;
use crate::change_summary::ChangeSummary;
use rusqlite::types::Value;
use rusqlite::{Connection, params};
use std::collections::{BTreeSet, HashMap};

/// What the rows of one table of chain rows are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StatementKind {
    /// A session's own facts.
    SessionFacts,
    /// A session's record of a copy as its alias; the item is the copy.
    SessionAlias,
    /// A message, on the row it is shown from or beside it.
    Message,
    /// An event, on its row or beside it; the item is its stated ID. One
    /// that names no session is about its input.
    Event,
    /// A relation between two sessions; the item is the statement.
    Link,
    /// A document; the item is its ID.
    Document,
    /// The outcome of a call that ran in the background.
    CallOutcome,
    /// That one session begins with a copy of another's messages; the item
    /// is the child.
    CopiedPrefix,
    /// Which repository a directory is; the item is the directory.
    RepositoryLookup,
    /// Counts of what a parse did not use, which capture diagnostics read.
    UnusedCounts,
    /// Part of another statement, read where that statement is read.
    PartOf,
    /// Stated by a chain and read as stated: nothing shown is composed
    /// from it.
    ReadAsStated,
    /// Not a statement: a row computed from statements, or the writer's
    /// own record of the chain.
    Computed,
}

/// One table whose rows belong to chains.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ChainTable {
    pub table: &'static str,
    /// The column that holds the input: its row in `input_key`, or its ID
    /// where `input_by_id`.
    pub input: &'static str,
    pub input_by_id: bool,
    /// The column that holds the chain.
    pub chain: &'static str,
    pub kind: StatementKind,
    /// The sessions a row names, as stated: expressions over the table as
    /// `t`.
    pub sessions: &'static [&'static str],
    /// What a row states, by the name composition knows it under, for the
    /// kinds that say they have one: an expression over the table as `t`.
    pub item: Option<&'static str>,
    /// Its rows of a chain are removed when the chain's replacement
    /// starts, and written again by the new parse. Messages and events
    /// stay: the new parse's statements are compared with them.
    pub replaced_whole: bool,
}

/// A table of statements, keyed by `input_pk` and `chain`.
const fn statements(
    table: &'static str,
    kind: StatementKind,
    sessions: &'static [&'static str],
    item: Option<&'static str>,
    replaced_whole: bool,
) -> ChainTable {
    ChainTable {
        table,
        input: "input_pk",
        input_by_id: false,
        chain: "chain",
        kind,
        sessions,
        item,
        replaced_whole,
    }
}

/// A table of shown rows, each carrying the statement it is shown from:
/// its chain is `source_chain`.
const fn shown_rows(
    table: &'static str,
    kind: StatementKind,
    sessions: &'static [&'static str],
    item: Option<&'static str>,
) -> ChainTable {
    ChainTable {
        table,
        input: "input_pk",
        input_by_id: false,
        chain: "source_chain",
        kind,
        sessions,
        item,
        replaced_whole: false,
    }
}

/// The session a shown row's own statement names: the one it states where
/// that differs from the session the row is shown in.
const ON_ROW: &str =
    "coalesce(t.stated_session, (SELECT s.id FROM session s WHERE s.pk = t.session_pk))";

use StatementKind::{Computed, PartOf, ReadAsStated};

/// Every table of chain rows.
pub(crate) const TABLES: &[ChainTable] = &[
    statements(
        "session_parse",
        StatementKind::SessionFacts,
        &["t.session_id"],
        None,
        true,
    ),
    statements(
        "session_alias",
        StatementKind::SessionAlias,
        &["t.session_id", "t.alias"],
        Some("t.alias"),
        true,
    ),
    shown_rows(
        "message",
        StatementKind::Message,
        &[ON_ROW],
        Some("coalesce(t.stated_id,t.id)"),
    ),
    statements(
        "message_other_parse",
        StatementKind::Message,
        &["t.session_id"],
        Some("t.message_id"),
        false,
    ),
    shown_rows(
        "event",
        StatementKind::Event,
        &[ON_ROW],
        Some("coalesce(t.stated_id, t.id)"),
    ),
    statements(
        "event_other_parse",
        StatementKind::Event,
        &["t.session_id"],
        Some("t.event_id"),
        false,
    ),
    statements(
        "link_parse",
        StatementKind::Link,
        &["t.parent_id", "t.child_id"],
        Some("t.statement"),
        true,
    ),
    statements(
        "document_parse",
        StatementKind::Document,
        &[],
        Some("t.document_id"),
        true,
    ),
    statements(
        "background_outcome",
        StatementKind::CallOutcome,
        &["t.session_id"],
        None,
        true,
    ),
    statements(
        "shared_prefix",
        StatementKind::CopiedPrefix,
        &["t.parent_id", "t.child_id"],
        Some("t.child_id"),
        true,
    ),
    statements(
        "repository",
        StatementKind::RepositoryLookup,
        &[],
        Some("t.path"),
        true,
    ),
    statements("parse_unused", StatementKind::UnusedCounts, &[], None, true),
    statements(
        "shared_prefix_message",
        // The copied prefix whose members it lists.
        PartOf,
        &[],
        None,
        true,
    ),
    statements(
        "message_hook_field",
        // The message that states the field.
        PartOf,
        &[],
        None,
        false,
    ),
    statements(
        "message_alias",
        // Names its own chain's later records resolve.
        ReadAsStated,
        &[],
        None,
        true,
    ),
    statements(
        "complete_export",
        // The newest message time a complete export holds.
        ReadAsStated,
        &[],
        None,
        true,
    ),
    statements(
        "field_shape_parse",
        // The wire shapes a chain's records had, kept by parser version.
        ReadAsStated,
        &[],
        None,
        false,
    ),
    statements(
        "field_shape_occurrence",
        // One parsed part's wire shapes.
        ReadAsStated,
        &[],
        None,
        false,
    ),
    statements(
        "chain_session_end",
        // Where a chain's messages of a session end.
        Computed,
        &[],
        None,
        true,
    ),
    statements(
        "message_route",
        // Which statement a shown message takes a field group from.
        Computed,
        &[],
        None,
        false,
    ),
    shown_rows(
        "session_link",
        // The relation composed from link statements.
        Computed,
        &[],
        None,
    ),
    shown_rows(
        "document",
        // The document composed from its statements.
        Computed,
        &[],
        None,
    ),
    statements(
        "parse_state",
        // How far the chain is parsed.
        Computed,
        &[],
        None,
        false,
    ),
];

/// The statements whose change is being followed.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Scope {
    /// Which of the input's chains is the most recent has changed.
    Input(i64),
    /// The chain's parse is being replaced. Its messages and events are
    /// compared with the new parse's as they arrive, and those not stated
    /// again are withdrawn when the transaction's rows are finished.
    ReplacedChain(i64, i64),
}

impl Scope {
    /// The input's row, and the chain or none for every chain of it.
    fn key(self) -> (i64, Option<i64>) {
        match self {
            Self::Input(input_pk) => (input_pk, None),
            Self::ReplacedChain(input_pk, chain) => (input_pk, Some(chain)),
        }
    }
}

impl ChainTable {
    /// Uses the input and chain as a composite seek when replacing a chain.
    /// An input-wide read binds a null chain and uses the input key alone.
    pub(crate) fn in_scope(&self, scope: Scope) -> String {
        let input = if self.input_by_id {
            format!(
                "t.{} = (SELECT id FROM input_key WHERE pk = ?1)",
                self.input
            )
        } else {
            format!("t.{} = ?1", self.input)
        };
        match scope {
            Scope::Input(_) => format!("{input} AND ?2 IS NULL"),
            Scope::ReplacedChain(..) => format!("{input} AND t.{} = ?2", self.chain),
        }
    }

    fn row_keys(&self, scope: Scope) -> String {
        format!(
            "SELECT {}, {} FROM {} t WHERE {}",
            self.item.expect("a message or event ID"),
            self.sessions[0],
            self.table,
            self.in_scope(scope)
        )
    }

    fn read(&self, tx: &Connection, scope: Scope, columns: &str) -> Result<Vec<(Value, Value)>> {
        let (input_pk, chain) = scope.key();
        Ok(tx
            .prepare_cached(&format!(
                "SELECT DISTINCT {columns} FROM {} t WHERE {}",
                self.table,
                self.in_scope(scope)
            ))?
            .query_map(params![input_pk, chain], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })?
            .collect::<rusqlite::Result<_>>()?)
    }

    /// Removes the table's rows of a chain.
    pub(crate) fn remove(&self, tx: &Connection, input_pk: i64, chain: i64) -> Result<()> {
        tx.prepare_cached(&format!(
            "DELETE FROM {} AS t WHERE {}",
            self.table,
            self.in_scope(Scope::ReplacedChain(input_pk, chain))
        ))?
        .execute(params![input_pk, chain])?;
        Ok(())
    }
}

fn text(value: Value) -> Option<String> {
    match value {
        Value::Text(text) => Some(text),
        _ => None,
    }
}

#[cfg(test)]
pub(super) fn replacement_reads(kind: StatementKind) -> impl Iterator<Item = String> {
    TABLES
        .iter()
        .filter(move |table| table.kind == kind)
        .map(|table| table.row_keys(Scope::ReplacedChain(1, 1)))
}

/// ChatGPT exports and capture streams can state one native node in
/// several conversations in the same chain.
pub(in crate::writer) fn statement_session<'a>(id: &str, session: &'a str) -> &'a str {
    if id.starts_with("chatgpt:") {
        session
    } else {
        ""
    }
}

/// A replacement keeps the old names for changes outside messages and
/// events, and the keys needed to recognize withdrawals within them.
#[derive(Debug)]
pub(crate) struct ReplacedChain {
    pub named: Named,
    pub outside_rows: [u8; 32],
    pub(super) rows: Restated,
}

impl ReplacedChain {
    pub(super) fn start(
        tx: &Connection,
        changes: &ChangeSummary,
        input_pk: i64,
        chain: i64,
    ) -> Result<Self> {
        let mut rows = Restated::default();
        let named = Named::collect(
            tx,
            changes,
            Scope::ReplacedChain(input_pk, chain),
            Some(&mut rows),
        )?;
        Ok(Self {
            named,
            outside_rows: stated_outside_rows(tx, input_pk, chain)?,
            rows,
        })
    }
}

/// An old key starts absent from the incoming parse. Its first occurrence
/// sets the flag, even for unchanged bytes. Later parts merge against that
/// occurrence. Only keys still absent after the last part are withdrawn.
#[derive(Debug, Default)]
pub(super) struct Restated {
    pub messages: HashMap<(String, String), bool>,
    pub events: HashMap<String, bool>,
}

impl Restated {
    /// Use the same source and session columns as the other chain reads.
    /// Stream keys directly into the inventory, without reading row bodies.
    fn remember(
        &mut self,
        tx: &Connection,
        scope: Scope,
        declared: &ChainTable,
        named: &mut Named,
    ) -> Result<()> {
        let (input, chain) = scope.key();
        let mut query = tx.prepare_cached(&declared.row_keys(scope))?;
        let mut rows = query.query(params![input, chain])?;
        while let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            let session: Option<String> = row.get(1)?;
            if declared.kind == StatementKind::Message {
                let session = session
                    .ok_or_else(|| crate::StoreError::stored(1, "missing message session"))?;
                let key = statement_session(&id, &session).to_owned();
                self.messages.insert((id, key), false);
                named.sessions.insert(session);
            } else {
                if let Some(session) = session {
                    named.sessions.insert(session);
                } else {
                    named.input_events.insert(id.clone());
                }
                self.events.insert(id, false);
            }
        }
        Ok(())
    }
}

/// What the statements in a scope name: the sessions to compose whole and
/// what they state outside sessions, read before the statements change.
#[derive(Debug, Default)]
pub(crate) struct Named {
    /// Sessions, as stated.
    sessions: BTreeSet<String>,
    /// Copies a session records as its alias.
    copies: BTreeSet<String>,
    /// Events about their input, by stated ID.
    input_events: BTreeSet<String>,
    links: BTreeSet<Vec<u8>>,
    documents: BTreeSet<String>,
    /// Texts the document statements list.
    document_texts: BTreeSet<i64>,
    /// Directories a repository lookup names.
    directories: BTreeSet<String>,
    /// Counts that capture diagnostics read.
    capture_counts: bool,
}

impl Named {
    pub(crate) fn has_capture_counts(&self) -> bool {
        self.capture_counts
    }

    /// Reads what the statements in `scope` name. The relations of the
    /// sessions a copied prefix names as children are recorded in
    /// `changes` as they stand, before the statements change.
    pub(crate) fn read(tx: &Connection, changes: &ChangeSummary, scope: Scope) -> Result<Self> {
        Self::collect(tx, changes, scope, None)
    }

    fn collect(
        tx: &Connection,
        changes: &ChangeSummary,
        scope: Scope,
        mut prior: Option<&mut Restated>,
    ) -> Result<Self> {
        let mut named = Self::default();
        let (input_pk, chain) = scope.key();
        for declared in TABLES {
            if matches!(declared.kind, StatementKind::Message | StatementKind::Event)
                && let Some(prior) = &mut prior
            {
                prior.remember(tx, scope, declared, &mut named)?;
                continue;
            }
            for session in declared.sessions {
                for (session, _) in declared.read(tx, scope, &format!("{session}, NULL"))? {
                    named.sessions.extend(text(session));
                }
            }
            let items = |tx: &Connection| -> Result<Vec<(Value, Value)>> {
                let item = declared.item.expect("the kind's tables name their item");
                let session = declared.sessions.first().copied().unwrap_or("NULL");
                declared.read(tx, scope, &format!("{item}, {session}"))
            };
            match declared.kind {
                StatementKind::SessionFacts
                | StatementKind::Message
                | StatementKind::CallOutcome => {}
                StatementKind::SessionAlias => {
                    for (alias, _) in items(tx)? {
                        named.copies.extend(text(alias));
                    }
                }
                StatementKind::Event => {
                    // An event about its input belongs to no session.
                    for (event, session) in items(tx)? {
                        if session == Value::Null {
                            named.input_events.extend(text(event));
                        }
                    }
                }
                StatementKind::Link => {
                    for (statement, _) in items(tx)? {
                        if let Value::Blob(statement) = statement {
                            named.links.insert(statement);
                        }
                    }
                }
                StatementKind::Document => {
                    for (document, _) in items(tx)? {
                        named.documents.extend(text(document));
                    }
                    for id in tx
                        .prepare_cached(&format!(
                            "SELECT k.value FROM {} t CROSS JOIN json_each(t.text_keys) k WHERE {}",
                            declared.table,
                            declared.in_scope(scope)
                        ))?
                        .query_map(params![input_pk, chain], |row| row.get::<_, i64>(0))?
                    {
                        named.document_texts.insert(id?);
                    }
                }
                StatementKind::CopiedPrefix => {
                    for (child, _) in items(tx)? {
                        changes.link_child(tx, &text(child).expect("a child is a session ID"))?;
                    }
                }
                StatementKind::RepositoryLookup => {
                    for (path, _) in items(tx)? {
                        named.directories.extend(text(path));
                    }
                }
                StatementKind::UnusedCounts => {
                    named.capture_counts |= tx
                        .prepare_cached(&format!(
                            concat!(
                                "SELECT EXISTS(SELECT 1 FROM {} t WHERE {} AND ",
                                crate::read::capture_count_item!(),
                                ")"
                            ),
                            declared.table,
                            declared.in_scope(scope)
                        ))?
                        .query_row(params![input_pk, chain], |row| row.get::<_, bool>(0))?;
                }
                PartOf | ReadAsStated | Computed => {}
            }
        }
        Ok(named)
    }

    /// Follows a change to the statements that named these, one that is
    /// not an append: every session is composed whole, with every summary
    /// of it computed again from its first row, and what was stated
    /// outside sessions is composed by name.
    pub(crate) fn changed(self, tx: &Connection, touched: &mut ChangedNames) -> Result<()> {
        for session in &self.sessions {
            touched.compose_whole(tx, session)?;
        }

        for copy in &self.copies {
            touch_copy(tx, copy, touched)?;
        }
        for event in self.input_events {
            touched.events.entry(event).or_default();
        }
        touched.links.extend(self.links);
        touched.documents.extend(self.documents);
        // The texts the statements listed are held by them no longer when
        // they were removed.
        touched.released_texts.extend(self.document_texts);
        for directory in &self.directories {
            crate::repo_lookup::mark_sessions_under(tx, directory)?;
        }
        touched.capture_counts_changed |= self.capture_counts;
        Ok(())
    }
}

/// Whether the chain states anything: a row in any table of statements.
pub(crate) fn states_anything(tx: &Connection, input_pk: i64, chain: i64) -> Result<bool> {
    let scope = Scope::ReplacedChain(input_pk, chain);
    for declared in TABLES {
        if matches!(declared.kind, Computed) {
            continue;
        }
        if tx
            .prepare_cached(&format!(
                "SELECT EXISTS(SELECT 1 FROM {} t WHERE {})",
                declared.table,
                declared.in_scope(scope)
            ))?
            .query_row(params![input_pk, Some(chain)], |row| row.get(0))?
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// What a chain states now in the tables its replacement removes and
/// writes again, and in the parts of its messages: a digest of the rows,
/// in key order, without the commit they were read at. A replacement that
/// leaves it as it was stated nothing else in them.
pub(crate) fn stated_outside_rows(tx: &Connection, input_pk: i64, chain: i64) -> Result<[u8; 32]> {
    let mut digest = blake3::Hasher::new();
    let scope = Scope::ReplacedChain(input_pk, chain);
    for declared in TABLES {
        let compared = match declared.kind {
            // Compared statement by statement as the new parse arrives.
            StatementKind::Message | StatementKind::Event => false,
            // Kept by the writer or composed, or read by nothing shown.
            Computed | ReadAsStated | StatementKind::UnusedCounts => false,
            StatementKind::SessionFacts
            | StatementKind::SessionAlias
            | StatementKind::Link
            | StatementKind::Document
            | StatementKind::CallOutcome
            | StatementKind::CopiedPrefix
            | StatementKind::RepositoryLookup
            | PartOf => true,
        };
        if !compared {
            continue;
        }
        let columns: Vec<String> = tx
            .prepare_cached("SELECT name FROM pragma_table_info(?1) WHERE name <> 'commit_number'")?
            .query_map([declared.table], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        let quoted: Vec<String> = columns
            .iter()
            .map(|column| format!("quote(t.\"{column}\")"))
            .collect();
        digest.update(declared.table.as_bytes());
        let mut statement = tx.prepare_cached(&format!(
            "SELECT {} FROM {} t WHERE {} ORDER BY 1",
            quoted.join(" || ',' || "),
            declared.table,
            declared.in_scope(scope)
        ))?;
        let mut rows = statement.query(params![input_pk, Some(chain)])?;
        while let Some(row) = rows.next()? {
            let text: String = row.get(0)?;
            digest.update(&(text.len() as u64).to_le_bytes());
            digest.update(text.as_bytes());
        }
    }
    Ok(*digest.finalize().as_bytes())
}

/// The sessions the inputs in `selected(pk, id)` state, as `(input ID,
/// stated session ID)` rows: one arm for each column of a declared table
/// that names a session, each found by the input's key.
pub(crate) fn sessions_of_selected_inputs() -> String {
    TABLES
        .iter()
        .flat_map(|declared| {
            let on = if declared.input_by_id {
                format!("t.{} = i.id", declared.input)
            } else {
                format!("t.{} = i.pk", declared.input)
            };
            declared.sessions.iter().map(move |session| {
                format!(
                    "SELECT i.id, {session} FROM selected i CROSS JOIN {} t ON {on}",
                    declared.table
                )
            })
        })
        .collect::<Vec<_>>()
        .join("\nUNION\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// Tables that refer to an input, or to a row of a declared table, and
    /// hold no statement of a chain themselves.
    const NOT_CHAIN_ROWS: &[(&str, &str)] = &[
        (
            "block",
            "a shown message's blocks: written and removed with its row",
        ),
        ("document_block", "a shown document's blocks"),
        (
            "side_file",
            "a file beside an origin's sessions, by the input observed at its path",
        ),
        (
            "catch_up_order",
            "an input's place in the catch-up order, taken from inputs.db",
        ),
        (
            "import_member",
            "a member of an import, named by the import",
        ),
        (
            "import_asset_metadata",
            "an import's asset metadata, named by the import",
        ),
        (
            "import_asset_sidecar",
            "an import's sidecar, named by the import",
        ),
    ];

    fn column<T: rusqlite::types::FromSql>(conn: &Connection, sql: &str, table: &str) -> Vec<T> {
        conn.prepare(sql)
            .unwrap()
            .query_map([table], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap()
    }

    /// A table of the index holds chain rows when it has a foreign key to
    /// `input_key` or to a table that does, or a column named for an input
    /// or a chain. Every such table is declared, with the columns that
    /// hold its input and chain, or listed above with why it is not one.
    #[test]
    fn every_table_that_refers_to_an_input_or_a_chain_is_declared() {
        let conn = Connection::open_in_memory().unwrap();
        crate::schema::create_index(&conn).unwrap();
        let tables: Vec<String> = conn
            .prepare("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        let declared: BTreeMap<&str, &ChainTable> =
            TABLES.iter().map(|table| (table.table, table)).collect();
        assert_eq!(declared.len(), TABLES.len(), "a table is declared twice");
        let exempt: BTreeSet<&str> = NOT_CHAIN_ROWS.iter().map(|(table, _)| *table).collect();
        let mut refers = BTreeMap::<String, Vec<String>>::new();
        for name in &tables {
            let columns: Vec<String> =
                column(&conn, "SELECT name FROM pragma_table_info(?1)", name);
            let references: Vec<String> = column(
                &conn,
                "SELECT DISTINCT \"table\" FROM pragma_foreign_key_list(?1)",
                name,
            );
            let mut why = Vec::new();
            for column in &columns {
                if column.contains("chain") || column == "input" || column.contains("input_") {
                    why.push(format!("its column {column}"));
                }
            }
            for referred in &references {
                if referred == "input_key" || declared.contains_key(referred.as_str()) {
                    why.push(format!("its foreign key to {referred}"));
                }
            }
            if !why.is_empty() && name != "input_key" {
                refers.insert(name.clone(), why);
            }
            if let Some(table) = declared.get(name.as_str()) {
                for held in [table.input, table.chain] {
                    assert!(columns.iter().any(|c| c == held), "{name} has no {held}");
                }
                assert_eq!(
                    table.input_by_id,
                    !references.iter().any(|referred| referred == "input_key")
                        && table.input != "input_pk",
                    "{name} names its input by ID or by a key of input_key"
                );
            }
        }
        let undeclared: Vec<_> = refers
            .iter()
            .filter(|(name, _)| {
                !declared.contains_key(name.as_str()) && !exempt.contains(name.as_str())
            })
            .collect();
        assert!(undeclared.is_empty(), "not declared: {undeclared:?}");
        for name in declared.keys().chain(&exempt) {
            assert!(
                refers.contains_key(*name),
                "{name} is listed and refers to no input or chain"
            );
        }
        for name in &exempt {
            assert!(!declared.contains_key(name), "{name} is listed twice");
        }
    }

    /// The declared columns are those of the tables: every scope's reads
    /// prepare.
    #[test]
    fn the_declared_columns_and_expressions_are_read_from_their_tables() {
        let conn = Connection::open_in_memory().unwrap();
        crate::schema::create_index(&conn).unwrap();
        for declared in TABLES {
            for expression in declared.sessions.iter().chain(&declared.item) {
                declared
                    .read(&conn, Scope::Input(1), &format!("{expression}, NULL"))
                    .unwrap();
            }
            declared.remove(&conn, 1, 1).unwrap();
        }
        conn.prepare(&format!(
            "WITH selected(pk, id) AS (SELECT 1, 'a') {}",
            sessions_of_selected_inputs()
        ))
        .unwrap();
    }
}
