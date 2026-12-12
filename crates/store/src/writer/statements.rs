//! What a chain can state and the names and keys affected by replacing
//! a parse or changing which of an input's chains is most recent.
//!
//! Every table that holds rows of a chain is declared here once
//! ([`TABLES`]): what its rows are, which columns name the input, the
//! chain and the sessions a row is about, and whether a replaced parse's
//! rows are removed. A [`ReplacedChain`] keeps the previous message and
//! event keys for withdrawal. The writer handles changes to these rows
//! as they arrive, just as for an append. Old keys and changes of ownership
//! feed the same affected names as new statements.
//! Readers asking which sessions an input states use the same declaration
//! ([`sessions_of_selected_inputs`]). A
//! test reads the schema and fails for a table that refers to an input or
//! to a declared table and is not declared.

use super::parses::{ChangedNames, touch_copy};
use crate::Result;
use crate::change_summary::ChangeSummary;
use polylogue_model::{Session, SessionKind, Timestamp};
use rusqlite::types::Value;
use rusqlite::{Connection, params};
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap};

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

const CALL_OUTCOMES: ChainTable = statements(
    "background_outcome",
    StatementKind::CallOutcome,
    &["t.session_id"],
    Some("t.call_id"),
    true,
);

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
    CALL_OUTCOMES,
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
    /// Every chain of the input, for changes to facts shared across chains.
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
            self.item.expect("a statement's item"),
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

/// A parse may restate the same rows under different names. Remember only
/// the keys that can disappear and the facts used to interpret stable rows.
#[derive(Debug)]
pub(crate) struct ReplacedChain {
    pub(super) rows: Restated,
    owners: Owners,
}

impl ReplacedChain {
    pub(super) fn start(
        tx: &Connection,
        changes: &ChangeSummary,
        input_pk: i64,
        chain: i64,
        touched: &mut ChangedNames,
    ) -> Result<()> {
        // Each reset inventories the rows it replaces, including claims
        // and text written since an earlier reset in this unit. The final
        // ownership comparison still starts from the first reset.
        let rows = Scope::ReplacedChain(input_pk, chain).affect(tx, changes, touched)?;
        match touched.replaced.entry((input_pk, chain)) {
            Entry::Occupied(mut prior) => prior.get_mut().rows = rows,
            Entry::Vacant(entry) => {
                entry.insert(Self {
                    rows,
                    owners: Owners::read(tx, input_pk, chain)?,
                });
            }
        }
        Ok(())
    }

    pub(super) fn finish(
        self,
        tx: &Connection,
        input_pk: i64,
        chain: i64,
        touched: &mut ChangedNames,
    ) -> Result<()> {
        let mut before = self.owners;
        let after = Owners::read(tx, input_pk, chain)?;
        // Compare the completed parse, never the transient headers between parts.
        for (id, rank) in after.sessions {
            if before.sessions.remove(&id) != Some(rank) {
                touched.compose_whole(tx, &id)?;
            }
        }
        for id in before.sessions.keys() {
            touched.compose_whole(tx, id)?;
        }
        for (recording, alias) in before.aliases.symmetric_difference(&after.aliases) {
            // A withdrawn recording is no longer among the alias's current owners.
            touched.compose_whole(tx, recording)?;
            touch_copy(tx, alias, touched)?;
        }
        for (id, _, _) in before.copies.symmetric_difference(&after.copies) {
            touched.messages.entry(id.clone()).or_default();
        }
        Ok(())
    }
}

/// A row can keep its exact statement while its route or owner changes.
/// Only these facts outside the row enter those choices.
#[derive(Debug, Default)]
struct Owners {
    sessions: BTreeMap<String, (SessionKind, Option<Timestamp>)>,
    aliases: BTreeSet<(String, String)>,
    copies: BTreeSet<(String, String, String)>,
}

pub(super) fn rank(session: &Session) -> (SessionKind, Option<Timestamp>) {
    let start = if session.id.origin().as_str() == "chatgpt" {
        super::parses::intrinsic_start(session)
    } else {
        None
    };
    (session.kind, start)
}

impl Owners {
    fn read(tx: &Connection, input: i64, chain: i64) -> Result<Self> {
        let mut owners = Self::default();
        let mut headers = tx.prepare_cached(
            "SELECT session_json FROM session_parse WHERE input_pk=?1 AND chain=?2",
        )?;
        let mut rows = headers.query(params![input, chain])?;
        while let Some(row) = rows.next()? {
            let session: Session = serde_json::from_str(&row.get::<_, String>(0)?)?;
            let id = session.id.to_string();
            for alias in &session.aliases {
                owners.aliases.insert((id.clone(), alias.to_string()));
            }
            owners.sessions.insert(id, rank(&session));
        }
        // chatgpt_owner reads the relation, independent of occurrence
        // position or multiplicity. A sole claim has no competing owner.
        let mut members = tx.prepare_cached(
            "SELECT message_id,child_id,parent_id FROM shared_prefix_message m
             WHERE input_pk=?1 AND chain=?2 AND message_id >= 'chatgpt:' AND message_id < 'chatgpt;'
               AND EXISTS (SELECT 1 FROM message_other_parse o WHERE o.message_id=m.message_id)",
        )?;
        for member in members.query_map(params![input, chain], |row| <(_, _, _)>::try_from(row))? {
            owners.copies.insert(member?);
        }
        Ok(owners)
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
    fn remember(&mut self, tx: &Connection, scope: Scope, declared: &ChainTable) -> Result<()> {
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
            } else {
                self.events.insert(id, false);
            }
        }
        Ok(())
    }
}

impl Scope {
    /// Schedule pairing for the calls whose outcome statements are in this scope.
    pub(super) fn affect_call_outcomes(
        self,
        tx: &Connection,
        touched: &mut ChangedNames,
    ) -> Result<()> {
        let (input, chain) = self.key();
        let mut query = tx.prepare_cached(&CALL_OUTCOMES.row_keys(self))?;
        for pair in query.query_map(params![input, chain], |row| Ok((row.get(1)?, row.get(0)?)))? {
            touched.calls.insert(pair?);
        }
        Ok(())
    }

    /// Mark existing statements before they change. A replacement's writes
    /// name their new keys in the ordinary append path. Its old keys are
    /// needed here even if nothing in the new parse mentions them.
    pub(super) fn affect(
        self,
        tx: &Connection,
        changes: &ChangeSummary,
        touched: &mut ChangedNames,
    ) -> Result<Restated> {
        let (input_pk, chain) = self.key();
        let mut prior = Restated::default();
        for declared in TABLES {
            if matches!(declared.kind, StatementKind::Message | StatementKind::Event)
                && chain.is_some()
            {
                prior.remember(tx, self, declared)?;
                continue;
            }
            // Recency can change the choice among every chain of one input.
            // A replacement instead compares only the facts that rank rows.
            if matches!(self, Scope::Input(_)) {
                for column in declared.sessions {
                    for (session, _) in declared.read(tx, self, &format!("{column}, NULL"))? {
                        if let Some(session) = text(session) {
                            touched.compose_whole(tx, &session)?;
                        }
                    }
                }
            }
            let items = || {
                let item = declared.item.expect("the kind's tables name their item");
                let session = declared.sessions.first().copied().unwrap_or("NULL");
                declared.read(tx, self, &format!("{item}, {session}"))
            };
            match declared.kind {
                StatementKind::SessionFacts | StatementKind::Message => {}
                StatementKind::SessionAlias => {
                    if matches!(self, Scope::Input(_)) {
                        for (alias, _) in items()? {
                            if let Some(alias) = text(alias) {
                                touch_copy(tx, &alias, touched)?;
                            }
                        }
                    }
                }
                StatementKind::CallOutcome => self.affect_call_outcomes(tx, touched)?,
                StatementKind::Event => {
                    for (event, session) in items()? {
                        if session == Value::Null
                            && let Some(id) = text(event)
                        {
                            touched.events.entry(id).or_default();
                        }
                    }
                }
                StatementKind::Link => {
                    for (statement, _) in items()? {
                        if let Value::Blob(statement) = statement {
                            touched.links.insert(statement);
                        }
                    }
                }
                StatementKind::Document => {
                    for (document, _) in items()? {
                        touched.documents.extend(text(document));
                    }
                    for id in tx
                        .prepare_cached(&format!(
                            "SELECT k.value FROM {} t CROSS JOIN json_each(t.text_keys) k WHERE {}",
                            declared.table,
                            declared.in_scope(self)
                        ))?
                        .query_map(params![input_pk, chain], |row| row.get::<_, i64>(0))?
                    {
                        touched.released_texts.insert(id?);
                    }
                }
                StatementKind::CopiedPrefix => {
                    for (child, parent) in items()? {
                        let child = text(child).expect("a child is a session ID");
                        changes.link_child(tx, &child)?;
                        touched.sessions.insert(child);
                        touched.sessions.extend(text(parent));
                    }
                }
                StatementKind::RepositoryLookup => {
                    for (path, _) in items()? {
                        if let Some(path) = text(path) {
                            crate::repo_lookup::mark_sessions_under(tx, &path)?;
                        }
                    }
                }
                StatementKind::UnusedCounts => {
                    touched.capture_counts_changed |= tx
                        .prepare_cached(&format!(
                            concat!(
                                "SELECT EXISTS(SELECT 1 FROM {} t WHERE {} AND ",
                                crate::read::capture_count_item!(),
                                ")"
                            ),
                            declared.table,
                            declared.in_scope(self)
                        ))?
                        .query_row(params![input_pk, chain], |row| row.get::<_, bool>(0))?;
                }
                PartOf | ReadAsStated | Computed => {}
            }
        }
        Ok(prior)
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
