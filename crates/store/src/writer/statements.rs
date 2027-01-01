//! What a chain can state and the names and keys affected by replacing
//! a parse or changing which of an input's chains is most recent.
//!
//! Every table that holds rows of a chain is declared here once
//! ([`TABLES`]): what its rows are, which columns name the input, the
//! chain and the sessions a row is about, and whether a replaced parse's
//! rows are removed. A [`ReplacedChain`] keeps the previous message, alias and
//! event keys for withdrawal. It combines links across parts before comparing
//! them with their prior statements. Old keys and changes of ownership
//! feed the same affected names as new statements.
//! Readers asking which sessions an input states use the same declaration
//! ([`sessions_of_selected_inputs`]). A
//! test reads the schema and fails for a table that refers to an input or
//! to a declared table and is not declared.

use super::parses::{ChangedNames, touch_copy};
use crate::Result;
use crate::change_summary::ChangeSummary;
use crate::helpers::ConnExt;
use polylogue_model::{Session, SessionKind, Timestamp};
use rusqlite::types::Value;
use rusqlite::{Connection, params};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// What the rows of one table of chain rows are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StatementKind {
    /// A session's own facts.
    SessionFacts,
    /// A session's record of a copy as its alias; the item is the copy.
    SessionAlias,
    /// A message as stated by one chain within a conversation.
    Message,
    /// An event by its stated ID. An event without a session belongs to its input.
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
    /// What a directory was at a time; the item is the directory.
    Directory,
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
    /// starts, and written again by the new parse. Otherwise the new
    /// parse's statements are compared with the stored rows.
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

/// A displayed link or document names its contributing chain.
const fn projection(table: &'static str) -> ChainTable {
    ChainTable {
        chain: "source_chain",
        ..statements(table, StatementKind::Computed, &[], None, false)
    }
}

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
    statements(
        "message_parse",
        StatementKind::Message,
        &["t.session_id"],
        Some("t.message_id"),
        false,
    ),
    statements(
        "event_parse",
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
        false,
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
        "directory_statement",
        StatementKind::Directory,
        &[],
        Some("t.path"),
        true,
    ),
    statements("parse_unused", ReadAsStated, &[], None, true),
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
        false,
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
        "unexpected_field",
        // What the chain's records held that their parser does not declare.
        ReadAsStated,
        &[],
        None,
        true,
    ),
    statements(
        "held_field",
        // Which declared fields the chain's records held.
        ReadAsStated,
        &[],
        None,
        true,
    ),
    projection("session_link"),
    projection("document"),
    statements(
        "parse_state",
        // How far the chain is parsed.
        Computed,
        &[],
        None,
        false,
    ),
    statements(
        "parser_checkpoint",
        // What the chain's parser carries there.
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

/// The names an input's events that end or empty an active path are shown
/// under ([`crate::summary::is_path_marker`]).
const PATH_MARKERS: &str = "SELECT DISTINCT coalesce(shown_as, event_id) FROM event_parse
     WHERE input_pk = ?1 AND kind IN ('active_leaf','active_path_empty','active_path_unknown')";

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
    pub(super) missing_aliases: BTreeSet<String>,
    pub(super) aliases_written: bool,
    pub(super) links: BTreeMap<Vec<u8>, super::parses::StatedLink>,
    owners: Owners,
}

impl ReplacedChain {
    pub(super) fn start(
        tx: &Connection,
        changes: &ChangeSummary,
        input_pk: i64,
        chain: i64,
        compared: Option<Restated>,
        touched: &mut ChangedNames,
    ) -> Result<()> {
        // Only a parse's first part starts it again, and a unit holds one
        // parse of a chain. A second start would lose the owners the first
        // one read.
        if touched.replaced.contains_key(&(input_pk, chain)) {
            return Err(crate::StoreError::internal(
                "a chain's parse starts twice in one unit",
            ));
        }
        let rows = match compared {
            Some(rows) => rows,
            None => Restated::of(tx, input_pk, chain)?,
        };
        Scope::ReplacedChain(input_pk, chain).affect(tx, changes, touched)?;
        let owners = Owners::read(tx, input_pk, chain)?;
        // Keep only the old names. Each part upserts the last value it
        // states, so repeated names need no special treatment.
        let missing_aliases = tx
            .prepare_cached("SELECT name FROM message_alias WHERE input_pk=?1 AND chain=?2")?
            .query_map(params![input_pk, chain], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        touched.replaced.insert(
            (input_pk, chain),
            Self {
                rows,
                missing_aliases,
                aliases_written: false,
                links: BTreeMap::new(),
                owners,
            },
        );
        Ok(())
    }

    pub(super) fn finish(
        self,
        tx: &Connection,
        input_pk: i64,
        chain: i64,
        touched: &mut ChangedNames,
    ) -> Result<()> {
        let aliases_changed = self.aliases_written || !self.missing_aliases.is_empty();
        for name in self.missing_aliases {
            tx.prepare_cached(
                "DELETE FROM message_alias WHERE input_pk=?1 AND chain=?2 AND name=?3",
            )?
            .execute(params![input_pk, chain, name])?;
        }
        // A later part can supply stronger evidence for the same statement.
        // Compare once, after all parts, and withdraw only the missing keys.
        let mut missing = tx
            .prepare_cached("SELECT statement FROM link_parse WHERE input_pk=?1 AND chain=?2")?
            .query_map(params![input_pk, chain], |row| row.get::<_, Vec<u8>>(0))?
            .collect::<rusqlite::Result<BTreeSet<_>>>()?;
        for (statement, link) in self.links {
            let present = missing.remove(&statement);
            if link.write(tx, input_pk, chain, &statement)? {
                if present {
                    touched.links.insert(statement);
                } else {
                    touch_link(tx, input_pk, chain, &statement, touched)?;
                }
            }
        }
        for statement in missing {
            tx.prepare_cached(
                "DELETE FROM link_parse WHERE input_pk=?1 AND chain=?2 AND statement=?3",
            )?
            .execute(params![input_pk, chain, statement])?;
            touch_link(tx, input_pk, chain, &statement, touched)?;
        }
        let mut before = self.owners;
        let after = Owners::read(tx, input_pk, chain)?;
        // Compare the completed parse, never the transient headers between parts.
        for (id, (rank, facts)) in after.sessions {
            // The alias for a joined response can appear or disappear
            // without changing the displayed body of either message.
            if (aliases_changed || touched.sessions.contains(&id))
                && rank.0 == SessionKind::Subagent
                && id.starts_with("claude-code:")
            {
                touched.remarked.insert(id.clone());
            }
            let prior = before.sessions.remove(&id);
            if prior.as_ref().map(|(rank, _)| rank) != Some(&rank) {
                touched.compose_whole(tx, &id)?;
            }
            if prior.is_none_or(|(_, prior)| prior != facts) {
                touched.sessions.insert(id);
            }
        }
        for id in before.sessions.keys() {
            touched.compose_whole(tx, id)?;
            touched.sessions.insert(id.clone());
        }
        for (session, call, ..) in before.outcomes.symmetric_difference(&after.outcomes) {
            touched.calls.insert((session.clone(), call.clone()));
        }
        // The origin selector uses existence of a pair, independently
        // of a run's member digest, source or commit position.
        fn pairs(prefixes: &BTreeSet<Prefix>) -> BTreeSet<(&str, &str)> {
            prefixes
                .iter()
                .map(|p| (p.parent.as_str(), p.child.as_str()))
                .collect()
        }
        let old_pairs = pairs(&before.prefixes);
        let new_pairs = pairs(&after.prefixes);
        for &(parent, child) in old_pairs.symmetric_difference(&new_pairs) {
            touched
                .origin_pairs
                .insert((parent.to_owned(), child.to_owned()));
        }
        for prefix in before.prefixes.symmetric_difference(&after.prefixes) {
            touched.sessions.insert(prefix.parent.clone());
            touched.sessions.insert(prefix.child.clone());
        }
        for (recording, alias) in before.aliases.symmetric_difference(&after.aliases) {
            // A withdrawn recording is no longer among the alias's current owners.
            touch_copy(tx, recording, alias, touched)?;
        }
        for (id, _, _) in before.copies.symmetric_difference(&after.copies) {
            touched.messages.entry(id.clone()).or_default();
        }
        Ok(())
    }
}

/// `statement` begins or ceases to be stated by the chain. Its origin is
/// decided again unless another chain states it too.
fn touch_link(
    tx: &Connection,
    input_pk: i64,
    chain: i64,
    statement: &[u8],
    touched: &mut ChangedNames,
) -> Result<()> {
    if !tx.exists(
        "SELECT EXISTS(SELECT 1 FROM link_parse
         WHERE statement=?1 AND (input_pk,chain) IS NOT (?2,?3))",
        params![statement, input_pk, chain],
    )? {
        let (parent, child, kind, ..): (
            String,
            String,
            String,
            Option<String>,
            Option<String>,
            Option<String>,
        ) = serde_json::from_slice(statement)?;
        if kind != "reference" {
            touched.origin_pairs.insert((parent, child));
        }
    }
    touched.links.insert(statement.to_vec());
    Ok(())
}

/// What a chain states besides its messages and events. A replacement
/// writes all of it again and compares it once the new parse is complete,
/// so facts stated again as they were cause no composition.
#[derive(Debug, Default)]
struct Owners {
    /// Each session's rank and its facts as stored.
    sessions: BTreeMap<String, (Rank, StatedFacts)>,
    aliases: BTreeSet<(String, String)>,
    copies: BTreeSet<(String, String, String)>,
    /// Session, call, turn, position and body of each background outcome.
    outcomes: BTreeSet<(String, String, String, i64, String)>,
    prefixes: BTreeSet<Prefix>,
}

type Rank = (SessionKind, Option<Timestamp>);
/// A session's facts as JSON, and the commit that stated them.
type StatedFacts = (String, Option<i64>);

/// A copied prefix without the parser version that read it, which every new
/// version changes.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Prefix {
    parent: String,
    child: String,
    mode: String,
    source: (String, i64),
    expected: Option<i64>,
    committed: Option<i64>,
    /// The hash of its members in order.
    members: [u8; 32],
}

pub(super) fn rank(session: &Session) -> Rank {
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
            "SELECT session_json, commit_number FROM session_parse WHERE input_pk=?1 AND chain=?2",
        )?;
        let mut rows = headers.query(params![input, chain])?;
        while let Some(row) = rows.next()? {
            let facts: StatedFacts = (row.get(0)?, row.get(1)?);
            let session: Session = serde_json::from_str(&facts.0)?;
            let id = session.id.to_string();
            for alias in &session.aliases {
                owners.aliases.insert((id.clone(), alias.to_string()));
            }
            owners.sessions.insert(id, (rank(&session), facts));
        }
        owners.outcomes = tx
            .prepare_cached(
                "SELECT session_id,call_id,turn_id,position,body FROM background_outcome
                 WHERE input_pk=?1 AND chain=?2",
            )?
            .query_map(params![input, chain], |row| {
                <(_, _, _, _, _)>::try_from(row)
            })?
            .collect::<rusqlite::Result<_>>()?;
        owners.prefixes = prefixes(tx, input, chain)?;
        // chatgpt_owner reads the relation, independent of occurrence
        // position or multiplicity. A sole statement has no competing owner.
        let mut members = tx.prepare_cached(
            "SELECT m.message_id,r.child_id,r.parent_id FROM shared_prefix r
             JOIN shared_prefix_message m ON m.prefix_pk=r.pk
             WHERE r.input_pk=?1 AND r.chain=?2 AND r.mode='listed'
               AND m.message_id >= 'chatgpt:' AND m.message_id < 'chatgpt;'
               AND EXISTS (SELECT 1 FROM message_parse p
                           WHERE p.message_id=m.message_id LIMIT 1 OFFSET 1)",
        )?;
        for member in members.query_map(params![input, chain], |row| <(_, _, _)>::try_from(row))? {
            owners.copies.insert(member?);
        }
        Ok(owners)
    }
}

fn prefixes(tx: &Connection, input: i64, chain: i64) -> Result<BTreeSet<Prefix>> {
    let mut stated = BTreeSet::new();
    let mut prefixes = tx.prepare_cached(
        "SELECT pk,parent_id,child_id,mode,source_input,source_chain,expected_members,commit_number
         FROM shared_prefix WHERE input_pk=?1 AND chain=?2",
    )?;
    let mut members = tx.prepare_cached(
        "SELECT message_id,position,record_position,agreeing_blocks FROM shared_prefix_message
         WHERE prefix_pk=?1 ORDER BY message_id,position,record_position",
    )?;
    let mut rows = prefixes.query(params![input, chain])?;
    while let Some(row) = rows.next()? {
        let mut hash = blake3::Hasher::new();
        let mut members = members.query([row.get::<_, i64>(0)?])?;
        while let Some(member) = members.next()? {
            for column in 0..4 {
                let value = member
                    .get_ref(column)?
                    .as_bytes_or_null()
                    .map_err(|error| crate::StoreError::stored(column, error.to_string()))?;
                hash.update(&[u8::from(value.is_some())]);
                let value = value.unwrap_or_default();
                hash.update(&(value.len() as u64).to_le_bytes());
                hash.update(value);
            }
        }
        stated.insert(Prefix {
            parent: row.get(1)?,
            child: row.get(2)?,
            mode: row.get(3)?,
            source: (row.get(4)?, row.get(5)?),
            expected: row.get(6)?,
            committed: row.get(7)?,
            members: *hash.finalize().as_bytes(),
        });
    }
    Ok(stated)
}

/// An old key starts absent from the incoming parse. Its first occurrence
/// sets the flag, even for unchanged bytes. Later parts merge against that
/// occurrence. Only keys still absent after the last part are withdrawn.
#[derive(Debug, Default)]
pub(crate) struct Restated {
    pub messages: HashMap<(String, String), bool>,
    pub events: HashMap<String, bool>,
}

impl Restated {
    /// The messages and events the chain states, none of them stated again
    /// yet.
    pub(super) fn of(conn: &Connection, input_pk: i64, chain: i64) -> Result<Self> {
        let mut stated = Self::default();
        for declared in TABLES {
            if matches!(declared.kind, StatementKind::Message | StatementKind::Event) {
                stated.remember(conn, Scope::ReplacedChain(input_pk, chain), declared)?;
            }
        }
        Ok(stated)
    }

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
    /// name their new keys in the ordinary append path; its old messages and
    /// events are kept apart ([`Restated::of`]).
    pub(super) fn affect(
        self,
        tx: &Connection,
        changes: &ChangeSummary,
        touched: &mut ChangedNames,
    ) -> Result<()> {
        let (input_pk, chain) = self.key();
        for declared in TABLES {
            // A replacement compares these once its parse is complete.
            if chain.is_some()
                && matches!(
                    declared.kind,
                    StatementKind::Message
                        | StatementKind::Event
                        | StatementKind::Link
                        | StatementKind::CallOutcome
                )
            {
                continue;
            }
            // Recency can change the choice among every chain of one input.
            // A replacement instead compares only the facts that rank rows.
            // An event or a link is chosen by itself, so a session is not
            // composed whole for a file that states only those about it.
            if matches!(self, Scope::Input(_))
                && !matches!(declared.kind, StatementKind::Event | StatementKind::Link)
            {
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
                        for (alias, recording) in items()? {
                            if let (Some(alias), Some(recording)) = (text(alias), text(recording)) {
                                touch_copy(tx, &recording, &alias, touched)?;
                            }
                        }
                    }
                }
                StatementKind::CallOutcome => self.affect_call_outcomes(tx, touched)?,
                StatementKind::Event => {
                    let shown = "coalesce(t.shown_as, t.event_id), t.without_id_key";
                    for (event, without_id) in declared.read(tx, self, shown)? {
                        touched.events.extend(text(event));
                        if let Value::Integer(key) = without_id {
                            touched.names_without_id.insert(key);
                        }
                    }
                    // An active path ends where its input's latest chain
                    // says, though the events that say so keep their rows.
                    if matches!(self, Scope::Input(_)) {
                        let markers: Vec<String> = tx
                            .prepare_cached(PATH_MARKERS)?
                            .query_map([input_pk], |row| row.get(0))?
                            .collect::<rusqlite::Result<_>>()?;
                        let markers: Vec<_> = markers.iter().map(String::as_bytes).collect();
                        let shown =
                            crate::row_keys::written(tx, crate::row_keys::Keyed::Event, &markers)?;
                        for pk in shown.into_values().flatten() {
                            changes.event(tx, pk)?;
                        }
                    }
                }
                StatementKind::Link => {
                    for (statement, _) in items()? {
                        if let Value::Blob(statement) = statement {
                            // The link stays, and with it the origin it
                            // decides: recency chooses among its statements
                            // and withdraws none.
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
                        if chain.is_none() {
                            touched.sessions.insert(child);
                            touched.sessions.extend(text(parent));
                        }
                    }
                }
                StatementKind::Directory => {
                    for (path, was) in declared.read(tx, self, "t.path, t.was")? {
                        if let Some(path) = text(path) {
                            crate::places::affect(
                                &mut touched.directories,
                                &path,
                                text(was).as_deref() == Some("outside"),
                            );
                        }
                    }
                }
                PartOf | ReadAsStated | Computed => {}
            }
        }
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
            "message",
            "a projection selecting its source by statement key",
        ),
        (
            "message_route",
            "a field donor belonging to a displayed message",
        ),
        (
            "event",
            "a projection selecting its source by statement key",
        ),
        (
            "shared_prefix_message",
            "occurrences withdrawn by their copy declaration",
        ),
        ("document_block", "a shown document's blocks"),
        ("session_tokens", "`input` counts input tokens"),
        (
            "side_file",
            "a file beside an origin's sessions, by the input observed at its path",
        ),
        (
            "stored_chain",
            "how far each archived chain is parsed, beside parse_state",
        ),
        (
            "chain_total",
            "how many chains are alike: its column chains is a count",
        ),
        (
            "catch_up_order",
            "an input's place in the catch-up order, taken from inputs.db",
        ),
        (
            "import_member",
            "a receiving observation, independent of the chain's transcript parse",
        ),
        (
            "import_asset_metadata",
            "metadata of a receiving revision and sidecar role",
        ),
        (
            "import_asset_sidecar",
            "outcome of a receiving revision and sidecar role",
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
