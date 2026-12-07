//! What a chain can state, by the table that holds its statements, and what
//! is composed again when the statements of an input or of a chain change.
//!
//! Every table that holds rows of a chain (an input and a chain number) is
//! declared here once ([`TABLES`]), with what its rows are. The callers
//! that act on "everything this input states" or "everything this chain
//! stated" go through [`mark`], which matches every kind of statement, so
//! a new kind cannot be left out of one of them. A test reads the schema
//! and fails for a table of chain rows that is not declared.

use super::parses::{ChangedNames, touch_copy};
use crate::Result;
use crate::change_summary::ChangeSummary;
use rusqlite::{Connection, params};

/// What the rows of one table of chain rows are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum States {
    /// A session's own facts.
    SessionFacts,
    /// A session's record of a copy as its alias.
    SessionAlias,
    /// A message, on the row it is shown from or beside it. Both tables are
    /// read through the view named.
    Message { through: &'static str },
    /// An event, on its row or beside it, through the view named.
    Event { through: &'static str },
    /// A relation between two sessions.
    Link,
    /// A document.
    Document,
    /// The outcome of a call that ran in the background.
    CallOutcome,
    /// That one session begins with a copy of another's messages.
    CopiedPrefix,
    /// Part of another statement, read where that statement is read.
    PartOf(&'static str),
    /// Stated by a chain and read as stated: no shown row is composed from
    /// it.
    ReadAsStated(&'static str),
    /// Not a statement: a row computed from statements, or the writer's
    /// own record of the chain.
    Computed(&'static str),
}

/// How a session composed whole composes what one kind of statement
/// states under its names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum InAWholeSession {
    /// The session's row is settled from its facts and its summaries
    /// start again.
    Facts,
    /// Every message stated under its names, and every message row it
    /// shows, is composed.
    Messages,
    /// Every event stated under its names, and every event row it shows.
    Events,
    /// Every relation that names it.
    Links,
    /// Composed with the message that makes the call: a composed
    /// message's calls are paired again.
    WithItsMessages,
    /// Not stated of a session, or read as stated.
    Nothing,
}

impl States {
    /// What a session composed whole does with statements of this kind.
    /// Which session a copy's name names changes what every kind of
    /// statement made under that name shows, so each kind says here how
    /// it follows.
    pub(crate) fn in_a_whole_session(self) -> InAWholeSession {
        match self {
            Self::SessionFacts | Self::SessionAlias => InAWholeSession::Facts,
            Self::Message { .. } => InAWholeSession::Messages,
            Self::Event { .. } => InAWholeSession::Events,
            // A copied prefix is read through the relation it belongs to.
            Self::Link | Self::CopiedPrefix => InAWholeSession::Links,
            Self::CallOutcome => InAWholeSession::WithItsMessages,
            Self::Document | Self::PartOf(_) | Self::ReadAsStated(_) | Self::Computed(_) => {
                InAWholeSession::Nothing
            }
        }
    }
}

/// One table whose rows belong to chains.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ChainTable {
    pub table: &'static str,
    /// The column that holds the chain.
    pub chain: &'static str,
    pub states: States,
    /// Its rows of a chain are removed when the chain's replacement
    /// starts, and written again by the new parse. Messages and events
    /// stay: the new parse's statements are compared with them.
    pub replaced_whole: bool,
}

const fn table(table: &'static str, states: States, replaced_whole: bool) -> ChainTable {
    ChainTable {
        table,
        chain: "chain",
        states,
        replaced_whole,
    }
}

const fn row(table: &'static str, states: States) -> ChainTable {
    ChainTable {
        table,
        chain: "source_chain",
        states,
        replaced_whole: false,
    }
}

const MESSAGE: States = States::Message {
    through: "message_parse",
};
const EVENT: States = States::Event {
    through: "event_parse",
};

/// Every table of chain rows.
pub(crate) const TABLES: &[ChainTable] = &[
    table("session_parse", States::SessionFacts, true),
    table("session_alias", States::SessionAlias, true),
    row("message", MESSAGE),
    table("message_other_parse", MESSAGE, false),
    row("event", EVENT),
    table("event_other_parse", EVENT, false),
    table("link_parse", States::Link, true),
    table("document_parse", States::Document, true),
    table("background_outcome", States::CallOutcome, true),
    table("shared_prefix", States::CopiedPrefix, true),
    table(
        "shared_prefix_message",
        States::PartOf("the copied prefix whose members it lists"),
        true,
    ),
    table(
        "message_hook_field",
        States::PartOf("the message that states the field"),
        false,
    ),
    table(
        "message_alias",
        States::ReadAsStated("names its own chain's later records resolve"),
        true,
    ),
    table(
        "complete_export",
        States::ReadAsStated("the newest message time a complete export holds"),
        true,
    ),
    table(
        "repository",
        States::ReadAsStated("repository directories, which the repository summary reads"),
        true,
    ),
    table(
        "parse_unused",
        States::ReadAsStated("counts of what a parse did not use"),
        true,
    ),
    table(
        "text_fragment_source",
        States::ReadAsStated("where a text fragment was read; kept by the fragment writer"),
        false,
    ),
    table(
        "field_shape_parse",
        States::ReadAsStated("the wire shapes a chain's records had"),
        false,
    ),
    table(
        "field_shape_occurrence",
        States::ReadAsStated("one parsed part's wire shapes"),
        false,
    ),
    table(
        "markup_annotation",
        States::ReadAsStated("markup annotations; no parser states them yet"),
        false,
    ),
    table(
        "markup_annotation_link",
        States::PartOf("the markup annotation that makes the reference"),
        false,
    ),
    table(
        "chain_session_end",
        States::Computed("where a chain's messages of a session end"),
        true,
    ),
    table(
        "message_route",
        States::Computed("which statement a shown message takes a field group from"),
        false,
    ),
    row(
        "session_link",
        States::Computed("the relation composed from link statements"),
    ),
    row(
        "document",
        States::Computed("the document composed from its statements"),
    ),
    table(
        "parse_state",
        States::Computed("how far the chain is parsed"),
        false,
    ),
];

/// The statements whose change is being followed.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Scope {
    /// Everything an input's chains state is composed again: which of its
    /// chains is the most recent has changed.
    Input(i64),
    /// A chain's parse is being replaced. What it stated in the tables
    /// replaced whole is composed again; its messages and events are
    /// compared with the new parse's as they arrive, and those not stated
    /// again are withdrawn when the transaction's rows are finished.
    ReplacedChain(i64, i64),
}

/// Names for composition everything the statements in `scope` state.
pub(crate) fn mark(
    tx: &Connection,
    changes: &ChangeSummary,
    scope: Scope,
    touched: &mut ChangedNames,
) -> Result<()> {
    let mut read = std::collections::BTreeSet::new();
    for declared in TABLES {
        let (from, chain_column) = match declared.states {
            States::Message { through } | States::Event { through } => (through, "chain"),
            _ => (declared.table, declared.chain),
        };
        // A view over two tables is read once.
        if !read.insert(from) {
            continue;
        }
        let (found_by, input_pk, chain) = match scope {
            Scope::Input(input_pk) => ("input_pk=?1 AND ?2 IS NULL".to_owned(), input_pk, None),
            Scope::ReplacedChain(input_pk, chain) => (
                format!("input_pk=?1 AND {chain_column}=?2"),
                input_pk,
                Some(chain),
            ),
        };
        let rows = |columns: &str| -> Result<Vec<(Option<String>, Option<String>)>> {
            Ok(tx
                .prepare_cached(&format!(
                    "SELECT DISTINCT {columns} FROM {from} WHERE {found_by}"
                ))?
                .query_map(params![input_pk, chain], |row| {
                    Ok((row.get(0)?, row.get(1)?))
                })?
                .collect::<rusqlite::Result<_>>()?)
        };
        let whole = matches!(scope, Scope::Input(_));
        match declared.states {
            States::SessionFacts => {
                for (session, _) in rows("session_id, NULL")? {
                    let session = session.expect("a session statement names its session");
                    touched.facts_stated.insert(session.clone());
                    if whole {
                        touched.whole.insert(session);
                    } else {
                        touched.sessions.insert(session);
                    }
                }
            }
            States::SessionAlias => {
                for (alias, _) in rows("alias, NULL")? {
                    touch_copy(
                        tx,
                        &alias.expect("an alias statement names the copy"),
                        touched,
                    )?;
                }
            }
            States::Message { .. } => {
                if whole {
                    for (session, _) in rows("session_id, NULL")? {
                        touched
                            .whole
                            .insert(session.expect("a message statement names its session"));
                    }
                }
            }
            States::Event { .. } => {
                if whole {
                    for (session, event) in rows("session_id, event_id")? {
                        match session {
                            Some(session) => {
                                touched.whole.insert(session);
                            }
                            // An event about its input belongs to no session.
                            None => {
                                touched
                                    .events
                                    .entry(event.expect("an event statement has an ID"))
                                    .or_default();
                            }
                        }
                    }
                }
            }
            States::Link => {
                for statement in tx
                    .prepare_cached(&format!(
                        "SELECT statement FROM link_parse WHERE {found_by}"
                    ))?
                    .query_map(params![input_pk, chain], |row| row.get::<_, Vec<u8>>(0))?
                {
                    touched.links.insert(statement?);
                }
                if whole {
                    for (parent, child) in rows("parent_id, child_id")? {
                        touched.whole.extend(parent);
                        touched.whole.extend(child);
                    }
                }
            }
            States::Document => {
                for (document, _) in rows("document_id, NULL")? {
                    touched
                        .documents
                        .insert(document.expect("a document statement names its document"));
                }
            }
            States::CallOutcome => {
                for (session, call) in rows("session_id, call_id")? {
                    touched.calls.insert((
                        session.expect("an outcome names its session"),
                        call.expect("an outcome names its call"),
                    ));
                }
            }
            States::CopiedPrefix => {
                // A copied prefix names both sessions; either may read
                // differently.
                for (parent, child) in rows("parent_id, child_id")? {
                    let (parent, child) = (
                        parent.expect("a copied prefix names its parent"),
                        child.expect("a copied prefix names its child"),
                    );
                    changes.link_child(tx, &child)?;
                    if whole {
                        touched.whole.insert(parent);
                        touched.whole.insert(child);
                    } else {
                        touched.sessions.insert(parent);
                        touched.sessions.insert(child);
                    }
                }
            }
            States::PartOf(_) | States::ReadAsStated(_) | States::Computed(_) => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// Every table of the index that has an input and a chain column is
    /// declared, with the column that holds its chain; a table added
    /// without saying what its rows state fails here.
    #[test]
    fn every_table_of_chain_rows_is_declared() {
        let conn = Connection::open_in_memory().unwrap();
        crate::schema::create_index(&conn).unwrap();
        let tables: Vec<String> = conn
            .prepare("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<rusqlite::Result<_>>()
            .unwrap();
        let mut stored = BTreeMap::new();
        for name in tables {
            let columns: Vec<String> = conn
                .prepare("SELECT name FROM pragma_table_info(?1)")
                .unwrap()
                .query_map([&name], |row| row.get(0))
                .unwrap()
                .collect::<rusqlite::Result<_>>()
                .unwrap();
            let chain = ["chain", "source_chain"]
                .into_iter()
                .find(|column| columns.iter().any(|c| c == column));
            if let Some(chain) = chain
                && columns.iter().any(|c| c == "input_pk")
            {
                // A copied message names two chains; its own is `chain`.
                stored.insert(name, chain);
            }
        }
        let declared: BTreeMap<String, &str> = TABLES
            .iter()
            .map(|declared| (declared.table.to_owned(), declared.chain))
            .collect();
        assert_eq!(stored, declared);
        assert_eq!(declared.len(), TABLES.len(), "a table is declared twice");
    }
}
