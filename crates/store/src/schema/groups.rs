//! The index's table groups. Each group's identity is its normalized SQL and
//! its rule version, kept in meta `group_versions`. Opening compares them
//! and drops and recreates a group whose identity differs, with the groups
//! that depend on it, queueing their recompute in meta `recompute_queue`.
//! A changed `base` or `parse` group starts an empty index unless its exact
//! previous layout has a scoped migration.
//!
//! The session rows are in the `parse` group: the row of a message or event
//! holds the statement it is shown from, so the rows cannot be made again
//! from other tables, only by parsing the chains again.
use super::{FORMAT_ID, declared_rows, schema_rows, statement};
use crate::Result;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

// Rule versions. Raise one when the code named beside it changes what the
// group's rows mean, or when the group's SQL changes:
// `schema::tests::evolution::every_recorded_schema_snapshot_opens_with_this_build`
// refuses an SQL change under the same rule.
/// `schema.rs`: a change starts the index empty.
pub const BASE_VERSION: u32 = 1;
/// `writer/parses.rs`, `content.rs`, `writer/compose.rs`, `writer/session_rows.rs`:
/// the layout of parse rows and content groups, and how session rows are
/// composed from them. A parser change for one origin moves that origin's
/// parser version instead.
pub const PARSE_ROWS_VERSION: u32 = 9;
/// `summary.rs`: the summary tables; each session summary keeps its own version there.
pub const SUMMARY_TABLES_VERSION: u32 = 1;
/// `summary/active_path.rs`: what a session's active path read outside its rows.
pub const ACTIVE_PATH_VERSION: u32 = 1;
/// `summary/live.rs`: what live events make of running sessions.
pub const LIVE_VERSION: u32 = 1;
/// `writer/capture.rs`: what catch-up takes from inputs.db rows and paths.
pub const CAPTURE_FACTS_VERSION: u32 = 2;
/// `search/files.rs`, `text_rows`: search membership and the full-text files.
pub const SEARCH_VERSION: u32 = 1;

/// One group of index tables.
pub struct Group {
    pub name: &'static str,
    pub sql: &'static str,
    pub rule: u32,
    pub depends_on: &'static [&'static str],
}

/// Every group, in creation order: a group comes after those it depends on.
pub const GROUPS: &[Group] = &[
    Group {
        name: "base",
        sql: include_str!("index/base.sql"),
        rule: BASE_VERSION,
        depends_on: &[],
    },
    Group {
        name: "parse",
        sql: concat!(
            include_str!("index/parse.sql"),
            "\n",
            include_str!("index/parse_text_holds.sql"),
            "\n",
            include_str!("index/field_shape.sql"),
            "\n",
            include_str!("index/session.sql")
        ),
        rule: PARSE_ROWS_VERSION,
        depends_on: &["base"],
    },
    Group {
        name: "summary",
        sql: include_str!("index/summary.sql"),
        rule: SUMMARY_TABLES_VERSION,
        depends_on: &["parse"],
    },
    Group {
        name: "active_path",
        sql: include_str!("index/active_path.sql"),
        rule: ACTIVE_PATH_VERSION,
        depends_on: &["parse"],
    },
    Group {
        name: "live",
        sql: include_str!("index/live.sql"),
        rule: LIVE_VERSION,
        depends_on: &["parse"],
    },
    Group {
        name: "capture_facts",
        sql: include_str!("index/capture_facts.sql"),
        rule: CAPTURE_FACTS_VERSION,
        depends_on: &["base"],
    },
    Group {
        name: "search",
        sql: include_str!("index/search.sql"),
        rule: SEARCH_VERSION,
        depends_on: &["parse"],
    },
];

/// A group's identity: 32 hex digits of BLAKE3 over its normalized SQL, and
/// its rule version.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct GroupIdentity {
    pub sql: String,
    pub rule: u32,
}

pub fn identity(group: &Group) -> GroupIdentity {
    GroupIdentity {
        sql: blake3::hash(statement(group.sql).as_bytes()).to_hex()[..32].to_owned(),
        rule: group.rule,
    }
}

const GROUP_VERSIONS: &str = "group_versions";
/// Groups recreated empty whose rows the writer still has to recompute.
pub const RECOMPUTE_QUEUE: &str = "recompute_queue";

/// Creates every group in an empty index file, its index instance and its
/// full-text files, writes `group_versions`, and attaches the full-text
/// files. Runs in one transaction (its own when `conn` has none open).
pub fn create_index(conn: &Connection) -> Result<()> {
    // Content groups are read through this function.
    crate::content::register_group_body(conn)?;
    if conn.is_autocommit() {
        let tx =
            rusqlite::Transaction::new_unchecked(conn, rusqlite::TransactionBehavior::Immediate)?;
        create_groups(&tx)?;
        tx.commit()?;
    } else {
        create_groups(conn)?;
    }
    crate::search::files::attach(conn)
}

/// [`create_index`] without the attach, inside the caller's transaction.
pub(crate) fn create_groups(conn: &Connection) -> Result<()> {
    for group in GROUPS {
        conn.execute_batch(group.sql)?;
    }
    crate::search::files::create(conn)?;
    crate::archive::index_instance::create(conn)?;
    conn.pragma_update(None, "application_id", FORMAT_ID)?;
    let versions: BTreeMap<&str, GroupIdentity> =
        GROUPS.iter().map(|g| (g.name, identity(g))).collect();
    crate::meta_set(conn, GROUP_VERSIONS, serde_json::to_string(&versions)?)?;
    crate::meta_set(conn, RECOMPUTE_QUEUE, "[]")?;
    Ok(())
}

/// What opening found for the groups of an existing index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GroupCheck {
    /// Every group current.
    Current,
    /// These groups were dropped, recreated empty and their identities
    /// written; their names are appended to meta `recompute_queue`.
    Recompute(Vec<&'static str>),
    /// The `base` or the `parse` group differs, or the file names no
    /// groups: start an empty index.
    StartEmpty,
}

/// A staged index must already have this release's schema and finished
/// group construction. Opening it for the first time must not convert it.
pub(crate) fn prepared(conn: &Connection) -> Result<bool> {
    if super::format_id(conn, "main")? != FORMAT_ID || super::user_version(conn, "main")? != 0 {
        return Ok(false);
    }
    let stored: Option<String> = crate::meta_get(conn, GROUP_VERSIONS)?;
    let expected: BTreeMap<&str, GroupIdentity> = GROUPS
        .iter()
        .map(|group| (group.name, identity(group)))
        .collect();
    let matches = stored
        .as_deref()
        .map(serde_json::from_str::<BTreeMap<&str, GroupIdentity>>)
        .transpose()?
        .is_some_and(|stored| stored == expected);
    Ok(matches && crate::meta_get(conn, RECOMPUTE_QUEUE)?.as_deref() == Some("[]"))
}

/// Brings an existing index's groups to this build's, in one transaction
/// (layout/OPEN.md step 7). Never changes the base group.
///
/// A recreated group's tables are dropped with foreign keys as the
/// connection has them: no table outside `parse` is named by a foreign key,
/// so `DROP TABLE` deletes no row one by one first (it does for a table that
/// others refer to, checking each row against them, a time quadratic in the
/// index's size), and `parse` is never recreated in place.
pub fn check_groups(conn: &Connection) -> Result<GroupCheck> {
    let Some(stored) = crate::meta_get(conn, GROUP_VERSIONS)? else {
        return Ok(GroupCheck::StartEmpty);
    };
    let mut stored: BTreeMap<String, GroupIdentity> = serde_json::from_str(&stored)
        .map_err(|e| crate::StoreError::stored_data(format!("meta group_versions: {e}")))?;
    let base = &GROUPS[0];
    if stored.get(base.name) != Some(&identity(base)) {
        return Ok(GroupCheck::StartEmpty);
    }
    let parse = group("parse");
    if parse.rule == 9 && stored.get(parse.name) == Some(&before_chatgpt_statements()) {
        let tx =
            rusqlite::Transaction::new_unchecked(conn, rusqlite::TransactionBehavior::Immediate)?;
        expand_message_statement_key(&tx, parse)?;
        stored.insert(parse.name.to_owned(), identity(parse));
        crate::meta_set(&tx, GROUP_VERSIONS, serde_json::to_string(&stored)?)?;
        tx.commit()?;
    }
    if GROUPS
        .iter()
        .all(|g| stored.get(g.name) == Some(&identity(g)))
    {
        return Ok(GroupCheck::Current);
    }
    let mut recompute: BTreeSet<&'static str> = BTreeSet::new();
    for group in &GROUPS[1..] {
        let differs = stored.get(group.name) != Some(&identity(group));
        if differs || group.depends_on.iter().any(|d| recompute.contains(d)) {
            recompute.insert(group.name);
        }
    }
    // Every group but `base` and `capture_facts` depends on `parse`, so
    // recreating it leaves only rows computed again from inputs.db, while
    // dropping its tables frees every page of most of the index, one by one
    // (minutes at a few GB). An empty index file costs nothing and fills
    // the same way.
    if recompute.contains("parse") {
        return Ok(GroupCheck::StartEmpty);
    }
    let tx = rusqlite::Transaction::new_unchecked(conn, rusqlite::TransactionBehavior::Immediate)?;
    let recompute: Vec<&'static str> = GROUPS
        .iter()
        .map(|g| g.name)
        .filter(|name| recompute.contains(name))
        .collect();
    for name in recompute.iter().rev() {
        drop_group(&tx, group(name))?;
    }
    for name in &recompute {
        tx.execute_batch(group(name).sql)?;
    }
    drop_undeclared(&tx)?;
    if recompute.contains(&"search") {
        // The full-text entries are keyed by text rows, and a recreated
        // text table numbers its rows from the start: the entries of the
        // rows before would name other texts. The group starts with an
        // empty set of files; the old set is swept.
        crate::search::files::create(&tx)?;
    }
    for group in GROUPS {
        stored.insert(group.name.to_owned(), identity(group));
    }
    crate::meta_set(&tx, GROUP_VERSIONS, serde_json::to_string(&stored)?)?;
    let mut queue: Vec<String> = crate::meta_get(&tx, RECOMPUTE_QUEUE)?
        .map(|text| serde_json::from_str(&text))
        .transpose()
        .map_err(|e| crate::StoreError::stored_data(format!("meta recompute_queue: {e}")))?
        .unwrap_or_default();
    for name in &recompute {
        if !queue.iter().any(|q| q == name) {
            queue.push((*name).to_owned());
        }
    }
    crate::meta_set(&tx, RECOMPUTE_QUEUE, serde_json::to_string(&queue)?)?;
    tx.commit()?;
    Ok(if recompute.is_empty() {
        GroupCheck::Current
    } else {
        GroupCheck::Recompute(recompute)
    })
}

/// The installed predecessor's exact parse group. This transition preserves
/// statements and their row keys and changes composition only for ChatGPT.
pub(super) fn before_chatgpt_statements() -> GroupIdentity {
    identity(&Group {
        name: "parse",
        sql: include_str!("snapshots/25/index/parse.sql"),
        rule: 8,
        depends_on: &["base"],
    })
}

fn expand_message_statement_key(conn: &Connection, parse: &Group) -> Result<()> {
    let objects = group_objects(parse)?;
    conn.execute_batch(
        "DROP VIEW current_message_parse;
         DROP VIEW message_parse;
         ALTER TABLE message_other_parse RENAME TO old_message_other_parse;
         ALTER TABLE parse_state ADD COLUMN force_reparse INTEGER NOT NULL DEFAULT 0
           CHECK (force_reparse IN (0, 1));",
    )?;
    let sql = |name: &str| {
        objects
            .iter()
            .find(|object| object.1 == name)
            .map(|object| object.2.as_str())
            .ok_or_else(|| crate::StoreError::internal(format!("missing schema object {name}")))
    };
    conn.execute_batch(sql("message_other_parse")?)?;
    // Text holds already account for every row being transferred. Install
    // the triggers after copying the statements and dropping the old table.
    conn.execute_batch(
        "INSERT INTO message_other_parse SELECT * FROM old_message_other_parse;
         DROP TABLE old_message_other_parse;",
    )?;
    for (kind, name, sql) in &objects {
        if matches!(kind.as_str(), "index" | "trigger") && name.starts_with("message_other_parse_")
        {
            conn.execute_batch(sql)?;
        }
    }
    conn.execute_batch(sql("message_parse")?)?;
    conn.execute_batch(sql("current_message_parse")?)?;
    // The export has its own parser version. In multiplexed inputs such
    // as browser captures and bundles, request a reread only where the
    // recorded sessions include ChatGPT. Also carry forward pending
    // requests written with the predecessor's empty version marker.
    conn.execute_batch(
        "UPDATE parse_state SET force_reparse=1 WHERE parser_version='';
         UPDATE parse_state SET force_reparse=1
         WHERE (input_pk,chain) IN (
           SELECT input_pk,chain FROM session_parse
           WHERE session_id >= 'chatgpt:' AND session_id < 'chatgpt;')
         AND input_pk IN (SELECT pk FROM input_key WHERE origin IS NOT 'chatgpt');",
    )?;
    Ok(())
}

fn group(name: &str) -> &'static Group {
    GROUPS
        .iter()
        .find(|g| g.name == name)
        .expect("a declared group name")
}

/// The objects `group` creates, as `(type, name, normalized sql)`: those a
/// database holding every group before it gains from its SQL.
fn group_objects(group: &Group) -> Result<Vec<(String, String, String)>> {
    let position = GROUPS
        .iter()
        .position(|g| g.name == group.name)
        .expect("a declared group");
    let before: Vec<&str> = GROUPS[..position].iter().map(|g| g.sql).collect();
    let mut with: Vec<&str> = before.clone();
    with.push(group.sql);
    let before = declared_rows(&before)?;
    Ok(declared_rows(&with)?
        .into_iter()
        .filter(|row| !before.contains(row))
        .collect())
}

/// Drops the objects stored under the names the group declares (triggers
/// and views go with or before their tables), whatever kind each was stored
/// as: a name can be a table in one release and a view in the next. Objects
/// of an earlier version under other names are dropped by [`drop_undeclared`].
fn drop_group(conn: &Connection, group: &Group) -> Result<()> {
    let objects = group_objects(group)?;
    let names: BTreeSet<&str> = objects.iter().map(|object| object.1.as_str()).collect();
    let stored = schema_rows(conn, "main")?;
    for kind in ["trigger", "view", "index", "table"] {
        for (_, name, _) in stored
            .iter()
            .filter(|object| object.0 == kind && names.contains(object.1.as_str()))
        {
            conn.execute_batch(&format!("DROP {kind} IF EXISTS \"{name}\""))?;
        }
    }
    Ok(())
}

/// Drops every object of the index no group declares: what a recreated
/// group's earlier version left under names it no longer has. FTS5 shadow
/// tables go with their virtual table.
fn drop_undeclared(conn: &Connection) -> Result<()> {
    let all: Vec<&str> = GROUPS.iter().map(|g| g.sql).collect();
    let declared = declared_rows(&all)?;
    let virtual_tables: Vec<String> = declared
        .iter()
        .filter(|row| row.2.starts_with("CREATE VIRTUAL TABLE"))
        .map(|row| format!("{}_", row.1))
        .collect();
    for (kind, name, _) in schema_rows(conn, "main")? {
        let known = declared.iter().any(|row| row.0 == kind && row.1 == name)
            || virtual_tables
                .iter()
                .any(|prefix| name.starts_with(prefix.as_str()));
        if !known {
            conn.execute_batch(&format!("DROP {kind} IF EXISTS \"{name}\""))?;
        }
    }
    Ok(())
}
