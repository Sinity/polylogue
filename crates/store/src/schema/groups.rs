//! The index's table groups. Each group's identity is its normalized SQL and
//! its rule version, kept in meta `group_versions`. Opening compares them
//! and drops and recreates a group whose identity differs, with the groups
//! that depend on it, queueing their recompute in meta `recompute_queue`.
//! A stored index is never converted in place: what a group holds is
//! computed again from the archive.
//!
//! The session rows are in the `parse` group: the row of a message or event
//! holds the statement it is shown from, so the rows cannot be made again
//! from other tables, only by parsing the chains again.
use super::{FORMAT_ID, declared_rows, schema_rows, statement};
use crate::ConnExt as _;
use crate::Result;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

// Rule versions. Raise one when the code named beside it changes what the
// group's rows mean; a change of SQL alone is detected without it.
/// `schema.rs`: a change starts the index empty.
pub const BASE_VERSION: u32 = 1;
/// `writer/parses.rs`, `content.rs`, `writer/compose.rs`, `writer/session_rows.rs`:
/// the layout of parse rows and content groups, and how session rows are
/// composed from them. A parser change for one origin moves that origin's
/// parser version instead.
pub const PARSE_ROWS_VERSION: u32 = 3;
/// `summary.rs`: the summary tables; each session summary keeps its own version there.
pub const SUMMARY_TABLES_VERSION: u32 = 1;
/// `summary/active_path.rs`: what a session's active path read outside its rows.
pub const ACTIVE_PATH_VERSION: u32 = 1;
/// `summary/live.rs`: what live events make of running sessions.
pub const LIVE_VERSION: u32 = 1;
/// `writer/capture.rs`: what catch-up takes from inputs.db rows and paths.
pub const CAPTURE_FACTS_VERSION: u32 = 1;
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

/// Meta keys outside the groups that say how far a group's rows have taken
/// in inputs.db: recreating the group starts its key over, so the rows are
/// filled again from the first commit. The import members, their asset
/// metadata and sidecars (`parse`) come from the import observations after
/// this position; `repository` refills as its chains are parsed again.
const GROUP_CURSORS: &[(&str, &str)] = &[("parse", crate::assets::IMPORT_SCAN)];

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
    /// The base group differs, or the file names no groups: start empty.
    BaseChanged,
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
/// The groups recreated go whole, so their tables are dropped with foreign
/// keys off: with them on, `DROP TABLE` first deletes every row one by one
/// and checks each against the tables that reference it, a time quadratic
/// in the index's size once those tables' indexes are dropped. What foreign
/// keys would have caught is checked once instead: no table left in place
/// refers to a recreated one with a row.
pub fn check_groups(conn: &Connection) -> Result<GroupCheck> {
    let foreign_keys: bool = conn.pragma_query_value(None, "foreign_keys", |r| r.get(0))?;
    if foreign_keys {
        conn.pragma_update(None, "foreign_keys", false)?;
    }
    let checked = recreate_changed_groups(conn);
    if foreign_keys {
        conn.pragma_update(None, "foreign_keys", true)?;
    }
    checked
}

fn recreate_changed_groups(conn: &Connection) -> Result<GroupCheck> {
    let Some(stored) = crate::meta_get(conn, GROUP_VERSIONS)? else {
        return Ok(GroupCheck::BaseChanged);
    };
    let mut stored: BTreeMap<String, GroupIdentity> = serde_json::from_str(&stored)
        .map_err(|e| crate::StoreError::stored_data(format!("meta group_versions: {e}")))?;
    let base = &GROUPS[0];
    if stored.get(base.name) != Some(&identity(base)) {
        return Ok(GroupCheck::BaseChanged);
    }
    if GROUPS
        .iter()
        .all(|g| stored.get(g.name) == Some(&identity(g)))
    {
        return Ok(GroupCheck::Current);
    }
    let tx = rusqlite::Transaction::new_unchecked(conn, rusqlite::TransactionBehavior::Immediate)?;
    let mut recompute: BTreeSet<&'static str> = BTreeSet::new();
    for group in &GROUPS[1..] {
        let differs = stored.get(group.name) != Some(&identity(group));
        if differs || group.depends_on.iter().any(|d| recompute.contains(d)) {
            recompute.insert(group.name);
        }
    }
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
        for (_, key) in GROUP_CURSORS.iter().filter(|(owner, _)| owner == name) {
            tx.execute("DELETE FROM meta WHERE key = ?1", [key])?;
        }
    }
    drop_undeclared(&tx)?;
    no_reference_into(&tx, &recompute)?;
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

/// Fails when a table outside the groups `recreated` refers to a table of
/// theirs with a row: parents and children are recreated together, so only
/// a group outside the dependency closure could, and its rows would name
/// rows that are gone.
fn no_reference_into(conn: &Connection, recreated: &[&'static str]) -> Result<()> {
    let mut inside = BTreeSet::new();
    for name in recreated {
        for (kind, table, _) in group_objects(group(name))? {
            if kind == "table" {
                inside.insert(table);
            }
        }
    }
    for (kind, table, _) in schema_rows(conn, "main")? {
        if kind != "table" || inside.contains(&table) {
            continue;
        }
        let refers: bool = conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM pragma_foreign_key_list(?1)
                 WHERE \"table\" IN (SELECT value FROM json_each(?2)))",
            rusqlite::params![table, serde_json::to_string(&inside)?],
            |r| r.get(0),
        )?;
        if refers
            && conn.exists(
                "SELECT EXISTS(SELECT 1 FROM pragma_foreign_key_check(?1))",
                [&table],
            )?
        {
            return Err(crate::StoreError::stored_data(format!(
                "table {table} refers to rows of a recreated index group"
            )));
        }
    }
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
