//! The index's table groups. Each group's version, kept in meta
//! `group_versions`, is its rule and how many of its numbered SQL files the
//! index has. Opening compares them. Files the index lacks under the same
//! rule run in place and keep every row. Another rule drops and recreates the
//! group with the groups that depend on it, queueing their recompute in meta
//! `recompute_queue`. Another rule of `base` or `parse` starts an empty
//! generation, which ordinary catch-up fills from accepted originals before
//! publication.
//!
//! The session rows are in the `parse` group: the row of a message or event
//! holds the statement it is shown from, so the rows cannot be made again
//! from other tables, only by parsing the chains again.
use super::{INDEX_ID, declared_rows, schema_rows};
use crate::Result;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

// Rule versions. Raise one when the code named beside it changes what the
// group's rows mean, or when its tables change in a way another numbered file
// cannot reach with the rows kept. `index/rules.json` states them for the
// release tools.
/// The keys every other group refers to: a change starts the index empty.
pub const BASE_VERSION: u32 = 1;
/// `writer/parses.rs`, `content.rs`, `writer/compose.rs`, `writer/session_rows.rs`:
/// the layout of parse rows and content groups, and how session rows are
/// composed, including active paths, duplicates and transcript layout.
/// A change to a single parser moves its origin's version instead.
pub const PARSE_ROWS_VERSION: u32 = 4;
/// `summary.rs`: the summary tables; each independently invalidated session
/// summary keeps its own version there, the ordered summaries one together.
pub const SUMMARY_TABLES_VERSION: u32 = 1;
/// `places.rs`: how statements about directories compose over time.
pub const PLACES_VERSION: u32 = 1;
/// `summary/live.rs`: what live events make of running sessions.
pub const LIVE_VERSION: u32 = 1;
/// `writer/capture.rs`, `stored_chains.rs`: what catch-up takes from
/// inputs.db rows and paths, including which paths an origin reads.
pub const CAPTURE_FACTS_VERSION: u32 = 2;
/// `search/files.rs`, `text_rows`: search membership and the full-text files.
/// Raise for changes to model::text::fold, prose tokenization or output_fts
/// (unicode61 remove_diacritics 2).
pub const SEARCH_VERSION: u32 = 3;

/// One group of index tables.
pub struct Group {
    pub name: &'static str,
    /// The SQL files that make its tables, in order.
    pub steps: &'static [&'static str],
    pub rule: u32,
    pub depends_on: &'static [&'static str],
}

/// Every group, in creation order: a group comes after those it depends on.
pub const GROUPS: &[Group] = &[
    Group {
        name: "base",
        steps: &[include_str!("index/base/0001.sql")],
        rule: BASE_VERSION,
        depends_on: &[],
    },
    Group {
        name: "parse",
        steps: &[
            include_str!("index/parse/0001.sql"),
            include_str!("index/parse/0002-unexpected_field.sql"),
            include_str!("index/parse/0003-session.sql"),
            include_str!("index/parse/0004-text_holds.sql"),
            include_str!("index/parse/0005-quota_reports.sql"),
            include_str!("index/parse/0006-drop_script_index.sql"),
            include_str!("index/parse/0007-tool_counts.sql"),
            include_str!("index/parse/0008-parent_readers.sql"),
            include_str!("index/parse/0009-claude_copies.sql"),
            include_str!("index/parse/0010-session-headers.sql"),
            include_str!("index/parse/0011-path-probes.sql"),
        ],
        rule: PARSE_ROWS_VERSION,
        depends_on: &["base"],
    },
    Group {
        name: "key_blocks",
        steps: &[include_str!("index/key_blocks/0001.sql")],
        rule: 1,
        depends_on: &["parse"],
    },
    Group {
        name: "summary",
        steps: &[
            include_str!("index/summary/0001.sql"),
            include_str!("index/summary/0002-session_url.sql"),
        ],
        rule: SUMMARY_TABLES_VERSION,
        depends_on: &["parse"],
    },
    Group {
        name: "work_indexes",
        steps: &[
            include_str!("index/work_indexes/0001.sql"),
            include_str!("index/work_indexes/0002-call-counts.sql"),
        ],
        rule: 1,
        depends_on: &["summary"],
    },
    Group {
        name: "spawn_cards",
        steps: &[include_str!("index/spawn_cards/0001.sql")],
        rule: 1,
        depends_on: &["parse"],
    },
    Group {
        name: "places",
        steps: &[
            include_str!("index/places/0001.sql"),
            include_str!("index/places/0002-drop_reverse_lookups.sql"),
        ],
        rule: PLACES_VERSION,
        depends_on: &["parse"],
    },
    Group {
        name: "live",
        steps: &[
            include_str!("index/live/0001.sql"),
            include_str!("index/live/0002-head_log.sql"),
            include_str!("index/live/0003-drop_interval_end.sql"),
        ],
        rule: LIVE_VERSION,
        depends_on: &["parse"],
    },
    Group {
        name: "capture_facts",
        steps: &[
            include_str!("index/capture_facts/0001.sql"),
            include_str!("index/capture_facts/0002-side_file_totals.sql"),
            include_str!("index/capture_facts/0003-output_file_named.sql"),
            include_str!("index/capture_facts/0004-admission.sql"),
        ],
        rule: CAPTURE_FACTS_VERSION,
        depends_on: &["parse"],
    },
    Group {
        name: "search",
        steps: &[include_str!("index/search/0001.sql")],
        rule: SEARCH_VERSION,
        depends_on: &["parse"],
    },
];

/// What an index has of one group: the rule its rows were made by, and how
/// many of the group's SQL files made its tables.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct GroupVersion {
    pub rule: u32,
    pub steps: u32,
}

impl Group {
    pub const fn version(&self) -> GroupVersion {
        GroupVersion {
            rule: self.rule,
            steps: self.steps.len() as u32,
        }
    }

    /// Runs the group's SQL files from the `from`-th on.
    pub(crate) fn run(&self, conn: &Connection, from: u32) -> Result<()> {
        for step in &self.steps[from as usize..] {
            conn.execute_batch(step)?;
        }
        Ok(())
    }
}

/// This build's version of every group, by name.
fn versions() -> BTreeMap<&'static str, GroupVersion> {
    GROUPS.iter().map(|g| (g.name, g.version())).collect()
}

/// Every SQL file of `groups`, in creation order.
pub(crate) fn sql(groups: &'static [Group]) -> Vec<&'static str> {
    groups.iter().flat_map(|g| g.steps).copied().collect()
}

const GROUP_VERSIONS: &str = "group_versions";
/// Groups recreated empty whose rows the writer still has to recompute.
pub const RECOMPUTE_QUEUE: &str = "recompute_queue";

/// Whether `group` still has to be recomputed, in `conn`'s snapshot.
pub(crate) fn recompute_queued(conn: &Connection, group: &str) -> Result<bool> {
    use crate::helpers::ConnExt as _;
    conn.scalar(
        "SELECT EXISTS (SELECT 1 FROM main.meta, json_each(main.meta.value) queued
             WHERE main.meta.key = ?1 AND queued.value = ?2)",
        [RECOMPUTE_QUEUE, group],
    )
}

/// Creates every group in an empty index file, its index instance and its
/// full-text files, writes `group_versions`, and attaches the full-text
/// files. Runs in one transaction (its own when `conn` has none open).
pub fn create_index(conn: &Connection) -> Result<()> {
    crate::sql_functions::register_index(conn)?;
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
        group.run(conn, 0)?;
    }
    crate::search::files::create(conn)?;
    crate::archive::index_instance::create(conn)?;
    conn.pragma_update(None, "application_id", INDEX_ID)?;
    crate::meta_set(conn, GROUP_VERSIONS, serde_json::to_string(&versions())?)?;
    crate::meta_set(conn, RECOMPUTE_QUEUE, "[]")?;
    Ok(())
}

/// What opening found for the groups of an existing index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GroupCheck {
    /// Every group is this build's, in place already or after the SQL files
    /// it lacked ran.
    Current,
    /// These groups were recreated. Only groups with rows to refill
    /// are appended to meta `recompute_queue`.
    Recompute(Vec<&'static str>),
    /// The `base` or the `parse` group has another rule, or the file names
    /// no groups: start an empty index.
    StartEmpty,
}

/// A staged index must already have this release's schema and finished
/// group construction. Opening it for the first time must not convert it.
pub(crate) fn prepared(conn: &Connection) -> Result<bool> {
    if super::application_id(conn, "main")? != INDEX_ID || super::user_version(conn, "main")? != 0 {
        return Ok(false);
    }
    let stored: Option<String> = crate::meta_get(conn, GROUP_VERSIONS)?;
    let matches = stored
        .as_deref()
        .map(serde_json::from_str::<BTreeMap<&str, GroupVersion>>)
        .transpose()?
        .is_some_and(|stored| stored == versions());
    Ok(matches && crate::meta_get(conn, RECOMPUTE_QUEUE)?.as_deref() == Some("[]"))
}

/// Brings an existing index's groups to this build's, in one transaction
/// (docs/architecture.md, The index file).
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
    let mut stored: BTreeMap<String, GroupVersion> = serde_json::from_str(&stored)
        .map_err(|e| crate::StoreError::stored_data(format!("meta group_versions: {e}")))?;
    // Older builds ignore extra groups when current. If they instead
    // recreate another group they drop undeclared objects, while leaving
    // the extra version stamp. An absent key cache starts empty again.
    if stored.contains_key("key_blocks") && !conn.table_exists(None, "row_key_block")? {
        stored.remove("key_blocks");
    }
    if GROUPS
        .iter()
        .all(|g| stored.get(g.name) == Some(&g.version()))
    {
        return Ok(GroupCheck::Current);
    }
    // More files than this build has were written by a newer one.
    let reachable = |group: &Group| {
        stored
            .get(group.name)
            .filter(|has| has.rule == group.rule && has.steps as usize <= group.steps.len())
    };
    let mut recompute: BTreeSet<&'static str> = BTreeSet::new();
    for group in GROUPS {
        if reachable(group).is_none() || group.depends_on.iter().any(|d| recompute.contains(d)) {
            recompute.insert(group.name);
        }
    }
    // Every group but `base` depends on `parse`, so
    // recreating it leaves only rows computed again from inputs.db, while
    // dropping its tables frees every page of most of the index, one by one
    // (minutes at a few GB). An empty index file costs nothing and fills
    // the same way.
    if recompute.contains("base") || recompute.contains("parse") {
        return Ok(GroupCheck::StartEmpty);
    }
    if recompute.contains("search") {
        crate::search::files::detach(conn)?;
    }
    let tx = rusqlite::Transaction::new_unchecked(conn, rusqlite::TransactionBehavior::Immediate)?;
    let recompute: Vec<&'static str> = GROUPS
        .iter()
        .map(|g| g.name)
        .filter(|name| recompute.contains(name))
        .collect();
    let mut kept: BTreeMap<&str, u32> = GROUPS
        .iter()
        .filter(|group| !recompute.contains(&group.name))
        .filter_map(|group| Some((group.name, reachable(group)?.steps)))
        .collect();
    // Search 3 replaced the numbered output files only. The catalog,
    // pending work and tool-call postings have exactly the same rules.
    // Replace the files and queue their refill in this transaction as
    // usual, without tokenizing every command before the first read.
    if stored.get("search") == Some(&GroupVersion { rule: 2, steps: 1 })
        && group("search").version() == (GroupVersion { rule: 3, steps: 1 })
    {
        kept.insert("search", 1);
    }
    for name in recompute.iter().rev() {
        if !kept.contains_key(name) {
            drop_group(&tx, group(name))?;
        }
    }
    for group in GROUPS {
        group.run(&tx, kept.get(group.name).copied().unwrap_or(0))?;
    }
    drop_undeclared(&tx)?;
    if !kept.contains_key("search") {
        // The triggers can run as soon as catch-up begins. Their deletes
        // require postings for the calls, even before text refill.
        tx.execute(
            "INSERT INTO tool_call_trigram(tool_call_trigram) VALUES ('rebuild')",
            [],
        )?;
    }
    if recompute.contains(&"search") {
        // The full-text entries are keyed by text rows, and a recreated
        // text table numbers its rows from the start: the entries of the
        // rows before would name other texts. The group starts with an
        // empty set of files; the old set is swept.
        crate::search::files::create(&tx)?;
    }
    for group in GROUPS {
        stored.insert(group.name.to_owned(), group.version());
    }
    crate::meta_set(&tx, GROUP_VERSIONS, serde_json::to_string(&stored)?)?;
    let mut queue: Vec<String> = crate::meta_get(&tx, RECOMPUTE_QUEUE)?
        .map(|text| serde_json::from_str(&text))
        .transpose()
        .map_err(|e| crate::StoreError::stored_data(format!("meta recompute_queue: {e}")))?
        .unwrap_or_default();
    for name in &recompute {
        // SQLite populated the indexes in the schema transaction. Key
        // blocks fill from unmerged rows between ordinary writer batches.
        if !matches!(*name, "work_indexes" | "spawn_cards" | "key_blocks")
            && !queue.iter().any(|q| q == name)
        {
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
    let before = declared_rows(&sql(&GROUPS[..position]))?;
    Ok(declared_rows(&sql(&GROUPS[..=position]))?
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
    let declared = declared_rows(&sql(GROUPS))?;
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
