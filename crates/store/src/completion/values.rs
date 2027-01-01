//! What completion offers from the archive, read on demand by the daemon:
//! the values of completable fields with their counts, sessions by ID
//! prefix or title, saved results, and saved query and setting names.
use crate::{Reader, Result};
use rusqlite::params;

/// A value of a field and how many sessions have it; for `model` and
/// `tool`, how many messages name the model or calls use the tool; for
/// `tag`, how many current tags carry it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValueCount {
    pub value: String,
    pub count: u64,
}

/// A session as completion describes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Session {
    pub id: String,
    pub native_id: String,
    /// The shortest prefix of `id` no other session's ID starts with, never
    /// shorter than the origin and its colon.
    pub prefix: String,
    pub title: String,
    pub origin: String,
    pub repo: Option<String>,
    pub last_activity: Option<i64>,
}

/// A saved result as completion names it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedResultName {
    pub id: String,
    pub name: Option<String>,
    pub unit: Option<String>,
    pub row_count: Option<u64>,
}

/// The session columns each field's values come from.
const SESSION_FIELDS: [&str; 4] = ["origin", "cwd", "branch", "harness"];

impl Reader<'_> {
    /// The values of `field` that start with `prefix`, most common first.
    /// A working directory also counts for each of its parent directories.
    /// A field with no stored values has none.
    pub fn completion_values(&self, field: &str, prefix: &str) -> Result<Vec<ValueCount>> {
        let conn = self.conn()?;
        let upper = prefix_end(prefix);
        let mut counts = std::collections::BTreeMap::<String, u64>::new();
        if let Some(column) = SESSION_FIELDS.iter().find(|column| **column == field) {
            // A directory's parents start with the prefix only when the
            // directory does, so one range of the column holds them all.
            let mut statement = conn.prepare(&format!(
                "SELECT {column}, count(*) FROM session WHERE {column} >= ?1 AND (?2 IS NULL OR {column} < ?2)
                 AND {column} <> '' GROUP BY {column}"
            ))?;
            let mut rows = statement.query(params![prefix, upper])?;
            while let Some(row) = rows.next()? {
                self.check()?;
                let value: String = row.get(0)?;
                let n = row.get::<_, i64>(1)? as u64;
                if *column == "cwd" {
                    for (at, _) in value.match_indices('/').skip(1) {
                        *counts.entry(value[..at].to_owned()).or_default() += n;
                    }
                }
                *counts.entry(value).or_default() += n;
            }
        } else if let Some(population) = match field {
            "repo" => Some("recorded"),
            "project" | "worked_in" => Some("worked"),
            _ => None,
        } {
            let of = if field == "repo" { "repo" } else { "project" };
            let mut statement = conn.prepare(&format!(
                "SELECT value, count(*) FROM ({}) WHERE value >= ?1 AND value < coalesce(?2, X'') GROUP BY value",
                crate::places::attribution::sessions_and(of, population)
            ))?;
            let mut rows = statement.query(params![prefix, upper])?;
            while let Some(row) = rows.next()? {
                self.check()?;
                counts.insert(row.get(0)?, row.get::<_, i64>(1)? as u64);
            }
        } else if field == "tag" {
            let current = crate::annotations::sql::current_annotation("n");
            let mut statement = conn.prepare(&format!(
                "WITH tags AS (
                    SELECT n.id, n.key, CASE
                        WHEN n.key IS NULL THEN json_extract(n.value,'$.value')
                        WHEN json_extract(n.value,'$.value') IS NULL THEN n.key
                        ELSE n.key || ':' || json_extract(n.value,'$.value') END AS tag
                    FROM authored.annotation n WHERE n.kind='tag' AND {current}
                ) SELECT value, count(*) FROM (
                     SELECT tag AS value FROM tags
                     UNION ALL SELECT key FROM tags WHERE key IS NOT NULL AND key<>tag)
                 WHERE value>=?1 AND value<coalesce(?2,X'') GROUP BY value"
            ))?;
            let mut rows = statement.query(params![prefix, upper])?;
            while let Some(row) = rows.next()? {
                self.check()?;
                counts.insert(row.get(0)?, row.get::<_, i64>(1)? as u64);
            }
        } else if field == "mcp_server" {
            let server = crate::query::fields::mcp_server_name("value");
            let mut statement = conn.prepare(&format!(
                "SELECT server, sum(count) FROM (
                    SELECT {server} AS server, count FROM session_field_count WHERE field='tool'
                 ) WHERE server <> '' AND server >= ?1 AND server < coalesce(?2, X'') GROUP BY server"
            ))?;
            let mut rows = statement.query(params![prefix, upper])?;
            while let Some(row) = rows.next()? {
                self.check()?;
                counts.insert(row.get(0)?, row.get::<_, i64>(1)? as u64);
            }
        } else if matches!(field, "model" | "tool") {
            let mut statement = conn.prepare(
                "SELECT value, sum(count) FROM session_field_count WHERE field = ?1
                 AND value >= ?2 AND value < coalesce(?3, X'') GROUP BY value",
            )?;
            let mut rows = statement.query(params![field, prefix, upper])?;
            while let Some(row) = rows.next()? {
                self.check()?;
                counts.insert(row.get(0)?, row.get::<_, i64>(1)? as u64);
            }
        }
        let mut values: Vec<ValueCount> = counts
            .into_iter()
            .filter(|(value, _)| value.starts_with(prefix))
            .map(|(value, count)| ValueCount { value, count })
            .collect();
        values.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.value.cmp(&b.value)));
        Ok(values)
    }

    /// Sessions whose full or native ID starts with `prefix`, most recent
    /// first. When none does, the sessions whose title holds the prefix's
    /// characters in order, ignoring case and accents.
    /// `origins` are the origin names a native ID can follow.
    pub fn completion_sessions(&self, prefix: &str, origins: &[String]) -> Result<Vec<Session>> {
        let conn = self.conn()?;
        let title = crate::session_sql::display_title("s");
        let columns = format!(
            "s.id, s.native_id, coalesce({title}, ''), s.origin, {}, s.last_active_at,
             (SELECT max(p.id) FROM session p WHERE p.id < s.id),
             (SELECT min(n.id) FROM session n WHERE n.id > s.id)",
            crate::places::attribution::session("s", "repo")
        );
        let mut statement = conn.prepare(&format!(
            "SELECT {columns} FROM session s WHERE s.id >= ?1 AND s.id < coalesce(?2, X'')"
        ))?;
        let mut sessions = Vec::new();
        // The native ID follows the origin's colon, so each origin's range
        // of the ID index holds the native IDs with this prefix.
        let scoped = prefix
            .split_once(':')
            .filter(|(origin, _)| origins.iter().any(|name| name == origin));
        let mut ranges = vec![prefix.to_owned()];
        if !prefix.is_empty() && !prefix.contains(':') {
            ranges.extend(origins.iter().map(|origin| format!("{origin}:{prefix}")));
        }
        for start in &ranges {
            let mut rows = statement.query(params![start, prefix_end(start)])?;
            while let Some(row) = rows.next()? {
                self.check()?;
                sessions.push(session(row)?);
            }
        }
        sessions.sort_by(|a, b| a.id.cmp(&b.id));
        sessions.dedup_by(|a, b| a.id == b.id);
        let key = polylogue_model::text::key(scoped.map_or(prefix, |(_, native)| native));
        // A prefix of only combining marks has an empty key, which would
        // match every title.
        if sessions.is_empty() && !key.is_empty() {
            let mut statement = conn.prepare(&format!(
                "SELECT {columns} FROM session s WHERE ?1 IS NULL OR s.origin=?1"
            ))?;
            let mut rows = statement.query([scoped.map(|(origin, _)| origin)])?;
            while let Some(row) = rows.next()? {
                self.check()?;
                let found = session(row)?;
                if in_order(&key, &polylogue_model::text::key(&found.title)) {
                    sessions.push(found);
                }
            }
        }
        sessions.sort_by(|a, b| {
            (
                a.last_activity.is_none(),
                std::cmp::Reverse(a.last_activity),
                &a.id,
            )
                .cmp(&(
                    b.last_activity.is_none(),
                    std::cmp::Reverse(b.last_activity),
                    &b.id,
                ))
        });
        Ok(sessions)
    }

    /// Kept results whose name or ID starts with `prefix`, by name.
    pub fn completion_saved_results(&self, prefix: &str) -> Result<Vec<SavedResultName>> {
        let conn = self.conn()?;
        let mut statement = conn.prepare(
            "SELECT k.id, k.name, k.unit, k.row_count
             FROM authored.saved_result k
             WHERE (k.name >= ?1 AND k.name < coalesce(?2, X'')) OR (k.id >= ?1 AND k.id < coalesce(?2, X''))
             ORDER BY coalesce(k.name, k.id), k.id",
        )?;
        let mut rows = statement.query(params![prefix, prefix_end(prefix)])?;
        let mut kept = Vec::new();
        while let Some(row) = rows.next()? {
            self.check()?;
            kept.push(SavedResultName {
                id: row.get(0)?,
                name: row.get(1)?,
                unit: row.get(2)?,
                row_count: row.get::<_, Option<i64>>(3)?.map(|count| count as u64),
            });
        }
        Ok(kept)
    }

    /// The IDs of the sessions whose ID starts with `prefix`, in order and
    /// at most `limit`: one range of the index on session IDs. The session
    /// whose ID is `prefix` itself, when there is one, comes first.
    pub fn session_ids_starting(
        &self,
        prefix: &str,
        limit: u32,
    ) -> Result<Vec<polylogue_model::SessionId>> {
        let ids: Vec<String> = self
            .conn()?
            .prepare_cached(
                "SELECT id FROM session WHERE id >= ?1 AND id < coalesce(?2, X'')
                 ORDER BY id LIMIT ?3",
            )?
            .query_map(params![prefix, prefix_end(prefix), limit], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        self.check()?;
        ids.iter()
            .map(|id| {
                polylogue_model::SessionId::parse(id)
                    .map_err(|error| crate::StoreError::stored_data(error.to_string()))
            })
            .collect()
    }

    /// The names of current saved queries that start with `prefix`, in order.
    pub fn completion_saved_names(&self, prefix: &str) -> Result<Vec<String>> {
        let current = crate::annotations::sql::current_annotation("n");
        let names = self
            .conn()?
            .prepare(&format!(
                "SELECT DISTINCT n.key FROM authored.annotation n WHERE n.kind='saved_query' AND {current}
                 AND n.key >= ?1 AND n.key < coalesce(?2, X'') ORDER BY n.key"
            ))?
            .query_map(params![prefix, prefix_end(prefix)], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        self.check()?;
        Ok(names)
    }

    /// The setting keys any annotation has set, in order.
    pub fn completion_setting_keys(&self) -> Result<Vec<String>> {
        let keys = self
            .conn()?
            .prepare("SELECT DISTINCT key FROM authored.annotation WHERE kind='setting' AND key IS NOT NULL ORDER BY key")?
            .query_map([], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        self.check()?;
        Ok(keys)
    }
}

/// The shortest start of `id` that neither neighbour in ID order starts
/// with, never shorter than the origin, its colon and `least` characters of
/// the native ID: one character past the longest start it shares with a
/// neighbour. The whole ID when it is no longer than that.
fn unique_prefix<'a>(
    id: &'a str,
    before: Option<&str>,
    after: Option<&str>,
    least: usize,
) -> &'a str {
    let shared = [before, after]
        .into_iter()
        .flatten()
        .map(|neighbor| common_prefix(id, neighbor))
        .max()
        .unwrap_or(0);
    let native = id.find(':').map_or(0, |at| at + 1);
    let least = id[native..]
        .char_indices()
        .nth(least.saturating_sub(1))
        .map_or(id.len(), |(index, _)| native + index);
    let at = shared.max(least);
    let end = id
        .char_indices()
        .find(|(index, _)| *index >= at)
        .map_or(id.len(), |(index, c)| index + c.len_utf8());
    &id[..end]
}

/// How many characters of a native ID a short reference shows at least:
/// the length a bare ID prefix needs to be read as one (docs/references.md).
const SHORT_REFERENCE_CHARACTERS: usize = 8;

impl Reader<'_> {
    /// The short reference of each of these sessions, in their order: its
    /// origin and the shortest start of its native ID that no other
    /// session's ID starts with, at least eight characters of it. Typed
    /// back, it names the session again. Each is two seeks of the index on
    /// session IDs, in one statement for them all; an ID the index does not
    /// hold is given back whole.
    pub fn short_session_references(
        &self,
        sessions: &[polylogue_model::SessionId],
    ) -> Result<Vec<String>> {
        if sessions.is_empty() {
            return Ok(Vec::new());
        }
        let ids: Vec<String> = sessions.iter().map(ToString::to_string).collect();
        let neighbors: std::collections::HashMap<String, (Option<String>, Option<String>)> = self
            .conn()?
            .prepare_cached(
                "SELECT s.id,
                    (SELECT max(p.id) FROM session p WHERE p.id < s.id),
                    (SELECT min(n.id) FROM session n WHERE n.id > s.id)
                 FROM json_each(?1) wanted JOIN session s ON s.id = wanted.value",
            )?
            .query_map([serde_json::to_string(&ids)?], |row| {
                Ok((row.get(0)?, (row.get(1)?, row.get(2)?)))
            })?
            .collect::<rusqlite::Result<_>>()?;
        self.check()?;
        Ok(ids
            .into_iter()
            .map(|id| match neighbors.get(&id) {
                Some((before, after)) => unique_prefix(
                    &id,
                    before.as_deref(),
                    after.as_deref(),
                    SHORT_REFERENCE_CHARACTERS,
                )
                .to_owned(),
                None => id,
            })
            .collect())
    }
}

fn session(row: &rusqlite::Row<'_>) -> rusqlite::Result<Session> {
    let id: String = row.get(0)?;
    let before: Option<String> = row.get(6)?;
    let after: Option<String> = row.get(7)?;
    // Completion offers the least a person can type; a reply's short
    // reference shows more of the ID ([`Reader::short_session_references`]).
    let prefix = unique_prefix(&id, before.as_deref(), after.as_deref(), 1).to_owned();
    Ok(Session {
        prefix,
        id,
        native_id: row.get(1)?,
        title: row.get(2)?,
        origin: row.get(3)?,
        repo: row.get(4)?,
        last_activity: row.get(5)?,
    })
}

fn common_prefix(a: &str, b: &str) -> usize {
    a.chars()
        .zip(b.chars())
        .take_while(|(a, b)| a == b)
        .map(|(c, _)| c.len_utf8())
        .sum()
}

/// The smallest string above every string that starts with `prefix`; `None`
/// means no upper bound (the empty prefix, or a prefix of only the greatest
/// character). Statements compare with `coalesce(end, X'')`:
/// every text sorts below a blob, and a bound that is never null keeps the
/// range on the index, where `end IS NULL OR column < end` reads on to the
/// index's end.
fn prefix_end(prefix: &str) -> Option<String> {
    let mut value = prefix.to_owned();
    while let Some(c) = value.pop() {
        let mut next = u32::from(c) + 1;
        if (0xd800..=0xdfff).contains(&next) {
            next = 0xe000;
        }
        if let Some(c) = char::from_u32(next) {
            value.push(c);
            return Some(value);
        }
    }
    None
}

fn in_order(needle: &str, haystack: &str) -> bool {
    let mut rest = haystack.chars();
    needle.chars().all(|c| rest.any(|h| h == c))
}

#[cfg(test)]
mod tests;
