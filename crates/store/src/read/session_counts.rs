//! Counts of transcript sessions, shared by status and its background read.
//! The base counts follow shown membership and ancestry. Visibility is read
//! from the same snapshot's hidden notes without inspecting every session.

use super::{Reader, scope};
use crate::{ConnExt as _, Result, StoreError, query::fields};
use polylogue_model::LockExt as _;
use rusqlite::Connection;
use std::sync::LazyLock;

pub(crate) const TRANSCRIPTS_REVISION: &str = "session_transcripts_revision";
pub(crate) const LINKS_REVISION: &str = "session_ancestry_revision";

pub(super) struct CachedCounts {
    scope: scope::ReadScopeToken,
    index_instance: String,
    physical: Count,
    linked: Count,
}

#[derive(Clone, Copy)]
struct Count {
    revision: i64,
    value: u64,
}

impl Count {
    fn at(self, revision: i64) -> Option<u64> {
        (self.revision == revision).then_some(self.value)
    }
}

impl Reader<'_> {
    pub(super) fn session_counts(&self) -> Result<(u64, u64)> {
        let conn = self.conn()?;
        let (physical, linked) = self.unfiltered_session_counts()?;
        let logical = physical
            .checked_sub(linked)
            .ok_or_else(|| StoreError::internal("linked sessions exceed the session count"))?;
        static HIDDEN_COUNTS: LazyLock<String> = LazyLock::new(|| {
            let hidden_ids = fields::hidden_session_ids();
            let root = fields::logical_root("s");
            let hidden = fields::hidden("s");
            format!(
                "WITH hidden_candidate(id) AS ({hidden_ids})
                 SELECT coalesce(sum(s.pk = {root}), 0), count(*)
                 FROM (SELECT DISTINCT id FROM hidden_candidate) h
                 CROSS JOIN main.session s ON s.id=h.id
                 WHERE s.has_transcript=1 AND {hidden}"
            )
        });
        let (hidden_logical, hidden_physical): (u64, u64) = conn
            .prepare_cached(&HIDDEN_COUNTS)?
            .query_row([], |row| <(u64, u64)>::try_from(row))?;
        let visible = |all: u64, hidden: u64| {
            all.checked_sub(hidden)
                .ok_or_else(|| StoreError::internal("hidden sessions exceed the session count"))
        };
        self.check()?;
        Ok((
            visible(logical, hidden_logical)?,
            visible(physical, hidden_physical)?,
        ))
    }

    fn unfiltered_session_counts(&self) -> Result<(u64, u64)> {
        let conn = self.conn()?;
        if self.pool.reads_build() {
            return base_counts(conn, None, None);
        }
        let (transcripts_revision, links_revision): (i64, i64) = conn
            .prepare_cached(
                "SELECT coalesce((SELECT cast(value AS INTEGER) FROM main.meta WHERE key=?1),0),
                        coalesce((SELECT cast(value AS INTEGER) FROM main.meta WHERE key=?2),0)",
            )?
            .query_row([TRANSCRIPTS_REVISION, LINKS_REVISION], |row| {
                <(i64, i64)>::try_from(row)
            })?;
        let scope = self.scope_token();
        let index_instance = self.change_position()?.index_instance;
        let cache = &self.pool.session_counts;
        let current =
            |held: &CachedCounts| held.scope.same(&scope) && held.index_instance == index_instance;
        let (physical, linked) =
            cache
                .locked()
                .as_ref()
                .filter(|held| current(held))
                .map_or((None, None), |held| {
                    (
                        held.physical.at(transcripts_revision),
                        held.linked.at(links_revision),
                    )
                });
        let (physical_total, linked_total) = base_counts(conn, physical, linked)?;
        self.check()?;
        if physical.is_none() || linked.is_none() {
            let physical = Count {
                revision: transcripts_revision,
                value: physical_total,
            };
            let linked = Count {
                revision: links_revision,
                value: linked_total,
            };
            let mut held = cache.locked();
            if let Some(counts) = held.as_mut().filter(|held| current(held)) {
                if counts.physical.revision < physical.revision {
                    counts.physical = physical;
                }
                if counts.linked.revision < linked.revision {
                    counts.linked = linked;
                }
            } else {
                *held = Some(CachedCounts {
                    scope,
                    index_instance,
                    physical,
                    linked,
                });
            }
        }
        Ok((physical_total, linked_total))
    }
}

fn base_counts(
    conn: &Connection,
    physical: Option<u64>,
    linked: Option<u64>,
) -> Result<(u64, u64)> {
    let physical: u64 = match physical {
        Some(count) => count,
        None => conn.scalar(
            "SELECT count(*) FROM main.session WHERE has_transcript=1",
            [],
        )?,
    };
    // With no structural parent the session is its own root. A session
    // with unresolved ancestry also lists as itself, so only linked
    // sessions whose root resolves to a different ID are subtracted.
    let linked: u64 = match linked {
        Some(count) => count,
        None => {
            let root = fields::logical_root("s");
            conn.scalar(
                &format!(
                    "SELECT count(*) FROM (
                       SELECT DISTINCT child_id FROM main.session_link WHERE kind IN ({})
                     ) AS child
                     CROSS JOIN main.session s ON s.id=child.child_id
                     WHERE s.has_transcript=1 AND s.pk <> {root}",
                    fields::STRUCTURAL_KINDS,
                ),
                [],
            )?
        }
    };
    Ok((physical, linked))
}
