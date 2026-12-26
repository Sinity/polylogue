//! Counts of transcript sessions, shared by status and its background read.
//! The base counts follow shown membership and ancestry. Visibility is read
//! from the same snapshot's hidden notes without inspecting every session.

use super::Reader;
use crate::{ConnExt as _, Result, StoreError, query::fields};
use rusqlite::Connection;
use std::sync::LazyLock;

pub(crate) const LINKS_REVISION: &str = "session_ancestry_revision";

/// The count of linked sessions at the ancestry revision `revision`.
#[derive(Clone, Copy)]
pub(super) struct Count {
    revision: i64,
    value: Ancestry,
}

impl Count {
    fn at(self, revision: i64) -> Option<Ancestry> {
        (self.revision == revision).then_some(self.value)
    }
}

impl Reader<'_> {
    pub(super) fn session_counts(&self, physical: u64) -> Result<(u64, u64, u64)> {
        let conn = self.conn()?;
        let linked = self.linked_session_count()?;
        let logical = physical
            .checked_sub(linked.folded)
            .ok_or_else(|| StoreError::internal("linked sessions exceed the session count"))?;
        static HIDDEN_COUNTS: LazyLock<String> = LazyLock::new(|| {
            let hidden_ids = fields::hidden_session_ids();
            let hidden = fields::hidden("s");
            format!(
                "WITH hidden_candidate(id) AS ({hidden_ids})
                 SELECT {}
                 FROM (SELECT DISTINCT id FROM hidden_candidate) h
                 CROSS JOIN main.session s ON s.id=h.id
                 WHERE s.has_transcript=1 AND {hidden}",
                classification()
            )
        });
        let hidden = ancestry(conn, &HIDDEN_COUNTS)?;
        let visible = |all: u64, hidden: u64| {
            all.checked_sub(hidden)
                .ok_or_else(|| StoreError::internal("hidden sessions exceed the session count"))
        };
        self.check()?;
        Ok((
            visible(logical, hidden.physical - hidden.folded)?,
            visible(physical, hidden.physical)?,
            visible(linked.missing, hidden.missing)?,
        ))
    }

    fn linked_session_count(&self) -> Result<Ancestry> {
        let conn = self.conn()?;
        let links_revision = conn.scalar(
            "SELECT coalesce((SELECT cast(value AS INTEGER) FROM main.meta WHERE key=?1),0)",
            [LINKS_REVISION],
        )?;
        let scope = self.scope_token();
        let index_instance = self.read_position()?.index_instance;
        let cache = &self.pool.session_counts;
        if let Some(linked) = cache.with(&scope, &index_instance, |held| {
            held.and_then(|held| held.at(links_revision))
        }) {
            return Ok(linked);
        }
        let linked_total = count_linked(conn)?;
        self.check()?;
        cache.store(
            scope,
            index_instance,
            Count {
                revision: links_revision,
                value: linked_total,
            },
            |held| held.revision >= links_revision,
        );
        Ok(linked_total)
    }
}

#[derive(Clone, Copy, Default)]
struct Ancestry {
    physical: u64,
    folded: u64,
    missing: u64,
}

// A cycle or conflicting evidence keeps the session separate without
// implying a missing parent. One walk decides both questions.
fn classification() -> String {
    crate::lineage::lineage_value_sql(
        "s.pk",
        "CASE WHEN v.root_pending THEN NULL ELSE coalesce(v.root <> s.id, 0) END",
    )
}

fn ancestry(conn: &Connection, sql: &str) -> Result<Ancestry> {
    let mut statement = conn.prepare_cached(sql)?;
    let mut rows = statement.query([])?;
    let mut counts = Ancestry::default();
    while let Some(row) = rows.next()? {
        counts.physical += 1;
        match row.get::<_, Option<bool>>(0)? {
            Some(true) => counts.folded += 1,
            None => counts.missing += 1,
            Some(false) => {}
        }
    }
    Ok(counts)
}

fn count_linked(conn: &Connection) -> Result<Ancestry> {
    static LINKED: LazyLock<String> = LazyLock::new(|| {
        format!(
            "SELECT {} FROM (
                       SELECT DISTINCT child_id FROM main.session_link WHERE kind IN ({})
                     ) AS child
                     CROSS JOIN main.session s ON s.id=child.child_id
                     WHERE s.has_transcript=1",
            classification(),
            fields::STRUCTURAL_KINDS,
        )
    });
    ancestry(conn, &LINKED)
}
