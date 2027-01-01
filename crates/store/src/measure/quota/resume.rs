//! Restart the current-quota read from row keys in the disposable index.
//! The existing writer includes them in its next batch, if any. Nothing
//! waits for that batch. A crash or rollback leaves the older cut usable.

use super::{CurrentQuotaSamples, NewestReports};
use crate::{Archive, Reader, Result};
use polylogue_model::LockExt as _;
use std::collections::{BTreeSet, HashMap};

const KEY: &str = "quota_rows_v1";
const MAX_KEYS: usize = 1024;

/// No report bodies or limit values. Reopen the event that won each
/// limit and every event added since. An older sample could take over
/// only on a revision change or when a winner leaves the time span.
#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct Rows {
    index: String,
    position: i64,
    since: i64,
    revision: i64,
    pub(super) through: i64,
    oldest: Option<i64>,
    pub(super) events: BTreeSet<i64>,
    pub(super) empty: HashMap<i64, i64>,
}

impl Rows {
    pub(super) fn load(
        reader: &Reader<'_>,
        index: &str,
        position: i64,
        since: i64,
    ) -> Result<Option<Self>> {
        let Some(text) = crate::meta_get(reader.conn()?, KEY)? else {
            return Ok(None);
        };
        let Some((hash, json)) = text.split_once(' ') else {
            return Ok(None);
        };
        if hash != blake3::hash(json.as_bytes()).to_hex().as_str() {
            return Ok(None);
        }
        Ok(serde_json::from_str::<Self>(json)
            .ok()
            .filter(|rows| rows.index == index && rows.position <= position && rows.since <= since))
    }

    pub(super) fn covers(&self, revision: i64, since: i64) -> bool {
        self.revision == revision && self.oldest.is_none_or(|at| at >= since)
    }

    pub(super) fn offer(
        reader: &Reader<'_>,
        cache: &CurrentQuotaSamples,
        reports: &NewestReports,
    ) -> Result<()> {
        if reports.newest.len() > MAX_KEYS {
            return Ok(());
        }
        let rows = Self {
            index: cache.index.clone(),
            position: reports.position,
            since: reports.since,
            revision: reports.revision,
            through: reports.through,
            oldest: reports.newest.values().map(|r| r.place.1).min(),
            events: reports.newest.values().map(|r| r.event).collect(),
            empty: cache
                .sessions
                .iter()
                .filter(|(_, s)| s.latest.is_empty())
                .take(MAX_KEYS)
                .map(|(&pk, s)| (pk, s.changed))
                .collect(),
        };
        let json = serde_json::to_string(&rows)?;
        let text = format!("{} {json}", blake3::hash(json.as_bytes()).to_hex());
        *reader.archive().state.quota_rows.locked() = Some(text);
        Ok(())
    }
}

pub(crate) fn save(archive: &Archive, index: &rusqlite::Connection) -> Result<()> {
    let rows = archive.state.quota_rows.locked().take();
    if let Some(rows) = rows {
        crate::meta_set(index, KEY, rows)?;
    }
    Ok(())
}
