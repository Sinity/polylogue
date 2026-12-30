//! One physical index owns its cache. Only content actually requested by
//! a reader enters it. Transcript windows stay on the reader's snapshot.
use crate::content::ResidentGroups;
use crate::{Reader, Result};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Weak};

#[derive(Default)]
pub(crate) struct ResidentSet {
    pub(crate) groups: Arc<ResidentGroups>,
    session_misses: AtomicU64,
}

impl ResidentSet {
    fn summary(&self) -> ResidentSummary {
        let (groups, group_bytes) = self.groups.size();
        let (group_hits, group_misses) = self.groups.counts();
        ResidentSummary {
            budget_bytes: self.groups.capacity(),
            session_misses: self.session_misses.load(Relaxed),
            groups,
            group_bytes,
            group_hits,
            group_misses,
            ..Default::default()
        }
    }
}

/// What the resident set holds and how often reads found it
/// (docs/operations.md, The daemon's cache).
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    schemars::JsonSchema,
)]
#[serde(deny_unknown_fields)]
pub struct ResidentSummary {
    /// The bytes it may hold now.
    pub budget_bytes: u64,
    pub sessions: u64,
    /// Whole-session retention is disabled.
    pub session_bytes: u64,
    /// Reads of a session's lines answered from memory, and those read from
    /// the index, each counted once per read transaction and session.
    pub session_hits: u64,
    pub session_misses: u64,
    pub groups: u64,
    pub group_bytes: u64,
    /// Content groups found decoded in memory, and those decoded again.
    pub group_hits: u64,
    pub group_misses: u64,
}

/// The resident set of the current index; it ends with
/// that index.
#[derive(Clone, Default)]
pub struct ResidentView(Weak<ResidentSet>);

impl ResidentView {
    pub fn summary(&self) -> Option<ResidentSummary> {
        self.0.upgrade().map(|set| set.summary())
    }
}

impl Reader<'_> {
    /// Apply the host budget to this index only, without selecting content.
    pub fn set_resident_budget(&self, bytes: u64) -> Result<ResidentView> {
        let set = &self.index_files()?.resident;
        set.groups.set_capacity(bytes.min(crate::memory::RESIDENT));
        Ok(ResidentView(Arc::downgrade(set)))
    }

    pub(crate) fn count_session_read(&self, session_pk: i64) -> Result<()> {
        if self.resident_seen.borrow_mut().insert(session_pk) {
            self.index_files()?
                .resident
                .session_misses
                .fetch_add(1, Relaxed);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
