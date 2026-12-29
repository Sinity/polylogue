//! A session a reader waits for. The request finds its pending inputs
//! and those of its parents and hands them to the loop,
//! which parses them first. Equal requests share one [`Want`]; when the last
//! of them has left, its files lose their place before the others and stay
//! pending like any other.

use crate::LoopMsg;
use polylogue_model::SessionId;
use polylogue_store::Reader;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::Instant;

#[derive(Default)]
pub struct Want {
    answered: Mutex<bool>,
    changed: Condvar,
}

impl Want {
    /// Nothing of the wanted files is left to parse now. Whether the session
    /// is there is for the reader to look up.
    pub(crate) fn answer(&self) {
        *polylogue_model::unpoisoned(self.answered.lock()) = true;
        self.changed.notify_all();
    }

    /// Waits for the answer until `until` at most; `check` ends the wait
    /// early, and is asked at least every `every`.
    pub fn wait<E>(
        &self,
        until: Instant,
        every: std::time::Duration,
        mut check: impl FnMut() -> Result<(), E>,
    ) -> Result<bool, E> {
        let mut answered = polylogue_model::unpoisoned(self.answered.lock());
        loop {
            if *answered {
                return Ok(true);
            }
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(false);
            }
            check()?;
            answered =
                polylogue_model::unpoisoned(self.changed.wait_timeout(answered, left.min(every))).0;
        }
    }
}

/// The pending inputs of `session` and its parents, each with whether it
/// holds bytes never read. A just-read child may identify a parent that was
/// not known at the previous snapshot, so ask again after a publication.
pub fn missing(
    reader: &Reader<'_>,
    session: &SessionId,
) -> polylogue_store::Result<BTreeMap<String, bool>> {
    reader.pending_for_session(&crate::parser_contracts(), session)
}

/// On a failed read, give the caller the same ranges the parser would
/// attempt. A match by path is evidence of pending work, not of membership.
pub fn pending_ranges<'a>(
    reader: &Reader<'_>,
    sessions: impl Iterator<Item = &'a SessionId>,
) -> polylogue_store::Result<Vec<polylogue_store::PendingChain>> {
    let mut files = BTreeMap::new();
    for session in sessions {
        files.extend(missing(reader, session)?);
    }
    let inputs: Vec<_> = files.keys().map(String::as_str).collect();
    reader.pending_chains_for(&inputs, crate::parser_versions())
}

/// The sessions readers wait for now.
#[derive(Default)]
pub struct Wants(Mutex<HashMap<Vec<String>, Weak<Want>>>);

impl Wants {
    /// Readers may discover different parents in successive snapshots. Only
    /// requests for the same pending inputs share a completion signal.
    pub fn ask(&self, mut files: Vec<String>, inbox: impl FnOnce(LoopMsg)) -> Arc<Want> {
        files.sort_unstable();
        files.dedup();
        let mut wants = polylogue_model::unpoisoned(self.0.lock());
        if let Some(want) = wants.get(&files).and_then(Weak::upgrade)
            && !*polylogue_model::unpoisoned(want.answered.lock())
        {
            return want;
        }
        wants.retain(|_, want| want.strong_count() > 0);
        let want = Arc::new(Want::default());
        wants.insert(files.clone(), Arc::downgrade(&want));
        drop(wants);
        inbox(LoopMsg::Wanted {
            want: Arc::downgrade(&want),
            inputs: files,
        });
        want
    }
}
