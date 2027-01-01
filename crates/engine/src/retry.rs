//! What is failing now and is tried again. A transient failure (a busy
//! file, an I/O error, a collector that could not reach its service) is
//! held in memory with the time it is next tried, and dropped when the
//! thing it is about succeeds, is found to need nothing, or is gone.
//! `status` shows the set as it is at that moment, so nothing accumulates
//! that something else must remember to clear. A failure of a chain's own
//! bytes is not here: it is the chain's state in the index.
//!
//! A failure is written to the log once, when it starts, and once more
//! when it ends (docs/operations.md, the log).
use polylogue_model::Failure;
use std::collections::BTreeMap;
use std::time::Instant;

/// How long a failure that may pass by itself waits before it is tried
/// again.
pub(crate) const RETRY_AFTER: std::time::Duration = std::time::Duration::from_secs(60);

/// One thing that failed.
pub(crate) struct Retry {
    /// When it is tried again; `None` when only a change of the thing
    /// itself makes it worth trying (a file that cannot be read as it is).
    pub at: Option<Instant>,
    pub failure: Failure,
    /// How many times it has failed.
    pub times: u32,
}

/// The failing things of one kind, by what they are about.
pub(crate) struct Retries<K> {
    failing: BTreeMap<K, Retry>,
}

impl<K> Default for Retries<K> {
    fn default() -> Self {
        Self {
            failing: BTreeMap::new(),
        }
    }
}

impl<K: Ord + Clone> Retries<K> {
    /// `about` failed and is tried again at `at`: logged when it was not
    /// failing already.
    pub(crate) fn failed(&mut self, about: K, failure: Failure, at: Option<Instant>) {
        let times = self.times(&about) + 1;
        if times == 1 {
            polylogue_store::log!(
                warning,
                "{failure} ({}, {})",
                failure.cause,
                failure.code.as_str()
            );
        }
        self.failing.insert(about, Retry { at, failure, times });
    }

    /// How many times `about` has failed since it last did not.
    pub(crate) fn times(&self, about: &K) -> u32 {
        self.failing.get(about).map_or(0, |retry| retry.times)
    }

    /// `about` failed for the last time: logged with why, and not kept.
    pub(crate) fn gave_up(&mut self, about: &K, failure: &Failure) {
        self.failing.remove(about);
        polylogue_store::log!(
            warning,
            "{failure} ({}, {})",
            failure.cause,
            failure.code.as_str()
        );
    }

    /// `about` succeeded, needs nothing any more, or is gone.
    pub(crate) fn ended(&mut self, about: &K) {
        if let Some(retry) = self.failing.remove(about) {
            polylogue_store::log!(
                info,
                "{}: no longer failing ({})",
                retry.failure.subject,
                retry.failure.code.as_str()
            );
        }
    }

    /// Whether `about` is failing and its time has not come.
    pub(crate) fn waits(&self, about: &K, now: Instant) -> bool {
        self.failing
            .get(about)
            .and_then(|retry| retry.at)
            .is_some_and(|at| at > now)
    }

    /// New evidence can make a retry worthwhile before its deadline.
    /// Keep the failure visible until the attempt actually succeeds.
    pub(crate) fn wake(&mut self, about: &K) {
        if let Some(retry) = self.failing.get_mut(about) {
            retry.at = Some(Instant::now());
        }
    }

    /// Makes everything that waits due.
    #[cfg(test)]
    pub(crate) fn due_now(&mut self) {
        for retry in self.failing.values_mut() {
            retry.at = Some(Instant::now());
        }
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.failing.is_empty()
    }

    /// What is failing, for `status`.
    pub(crate) fn failures(&self) -> impl Iterator<Item = &Failure> {
        self.failing.values().map(|retry| &retry.failure)
    }

    pub(crate) fn keyed_failures(&self) -> impl Iterator<Item = (&K, &Failure)> {
        self.failing
            .iter()
            .map(|(key, retry)| (key, &retry.failure))
    }

    pub(crate) fn keys(&self) -> impl Iterator<Item = &K> {
        self.failing.keys()
    }

    /// The things whose time has come. Each stays in the set, without a
    /// time, until its retry ends it or fails again.
    pub(crate) fn due(&mut self, now: Instant) -> Vec<K> {
        self.failing
            .iter_mut()
            .filter(|(_, retry)| retry.at.is_some_and(|at| at <= now))
            .map(|(about, retry)| {
                retry.at = None;
                about.clone()
            })
            .collect()
    }

    /// The earliest time something is tried again.
    pub(crate) fn next(&self) -> Option<Instant> {
        self.failing.values().filter_map(|retry| retry.at).min()
    }
}

#[cfg(test)]
mod tests;
