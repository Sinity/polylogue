//! An archive writer that ends while its process goes on. A writer ends
//! for good on a failure whose outcome it cannot know (an SQLite error, a
//! failed segment write, a corrupt blob) and on a panic; without it nothing
//! more is captured or written, while reads keep answering. The writer
//! records why here, and the process using the archive is woken so that it
//! stops and its service manager starts it again, which reopens the writer
//! from committed state. Callers of the stopped writer get that failure,
//! not a stop the daemon never made.
//!
//! A failed sync is not this: it is kept for the rest of the boot
//! ([`crate::storage_failure`]), and the daemon must not be restarted.
use crate::cancellation::{Cancellation, CancellationWake};
use polylogue_model::{Failure, LockExt};
use std::sync::Mutex;

#[derive(Debug, Default)]
pub(crate) struct WriterExits {
    failure: Mutex<Option<Failure>>,
    notify: Cancellation,
}

impl WriterExits {
    /// Records the first writer failure of this open; later ones keep the
    /// first. Nothing is recorded once a sync has failed, whose own record
    /// stops the daemon for the boot.
    pub(crate) fn record(&self, thread: &str, failure: Failure) {
        if crate::storage_failure::recorded().is_some() {
            return;
        }
        let mut recorded = self.failure.locked();
        if recorded.is_none() {
            let failure = Failure {
                subject: thread.to_owned(),
                message: format!(
                    "the archive writer {thread} stopped: {}; the daemon stops so that it is started again",
                    failure.message
                ),
                ..failure
            };
            crate::log!(error, "{}", failure.message);
            *recorded = Some(failure);
            drop(recorded);
            self.notify.cancel();
        }
    }

    pub(crate) fn recorded(&self) -> Option<Failure> {
        self.failure.locked().clone()
    }

    pub(crate) fn on_failure(&self, wake: impl Fn() + Send + Sync + 'static) -> CancellationWake {
        self.notify.on_cancel(wake)
    }
}

/// Held by a writer thread for its whole run: an end that no stop asked
/// for, and a panic, are recorded as the writer's failure.
pub(crate) struct ExitGuard<'a> {
    pub(crate) exits: &'a WriterExits,
    pub(crate) thread: &'static str,
    pub(crate) closed: &'a std::sync::atomic::AtomicBool,
}

impl Drop for ExitGuard<'_> {
    fn drop(&mut self) {
        let failure = if std::thread::panicking() {
            Failure::bug("", "it panicked")
        } else if self.closed.load(std::sync::atomic::Ordering::Acquire) {
            return;
        } else {
            Failure::bug("", "it ended without being asked to stop")
        };
        self.exits.record(self.thread, failure);
    }
}

#[cfg(test)]
mod tests;
