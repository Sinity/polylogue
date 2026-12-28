//! Whether an archive takes authored writes.
//!
//! A new archive that replaces another one is started and checked before
//! anything is written into it that the other lacks: going back must lose
//! nothing. While its authored writes are held it serves reads, captures and
//! indexes; `archive.json` records the hold, so a restart keeps it, and the
//! operator's one action ends it for good.
//!
//! The archive writer checks the hold where it takes requests
//! ([`super::writer::ArchiveSender`]). Records another archive already holds
//! are still restored, and reads still record their queries. Work the daemon
//! does by itself waits with [`WriteHold::wait_accepted`] or asks
//! [`WriteHold::held`] first, and a request that would write is refused
//! before it acts ([`WriteHold::admit`]).

use super::metadata;
use crate::cancellation::Cancellation;
use crate::paths::HomePaths;
use crate::{Result, StoreError};
use polylogue_model::LockExt as _;
use std::sync::{Arc, Condvar, Mutex};

polylogue_model::stored_names! {
    /// What `archive.json` records of an archive that was started with its
    /// authored writes held; an archive that never was records nothing.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum AuthoredWrites {
        Held => "held",
        /// The operator ended the hold. It is not taken up again.
        Accepted => "accepted",
    }
}

/// Where one open archive stands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Gate {
    #[default]
    Accepting,
    Held,
    /// The end of the hold is recorded: the writer takes requests again,
    /// while the owner does the work a start does before clients are
    /// admitted ([`WriteHold::accept`]).
    Opening,
}

#[derive(Clone, Debug, Default)]
pub struct WriteHold(Arc<Shared>);

#[derive(Debug, Default)]
struct Shared {
    gate: Mutex<Gate>,
    changed: Condvar,
}

impl WriteHold {
    /// Takes the state `archive.json` records once the archive is open.
    pub(crate) fn opened(&self, recorded: Option<AuthoredWrites>) {
        *self.0.gate.locked() = match recorded {
            Some(AuthoredWrites::Held) => Gate::Held,
            Some(AuthoredWrites::Accepted) | None => Gate::Accepting,
        };
    }

    /// Whether requests that write authored records, and the daemon's own
    /// work that does, still wait.
    pub fn held(&self) -> bool {
        *self.0.gate.locked() != Gate::Accepting
    }

    /// Refuses a request that would write authored records, before it has
    /// had any effect.
    pub fn admit(&self) -> Result<()> {
        refuse_if(self.held())
    }

    /// Refuses an authored write at the archive writer while they are held.
    pub(crate) fn check(&self) -> Result<()> {
        refuse_if(*self.0.gate.locked() == Gate::Held)
    }

    /// Waits until authored writes are accepted; false when `stop` is
    /// requested first.
    pub fn wait_accepted(&self, stop: &Cancellation) -> bool {
        let shared = Arc::clone(&self.0);
        let _wake: crate::cancellation::CancellationWake = stop.on_cancel(move || {
            // Under the lock, so a waiter that has just looked is woken.
            let _gate: std::sync::MutexGuard<'_, Gate> = shared.gate.locked();
            shared.changed.notify_all();
        });
        let mut gate = self.0.gate.locked();
        while *gate != Gate::Accepting && !stop.is_cancelled() {
            gate = polylogue_model::unpoisoned(self.0.changed.wait(gate));
        }
        *gate == Gate::Accepting
    }

    /// Records that the archive accepts authored writes from now on, runs
    /// `first` with the writer open, then admits everything else. `first` is
    /// what a start does before it takes requests, so none can come between.
    /// Whether they were held.
    pub(crate) fn accept(&self, paths: &HomePaths, first: impl FnOnce()) -> Result<bool> {
        {
            let mut gate = self.0.gate.locked();
            if *gate != Gate::Held {
                return Ok(false);
            }
            let mut json = metadata::read(paths)?
                .ok_or_else(|| StoreError::stored_data("archive.json is missing"))?;
            json.authored_writes = Some(AuthoredWrites::Accepted);
            crate::fault::check("archive.accept_writes", "")?;
            metadata::write(paths, &json)?;
            *gate = Gate::Opening;
        }
        first();
        *self.0.gate.locked() = Gate::Accepting;
        self.0.changed.notify_all();
        Ok(true)
    }
}

fn refuse_if(held: bool) -> Result<()> {
    if held {
        return Err(polylogue_model::Reason::AuthoredWritesHeld {}.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests;
