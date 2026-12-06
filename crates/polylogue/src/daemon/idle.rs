//! Idle priority. Ordinary work enters immediately. One idle-priority job (a
//! schema inference or a verification of every stored byte) runs at a time
//! and waits for ordinary work at each streaming read and before opening a
//! SQL reader; waiting holds no reader and no chain read transaction.
use polylogue_model::LockExt as _;
use polylogue_store::{StoreError, read::limit::ReadLimit};
use std::sync::{Arc, Condvar, Mutex};

#[derive(Default)]
pub(super) struct IdleGate(Arc<GateState>);

#[derive(Default)]
pub(super) struct GateState {
    state: Mutex<Activity>,
    changed: Condvar,
}

impl std::ops::Deref for IdleGate {
    type Target = GateState;
    fn deref(&self) -> &GateState {
        &self.0
    }
}

#[derive(Default)]
struct Activity {
    foreground: usize,
    background: bool,
}

/// Ordinary work in progress; idle-priority work waits while any is held.
pub(super) struct Foreground<'a>(&'a IdleGate);

impl Drop for Foreground<'_> {
    fn drop(&mut self) {
        let mut s = self.0.state.locked();
        s.foreground -= 1;
        self.0.changed.notify_all();
    }
}

/// Ordinary work set aside from the count while it waits holding no reader;
/// it counts again when this drops.
pub(super) struct SetAside<'a>(&'a IdleGate);

impl Drop for SetAside<'_> {
    fn drop(&mut self) {
        self.0.state.locked().foreground += 1;
    }
}

/// The one idle-priority job's turn.
pub(super) struct BackgroundTurn<'a>(&'a IdleGate);

impl Drop for BackgroundTurn<'_> {
    fn drop(&mut self) {
        self.0.state.locked().background = false;
        self.0.changed.notify_all();
    }
}

impl IdleGate {
    pub(super) fn foreground(&self) -> Foreground<'_> {
        self.state.locked().foreground += 1;
        Foreground(self)
    }

    /// Sets aside the caller's [`Foreground`] while it waits holding no
    /// reader, so idle-priority work may run meanwhile.
    pub(super) fn set_aside(&self) -> SetAside<'_> {
        let mut s = self.state.locked();
        s.foreground -= 1;
        self.changed.notify_all();
        SetAside(self)
    }

    /// Waits on this thread until `ready` holds, then runs `claim` under the
    /// same lock. A cancellation wakes the wait and the request's deadline
    /// bounds it; activity changes notify it. Nothing polls.
    fn wait(
        &self,
        ready: impl Fn(&Activity) -> bool,
        before_waiting: impl FnOnce(),
        claim: impl FnOnce(&mut Activity),
    ) -> Result<(), StoreError> {
        let limit = ReadLimit::current();
        let _wake = limit.as_ref().map(|limit| {
            let shared = Arc::clone(&self.0);
            limit.cancellation.on_cancel(move || {
                let _held = shared.state.locked();
                shared.changed.notify_all();
            })
        });
        let mut state = self.state.locked();
        let mut before_waiting = Some(before_waiting);
        while !ready(&state) {
            if let Some(release) = before_waiting.take() {
                release();
            }
            check()?;
            state = match limit.as_ref().and_then(ReadLimit::remaining) {
                Some(left) => polylogue_model::unpoisoned(self.changed.wait_timeout(state, left)).0,
                None => polylogue_model::unpoisoned(self.changed.wait(state)),
            };
        }
        check()?;
        claim(&mut state);
        Ok(())
    }

    pub(super) fn background(&self) -> Result<BackgroundTurn<'_>, StoreError> {
        // Test and claim under the same lock: two waiters cannot both enter.
        self.wait(
            |s| !s.background && s.foreground == 0,
            || (),
            |s| s.background = true,
        )?;
        Ok(BackgroundTurn(self))
    }

    pub(super) fn has_foreground(&self) -> bool {
        self.state.locked().foreground != 0
    }

    pub(super) fn idle(&self) -> Result<(), StoreError> {
        self.idle_releasing(|| ())
    }

    /// Waits like [`IdleGate::idle`]; when it has to wait, `release` runs
    /// first, so a streaming read gives up its read transaction for the wait.
    pub(super) fn idle_releasing(&self, release: impl FnOnce()) -> Result<(), StoreError> {
        self.wait(|s| s.foreground == 0, release, |_| ())
    }
}

/// The current request's cancellation and deadline.
pub(super) fn check() -> Result<(), StoreError> {
    ReadLimit::current().map_or(Ok(()), |limit| limit.check())
}
