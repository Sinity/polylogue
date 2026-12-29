//! The threads, locks and channels the pool's shell runs on: the standard
//! library's. The shell names them only through this module, so a test
//! runs the same shell on a schedule-exploring tool's.

pub(crate) use std::sync::mpsc::{Sender, channel};
pub(crate) use std::sync::{Arc, Condvar, Mutex, MutexGuard};
pub(crate) use std::thread::JoinHandle;

/// The lock, whatever a thread that panicked while holding it left.
pub(crate) fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

pub(crate) fn wait<'a, T>(condvar: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    condvar
        .wait(guard)
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// A named thread.
pub(crate) fn spawn(
    name: String,
    run: impl FnOnce() + Send + 'static,
) -> std::io::Result<JoinHandle<()>> {
    polylogue_model::spawn_named(name, run)
}

/// Show activity for the part only, including when it unwinds.
pub(crate) fn during(doing: &(&'static str, String), part: impl FnOnce() -> bool) -> bool {
    use polylogue_store::activity::{ActivityGuard, doing_on};
    let _guard: ActivityGuard = doing_on(doing.0, doing.1.clone());
    part()
}

pub(crate) fn give_way() {
    polylogue_store::fault::check("pool.give_way", "").expect("give-way observation");
}

pub(crate) fn report_panic(panic: &str) {
    polylogue_store::log!(warning, "a task ended in a panic: {panic}");
}
