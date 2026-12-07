//! Filling the resident set between requests (docs/operations.md, The
//! daemon's cache): turns of a bounded background read under the idle gate,
//! woken by content and authored commits. While stored files are still being
//! read the set holds only live sessions, within a quarter of its budget,
//! and it grows back once that work has been done for a minute.
use super::service::Daemon;
use polylogue_store::read::limit::ReadLimit;
use polylogue_store::{Prepared, ResidentOrder};
use std::time::{Duration, Instant};

/// Sessions active within this window are held after the live ones.
const RECENT_MS: i64 = 7 * 24 * 60 * 60 * 1000;
/// One turn's read; a foreground request also ends it.
const TURN: Duration = Duration::from_millis(150);
/// The order is read again at least this often while a fill continues.
const ORDER_KEPT: Duration = Duration::from_secs(60);
/// How long catch-up must have been over before the full budget returns.
const QUIET_BEFORE_GROWING: Duration = Duration::from_secs(60);
/// The longest wait for a commit after the set is filled.
const IDLE_WAIT: Duration = Duration::from_secs(30);
/// The shortest time between two turns that follow commits.
const BETWEEN_COMMITS: Duration = Duration::from_secs(2);

/// What the set may hold now: the `daemon.resident_memory` setting, capped
/// by the process allowance's share; a quarter of it while catching up.
pub(crate) fn budget(daemon: &Daemon, catching_up: bool) -> u64 {
    let allowance = daemon.archive.memory_budget().resident();
    let setting = daemon
        .reads
        .reader()
        .and_then(|reader| reader.settings_snapshot(daemon.config.requests.machine()))
        .ok()
        .and_then(|settings| settings.resident_memory().ok())
        // An unreadable setting holds nothing rather than guess.
        .unwrap_or(0);
    let budget = setting.min(allowance);
    if catching_up { budget / 4 } else { budget }
}

/// The sessions to hold, in fill order; live sessions alone while catching
/// up.
pub(crate) fn order(daemon: &Daemon, catching_up: bool) -> polylogue_store::Result<ResidentOrder> {
    let now = daemon.clock.now_ms();
    let limit = ReadLimit::new(Duration::from_secs(5), daemon.archive.stop().clone());
    let mut order = daemon
        .reads
        .resident_order(now, now.saturating_sub(RECENT_MS), &limit)?;
    if catching_up {
        order.recent.clear();
        order.named.clear();
    }
    Ok(order)
}

/// One turn toward `order` within `budget` bytes.
pub(crate) fn prepare(
    daemon: &Daemon,
    order: &ResidentOrder,
    budget: u64,
) -> polylogue_store::Result<Prepared> {
    let limit = ReadLimit::new(TURN, daemon.archive.stop().clone());
    let prepared = limit.scope(|| {
        let _turn = daemon.idle_gate.background()?;
        let (prepared, view) = daemon
            .reads
            .prepare_resident(order, budget, &limit, || !daemon.idle_gate.has_foreground())?;
        daemon.warm.set_resident(view);
        Ok(prepared)
    });
    match prepared {
        // A read the turn's limit or a foreground request interrupted.
        Err(_) if limit.remaining().is_some_and(|left| left.is_zero()) => Ok(Prepared::Stopped),
        Err(_) if daemon.idle_gate.has_foreground() => Ok(Prepared::Stopped),
        prepared => prepared,
    }
}

/// Runs turns until the daemon stops.
pub(crate) fn run(daemon: &Daemon) {
    let stop = daemon.archive.stop();
    let (stopping, stopped) = crossbeam_channel::bounded(1);
    let _stop_wake = stop.on_cancel(move || {
        let _ = stopping.try_send(());
    });
    let (commit, committed) = crossbeam_channel::bounded(1);
    // Query runs are not followed: the order reads them when it is read again.
    let _commits = daemon.writer().completion_commits_with_wake(
        polylogue_store::completion::CommittedParts {
            query_records: false,
            ..polylogue_store::completion::CommittedParts::EVERY
        },
        move || {
            let _ = commit.try_send(());
        },
    );
    let mut caught_up_since: Option<Instant> = None;
    // The order and budget of the turns since they were read, and what they
    // were read for: catching up, and the budget shrunk.
    let mut plan: Option<(ResidentOrder, u64, (bool, bool), Instant)> = None;
    while !stop.is_cancelled() {
        let catching_up = daemon.status_snapshot.catching_up();
        if catching_up {
            caught_up_since = None;
        } else if caught_up_since.is_none() {
            caught_up_since = Some(Instant::now());
        }
        let shrunk = caught_up_since.is_none_or(|since| since.elapsed() < QUIET_BEFORE_GROWING);
        if plan.as_ref().is_none_or(|(_, _, read_for, at)| {
            *read_for != (catching_up, shrunk) || at.elapsed() > ORDER_KEPT
        }) {
            plan = order(daemon, catching_up).ok().map(|order| {
                let budget = budget(daemon, shrunk);
                (order, budget, (catching_up, shrunk), Instant::now())
            });
        }
        let outcome = plan
            .as_ref()
            .map(|(order, budget, ..)| prepare(daemon, order, *budget));
        match outcome {
            Some(Ok(Prepared::Complete)) => {
                let wait = if shrunk && !catching_up {
                    QUIET_BEFORE_GROWING
                } else {
                    IDLE_WAIT
                };
                crossbeam_channel::select! {
                    recv(stopped) -> _ => break,
                    recv(committed) -> _ => {}
                    default(wait) => {}
                }
                plan = None;
                if stopped.recv_timeout(BETWEEN_COMMITS).is_ok() {
                    break;
                }
            }
            // A foreground request or the turn's limit: the next turn
            // continues after it.
            Some(Ok(Prepared::Stopped)) => {
                if stopped.recv_timeout(Duration::from_millis(50)).is_ok() {
                    break;
                }
            }
            // A read that failed is tried again on the next commit.
            Some(Err(_)) | None => {
                plan = None;
                crossbeam_channel::select! {
                    recv(stopped) -> _ => break,
                    recv(committed) -> _ => {}
                    default(IDLE_WAIT) => {}
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
