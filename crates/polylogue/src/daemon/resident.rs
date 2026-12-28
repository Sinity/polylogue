//! Filling the resident set between requests (docs/operations.md, The
//! daemon's cache): turns of a bounded background read under the idle gate,
//! woken by content and authored commits. While stored files are still being
//! read the set holds only live sessions, within a quarter of its budget,
//! and it grows back once that work has been done for a minute.
use super::service::Daemon;
use polylogue_store::completion::{CommitWait, Woken};
use polylogue_store::read::limit::ReadLimit;
use polylogue_store::{Prepared, ResidentOrder};
use std::time::{Duration, Instant};

/// Sessions active within this window are held after the live ones.
const RECENT_MS: i64 = 7 * 24 * 60 * 60 * 1000;
/// One turn's read; a foreground request also ends it.
const TURN: Duration = Duration::from_millis(150);
/// How long the sessions named by query runs stand before the runs of the
/// window are read again; the order's other parts follow each commit. While
/// a fill continues, the whole order is kept this long.
const ORDER_KEPT: Duration = Duration::from_secs(60);
/// How long catch-up must have been over before the full budget returns.
const QUIET_BEFORE_GROWING: Duration = Duration::from_secs(60);
/// The longest wait for a commit after the set is filled.
const IDLE_WAIT: Duration = Duration::from_secs(30);
/// The shortest time between two turns that follow commits.
const BETWEEN_COMMITS: Duration = Duration::from_secs(2);

/// What the set may hold now: the `daemon.resident_memory` setting, capped
/// at [`polylogue_store::memory::RESIDENT`]; a quarter of it while catching
/// up.
pub(crate) fn budget(daemon: &Daemon, catching_up: bool) -> u64 {
    let setting = daemon
        .reads
        .reader()
        .and_then(|reader| reader.settings_snapshot(daemon.config.requests.machine()))
        .ok()
        .and_then(|settings| settings.resident_memory().ok())
        // An unreadable setting holds nothing rather than guess.
        .unwrap_or(0);
    let budget = setting.min(polylogue_store::memory::RESIDENT);
    if catching_up { budget / 4 } else { budget }
}

/// The sessions to hold, in fill order; live sessions alone while catching
/// up. The names of `kept` stand while `keep_names`, or no query has run.
pub(crate) fn order(
    daemon: &Daemon,
    catching_up: bool,
    kept: Option<&ResidentOrder>,
    keep_names: bool,
) -> polylogue_store::Result<ResidentOrder> {
    let now = daemon.clock.now_ms();
    let limit = ReadLimit::new(Duration::from_secs(5), daemon.archive.stop().clone());
    let since = (!catching_up).then(|| now.saturating_sub(RECENT_MS));
    limit.scope(|| {
        daemon
            .reads
            .resident_order(now, since, kept, keep_names, &limit)
    })
}

/// One turn toward `order` within `budget` bytes.
pub(crate) fn prepare(
    daemon: &Daemon,
    order: &ResidentOrder,
    budget: u64,
) -> polylogue_store::Result<Prepared> {
    let limit = ReadLimit::new(TURN, daemon.archive.stop().clone());
    let prepared = limit.scope(|| {
        let _turn = daemon.requests.background()?;
        let (prepared, view) = daemon
            .reads
            .prepare_resident(order, budget, &limit, || !daemon.requests.has_foreground())?;
        daemon.warm.set_resident(view);
        Ok(prepared)
    });
    match prepared {
        // A read the turn's limit or a foreground request interrupted.
        Err(_) if limit.remaining().is_some_and(|left| left.is_zero()) => Ok(Prepared::Stopped),
        Err(_) if daemon.requests.has_foreground() => Ok(Prepared::Stopped),
        prepared => prepared,
    }
}

/// Runs turns until the daemon stops.
pub(crate) fn run(daemon: &Daemon) {
    let stop = daemon.archive.stop();
    // Query runs are not followed: the order reads them when its names are
    // read again.
    let rest = CommitWait::new(daemon.writer().content_and_authored_commits(), stop);
    let mut caught_up_since: Option<Instant> = None;
    // The order and budget of the turns since they were read, what they were
    // read for (catching up, and the budget shrunk), and when the order's
    // names were read.
    let mut plan: Option<(ResidentOrder, u64, (bool, bool), Instant)> = None;
    // A commit may have changed the live and recent sessions.
    let mut follow = false;
    while !stop.is_cancelled() {
        let catching_up = daemon.status_snapshot.catching_up();
        if catching_up {
            caught_up_since = None;
        } else if caught_up_since.is_none() {
            caught_up_since = Some(Instant::now());
        }
        let shrunk = caught_up_since.is_none_or(|since| since.elapsed() < QUIET_BEFORE_GROWING);
        let read_for = (catching_up, shrunk);
        let kept = plan.take().filter(|(_, _, held, _)| *held == read_for);
        let names_stand = kept
            .as_ref()
            .is_some_and(|(.., at)| at.elapsed() <= ORDER_KEPT);
        plan = if names_stand && !follow {
            kept
        } else {
            let budget = budget(daemon, shrunk);
            let wanted = if budget == 0 {
                Some(ResidentOrder::default())
            } else {
                let kept = kept.as_ref().map(|(order, ..)| order);
                order(daemon, catching_up, kept, names_stand).ok()
            };
            let read_at = kept
                .filter(|_| names_stand)
                .map_or_else(Instant::now, |(.., at)| at);
            wanted.map(|order| (order, budget, read_for, read_at))
        };
        follow = false;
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
                if rest.wait(Some(Instant::now() + wait)) == Woken::Stopped {
                    break;
                }
                follow = true;
                if rest.stopped_within(BETWEEN_COMMITS) {
                    break;
                }
            }
            // A foreground request or the turn's limit: the next turn
            // continues after it.
            Some(Ok(Prepared::Stopped)) => {
                if rest.stopped_within(Duration::from_millis(50)) {
                    break;
                }
            }
            // A read that failed is tried again on the next commit.
            Some(Err(_)) | None => {
                plan = None;
                if rest.wait(Some(Instant::now() + IDLE_WAIT)) == Woken::Stopped {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
