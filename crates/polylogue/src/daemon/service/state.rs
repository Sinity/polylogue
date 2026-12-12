//! Shared daemon state.
use crate::daemon::Failure;
use polylogue_engine::{LoopMsg, SharedLoopStatus};
use polylogue_model::LockExt as _;
use polylogue_store::{Archive, ReadPool, WriterSender};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

/// What request handlers share.
pub struct Daemon {
    pub(crate) clock: polylogue_model::WallClock,
    pub(crate) config: Arc<crate::config::Config>,
    pub archive: Archive,
    pub reads: ReadPool,
    /// The requests being answered, which a stop waits for.
    pub(crate) requests: Requests,
    pub(crate) callers: crate::hook::open_calls::OpenCalls,

    pub(crate) warm: crate::daemon::daemon_cache::DaemonCache,
    /// Sessions by working directory, kept current by the refresh worker
    /// ([`crate::daemon::scope`]).
    pub(crate) scope: crate::daemon::scope::SharedSessionsByDirectory,
    /// What `status` reads from the index, kept current by the same worker.
    pub(crate) status_snapshot: super::status::StatusSnapshot,
    pub(crate) live_spool: crate::live_events::SharedStatus,
    pub(crate) advisories: crate::advisory::Cooldowns,
    /// Every write: user writes (notes, deliveries, settings) reach the
    /// archive files' writers, parsed rows the index writer.
    pub(super) serving_writer: Arc<RwLock<WriterSender>>,
    /// Live-session acts: the mailbox, resumed runs and hosted sessions.
    pub(crate) acts: crate::live_acts::LiveActs,
    pub(super) loop_tx: Mutex<crossbeam_channel::Sender<LoopMsg>>,
    pub(crate) status: Arc<SharedLoopStatus>,
    pub(super) captures_sources: bool,
    pub(super) started: Instant,
    /// Polylogue's state directory (`$XDG_STATE_HOME/polylogue`): the spools
    /// and the Drive credential.
    pub(crate) state_dir: std::path::PathBuf,
    /// The signal rules in force and the ones refused, for `status`.
    pub(crate) notice_rules: Mutex<serde_json::Value>,
    /// The web reader's listener while it serves, for `status`.
    pub(crate) web: crate::web::Listening,
    /// Why the web reader is not serving yet while it waits for its
    /// address, for `status`.
    pub(crate) web_waiting: Mutex<Option<String>>,
    pub(in crate::daemon) idle_gate: crate::daemon::idle::IdleGate,
}

impl Daemon {
    pub(crate) fn writer(&self) -> WriterSender {
        self.serving_writer
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }
}

/// How long a stop gives running requests, from the moment new ones are
/// refused; the socket drain and the wait for requests share it
/// (docs/operations.md).
pub(crate) const STOP_WAIT: std::time::Duration = std::time::Duration::from_secs(5);

/// How many requests are being answered. Stopping refuses new ones and
/// waits for these until [`STOP_WAIT`] after the refusal.
#[derive(Default)]
pub(crate) struct Requests {
    running: Mutex<usize>,
    stopping: AtomicBool,
    /// When running requests stop being waited for: set by the first refusal.
    stop_deadline: std::sync::OnceLock<Instant>,
    ended: std::sync::Condvar,
}

/// One request counted as running until dropped.
pub(crate) struct RunningRequest<'a>(&'a Requests);

impl Requests {
    /// Counts a request in, or refuses it while the daemon stops.
    pub(crate) fn enter(&self) -> Result<RunningRequest<'_>, Failure> {
        let mut running = self.running.locked();
        if self.stopping.load(Ordering::Acquire) {
            return Err(super::shutting_down());
        }
        *running += 1;
        Ok(RunningRequest(self))
    }

    /// Refuses requests from now on, and starts the stop's one deadline.
    pub(crate) fn refuse(&self) {
        let _running = self.running.locked();
        self.stop_deadline
            .get_or_init(|| Instant::now() + STOP_WAIT);
        self.stopping.store(true, Ordering::Release);
    }

    /// When a stop stops waiting for running requests; none before a stop.
    pub(crate) fn stop_deadline(&self) -> Option<Instant> {
        self.stop_deadline.get().copied()
    }

    /// How many requests are being answered now.
    #[cfg(test)]
    pub(crate) fn running(&self) -> usize {
        *self.running.locked()
    }

    /// Waits until the stop's deadline for running requests to end; how
    /// many did not.
    pub(crate) fn wait(&self) -> usize {
        let until = self.stop_deadline().unwrap_or_else(Instant::now);
        let mut running = self.running.locked();
        while *running > 0 {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            running = polylogue_model::unpoisoned(self.ended.wait_timeout(running, left)).0;
        }
        *running
    }
}

impl Drop for RunningRequest<'_> {
    fn drop(&mut self) {
        *self.0.running.locked() -= 1;
        self.0.ended.notify_all();
    }
}

impl Daemon {
    pub(crate) fn is_stopping(&self) -> bool {
        self.requests.stopping.load(Ordering::Acquire)
    }

    pub(crate) fn invocation(
        &self,
        authorship: &polylogue_model::authorship::Authorship,
    ) -> polylogue_reading::operation::Invocation {
        polylogue_reading::operation::Invocation::capture(&self.config.requests, authorship)
    }
    #[cfg(test)]
    pub(crate) fn operation_context(
        &self,
        authorship: &polylogue_model::authorship::Authorship,
    ) -> Result<Arc<polylogue_reading::operation::Context>, Failure> {
        self.resolve_operation_context(self.invocation(authorship))
    }
    pub(crate) fn resolve_operation_context(
        &self,
        invocation: polylogue_reading::operation::Invocation,
    ) -> Result<Arc<polylogue_reading::operation::Context>, Failure> {
        let day = self
            .config
            .standalone_day()
            .map_err(|problem| Failure::not_yet_available(problem.to_string()))?
            .clone();
        Ok(Arc::new(polylogue_reading::operation::Context::standalone(
            invocation, day,
        )))
    }

    pub(crate) fn ready_call(
        &self,
        request: &command_surface::RunnableRequest,
    ) -> Result<polylogue_model::read::ReadyCall, command_surface::Failure> {
        use command_surface::{Failure, FailureKind};
        let row = crate::commands::command(&request.operation)
            .ok_or_else(|| Failure::new(FailureKind::BadRequest, "unknown operation"))?;
        crate::daemon::handler::policy(
            row,
            &request.arguments,
            polylogue_model::authorship::Channel::Web,
        )
        .map_err(|failure| failure.error)?;
        if !row.http {
            return Err(Failure::new(
                FailureKind::BadRequest,
                "operation has no HTTP route",
            ));
        }
        Ok(polylogue_model::read::ReadyCall {
            request: request.clone(),
        })
    }

    /// What this reader's snapshot is missing. The status worker counts
    /// the stored files so an interactive read returns its rows without
    /// waiting for an archive-wide count; until it has, the counts stored
    /// before the restart stand in.
    pub(crate) fn missing(
        &self,
        reader: &polylogue_store::Reader<'_>,
    ) -> polylogue_store::Result<Vec<polylogue_model::missing::Missing>> {
        let loop_status = self.status.get();
        let contracts = polylogue_engine::parser_contracts();
        let missing = reader.missing_during_catch_up(&contracts)?;
        let mut missing = self.missing_at(missing, &loop_status);
        let stages = polylogue_store::activity::stages();
        super::status::with_time_left(&mut missing, &stages, &self.status_snapshot.time_left());
        let rebuilding = reader.index_filling()?.then(|| walk_reached(&stages));
        Ok(polylogue_model::missing::folded(missing, rebuilding))
    }

    /// `missing` with what the index cannot count: the watched folders not
    /// checked through once since the start. Later checks do not bring it
    /// back: an idle daemon reports one state.
    pub(super) fn missing_at(
        &self,
        mut missing: Vec<polylogue_model::missing::Missing>,
        status: &polylogue_engine::LoopStatus,
    ) -> Vec<polylogue_model::missing::Missing> {
        use polylogue_model::missing::{Missing, MissingKind};
        if self.captures_sources && status.full_scans == 0 {
            missing.insert(0, Missing::new(MissingKind::FoldersBeingChecked));
        }
        missing
    }
}

/// The activity time the running newest-first parse walk has reached, if
/// it has read a page yet: how far back a reply says the index reaches
/// while it is filled from empty.
pub(crate) fn walk_reached(
    stages: &[polylogue_store::activity::Stage],
) -> Option<polylogue_model::Timestamp> {
    stages.iter().find_map(|stage| {
        if stage.name == polylogue_model::missing::stages::PARSING && stage.ended.is_none() {
            stage.reached
        } else {
            walk_reached(&stage.children)
        }
    })
}

impl Daemon {
    /// Where this daemon answers: its socket in the archive's runtime directory.
    pub(crate) fn address(&self) -> crate::client::Address {
        crate::client::Address {
            archive: self.archive.paths().clone(),
            socket: self.config.paths.socket(&self.archive.root),
        }
    }

    /// Holds idle-priority jobs back while an ordinary request runs.
    pub(in crate::daemon) fn foreground(&self) -> crate::daemon::idle::Foreground<'_> {
        self.idle_gate.foreground()
    }
}
