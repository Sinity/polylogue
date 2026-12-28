//! Shared daemon state.
use crate::daemon::Failure;
use polylogue_engine::{LoopMsg, SharedLoopStatus};
use polylogue_model::LockExt as _;
use polylogue_store::{Archive, ReadPool, StoreError, WriterSender, read::limit::ReadLimit};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

/// What request handlers share.
pub struct Daemon {
    pub(crate) clock: polylogue_model::WallClock,
    pub(crate) config: Arc<crate::config::Config>,
    pub archive: Archive,
    pub(super) previous_run: Option<crate::protocol::status::RunEnd>,
    pub reads: ReadPool,
    /// The requests being answered, which a stop waits for.
    pub(crate) requests: Requests,
    pub(crate) callers: crate::hook::open_calls::OpenCalls,

    pub(crate) warm: crate::daemon::daemon_cache::DaemonCache,
    /// What the status worker has read from the index.
    pub(crate) status_snapshot: super::status::StatusSnapshot,
    pub(super) extensions:
        Mutex<std::collections::BTreeMap<String, crate::protocol::status::ExtensionContact>>,
    pub(crate) live_spool: crate::live_events::SharedStatus,
    pub(crate) advisories: crate::advisory::Cooldowns,
    /// Every write: user writes (notes, deliveries, settings) reach the
    /// archive files' writers, parsed rows the index writer.
    pub(super) serving_writer: Arc<RwLock<WriterSender>>,
    /// Live-session acts: the mailbox, resumed runs and hosted sessions.
    pub(crate) acts: crate::live_acts::LiveActs,
    pub(super) loop_tx: Mutex<crossbeam_channel::Sender<LoopMsg>>,
    /// Sessions requests wait for that the index does not hold yet.
    pub(super) wants: polylogue_engine::want::Wants,
    pub(crate) status: Arc<SharedLoopStatus>,
    pub(super) captures_sources: bool,
    pub(super) started: Instant,
    /// Polylogue's state directory (`$XDG_STATE_HOME/polylogue`): the spools
    /// and the Drive credential.
    pub(crate) state_dir: std::path::PathBuf,
    /// The signal rules in force and the ones refused, for `status`.
    pub(crate) notice_rules: Mutex<Option<crate::protocol::status::NoticeRules>>,
    /// The web reader's listener while it serves, for `status`.
    pub(crate) web: crate::web::Listening,
    /// Why the web reader is not serving yet while it waits for its
    /// address, for `status`.
    pub(crate) web_waiting: Mutex<Option<String>>,
}

impl Daemon {
    pub(crate) fn capture_instructions(
        &self,
        files: std::collections::BTreeSet<std::path::PathBuf>,
    ) {
        let sender = self
            .loop_tx
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Err(error) = sender.try_send(LoopMsg::Instructions(files)) {
            polylogue_store::log!(warning, "offering instruction files to capture: {error}");
        }
    }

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

/// Starting a request, foreground priority and shutdown observe one transition.
#[derive(Clone, Default)]
pub(crate) struct Requests(Arc<Gate>);

#[derive(Default)]
struct Gate {
    state: Mutex<Activity>,
    changed: std::sync::Condvar,
}

#[derive(Default)]
struct Activity {
    running: usize,
    foreground: usize,
    background: bool,
    closing: Option<Instant>,
}

pub(crate) struct RunningRequest {
    requests: Requests,
    foreground: std::cell::Cell<bool>,
}

impl RunningRequest {
    pub(in crate::daemon) fn foreground(&self, active: bool) {
        if self.foreground.replace(active) == active {
            return;
        }
        let gate = &self.requests.0;
        let mut state = gate.state.locked();
        if active {
            state.foreground += 1;
        } else {
            state.foreground -= 1;
            gate.changed.notify_all();
        }
    }

    /// Keep the request counted across a reader-free wait, including unwind.
    pub(in crate::daemon) fn waiting<T>(&self, wait: impl FnOnce() -> T) -> T {
        struct Restore<'a>(&'a RunningRequest);
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                self.0.foreground(true);
            }
        }
        let _restore: Option<Restore<'_>> = self.foreground.get().then(|| {
            self.foreground(false);
            Restore(self)
        });
        wait()
    }
}

impl Drop for RunningRequest {
    fn drop(&mut self) {
        let gate = &self.requests.0;
        let mut state = gate.state.locked();
        state.running -= 1;
        state.foreground -= usize::from(self.foreground.get());
        gate.changed.notify_all();
    }
}

pub(in crate::daemon) struct BackgroundTurn<'a>(&'a Gate);

impl Drop for BackgroundTurn<'_> {
    fn drop(&mut self) {
        self.0.state.locked().background = false;
        self.0.changed.notify_all();
    }
}

impl Requests {
    pub(crate) fn enter(&self) -> Result<RunningRequest, Failure> {
        let mut state = self.0.state.locked();
        if state.closing.is_some() {
            return Err(super::shutting_down());
        }
        state.running += 1;
        Ok(RunningRequest {
            requests: self.clone(),
            foreground: Default::default(),
        })
    }

    /// No cancellation while holding the gate. Registered wakers re-enter it.
    pub(crate) fn refuse(&self) -> Instant {
        *self
            .0
            .state
            .locked()
            .closing
            .get_or_insert_with(|| Instant::now() + STOP_WAIT)
    }

    pub(crate) fn stop_deadline(&self) -> Option<Instant> {
        self.0.state.locked().closing
    }

    #[cfg(test)]
    pub(crate) fn running(&self) -> usize {
        self.0.state.locked().running
    }

    pub(crate) fn wait(&self) -> usize {
        let mut state = self.0.state.locked();
        let until = state.closing.unwrap_or_else(Instant::now);
        while state.running > 0 {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            state = polylogue_model::unpoisoned(self.0.changed.wait_timeout(state, left)).0;
        }
        state.running
    }

    /// Waits on this thread until `ready` holds, then runs `claim` under the
    /// same lock. A cancellation wakes the wait and the request's deadline
    /// bounds it; activity changes notify it. Nothing polls.
    fn wait_idle(
        &self,
        ready: impl Fn(&Activity) -> bool,
        before_waiting: impl FnOnce(),
        claim: impl FnOnce(&mut Activity),
    ) -> Result<(), StoreError> {
        let limit = ReadLimit::current();
        let _wake: Option<polylogue_store::cancellation::CancellationWake> =
            limit.as_ref().map(|limit| {
                let shared = Arc::clone(&self.0);
                limit.cancellation.on_cancel(move || {
                    let _held: std::sync::MutexGuard<'_, Activity> = shared.state.locked();
                    shared.changed.notify_all();
                })
            });
        let mut state = self.0.state.locked();
        let mut before_waiting = Some(before_waiting);
        while !ready(&state) {
            if let Some(release) = before_waiting.take() {
                drop(state);
                release();
                state = self.0.state.locked();
                continue;
            }
            check()?;
            state = match limit.as_ref().and_then(ReadLimit::remaining) {
                Some(left) => {
                    polylogue_model::unpoisoned(self.0.changed.wait_timeout(state, left)).0
                }
                None => polylogue_model::unpoisoned(self.0.changed.wait(state)),
            };
        }
        check()?;
        claim(&mut state);
        Ok(())
    }

    pub(in crate::daemon) fn background(&self) -> Result<BackgroundTurn<'_>, StoreError> {
        // Test and claim under the same lock: two waiters cannot both enter.
        self.wait_idle(
            |s| !s.background && s.foreground == 0,
            || (),
            |s| s.background = true,
        )?;
        Ok(BackgroundTurn(&self.0))
    }

    pub(in crate::daemon) fn has_foreground(&self) -> bool {
        self.0.state.locked().foreground != 0
    }

    pub(in crate::daemon) fn idle(&self) -> Result<(), StoreError> {
        self.idle_releasing(|| ())
    }

    /// Waits like [`Requests::idle`]; when it has to wait, `release` runs
    /// first, so a streaming read gives up its read transaction for the wait.
    pub(in crate::daemon) fn idle_releasing(
        &self,
        release: impl FnOnce(),
    ) -> Result<(), StoreError> {
        self.wait_idle(|s| s.foreground == 0, release, |_| ())
    }
}

/// The current request's cancellation and deadline.
pub(in crate::daemon) fn check() -> Result<(), StoreError> {
    ReadLimit::current().map_or(Ok(()), |limit| limit.check())
}

impl Daemon {
    pub(crate) fn is_stopping(&self) -> bool {
        self.requests.stop_deadline().is_some()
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

    /// What this reader's snapshot is missing.
    pub(crate) fn missing(
        &self,
        reader: &polylogue_store::Reader<'_>,
    ) -> polylogue_store::Result<Vec<polylogue_model::missing::Missing>> {
        let missing = reader.missing(&polylogue_engine::parser_contracts(), None)?;
        self.reply_missing(reader, missing)
    }

    /// What of `missing` a reply lacks whose rows all come at or after
    /// `since`, in milliseconds, each from one file: the files still to parse
    /// count only when one of them can hold such a row.
    pub(crate) fn missing_since(
        &self,
        reader: &polylogue_store::Reader<'_>,
        missing: &[polylogue_model::missing::Missing],
        since: i64,
    ) -> polylogue_store::Result<Option<Vec<polylogue_model::missing::Missing>>> {
        let rest = polylogue_model::missing::without_files_to_parse(missing);
        Ok((rest.len() < missing.len()
            && reader.parsed_since(&polylogue_engine::parser_contracts(), since)?)
        .then_some(rest))
    }

    /// [`Self::missing`] for a reply to `session` itself, which is being
    /// written as it asks: its own pending summary is left out.
    pub(crate) fn missing_leaving_out(
        &self,
        reader: &polylogue_store::Reader<'_>,
        session: &polylogue_model::SessionId,
    ) -> polylogue_store::Result<Vec<polylogue_model::missing::Missing>> {
        let missing = reader.missing(&polylogue_engine::parser_contracts(), Some(session))?;
        self.reply_missing(reader, missing)
    }

    fn reply_missing(
        &self,
        reader: &polylogue_store::Reader<'_>,
        missing: Vec<polylogue_model::missing::Missing>,
    ) -> polylogue_store::Result<Vec<polylogue_model::missing::Missing>> {
        let loop_status = self.status.get();
        let mut missing = self.missing_at(missing, &loop_status);
        let filling = reader.index_filling()?;
        let work = self.status_snapshot.work(
            polylogue_store::activity::stages(),
            &missing,
            filling,
            self.clock.now_ms(),
        );
        let doing = |name: &str| {
            work.iter()
                .find(|row| row.name == name && row.ended.is_none())
        };
        for item in &mut missing {
            item.left_seconds = doing(item.stage()).and_then(|row| row.left_seconds);
        }
        let filling = filling
            .then(|| doing(polylogue_model::missing::stages::PARSING).and_then(|row| row.reached));
        Ok(polylogue_model::missing::folded(missing, filling))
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

impl Daemon {
    /// Where this daemon answers: its socket in the archive's runtime directory.
    pub(crate) fn address(&self) -> crate::client::Address {
        crate::client::Address {
            corpus: None,
            archive: self.archive.paths().clone(),
            socket: self.config.paths.socket(&self.archive.root),
        }
    }
}
