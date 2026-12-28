//! Opening the archive and owning application workers.
use super::{Daemon, acts};
use crate::daemon::lifecycle::{LifecycleStage, Progress, join_worker};
use crate::daemon::server::DaemonRun;
use polylogue_engine::{Config, Engine, Lifetime, LoopStatus, RunSummary, SharedLoopStatus};
use polylogue_store::{Archive, ReadPool};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

/// Owns the application workers. Transports must stop
/// before this runtime; external daemon references cannot keep workers alive.
pub struct Runtime {
    pub daemon: Arc<Daemon>,
    /// Ends the signal worker: a child of the archive's stop request.
    pub(super) signals_stop: Option<polylogue_store::cancellation::Cancellation>,
    pub(super) notice_worker: Option<JoinHandle<std::io::Result<()>>>,
    live_events_stop: Option<Sender<()>>,
    live_events: Option<JoinHandle<std::io::Result<()>>>,
    /// Records hosted-connection outcomes and runs resumes.
    acts: Option<JoinHandle<()>>,
    status_worker: Option<crate::daemon::scope::StatusWorker>,
    pub(super) engine: Option<JoinHandle<(std::io::Result<()>, Engine)>>,
    /// Wake the supervisor on a failed sync and on an archive writer that
    /// stopped by itself.
    failure_wakes: Vec<polylogue_store::cancellation::CancellationWake>,
    drained: bool,
    /// Prepares document vectors and recent transcript content.
    warm: Option<JoinHandle<()>>,
    /// Embeds prose without a vector while model calls are on.
    embedding: Option<JoinHandle<()>>,
    /// In-process callers have no enclosing server run.
    local_owner: Option<polylogue_store::ArchiveLock>,
    pub(super) worker_events: tokio::sync::watch::Sender<Option<&'static str>>,
    /// Set once by a loop run until idle, when it ends.
    idle: Arc<tokio::sync::watch::Sender<Option<RunSummary>>>,
    /// Where opening and stopping steps are reported.
    pub(crate) progress: Progress,
}

impl Runtime {
    pub(super) fn start_notices(&mut self) -> std::io::Result<()> {
        let stop = self.daemon.archive.stop().child();
        let stopped = stop.clone();
        let daemon = Arc::clone(&self.daemon);
        let worker_events = self.worker_events.clone();
        let worker = polylogue_model::spawn_named("polylogue-notices", move || {
            let _exit: crate::daemon::lifecycle::WorkerExit =
                crate::daemon::lifecycle::WorkerExit::new(
                    worker_events,
                    "signal worker terminated",
                    None,
                );
            polylogue_store::activity::keep_statements();
            let result = crate::notices::run(daemon, stopped);
            if let Err(error) = &result {
                polylogue_store::log!(error, "signal worker: {error}");
            }
            result
        })?;
        self.signals_stop = Some(stop);
        self.notice_worker = Some(worker);
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn signal_stop_for_test(&self) -> polylogue_store::cancellation::Cancellation {
        self.signals_stop
            .as_ref()
            .expect("running signal worker")
            .clone()
    }

    #[cfg(test)]
    pub(crate) fn pause_notices(&mut self) -> std::io::Result<()> {
        if let Some(stop) = self.signals_stop.take() {
            stop.cancel();
        }
        if let Some(worker) = self.notice_worker.take() {
            join_worker(worker, "signal worker")??;
        }
        Ok(())
    }

    /// Ends the live event worker, and with it the sweeps of pending messages
    /// it makes after commits, and waits for it.
    pub(crate) fn stop_live_events(&mut self) -> std::io::Result<()> {
        if let Some(stop) = self.live_events_stop.take() {
            // A closed receiver means the worker exited. Its join reports why.
            stop.send(()).ok();
        }
        match self.live_events.take() {
            Some(worker) => join_worker(worker, "live event worker").flatten(),
            None => Ok(()),
        }
    }

    /// Refuses new requests and makes the archive's stop request, before
    /// transports and workers are joined. The stop ends every read and wait
    /// in progress, the loop's pass and parsing, the signal worker and the
    /// writer's reconstructible work; writes the writer was handed, and the
    /// captured bytes in hand, still commit.
    pub fn stop_accepting(&self) {
        self.daemon.requests.refuse();
        self.daemon.archive.stop().cancel();
        self.daemon.warm.clear();
        self.daemon.reads.close();
    }

    /// A planned index handoff lets already admitted requests finish while
    /// their files and the writers that record their results are still open.
    pub(crate) fn finish_requests(&self) {
        let remaining = self.daemon.requests.wait();
        if remaining > 0 {
            polylogue_store::log!(
                warning,
                "index handoff: {remaining} requests reached the drain deadline"
            );
        }
    }

    pub(crate) fn worker_events(&self) -> tokio::sync::watch::Receiver<Option<&'static str>> {
        self.worker_events.subscribe()
    }

    /// Becomes `Some` when a loop run until idle has ended, with what it did.
    pub(crate) fn idle(&self) -> tokio::sync::watch::Receiver<Option<RunSummary>> {
        self.idle.subscribe()
    }

    /// The first continuous worker that ended unasked, as its
    /// [`WorkerExit`](crate::daemon::lifecycle::WorkerExit) reported it; slow
    /// work remains live.
    pub fn worker_failure(&self) -> Option<&'static str> {
        if self.daemon.is_stopping() {
            return None;
        }
        *self.worker_events.borrow()
    }

    pub fn shutdown(&mut self) -> std::io::Result<()> {
        if std::mem::replace(&mut self.drained, true) {
            return Ok(());
        }
        self.stop_accepting();
        let mut steps = self.progress.steps(LifecycleStage::Stopping);
        // Transports have stopped; queued requests are refused and running
        // ones end (the closed reader pool ends any still waiting for a read).
        // Work that ignores its cancellation is left behind after the bound,
        // so a stop never hangs on it.
        steps.next("waiting for running requests");
        let running = self.daemon.requests.wait();
        if running > 0 {
            polylogue_store::log!(
                warning,
                "{running} request(s) did not stop within {} s; stopping without them",
                super::state::STOP_WAIT.as_secs()
            );
        }
        // Every worker is joined; the first failure is the one reported.
        let mut failure = None;
        let mut ended = |result: std::io::Result<()>| {
            if let Err(error) = result {
                failure.get_or_insert(error);
            }
        };
        if let Some(mut worker) = self.status_worker.take() {
            steps.next("status worker");
            ended(worker.shutdown());
        }
        if self.live_events.is_some() {
            steps.next("live event worker");
            ended(self.stop_live_events());
        }
        if let Some(worker) = self.acts.take() {
            steps.next("acts worker");
            self.daemon.acts.stop_reports();
            ended(join_worker(worker, "acts worker"));
        }
        if let Some(worker) = self.notice_worker.take() {
            steps.next("signal worker");
            ended(join_worker(worker, "signal worker").flatten());
        }
        if let Some(worker) = self.engine.take() {
            steps.next("engine drain");
            ended(
                join_worker(worker, "loop thread").and_then(|(result, engine)| {
                    // Engine owns the writer. Its final acknowledgments precede close.
                    steps.next("writer drain");
                    drop(engine);
                    result
                }),
            );
        }
        // The closed reader pool ends the first one's reads, and the stop
        // request the second one's wait and request.
        for (worker, name) in [
            (self.warm.take(), "read preparation"),
            (self.embedding.take(), "embedding"),
        ] {
            if let Some(worker) = worker {
                steps.next(name);
                ended(join_worker(worker, name));
            }
        }
        self.failure_wakes.clear();
        steps.next("closing readers");
        self.daemon.reads.close();
        self.local_owner.take();
        steps.finish();
        failure.map_or(Ok(()), Err)
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        if let Err(error) = self.shutdown() {
            polylogue_store::log!(error, "shutdown: {error}");
        }
    }
}

/// Why `sinex.toml` keeps the daemon from starting: it cannot be read, or it
/// asks for a mode other than standalone. Primary mode is not built in this
/// version (`docs/primary-mode.md`); the start refuses (exit 78) and never
/// falls back to another mode.
#[derive(Debug, Clone, thiserror::Error)]
#[error("{}: {problem}; this version runs only in standalone mode (docs/primary-mode.md)", path.display())]
pub struct ModeRefused {
    pub path: std::path::PathBuf,
    pub problem: String,
}

/// Opens the archive and starts owned application workers. Startup errors
/// join any workers already started before releasing the archive lock.
/// A loop run until idle ends the runtime's work when it ends ([`Runtime::idle`]).
pub fn start(
    deployment: Arc<crate::config::Config>,
    config: Config,
    lifetime: Lifetime,
    programs: Vec<std::path::PathBuf>,
    progress: &Progress,
) -> std::io::Result<Runtime> {
    let mut lock = Archive::begin_open(&deployment.archive, deployment.price_catalog())
        .map_err(std::io::Error::other)?;
    let run = DaemonRun {
        while_used: None,
        captures: config.captures,
        lifetime,
        prepared_index: None,
    };
    let mut runtime = start_owned(
        deployment,
        config,
        &run,
        &mut progress.steps(LifecycleStage::Opening),
        &mut lock,
        None,
        programs,
    )?;
    runtime.local_owner = Some(lock);
    Ok(runtime)
}

pub(crate) fn start_owned(
    deployment: Arc<crate::config::Config>,
    config: Config,
    run: &DaemonRun,
    steps: &mut super::super::lifecycle::StageTracker,
    lock: &mut polylogue_store::ArchiveLock,
    previous_run: Option<crate::protocol::status::RunEnd>,
    programs: Vec<std::path::PathBuf>,
) -> std::io::Result<Runtime> {
    let lifetime = run.lifetime;
    let prepared_index = run.prepared_index.as_deref().map(std::ffi::OsStr::new);
    steps.next("checking archive startup settings");
    // Computing the socket protocol's identity writes its cache for this
    // binary, so a hook of the same build does not spend its short budget on it.
    let _ = crate::protocol::wire::identity();
    let worker_events = tokio::sync::watch::channel(None).0;
    let storage_events = worker_events.clone();
    let storage = polylogue_store::storage_failure::on_failure(move || {
        storage_events.send_replace(Some("the register failed a disk sync"));
    });
    let to_io = |e: &dyn std::fmt::Display| std::io::Error::other(e.to_string());
    let config = config.fit_workers_to_readers();
    let settings = config.clone();
    // The open refuses an archive recorded in another mode, so it is left
    // as it was.
    let (archive, prepared) = lock
        .open(prepared_index, |what| steps.next(what))
        .map_err(std::io::Error::other)?;
    // A writer that stops while the daemon runs leaves it unable to capture
    // or write: the daemon stops like any failed worker, and the service
    // manager starts it again from committed state.
    let writer_events = worker_events.clone();
    let writer_stopped = archive.on_writer_failure(move || {
        writer_events.send_if_modified(|event| {
            if event.is_some() {
                return false;
            }
            *event = Some("an archive writer stopped");
            true
        });
    });
    // The engine starts the archive's writers (one per archive file) and the
    // index writer.
    steps.next("starting the writers");
    let mut engine = match prepared {
        Some(prepared) => {
            steps.next("catching up and selecting the prepared index");
            Engine::open_prepared_index(config, archive.clone(), prepared)
        }
        None => Engine::new(config, archive.clone()),
    }
    .map_err(|e| to_io(&e))?;
    steps.next("opening the readers");
    let per_reader = settings
        .reader_memory_per_connection()
        .map_err(|e| to_io(&e))?;
    // Readers bound how many requests read at once: one per worker and one
    // for idle-priority work; the pool keeps one more for interactive answers.
    let readers = settings.workers + 1;
    let reads = ReadPool::with_budget(&archive, readers, per_reader * readers as u64)
        .map_err(|e| to_io(&e))?;
    let (tx, rx) = crossbeam_channel::unbounded();
    let (act_reports, act_reports_received) = channel();
    // The loop's first pass starts as soon as it runs.
    let status = Arc::new(SharedLoopStatus::new(LoopStatus {
        busy: true,
        ..LoopStatus::default()
    }));
    let mail = crate::mailbox::dir(&deployment.paths, &archive.root);
    let hosts = crate::hosting::dir(&deployment.paths, &archive.root);
    let spool = settings.spool_dir(polylogue_sources::hook_spool::ORIGIN);
    let warm = crate::daemon::daemon_cache::DaemonCache::new(&archive, settings.clock.clone());
    let daemon = Arc::new(Daemon {
        clock: settings.clock.clone(),
        config: deployment,
        archive,
        previous_run,
        reads,
        requests: Default::default(),
        callers: crate::hook::open_calls::OpenCalls::new(spool.clone()),
        warm,
        status_snapshot: Default::default(),
        extensions: Default::default(),
        live_spool: Default::default(),
        advisories: crate::advisory::Cooldowns::default(),
        acts: crate::live_acts::LiveActs::new(
            mail,
            hosts,
            spool.clone(),
            polylogue_sources::origin::by_name("codex")
                .map(|origin| {
                    settings
                        .root(origin.root)
                        .join("app-server-control/app-server-control.sock")
                })
                .unwrap_or_default(),
            polylogue_sources::origin::by_name("claude-code")
                .map(|origin| settings.root(origin.root).join("sessions"))
                .unwrap_or_default(),
            programs,
            act_reports,
        ),
        serving_writer: engine.serving_writer(),
        loop_tx: Mutex::new(tx.clone()),
        wants: Default::default(),
        status: Arc::clone(&status),
        captures_sources: settings.captures,
        started: Instant::now(),
        state_dir: settings.state_dir(),
        notice_rules: Mutex::new(None),
        web: crate::web::Listening::default(),
        web_waiting: Mutex::default(),
    });
    let acts_worker = {
        let daemon = Arc::clone(&daemon);
        let worker_events = worker_events.clone();
        polylogue_model::spawn_named("polylogue-acts", move || {
            let _exit: crate::daemon::lifecycle::WorkerExit =
                crate::daemon::lifecycle::WorkerExit::new(
                    worker_events,
                    "acts worker terminated",
                    None,
                );
            polylogue_store::activity::keep_statements();
            acts::run_reports(daemon, act_reports_received)
        })?
    };
    let mut runtime = Runtime {
        daemon,
        signals_stop: None,
        notice_worker: None,
        live_events_stop: None,
        live_events: None,
        acts: Some(acts_worker),
        status_worker: None,
        engine: None,
        failure_wakes: vec![storage, writer_stopped],
        drained: false,
        warm: None,
        embedding: None,
        local_owner: None,
        worker_events,
        idle: Arc::new(tokio::sync::watch::channel(None).0),
        progress: steps.progress().clone(),
    };
    if !runtime.daemon.archive.write_hold().held() {
        steps.next("reattaching hosted sessions");
        resume_acts(&runtime.daemon);
    }
    steps.next("starting the status worker");
    runtime.status_worker = Some(crate::daemon::scope::StatusWorker::start(
        Arc::clone(&runtime.daemon),
        runtime.daemon.writer().content_and_authored_commits(),
        runtime.worker_events.clone(),
    )?);
    steps.next("starting the loop");
    let (ready, wait) = sync_channel(1);
    let worker_events = runtime.worker_events.clone();
    let idle = Arc::clone(&runtime.idle);
    runtime.engine = Some(polylogue_model::spawn_named("polylogue-loop", move || {
        let expected = Arc::new(AtomicBool::new(false));
        let _exit: crate::daemon::lifecycle::WorkerExit = crate::daemon::lifecycle::WorkerExit::new(
            worker_events,
            "engine worker terminated",
            Some(Arc::clone(&expected)),
        );
        let started = ready.clone();
        let result = engine.run(tx, rx, &status, lifetime, || {
            // The owner can abandon startup and join the engine during shutdown.
            started.send(Ok(())).ok();
        });
        let result = match result {
            Ok(summary) => {
                // Stopping a service loop is the runtime's own shutdown;
                // an idle loop's end is the run's end.
                if lifetime == Lifetime::UntilIdle {
                    expected.store(true, Ordering::Release);
                    idle.send_replace(Some(summary));
                }
                Ok(())
            }
            Err(error) => {
                // Once ready, the join below the startup boundary owns this error.
                ready.try_send(Err(error.to_string())).ok();
                Err(std::io::Error::other(error.to_string()))
            }
        };
        // Keep the writer alive until Runtime has joined the outcome producers.
        (result, engine)
    })?);
    wait.recv()
        .map_err(|std::sync::mpsc::RecvError| {
            std::io::Error::other("loop thread exited during startup")
        })?
        .map_err(std::io::Error::other)?;
    steps.next("starting the signal and live event workers");
    runtime.start_notices()?;
    let (stop, stopped) = channel();
    runtime.live_events_stop = Some(stop);
    let daemon = Arc::clone(&runtime.daemon);
    let worker_events = runtime.worker_events.clone();
    let paths = crate::live_events::Paths {
        spool,
        record: settings.captures,
        claude_sessions: runtime.daemon.acts.claude_sessions(),
        codex_socket: runtime.daemon.acts.codex(),
        codex_reach: runtime.daemon.acts.codex_reach(),
    };
    let clock = settings.clock.clone();
    runtime.live_events = Some(polylogue_model::spawn_named("polylogue-live", move || {
        let _exit: crate::daemon::lifecycle::WorkerExit = crate::daemon::lifecycle::WorkerExit::new(
            worker_events,
            "live event worker terminated",
            None,
        );
        polylogue_store::activity::keep_statements();
        crate::live_events::run(daemon, paths, clock, stopped)
    })?);
    let daemon = Arc::clone(&runtime.daemon);
    runtime.warm = Some(polylogue_model::spawn_named("polylogue-warm", move || {
        polylogue_store::activity::keep_statements();
        prepare_reads(&daemon)
    })?);
    if runtime.daemon.config.embeds_in_background {
        let daemon = Arc::clone(&runtime.daemon);
        runtime.embedding = Some(polylogue_model::spawn_named(
            "polylogue-embed",
            move || {
                polylogue_store::activity::keep_statements();
                crate::daemon::embedding::run(&daemon)
            },
        )?);
    }
    Ok(runtime)
}

/// What a start does about live sessions before it takes requests. While
/// authored writes are held it waits for the action that accepts them.
pub(super) fn resume_acts(daemon: &Daemon) {
    // Hosted sessions outlive a daemon restart: their hosts, or Codex's
    // app-server, kept them running; connect to each again.
    acts::recover_host_submissions(daemon);
    // Messages and notices left pending raise their sessions' mailbox flags;
    // the index has not caught up yet, so none is closed before the live
    // worker's sweep after the catch-up.
    acts::finish_ended(daemon, daemon.config.requests.now().unix_ms(), true);
}

/// Loads the vectors in use, then keeps the resident set filled.
fn prepare_reads(daemon: &Daemon) {
    if let Ok(reader) = daemon.reads.reader()
        && let Ok(settings) = reader.settings_snapshot(daemon.config.requests.machine())
        && let Ok(Some(provider)) = crate::embeddings::Provider::from_settings(
            &settings,
            &daemon.config.embedding_credentials,
        )
    {
        // Loading is speculative. A read that needs these vectors checks its own snapshot.
        daemon.warm.vectors(&reader, &provider).ok();
    }
    crate::daemon::resident::run(daemon);
}
