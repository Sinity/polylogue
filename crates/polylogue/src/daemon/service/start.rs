//! Opening the archive and owning application workers.
use super::{Daemon, acts};
use crate::daemon::lifecycle::{LifecycleStage, Progress};
use polylogue_engine::{Config, Engine, Lifetime, LoopStatus, RunSummary, SharedLoopStatus};
use polylogue_store::{Archive, ReadPool};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

/// Owns the application workers and writer lock. Transports must stop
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
    scope: Option<crate::daemon::scope::ScopeWorker>,
    pub(super) engine: Option<JoinHandle<(std::io::Result<()>, Engine)>>,
    storage: Option<(polylogue_store::cancellation::Cancellation, JoinHandle<()>)>,
    /// Prepares document vectors and recent transcript content.
    warm: Option<JoinHandle<()>>,
    /// Embeds prose without a vector while model calls are on.
    embedding: Option<JoinHandle<()>>,
    lock: Option<polylogue_store::ArchiveLock>,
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
            let _exit = crate::daemon::lifecycle::WorkerExit::new(
                worker_events,
                "signal worker terminated",
                None,
            );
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
            worker
                .join()
                .map_err(|_| std::io::Error::other("signal worker panicked"))??;
        }
        Ok(())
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
        self.daemon.requests.refuse();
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
        // Releasing the archive lock completes shutdown, including when
        // a worker failed during the drain. Drop has no work to repeat.
        if self.lock.is_none() {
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
        let mut failure = None;
        if let Some(scope) = self.scope.as_mut() {
            steps.next("scope worker");
            if let Err(error) = scope.shutdown() {
                failure.get_or_insert(error);
            }
        }
        self.scope.take();
        if let Some(stop) = self.live_events_stop.take() {
            let _ = stop.send(());
        }
        if let Some(worker) = self.live_events.take() {
            steps.next("live event worker");
            let result = worker
                .join()
                .unwrap_or_else(|_| Err(std::io::Error::other("live event worker panicked")));
            if let Err(error) = result {
                failure.get_or_insert(error);
            }
        }
        if let Some(worker) = self.acts.take() {
            steps.next("acts worker");
            self.daemon.acts.stop_reports();
            if worker.join().is_err() {
                failure.get_or_insert_with(|| std::io::Error::other("acts worker panicked"));
            }
        }
        if let Some(notice_worker) = self.notice_worker.take() {
            steps.next("signal worker");
            let result = notice_worker
                .join()
                .unwrap_or_else(|_| Err(std::io::Error::other("signal worker panicked")));
            if let Err(error) = result {
                failure.get_or_insert(error);
            }
        }
        if let Some(engine) = self.engine.take() {
            steps.next("engine drain");
            match engine.join() {
                Ok((result, engine)) => {
                    if let Err(error) = result {
                        failure.get_or_insert(error);
                    }
                    // Engine owns the writer. Its final acknowledgments precede close.
                    steps.next("writer drain");
                    drop(engine);
                }
                Err(_) => {
                    failure.get_or_insert_with(|| std::io::Error::other("loop thread panicked"));
                }
            }
        }
        if let Some(warm) = self.warm.take() {
            // The closed reader pool ends its reads.
            steps.next("read preparation");
            if warm.join().is_err() {
                failure.get_or_insert_with(|| std::io::Error::other("read preparation panicked"));
            }
        }
        if let Some(embedding) = self.embedding.take() {
            // The stop request ends its wait and its request.
            steps.next("embedding");
            if embedding.join().is_err() {
                failure.get_or_insert_with(|| std::io::Error::other("embedding panicked"));
            }
        }
        if let Some((stop, watcher)) = self.storage.take() {
            // A write already handed over can fail its sync during the drain.
            steps.next("storage watcher");
            stop.cancel();
            if watcher.join().is_err() {
                failure.get_or_insert_with(|| std::io::Error::other("storage watcher panicked"));
            }
        }
        steps.next("closing readers and releasing the archive lock");
        self.daemon.reads.close();
        self.lock.take();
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
    progress: &Progress,
) -> std::io::Result<Runtime> {
    start_with_prepared_index(deployment, config, lifetime, progress, None)
}

pub(crate) fn start_with_prepared_index(
    deployment: Arc<crate::config::Config>,
    config: Config,
    lifetime: Lifetime,
    progress: &Progress,
    prepared_index: Option<&std::ffi::OsStr>,
) -> std::io::Result<Runtime> {
    let mut steps = progress.steps(LifecycleStage::Opening);
    steps.next("checking archive startup settings");
    let root = deployment.archive.as_path();
    let to_io = |e: &dyn std::fmt::Display| std::io::Error::other(e.to_string());
    let budget = config.memory_budget;
    let config = config.with_memory_budget(budget);
    let settings = config.clone();
    // The open refuses an archive recorded in another mode, so it is left
    // as it was.
    let (archive, lock, prepared) = Archive::open_with_prepared_index(
        root,
        prepared_index,
        deployment.price_catalog(),
        |what| steps.next(what),
    )
    .map_err(std::io::Error::other)?;
    let archive = archive.with_memory_budget(settings.memory_budget);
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
    let writes = engine.writer();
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
    let warm = crate::daemon::daemon_cache::DaemonCache::new(&archive, settings.clock.clone());
    let daemon = Arc::new(Daemon {
        clock: settings.clock.clone(),
        config: deployment,
        archive,
        reads,
        requests: Default::default(),
        callers: crate::hook::open_calls::OpenCalls::new(
            settings.spool_dir(polylogue_sources::hook_spool::ORIGIN),
        ),
        warm,
        scope: crate::daemon::scope::SharedSessionsByDirectory::default(),
        status_snapshot: Default::default(),
        live_spool: Default::default(),
        advisories: crate::advisory::Cooldowns::default(),
        acts: crate::live_acts::LiveActs::new(
            mail,
            hosts,
            settings.spool_dir(polylogue_sources::hook_spool::ORIGIN),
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
            act_reports,
        ),
        serving_writer: Arc::new(std::sync::RwLock::new(writes)),
        loop_tx: Mutex::new(tx.clone()),
        status: Arc::clone(&status),
        captures_sources: settings.captures,
        started: Instant::now(),
        state_dir: settings.state_dir(),
        notice_rules: Mutex::new(serde_json::Value::Null),
        web: crate::web::Listening::default(),
        web_waiting: Mutex::default(),
        idle_gate: crate::daemon::idle::IdleGate::default(),
    });
    let worker_events = tokio::sync::watch::channel(None).0;
    let acts_worker = {
        let daemon = Arc::clone(&daemon);
        let worker_events = worker_events.clone();
        polylogue_model::spawn_named("polylogue-acts", move || {
            let _exit = crate::daemon::lifecycle::WorkerExit::new(
                worker_events,
                "acts worker terminated",
                None,
            );
            acts::run_reports(daemon, act_reports_received)
        })?
    };
    // Hosted sessions outlive a daemon restart: their hosts, or Codex's
    // app-server, kept them running; connect to each again.
    steps.next("reattaching hosted sessions");
    acts::recover_host_submissions(&daemon);
    // Messages and notices left pending raise their sessions' mailbox flags;
    // the index has not caught up yet, so none is closed before the live
    // worker's sweep after the catch-up.
    acts::finish_ended(&daemon, daemon.config.requests.now().unix_ms(), true);
    let mut runtime = Runtime {
        daemon,
        signals_stop: None,
        notice_worker: None,
        live_events_stop: None,
        live_events: None,
        acts: Some(acts_worker),
        scope: None,
        engine: None,
        storage: None,
        warm: None,
        embedding: None,
        lock: Some(lock),
        worker_events,
        idle: Arc::new(tokio::sync::watch::channel(None).0),
        progress: progress.clone(),
    };
    steps.next("starting the scope worker");
    runtime.scope = Some(crate::daemon::scope::ScopeWorker::start(
        Arc::clone(&runtime.daemon),
        Some(runtime.daemon.writer().content_and_authored_commits()),
        runtime.worker_events.clone(),
    )?);
    // A failed register sync stops the writer; the daemon then stops too,
    // with its storage exit code.
    let storage_events = runtime.worker_events.clone();
    let storage_stop = polylogue_store::cancellation::Cancellation::default();
    let stopped = storage_stop.clone();
    let storage = polylogue_model::spawn_named("polylogue-storage", move || {
        if polylogue_store::storage_failure::wait(&stopped).is_some() {
            storage_events.send_replace(Some("the register failed a disk sync"));
        }
    })?;
    runtime.storage = Some((storage_stop, storage));
    steps.next("starting the loop");
    let (ready, wait) = sync_channel(1);
    let worker_events = runtime.worker_events.clone();
    let idle = Arc::clone(&runtime.idle);
    runtime.engine = Some(polylogue_model::spawn_named("polylogue-loop", move || {
        let expected = Arc::new(AtomicBool::new(false));
        let _exit = crate::daemon::lifecycle::WorkerExit::new(
            worker_events,
            "engine worker terminated",
            Some(Arc::clone(&expected)),
        );
        let started = ready.clone();
        let result = engine.run(tx, rx, &status, lifetime, || {
            let _ = started.send(Ok(()));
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
                let _ = ready.try_send(Err(error.to_string()));
                Err(std::io::Error::other(error.to_string()))
            }
        };
        // Keep the writer alive until Runtime has joined the outcome producers.
        (result, engine)
    })?);
    wait.recv()
        .map_err(|_| std::io::Error::other("loop thread exited during startup"))?
        .map_err(std::io::Error::other)?;
    steps.next("starting the signal and live event workers");
    runtime.start_notices()?;
    let (stop, stopped) = channel();
    runtime.live_events_stop = Some(stop);
    let daemon = Arc::clone(&runtime.daemon);
    let worker_events = runtime.worker_events.clone();
    let paths = crate::live_events::Paths {
        spool: settings.spool_dir(polylogue_sources::hook_spool::ORIGIN),
        record: settings.captures,
        claude_sessions: runtime.daemon.acts.claude_sessions(),
        codex_socket: runtime.daemon.acts.codex(),
        codex_reach: runtime.daemon.acts.codex_reach(),
    };
    let clock = settings.clock.clone();
    runtime.live_events = Some(polylogue_model::spawn_named("polylogue-live", move || {
        let _exit = crate::daemon::lifecycle::WorkerExit::new(
            worker_events,
            "live event worker terminated",
            None,
        );
        crate::live_events::run(daemon, paths, clock, stopped)
    })?);
    let daemon = Arc::clone(&runtime.daemon);
    runtime.warm = Some(polylogue_model::spawn_named("polylogue-warm", move || {
        prepare_reads(&daemon)
    })?);
    if runtime.daemon.config.embeds_in_background {
        let daemon = Arc::clone(&runtime.daemon);
        runtime.embedding = Some(polylogue_model::spawn_named(
            "polylogue-embed",
            move || crate::daemon::embedding::run(&daemon),
        )?);
    }
    Ok(runtime)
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
        let _ = daemon.warm.vectors(&reader, &provider);
    }
    crate::daemon::resident::run(daemon);
}
