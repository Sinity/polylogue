//! OS signals and service supervision around the daemon runtime.
use super::{phase::Phase, server::Server, service::Runtime};
use crate::config::{EnvSnapshot, Error};
use polylogue_model::LockExt as _;
#[cfg(target_os = "linux")]
use std::os::linux::net::SocketAddrExt;
use std::{
    ffi::OsStr,
    future::pending,
    io,
    os::unix::{
        ffi::OsStrExt,
        net::{SocketAddr, UnixDatagram},
    },
    path::Path,
    sync::{Arc, mpsc},
    thread::JoinHandle,
    time::{Duration, Instant},
};
use tokio::{
    signal::unix::{SignalKind, signal},
    sync::{oneshot, watch},
};

/// The panic hook records the payload. Report the failed worker to the
/// supervisor without including arbitrary panic data in a client response.
pub(super) fn join_worker<T>(worker: JoinHandle<T>, name: &str) -> io::Result<T> {
    match worker.join() {
        Ok(result) => Ok(result),
        Err(_) => Err(io::Error::other(format!("{name} panicked"))),
    }
}

/// Reports termination even while unwinding; joins keep the result.
/// A worker that may finish on its own marks its expected return.
pub(crate) struct WorkerExit {
    events: tokio::sync::watch::Sender<Option<&'static str>>,
    name: &'static str,
    expected: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}
impl WorkerExit {
    pub(crate) fn new(
        events: tokio::sync::watch::Sender<Option<&'static str>>,
        name: &'static str,
        expected: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    ) -> Self {
        Self {
            events,
            name,
            expected,
        }
    }
}
impl Drop for WorkerExit {
    fn drop(&mut self) {
        if self
            .expected
            .as_ref()
            .is_some_and(|expected| expected.load(std::sync::atomic::Ordering::Acquire))
        {
            return;
        }
        self.events.send_if_modified(|event| {
            if event.is_some() {
                return false;
            }
            *event = Some(self.name);
            true
        });
    }
}

/// Service-manager inputs captured with the binary's other environment inputs.
#[derive(Debug, Clone)]
pub(crate) struct Inputs {
    notify: Option<SocketAddr>,
    watchdog: Option<Duration>,
}
impl Inputs {
    pub(crate) fn from_environment(env: &EnvSnapshot, pid: u32) -> Result<Self, Error> {
        let notify = env
            .get_os("NOTIFY_SOCKET")
            .filter(|value| !value.is_empty())
            .map(notification_address)
            .transpose()
            .map_err(|error| Error::Invalid(format!("NOTIFY_SOCKET: {error}")))?;
        // Name the required format without echoing environment values.
        let watchdog = env
            .text("WATCHDOG_USEC")?
            .map(|value| {
                value.parse::<u64>().map_err(|error| match error.kind() {
                    std::num::IntErrorKind::PosOverflow => {
                        Error::Invalid(format!("WATCHDOG_USEC exceeds {}", u64::MAX))
                    }
                    _ => Error::Invalid("WATCHDOG_USEC must be an unsigned integer".into()),
                })
            })
            .transpose()?;
        let watchdog_owner = env
            .text("WATCHDOG_PID")?
            .map(|value| {
                value.parse::<u32>().map_err(|error| match error.kind() {
                    std::num::IntErrorKind::PosOverflow => {
                        Error::Invalid(format!("WATCHDOG_PID exceeds {}", u32::MAX))
                    }
                    _ => Error::Invalid("WATCHDOG_PID must be a process ID".into()),
                })
            })
            .transpose()?;
        let watchdog = watchdog
            .filter(|value| *value > 0)
            .filter(|_| watchdog_owner.is_none_or(|owner| owner == pid));
        if watchdog.is_some() && notify.is_none() {
            return Err(Error::Invalid(
                "WATCHDOG_USEC requires NOTIFY_SOCKET".into(),
            ));
        }
        Ok(Self {
            notify,
            watchdog: watchdog.map(Duration::from_micros),
        })
    }
}

fn notification_address(value: &OsStr) -> io::Result<SocketAddr> {
    let bytes = value.as_bytes();
    if let Some(name) = bytes.strip_prefix(b"@") {
        if name.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "abstract socket name is empty",
            ));
        }
        #[cfg(target_os = "linux")]
        {
            SocketAddr::from_abstract_name(name)
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "abstract notification sockets require Linux",
            ))
        }
    } else if Path::new(value).is_absolute() {
        SocketAddr::from_pathname(Path::new(value))
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "socket path must be absolute or abstract",
        ))
    }
}

struct Notifications {
    socket: UnixDatagram,
    address: SocketAddr,
}
impl Notifications {
    fn new(address: SocketAddr) -> io::Result<Self> {
        let socket = UnixDatagram::unbound()?;
        socket.set_nonblocking(true)?;
        Ok(Self { socket, address })
    }
    fn send(&self, message: &[u8]) -> io::Result<()> {
        let sent = self.socket.send_to_addr(message, &self.address)?;
        if sent != message.len() {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "incomplete service notification",
            ));
        }
        Ok(())
    }
    /// Sends a status report. Readiness and the watchdog are the sends whose
    /// failure stops the daemon; a lost report is replaced by the next.
    fn report(&self, message: &str) {
        self.send(message.as_bytes()).ok();
    }
}

/// How often the supervisor reports a step in progress, and how long a step
/// runs before each report names it in the journal.
const REPORT_EVERY: Duration = Duration::from_secs(10);
/// How long the service manager waits for the next report while the daemon
/// opens: a long open (a large index to open, many sources to watch) keeps
/// extending the start timeout, and a process that stops reporting fails it.
const OPEN_EXTENSION: Duration = Duration::from_secs(60);

/// Opening or stopping, the two stages whose inner stages are reported.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LifecycleStage {
    Opening,
    Stopping,
}
impl LifecycleStage {
    fn name(self) -> &'static str {
        match self {
            Self::Opening => polylogue_store::activity::names::OPENING,
            Self::Stopping => polylogue_store::activity::names::STOPPING,
        }
    }
    fn title(self) -> &'static str {
        match self {
            Self::Opening => "Opening",
            Self::Stopping => "Stopping",
        }
    }
}

#[derive(Debug)]
struct StageInProgress {
    phase: LifecycleStage,
    what: &'static str,
    since: Instant,
}

/// The step the daemon is in while it opens or stops. The thread doing the
/// work sets it ([`StageTracker`]); the supervisor reports it to the service
/// manager and, while a step runs long, to the journal.
#[derive(Clone)]
pub(crate) struct Progress(
    Arc<watch::Sender<Option<Arc<StageInProgress>>>>,
    Arc<std::sync::Mutex<Option<std::path::PathBuf>>>,
);
impl Default for Progress {
    fn default() -> Self {
        Self(Arc::new(watch::channel(None).0), Arc::default())
    }
}
impl Progress {
    /// Bind only the owned part of startup to this run's report.
    pub(super) fn reporting(&self, path: std::path::PathBuf) -> Self {
        Self(self.0.clone(), Arc::new(std::sync::Mutex::new(Some(path))))
    }

    pub(super) fn publish(&self, phase: Phase) {
        if let Some(path) = self.1.locked().as_ref()
            && let Err(error) = super::phase::publish(path, phase)
        {
            polylogue_store::log!(
                warning,
                "publish the daemon's phase at {}: {error}",
                path.display()
            );
        }
    }

    /// Serialize with in-flight updates, then revoke every progress clone.
    pub(super) fn close(&self, outcome: Option<Phase>) {
        let path = self.1.locked().take();
        if let (Some(path), Some(phase)) = (path, outcome)
            && let Err(error) = super::phase::publish(&path, phase)
        {
            polylogue_store::log!(
                error,
                "record the daemon's outcome at {}: {error}",
                path.display()
            );
        }
    }

    pub(crate) fn steps(&self, phase: LifecycleStage) -> StageTracker {
        self.track(
            phase,
            polylogue_store::activity::StageHandle::start(phase.name()),
        )
    }

    /// Keep normal start and stop timings out of an embedded client's output.
    pub(super) fn embedded_steps(&self, phase: LifecycleStage) -> StageTracker {
        self.track(
            phase,
            polylogue_store::activity::StageHandle::start_recurring(phase.name()),
        )
    }

    fn track(
        &self,
        phase: LifecycleStage,
        stage: polylogue_store::activity::StageHandle,
    ) -> StageTracker {
        StageTracker {
            progress: self.clone(),
            phase,
            stage,
            current: None,
        }
    }
    fn subscribe(&self) -> watch::Receiver<Option<Arc<StageInProgress>>> {
        self.0.subscribe()
    }
}

/// One stage's inner stages on the thread running them, in the stage
/// record (`status.work`; each one's end is logged with its duration as
/// `opening: starting the writer took 0.412 s`); the inner stage is also
/// what `status` shows the thread doing.
pub(crate) struct StageTracker {
    progress: Progress,
    phase: LifecycleStage,
    stage: polylogue_store::activity::StageHandle,
    current: Option<TrackedStep>,
}

struct TrackedStep {
    published: Arc<StageInProgress>,
    stage: polylogue_store::activity::StageHandle,
    _doing: polylogue_store::activity::ActivityGuard,
}

impl StageTracker {
    pub(super) fn progress(&self) -> &Progress {
        &self.progress
    }
    /// Ends the step in progress and starts `what`.
    pub(crate) fn next(&mut self, what: &'static str) {
        self.finish();
        let step = TrackedStep {
            published: Arc::new(StageInProgress {
                phase: self.phase,
                what,
                since: Instant::now(),
            }),
            stage: self.stage.child(what),
            _doing: polylogue_store::activity::doing(what),
        };
        self.progress
            .0
            .send_replace(Some(Arc::clone(&step.published)));
        self.progress.publish(match self.phase {
            LifecycleStage::Opening => Phase::Opening { step: what.into() },
            LifecycleStage::Stopping => Phase::Stopping { step: what.into() },
        });
        self.current = Some(step);
    }
    /// Ends the step in progress; its stage logs its time.
    pub(crate) fn finish(&mut self) {
        if let Some(step) = self.current.take() {
            self.progress.0.send_if_modified(|published| {
                if !published
                    .as_ref()
                    .is_some_and(|current| Arc::ptr_eq(current, &step.published))
                {
                    return false;
                }
                *published = None;
                true
            });
            step.stage.finish();
        }
    }
}
impl Drop for StageTracker {
    fn drop(&mut self) {
        self.finish();
    }
}

/// Every duration the lifecycle logs, in one format.
fn seconds(value: f64) -> String {
    format!("{value:.3} s")
}

/// The journal line for a step that has run at least [`REPORT_EVERY`]:
/// the step, how long it has run, and what every busy thread is doing,
/// which names what the step waits on.
fn slow_stage(
    step: &StageInProgress,
    now: Instant,
    threads: &[polylogue_store::activity::Thread],
) -> Option<String> {
    let elapsed = now.saturating_duration_since(step.since);
    if elapsed < REPORT_EVERY {
        return None;
    }
    let mut line = format!(
        "{}: still {} after {}",
        step.phase.name(),
        step.what,
        seconds(elapsed.as_secs_f64())
    );
    let busy: Vec<String> = threads.iter().map(thread_activity).collect();
    if busy.is_empty() {
        line.push_str("; no thread reports what it is doing");
    } else {
        line.push_str("; waiting on ");
        line.push_str(&busy.join("; "));
    }
    Some(line)
}

fn thread_activity(thread: &polylogue_store::activity::Thread) -> String {
    let mut text = format!("{}:", thread.name);
    if !thread.doing.is_empty() {
        let doing: Vec<String> = thread
            .doing
            .iter()
            .map(|work| match &work.subject {
                Some(subject) => format!("{} ({subject})", work.what),
                None => work.what.clone(),
            })
            .collect();
        text.push_str(&format!(
            " {} for {}",
            doing.join(" > "),
            seconds(thread.doing[0].seconds)
        ));
        if let Some(idle) = thread.seconds_since_progress {
            text.push_str(&format!(", last progress {} ago", seconds(idle)));
        }
    }
    for statement in &thread.statements {
        text.push_str(&format!(
            ", running `{}` on the {} for {}",
            statement.sql,
            statement.connection,
            seconds(statement.seconds)
        ));
    }
    text
}

/// What the service manager shows as the unit's status: the phase and step.
fn step_status(step: &StageInProgress) -> String {
    format!("STATUS={}: {}", step.phase.title(), step.what)
}

/// What the service manager shows while the daemon serves: `Serving`, and
/// the headline of `status` while work runs (docs/operations.md, Stages).
fn serving_status(daemon: &super::service::Daemon) -> String {
    match super::service::headline(daemon) {
        Some(headline) => format!("STATUS=Serving; {headline}"),
        None => "STATUS=Serving".into(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Signal {
    Terminate,
    Interrupt,
    Handoff,
}
impl Signal {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Terminate => "SIGTERM",
            Self::Interrupt => "SIGINT",
            Self::Handoff => "SIGUSR2",
        }
    }
    fn number(self) -> i32 {
        match self {
            Self::Terminate => libc::SIGTERM,
            Self::Interrupt => libc::SIGINT,
            Self::Handoff => libc::SIGUSR2,
        }
    }
}
struct Signals {
    terminate: tokio::signal::unix::Signal,
    interrupt: tokio::signal::unix::Signal,
    handoff: tokio::signal::unix::Signal,
}
impl Signals {
    fn new() -> io::Result<Self> {
        Ok(Self {
            terminate: signal(SignalKind::terminate())?,
            interrupt: signal(SignalKind::interrupt())?,
            handoff: signal(SignalKind::user_defined2())?,
        })
    }
    async fn next(&mut self) -> io::Result<Signal> {
        let (received, kind) = tokio::select! {
            received = self.terminate.recv() => (received, Signal::Terminate),
            received = self.interrupt.recv() => (received, Signal::Interrupt),
            received = self.handoff.recv() => (received, Signal::Handoff),
        };
        received
            .map(|()| kind)
            .ok_or_else(|| io::Error::other("OS signal stream closed"))
    }
}

// Field order preserves transport-before-runtime cleanup on a startup error or panic.
struct StartedServers {
    socket: Server,
    web: Option<crate::web::Reader>,
    runtime: Runtime,
}

/// Installs signal handling before startup can block. The independent supervisor
/// remains responsive while startup and graceful draining run on other threads.
pub(crate) struct Supervisor {
    pub(crate) opening_stop: polylogue_store::cancellation::Cancellation,
    started: Option<oneshot::Sender<StartedServers>>,
    thread: Option<JoinHandle<io::Result<()>>>,
    progress: Progress,
}
impl Supervisor {
    pub(crate) fn start(inputs: &Inputs) -> io::Result<Self> {
        let inputs = inputs.clone();
        let progress = Progress::default();
        let reported = progress.clone();
        let opening_stop = polylogue_store::cancellation::Cancellation::default();
        let interrupted = opening_stop.clone();
        let (started, receive) = oneshot::channel();
        let (ready, ready_receiver) = mpsc::sync_channel(1);
        let thread = polylogue_model::spawn_named("polylogue-lifecycle", move || {
            let prepared = (|| {
                let executor = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()?;
                let signals = {
                    let _entered: tokio::runtime::EnterGuard<'_> = executor.enter();
                    Signals::new()?
                };
                let notifications = inputs.notify.map(Notifications::new).transpose()?;
                Ok::<_, io::Error>((executor, signals, notifications))
            })();
            match prepared {
                Ok((executor, signals, notifications)) => {
                    if ready.send(Ok(())).is_err() {
                        return Ok(());
                    }
                    let result = executor.block_on(supervise(
                        receive,
                        interrupted,
                        signals,
                        notifications,
                        inputs.watchdog,
                        reported,
                    ));
                    // Supervision joins the drain. A cancelled probe or
                    // headline read cannot send anything after monitor
                    // returns, and must not hold shutdown on a busy lock.
                    executor.shutdown_background();
                    result
                }
                Err(error) => match ready.send(Err(error)) {
                    Ok(()) => Ok(()),
                    Err(mpsc::SendError(result)) => result,
                },
            }
        })?;
        match ready_receiver.recv() {
            Ok(Ok(())) => Ok(Self {
                started: Some(started),
                opening_stop,
                thread: Some(thread),
                progress,
            }),
            result => {
                drop(started);
                join_worker(thread, "signal supervisor")??;
                match result {
                    Ok(Err(error)) => Err(error),
                    _ => Err(io::Error::other("signal supervisor did not start")),
                }
            }
        }
    }
    /// Where the opening and stopping steps are set for this supervisor to report.
    pub(crate) fn progress(&self) -> &Progress {
        &self.progress
    }
    pub(crate) fn run(
        mut self,
        runtime: Runtime,
        socket: Server,
        web: Option<crate::web::Reader>,
    ) -> io::Result<()> {
        let started = StartedServers {
            socket,
            web,
            runtime,
        };
        if self
            .started
            .take()
            .is_none_or(|sender| sender.send(started).is_err())
        {
            return Err(io::Error::other(
                "signal supervisor stopped during daemon startup",
            ));
        }
        self.join()
    }
    pub(crate) fn join(&mut self) -> io::Result<()> {
        self.started.take();
        self.thread
            .take()
            .map_or(Ok(()), |thread| join_worker(thread, "signal supervisor")?)
    }
}
impl Drop for Supervisor {
    fn drop(&mut self) {
        if let Err(error) = self.join() {
            polylogue_store::log!(error, "lifecycle: {error}");
        }
    }
}

enum Stop {
    Signal(Signal),
    Listener,
    /// A loop run until idle has no work left.
    Idle,
    Failed(io::Error),
}

async fn supervise(
    mut receive: oneshot::Receiver<StartedServers>,
    opening_stop: polylogue_store::cancellation::Cancellation,
    mut signals: Signals,
    notifications: Option<Notifications>,
    watchdog: Option<Duration>,
    progress: Progress,
) -> io::Result<()> {
    let mut steps = progress.subscribe();
    // The start timeout is extended before the first step is reported:
    // sent here, ahead of the loop, so no race between two ready branches
    // decides the order. The interval then extends it once a period.
    if let Some(notifications) = &notifications {
        notifications.report(&format!(
            "EXTEND_TIMEOUT_USEC={}",
            OPEN_EXTENSION.as_micros()
        ));
    }
    let mut reports =
        tokio::time::interval_at(tokio::time::Instant::now() + REPORT_EVERY, REPORT_EVERY);
    reports.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut first_signal = None;
    let mut app = loop {
        tokio::select! { biased;
            signal = signals.next() => {
                let signal = signal?;
                if first_signal.is_some() { end_at_once(signal, &steps); }
                polylogue_store::log!(info, "stopping on {}", signal.name());
                first_signal = Some(signal);
                opening_stop.cancel();
            }
            started = &mut receive => match started { Ok(started) => break started, Err(_) => return Ok(()) },
            _ = reports.tick() => {
                if let Some(notifications) = &notifications {
                    notifications.report(&format!("EXTEND_TIMEOUT_USEC={}", OPEN_EXTENSION.as_micros()));
                }
                log_slow_stage(LifecycleStage::Opening, &steps);
            }
            _ = steps.changed() => report_stage(notifications.as_ref(), LifecycleStage::Opening, &mut steps),
        }
    };
    let stop = match app.socket.take_listener_stopped() {
        Err(error) => Stop::Failed(error),
        Ok(mut listener_ended) => {
            if let Some(signal) = first_signal {
                Stop::Signal(signal)
            } else {
                monitor(
                    &app,
                    &mut signals,
                    &mut listener_ended,
                    notifications.as_ref(),
                    watchdog,
                )
                .await
            }
        }
    };
    if let Stop::Idle = &stop {
        polylogue_store::log!(info, "the loop is idle; stopping");
    }
    if let Stop::Signal(signal) = &stop {
        if first_signal.is_none() {
            polylogue_store::log!(info, "stopping on {}", signal.name());
        }
        first_signal = Some(*signal);
    }
    if let Some(notifications) = &notifications {
        if let Err(error) = notifications.send(b"STOPPING=1") {
            polylogue_store::log!(error, "service stopping notification: {error}");
        }
        notifications.report("STATUS=Stopping");
    }
    // An opening step reported after startup ended is not a stopping step.
    steps.mark_unchanged();
    reports.reset();
    let handoff = matches!(stop, Stop::Signal(Signal::Handoff));
    let mut drained = tokio::task::spawn_blocking(move || drain(app, handoff));
    let result = loop {
        tokio::select! { biased;
            signal = signals.next() => {
                let signal = match signal {
                    Ok(signal) => signal,
                    Err(error) => break drained.await.map(|result| result.and(Err(error))),
                };
                if first_signal.is_some() { end_at_once(signal, &steps); }
                first_signal = Some(signal);
            }
            result = &mut drained => break result,
            _ = steps.changed() => report_stage(notifications.as_ref(), LifecycleStage::Stopping, &mut steps),
            _ = reports.tick() => log_slow_stage(LifecycleStage::Stopping, &steps),
        }
    };
    result.map_err(|error| {
        // A panic payload can contain private request data.
        if error.is_panic() {
            io::Error::other("daemon shutdown panicked")
        } else {
            io::Error::other("daemon shutdown cancelled")
        }
    })??;
    match stop {
        Stop::Failed(error) => Err(error),
        Stop::Signal(_) | Stop::Listener | Stop::Idle => Ok(()),
    }
}

/// A second signal ends the process at once; the line says what it cut short.
fn end_at_once(signal: Signal, steps: &watch::Receiver<Option<Arc<StageInProgress>>>) -> ! {
    let step = steps.borrow().clone();
    match step {
        Some(step) => polylogue_store::log!(
            warning,
            "{} again while {} ({}); ending at once",
            signal.name(),
            step.phase.name(),
            step.what
        ),
        None => polylogue_store::log!(warning, "{} again; ending at once", signal.name()),
    }
    std::process::exit(128 + signal.number());
}

fn report_stage(
    notifications: Option<&Notifications>,
    phase: LifecycleStage,
    steps: &mut watch::Receiver<Option<Arc<StageInProgress>>>,
) {
    let step = steps.borrow_and_update().clone();
    if let Some(notifications) = notifications
        && let Some(step) = step.filter(|step| step.phase == phase)
    {
        notifications.report(&step_status(&step));
    }
}

fn log_slow_stage(phase: LifecycleStage, steps: &watch::Receiver<Option<Arc<StageInProgress>>>) {
    let step = steps.borrow().clone();
    if let Some(step) = step.filter(|step| step.phase == phase)
        && let Some(line) = slow_stage(
            &step,
            Instant::now(),
            &polylogue_store::activity::threads(polylogue_store::activity::SLOW_STATEMENT),
        )
    {
        polylogue_store::log!(warning, "{line}");
    }
}

async fn monitor(
    app: &StartedServers,
    signals: &mut Signals,
    listener_ended: &mut oneshot::Receiver<()>,
    notifications: Option<&Notifications>,
    watchdog: Option<Duration>,
) -> Stop {
    let mut workers = app.runtime.worker_events();
    let mut idle = app.runtime.idle();
    let address = app.runtime.daemon.address();
    if let Some(failure) = *workers.borrow_and_update() {
        return Stop::Failed(io::Error::other(failure));
    }
    if idle.borrow_and_update().is_some() {
        return Stop::Idle;
    }
    if let Some(notifications) = notifications {
        notifications.report("STATUS=Opening: waiting for the socket to answer");
        let responsive = tokio::select! { biased;
            signal = signals.next() => return signal.map_or_else(Stop::Failed, Stop::Signal),
            _ = &mut *listener_ended => return Stop::Listener,
            changed = workers.changed() => return worker_stop(changed, &mut workers),
            _ = idle.changed() => return Stop::Idle,
            responsive = probe(&address, READINESS_BUDGET) => responsive,
        };
        if !responsive {
            return Stop::Failed(io::Error::new(
                io::ErrorKind::TimedOut,
                "daemon socket did not answer the readiness probe",
            ));
        }
        if let Some(failure) = *workers.borrow_and_update() {
            return Stop::Failed(io::Error::other(failure));
        }
        if let Err(error) = notifications.send(b"READY=1") {
            return Stop::Failed(error);
        }
    }
    // Each loop lives until supervision ends. If a status tick could win a
    // select against one probe, it would discard that probe's answer after
    // its tick was consumed, leaving a full watchdog period between feeds.
    tokio::select! { biased;
        signal = signals.next() => signal.map_or_else(Stop::Failed, Stop::Signal),
        _ = listener_ended => Stop::Listener,
        changed = workers.changed() => worker_stop(changed, &mut workers),
        _ = idle.changed() => Stop::Idle,
        error = feed_watchdog(notifications, watchdog, &address) => Stop::Failed(error),
        error = report_serving(notifications, &app.runtime.daemon) => Stop::Failed(error),
    }
}

async fn feed_watchdog(
    notifications: Option<&Notifications>,
    period: Option<Duration>,
    address: &crate::client::Address,
) -> io::Error {
    let (Some(notifications), Some(period)) = (notifications, period) else {
        return pending().await;
    };
    let mut ticker = tokio::time::interval(period / 2);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        ticker.tick().await;
        if probe(address, period / 4).await
            && let Err(error) = notifications.send(b"WATCHDOG=1")
        {
            return error;
        }
    }
}

/// Composing the headline takes locks shared with ordinary work. Keep one
/// report at a time off the supervisor thread, and send only while serving.
async fn report_serving(
    notifications: Option<&Notifications>,
    daemon: &Arc<super::service::Daemon>,
) -> io::Error {
    let Some(notifications) = notifications else {
        return pending().await;
    };
    let mut ticker = tokio::time::interval(REPORT_EVERY);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut sent = String::new();
    loop {
        ticker.tick().await;
        let daemon = Arc::clone(daemon);
        let line = match tokio::task::spawn_blocking(move || serving_status(&daemon)).await {
            Ok(line) => line,
            Err(error) => return io::Error::other(format!("serving status: {error}")),
        };
        if sent != line {
            notifications.report(&line);
            sent = line;
        }
    }
}

fn worker_stop(
    changed: Result<(), tokio::sync::watch::error::RecvError>,
    workers: &mut tokio::sync::watch::Receiver<Option<&'static str>>,
) -> Stop {
    let failure = if changed.is_err() {
        "worker lifecycle channel closed"
    } else {
        (*workers.borrow_and_update()).unwrap_or("worker lifecycle event was empty")
    };
    Stop::Failed(io::Error::other(failure))
}

/// How long readiness waits for the socket to answer `ping`.
const READINESS_BUDGET: Duration = Duration::from_secs(2);

async fn probe(daemon: &crate::client::Address, budget: Duration) -> bool {
    let daemon = daemon.clone();
    tokio::task::spawn_blocking(move || {
        let request = command_surface::Request {
            operation: super::server::PING.into(),
            arguments: serde_json::json!({}),
            request_id: "daemon-liveness".into(),
            deadline: command_surface::Deadline::None,
            budget_tokens: Default::default(),
            cursor: None,
            fresh: false,
            format: Default::default(),
        };
        crate::client::Exchange {
            caller: Default::default(),
            budget: Some(budget),
            ..crate::client::Exchange::new(&request)
        }
        .call(&daemon.socket)
        .is_ok_and(|answer| !answer.is_error())
    })
    .await
    .unwrap_or(false)
}

fn drain(mut app: StartedServers, handoff: bool) -> io::Result<()> {
    let started = Instant::now();
    let mut steps = app.runtime.progress.steps(LifecycleStage::Stopping);
    steps.next("refusing new requests");
    if handoff {
        app.runtime.daemon.requests.refuse();
        app.socket.request_stop();
        if let Some(web) = &mut app.web {
            web.request_stop();
        }
        steps.next("finishing accepted requests for the next index");
        app.runtime.finish_requests();
    }
    app.runtime.stop_accepting();
    // Both transports stop accepting before either is joined, so requests
    // on each keep their reply paths until the one stop deadline.
    app.socket.request_stop();
    if let Some(web) = &mut app.web {
        web.request_stop();
    }
    steps.next("socket drain");
    let mut failure = app.socket.shutdown().err();
    if let Some(web) = &mut app.web {
        steps.next("HTTP drain");
        if let Err(error) = web.shutdown() {
            failure.get_or_insert(error);
        }
    }
    steps.finish();
    if let Err(error) = app.runtime.shutdown() {
        failure.get_or_insert(error);
    }
    steps.next("releasing daemon resources");
    drop(app);
    drop(steps);
    polylogue_store::log!(
        info,
        "stopped in {}",
        seconds(started.elapsed().as_secs_f64())
    );
    failure.map_or(Ok(()), Err)
}

#[cfg(test)]
mod tests;
