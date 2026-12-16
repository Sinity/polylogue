//! Unix socket framing and listener lifecycle. Every request is answered
//! through [`answer`](super::handler::answer); every reply is one or more
//! server-sent-event frames, ending with exactly one `answer` frame.
//!
//! One thread blocks on the listener and wakes only for a connection or the
//! stop signal. Each connection has one thread that reads its requests and
//! answers each on that thread; one shared watcher notices hang-ups. While a
//! request runs, its events are sent without waiting for the client and
//! spill to the staging directory when the client is slow; once it has
//! answered, and holds no reader, the rest is sent at the client's pace.

use super::output::{Output, Sink, Spill, answer_frame};
use super::service::{self, Daemon};
use crate::operation::Caller;
use polylogue_model::LockExt as _;
use std::io::{BufRead, BufReader, Write};
use std::net::Shutdown;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// The largest piece written between two checks of the access scope.
const SEND_CHUNK: usize = 64 * 1024;

/// The liveness check readiness and the systemd watchdog send. The client's
/// thread answers it with no reader and no cache, so a long vector load or a
/// busy reader pool never fails it.
pub(crate) const PING: &str = "ping";

/// A connection as a [`Sink`]: without waiting while a request runs, and at
/// the client's pace once it has answered. A hang-up or a stopping daemon
/// ends a blocked send at once.
struct Connection<'s> {
    stream: &'s mut UnixStream,
    waiting: bool,
}

impl Connection<'_> {
    fn set_waiting(&mut self, waiting: bool) -> std::io::Result<()> {
        if self.waiting != waiting {
            self.stream.set_nonblocking(!waiting)?;
            self.waiting = waiting;
        }
        Ok(())
    }
}

impl Sink for Connection<'_> {
    fn try_send(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.set_waiting(false)?;
        match self.stream.write(bytes) {
            Ok(sent) => Ok(sent),
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => Ok(0),
            Err(error) => Err(error),
        }
    }

    fn send(&mut self, bytes: &[u8], until: Option<Instant>) -> std::io::Result<()> {
        for piece in bytes.chunks(SEND_CHUNK) {
            let mut rest = piece;
            while !rest.is_empty() {
                let left = until.map(|until| until.saturating_duration_since(Instant::now()));
                if left.is_some_and(|left| left.is_zero()) {
                    // Past the deadline the client gets what it takes at once.
                    let sent = self.try_send(rest)?;
                    if sent < rest.len() {
                        return Err(std::io::ErrorKind::TimedOut.into());
                    }
                    break;
                }
                self.set_waiting(true)?;
                self.stream.set_write_timeout(left)?;
                match self.stream.write(rest) {
                    Ok(0) => return Err(std::io::ErrorKind::WriteZero.into()),
                    Ok(sent) => rest = &rest[sent..],
                    Err(error)
                        if matches!(
                            error.kind(),
                            std::io::ErrorKind::WouldBlock
                                | std::io::ErrorKind::TimedOut
                                | std::io::ErrorKind::Interrupted
                        ) => {}
                    Err(error) => return Err(error),
                }
            }
        }
        Ok(())
    }
}

/// One reply on a connection; `sent` says whether all of it went out, so
/// the connection can take its next request.
struct Reply<'s> {
    spill: Option<Spill<Connection<'s>>>,
    id: Option<&'s str>,
    sent: bool,
}

impl<'s> Reply<'s> {
    fn new(stream: &'s mut UnixStream, staging: PathBuf, id: Option<&'s str>) -> Self {
        Self {
            spill: Some(Spill::new(
                Connection {
                    stream,
                    waiting: true,
                },
                staging,
            )),
            id,
            sent: false,
        }
    }
}

fn answered() -> std::io::Error {
    std::io::Error::other("the reply has already answered")
}

impl Output for Reply<'_> {
    fn events(&mut self, frames: &[u8]) -> std::io::Result<()> {
        let spill = self.spill.as_mut().ok_or_else(answered)?;
        // SSE carries this id forward from the first event through the
        // final answer, including when a pager displays an earlier step.
        if let Some(id) = self.id.take() {
            spill.write(format!("id: {id}\n").as_bytes())?;
        }
        spill.write(frames)
    }

    fn flush(&mut self, until: Option<Instant>) -> std::io::Result<()> {
        self.spill.as_mut().ok_or_else(answered)?.flush(until)
    }

    fn answer(
        &mut self,
        answer: command_surface::Answer<serde_json::Value>,
        until: Option<Instant>,
    ) -> std::io::Result<()> {
        self.events(&answer_frame(&answer)?)?;
        let mut connection = self.spill.take().ok_or_else(answered)?.finish(until)?;
        connection.set_waiting(true)?;
        connection.stream.set_write_timeout(None)?;
        self.sent = true;
        Ok(())
    }
}

/// A reply with nothing but its final answer, for a line that names no
/// operation the daemon can run.
fn write_answer(
    stream: &mut UnixStream,
    answer: &command_surface::Answer<serde_json::Value>,
) -> bool {
    answer_frame(answer)
        .and_then(|frame| stream.write_all(&frame))
        .is_ok()
}

/// What every connection of one server shares.
struct ServerShared {
    daemon: Arc<Daemon>,
    hangups: super::hangup::Watcher,
    clients: Clients,
}

/// The connections still being served, for the drain at shutdown.
#[derive(Default)]
struct Clients {
    open: Mutex<Vec<(u64, UnixStream)>>,
    next: std::sync::atomic::AtomicU64,
    closed: Condvar,
    panicked: std::sync::atomic::AtomicBool,
}

/// The part of the stop's deadline kept, after complete requests stop being
/// let answer, for hung-up connections to close.
const HANG_UP_MARGIN: Duration = Duration::from_millis(500);

impl Clients {
    /// After handoff or cancellation, wake idle readers and give blocked
    /// replies the remaining window before hanging up unresponsive peers.
    fn drain(&self, deadline: Instant) -> usize {
        // Stop receiving new input while complete queued requests can still
        // receive their refusal and an accepted write can send its stored result.
        for (_, stream) in self.open.locked().iter() {
            if let Err(error) = stream.shutdown(Shutdown::Read)
                && error.kind() != std::io::ErrorKind::NotConnected
            {
                polylogue_store::log!(warning, "shutting down client input: {error}");
            }
        }
        let open = self.wait_closed(self.open.locked(), deadline - HANG_UP_MARGIN);
        // Unresponsive peers cannot hold shutdown past the response window:
        // the hang-up ends blocked sends and cancels their reads.
        for (_, stream) in open.iter() {
            if let Err(error) = stream.shutdown(Shutdown::Both)
                && error.kind() != std::io::ErrorKind::NotConnected
            {
                polylogue_store::log!(warning, "shutting down client connection: {error}");
            }
        }
        self.wait_closed(open, deadline).len()
    }

    fn wait_closed<'a>(
        &'a self,
        mut open: std::sync::MutexGuard<'a, Vec<(u64, UnixStream)>>,
        until: Instant,
    ) -> std::sync::MutexGuard<'a, Vec<(u64, UnixStream)>> {
        while !open.is_empty() {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            open = polylogue_model::unpoisoned(self.closed.wait_timeout(open, left)).0;
        }
        open
    }
}

/// The calling process as the daemon observes it from the socket peer.
#[cfg(target_os = "linux")]
pub(crate) struct Peer {
    pub pid: u32,
    pub evidence: command_surface::CallerEvidence,
    pub via: command_surface::Via,
    pub cwd: Option<PathBuf>,
}

/// The caller's facts as the daemon observes them from the socket peer. The
/// request contributes only an MCP call's tool call ID, which joins a
/// matching hook event.
#[cfg(target_os = "linux")]
pub(crate) fn peer(
    stream: &UnixStream,
    supplied: &command_surface::CallerEvidence,
) -> std::io::Result<Peer> {
    use std::os::unix::ffi::OsStringExt as _;
    let pid = crate::socket::credentials(stream)?.pid;
    let root = PathBuf::from(format!("/proc/{pid}"));
    let mut details = process_evidence(pid)?;
    let environment = std::fs::read(root.join("environ"))?;
    let variable = |name: &str| environment_variable(&environment, name);
    let mut arguments = std::fs::read(root.join("cmdline"))?;
    // Each argument ends with a NUL.
    if arguments.last() == Some(&0) {
        arguments.pop();
    }
    let words = arguments
        .split(|byte| *byte == 0)
        .map(|word| std::ffi::OsString::from_vec(word.to_vec()))
        .collect::<Vec<_>>();
    let via = via_of_command_line(&words);
    if via == command_surface::Via::Mcp && supplied.tool_call_id.is_some() {
        details.tool_call_id = supplied.tool_call_id.clone();
    }
    let cwd = std::fs::read_link(root.join("cwd"))
        .ok()
        .map(|cwd| verified_directory(cwd, variable("PWD").map(PathBuf::from)));
    Ok(Peer {
        pid,
        evidence: details,
        via,
        cwd,
    })
}

/// What the process `pid` shows of its caller identity: its harness
/// variables and harness ancestors, terminal and unit, and a Hermes session.
/// The Unix socket's peer and an HTTP request's peer process are read alike.
#[cfg(target_os = "linux")]
pub(crate) fn process_evidence(pid: u32) -> std::io::Result<command_surface::CallerEvidence> {
    let mut details = command_surface::gather_peer(pid)?;
    let environment = std::fs::read(format!("/proc/{pid}/environ"))?;
    crate::hook::hermes_session(&mut details, |name| {
        environment_variable(&environment, name)
    });
    Ok(details)
}

#[cfg(target_os = "macos")]
pub(crate) fn process_evidence(_: u32) -> std::io::Result<command_surface::CallerEvidence> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "local process attribution is unavailable on macOS",
    ))
}

/// One variable of a process environment as `/proc/PID/environ` holds it.
#[cfg(target_os = "linux")]
fn environment_variable(environment: &[u8], name: &str) -> Option<std::ffi::OsString> {
    use std::os::unix::ffi::OsStringExt as _;
    environment.split(|byte| *byte == 0).find_map(|entry| {
        let value = entry.strip_prefix(name.as_bytes())?.strip_prefix(b"=")?;
        Some(std::ffi::OsString::from_vec(value.to_vec()))
    })
}

/// The shell may spell its working directory through a symlink. Use that
/// spelling only when it names the directory observed by the kernel.
#[cfg(target_os = "linux")]
fn verified_directory(physical: PathBuf, logical: Option<PathBuf>) -> PathBuf {
    logical
        .filter(|path| {
            path.is_absolute()
                && (*path == physical || path.canonicalize().is_ok_and(|p| p == physical))
        })
        .unwrap_or(physical)
}

/// How a peer process reached the daemon, from its command line as the
/// command line's own scan reads it.
#[cfg(any(target_os = "linux", test))]
fn via_of_command_line(arguments: &[std::ffi::OsString]) -> command_surface::Via {
    use crate::cli::invocation::Shape;
    use command_surface::Via;
    match crate::cli::invocation::scan(arguments, &crate::config::EnvSnapshot::from_values([]))
        .shape
    {
        Shape::Hook => Via::Hook,
        Shape::NativeHost => Via::Extension,
        Shape::Command(Some(command)) if command.name == "mcp" => Via::Mcp,
        Shape::Command(Some(command)) if command.name == "internal browser-host" => Via::Extension,
        _ => Via::Cli,
    }
}

#[cfg(target_os = "linux")]
fn request_caller(
    daemon: &Daemon,
    stream: &UnixStream,
    supplied: &command_surface::CallerEvidence,
    _: &command_surface::RunnableRequest,
    stop: polylogue_store::cancellation::Cancellation,
) -> Result<Caller, super::Failure> {
    let Peer {
        pid,
        evidence,
        via,
        cwd,
    } = peer(stream, supplied).map_err(|error| {
        super::Failure::refused(format!(
            "the calling process could not be inspected ({error}), so its request cannot be attributed"
        ))
    })?;
    let root_of = |session: &polylogue_model::SessionId| {
        let now = daemon.clock.now_ms();
        daemon
            .reads
            .reader()
            .ok()?
            .live_state(&session.to_string(), now)
            .ok()??
            .facts
            .root
    };
    let checks = crate::wake::Checks {
        calling_process: Some(pid),
        registry: &daemon.acts.claude_sessions(),
        host: &daemon.acts.inbox_host(),
        root_of: &root_of,
    };
    let mut caller = Caller::from_peer(&daemon.callers, &checks, &evidence, via, stop);
    caller.cwd = cwd;
    Ok(caller)
}

#[cfg(target_os = "macos")]
fn request_caller(
    _: &Daemon,
    stream: &UnixStream,
    _: &command_surface::CallerEvidence,
    request: &command_surface::RunnableRequest,
    stop: polylogue_store::cancellation::Cancellation,
) -> Result<Caller, super::Failure> {
    let peer = crate::socket::credentials(stream).map_err(|error| {
        super::Failure::refused(format!(
            "the Unix socket peer could not be verified ({error})"
        ))
    })?;
    if peer.uid != rustix::process::geteuid().as_raw() {
        return Err(super::Failure::refused(
            "only the daemon user may read this archive over its Unix socket",
        ));
    }
    local_socket_read(request, stop)
}

#[cfg(any(target_os = "macos", test))]
fn local_socket_read(
    request: &command_surface::RunnableRequest,
    stop: polylogue_store::cancellation::Cancellation,
) -> Result<Caller, super::Failure> {
    // The socket can establish a local Unix account, but supplies no
    // trusted harness, terminal, channel, or working-directory evidence.
    // Status verification is outside this read surface: it can write a
    // manifest to a host path.
    let refused = || {
        super::Failure::refused(
            "this socket request requires process attribution, which is unavailable on macOS",
        )
    };
    match request.operation.as_str() {
        "rows" => {}
        "status"
            if request
                .arguments
                .get("verify")
                .is_none_or(|verify| verify.as_bool() == Some(false)) => {}
        _ => return Err(refused()),
    }
    let mut caller = Caller::local(command_surface::Via::Daemon, stop);
    caller.allows_read_effects = false;
    let row = crate::commands::command(&request.operation).ok_or_else(refused)?;
    if super::handler::policy(row, &request.arguments, caller.channel())?.changes_archive {
        return Err(refused());
    }
    Ok(caller)
}

fn serve_client(stream: UnixStream, shared: &ServerShared) {
    let d = &shared.daemon;
    let Ok(read_half) = stream.try_clone() else {
        return;
    };
    // The connection's requests end when it hangs up or the daemon stops.
    let cancellation = d.archive.stop().child();
    let Ok(_watched) = shared.hangups.watch(&stream, cancellation.clone()) else {
        return;
    };
    let mut out = stream;
    let mut requests = BufReader::new(read_half);
    let mut pending: Option<(String, super::verbs::read::Progress)> = None;
    let mut buffer = Vec::new();
    loop {
        buffer.clear();
        match requests.read_until(b'\n', &mut buffer) {
            Ok(0) | Err(_) => return,
            Ok(_) => {}
        }
        // Only a complete acknowledgement on this same connection refers
        // to the preceding reply. Any new request replaces that reply.
        if buffer.ends_with(b"\n")
            && let Ok(display) = serde_json::from_slice::<crate::protocol::wire::Display>(&buffer)
        {
            if let Some((id, progress)) = &mut pending
                && *id == display.reply
                && d.requests
                    .stop_deadline()
                    .is_none_or(|deadline| Instant::now() < deadline)
            {
                progress.acknowledge(d, display.displayed);
            }
            continue;
        }
        pending = None;
        // An undecodable line is a bad request; the connection stays open.
        let Ok(line) = std::str::from_utf8(&buffer) else {
            let answer = command_surface::Answer::error(crate::protocol::failure(
                polylogue_model::Code::BadRequest,
                "a request line must be UTF-8 JSON",
            ));
            if !write_answer(&mut out, &answer) {
                return;
            }
            continue;
        };
        if line.trim().is_empty() {
            continue;
        }
        // A client of another protocol is refused by its protocol identity
        // before its request is decoded.
        let incoming = match crate::protocol::wire::incoming(line) {
            Ok(incoming) => incoming,
            Err(rejected) => {
                let answer =
                    command_surface::Answer::<serde_json::Value>::error(rejected.failure());
                if !write_answer(&mut out, &answer) {
                    return;
                }
                continue;
            }
        };
        if incoming.request.operation == PING {
            if !write_answer(
                &mut out,
                &command_surface::Answer::ok(serde_json::json!({})),
            ) {
                return;
            }
            continue;
        }
        let crate::protocol::wire::IncomingRequest {
            request,
            caller,
            parent_deadline_ms,
        } = incoming;
        let mut caller = match request_caller(d, &out, &caller, &request, cancellation.child()) {
            Ok(caller) => caller,
            Err(failure) => {
                if !write_answer(&mut out, &failure.answer()) {
                    return;
                }
                continue;
            }
        };
        caller.outer_deadline = parent_deadline_ms
            .and_then(|deadline| Instant::now().checked_add(super::execution::remaining(deadline)));
        let id = (request.operation == "rows" && caller.allows_read_effects)
            .then(|| uuid::Uuid::now_v7().to_string());
        let mut reply = Reply::new(&mut out, d.archive.staging_dir(), id.as_deref());
        let progress = super::handler::answer(d, &request, &caller, &mut reply);
        if !reply.sent {
            return;
        }
        pending = id.map(|id| (id, progress));
    }
}

/// The loop holds a file open for each blob it is storing, and a first build
/// stores thousands at once. Services start with a soft limit of 1,024 open
/// files; the hard limit is the real bound, so the soft one is raised to it.
fn raise_open_file_limit() {
    use rustix::process::{Resource, getrlimit, setrlimit};
    let limit = getrlimit(Resource::Nofile);
    if limit.current != limit.maximum {
        let raised = rustix::process::Rlimit {
            current: limit.maximum,
            maximum: limit.maximum,
        };
        if let Err(e) = setrlimit(Resource::Nofile, raised) {
            polylogue_store::log!(warning, "raise the open file limit: {e}");
        }
    }
}

/// How `polylogue daemon` runs: whether its loop reads capture sources,
/// and whether it stops once its loop is idle.
#[derive(Debug, Clone)]
pub struct DaemonRun {
    pub captures: bool,
    pub prepared_index: Option<String>,
    pub lifetime: polylogue_engine::Lifetime,
}

/// Why `serve` failed: before the daemon served its socket, or while it ran.
#[derive(Debug)]
pub enum ServeFailure {
    Start(std::io::Error),
    Run(std::io::Error),
}
impl ServeFailure {
    pub fn error(&self) -> &std::io::Error {
        match self {
            Self::Start(error) | Self::Run(error) => error,
        }
    }
}
impl std::fmt::Display for ServeFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.error().fmt(f)
    }
}

type Served = Result<Option<polylogue_engine::RunSummary>, ServeFailure>;

pub(crate) struct Outcome {
    pub result: Served,
    pub exit: u8,
}

/// The same decision supplies the diagnostic, process exit and owned
/// terminal report. A failed final sync overrides even an orderly stop.
pub(crate) fn classify(
    result: Served,
    storage: Option<polylogue_store::storage_failure::StorageFailure>,
) -> (Outcome, super::phase::Phase) {
    use super::phase::Phase;
    use crate::protocol::status::RunEnd;
    use polylogue_store::StoreError;
    if let Some(failure) = storage {
        let message = failure.to_string();
        return (
            Outcome {
                result: Err(ServeFailure::Run(std::io::Error::other(message.clone()))),
                exit: crate::EXIT_STORAGE_FAILED,
            },
            Phase::StoppedForStorage { failure: message },
        );
    }
    let (exit, end) = match &result {
        Ok(summary) => (
            u8::from(summary.as_ref().is_some_and(|s| !s.work.errors.is_empty())),
            RunEnd::Clean,
        ),
        Err(failed) => {
            let inner = failed.error().get_ref();
            let store = inner.and_then(|inner| inner.downcast_ref::<StoreError>());
            let message = failed.to_string();
            if inner.is_some_and(|e| e.is::<super::service::ModeRefused>())
                || matches!(
                    store,
                    Some(
                        StoreError::NewerSchema { .. }
                            | StoreError::OtherFormat { .. }
                            | StoreError::SchemaDiffers { .. }
                            | StoreError::ConversionRefused { .. }
                            | StoreError::OtherArchive { .. }
                            | StoreError::EarlierLayout { .. }
                    )
                )
            {
                (
                    crate::EXIT_SCHEMA_REFUSED,
                    RunEnd::Refused { reason: message },
                )
            } else {
                let kind = store.map_or(command_surface::FailureKind::Io, |s| {
                    crate::protocol::store_failure(s).kind
                });
                let exit = if inner.is_some_and(|e| e.is::<super::storage_stop::StorageStopped>()) {
                    crate::EXIT_STORAGE_FAILED
                } else if matches!(failed, ServeFailure::Run(_))
                    || matches!(store, Some(StoreError::Locked { .. }))
                    || inner.is_some_and(|e| e.is::<super::state_lock::StateInUse>())
                {
                    1
                } else {
                    kind.exit_code()
                };
                (
                    exit,
                    RunEnd::Failed {
                        kind: kind.name().into(),
                        message,
                    },
                )
            }
        }
    };
    (Outcome { result, exit }, Phase::Ended { end })
}

/// The source spool has independent ownership. Both locks outlive the
/// supervisor's transports and application workers. Release the archive last.
struct RunOwner {
    progress: super::lifecycle::Progress,
    previous: Option<crate::protocol::status::RunEnd>,
    _sources: Option<super::state_lock::StateLock>,
    archive: polylogue_store::ArchiveLock,
}

impl Drop for RunOwner {
    fn drop(&mut self) {
        // Also revoke callbacks on unwind, leaving the incomplete run unknown.
        self.progress.close(None);
    }
}

impl RunOwner {
    fn finish(self, result: Served) -> Outcome {
        let (outcome, phase) = classify(result, polylogue_store::storage_failure::recorded());
        self.progress.close(Some(phase));
        outcome
    }

    fn acquire(
        startup: &crate::config::Startup,
        captures: bool,
        progress: &super::lifecycle::Progress,
    ) -> std::io::Result<Self> {
        let root = &startup.config.archive;
        let sources = captures
            .then(|| super::state_lock::take(&startup.engine.state_dir(), root))
            .transpose()?;
        let archive = polylogue_store::Archive::begin_open(root, startup.config.price_catalog())
            .map_err(std::io::Error::other)?;
        let path = super::phase::path(&startup.config.paths.socket(root));
        let previous = super::storage_stop::previous(&path).map_err(std::io::Error::other)?;
        Ok(Self {
            progress: progress.reporting(path),
            previous,
            _sources: sources,
            archive,
        })
    }
}

pub(crate) fn serve(startup: &crate::config::Startup, run: DaemonRun) -> Outcome {
    let prepare = || {
        if let Some(refused) = &startup.mode_refusal {
            return Err(std::io::Error::other(refused.clone()));
        }
        raise_open_file_limit();
        let supervisor = super::lifecycle::Supervisor::start(&startup.lifecycle)?;
        let owner = RunOwner::acquire(startup, run.captures, supervisor.progress())?;
        Ok((supervisor, owner))
    };
    let (supervisor, mut owner) = match prepare() {
        Ok(ready) => ready,
        Err(error) => return classify(Err(ServeFailure::Start(error)), None).0,
    };
    let result = serve_owned(startup, run, supervisor, &mut owner);
    owner.finish(result)
}

fn serve_owned(
    startup: &crate::config::Startup,
    run: DaemonRun,
    mut supervisor: super::lifecycle::Supervisor,
    owner: &mut RunOwner,
) -> Served {
    let root = &startup.config.archive;
    let mut engine = startup.engine.clone();
    engine.captures = run.captures;
    // Offline preparation owns the archive lock and the ordinary engine loop.
    // Never start application workers or accept requests on the copy: even a
    // queued resume can advance authored history before a client connects.
    if !run.captures
        && run.lifetime == polylogue_engine::Lifetime::UntilIdle
        && run.prepared_index.is_none()
    {
        let mut steps = owner
            .progress
            .steps(super::lifecycle::LifecycleStage::Opening);
        let (archive, _) = owner
            .archive
            .open(None, |what| steps.next(what))
            .map_err(|e| ServeFailure::Start(std::io::Error::other(e)))?;
        let stop = archive.stop().clone();
        let on_signal = stop.clone();
        let _signal: polylogue_store::cancellation::CancellationWake = supervisor
            .opening_stop
            .on_cancel(move || on_signal.cancel());
        let on_storage_failure = stop.clone();
        let _storage: polylogue_store::cancellation::CancellationWake =
            polylogue_store::storage_failure::on_failure(move || on_storage_failure.cancel());
        steps.next("starting the writers");
        let engine = polylogue_engine::Engine::new(engine, archive)
            .map_err(|e| ServeFailure::Start(std::io::Error::other(e.to_string())))?;
        steps.next("preparing the index");
        let result = engine.prepare_index();
        supervisor.join().map_err(ServeFailure::Run)?;
        if stop.is_cancelled() {
            return Err(ServeFailure::Run(std::io::Error::other(
                "index preparation interrupted",
            )));
        }
        return result
            .map(Some)
            .map_err(|e| ServeFailure::Run(std::io::Error::other(e.to_string())));
    }
    let runtime = service::start_owned(
        Arc::clone(&startup.config),
        engine,
        run.lifetime,
        &owner.progress,
        &mut owner.archive,
        owner.previous.take(),
        run.prepared_index.as_deref().map(std::ffi::OsStr::new),
    )
    .map_err(ServeFailure::Start)?;
    let idle = runtime.idle();
    let mut steps = owner
        .progress
        .steps(super::lifecycle::LifecycleStage::Opening);
    steps.next("binding the socket");
    let server = Server::start(Arc::clone(&runtime.daemon)).map_err(ServeFailure::Start)?;
    let socket = runtime.daemon.address().socket;
    if let Some(path) = &startup.client.mcp_socket {
        crate::socket::publish_mcp_link(path, &socket).map_err(ServeFailure::Start)?;
    }
    polylogue_store::log!(
        info,
        "serving {} on {}{}",
        root.display(),
        socket.display(),
        if run.captures {
            ""
        } else {
            ", reading no sources"
        }
    );
    steps.next("starting the web reader");
    let web = crate::web::start(Arc::clone(&runtime.daemon));
    drop(steps);
    owner.progress.publish(super::phase::Phase::Serving);
    supervisor
        .run(runtime, server, web)
        .map_err(ServeFailure::Run)?;
    let summary = idle.borrow().clone();
    Ok(summary)
}

/// Owns the socket listener and every accepted client thread.
pub struct Server {
    stop: Option<UnixStream>,
    thread: Option<JoinHandle<std::io::Result<()>>>,
    socket: Option<PathBuf>,
    listener_stopped: Option<tokio::sync::oneshot::Receiver<()>>,
}

impl Server {
    pub fn start(daemon: Arc<Daemon>) -> std::io::Result<Self> {
        // The socket is in the archive's runtime directory. A socket file
        // nobody answers on is left from a stopped daemon; the archive lock
        // `daemon` holds proves no other daemon owns this archive.
        let socket = daemon.address().socket;
        if let Some(directory) = socket.parent() {
            crate::config::create_private_dir(directory)?;
        }
        let listener = crate::socket::bind(&socket)?;
        let (stop, stopped) = UnixStream::pair()?;
        let (stopped_sender, listener_stopped) = tokio::sync::oneshot::channel();
        let shared = Arc::new(ServerShared {
            daemon: Arc::clone(&daemon),
            hangups: super::hangup::Watcher::start()?,
            clients: Clients::default(),
        });
        let mut server = Self {
            stop: Some(stop),
            thread: None,
            socket: Some(socket),
            listener_stopped: Some(listener_stopped),
        };
        let accept = AcceptLoop { listener, stopped };
        server.thread = Some(polylogue_model::spawn_named(
            "polylogue-socket",
            move || listen(accept, shared, stopped_sender),
        )?);
        Ok(server)
    }

    /// Asks the listener to stop without waiting for it.
    pub(crate) fn request_stop(&mut self) {
        // Both accept and back-off wake on the stop socket's EOF.
        drop(self.stop.take());
    }

    pub fn shutdown(&mut self) -> std::io::Result<()> {
        self.request_stop();
        self.join()
    }

    fn join(&mut self) -> std::io::Result<()> {
        let result = self.thread.take().map_or(Ok(()), |thread| {
            super::lifecycle::join_worker(thread, "socket listener")?
        });
        let cleanup =
            self.socket
                .take()
                .map_or(Ok(()), |socket| match std::fs::remove_file(socket) {
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
                    result => result,
                });
        result.and(cleanup)
    }

    pub(crate) fn take_listener_stopped(
        &mut self,
    ) -> std::io::Result<tokio::sync::oneshot::Receiver<()>> {
        self.listener_stopped
            .take()
            .ok_or_else(|| std::io::Error::other("socket lifecycle already observed"))
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        if let Err(error) = self.shutdown() {
            polylogue_store::log!(error, "socket shutdown: {error}");
        }
    }
}

/// The listener and the stop signal the accept thread blocks on.
struct AcceptLoop {
    listener: UnixListener,
    stopped: UnixStream,
}

impl AcceptLoop {
    /// Blocks until a connection arrives or the stop socket closes;
    /// `None` on stop.
    fn next(&self) -> std::io::Result<Option<UnixStream>> {
        use rustix::event::{PollFd, PollFlags, poll};
        loop {
            let mut events = [
                PollFd::new(&self.listener, PollFlags::IN),
                PollFd::new(&self.stopped, PollFlags::IN),
            ];
            match poll(&mut events, None) {
                Ok(_) => {}
                Err(rustix::io::Errno::INTR) => continue,
                Err(error) => return Err(error.into()),
            }
            if !events[1].revents().is_empty() {
                return Ok(None);
            }
            match self.listener.accept() {
                Ok((stream, _)) => return Ok(Some(stream)),
                Err(error)
                    if matches!(
                        error.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
                    ) => {}
                Err(error) => return Err(error),
            }
        }
    }

    /// Waits a moment for the stop socket to close. A
    /// connection that could not be accepted for want of descriptors or
    /// memory stays queued, so the listener would otherwise wake at once.
    fn back_off(&self) -> std::io::Result<bool> {
        use rustix::event::{PollFd, PollFlags, Timespec, poll};
        let mut events = [PollFd::new(&self.stopped, PollFlags::IN)];
        let wait = Timespec {
            tv_sec: 0,
            tv_nsec: 100_000_000,
        };
        match poll(&mut events, Some(&wait)) {
            Ok(_) | Err(rustix::io::Errno::INTR) => {}
            Err(error) => return Err(error.into()),
        }
        Ok(!events[0].revents().is_empty())
    }
}

/// An accept failure that concerns one connection or a passing shortage,
/// not the listener: the connection is dropped and accepting goes on.
fn passing_accept_failure(error: &std::io::Error) -> bool {
    error.kind() == std::io::ErrorKind::ConnectionAborted
        || error.raw_os_error().is_some_and(|code| {
            [
                libc::ECONNABORTED,
                libc::EMFILE,
                libc::ENFILE,
                libc::ENOBUFS,
                libc::ENOMEM,
                libc::EPROTO,
                libc::EPERM,
            ]
            .contains(&code)
        })
}

fn listen(
    accept: AcceptLoop,
    shared: Arc<ServerShared>,
    stopped_sender: tokio::sync::oneshot::Sender<()>,
) -> std::io::Result<()> {
    let mut failure = accept.listener.set_nonblocking(true).err();
    while failure.is_none() {
        let stream = match accept.next() {
            Ok(Some(stream)) => stream,
            Ok(None) => break,
            Err(error) if passing_accept_failure(&error) => {
                polylogue_store::log!(warning, "socket accept: {error}");
                match accept.back_off() {
                    Ok(false) => continue,
                    Ok(true) => break,
                    Err(error) => {
                        failure = Some(error);
                        break;
                    }
                }
            }
            Err(error) => {
                failure = Some(error);
                break;
            }
        };
        // One client that cannot be served is that client's failure: its
        // stream closes and the listener keeps accepting.
        if let Err(error) = start_client(&shared, stream) {
            polylogue_store::log!(warning, "socket client: {error}");
        }
    }
    drop(accept);
    // The supervisor may already have started a shutdown of its own.
    stopped_sender.send(()).ok();
    let clients = &shared.clients;
    // The drain ends by the stop's one deadline, which the wait for running
    // requests shares (docs/operations.md); a listener stopped without the
    // daemon stopping gets the same length from now.
    let requests = &shared.daemon.requests;
    let deadline = requests.stop_deadline();
    if deadline.is_some() && !shared.daemon.archive.stop().is_cancelled() {
        // On handoff the listener is already gone. Leave established
        // streams duplex until admitted replies and display receipts finish.
        requests.wait();
    }
    let left =
        clients.drain(deadline.unwrap_or_else(|| Instant::now() + super::service::STOP_WAIT));
    if left > 0 {
        polylogue_store::log!(
            warning,
            "socket drain left {left} connection(s) whose requests ignored cancellation"
        );
    }
    if clients.panicked.load(std::sync::atomic::Ordering::Acquire) {
        failure.get_or_insert_with(|| std::io::Error::other("socket client panicked"));
    }
    failure.map_or(Ok(()), Err)
}

/// Serves one connection on a thread of its own; the thread removes the
/// connection from the open set when it ends, however it ends.
fn start_client(shared: &Arc<ServerShared>, stream: UnixStream) -> std::io::Result<()> {
    stream.set_nonblocking(false)?;
    let id = shared
        .clients
        .next
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    shared.clients.open.locked().push((id, stream.try_clone()?));
    struct ClientRemover<'a>(&'a Clients, u64);
    impl Drop for ClientRemover<'_> {
        fn drop(&mut self) {
            if std::thread::panicking() {
                self.0
                    .panicked
                    .store(true, std::sync::atomic::Ordering::Release);
            }
            self.0.open.locked().retain(|(id, _)| *id != self.1);
            self.0.closed.notify_all();
        }
    }
    let worker = Arc::clone(shared);
    let started = polylogue_model::spawn_named("polylogue-client", move || {
        let _close: ClientRemover<'_> = ClientRemover(&worker.clients, id);
        serve_client(stream, &worker);
    });
    if let Err(error) = started {
        shared.clients.open.locked().retain(|(open, _)| *open != id);
        return Err(error);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
