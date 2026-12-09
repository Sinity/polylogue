//! One blocking socket client for the CLI, the MCP proxy, the hook and the
//! browser host. A request is one JSON line; its reply is server-sent-event
//! frames: zero or more events, then one `answer`. A reply that ends
//! without its answer is reported as the daemon having gone away.
use command_surface::{Answer, SseDecoder, SseEvent};
use polylogue_store::Archive;
use serde_json::Value;
use std::io::{self, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// No daemon listens on the socket: it is missing or refuses connections.
pub(crate) fn is_down(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
    )
}

/// Where one archive's daemon answers: its socket in the archive's runtime
/// directory, and the archive whose lock says a daemon is still opening it.
#[derive(Clone, Debug)]
pub struct Address {
    pub archive: Archive,
    pub socket: PathBuf,
}

impl Address {
    pub fn of(paths: &crate::config::Paths, archive: &Path) -> Self {
        Self {
            archive: Archive::at(archive),
            socket: paths.socket(archive),
        }
    }
}

#[cfg(test)]
impl Address {
    /// The address of a fixture daemon started with `Config::for_test`.
    pub(crate) fn for_test(archive: &Archive) -> Self {
        Self {
            archive: archive.clone(),
            socket: crate::config::test_runtime(&archive.root)
                .join("polylogue")
                .join(crate::runtime_dir::archive_path_hash(&archive.root))
                .join("daemon.sock"),
        }
    }
}

/// Runs `call` (a connection), waiting while the archive's daemon is still
/// opening it, until `deadline_ms`.
fn when_ready<T>(
    daemon: &Address,
    deadline_ms: Option<i64>,
    hang_up: Option<&HangUp>,
    mut call: impl FnMut() -> io::Result<T>,
) -> io::Result<T> {
    let mut told = false;
    let until = deadline_ms
        .map(|deadline_ms| Instant::now() + crate::daemon::execution::remaining(deadline_ms));
    loop {
        match call() {
            Err(e) if is_down(&e) && daemon.archive.lock_held() => {
                if !told {
                    eprintln!("polylogue: waiting for the daemon to finish opening the archive");
                    told = true;
                }
                wait_for_socket(daemon, until, hang_up)?;
            }
            other => return other,
        }
    }
}

/// Waits for a listening daemon or the end of the archive owner's startup.
/// The watches (the socket's runtime directory, and the archive's lock,
/// whose closing wakes a client of a daemon that failed before it could
/// publish its socket) are registered before connecting, so publication
/// between the first failed connection and this wait cannot be lost. A
/// caller that hangs up (`hang_up`) ends the wait at once with
/// `Interrupted`, so a withdrawn request never reaches the daemon that
/// starts later.
pub(crate) fn wait_for_socket(
    daemon: &Address,
    until: Option<Instant>,
    hang_up: Option<&HangUp>,
) -> io::Result<()> {
    use rustix::event::{PollFd, PollFlags, Timespec, poll};
    let path = daemon.socket.as_path();
    if let Some(directory) = path.parent() {
        crate::config::create_private_dir(directory)?;
    }
    let watch = crate::socket::Watch::new(path)?;
    watch.add_lock(&daemon.archive.root)?;
    // Taken before the first look at whether the caller hung up, so a hang-up
    // after that look wakes the poll.
    let woken = hang_up.map(HangUp::wake).transpose()?;
    let withdrawn = || {
        io::Error::new(
            io::ErrorKind::Interrupted,
            "the caller withdrew the request while the daemon was starting",
        )
    };
    loop {
        if hang_up.is_some_and(HangUp::hung_up) {
            return Err(withdrawn());
        }
        let last_error = match crate::socket::connect(path) {
            Ok(_) => return Ok(()),
            Err(error) if is_down(&error) && daemon.archive.lock_held() => error.kind(),
            Err(error) => return Err(error),
        };
        loop {
            let timeout = match until {
                Some(until) => {
                    let left = until.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            format!(
                                "the daemon did not serve before the deadline: {} \
                                 (last connection error: {last_error})",
                                crate::protocol::refusal(&crate::daemon::phase::not_running(path))
                                    .message
                            ),
                        ));
                    }
                    Some(Timespec::try_from(left).map_err(io::Error::other)?)
                }
                None => None,
            };
            let mut events = vec![PollFd::new(&watch, PollFlags::IN)];
            events.extend(woken.as_ref().map(|fd| PollFd::new(fd, PollFlags::IN)));
            match poll(&mut events, timeout.as_ref()) {
                Ok(_) | Err(rustix::io::Errno::INTR) => {}
                Err(error) => return Err(error.into()),
            }
            if hang_up.is_some_and(HangUp::hung_up) {
                return Err(withdrawn());
            }
            if watch.changed()? {
                break;
            }
        }
    }
}

static THIS_PROCESS: OnceLock<command_surface::CallerEvidence> = OnceLock::new();

/// Gathers the facts about this process once, from `main`: its harness
/// variables, harness ancestors, terminal and unit.
pub fn remember_this_process(environment: &crate::config::EnvSnapshot) {
    let variable = |name: &str| environment.get_os(name).map(Into::into);
    let mut caller = command_surface::gather_current(variable);
    crate::hook::hermes_session(&mut caller, variable);
    let _ = THIS_PROCESS.set(caller);
}

/// The facts about this process every request it sends carries.
pub fn this_process() -> command_surface::CallerEvidence {
    THIS_PROCESS.get().cloned().unwrap_or_default()
}

/// How long a client waits for the answer: the request's read deadline
/// with the protocol's grace for a request that reads, none for one that
/// writes, within the parent's bound.
pub(crate) fn connection_deadline(
    request: &command_surface::RunnableRequest,
    parent_deadline_ms: Option<i64>,
) -> Option<Duration> {
    use crate::daemon::handler::ReadTimeLimit;
    let command = crate::commands::command(&request.operation);
    let class = command.map_or(command_surface::LatencyClass::Local, |command| {
        command.latency
    });
    let policy = command.and_then(|command| {
        crate::daemon::handler::policy(
            command,
            &request.arguments,
            polylogue_model::authorship::Channel::Cli,
        )
        .ok()
    });
    let deadline = match policy {
        // A request that reads and then writes may wait on the writer after its
        // read finished; the write is the user's, so the client waits for the
        // daemon's answer, which reports a read that overran its deadline itself.
        Some(policy) if policy.changes_archive => command_surface::Deadline::None,
        Some(policy)
            if policy.bound == ReadTimeLimit::CallerOnly
                && request.deadline == command_surface::Deadline::Default =>
        {
            command_surface::Deadline::None
        }
        Some(_)
            if request.deadline == command_surface::Deadline::Default
                && crate::commands::deadlines().get(class).is_none() =>
        {
            command_surface::Deadline::Milliseconds(
                crate::daemon::execution::DEFAULT_READ_DEADLINE_MS,
            )
        }
        _ => request.deadline,
    };
    let budget = deadline.connection_timeout(crate::commands::deadlines().get(class));
    match (
        budget,
        parent_deadline_ms.map(crate::daemon::execution::remaining),
    ) {
        (Some(request), Some(parent)) => Some(request.min(parent)),
        (request, parent) => request.or(parent),
    }
}

/// Lets another thread end a call in progress by hanging up its
/// connection: the MCP proxy, when its client cancels a tool call. The
/// daemon's hang-up watcher then cancels the request's reads.
#[derive(Default)]
pub(crate) struct HangUp {
    connection: Mutex<Option<UnixStream>>,
    done: std::sync::atomic::AtomicBool,
    /// Signalled on hang-up, for a call still waiting for the daemon's socket.
    woken: OnceLock<std::os::fd::OwnedFd>,
}

impl HangUp {
    pub(crate) fn hang_up(&self) {
        self.done.store(true, std::sync::atomic::Ordering::SeqCst);
        if let Some(woken) = self.woken.get() {
            let _ = rustix::io::write(woken, &1u64.to_ne_bytes());
        }
        if let Some(connection) = &*self.connection.lock().unwrap_or_else(|e| e.into_inner()) {
            let _ = connection.shutdown(std::net::Shutdown::Both);
        }
    }

    fn hung_up(&self) -> bool {
        self.done.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// The descriptor a hang-up makes readable.
    fn wake(&self) -> io::Result<std::os::fd::BorrowedFd<'_>> {
        use std::os::fd::AsFd as _;
        if self.woken.get().is_none() {
            let fd = rustix::event::eventfd(
                0,
                rustix::event::EventfdFlags::CLOEXEC | rustix::event::EventfdFlags::NONBLOCK,
            )?;
            let _ = self.woken.set(fd);
        }
        Ok(self.woken.get().expect("set above").as_fd())
    }

    fn watch(&self, connection: &UnixStream) -> io::Result<()> {
        *self.connection.lock().unwrap_or_else(|e| e.into_inner()) = Some(connection.try_clone()?);
        if self.hung_up() {
            let _ = connection.shutdown(std::net::Shutdown::Both);
        }
        Ok(())
    }
}

fn cancelled() -> Answer<Value> {
    Answer::error(crate::protocol::failure(
        polylogue_model::Code::Cancelled,
        "the request was cancelled",
    ))
}

/// What one call sends and how long it waits.
pub(crate) struct Exchange<'a> {
    pub request: &'a command_surface::RunnableRequest,
    pub caller: command_surface::CallerEvidence,
    pub parent_deadline_ms: Option<i64>,
    /// Bounds connecting and the whole reply; `None` waits for the daemon.
    pub budget: Option<Duration>,
    pub hang_up: Option<&'a HangUp>,
}

impl<'a> Exchange<'a> {
    pub(crate) fn new(request: &'a command_surface::RunnableRequest) -> Self {
        Self {
            request,
            caller: this_process(),
            parent_deadline_ms: None,
            budget: connection_deadline(request, None),
            hang_up: None,
        }
    }

    /// Sends the request on `socket` and reads its reply: each event goes to
    /// `event`, which ends the call early by returning `true`; then the
    /// answer. `None` when `event` ended it.
    pub(crate) fn on(
        &self,
        socket: UnixStream,
        event: impl FnMut(SseEvent) -> io::Result<bool>,
    ) -> io::Result<Option<Answer<Value>>> {
        // The line first: its protocol identity is computed once per process,
        // and that is not the daemon's time to answer.
        let outgoing = crate::protocol::wire::OutgoingRequest::new(
            self.request,
            self.caller.clone(),
            self.parent_deadline_ms,
        );
        let mut line = serde_json::to_vec(&outgoing).map_err(io::Error::other)?;
        line.push(b'\n');
        let until = self
            .budget
            .and_then(|budget| Instant::now().checked_add(budget));
        if let Some(hang_up) = self.hang_up {
            hang_up.watch(&socket)?;
        }
        let mut socket = socket;
        socket.set_write_timeout(self.budget)?;
        socket.write_all(&line)?;
        let reply = receive(&mut socket, until, event);
        // After the caller hangs up, the connection ends without its answer
        // because of the caller, not the daemon.
        let hung_up = self.hang_up.is_some_and(HangUp::hung_up);
        let ended = |answer: &Answer<Value>| {
            answer.failure().and_then(|failure| failure.code.as_deref()) == Some("not_running")
        };
        match reply {
            Err(_) if hung_up => Ok(Some(cancelled())),
            Ok(Some(answer)) if hung_up && ended(&answer) => Ok(Some(cancelled())),
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "the daemon did not answer before the deadline",
                ))
            }
            Ok(Some(answer)) if refuses_protocol_identities(&answer) => Ok(Some(Answer::error(
                crate::protocol::refusal(&polylogue_model::Reason::DaemonOlderThanClient {}),
            ))),
            reply => reply,
        }
    }

    /// Connects to `socket` at once, without waiting for a daemon that is
    /// still starting, and takes the one answer.
    pub(crate) fn call(&self, socket: &Path) -> io::Result<Answer<Value>> {
        let answer = crate::socket::connect(socket).and_then(|connection| {
            self.on(connection, refuse_events)
                .map(|answer| answer.expect("a call without events runs to its answer"))
        });
        answer_down(socket, answer)
    }

    /// Connects once the archive's daemon listens, waiting for one still
    /// opening the archive within the budget.
    pub(crate) fn connect(&self, daemon: &Address) -> io::Result<UnixStream> {
        let deadline = self.budget.map(crate::daemon::execution::deadline);
        when_ready(daemon, deadline, self.hang_up, || {
            crate::socket::connect(&daemon.socket)
        })
    }

    /// [`Exchange::connect`], then the one answer; a deadline that passes,
    /// starting or answering, is the deadline failure.
    pub(crate) fn call_ready(&self, daemon: &Address) -> io::Result<Answer<Value>> {
        let answer = self.connect(daemon).and_then(|connection| {
            self.on(connection, refuse_events)
                .map(|answer| answer.expect("a call without events runs to its answer"))
        });
        match answer {
            Err(_) if self.hang_up.is_some_and(HangUp::hung_up) => Ok(cancelled()),
            answer => answer_with_deadline(answer_down(&daemon.socket, answer)),
        }
    }
}

/// Whether `answer` is a daemon built before socket protocol identities
/// refusing the fields that name one: its request decoding rejects fields
/// it does not know.
///
/// Transition: only daemons built before protocol identities answer so.
/// Delete this once the first activation that carries protocol identities
/// has replaced the daemon.
fn refuses_protocol_identities(answer: &Answer<Value>) -> bool {
    answer.failure().is_some_and(|failure| {
        failure.code.as_deref() == Some("bad_request")
            && (failure.message.starts_with("unknown field `protocol`")
                || failure.message.starts_with("unknown field `revision`"))
    })
}

/// A socket nothing listens on, answered with the reason the daemon's
/// published phase gives ([`crate::daemon::phase::not_running`]): the one
/// account of an unreachable daemon every client gives.
fn answer_down(socket: &Path, answer: io::Result<Answer<Value>>) -> io::Result<Answer<Value>> {
    match answer {
        Err(error) if is_down(&error) => Ok(Answer::error(crate::protocol::refusal(
            &crate::daemon::phase::not_running(socket),
        ))),
        answer => answer,
    }
}

fn answer_with_deadline(answer: io::Result<Answer<Value>>) -> io::Result<Answer<Value>> {
    match answer {
        Err(error) if error.kind() == io::ErrorKind::TimedOut => Ok(Answer::error(
            crate::protocol::failure(polylogue_model::Code::DeadlineExceeded, error.to_string()),
        )),
        answer => answer,
    }
}

fn refuse_events(_: SseEvent) -> io::Result<bool> {
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        "the daemon sent events to a call that takes one answer",
    ))
}

/// Reads one reply's frames until its answer.
pub(crate) fn receive(
    input: &mut impl DeadlineRead,
    until: Option<Instant>,
    mut event: impl FnMut(SseEvent) -> io::Result<bool>,
) -> io::Result<Option<Answer<Value>>> {
    let mut decoder = SseDecoder::new();
    let mut bytes = [0; 8192];
    let mut first = true;
    loop {
        input.wait_until(until)?;
        let count = input.read(&mut bytes)?;
        if count == 0 {
            return Ok(Some(gone()));
        }
        if std::mem::take(&mut first) && !matches!(bytes[0], b'e' | b'd' | b'i' | b'r' | b':') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "the daemon's reply is not a framed answer",
            ));
        }
        let frames = decoder
            .push(&bytes[..count])
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.message))?;
        for frame in frames {
            if frame.event == "answer" {
                return serde_json::from_str(&frame.data)
                    .map(Some)
                    .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error));
            }
            if event(frame)? {
                return Ok(None);
            }
        }
    }
}

/// The answer of a reply that ended before it.
fn gone() -> Answer<Value> {
    Answer::error(crate::protocol::failure(
        polylogue_model::Code::NotRunning,
        "the daemon went away before it answered; its service log says why",
    ))
}

/// A reply's input, which bounds each read by the call's deadline.
pub(crate) trait DeadlineRead: Read {
    fn wait_until(&mut self, until: Option<Instant>) -> io::Result<()>;
}

impl DeadlineRead for UnixStream {
    fn wait_until(&mut self, until: Option<Instant>) -> io::Result<()> {
        let Some(until) = until else {
            return self.set_read_timeout(None);
        };
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        self.set_read_timeout(Some(left))
    }
}

#[cfg(test)]
impl DeadlineRead for &[u8] {
    fn wait_until(&mut self, _: Option<Instant>) -> io::Result<()> {
        Ok(())
    }
}

/// Sends a finite test request to a running daemon, without waiting for
/// one that is still starting. A deadline that passes is the deadline failure.
#[cfg(test)]
pub fn call(
    socket: &Path,
    request: &command_surface::RunnableRequest,
) -> io::Result<Answer<Value>> {
    answer_with_deadline(Exchange::new(request).call(socket))
}

/// A hook uses the existing daemon only; its budget covers the entire exchange.
pub(crate) fn call_with_budget(
    socket: &Path,
    request: &command_surface::RunnableRequest,
    budget: Duration,
) -> io::Result<Answer<Value>> {
    Exchange {
        budget: Some(budget),
        ..Exchange::new(request)
    }
    .call(socket)
}

/// The archive's daemon, or the runtime socket used by managed MCP.
#[derive(Clone)]
pub(crate) enum Target {
    Daemon(Address),
    Socket(PathBuf),
}

/// Runs the exchange on a blocking thread and hangs it up on cancellation.
pub(crate) async fn call_as_bounded(
    target: &Target,
    request: &command_surface::RunnableRequest,
    cancelled: &tokio_util::sync::CancellationToken,
    caller: command_surface::CallerEvidence,
    parent_deadline_ms: Option<i64>,
) -> io::Result<Answer<Value>> {
    let hang_up = std::sync::Arc::new(HangUp::default());
    let mut work = tokio::task::spawn_blocking({
        let (target, request, hang_up) = (target.clone(), request.clone(), hang_up.clone());
        move || {
            let exchange = Exchange {
                caller,
                parent_deadline_ms,
                budget: connection_deadline(&request, parent_deadline_ms),
                hang_up: Some(&hang_up),
                ..Exchange::new(&request)
            };
            match target {
                Target::Daemon(daemon) => exchange.call_ready(&daemon),
                Target::Socket(path) => answer_with_deadline(exchange.call(&path)),
            }
        }
    });
    tokio::select! {
        answer = &mut work => return answer.map_err(io::Error::other)?,
        () = cancelled.cancelled() => hang_up.hang_up(),
    }
    work.await.map_err(io::Error::other)?
}

/// Sends one request once the archive's daemon listens. A deadline that
/// passes is the deadline failure.
pub(crate) fn call_ready(
    daemon: &Address,
    request: &command_surface::RunnableRequest,
) -> io::Result<Answer<Value>> {
    Exchange::new(request).call_ready(daemon)
}

/// One call whose reply may stream: events go to `event` as they arrive.
pub(crate) fn call_streaming(
    daemon: &Address,
    request: &command_surface::RunnableRequest,
    budget: Option<Duration>,
    event: impl FnMut(SseEvent) -> io::Result<bool>,
) -> io::Result<Option<Answer<Value>>> {
    let exchange = Exchange {
        budget,
        ..Exchange::new(request)
    };
    match exchange.connect(daemon) {
        Ok(connection) => exchange.on(connection, event),
        Err(error) => answer_down(&daemon.socket, Err(error)).map(Some),
    }
}

#[cfg(test)]
mod tests;
