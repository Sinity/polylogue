//! One blocking socket client for the CLI, the MCP proxy, the hook and the
//! browser host. A request is one JSON line; its reply is server-sent-event
//! frames: zero or more events, then one `answer`. A reply that ends
//! without its answer is reported as the daemon having gone away.
use crate::protocol::ProductCode as _;
use command_surface::{Answer, SseDecoder, SseEvent};
use polylogue_store::paths::HomePaths;
use serde_json::Value;
use std::io::{self, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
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
    /// The corpus the archive belongs to, whose clients start its daemon.
    pub corpus: Option<crate::corpus::Corpus>,
    pub archive: HomePaths,
    pub socket: PathBuf,
}

impl Address {
    pub fn of(paths: &crate::config::Paths, archive: &Path) -> Self {
        Self {
            corpus: paths.corpus.clone(),
            archive: HomePaths::of(archive),
            socket: paths.socket(archive),
        }
    }
}

impl Address {
    /// Before a request's budget starts: a corpus's daemon is running.
    fn ready(&self) -> io::Result<()> {
        match &self.corpus {
            Some(corpus) => crate::corpus::ready(corpus, self),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
impl Address {
    /// The address of a fixture daemon started with `Config::for_test`.
    pub(crate) fn for_test(archive: &HomePaths) -> Self {
        Self {
            corpus: None,
            archive: archive.clone(),
            socket: crate::config::test_runtime(archive.home())
                .join("polylogue")
                .join(crate::runtime_dir::archive_path_hash(archive.home()))
                .join("daemon.sock"),
        }
    }
}

fn connect_before(path: &Path, until: Option<Instant>) -> io::Result<UnixStream> {
    match until {
        Some(deadline) => crate::socket::connect_until(path, deadline),
        None => crate::socket::connect(path),
    }
}

/// Connects to a listening daemon or waits for the end of the archive
/// owner's startup.
/// Startup notifications are registered before connecting. Where lock
/// release has no notification, the address and lock are checked together
/// at intervals. A caller that hangs up (`hang_up`) ends the wait with
/// `Interrupted`, so a withdrawn request never reaches the daemon that
/// starts later.
pub(crate) fn wait_for_socket(
    daemon: &Address,
    until: Option<Instant>,
    hang_up: Option<&Connection>,
) -> io::Result<UnixStream> {
    use crate::socket::Wake;
    let path = daemon.socket.as_path();
    if let Some(directory) = path.parent() {
        crate::config::create_private_dir(directory)?;
    }
    let watch = crate::socket::Watch::new(path)?;
    watch.add_lock(daemon.archive.home())?;
    // Taken before the first look at whether the caller hung up, so a hang-up
    // after that look wakes the poll.
    let woken = hang_up.map(Connection::wake).transpose()?;
    let withdrawn = || {
        io::Error::new(
            io::ErrorKind::Interrupted,
            "the caller withdrew the request while the daemon was starting",
        )
    };
    loop {
        if hang_up.is_some_and(Connection::hung_up) {
            return Err(withdrawn());
        }
        let last_error = match connect_before(path, until) {
            Ok(socket) => return Ok(socket),
            Err(error) if is_down(&error) && daemon.archive.lock_held() => error.kind(),
            Err(error) => return Err(error),
        };
        let left = until.map(|until| until.saturating_duration_since(Instant::now()));
        let wake = if left == Some(Duration::ZERO) {
            Wake::TimedOut
        } else {
            watch.wait(woken, left)?
        };
        match wake {
            Wake::Changed => {}
            Wake::Woken => return Err(withdrawn()),
            Wake::TimedOut => {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    format!(
                        "the daemon did not serve before the deadline: {} (last connection error: {last_error})",
                        crate::protocol::refusal(&crate::daemon::phase::not_running(path)).message
                    ),
                ));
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
    THIS_PROCESS.get_or_init(|| caller);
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
    let policy = crate::commands::command(&request.operation).and_then(|command| {
        crate::daemon::handler::policy(
            command,
            &request.arguments,
            polylogue_model::authorship::Channel::Cli,
        )
        .ok()
    });
    budget(request, policy, parent_deadline_ms)
}

/// [`connection_deadline`] for a request whose policy the caller decoded on
/// its own channel.
fn budget(
    request: &command_surface::RunnableRequest,
    policy: Option<crate::daemon::handler::Policy>,
    parent_deadline_ms: Option<i64>,
) -> Option<Duration> {
    let command = crate::commands::command(&request.operation);
    let class = match (command, &policy) {
        (Some(command), Some(policy)) => policy.latency(command),
        (Some(command), None) => command.latency,
        (None, _) => command_surface::LatencyClass::Local,
    };
    let budget = match policy {
        Some(policy) if policy.changes_archive => None,
        Some(policy) => command_surface::Deadline::Default
            .connection_timeout(policy.read_duration(request.deadline, class)),
        None => request
            .deadline
            .connection_timeout(crate::commands::deadlines().get(class)),
    };
    match (
        budget,
        parent_deadline_ms.map(crate::daemon::execution::remaining),
    ) {
        (Some(request), Some(parent)) => Some(request.min(parent)),
        (request, parent) => request.or(parent),
    }
}

/// The socket of a single exchange. A cancelled tool call can hang it up,
/// and a successful display can acknowledge the answer on the same socket.
#[derive(Default)]
pub(crate) struct Connection {
    socket: OnceLock<(UnixStream, Option<Instant>)>,
    /// The reply on this socket, shared by every step of a streamed line.
    reply: OnceLock<String>,
    done: std::sync::atomic::AtomicBool,
    /// Signalled on hang-up, for a call still waiting for the daemon's socket.
    woken: OnceLock<(UnixStream, UnixStream)>,
}

impl Connection {
    pub(crate) fn reply_id(&self) -> Option<&str> {
        self.reply.get().map(String::as_str)
    }

    /// An acknowledgement is best effort. Never retry a read or reconnect to
    /// acknowledge it: only the original connection owns its proposed marks.
    pub(crate) fn displayed(&self, display: crate::protocol::wire::Displayed) {
        let Some(reply) = self.reply.get() else {
            return;
        };
        let mut line = serde_json::to_vec(&crate::protocol::wire::Display {
            reply: reply.clone(),
            displayed: display,
        })
        .expect("display acknowledgement serializes");
        line.push(b'\n');
        if let Some((socket, until)) = self.socket.get()
            && let Err(error) = crate::socket::send_until(
                socket,
                &line,
                until.unwrap_or_else(|| Instant::now() + crate::daemon::service::STOP_WAIT),
            )
        {
            eprintln!("polylogue: could not acknowledge display: {error}");
        }
    }

    pub(crate) fn exchange<'a>(
        &'a self,
        request: &'a command_surface::RunnableRequest,
    ) -> Exchange<'a> {
        Exchange {
            connection: Some(self),
            ..Exchange::new(request)
        }
    }

    pub(crate) fn call(
        &self,
        daemon: &Address,
        request: &command_surface::RunnableRequest,
    ) -> io::Result<Answer<Value>> {
        self.exchange(request).call_ready(daemon)
    }

    pub(crate) fn hang_up(&self) {
        self.done.store(true, std::sync::atomic::Ordering::SeqCst);
        if let Some((_, signal)) = self.woken.get() {
            // Hang-up is idempotent. Either an earlier close or this shutdown wakes the reader.
            signal.shutdown(std::net::Shutdown::Write).ok();
        }
        if let Some((connection, _)) = self.socket.get() {
            // The peer can close between observing the socket and cancelling it.
            connection.shutdown(std::net::Shutdown::Both).ok();
        }
    }

    fn hung_up(&self) -> bool {
        self.done.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// The descriptor a hang-up makes readable.
    fn wake(&self) -> io::Result<std::os::fd::BorrowedFd<'_>> {
        use std::os::fd::AsFd as _;
        if self.woken.get().is_none() {
            let pair = UnixStream::pair()?;
            self.woken.get_or_init(|| pair);
        }
        Ok(self.woken.get().expect("set above").0.as_fd())
    }

    fn watch(&self, connection: &UnixStream, until: Option<Instant>) -> io::Result<()> {
        if self.socket.set((connection.try_clone()?, until)).is_err() {
            return Err(io::Error::other("the exchange already has a socket"));
        }
        if self.hung_up() {
            connection.shutdown(std::net::Shutdown::Both)?;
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
    pub connection: Option<&'a Connection>,
}

impl<'a> Exchange<'a> {
    pub(crate) fn new(request: &'a command_surface::RunnableRequest) -> Self {
        Self::with(request, this_process(), None, None, || {
            connection_deadline(request, None)
        })
    }

    fn with(
        request: &'a command_surface::RunnableRequest,
        caller: command_surface::CallerEvidence,
        parent_deadline_ms: Option<i64>,
        connection: Option<&'a Connection>,
        budget: impl FnOnce() -> Option<Duration>,
    ) -> Self {
        // The protocol identity is computed (or read from its cache) before
        // the exchange's budget starts. A hook's budget starts earlier,
        // after the identity is ready (`hook::ready_now`).
        let _ = crate::protocol::wire::identity();
        Self {
            request,
            caller,
            parent_deadline_ms,
            budget: budget(),
            connection,
        }
    }

    fn request_line(&self, until: Option<Instant>) -> io::Result<Vec<u8>> {
        check_deadline(until)?;
        let outgoing = crate::protocol::wire::OutgoingRequest::new(
            self.request,
            self.caller.clone(),
            self.parent_deadline_ms,
        );
        let mut line = serde_json::to_vec(&outgoing).map_err(io::Error::other)?;
        line.push(b'\n');
        Ok(line)
    }

    /// Sends the request on `socket` and reads its reply: each event goes to
    /// `event`, which ends the call early by returning `true`; then the
    /// answer. `None` when `event` ended it.
    fn on(
        &self,
        socket: UnixStream,
        line: &[u8],
        until: Option<Instant>,
        event: impl FnMut(SseEvent) -> io::Result<bool>,
    ) -> io::Result<Option<Answer<Value>>> {
        if let Some(hang_up) = self.connection {
            hang_up.watch(&socket, until)?;
        }
        let mut socket = socket;
        if let Some(deadline) = until {
            crate::socket::send_until(&socket, line, deadline)?;
        } else {
            socket.write_all(line)?;
        }
        let reply = receive_reply(&mut socket, until, self.connection, event);
        // After the caller hangs up, the connection ends without its answer
        // because of the caller, not the daemon.
        let hung_up = self.connection.is_some_and(Connection::hung_up);
        let ended = |answer: &Answer<Value>| {
            answer
                .failure()
                .is_some_and(|failure| failure.is(polylogue_model::Code::NotRunning))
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
            reply => reply,
        }
    }

    fn deadline(&self) -> Option<Instant> {
        let now = Instant::now();
        let budget = self.budget.and_then(|budget| now.checked_add(budget));
        let parent = self
            .parent_deadline_ms
            .and_then(|deadline| now.checked_add(crate::daemon::execution::remaining(deadline)));
        budget.into_iter().chain(parent).min()
    }

    /// Connects to `socket` at once, without waiting for a daemon that is
    /// still starting, and takes the one answer.
    pub(crate) fn call(&self, socket: &Path) -> io::Result<Answer<Value>> {
        self.call_before(socket, self.deadline())
    }

    fn call_before(&self, socket: &Path, until: Option<Instant>) -> io::Result<Answer<Value>> {
        answer_down(
            socket,
            self.single_reply(until, || connect_before(socket, until)),
        )
    }

    fn single_reply(
        &self,
        until: Option<Instant>,
        connect: impl FnOnce() -> io::Result<UnixStream>,
    ) -> io::Result<Answer<Value>> {
        let line = self.request_line(until)?;
        self.on(connect()?, &line, until, refuse_events)
            .map(|answer| answer.expect("a call without events runs to its answer"))
    }

    /// The CLI and MCP both take an explicit socket immediately or wait
    /// for the selected archive to open. Both report a typed deadline failure.
    pub(crate) fn send(&self, target: &Target) -> io::Result<Answer<Value>> {
        match target {
            Target::Daemon(daemon) => self.call_ready(daemon),
            Target::Socket(path) => answer_with_deadline(self.call(path)),
        }
    }

    /// Connects once the archive's daemon listens, waiting for one still
    /// opening the archive within the budget.
    fn connect(&self, daemon: &Address, until: Option<Instant>) -> io::Result<UnixStream> {
        match connect_before(&daemon.socket, until) {
            Err(error) if is_down(&error) && daemon.archive.lock_held() => {
                eprintln!("polylogue: waiting for the daemon to finish opening the archive");
                wait_for_socket(daemon, until, self.connection)
            }
            result => result,
        }
    }

    /// [`Exchange::connect`], then the one answer; a deadline that passes,
    /// starting or answering, is the deadline failure.
    pub(crate) fn call_ready(&self, daemon: &Address) -> io::Result<Answer<Value>> {
        daemon.ready()?;
        let until = self.deadline();
        let answer = self.single_reply(until, || self.connect(daemon, until));
        match answer {
            Err(_) if self.connection.is_some_and(Connection::hung_up) => Ok(cancelled()),
            answer => answer_with_deadline(answer_down(&daemon.socket, answer)),
        }
    }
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

/// Reads a reply without sending display acknowledgements.
#[cfg(test)]
pub(crate) fn receive(
    input: &mut impl DeadlineRead,
    until: Option<Instant>,
    event: impl FnMut(SseEvent) -> io::Result<bool>,
) -> io::Result<Option<Answer<Value>>> {
    receive_reply(input, until, None, event)
}

fn receive_reply(
    input: &mut impl DeadlineRead,
    until: Option<Instant>,
    connection: Option<&Connection>,
    mut event: impl FnMut(SseEvent) -> io::Result<bool>,
) -> io::Result<Option<Answer<Value>>> {
    let mut decoder = SseDecoder::new();
    let mut bytes = [0; 8192];
    let mut first = true;
    loop {
        input.wait_until(until)?;
        let count = input.read(&mut bytes)?;
        check_deadline(until)?;
        if count == 0 {
            return Ok(Some(incomplete_reply()));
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
            if let (Some(connection), Some(id)) = (connection, &frame.id) {
                connection.reply.get_or_init(|| id.clone());
            }
            if frame.event == crate::protocol::stream::ANSWER_EVENT {
                let answer = serde_json::from_str(&frame.data)
                    .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
                check_deadline(until)?;
                return Ok(Some(answer));
            }
            if event(frame)? {
                return Ok(None);
            }
        }
    }
}

fn check_deadline(until: Option<Instant>) -> io::Result<()> {
    if until.is_some_and(|until| Instant::now() >= until) {
        Err(io::ErrorKind::TimedOut.into())
    } else {
        Ok(())
    }
}

/// The answer of a reply that ended before it.
fn incomplete_reply() -> Answer<Value> {
    Answer::error(crate::protocol::failure(
        polylogue_model::Code::NotRunning,
        "the connection closed before the final answer. Check daemon availability with `polylogue status`. A write may already have committed.",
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

/// Sends a finite request to a running daemon, without waiting for
/// one that is still starting. A deadline that passes is the deadline failure.
pub(crate) fn call(
    socket: &Path,
    request: &command_surface::RunnableRequest,
) -> io::Result<Answer<Value>> {
    answer_with_deadline(Exchange::new(request).call(socket))
}

/// A finite call to the existing daemon, without waiting for it to open.
pub(crate) fn call_with_budget(
    socket: &Path,
    request: &command_surface::RunnableRequest,
    budget: Duration,
) -> io::Result<Answer<Value>> {
    let until = Instant::now()
        .checked_add(budget)
        .ok_or(io::ErrorKind::InvalidInput)?;
    call_before(socket, request, until)
}

/// A hook's existing deadline bounds request encoding, connection and reply.
pub(crate) fn call_before(
    socket: &Path,
    request: &command_surface::RunnableRequest,
    until: Instant,
) -> io::Result<Answer<Value>> {
    Exchange {
        request,
        caller: this_process(),
        parent_deadline_ms: None,
        budget: None,
        connection: None,
    }
    .call_before(socket, Some(until))
}

/// The archive's daemon, or an explicit socket supplied to the CLI or MCP.
#[derive(Clone)]
pub(crate) enum Target {
    Daemon(Address),
    Socket(PathBuf),
}

impl Target {
    pub(crate) fn of(client: &crate::config::Client, socket: Option<&Path>) -> Self {
        match socket {
            Some(path) => Self::Socket(path.to_owned()),
            None => Self::Daemon(Address::of(&client.paths, &client.archive)),
        }
    }

    pub(crate) fn socket(&self) -> &Path {
        match self {
            Self::Daemon(address) => &address.socket,
            Self::Socket(path) => path,
        }
    }
}

/// Runs the exchange on a blocking thread and hangs it up on cancellation.
/// A `policy` the caller decoded on its own channel bounds the exchange;
/// without one the request's command-line policy does.
pub(crate) async fn call_as_bounded(
    target: &Target,
    request: &command_surface::RunnableRequest,
    policy: Option<crate::daemon::handler::Policy>,
    cancelled: &tokio_util::sync::CancellationToken,
    caller: command_surface::CallerEvidence,
    parent_deadline_ms: Option<i64>,
    hang_up: &std::sync::Arc<Connection>,
) -> io::Result<Answer<Value>> {
    let mut work =
        tokio::task::spawn_blocking({
            let (target, request, hang_up) = (target.clone(), request.clone(), hang_up.clone());
            move || {
                let exchange =
                    Exchange::with(&request, caller, parent_deadline_ms, Some(&hang_up), || {
                        match policy {
                            Some(policy) => budget(&request, Some(policy), parent_deadline_ms),
                            None => connection_deadline(&request, parent_deadline_ms),
                        }
                    });
                exchange.send(&target)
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
    Exchange::with(request, this_process(), None, None, || budget).stream(daemon, event)
}

impl Exchange<'_> {
    pub(crate) fn stream(
        &self,
        daemon: &Address,
        event: impl FnMut(SseEvent) -> io::Result<bool>,
    ) -> io::Result<Option<Answer<Value>>> {
        daemon.ready()?;
        let until = self.deadline();
        let line = self.request_line(until)?;
        match self.connect(daemon, until) {
            Ok(connection) => self.on(connection, &line, until, event),
            Err(error) => answer_down(&daemon.socket, Err(error)).map(Some),
        }
    }
}

#[cfg(test)]
mod tests;
