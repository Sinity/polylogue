//! An MCP server that the daemon finds older than itself replaces itself
//! with the installed program, inside the session its client already
//! holds (docs/agents.md, MCP server). A process keeps the binary it was
//! started with, so an agent session's MCP server outlives an activation;
//! the daemon then refuses its requests by their socket protocol, before
//! reading them. Instead of writing that refusal, the server stops admitting
//! replies to its output once every reply already admitted is written (a
//! later one is not written, and its request is handed over), then executes the program its environment
//! names now (`polylogue` on its `PATH`, or `POLYLOGUE_MCP_COMMAND`),
//! keeping its standard input and output, and hands the new process what
//! continues the session through an inherited anonymous file: the client's
//! `initialize` request under an id of its own, the `initialized`
//! notification, every request not yet answered (the refused ones among
//! them, which the daemon did not read), and the input bytes read but not
//! yet parsed. The new process answers that `initialize` to nobody, tells
//! the client its tools may have changed, and answers the requests. It
//! relaunches at most once: a server that cannot relaunch writes the
//! refusal, and one already relaunched, being the installed program, says
//! the daemon is not the installed build. A relaunched process that cannot read
//! what was handed over exits with the reason on standard error, so the
//! client reports a stopped server rather than waiting on its requests.
//!
//! So that no input byte is lost, the reader hands rmcp at most one line
//! per read, reads the descriptor only while holding the session, and the
//! relaunch takes the session before it executes. A request counts as
//! answered once its reply is written, not when it is handed over.
use serde_json::Value;
use std::ffi::OsString;
use std::fs::File;
use std::io::{self, Seek as _, Write as _};
use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, ready};
use tokio::io::unix::AsyncFd;
use tokio::io::{AsyncRead, ReadBuf};

/// The id the handed-over `initialize` request carries in the new process.
pub(super) const RELAUNCH_ID: &str = "polylogue-relaunch";
/// The variable naming the inherited file descriptor.
const HANDOFF: &str = "POLYLOGUE_MCP_HANDOFF";
/// Set in a relaunched process: it never relaunches again.
const RELAUNCHED: &str = "POLYLOGUE_MCP_RELAUNCHED";

/// How this process would relaunch, from its environment and arguments.
#[derive(Debug, Clone, Default)]
pub(crate) struct Relaunch {
    /// `POLYLOGUE_MCP_COMMAND`: the program that starts this MCP server.
    pub command: Option<OsString>,
    /// The arguments `polylogue` was run with, used when no command is set.
    pub arguments: Vec<OsString>,
    /// `PATH`, searched for the program.
    pub path: Option<OsString>,
    /// The file a previous process handed over, by descriptor.
    pub handoff: Option<i32>,
    /// This process is a relaunch.
    pub relaunched: bool,
    /// The explicitly configured private runtime directory for a handoff
    /// on systems without an anonymous memory file.
    #[cfg(not(target_os = "linux"))]
    pub scratch: Option<PathBuf>,
}

impl Relaunch {
    pub(crate) fn from_environment(
        environment: &crate::config::EnvSnapshot,
        arguments: Vec<OsString>,
    ) -> Self {
        Self {
            command: environment
                .get_os("POLYLOGUE_MCP_COMMAND")
                .filter(|command| !command.is_empty())
                .map(ToOwned::to_owned),
            arguments,
            path: environment.get_os("PATH").map(ToOwned::to_owned),
            handoff: environment
                .get_os(HANDOFF)
                .and_then(|fd| fd.to_str()?.parse().ok()),
            relaunched: environment.get_os(RELAUNCHED).is_some(),
            #[cfg(not(target_os = "linux"))]
            scratch: None,
        }
    }

    /// The executable file and arguments a relaunch runs, when one is found.
    fn target(&self) -> Option<(PathBuf, Vec<OsString>)> {
        let (program, arguments) = match &self.command {
            Some(command) => (command.clone(), Vec::new()),
            None => ("polylogue".into(), self.arguments.clone()),
        };
        let program = PathBuf::from(program);
        let executable = |path: &std::path::Path| {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::metadata(path)
                .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
        };
        if program.components().count() > 1 {
            return executable(&program).then_some((program, arguments));
        }
        std::env::split_paths(self.path.as_deref()?)
            .map(|directory| directory.join(&program))
            .find(|candidate| executable(candidate))
            .map(|found| (found, arguments))
    }
}

/// What the session has read that a new process needs to continue it.
#[derive(Debug, Default)]
pub(super) struct Session {
    initialize: Option<Vec<u8>>,
    /// Requests read and not yet answered, by id, in arrival order.
    pending: Vec<(Value, Vec<u8>)>,
    /// The bytes of the line rmcp is reading, handed to it already.
    partial: Vec<u8>,
    /// Bytes read from the descriptor and not yet handed to rmcp.
    unread: Vec<u8>,
    /// Standard input's flags before it was made non-blocking, restored
    /// before the image is replaced.
    stdin_flags: Option<rustix::fs::OFlags>,
}

impl Session {
    fn line(&mut self, line: Vec<u8>) {
        let Ok(message) = serde_json::from_slice::<Value>(&line) else {
            return;
        };
        let method = message["method"].as_str();
        match (method, message.get("id")) {
            (Some("initialize"), Some(_)) => self.initialize = Some(line),
            (Some(_), Some(id)) => self.pending.push((id.clone(), line)),
            (Some("notifications/cancelled"), None) => {
                let id = &message["params"]["requestId"];
                self.pending.retain(|(pending, _)| pending != id);
            }
            _ => {}
        }
    }

    /// The bytes that continue the session in a new process.
    fn handoff(&self) -> Option<Vec<u8>> {
        let mut initialize: Value = serde_json::from_slice(self.initialize.as_ref()?).ok()?;
        initialize["id"] = RELAUNCH_ID.into();
        let mut bytes = serde_json::to_vec(&initialize).ok()?;
        bytes.extend_from_slice(
            b"\n{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
        );
        for (_, line) in &self.pending {
            bytes.extend_from_slice(line);
        }
        bytes.extend_from_slice(&self.partial);
        bytes.extend_from_slice(&self.unread);
        Some(bytes)
    }
}

/// Standard input as rmcp reads it, through the shared session.
pub(super) struct Input {
    fd: AsyncFd<OwnedFd>,
    session: Arc<Mutex<Session>>,
    /// The flags to restore when the server ends.
    flags: rustix::fs::OFlags,
}

impl Input {
    /// Standard input, made non-blocking, after the bytes a previous
    /// process handed over. Fails when what was handed over cannot be
    /// read, or standard input cannot be polled (a regular file).
    #[allow(unsafe_code)]
    pub(super) fn stdin(relaunch: &Relaunch) -> io::Result<(Self, Arc<Mutex<Session>>)> {
        let mut session = Session::default();
        if let Some(handoff) = relaunch.handoff {
            // SAFETY: borrowed only for the check, which reads no data; a
            // descriptor that is not open fails it.
            let open =
                rustix::io::fcntl_getfd(unsafe { std::os::fd::BorrowedFd::borrow_raw(handoff) });
            if open.is_err() {
                return Err(io::Error::other(format!(
                    "{HANDOFF} names descriptor {handoff}, which is not open"
                )));
            }
            // SAFETY: the descriptor is open (checked above), was handed
            // over by the process this one replaced, and is used only here.
            let file = std::fs::File::from(unsafe { OwnedFd::from_raw_fd(handoff) });
            session.unread = std::io::Read::bytes(file)
                .collect::<io::Result<_>>()
                .map_err(|error| {
                    io::Error::other(format!("the handed-over session cannot be read: {error}"))
                })?;
        }
        let fd = std::os::fd::AsFd::as_fd(&std::io::stdin()).try_clone_to_owned()?;
        let flags = rustix::fs::fcntl_getfl(&fd)?;
        rustix::fs::fcntl_setfl(&fd, flags | rustix::fs::OFlags::NONBLOCK)?;
        session.stdin_flags = Some(flags);
        let session = Arc::new(Mutex::new(session));
        // SAFETY: this privately owned duplicate stays open and unchanged
        // until AsyncFd is dropped.
        let fd = match unsafe { AsyncFd::register(fd) }.map_err(io::Error::from) {
            Ok(fd) => fd,
            Err(error) => {
                let _ = rustix::fs::fcntl_setfl(std::io::stdin(), flags);
                return Err(error);
            }
        };
        Ok((
            Self {
                fd,
                session: Arc::clone(&session),
                flags,
            },
            session,
        ))
    }
}

impl Drop for Input {
    /// The description is shared with whoever else holds standard input.
    fn drop(&mut self) {
        let _ = rustix::fs::fcntl_setfl(self.fd.get_ref(), self.flags);
    }
}

impl AsyncRead for Input {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        loop {
            {
                let mut session = this
                    .session
                    .lock()
                    .expect("the session lock is not poisoned");
                if !session.unread.is_empty() {
                    let line_end = session
                        .unread
                        .iter()
                        .position(|byte| *byte == b'\n')
                        .map_or(session.unread.len(), |at| at + 1);
                    let take = line_end.min(buf.remaining());
                    let taken: Vec<u8> = session.unread.drain(..take).collect();
                    buf.put_slice(&taken);
                    session.partial.extend_from_slice(&taken);
                    if taken.last() == Some(&b'\n') {
                        let line = std::mem::take(&mut session.partial);
                        session.line(line);
                    }
                    return Poll::Ready(Ok(()));
                }
            }
            let mut guard = ready!(this.fd.poll_read_ready(cx))?;
            let mut session = this
                .session
                .lock()
                .expect("the session lock is not poisoned");
            let mut chunk = [0u8; 65536];
            match rustix::io::read(guard.get_inner(), &mut chunk) {
                Ok(0) => return Poll::Ready(Ok(())),
                Ok(n) => session.unread.extend_from_slice(&chunk[..n]),
                Err(rustix::io::Errno::AGAIN) => guard.clear_ready(),
                Err(rustix::io::Errno::INTR) => {}
                Err(error) => return Poll::Ready(Err(error.into())),
            }
        }
    }
}

/// Whether `message`, about to be written, is a tool result the daemon
/// refused because this process is another build than it.
pub(super) fn refused_as_another_build(message: &Value) -> bool {
    message["result"]["structuredContent"]["error"]["code"] == "daemon_protocol_mismatch"
}

/// Notes that the request `id` is answered.
pub(super) fn answered(session: &Mutex<Session>, id: &Value) {
    let mut session = session.lock().expect("the session lock is not poisoned");
    session.pending.retain(|(pending, _)| pending != id);
}

/// The replies being written, and whether the process is about to be
/// replaced. A reply is admitted to the output only while no relaunch is
/// under way, and a relaunch begins only when no reply is being written;
/// both are decided under one lock, so no reply starts between the last
/// check and the exec. A reply that waits for admission is not written by
/// this process: its request is still unanswered and is handed over.
#[derive(Debug, Default)]
pub(super) struct Writes {
    state: Mutex<WriteState>,
    changed: tokio::sync::Notify,
}

#[derive(Debug, Default)]
struct WriteState {
    unwritten: usize,
    relaunching: bool,
}

/// One reply being written; dropped once it is.
pub(super) struct Writing(Arc<Writes>);

impl Writes {
    fn state(&self) -> std::sync::MutexGuard<'_, WriteState> {
        self.state
            .lock()
            .expect("the write state lock is not poisoned")
    }

    /// Waits until `ready` holds for the state, then applies `then` under
    /// the same lock.
    async fn when(&self, ready: impl Fn(&WriteState) -> bool, then: impl FnOnce(&mut WriteState)) {
        let mut then = Some(then);
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            {
                let mut state = self.state();
                if ready(&state) {
                    if let Some(then) = then.take() {
                        then(&mut state);
                    }
                    return;
                }
            }
            changed.await;
        }
    }

    /// Admits one reply to the output once no relaunch is under way.
    pub(super) async fn admit(self: &Arc<Self>) -> Writing {
        self.when(|state| !state.relaunching, |state| state.unwritten += 1)
            .await;
        Writing(Arc::clone(self))
    }

    /// Waits until no reply is being written and stops admitting more.
    pub(super) async fn hold_for_relaunch(&self) {
        self.when(
            |state| state.unwritten == 0,
            |state| state.relaunching = true,
        )
        .await;
    }

    /// The relaunch did not happen: replies are admitted again.
    pub(super) fn abandon_relaunch(&self) {
        self.state().relaunching = false;
        self.changed.notify_waiters();
    }
}

impl Drop for Writing {
    fn drop(&mut self) {
        self.0.state().unwritten -= 1;
        self.0.changed.notify_waiters();
    }
}

/// The notification a relaunched process sends once the handed-over
/// `initialize` is answered: the client holds the tool list of the build
/// it started with.
pub(super) fn tools_changed() -> rmcp::service::TxJsonRpcMessage<rmcp::RoleServer> {
    serde_json::from_value(serde_json::json!({
        "jsonrpc": "2.0",
        "method": "notifications/tools/list_changed",
    }))
    .expect("the tool list notification is a server message")
}

#[cfg(target_os = "linux")]
fn handoff_file(_relaunch: &Relaunch) -> io::Result<File> {
    let fd = rustix::fs::memfd_create("polylogue-mcp-handoff", rustix::fs::MemfdFlags::CLOEXEC)?;
    Ok(File::from(fd))
}

#[cfg(not(target_os = "linux"))]
fn handoff_file(relaunch: &Relaunch) -> io::Result<File> {
    let directory = relaunch
        .scratch
        .as_ref()
        .ok_or_else(|| io::Error::other("MCP relaunch has no private runtime directory"))?;
    crate::config::create_private_dir(directory)?;
    let (file, path) = tempfile::NamedTempFile::new_in(directory)?.into_parts();
    path.close()?;
    Ok(file)
}

fn prepare_handoff(relaunch: &Relaunch, bytes: &[u8]) -> io::Result<File> {
    let mut file = handoff_file(relaunch)?;
    file.write_all(bytes)?;
    file.rewind()?;
    Ok(file)
}

/// Replaces this process with the relaunch target, continuing the session;
/// returns only when it cannot, saying why, and the caller writes the
/// refusal instead.
pub(super) fn replace(relaunch: &Relaunch, session: &Mutex<Session>) -> io::Error {
    use std::os::unix::process::CommandExt as _;
    if relaunch.relaunched {
        return io::Error::other("this MCP server was relaunched already");
    }
    let Some((program, arguments)) = relaunch.target() else {
        return io::Error::other("no program to relaunch was found");
    };
    // Held until the image is replaced: no input is read meanwhile.
    let session = session.lock().expect("the session lock is not poisoned");
    let Some(bytes) = session.handoff() else {
        return io::Error::other("the session has no initialize request to hand over");
    };
    let file = match prepare_handoff(relaunch, &bytes) {
        Ok(file) => file,
        Err(error) => return error,
    };
    let mut command = std::process::Command::new(&program);
    command
        .args(arguments)
        .env(HANDOFF, file.as_raw_fd().to_string())
        .env(RELAUNCHED, "1");
    // Keep the descriptor private through preparation and give it to the
    // replacement image only once the handoff is ready.
    if let Err(error) = rustix::io::fcntl_setfd(&file, rustix::io::FdFlags::empty()) {
        return error.into();
    }
    if let Some(flags) = session.stdin_flags {
        let _ = rustix::fs::fcntl_setfl(std::io::stdin(), flags);
    }
    let error = command.exec();
    if let Some(flags) = session.stdin_flags {
        let _ = rustix::fs::fcntl_setfl(std::io::stdin(), flags | rustix::fs::OFlags::NONBLOCK);
    }
    drop(session);
    error
}

#[cfg(test)]
mod tests;
