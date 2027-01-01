//! Codex's shared app-server: the connection acts and the status reader use,
//! and the reader that turns thread statuses into registry lines.

use super::line;
use polylogue_model::JsonExt as _;
use polylogue_model::SessionId;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Whether Codex's app-server answers, as the status reader last found it:
/// the reason its last connection failed, until one succeeds. Acts that
/// would reach the app-server read it and report it unavailable at once
/// rather than waiting on a socket known not to answer; daemon status shows
/// it.
#[derive(Debug, Clone, Default)]
pub(crate) struct CodexReach(std::sync::Arc<std::sync::Mutex<Option<(PathBuf, String)>>>);

impl CodexReach {
    fn failed(&self, socket: &Path, reason: String) {
        *polylogue_model::unpoisoned(self.0.lock()) = Some((socket.to_owned(), reason));
    }

    fn connected(&self) {
        *polylogue_model::unpoisoned(self.0.lock()) = None;
    }

    /// Why the app-server behind `socket` cannot be reached now, if the
    /// reader found so.
    pub(crate) fn unavailable(&self, socket: &Path) -> Option<String> {
        polylogue_model::unpoisoned(self.0.lock())
            .as_ref()
            .filter(|(failed, _)| failed == socket)
            .map(|(_, reason)| reason.clone())
    }

    /// Why the app-server cannot be reached now, for daemon status.
    pub(crate) fn reason(&self) -> Option<String> {
        polylogue_model::unpoisoned(self.0.lock())
            .as_ref()
            .map(|(_, reason)| reason.clone())
    }
}

/// How long the Codex status reader waits for one answer from the
/// app-server before it drops the connection and connects again later.
const CODEX_ANSWER: Duration = Duration::from_secs(2);

#[derive(Debug, thiserror::Error)]
#[error("codex app-server refused {method}: {error}")]
pub(crate) struct CodexRefusal {
    pub(crate) method: String,
    error: Value,
}

/// An act that may have reached Codex's app-server: a frame that did not go
/// out whole, or a request sent whose answer did not come.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub(crate) struct CodexUnsure(String);

/// A JSON-RPC connection to Codex's shared app-server over its control
/// socket. The socket speaks WebSocket (Codex 0.174's `app-server --listen
/// unix://`): each JSON-RPC message is one text frame. One reader thread
/// takes frames as they come; requests and answers are written between its
/// reads.
pub(crate) struct CodexConnection {
    socket:
        std::sync::Arc<std::sync::Mutex<tungstenite::WebSocket<std::os::unix::net::UnixStream>>>,
    lines: crossbeam_channel::Receiver<Value>,
    open: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Why the reader ended the connection, when it was for a reason of its
    /// own (a message over the size limit).
    ended: std::sync::Arc<std::sync::Mutex<Option<String>>>,
    /// Writers waiting for the connection, whom the reader lets in first.
    writers: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    /// A frame did not go out whole, so the connection was dropped.
    abandoned: bool,
    next_id: u64,
    /// Notifications and server requests that arrived while an answer was
    /// awaited, in arrival order.
    pending: Vec<Value>,
    /// The app-server's user agent from `initialize`: which Codex answered.
    pub(crate) user_agent: String,
}

/// How long the reader holds the connection for one read before it lets a
/// writer in.
const CODEX_READ_SLICE: Duration = Duration::from_millis(20);

/// The largest WebSocket frame or message read from Codex's app-server.
/// `thread/resume` answers with every turn of a thread, so this bounds the
/// threads Polylogue can reattach to; long Codex threads reach hundreds of
/// megabytes of events, whose turns are a fraction of that. The library
/// checks a frame's declared length against it before reserving room, and
/// a message is held about three times over (frame, text, parsed value), so
/// this stays well inside the daemon's memory limit. A thread whose answer
/// is larger is refused with a reason naming the limit.
const CODEX_MESSAGE_LIMIT: usize = 1 << 30;

/// Why a Codex app-server could not be talked to: its control socket does
/// not speak the WebSocket JSON-RPC this Polylogue speaks.
#[derive(Debug, thiserror::Error)]
#[error(
    "Codex's app-server control socket {socket} did not accept a WebSocket JSON-RPC connection \
     ({cause}); Polylogue speaks the transport of Codex 0.174's `app-server --listen unix://`"
)]
pub(crate) struct CodexTransport {
    socket: String,
    cause: String,
}

impl CodexConnection {
    /// Connects to the control socket at `socket` and initializes the
    /// session. A socket that refuses the WebSocket upgrade, or a peer that
    /// does not answer `initialize`, is refused with [`CodexTransport`].
    pub(crate) fn open(socket: &Path) -> std::io::Result<Self> {
        Self::open_with(socket, Value::Null)
    }

    /// The same, opted into the app-server's experimental methods (its
    /// thread queue, `thread/queue/*`).
    pub(crate) fn open_experimental(socket: &Path) -> std::io::Result<Self> {
        Self::open_with(socket, json!({"experimentalApi": true}))
    }

    fn open_with(socket: &Path, capabilities: Value) -> std::io::Result<Self> {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};
        let refused = |cause: String| {
            std::io::Error::other(CodexTransport {
                socket: socket.display().to_string(),
                cause,
            })
        };
        let stream = crate::socket::connect_within(socket, CODEX_ANSWER)?;
        stream.set_read_timeout(Some(CODEX_ANSWER))?;
        stream.set_write_timeout(Some(CODEX_ANSWER))?;
        let limits = tungstenite::protocol::WebSocketConfig::default()
            .max_message_size(Some(CODEX_MESSAGE_LIMIT))
            .max_frame_size(Some(CODEX_MESSAGE_LIMIT));
        let (websocket, _) =
            tungstenite::client::client_with_config("ws://localhost/", stream, Some(limits))
                .map_err(|error| refused(format!("handshake: {error}")))?;
        websocket
            .get_ref()
            .set_read_timeout(Some(CODEX_READ_SLICE))?;
        let socket_handle = Arc::new(Mutex::new(websocket));
        let open = Arc::new(AtomicBool::new(true));
        let ended = Arc::new(Mutex::new(None));
        let writers = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (sender, lines) = crossbeam_channel::unbounded();
        {
            let socket_handle = Arc::clone(&socket_handle);
            let open = Arc::clone(&open);
            let ended = Arc::clone(&ended);
            let writers = Arc::clone(&writers);
            polylogue_model::spawn_named("polylogue-codex", move || {
                // The connection is closed however the reader ends, a panic
                // included.
                struct Closes(Arc<AtomicBool>);
                impl Drop for Closes {
                    fn drop(&mut self) {
                        self.0.store(false, Ordering::Release);
                    }
                }
                let _closes: Closes = Closes(Arc::clone(&open));
                while open.load(Ordering::Acquire) {
                    // A writer waiting for the connection goes first: the
                    // lock is not fair, and a reader taking it back after
                    // each slice could keep a writer out for seconds.
                    if writers.load(Ordering::Acquire) > 0 {
                        std::thread::sleep(CODEX_READ_SLICE / 4);
                        continue;
                    }
                    let read = polylogue_model::unpoisoned(socket_handle.lock()).read();
                    match read {
                        Ok(tungstenite::Message::Text(text)) => {
                            if let Ok(value) = serde_json::from_str::<Value>(text.as_str())
                                && sender.send(value).is_err()
                            {
                                break;
                            }
                        }
                        Ok(tungstenite::Message::Close(_)) => break,
                        Ok(_) => {}
                        Err(tungstenite::Error::Io(error))
                            if matches!(
                                error.kind(),
                                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                            ) =>
                        {
                            // Let a writer in between reads.
                            std::thread::yield_now();
                        }
                        Err(tungstenite::Error::Capacity(cause)) => {
                            *polylogue_model::unpoisoned(ended.lock()) = Some(format!(
                                "Codex's app-server sent a message larger than the {} MiB \
                                 Polylogue reads ({cause}); the thread stays readable \
                                 through its transcript",
                                CODEX_MESSAGE_LIMIT >> 20
                            ));
                            break;
                        }
                        Err(_) => break,
                    }
                }
            })?;
        }
        let mut connection = Self {
            socket: socket_handle,
            lines,
            open,
            ended,
            writers,
            abandoned: false,
            next_id: 0,
            pending: Vec::new(),
            user_agent: String::new(),
        };
        let mut initialize =
            json!({"clientInfo": {"name": "polylogue", "version": env!("CARGO_PKG_VERSION")}});
        if !capabilities.is_null() {
            initialize["capabilities"] = capabilities;
        }
        let answer = connection
            .call("initialize", initialize)
            .map_err(|error| refused(format!("initialize: {error}")))?;
        connection.user_agent = answer.str("userAgent").unwrap_or_default().to_owned();
        connection.notify("initialized", Value::Null)?;
        Ok(connection)
    }

    /// Sends one message. One that does not go out whole drops the
    /// connection: its rest stays in the WebSocket library's write buffer,
    /// and anything later written on the connection (another act, the reply
    /// to a ping, the close) would send it after it was reported failed.
    /// Such a message may have reached the app-server ([`CodexUnsure`]); one
    /// refused before anything was written did not.
    fn send(
        &mut self,
        message: &Value,
        before: Option<&crate::hosting::BeforeSend<'_>>,
    ) -> std::io::Result<()> {
        use std::sync::atomic::Ordering;
        let text = serde_json::to_string(message)?;
        self.writers.fetch_add(1, Ordering::AcqRel);
        let mut socket = polylogue_model::unpoisoned(self.socket.lock());
        self.writers.fetch_sub(1, Ordering::AcqRel);
        if !self.open.load(Ordering::Acquire) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotConnected,
                self.why_closed("the connection to Codex's app-server is closed"),
            ));
        }
        if let Some(before) = before {
            before()?;
        }
        let Err(error) = socket.send(tungstenite::Message::text(text)) else {
            return Ok(());
        };
        // Shut down under the lock, so the reader thread writes nothing in
        // between.
        self.open.store(false, Ordering::Release);
        self.abandoned = true;
        // Preserve the write failure that made this connection unusable.
        socket.get_ref().shutdown(std::net::Shutdown::Both).ok();
        Err(match error {
            tungstenite::Error::Io(cause) => std::io::Error::new(
                cause.kind(),
                CodexUnsure(format!(
                    "a message to Codex's app-server did not go out whole: {cause}"
                )),
            ),
            refused => std::io::Error::other(refused),
        })
    }

    /// `what`, with the reason the reader ended the connection, if it did.
    fn why_closed(&self, what: &str) -> String {
        match &*polylogue_model::unpoisoned(self.ended.lock()) {
            Some(reason) => format!("{what}: {reason}"),
            None => what.to_owned(),
        }
    }

    /// Whether this side dropped the connection after a message did not go
    /// out whole; the app-server may still hold what it was serving.
    pub(crate) fn abandoned(&self) -> bool {
        self.abandoned
    }

    pub(crate) fn notify(&mut self, method: &str, params: Value) -> std::io::Result<()> {
        let mut message = json!({"jsonrpc": "2.0", "method": method});
        if !params.is_null() {
            message["params"] = params;
        }
        self.send(&message, None)
    }

    /// Sends a request and waits for its answer; messages that arrive
    /// meanwhile are kept for [`Self::take_pending`].
    pub(crate) fn call(&mut self, method: &str, params: Value) -> std::io::Result<Value> {
        self.call_before(method, params, None)
    }

    /// Never attribute a status to the requested thread on the strength
    /// of the request alone.
    fn read_thread(&mut self, thread: &str) -> std::io::Result<Value> {
        let read = self.call(
            "thread/read",
            json!({"threadId": thread, "includeTurns": false}),
        )?;
        let invalid = || {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Codex did not identify the requested thread and its status",
            )
        };
        if read.pointer("/thread/id").and_then(Value::as_str) != Some(thread) {
            return Err(invalid());
        }
        if read
            .pointer("/thread/status/type")
            .and_then(Value::as_str)
            .is_none()
        {
            return Err(invalid());
        }
        Ok(read)
    }

    /// A standalone TUI consumes the same queue, but subscribing would load
    /// a second copy of its thread in the server. The caller must independently
    /// verify the TUI before writing to an unsubscribed queue.
    pub(crate) fn queue_target(&mut self, thread: &str) -> std::io::Result<(Value, bool)> {
        let read = self.read_thread(thread)?;
        if Self::loaded(&read)?.is_none() {
            return Ok((read, false));
        }
        self.subscribe(thread).map(|resumed| (resumed, true))
    }

    /// Subscribe to a thread the server still holds. A stored host record
    /// or an earlier probe alone cannot authorize loading a stopped thread.
    pub(crate) fn subscribe_loaded(&mut self, thread: &str) -> std::io::Result<Value> {
        if self.loaded_thread(thread)?.is_none() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "the Codex thread is no longer loaded",
            ));
        }
        self.subscribe(thread)
    }

    fn subscribe(&mut self, thread: &str) -> std::io::Result<Value> {
        let resumed = self.call("thread/resume", json!({"threadId": thread}))?;
        if resumed.pointer("/thread/id").and_then(Value::as_str) != Some(thread) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Codex subscribed to a different thread",
            ));
        }
        Ok(resumed)
    }

    /// Whether a loaded thread is idle. Only an explicit notLoaded is absence.
    pub(crate) fn loaded_thread(&mut self, thread: &str) -> std::io::Result<Option<bool>> {
        Self::loaded(&self.read_thread(thread)?)
    }

    fn loaded(read: &Value) -> std::io::Result<Option<bool>> {
        match read["thread"]["status"].str("type") {
            Some("active") => Ok(Some(false)),
            Some("idle") => Ok(Some(true)),
            Some("notLoaded") => Ok(None),
            _ => Err(std::io::Error::other(
                "Codex did not confirm a loaded thread",
            )),
        }
    }

    pub(crate) fn call_before(
        &mut self,
        method: &str,
        params: Value,
        before: Option<&crate::hosting::BeforeSend<'_>>,
    ) -> std::io::Result<Value> {
        self.next_id += 1;
        let id = self.next_id;
        self.send(
            &json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}),
            before,
        )?;
        let deadline = Instant::now() + CODEX_ANSWER;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            // The request went out: without an answer it may have been
            // acted on.
            let message = self.lines.recv_timeout(left).map_err(|error| {
                std::io::Error::new(
                    match error {
                        crossbeam_channel::RecvTimeoutError::Timeout => {
                            std::io::ErrorKind::TimedOut
                        }
                        crossbeam_channel::RecvTimeoutError::Disconnected => {
                            std::io::ErrorKind::UnexpectedEof
                        }
                    },
                    CodexUnsure(
                        self.why_closed(&format!("codex app-server did not answer {method}")),
                    ),
                )
            })?;
            if message.u64("id") == Some(id) && message.get("method").is_none() {
                if let Some(error) = message.get("error") {
                    return Err(std::io::Error::other(CodexRefusal {
                        method: method.into(),
                        error: error.clone(),
                    }));
                }
                return Ok(message.get("result").cloned().unwrap_or(Value::Null));
            }
            self.pending.push(message);
        }
    }

    /// Answers a request the app-server sent.
    pub(crate) fn answer(&mut self, id: &Value, result: Value) -> std::io::Result<()> {
        self.send(&json!({"jsonrpc": "2.0", "id": id, "result": result}), None)
    }

    /// The next notification or server request, waiting up to `timeout`
    /// or until `stop` fires.
    pub(crate) fn next(
        &mut self,
        timeout: Duration,
        stop: &crossbeam_channel::Receiver<()>,
    ) -> WaitOutcome<Value> {
        if !self.pending.is_empty() {
            return WaitOutcome::Arrived(self.pending.remove(0));
        }
        crossbeam_channel::select! {
            recv(self.lines) -> message => match message {
                Ok(message) => WaitOutcome::Arrived(message),
                Err(_) => WaitOutcome::Closed,
            },
            recv(stop) -> _ => WaitOutcome::Stopped,
            default(timeout) => WaitOutcome::Quiet,
        }
    }

    /// Whether the connection to the app-server is still open.
    pub(crate) fn is_running(&mut self) -> bool {
        self.open.load(std::sync::atomic::Ordering::Acquire)
    }

    /// The notifications and server requests received so far.
    pub(crate) fn take_pending(&mut self) -> Vec<Value> {
        while let Ok(message) = self.lines.try_recv() {
            self.pending.push(message);
        }
        std::mem::take(&mut self.pending)
    }
}

impl Drop for CodexConnection {
    fn drop(&mut self) {
        // Tell the reader to stop before competing for its lock. Otherwise
        // an idle reader can reacquire it every slice and starve close.
        // Never flush a frame left behind by a failed send.
        if self.open.swap(false, std::sync::atomic::Ordering::AcqRel) {
            let mut socket = polylogue_model::unpoisoned(self.socket.lock());
            // Drop cannot retry a close handshake after the peer has disconnected.
            socket.close(None).and_then(|()| socket.flush()).ok();
        }
    }
}

/// The word a Codex thread status states: the first active flag
/// (`waitingOnApproval`, `waitingOnUserInput`), else its type (`active`,
/// `idle`, `systemError`, `notLoaded`).
pub(crate) fn codex_status_word(status: &Value) -> Option<String> {
    status
        .array("activeFlags")
        .and_then(|flags| flags.first())
        .or_else(|| status.get("type"))
        .and_then(Value::as_str)
        .map(str::to_owned)
}

/// What a wait on the Codex app-server ended with.
#[derive(Debug, PartialEq)]
pub(crate) enum WaitOutcome<T> {
    Arrived(T),
    /// Nothing within the wait.
    Quiet,
    /// The app-server closed the connection.
    Closed,
    /// The reader's stop signal fired.
    Stopped,
}

/// The Codex status reader: while Codex's app-server control socket
/// exists, it lists the loaded threads and their statuses and writes one
/// registry line per thread whose status changed, the status object whole.
/// A thread that leaves the loaded list is written `notLoaded`.
pub(crate) struct CodexStatus {
    socket: PathBuf,
    reach: CodexReach,
    connection: Option<CodexConnection>,
    seen: BTreeMap<String, Value>,
    /// After a failed connection: how long the reader waits before
    /// connecting again, and when it may.
    backoff: Duration,
    retry_at: Option<Instant>,
}

/// The first wait after a failed Codex connection, and the longest.
const CODEX_RETRY_FIRST: Duration = Duration::from_secs(1);
const CODEX_RETRY_MAX: Duration = Duration::from_secs(60);

/// The wait before the next connection after one more failure.
pub(crate) fn next_codex_backoff(previous: Duration) -> Duration {
    (previous * 2).clamp(CODEX_RETRY_FIRST, CODEX_RETRY_MAX)
}

impl CodexStatus {
    pub(crate) fn new(socket: PathBuf, reach: CodexReach) -> Self {
        Self {
            socket,
            reach,
            connection: None,
            seen: BTreeMap::new(),
            backoff: Duration::ZERO,
            retry_at: None,
        }
    }

    /// Drops the connection and waits longer before the next one, so a
    /// silent or failing app-server never turns into a stream of attempts.
    /// The first failure after a working connection, or after start, is
    /// logged with its reason; the retries that follow are not.
    fn connection_failed(&mut self, reason: &dyn std::fmt::Display) {
        self.reach.failed(&self.socket, reason.to_string());
        if self.backoff.is_zero() {
            polylogue_store::log!(
                warning,
                "codex status reader: no connection to the app-server: {reason}"
            );
        }
        self.connection = None;
        self.backoff = next_codex_backoff(self.backoff);
        self.retry_at = Some(Instant::now() + self.backoff);
    }

    /// Lines for thread statuses that changed since the last read. One
    /// connection serves every read while the app-server answers.
    pub(crate) fn read(
        &mut self,
        now: jiff::Timestamp,
        stop: &crossbeam_channel::Receiver<()>,
    ) -> Option<Vec<Value>> {
        if !matches!(stop.try_recv(), Err(crossbeam_channel::TryRecvError::Empty)) {
            return None;
        }
        if !self.socket.exists() {
            // Nothing listens: an act's own connection fails at once, and
            // a workstation without Codex is not a failure to report.
            self.reach.connected();
            self.connection = None;
            self.backoff = Duration::ZERO;
            self.retry_at = None;
            return Some(self.forget_all(now));
        }
        if self.connection.is_none() {
            if self.retry_at.is_some_and(|at| Instant::now() < at) {
                return Some(Vec::new());
            }
            match CodexConnection::open(&self.socket) {
                Ok(connection) => {
                    if !self.backoff.is_zero() {
                        polylogue_store::log!(
                            info,
                            "codex status reader: connected to {}",
                            connection.user_agent
                        );
                    }
                    self.connection = Some(connection);
                }
                Err(error) => {
                    self.connection_failed(&error);
                    return Some(Vec::new());
                }
            }
        }
        let Some(connection) = self.connection.as_mut() else {
            return Some(Vec::new());
        };
        match Self::statuses(connection, stop) {
            Ok(None) => None,
            Ok(Some(current)) => {
                self.reach.connected();
                self.backoff = Duration::ZERO;
                self.retry_at = None;
                Some(self.changes(current, now))
            }
            Err(error) => {
                self.connection_failed(&error);
                Some(Vec::new())
            }
        }
    }

    /// Every loaded thread's status now, by thread ID.
    fn statuses(
        connection: &mut CodexConnection,
        stop: &crossbeam_channel::Receiver<()>,
    ) -> std::io::Result<Option<BTreeMap<String, Value>>> {
        // A partial list would mark every unseen thread as unloaded.
        let stopped = || !matches!(stop.try_recv(), Err(crossbeam_channel::TryRecvError::Empty));
        let mut threads = Vec::new();
        let mut cursor = Value::Null;
        loop {
            if stopped() {
                return Ok(None);
            }
            let page = connection.call("thread/loaded/list", json!({"cursor": cursor}))?;
            let invalid = || {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "incomplete Codex loaded thread list",
                )
            };
            for id in page.array("data").ok_or_else(invalid)? {
                threads.push(
                    id.as_str()
                        .filter(|id| !id.is_empty())
                        .ok_or_else(invalid)?
                        .to_owned(),
                );
            }
            match page.get("nextCursor") {
                Some(next) if next.is_string() && next != &cursor => cursor = next.clone(),
                Some(Value::Null) | None => break,
                _ => return Err(invalid()),
            }
        }
        let mut out = BTreeMap::new();
        for thread in threads {
            if stopped() {
                return Ok(None);
            }
            let read = connection.read_thread(&thread)?;
            let status = read["thread"]["status"].clone();
            out.insert(thread, status);
        }
        // Status changes announced meanwhile are already in the reads.
        connection.take_pending();
        Ok(Some(out))
    }

    fn changes(&mut self, current: BTreeMap<String, Value>, now: jiff::Timestamp) -> Vec<Value> {
        let mut out = Vec::new();
        for (thread, status) in &current {
            if self.seen.get(thread) != Some(status)
                && let Some(line) = codex_line(thread, status, now)
            {
                out.push(line);
            }
        }
        for thread in self.seen.keys() {
            if !current.contains_key(thread)
                && let Some(line) = codex_line(thread, &json!({"type": "notLoaded"}), now)
            {
                out.push(line);
            }
        }
        self.seen = current;
        out
    }

    /// Waits up to `timeout`, or until `stop` fires, for a
    /// `thread/status/changed` notification and returns its line when the
    /// status changed; without a connection it waits only for `stop`.
    pub(crate) fn next_change(
        &mut self,
        timeout: Duration,
        now: jiff::Timestamp,
        stop: &crossbeam_channel::Receiver<()>,
    ) -> WaitOutcome<Value> {
        let Some(connection) = self.connection.as_mut() else {
            return match stop.recv_timeout(timeout) {
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => WaitOutcome::Quiet,
                Ok(()) | Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                    WaitOutcome::Stopped
                }
            };
        };
        let message = match connection.next(timeout, stop) {
            WaitOutcome::Arrived(message) => message,
            WaitOutcome::Closed => {
                self.connection_failed(&"the app-server closed the connection");
                return WaitOutcome::Closed;
            }
            other @ (WaitOutcome::Quiet | WaitOutcome::Stopped) => return other,
        };
        self.status_change(&message, now)
            .map_or(WaitOutcome::Quiet, WaitOutcome::Arrived)
    }

    /// The line for a `thread/status/changed` notification whose status
    /// differs from the one already seen.
    fn status_change(&mut self, message: &Value, now: jiff::Timestamp) -> Option<Value> {
        if message.str("method") != Some("thread/status/changed") {
            return None;
        }
        let params = message.get("params")?;
        let thread = params.get("threadId")?.as_str()?.to_owned();
        let status = params.get("status")?.clone();
        if self.seen.get(&thread) == Some(&status) {
            return None;
        }
        let line = codex_line(&thread, &status, now);
        self.seen.insert(thread, status);
        line
    }

    fn forget_all(&mut self, now: jiff::Timestamp) -> Vec<Value> {
        self.changes(BTreeMap::new(), now)
    }
}

fn codex_line(thread: &str, status: &Value, now: jiff::Timestamp) -> Option<Value> {
    let session = SessionId::parse(&format!("codex:{thread}")).ok()?;
    let word = codex_status_word(status)?;
    Some(line(
        "registry",
        "ThreadStatus",
        &session,
        now,
        json!({"status": word, "registry": {"threadId": thread, "status": status}}),
    ))
}

#[cfg(test)]
mod tests;
