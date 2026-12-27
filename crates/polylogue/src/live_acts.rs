//! The daemon's state for live-session acts: the mailbox directory, the
//! resumed runs in progress, and hosted sessions, the
//! sessions Polylogue started or attached to through a harness's control
//! protocol and holds a connection to. The acts themselves are in
//! `daemon::service::acts`.

use crate::hosting::{BeforeSend, SendFailure};
use crate::live_events::{CodexConnection, CodexRefusal, CodexUnsure};
use polylogue_model::JsonExt as _;
use polylogue_model::LockExt as _;
use polylogue_model::SessionId;
use polylogue_model::live::LiveFacts;
use polylogue_model::live::channel::{Probe, Running};
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

#[cfg(test)]
mod tests;

/// A message to a session that is not running, run through the harness's
/// headless resume.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResumeRun {
    pub session: SessionId,
    pub delivery: String,
    pub argv: Vec<String>,
    pub cwd: PathBuf,
}

/// The harness's headless resume command line for a session, when the
/// harness declares one; an error for a native ID it does not issue.
pub(crate) fn headless_resume(
    session: &SessionId,
    text: &str,
) -> Result<Option<Vec<String>>, polylogue_model::live::channel::UnsafeNativeId> {
    match polylogue_model::live::channel::harness(session.origin().as_str()) {
        Some(harness) => harness.resume_command(session.native().as_str(), Some(text)),
        None => Ok(None),
    }
}

/// A Codex thread Polylogue started on the shared app-server, with the
/// connection that started it: requests the app-server sends for the
/// thread (approvals, questions) arrive on it, and the turn now running is
/// tracked from its notifications.
pub(crate) struct HostedCodex {
    connection: CodexConnection,
    /// A fresh identity even after a daemon restart. Request IDs are
    /// numbered per connection.
    connection_id: String,
    /// The control socket it was reached through, to connect again after
    /// this side dropped the connection.
    socket: PathBuf,
    thread: String,
    turn: Option<String>,
    /// Requests awaiting an answer, oldest first: (request ID, method,
    /// parameters).
    requests: VecDeque<(Value, String, Value)>,
    facts: crate::live_events::StreamFacts,
    /// Stream lines not taken by [`LiveActs::stream_lines`] yet.
    stream: Vec<Value>,
    /// The end of this connection is among them.
    closed: bool,
}

impl HostedCodex {
    /// Starts an empty thread in `cwd`; its first turn is a [`Self::send`]
    /// made once that turn's delivery is recorded.
    pub(crate) fn create(socket: &Path, cwd: &str) -> std::io::Result<Self> {
        let mut connection = CodexConnection::open(socket)?;
        let started = connection.call("thread/start", json!({"cwd": cwd}))?;
        let thread = started
            .pointer("/thread/id")
            .and_then(Value::as_str)
            .ok_or_else(|| std::io::Error::other("thread/start answered no thread"))?
            .to_owned();
        let mut hosted = Self::over(connection, socket, thread, None);
        hosted.observed("connected", json!({"resumed": false}));
        Ok(hosted)
    }

    /// Connects again to a thread the shared app-server kept, after a
    /// daemon restart: `thread/resume` subscribes this connection to it.
    pub(crate) fn reattach(socket: &Path, thread: &str) -> std::io::Result<(Self, Vec<String>)> {
        let mut connection = CodexConnection::open(socket)?;
        let resumed = connection.subscribe_loaded(thread)?;
        let turns = resumed
            .pointer("/thread/turns")
            .and_then(Value::as_array)
            .map_or(&[][..], Vec::as_slice);
        let turn = turns
            .last()
            .filter(|turn| turn["status"] == "inProgress")
            .and_then(|turn| turn["id"].as_str())
            .map(str::to_owned);
        let accepted = turns
            .iter()
            .filter_map(|turn| turn["items"].as_array())
            .flatten()
            .filter(|item| item["type"] == "userMessage")
            .filter_map(|item| item["clientId"].as_str().map(str::to_owned))
            .collect();
        let mut hosted = Self::over(connection, socket, thread.to_owned(), turn);
        hosted.observed(
            "connected",
            json!({"resumed": true,
                "gap": "what the app-server sent between the last connection and this one was not received"}),
        );
        Ok((hosted, accepted))
    }

    fn over(
        connection: CodexConnection,
        socket: &Path,
        thread: String,
        turn: Option<String>,
    ) -> Self {
        let connection_id = polylogue_store::user_writes::new_request_id();
        Self {
            // The app-server serves many threads, so its process is not the
            // session's.
            facts: crate::live_events::StreamFacts::new(
                polylogue_model::live::channel::HostProtocol::CodexAppServer.as_str(),
                connection_id.clone(),
                None,
            ),
            connection,
            connection_id,
            socket: socket.to_owned(),
            thread,
            turn,
            requests: VecDeque::new(),
            stream: Vec::new(),
            closed: false,
        }
    }

    fn session(&self) -> Option<SessionId> {
        SessionId::parse(&format!("codex:{}", self.thread)).ok()
    }

    /// Records something seen of the connection itself.
    fn observed(&mut self, name: &str, data: Value) {
        if let Some(session) = self.session() {
            let turn = self.turn.clone();
            let line = self
                .facts
                .own(&session, turn.as_deref(), name, "observed", data);
            self.stream.push(line);
        }
    }

    fn sent(&mut self, name: &str, data: Value) {
        if let Some(session) = self.session() {
            let turn = self.turn.clone();
            let line = self
                .facts
                .own(&session, turn.as_deref(), name, "sent", data);
            self.stream.push(line);
        }
    }

    /// Records a message. The turn's end carries the counts of the ticks and
    /// parts that have no line of their own.
    fn record(&mut self, message: &Value) {
        let Some(session) = self.session() else {
            return;
        };
        let turn = message
            .pointer("/params/turnId")
            .or_else(|| message.pointer("/params/turn/id"))
            .and_then(Value::as_str)
            .map(str::to_owned)
            .or_else(|| self.turn.clone());
        let fact = polylogue_sources::harness_stream::codex_server(message);
        let mut lines = self.facts.received(&session, turn.as_deref(), fact);
        if message.str("method") == Some("turn/completed")
            && let Some(line) = lines.last_mut()
            && let Some(counted) = self.facts.take_counted()
        {
            line["payload"]["not_recorded"] = counted;
        }
        self.stream.append(&mut lines);
    }

    /// Takes in what arrived and gives the stream lines not taken yet.
    fn take_stream(&mut self) -> Vec<Value> {
        self.absorb();
        if !self.closed && !self.connection.is_running() {
            self.closed = true;
            let counted = self.facts.take_counted();
            self.observed(
                "disconnected",
                json!({"turn_open": self.turn.is_some(), "not_recorded": counted}),
            );
        }
        std::mem::take(&mut self.stream)
    }

    pub(crate) fn thread(&self) -> &str {
        &self.thread
    }

    /// Connects to the thread again when this side dropped the connection
    /// after a message did not go out whole. Requests pending on the old
    /// connection are not carried over: one may have been answered.
    fn connect_again(&mut self) -> std::io::Result<()> {
        if self.connection.abandoned() {
            // Nothing of the act was written yet, whatever the reconnection
            // met: its failure is never the act's `unknown`.
            let (hosted, _) = Self::reattach(&self.socket, &self.thread).map_err(|error| {
                std::io::Error::new(error.kind(), format!("connecting again: {error}"))
            })?;
            let mut stream = self.take_stream();
            *self = hosted;
            stream.append(&mut self.stream);
            self.stream = stream;
        }
        Ok(())
    }

    /// Ends a thread that never got its first turn: the app-server archives
    /// it, so it is not offered as a conversation. Best effort: a thread
    /// that cannot be archived stays empty and idle.
    pub(crate) fn abandon(mut self) {
        if let Err(error) = self
            .connection
            .call("thread/archive", json!({"threadId": self.thread}))
        {
            polylogue_store::log!(
                warning,
                "could not archive the empty Codex thread {}: {error}",
                self.thread
            );
        }
    }

    /// Takes in what the app-server sent since the last act.
    fn absorb(&mut self) {
        for message in self.connection.take_pending() {
            let method = message.str("method").unwrap_or("");
            let params = message.get("params").cloned().unwrap_or(Value::Null);
            if params.str("threadId") != Some(self.thread.as_str()) {
                continue;
            }
            self.record(&message);
            match (method, message.get("id")) {
                ("turn/started", None) => {
                    self.turn = params
                        .pointer("/turn/id")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                }
                ("turn/completed", None) => {
                    // A late completion cannot clear the next turn or leave
                    // a cancelled question at the head of its queue.
                    if let Some(id) = params.pointer("/turn/id").and_then(Value::as_str) {
                        self.requests
                            .retain(|(_, _, p)| p.str("turnId") != Some(id));
                        if self.turn.as_deref() == Some(id) {
                            self.turn = None;
                        }
                    }
                }
                ("serverRequest/resolved", None) => {
                    let id = params.get("requestId").cloned().unwrap_or(Value::Null);
                    self.requests.retain(|(pending, _, _)| *pending != id);
                }
                (method, Some(id)) => {
                    self.requests
                        .push_back((id.clone(), method.to_owned(), params.clone()));
                }
                _ => {}
            }
        }
    }

    /// Steers the running turn, or starts a turn when none runs: `Unknown`
    /// when the request may have reached the app-server, else `NotSent`.
    pub(crate) fn send(&mut self, text: &str) -> Result<(), SendFailure> {
        self.send_before(text, None)
    }

    fn send_before(
        &mut self,
        text: &str,
        before: Option<&BeforeSend<'_>>,
    ) -> Result<(), SendFailure> {
        if before.is_none() {
            self.connect_again().map_err(act_failure)?;
        }
        self.absorb();
        let input = json!([{"type": "text", "text": text}]);
        match self.turn.clone() {
            Some(turn) => self.connection.call_before(
                "turn/steer",
                json!({"threadId": self.thread, "expectedTurnId": turn, "input": input}),
                before,
            ),
            None => self.connection.call_before(
                "turn/start",
                json!({"threadId": self.thread, "input": input}),
                before,
            ),
        }
        .map(drop)
        .map_err(act_failure)
    }

    /// The oldest pending request, as an answer will name it.
    fn shown(&mut self) -> Option<ShownRequest> {
        self.absorb();
        let (id, method, params) = self.requests.front()?;
        Some(ShownRequest::Codex(SeenRequest {
            id: shown_id(id),
            connection: self.connection_id.clone(),
            method: method.clone(),
            params: params.clone(),
        }))
    }

    /// Answers the request `shown` names, and no other: the pending request
    /// on the same connection with the same ID, method and parameters. A
    /// connection made since then numbers its requests afresh, so there
    /// the request is the same one only when the app-server sends it again
    /// with the same method and parameters. Anything else is refused before
    /// a byte is written.
    pub(crate) fn answer(
        &mut self,
        shown: &ShownRequest,
        approve: bool,
        text: Option<&str>,
    ) -> std::io::Result<()> {
        let ShownRequest::Codex(seen) = shown else {
            return Err(std::io::Error::other(
                "the request was not shown by this thread",
            ));
        };
        self.connect_again()?;
        self.absorb();
        let same_connection = self.connection_id == seen.connection;
        // The request stays pending until the app-server has been sent the
        // answer, so an answer refused before it was written can be given
        // again; one that may have gone out drops the connection, and the
        // request with it.
        let at = self
            .requests
            .iter()
            .position(|(id, method, params)| {
                *method == seen.method
                    && *params == seen.params
                    && (!same_connection || shown_id(id) == seen.id)
            })
            .ok_or_else(|| {
                std::io::Error::other(format!(
                    "request {} is no longer pending on the hosted thread; nothing was answered",
                    seen.id
                ))
            })?;
        let (id, method, params) = &self.requests[at];
        let result = answer_result(method, params, approve, text)?;
        let answered = json!({"request_id": id, "method": method, "approved": approve});
        self.connection.answer(id, result)?;
        self.requests.remove(at);
        self.sent("answer", answered);
        Ok(())
    }

    fn interrupt(&mut self, bound: Option<&str>) -> std::io::Result<()> {
        self.connect_again()?;
        self.absorb();
        let turn = self
            .turn
            .clone()
            .ok_or_else(|| std::io::Error::other("no turn is running"))?;
        if bound.is_some_and(|id| id != turn) {
            return Err(std::io::Error::other("the bound turn is no longer running"));
        }
        self.connection.call(
            "turn/interrupt",
            json!({"threadId": self.thread, "turnId": turn}),
        )?;
        self.sent("interrupt", Value::Null);
        Ok(())
    }
}

/// The response to an app-server request: a decision for a command or
/// file change approval, the text (or yes or no) for each question asked.
pub(crate) fn answer_result(
    method: &str,
    params: &Value,
    approve: bool,
    text: Option<&str>,
) -> std::io::Result<Value> {
    match method {
        "item/commandExecution/requestApproval" | "item/fileChange/requestApproval" => {
            Ok(json!({"decision": if approve { "accept" } else { "decline" }}))
        }
        "item/tool/requestUserInput" => {
            let reply = text.unwrap_or(if approve { "yes" } else { "no" });
            let answers: serde_json::Map<String, Value> = params
                .array("questions")
                .into_iter()
                .flatten()
                .filter_map(|q| q.str("id"))
                .map(|id| (id.to_owned(), json!({"answers": [reply]})))
                .collect();
            if answers.is_empty() {
                return Err(std::io::Error::other(
                    "the user-input request names no question to answer",
                ));
            }
            Ok(json!({ "answers": answers }))
        }
        other => Err(std::io::Error::other(format!(
            "unsupported: Polylogue does not answer {other} requests"
        ))),
    }
}

/// A session Polylogue holds a control connection to.
pub(crate) enum HostedSession {
    /// A Codex thread on the shared app-server.
    Codex(Box<HostedCodex>),
    /// A session a `polylogue internal host` process holds (Claude Code
    /// stream-json, ACP).
    Stdio(crate::hosting::HostedStdio),
}

impl HostedSession {
    /// `true` when written now; `false` when it waits for the running
    /// ACP prompt, its outcome then reported when it is written.
    fn send(
        &mut self,
        text: &str,
        delivery: &str,
        before: Option<(polylogue_model::Timestamp, &BeforeSend<'_>)>,
    ) -> Result<bool, SendFailure> {
        match self {
            Self::Codex(h) => h
                .send_before(text, before.map(|(_, check)| check))
                .map(|()| true),
            Self::Stdio(h) => h.send_before(text, delivery, before),
        }
    }

    /// Answers the pending request `shown` names, and no other.
    fn answer(
        &mut self,
        shown: &ShownRequest,
        approve: bool,
        text: Option<&str>,
    ) -> Result<Option<crate::protocol::acts::AnswerCancellation>, SendFailure> {
        match (self, shown) {
            (Self::Codex(h), _) => h
                .answer(shown, approve, text)
                .map(|()| None)
                .map_err(act_failure),
            (Self::Stdio(h), ShownRequest::Stdio(question)) => h.answer(question, approve, text),
            _ => Err(SendFailure::NotSent(
                "the question belongs to another protocol".into(),
            )),
        }
    }

    fn turn(&mut self) -> Result<Option<String>, SendFailure> {
        match self {
            Self::Codex(h) => {
                h.connect_again().map_err(act_failure)?;
                h.absorb();
                Ok(h.turn.clone())
            }
            Self::Stdio(h) => h.turn(),
        }
    }

    fn interrupt(&mut self, bound: Option<String>) -> Result<(), SendFailure> {
        match self {
            Self::Codex(h) => h.interrupt(bound.as_deref()).map_err(act_failure),
            Self::Stdio(h) => h.interrupt(bound),
        }
    }

    /// Ends a session that never got its first turn.
    fn abandon(self) {
        match self {
            Self::Codex(h) => h.abandon(),
            Self::Stdio(h) => h.stop(),
        }
    }

    /// Whether the connection still reaches the session: a host that
    /// exited closed it.
    fn open(&mut self) -> bool {
        match self {
            // A connection this side dropped is connected again by the
            // next act.
            Self::Codex(h) => h.connection.is_running() || h.connection.abandoned(),
            Self::Stdio(h) => h.open(),
        }
    }

    fn request(&mut self) -> Result<Option<ShownRequest>, SendFailure> {
        match self {
            Self::Codex(h) => Ok(h.shown()),
            Self::Stdio(h) => Ok(h.request()?.map(ShownRequest::Stdio)),
        }
    }
}

/// A pending request as it was shown, which an answer names: its ID, and
/// for a Codex thread what identifies it beyond the connection's numbering.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ShownRequest {
    Codex(SeenRequest),
    Stdio(crate::hosting::Question),
}

impl ShownRequest {
    pub(crate) fn asks_for_text(&self) -> bool {
        matches!(self, Self::Codex(request) if request.method == "item/tool/requestUserInput")
    }

    pub(crate) fn details(&self) -> Option<Value> {
        match self {
            Self::Codex(request) => Some(json!({"method":request.method,"params":request.params})),
            Self::Stdio(question) => question.request.clone(),
        }
    }

    /// The reference alone can repeat when a Codex connection restarts.
    pub(crate) fn identity(&self, session: &SessionId) -> String {
        let connection = match self {
            Self::Codex(r) => Some(&r.connection),
            Self::Stdio(_) => None,
        };
        let shown = (self.reference(session), connection, self.details());
        blake3::hash(&serde_json::to_vec(&shown).expect("JSON request"))
            .to_hex()
            .to_string()
    }

    pub(crate) fn reference(&self, session: &SessionId) -> String {
        match self {
            Self::Codex(request) => format!("request:{session}#{}", request.id),
            Self::Stdio(question) => format!(
                "request:{session}#{}.{}",
                question.incarnation, question.ordinal
            ),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SeenRequest {
    id: String,
    connection: String,
    method: String,
    params: Value,
}

/// A Codex request's ID as an answer names it: its JSON text.
fn shown_id(id: &Value) -> String {
    id.to_string()
}

/// What a failed act on a hosted connection did: `Unknown` when it may
/// have reached the harness ([`CodexUnsure`]), else `NotSent`, which
/// includes a refusal the app-server answered ([`CodexRefusal`]).
fn act_failure(error: std::io::Error) -> SendFailure {
    if error
        .get_ref()
        .is_some_and(|cause| cause.is::<CodexUnsure>())
    {
        SendFailure::Unknown(error.to_string())
    } else {
        SendFailure::NotSent(error.to_string())
    }
}

/// What the live-session acts hand to the daemon's acts worker, which
/// records outcomes and runs resumes; the acts hold no reference to the
/// daemon.
pub(crate) enum Report {
    /// The acts worker alone reads Claude transcripts and publishes evidence.
    Observe(crate::daemon::service::acts::Observation),
    /// A delivered prompt the harness answered with an error.
    Failed { delivery: String, detail: String },
    /// A message that waited for a running prompt was written, or dropped.
    Sent {
        delivery: String,
        sent: Result<(), SendFailure>,
    },
    /// A resumed run to start; no run of its session is in progress.
    Resume(ResumeRun, std::sync::mpsc::Sender<Result<(), String>>),
    /// The archive writer's result for a queued delivery record.
    DeliveryWrite {
        id: String,
        written: std::sync::mpsc::Receiver<
            polylogue_store::Result<
                polylogue_store::archive::writer::Committed<
                    polylogue_store::user_writes::WriteResult,
                >,
            >,
        >,
    },
}

/// One revocable sender per run. Callback clones never own a sender
/// themselves. Taking it closes admission and leaves the receiver every
/// accepted report, in order, before disconnect.
#[derive(Clone)]
pub(crate) struct Reports(Arc<std::sync::RwLock<Option<std::sync::mpsc::Sender<Report>>>>);

impl Reports {
    pub(crate) fn new(sender: std::sync::mpsc::Sender<Report>) -> Self {
        Self(Arc::new(std::sync::RwLock::new(Some(sender))))
    }

    pub(crate) fn close(&self) {
        self.0.write().unwrap_or_else(|e| e.into_inner()).take();
    }

    pub(crate) fn send(&self, report: Report) -> bool {
        self.with_sender(|sender| sender.send(report).is_ok())
            .unwrap_or(false)
    }

    /// A resume may own a launch or a mailbox handoff, never a child's
    /// lifetime. Closing waits only for these short decisions.
    pub(crate) fn while_open<T>(&self, work: impl FnOnce() -> T) -> Option<T> {
        self.with_sender(|_| work())
    }

    fn with_sender<T>(
        &self,
        work: impl FnOnce(&std::sync::mpsc::Sender<Report>) -> T,
    ) -> Option<T> {
        self.0
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(work)
    }
}

/// One hosted session's connection. Each session has its own lock, so an
/// act blocked on one session's adapter never delays another session.
type Handle = Arc<Mutex<HostedSession>>;

/// A recorded hosted session the daemon connected to again at start, with
/// what its connection could tell about the start that created it.
pub(crate) struct Reattached {
    pub session: SessionId,
    /// The request ID of the start that created it, from its record.
    pub start_request: Option<String>,
    /// Deliveries the host can identify as accepted.
    pub accepted: Vec<String>,
    /// Submissions the host began; `None` when the protocol does not say.
    pub submitted: Option<u64>,
}

/// Holds one request ID's act while it runs: a second call with the same
/// request ID waits, then repeats what the first accepted.
pub(crate) struct ActLock<'a> {
    acts: &'a LiveActs,
    request: String,
}

impl Drop for ActLock<'_> {
    fn drop(&mut self) {
        self.acts.acting.locked().remove(&self.request);
        self.acts.acted.notify_all();
    }
}

/// What the daemon keeps for live-session acts.
/// How long a send waits for an inbox message to show in its session's
/// conversation. The inbox acknowledges nothing, and an idle session that
/// accepts a message shows it within about a second (0.45 to 0.93 s on real
/// sessions); three seconds leaves room for a loaded machine while keeping
/// the reply prompt.
pub(crate) const INBOX_SEEN_WAIT: std::time::Duration = std::time::Duration::from_secs(3);

pub(crate) struct LiveActs {
    mail: PathBuf,
    /// Sessions with a resumed run in progress, each with the runs queued
    /// behind it: one resumed run per session at a time, in order.
    resuming: Mutex<BTreeMap<String, VecDeque<ResumeRun>>>,
    hosted: Mutex<BTreeMap<String, Handle>>,
    /// Stream lines of connections let go before they were taken.
    released: Mutex<Vec<Value>>,
    /// Request IDs whose acts run now ([`ActLock`]).
    acting: Mutex<std::collections::BTreeSet<String>>,
    acted: std::sync::Condvar,
    permission_hook: OnceLock<()>,
    /// Where the harness programs are looked up (`Config::programs`).
    programs: Vec<PathBuf>,
    /// Codex's app-server control socket.
    codex: PathBuf,
    /// Whether it answers, as the status reader last found it.
    codex_reach: crate::live_events::CodexReach,
    /// The hosted sessions' records and host sockets.
    pub(crate) hosts: PathBuf,
    /// Claude Code's per-process registry, which names each running
    /// session's messaging socket, and the directories it binds those
    /// sockets in.
    inbox: Mutex<(PathBuf, Vec<PathBuf>)>,
    /// How long a send waits for an inbox message to show in its session's
    /// conversation ([`INBOX_SEEN_WAIT`]).
    inbox_seen_wait: Mutex<std::time::Duration>,
    /// The hook spool, whose `registry/` hosts write status lines to.
    pub(crate) spool: PathBuf,
    pub(crate) reports: Reports,
    pub(crate) delivery_write_failures: AtomicU64,
    pub(crate) mailbox_failures: AtomicU64,
    pub(crate) retry_mail: AtomicBool,
    pub(crate) host_reattachment_failures: AtomicU64,
    /// The failures already warned about, by what failed and why: a
    /// persistent failure is counted each time and warned about once.
    warned: Mutex<std::collections::BTreeSet<(String, String)>>,
}

impl LiveActs {
    pub(crate) fn new(
        mail: PathBuf,
        hosts: PathBuf,
        spool: PathBuf,
        codex_socket: PathBuf,
        claude_sessions: PathBuf,
        programs: Vec<PathBuf>,
        reports: std::sync::mpsc::Sender<Report>,
    ) -> Self {
        Self {
            inbox: Mutex::new((claude_sessions, crate::inbox::Host::this().socket_dirs)),
            inbox_seen_wait: Mutex::new(INBOX_SEEN_WAIT),
            hosts,
            spool,
            mail,
            resuming: Mutex::new(BTreeMap::new()),
            hosted: Mutex::new(BTreeMap::new()),
            released: Mutex::new(Vec::new()),
            acting: Mutex::new(std::collections::BTreeSet::new()),
            acted: std::sync::Condvar::new(),
            permission_hook: OnceLock::new(),
            programs,
            codex: codex_socket,
            codex_reach: crate::live_events::CodexReach::default(),
            reports: Reports::new(reports),
            delivery_write_failures: AtomicU64::new(0),
            mailbox_failures: AtomicU64::new(0),
            retry_mail: AtomicBool::new(false),
            host_reattachment_failures: AtomicU64::new(0),
            warned: Mutex::new(std::collections::BTreeSet::new()),
        }
    }

    /// Codex's app-server control socket.
    pub(crate) fn codex(&self) -> PathBuf {
        self.codex.clone()
    }

    /// Claude Code's per-process registry directory.
    pub(crate) fn claude_sessions(&self) -> PathBuf {
        self.inbox.locked().0.clone()
    }

    /// How the inbox lookup checks a registry record against this host.
    pub(crate) fn inbox_host(&self) -> crate::inbox::Host<'static> {
        crate::inbox::Host {
            socket_dirs: self.inbox.locked().1.clone(),
            ..crate::inbox::Host::this()
        }
    }

    /// Points the inbox lookup at a fixture registry and socket directory.
    #[cfg(test)]
    pub(crate) fn set_inbox(&self, registry: PathBuf, socket_dirs: Vec<PathBuf>) {
        *self.inbox.locked() = (registry, socket_dirs);
    }

    /// How long a send waits for an inbox message to show in its session's
    /// conversation before it replies `unknown`.
    pub(crate) fn inbox_seen_wait(&self) -> std::time::Duration {
        *self.inbox_seen_wait.locked()
    }

    #[cfg(test)]
    pub(crate) fn set_inbox_seen_wait(&self, wait: std::time::Duration) {
        *self.inbox_seen_wait.locked() = wait;
    }

    /// Where the status reader records whether Codex's app-server answers.
    pub(crate) fn codex_reach(&self) -> crate::live_events::CodexReach {
        self.codex_reach.clone()
    }

    /// The control socket an act reaches Codex through, or `unavailable` at
    /// once when the status reader found that it does not answer.
    pub(crate) fn codex_for_act(&self) -> std::io::Result<PathBuf> {
        let socket = self.codex();
        match self.codex_reach.unavailable(&socket) {
            Some(reason) => Err(std::io::Error::new(
                std::io::ErrorKind::NotConnected,
                format!("unavailable: Codex's app-server does not answer: {reason}"),
            )),
            None => Ok(socket),
        }
    }

    /// Disconnect this run's callbacks before dropping control connections.
    /// Native hosts and their reattachment records belong to the next run.
    pub(crate) fn stop_reports(&self) {
        self.reports.close();
        let detached = std::mem::take(&mut *self.hosted.locked());
        drop(detached);
    }

    pub(crate) fn mail(&self) -> &Path {
        &self.mail
    }

    /// Waits until no act of `request` runs, then holds it.
    pub(crate) fn act_lock(&self, request: &str) -> ActLock<'_> {
        let mut acting = self.acting.locked();
        while acting.contains(request) {
            acting = polylogue_model::unpoisoned(self.acted.wait(acting));
        }
        acting.insert(request.to_owned());
        ActLock {
            acts: self,
            request: request.to_owned(),
        }
    }

    /// The authored route already permits a claim. The flag only saves
    /// an empty hook exchange and is rebuilt after a failed write.
    pub(crate) fn hand_to_hook(&self, session: &SessionId) -> std::io::Result<()> {
        crate::mailbox::raise(&self.mail, session).inspect_err(|error| {
            self.retry_mail.store(true, Ordering::Relaxed);
            self.mailbox_failed("raise mail flag", error);
        })
    }

    /// The oldest pending occurrence. A failed view does not establish absence.
    pub(crate) fn host_request(
        &self,
        session: &SessionId,
    ) -> Result<Option<ShownRequest>, SendFailure> {
        self.with_hosted(session, HostedSession::request)
    }

    /// Whether the installed Claude Code asks the synchronous permission
    /// hook. A positive probe is kept; a failed or older one is probed
    /// again, since Claude Code may be installed or upgraded while the
    /// daemon runs.
    fn permission_hook(&self) -> bool {
        if self.permission_hook.get().is_some() {
            return true;
        }
        let asks = {
            let confirmed = crate::hook::Harness::ClaudeCode
                .declaration()
                .permission_hook()
                .and_then(|event| crate::hook::HarnessVersion::parse(event.since?));
            crate::hook::probe_version(crate::hook::Harness::ClaudeCode, &self.programs)
                .zip(confirmed)
                .is_some_and(|(installed, from)| installed >= from)
        };
        if asks {
            self.permission_hook.get_or_init(|| ());
        }
        asks
    }

    fn handle(&self, session: &SessionId) -> Option<Handle> {
        self.hosted.locked().get(&session.to_string()).cloned()
    }

    /// Whether Polylogue holds an open control connection to the session.
    /// A session whose connection an act is using now is open.
    pub(crate) fn is_hosted(&self, session: &SessionId) -> bool {
        self.handle(session)
            .is_some_and(|handle| match handle.try_lock() {
                Ok(mut hosted) => hosted.open(),
                Err(std::sync::TryLockError::WouldBlock) => true,
                Err(std::sync::TryLockError::Poisoned(hosted)) => hosted.into_inner().open(),
            })
    }

    /// Records a Codex thread just created for reattachment, before its
    /// first turn is accepted; its thread names the session.
    pub(crate) fn record_codex(
        &self,
        hosted: &HostedCodex,
        started_by: &polylogue_model::Author,
        start_request: &str,
    ) -> std::io::Result<SessionId> {
        let session = SessionId::parse(&format!("codex:{}", hosted.thread()))
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        crate::hosting::write_record(
            &self.hosts,
            &format!("codex-{}", hosted.thread()),
            &crate::hosting::Record {
                session: session.to_string(),
                protocol: polylogue_model::live::channel::HostProtocol::CodexAppServer,
                incarnation: None,
                started_by: started_by.clone(),
                start_request: Some(start_request.to_owned()),
            },
        )?;
        Ok(session)
    }

    /// Ends a hosted session that never got its first turn, with its record.
    pub(crate) fn abandon_host(&self, session: &SessionId) {
        let handle = self.hosted.locked().remove(&session.to_string());
        if let Some(handle) = handle
            && let Ok(hosted) = Arc::try_unwrap(handle)
        {
            polylogue_model::unpoisoned(hosted.into_inner()).abandon();
        }
        self.release_host(session);
    }

    /// Takes a hosted session's connection in.
    pub(crate) fn hold(&self, session: &SessionId, hosted: HostedSession) {
        let handle = Arc::new(Mutex::new(hosted));
        self.reports
            .while_open(|| self.hosted.locked().insert(session.to_string(), handle));
    }

    /// Admit the write and its completion together. A late hook receipt
    /// cannot claim to have queued a result past this generation's cutoff.
    pub(crate) fn queue_delivery(
        &self,
        writer: &polylogue_store::archive::writer::ArchiveSender,
        id: &str,
        request: polylogue_model::user::UserRequest,
    ) -> polylogue_store::Result<()> {
        self.reports
            .with_sender(|sender| {
                let written = writer.accept_delivery(request)?;
                sender
                    .send(Report::DeliveryWrite {
                        id: id.into(),
                        written,
                    })
                    .map_err(|std::sync::mpsc::SendError(_)| {
                        polylogue_store::StoreError::WriterGone
                    })
            })
            .unwrap_or(Err(polylogue_store::StoreError::Stopped))
    }

    pub(crate) fn delivery_write_failed(&self, id: &str, error: impl std::fmt::Display) {
        self.delivery_write_failures.fetch_add(1, Ordering::Relaxed);
        let error = error.to_string();
        if self.first_warning("delivery write", &error) {
            polylogue_store::log!(warning, "delivery {id} could not be recorded: {error}");
        }
    }

    pub(crate) fn mailbox_failed(&self, action: &str, error: impl std::fmt::Display) {
        self.mailbox_failures.fetch_add(1, Ordering::Relaxed);
        let error = error.to_string();
        if self.first_warning(action, &error) {
            polylogue_store::log!(warning, "session mailbox {action} failed: {error}");
        }
    }

    /// Whether this failure is new: the status counts every occurrence,
    /// the log names each distinct one once.
    pub(crate) fn first_warning(&self, what: &str, error: &str) -> bool {
        self.warned
            .locked()
            .insert((what.to_owned(), error.to_owned()))
    }

    /// Connects again to every recorded hosted session, after a daemon
    /// start; records whose host or thread is gone are removed. Returns
    /// each session connected again with what its relay knows.
    pub(crate) fn reattach(&self) -> Vec<Reattached> {
        use polylogue_model::live::channel::HostProtocol;
        let codex_socket = self.codex_for_act();
        let mut reattached = Vec::new();
        for item in crate::hosting::records(&self.hosts) {
            let (key, record) = match item {
                Ok(item) => item,
                Err(error) => {
                    self.host_reattachment_failures
                        .fetch_add(1, Ordering::Relaxed);
                    polylogue_store::log!(
                        warning,
                        "could not read a hosted session record: {error}"
                    );
                    continue;
                }
            };
            let Ok(session) = SessionId::parse(&record.session) else {
                self.host_reattachment_failures
                    .fetch_add(1, Ordering::Relaxed);
                polylogue_store::log!(
                    warning,
                    "host record {key} names an invalid session: {}",
                    record.session
                );
                crate::hosting::remove(&self.hosts, &key);
                continue;
            };
            let hosted = match record.protocol {
                HostProtocol::CodexAppServer => codex_socket
                    .as_ref()
                    .map_err(|error| std::io::Error::new(error.kind(), error.to_string()))
                    .and_then(|socket| HostedCodex::reattach(socket, session.native().as_str()))
                    .map(|(hosted, accepted)| {
                        (HostedSession::Codex(Box::new(hosted)), accepted, None)
                    }),
                HostProtocol::ClaudeStreamJson | HostProtocol::Acp => {
                    crate::hosting::HostedStdio::reattach(
                        &crate::hosting::socket_path(&self.hosts, &key),
                        &record,
                        self.reports.clone(),
                    )
                    .map(|(hosted, hello)| {
                        (
                            HostedSession::Stdio(hosted),
                            hello.active.into_iter().collect(),
                            Some(hello.submitted),
                        )
                    })
                }
            };
            match hosted {
                Ok((hosted, accepted, submitted)) => {
                    self.hold(&session, hosted);
                    reattached.push(Reattached {
                        session,
                        start_request: record.start_request,
                        accepted,
                        submitted,
                    });
                }
                // Only a host or thread that is gone loses its record; a
                // Codex app-server not up yet keeps it for the next start.
                Err(error) => {
                    self.host_reattachment_failures
                        .fetch_add(1, Ordering::Relaxed);
                    polylogue_store::log!(
                        warning,
                        "could not reattach hosted session {session}: {error}"
                    );
                    if gone(&error) {
                        crate::hosting::remove(&self.hosts, &key);
                    }
                }
            }
        }
        reattached
    }

    /// The stream lines of every hosted Codex thread since the last call.
    /// A thread an act is using now gives its lines at the next one.
    pub(crate) fn stream_lines(&self) -> Vec<Value> {
        let handles: Vec<Handle> = self.hosted.locked().values().cloned().collect();
        let mut lines = std::mem::take(&mut *self.released.locked());
        for handle in handles {
            lines.append(&mut Self::handle_lines(&handle));
        }
        lines
    }

    fn handle_lines(handle: &Handle) -> Vec<Value> {
        let mut hosted = match handle.try_lock() {
            Ok(hosted) => hosted,
            Err(std::sync::TryLockError::Poisoned(error)) => error.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return Vec::new(),
        };
        match &mut *hosted {
            HostedSession::Codex(codex) => codex.take_stream(),
            HostedSession::Stdio(_) => Vec::new(),
        }
    }

    /// The sessions Polylogue holds a connection to.
    pub(crate) fn hosted_sessions(&self) -> Vec<SessionId> {
        self.hosted
            .locked()
            .keys()
            .filter_map(|k| SessionId::parse(k).ok())
            .collect()
    }

    /// Who started the hosted session `session` here, from its record.
    pub(crate) fn host_starter(
        &self,
        session: &SessionId,
        shown: &ShownRequest,
    ) -> Option<polylogue_model::Author> {
        crate::hosting::records(&self.hosts)
            .into_iter()
            .flatten()
            .find(|(_, record)| {
                record.session == session.to_string()
                    && match shown {
                        ShownRequest::Codex(_) => {
                            record.protocol
                                == polylogue_model::live::channel::HostProtocol::CodexAppServer
                        }
                        ShownRequest::Stdio(question) => {
                            record.incarnation.as_ref() == Some(&question.incarnation)
                        }
                    }
            })
            .map(|(_, record)| record.started_by)
    }

    /// Lets go of a session that ended: its connection and its record.
    pub(crate) fn release_host(&self, session: &SessionId) {
        let handle = self.hosted.locked().remove(&session.to_string());
        if let Some(handle) = handle {
            let mut lines = Self::handle_lines(&handle);
            self.released.locked().append(&mut lines);
        }
        for (key, record) in crate::hosting::records(&self.hosts).into_iter().flatten() {
            if record.session == session.to_string() {
                crate::hosting::remove(&self.hosts, &key);
            }
        }
    }

    /// Runs `act` on the session's own connection; only acts on the same
    /// session wait for each other.
    fn with_hosted<T>(
        &self,
        session: &SessionId,
        act: impl FnOnce(&mut HostedSession) -> Result<T, SendFailure>,
    ) -> Result<T, SendFailure> {
        let handle = self
            .handle(session)
            .ok_or_else(|| SendFailure::NotSent("the session is not hosted".into()))?;
        let mut connection = handle.locked();
        if !self
            .handle(session)
            .is_some_and(|current| Arc::ptr_eq(&current, &handle))
        {
            return Err(SendFailure::NotSent(
                "the hosted connection was released".into(),
            ));
        }
        act(&mut connection)
    }

    /// Sends a message to a hosted session: `true` when written now,
    /// `false` when it waits for the running prompt (its outcome is then
    /// recorded under `delivery` when it is written or dropped).
    pub(crate) fn host_send(
        &self,
        session: &SessionId,
        text: &str,
        delivery: &str,
        before: Option<(polylogue_model::Timestamp, &BeforeSend<'_>)>,
    ) -> Result<bool, SendFailure> {
        let handle = self
            .handle(session)
            .ok_or_else(|| SendFailure::NotSent("the session is not hosted".into()))?;
        let Some((deadline, before)) = before else {
            return handle.locked().send(text, delivery, None);
        };
        let connected = || {
            if !self
                .handle(session)
                .is_some_and(|current| Arc::ptr_eq(&current, &handle))
            {
                return Err(std::io::Error::other("the hosted connection was released"));
            }
            before()
        };
        let mut hosted = match handle.try_lock() {
            Ok(hosted) => hosted,
            Err(std::sync::TryLockError::Poisoned(error)) => error.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                return Err(SendFailure::NotSent("the hosted connection is busy".into()));
            }
        };
        hosted.send(text, delivery, Some((deadline, &connected)))
    }

    pub(crate) fn host_queued(&self, session: &SessionId, delivery: &str) -> bool {
        self.handle(session)
            .is_some_and(|handle| match &*handle.locked() {
                HostedSession::Stdio(host) => host.queued(delivery),
                HostedSession::Codex(_) => false,
            })
    }

    /// Answers the request of a hosted session that `shown` names, as
    /// [`Self::host_request`] gave it.
    pub(crate) fn host_answer(
        &self,
        session: &SessionId,
        shown: &ShownRequest,
        approve: bool,
        text: Option<&str>,
    ) -> Result<Option<crate::protocol::acts::AnswerCancellation>, SendFailure> {
        self.with_hosted(session, |h| h.answer(shown, approve, text))
    }

    pub(crate) fn source_turn(&self, session: &SessionId) -> Result<String, SendFailure> {
        self.with_hosted(session, HostedSession::turn)
            .map_err(|error| {
                SendFailure::NotSent(format!("could not identify the source turn: {error}"))
            })?
            .ok_or_else(|| {
                SendFailure::NotSent("the source has no identifiable active turn".into())
            })
    }

    pub(crate) fn host_interrupt(
        &self,
        session: &SessionId,
        bound: Option<String>,
    ) -> Result<(), SendFailure> {
        self.with_hosted(session, |h| h.interrupt(bound))
    }

    /// Starts a resumed run, or queues it behind the session's run in
    /// progress. A new run reports when the harness process starts.
    pub(crate) fn resume(
        &self,
        run: ResumeRun,
    ) -> Result<Option<std::sync::mpsc::Receiver<Result<(), String>>>, String> {
        self.reports
            .with_sender(|sender| {
                let mut resuming = self.resuming.locked();
                let key = run.session.to_string();
                if let Some(queue) = resuming.get_mut(&key) {
                    queue.push_back(run);
                    return Ok(None);
                }
                let (started, wait) = std::sync::mpsc::channel();
                if sender.send(Report::Resume(run, started)).is_err() {
                    return Err("the daemon's resume worker is unavailable".into());
                }
                resuming.insert(key, VecDeque::new());
                Ok(Some(wait))
            })
            .unwrap_or_else(|| Err("the daemon's resume worker is unavailable".into()))
    }

    /// The next run queued for a session, left in the queue; with none
    /// queued, the session's runs are finished.
    pub(crate) fn queued_resume(&self, session: &SessionId) -> Option<ResumeRun> {
        let mut resuming = self.resuming.locked();
        let key = session.to_string();
        let next = resuming.get(&key).and_then(|queue| queue.front().cloned());
        if next.is_none() {
            resuming.remove(&key);
        }
        next
    }

    /// The run that follows a finished one, if any is queued.
    pub(crate) fn resume_finished(&self, session: &SessionId) -> Option<ResumeRun> {
        let mut resuming = self.resuming.locked();
        let key = session.to_string();
        let next = resuming.get_mut(&key).and_then(VecDeque::pop_front);
        if next.is_none() {
            resuming.remove(&key);
        }
        next
    }
}

/// What the act channels know about a session's harness: whether
/// Polylogue hosts it, whether its live events show the hook installed,
/// whether the installed harness asks the permission hook, whether it
/// has a headless resume, and whether it runs.
pub(crate) fn probe(
    acts: &LiveActs,
    session: &SessionId,
    facts: &LiveFacts,
    subagent: bool,
    found: &crate::daemon::service::acts::Found,
) -> Probe {
    let declared = polylogue_model::live::channel::harness(session.origin().as_str());
    let hosted = acts.is_hosted(session);
    // A hosted session or a subagent has its own routes.
    let reachable = declared.is_some_and(|h| h.inbox) && !subagent && !hosted;
    let inbox = found.inbox.as_ref().filter(|_| reachable);
    let hooks = match inbox {
        Some(inbox) => crate::hook::ran_in(&acts.spool, &inbox.process),
        None if found.hook => true,
        None if found.running == Running::Unsettled
            || session.origin().as_str() == crate::hook::Harness::Codex.origin() =>
        {
            false
        }
        None => facts.root.is_some() || facts.hook_activity.is_some(),
    };
    // Hosting is read again here: a connection opened since still means that
    // nothing resumes the session.
    let running = match found.running {
        Running::LiveRecord => Running::LiveRecord,
        _ if hosted => Running::Hosted,
        running => running,
    };
    let idle = inbox.and_then(|inbox| inbox.idle).or(found.codex_idle);
    Probe {
        harness: session.origin().as_str().to_owned(),
        hosted,
        hooks,
        permission_hook: declared.is_some_and(|h| h.permission_hook().is_some())
            && acts.permission_hook(),
        headless_resume: declared.is_some_and(|h| h.headless_resume.is_some()),
        subagent,
        running,
        idle,
    }
}

/// Whether a reattachment failed because the host or the thread is gone,
/// not because something was briefly unavailable.
fn gone(error: &std::io::Error) -> bool {
    use std::io::ErrorKind;
    matches!(
        error.kind(),
        ErrorKind::NotFound | ErrorKind::ConnectionRefused
    ) || error
        .get_ref()
        .and_then(|cause| cause.downcast_ref::<CodexRefusal>())
        .is_some_and(|refusal| refusal.method == "thread/resume")
}
