//! The daemon's state for live-session acts: the mailbox directory, the
//! claim lock, resumed runs in progress, and hosted sessions, the
//! sessions Polylogue started or attached to through a harness's control
//! protocol and holds a connection to. The acts themselves are in
//! `daemon::service::acts`.

use crate::hosting::SendFailure;
use crate::live_events::{CodexConnection, CodexRefusal};
use polylogue_model::JsonExt as _;
use polylogue_model::LockExt as _;
use polylogue_model::SessionId;
use polylogue_model::live::LiveFacts;
use polylogue_model::live::channel::Probe;
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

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
/// harness declares one.
pub(crate) fn headless_resume(session: &SessionId, text: &str) -> Option<Vec<String>> {
    let harness = polylogue_model::live::channel::harness(session.origin().as_str())?;
    let id = session.native().to_string();
    harness.command(harness.headless_resume?, Some(&id), Some(text))
}

/// A Codex thread Polylogue started on the shared app-server, with the
/// connection that started it: requests the app-server sends for the
/// thread (approvals, questions) arrive on it, and the turn now running is
/// tracked from its notifications.
pub(crate) struct HostedCodex {
    connection: CodexConnection,
    thread: String,
    turn: Option<String>,
    /// Requests awaiting an answer, oldest first: (request ID, method,
    /// parameters).
    requests: VecDeque<(Value, String, Value)>,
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
        Ok(Self {
            connection,
            thread,
            turn: None,
            requests: VecDeque::new(),
        })
    }

    /// Connects again to a thread the shared app-server kept, after a
    /// daemon restart: `thread/resume` subscribes this connection to it.
    pub(crate) fn reattach(socket: &Path, thread: &str) -> std::io::Result<Self> {
        let mut connection = CodexConnection::open(socket)?;
        let resumed = connection.call("thread/resume", json!({"threadId": thread}))?;
        let turn = resumed
            .pointer("/thread/turns")
            .and_then(Value::as_array)
            .and_then(|turns| turns.last())
            .filter(|turn| turn["status"] == "inProgress")
            .and_then(|turn| turn["id"].as_str())
            .map(str::to_owned);
        Ok(Self {
            connection,
            thread: thread.to_owned(),
            turn,
            requests: VecDeque::new(),
        })
    }

    pub(crate) fn thread(&self) -> &str {
        &self.thread
    }

    /// Takes in what the app-server sent since the last act.
    fn absorb(&mut self) {
        for message in self.connection.take_pending() {
            let method = message.str("method").unwrap_or("");
            let params = message.get("params").cloned().unwrap_or(Value::Null);
            if params.str("threadId") != Some(self.thread.as_str()) {
                continue;
            }
            match (method, message.get("id")) {
                ("turn/started", None) => {
                    self.turn = params
                        .pointer("/turn/id")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                }
                ("turn/completed", None) => self.turn = None,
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

    /// Steers the running turn, or starts a turn when none runs.
    pub(crate) fn send(&mut self, text: &str) -> std::io::Result<()> {
        self.absorb();
        let input = json!([{"type": "text", "text": text}]);
        match self.turn.clone() {
            Some(turn) => self.connection.call(
                "turn/steer",
                json!({"threadId": self.thread, "expectedTurnId": turn, "input": input}),
            ),
            None => self.connection.call(
                "turn/start",
                json!({"threadId": self.thread, "input": input}),
            ),
        }
        .map(drop)
    }

    /// Answers the oldest pending approval request.
    pub(crate) fn answer(&mut self, approve: bool, text: Option<&str>) -> std::io::Result<()> {
        self.absorb();
        // The request stays pending until the app-server has been sent the
        // answer, so a failed answer can be given again.
        let (id, method, params) = self
            .requests
            .front()
            .ok_or_else(|| std::io::Error::other("no request is pending on the hosted thread"))?;
        let result = answer_result(method, params, approve, text)?;
        self.connection.answer(id, result)?;
        self.requests.pop_front();
        Ok(())
    }

    pub(crate) fn interrupt(&mut self) -> std::io::Result<()> {
        self.absorb();
        let turn = self
            .turn
            .clone()
            .ok_or_else(|| std::io::Error::other("no turn is running"))?;
        self.connection
            .call(
                "turn/interrupt",
                json!({"threadId": self.thread, "turnId": turn}),
            )
            .map(drop)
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
    Codex(HostedCodex),
    /// A session a `polylogue internal host` process holds (Claude Code
    /// stream-json, ACP).
    Stdio(crate::hosting::HostedStdio),
}

impl HostedSession {
    /// `true` when written now; `false` when it waits for the running
    /// ACP prompt, its outcome then reported when it is written.
    fn send(&mut self, text: &str, delivery: Option<&str>) -> Result<bool, SendFailure> {
        match self {
            Self::Codex(h) => h.send(text).map(|()| true).map_err(|error| {
                if error
                    .get_ref()
                    .is_some_and(|cause| cause.is::<CodexRefusal>())
                {
                    SendFailure::NotSent(error.to_string())
                } else {
                    SendFailure::Unknown(error.to_string())
                }
            }),
            Self::Stdio(h) => h.send(text, delivery),
        }
    }

    fn answer(
        &mut self,
        approve: bool,
        text: Option<&str>,
    ) -> std::io::Result<Option<crate::protocol::acts::AnswerCancellation>> {
        match self {
            Self::Codex(h) => h.answer(approve, text).map(|()| None),
            Self::Stdio(h) => h.answer(approve, text),
        }
    }

    fn interrupt(&mut self) -> std::io::Result<()> {
        match self {
            Self::Codex(h) => h.interrupt(),
            Self::Stdio(h) => h.interrupt(),
        }
    }

    /// Whether the connection still reaches the session: a host that
    /// exited closed it.
    fn open(&mut self) -> bool {
        match self {
            Self::Codex(h) => h.connection.is_running(),
            Self::Stdio(h) => h.open(),
        }
    }

    fn request(&mut self) -> Option<String> {
        match self {
            Self::Codex(h) => {
                h.absorb();
                h.requests.front().map(|(id, _, _)| id.to_string())
            }
            Self::Stdio(h) => h.request(),
        }
    }
}

/// What the live-session acts hand to the daemon's acts worker, which
/// records outcomes and runs resumes; the acts hold no reference to the
/// daemon.
pub(crate) enum Report {
    /// A message that waited for a running prompt was written, or dropped.
    Sent {
        delivery: String,
        sent: Result<(), SendFailure>,
    },
    /// How many messages of a hosted session wait behind its running turn.
    Queued { session: SessionId, queued: usize },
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
    /// The daemon stops.
    Stop,
}

/// One hosted session's connection. Each session has its own lock, so an
/// act blocked on one session's adapter never delays another session.
type Handle = Arc<Mutex<HostedSession>>;

/// What the daemon keeps for live-session acts.
pub(crate) struct LiveActs {
    mail: PathBuf,
    claims: Mutex<()>,
    /// Deliveries handed to a hook or a resumed run and not yet recorded:
    /// never handed out again while the daemon runs.
    claimed: Mutex<std::collections::BTreeSet<String>>,
    /// Sessions with a resumed run in progress, each with the runs queued
    /// behind it: one resumed run per session at a time, in order.
    resuming: Mutex<BTreeMap<String, VecDeque<ResumeRun>>>,
    hosted: Mutex<BTreeMap<String, Handle>>,
    permission_hook: OnceLock<()>,
    /// Codex's app-server control socket.
    codex: Mutex<PathBuf>,
    /// Whether it answers, as the status reader last found it.
    codex_reach: crate::live_events::CodexReach,
    /// The hosted sessions' records and host sockets.
    pub(crate) hosts: PathBuf,
    /// The hook spool, whose `registry/` hosts write status lines to.
    pub(crate) spool: PathBuf,
    reports: Mutex<std::sync::mpsc::Sender<Report>>,
    pub(crate) delivery_write_failures: AtomicU64,
    pub(crate) mailbox_failures: AtomicU64,
    pub(crate) host_reattachment_failures: AtomicU64,
}

impl LiveActs {
    pub(crate) fn new(
        mail: PathBuf,
        hosts: PathBuf,
        spool: PathBuf,
        codex_socket: PathBuf,
        reports: std::sync::mpsc::Sender<Report>,
    ) -> Self {
        Self {
            hosts,
            spool,
            mail,
            claims: Mutex::new(()),
            claimed: Mutex::new(std::collections::BTreeSet::new()),
            resuming: Mutex::new(BTreeMap::new()),
            hosted: Mutex::new(BTreeMap::new()),
            permission_hook: OnceLock::new(),
            codex: Mutex::new(codex_socket),
            codex_reach: crate::live_events::CodexReach::default(),
            reports: Mutex::new(reports),
            delivery_write_failures: AtomicU64::new(0),
            mailbox_failures: AtomicU64::new(0),
            host_reattachment_failures: AtomicU64::new(0),
        }
    }

    /// Codex's app-server control socket.
    pub(crate) fn codex(&self) -> PathBuf {
        self.codex.locked().clone()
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

    /// Points the Codex client at a fixture app-server.
    #[cfg(test)]
    pub(crate) fn set_codex(&self, socket: PathBuf) {
        *self.codex.locked() = socket;
    }

    fn report(&self, report: Report) -> bool {
        self.reports.locked().send(report).is_ok()
    }

    /// Ends the acts worker.
    pub(crate) fn stop_reports(&self) {
        let _ = self.report(Report::Stop);
    }

    pub(crate) fn mail(&self) -> &Path {
        &self.mail
    }

    pub(crate) fn claim_lock(&self) -> MutexGuard<'_, ()> {
        self.claims.locked()
    }

    /// Marks deliveries handed out; returns those not handed out before.
    /// Callers hold the claim lock.
    pub(crate) fn take<T>(&self, pending: Vec<(String, T)>) -> Vec<(String, T)> {
        let mut claimed = self.claimed.locked();
        pending
            .into_iter()
            .filter(|(id, _)| claimed.insert(id.clone()))
            .collect()
    }

    /// Gives a delivery back to the mailbox.
    pub(crate) fn release(&self, id: &str) {
        self.claimed.locked().remove(id);
    }

    /// Makes a delivery claimable and tells the session's hook. It is
    /// released first: a claim running in between then takes it, and the
    /// flag raised after is harmless, whereas the other order lets that
    /// claim lower the flag and leaves the delivery pending with no flag.
    pub(crate) fn hand_to_hook(&self, id: &str, session: &SessionId) -> std::io::Result<()> {
        self.release(id);
        crate::mailbox::raise(&self.mail, session)
    }

    /// Whether a delivery was handed out.
    pub(crate) fn handed_out(&self, id: &str) -> bool {
        self.claimed.locked().contains(id)
    }

    /// The oldest request a hosted session waits on, by its protocol's
    /// request ID.
    pub(crate) fn host_request(&self, session: &SessionId) -> Option<String> {
        self.with_hosted(session, |h| Ok(h.request()))
            .ok()
            .flatten()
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
            let confirmed =
                polylogue_model::live::channel::harness(crate::hook::Harness::ClaudeCode.origin())
                    .and_then(|declared| {
                        let event = declared.permission_hook?;
                        declared
                            .hook_events_from
                            .iter()
                            .find(|(known, _)| *known == event)
                            .and_then(|(_, from)| crate::hook::HarnessVersion::parse(from))
                    });
            crate::hook::probe_version(crate::hook::Harness::ClaudeCode)
                .zip(confirmed)
                .is_some_and(|(installed, from)| installed >= from)
        };
        if asks {
            let _ = self.permission_hook.set(());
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

    /// Takes a hosted Codex thread in, recording it for reattachment; its
    /// thread names the session.
    pub(crate) fn host_codex(
        &self,
        hosted: HostedCodex,
        started_by: &polylogue_model::Author,
    ) -> std::io::Result<SessionId> {
        let session = SessionId::parse(&format!("codex:{}", hosted.thread()))
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        crate::hosting::write_record(
            &self.hosts,
            &format!("codex-{}", hosted.thread()),
            &crate::hosting::Record {
                session: session.to_string(),
                protocol: polylogue_model::live::channel::HostProtocol::CodexAppServer,
                protocol_session: Some(hosted.thread().to_owned()),
                started_by: started_by.clone(),
            },
        )?;
        self.hold(&session, HostedSession::Codex(hosted));
        Ok(session)
    }

    /// Takes a hosted session's connection in.
    pub(crate) fn hold(&self, session: &SessionId, hosted: HostedSession) {
        if let HostedSession::Stdio(stdio) = &hosted {
            // A message that waited for the running prompt is recorded
            // when it is written, or `not_sent` when it is dropped.
            let reports = self.reports.locked().clone();
            stdio.on_sent(Arc::new(move |delivery: &str, sent| {
                let _ = reports.send(Report::Sent {
                    delivery: delivery.to_owned(),
                    sent,
                });
            }));
            let reports = self.reports.locked().clone();
            let session = session.clone();
            stdio.on_queue(Arc::new(move |queued| {
                let _ = reports.send(Report::Queued {
                    session: session.clone(),
                    queued,
                });
            }));
        }
        self.hosted
            .locked()
            .insert(session.to_string(), Arc::new(Mutex::new(hosted)));
    }

    pub(crate) fn watch_delivery(
        &self,
        id: &str,
        written: std::sync::mpsc::Receiver<
            polylogue_store::Result<
                polylogue_store::archive::writer::Committed<
                    polylogue_store::user_writes::WriteResult,
                >,
            >,
        >,
    ) {
        if !self.report(Report::DeliveryWrite {
            id: id.into(),
            written,
        }) {
            self.delivery_write_failed(id, "the acts worker stopped");
        }
    }

    pub(crate) fn delivery_write_failed(&self, id: &str, error: impl std::fmt::Display) {
        self.delivery_write_failures.fetch_add(1, Ordering::Relaxed);
        polylogue_store::log!(warning, "delivery {id} could not be recorded: {error}");
    }

    pub(crate) fn mailbox_failed(&self, action: &str, error: impl std::fmt::Display) {
        self.mailbox_failures.fetch_add(1, Ordering::Relaxed);
        polylogue_store::log!(warning, "session mailbox {action} failed: {error}");
    }

    /// Connects again to every recorded hosted session, after a daemon
    /// start; records whose host or thread is gone are removed. Returns
    /// the submitted deliveries the surviving hosts could identify.
    pub(crate) fn reattach(&self) -> Vec<(SessionId, String)> {
        use polylogue_model::live::channel::HostProtocol;
        let codex_socket = self.codex_for_act();
        let mut submitted = Vec::new();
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
                    .and_then(|socket| {
                        HostedCodex::reattach(
                            socket,
                            record.protocol_session.as_deref().unwrap_or_default(),
                        )
                    })
                    .map(|hosted| (HostedSession::Codex(hosted), Vec::new())),
                _ => crate::hosting::HostedStdio::reattach(
                    &crate::hosting::socket_path(&self.hosts, &key),
                    &record,
                )
                .map(|(hosted, deliveries)| (HostedSession::Stdio(hosted), deliveries)),
            };
            match hosted {
                Ok((hosted, deliveries)) => {
                    self.hold(&session, hosted);
                    submitted.extend(deliveries.into_iter().map(|id| (session.clone(), id)));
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
        submitted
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
    pub(crate) fn host_starter(&self, session: &SessionId) -> Option<polylogue_model::Author> {
        crate::hosting::records(&self.hosts)
            .into_iter()
            .flatten()
            .find(|(_, record)| record.session == session.to_string())
            .map(|(_, record)| record.started_by)
    }

    /// Lets go of a session that ended: its connection and its record.
    pub(crate) fn release_host(&self, session: &SessionId) {
        self.hosted.locked().remove(&session.to_string());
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
        act: impl FnOnce(&mut HostedSession) -> std::io::Result<T>,
    ) -> Result<T, String> {
        let handle = self
            .handle(session)
            .ok_or_else(|| "the session is not hosted".to_owned())?;
        let mut connection = handle.locked();
        act(&mut connection).map_err(|e| e.to_string())
    }

    /// Sends a message to a hosted session: `true` when written now,
    /// `false` when it waits for the running prompt (its outcome is then
    /// recorded under `delivery` when it is written or dropped).
    pub(crate) fn host_send(
        &self,
        session: &SessionId,
        text: &str,
        delivery: Option<&str>,
    ) -> Result<bool, SendFailure> {
        let handle = self
            .handle(session)
            .ok_or_else(|| SendFailure::NotSent("the session is not hosted".into()))?;
        handle.locked().send(text, delivery)
    }

    pub(crate) fn host_queued(&self, session: &SessionId, delivery: &str) -> bool {
        self.handle(session)
            .is_some_and(|handle| match &*handle.locked() {
                HostedSession::Stdio(host) => host.queued(delivery),
                HostedSession::Codex(_) => false,
            })
    }

    pub(crate) fn host_answer(
        &self,
        session: &SessionId,
        approve: bool,
        text: Option<&str>,
    ) -> Result<Option<crate::protocol::acts::AnswerCancellation>, String> {
        self.with_hosted(session, |h| h.answer(approve, text))
    }

    pub(crate) fn host_interrupt(&self, session: &SessionId) -> Result<(), String> {
        self.with_hosted(session, HostedSession::interrupt)
    }

    /// Starts a resumed run, or queues it behind the session's run in
    /// progress. A new run reports when the harness process starts.
    pub(crate) fn resume(
        &self,
        run: ResumeRun,
    ) -> Result<Option<std::sync::mpsc::Receiver<Result<(), String>>>, String> {
        {
            let mut resuming = self.resuming.locked();
            let key = run.session.to_string();
            if let Some(queue) = resuming.get_mut(&key) {
                queue.push_back(run);
                return Ok(None);
            }
            resuming.insert(key, VecDeque::new());
        }
        let delivery = run.delivery.clone();
        let session = run.session.clone();
        let (started, wait) = std::sync::mpsc::channel();
        if !self.report(Report::Resume(run, started)) {
            // Nothing runs: the messages go back to the mailbox, where they
            // are handled like any other.
            self.release(&delivery);
            while let Some(queued) = self.resume_finished(&session) {
                self.release(&queued.delivery);
            }
            return Err("the daemon's resume worker is unavailable".into());
        }
        Ok(Some(wait))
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
/// whether the installed harness asks the permission hook, and whether it
/// has a headless resume.
pub(crate) fn probe(acts: &LiveActs, session: &SessionId, facts: &LiveFacts) -> Probe {
    let harness = session.origin().as_str().to_owned();
    Probe {
        hosted: acts.is_hosted(session),
        hooks: facts.root.is_some() || facts.hook_activity.is_some(),
        permission_hook: polylogue_model::live::channel::harness(&harness)
            .is_some_and(|h| h.permission_hook.is_some())
            && acts.permission_hook(),
        headless_resume: polylogue_model::live::channel::harness(&harness)
            .is_some_and(|h| h.headless_resume.is_some()),
        harness,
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
