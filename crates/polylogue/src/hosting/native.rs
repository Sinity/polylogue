//! One receiver for native events, calls and connection changes. A pending
//! permission belongs to the host. An unwritten prompt belongs to the socket.
use super::wire::{HostHello, View};
use super::*;
use crate::protocol::acts::AnswerCancellation;
use polylogue_model::Timestamp;
use std::io;
use std::sync::mpsc;

enum NativeWrite {
    Prompt(Option<Timestamp>),
    Control,
}

pub(super) struct Native {
    config: HostConfig,
    identity: Option<polylogue_model::live::ProcessIdentity>,
    pid: u32,
    status: Status,
    input: Option<std::process::ChildStdin>,
    closed: UnixStream,
    session: Option<SessionId>,
    initializing: Option<&'static str>,
    incarnation: String,
    connection: u64,
    client: Option<UnixStream>,
    submitted: u64,
    claude_turns: usize,
    prompt: Option<String>,
    queued: VecDeque<(String, String)>,
    questions: VecDeque<Question>,
    ordinal: u64,
    first: Option<mpsc::Sender<()>>,
    word: &'static str,
    waiting: usize,
    facts: crate::live_events::StreamFacts,
    stream: crate::live_events::PendingLines,
}

pub(super) fn connection(
    host: Arc<Mutex<Native>>,
    stream: UnixStream,
    connected: mpsc::SyncSender<()>,
) {
    let Ok(join) = wire::receive(&stream, Some(Instant::now() + HOST_WAIT)) else {
        return;
    };
    let Ok(client) = stream.try_clone() else {
        return;
    };
    let Some(connection) = host.locked().attach(client, join) else {
        return;
    };
    // Only the first attachment needs to wake the starter.
    connected.try_send(()).ok();
    while let Ok(call) = wire::receive(&stream, None) {
        let mut native = host.locked();
        if !native.current(connection) {
            return;
        }
        let first = native.call(call);
        native.publish();
        drop(native);
        // This connection has one outstanding call. While waiting for the
        // first output it can still be superseded by a new connection.
        if let Some(first) = first
            && matches!(
                first.recv_timeout(HOST_WAIT),
                Err(mpsc::RecvTimeoutError::Timeout)
            )
        {
            let mut native = host.locked();
            if native.current(connection) && native.first.take().is_some() {
                native.emit(Event::Reply(Ok(Reply::FirstFailed(
                    "the harness did not answer its first turn".into(),
                ))));
            }
        }
    }
    let mut native = host.locked();
    if native.current(connection) {
        native.detach();
        native.publish();
    }
}

fn refused(detail: impl Into<String>) -> SendFailure {
    SendFailure::NotSent(detail.into())
}

impl Native {
    pub(super) fn new(
        config: HostConfig,
        identity: Option<polylogue_model::live::ProcessIdentity>,
        status: Status,
        input: std::process::ChildStdin,
        closed: UnixStream,
        pid: u32,
    ) -> io::Result<Self> {
        use rustix::fs::{OFlags, fcntl_getfl, fcntl_setfl};
        fcntl_setfl(&input, fcntl_getfl(&input)? | OFlags::NONBLOCK)?;
        let session = config
            .session_id
            .as_ref()
            .map(|id| SessionId::parse(&format!("{}:{id}", config.harness)))
            .transpose()
            .map_err(io::Error::other)?;
        let incarnation = uuid::Uuid::new_v4().to_string();
        Ok(Self {
            facts: crate::live_events::StreamFacts::new(
                config.protocol.as_str(),
                incarnation.clone(),
                identity.clone(),
            ),
            stream: crate::live_events::PendingLines::new(
                "stream",
                "host-stream",
                Default::default(),
            ),
            config,
            identity,
            status,
            input: Some(input),
            closed,
            pid,
            session,
            initializing: None,
            incarnation,
            connection: 0,
            client: None,
            submitted: 0,
            claude_turns: 0,
            prompt: None,
            queued: VecDeque::new(),
            questions: VecDeque::new(),
            ordinal: 0,
            first: None,
            word: "idle",
            waiting: 0,
        })
    }

    fn current(&self, connection: u64) -> bool {
        self.connection == connection
            && self.client.is_some()
            && !self.status.stopping.load(Ordering::Acquire)
    }

    fn attach(&mut self, socket: UnixStream, join: Join) -> Option<u64> {
        if self.status.stopping.load(Ordering::Acquire)
            || join.protocol != self.config.protocol
            || match join.resume {
                Some((session, incarnation)) => {
                    self.incarnation != incarnation || self.session.as_ref()?.to_string() != session
                }
                None => self.connection != 0,
            }
        {
            return None;
        }
        self.detach();
        self.connection += 1;
        self.client = Some(socket);
        self.publish();
        if self.session.is_some() {
            self.hello();
        } else {
            self.initialize(
                "initialize",
                json!({"protocolVersion":1,"clientCapabilities":{
                "fs":{"readTextFile":false,"writeTextFile":false},"terminal":false}}),
            );
        }
        Some(self.connection)
    }

    fn initialize(&mut self, method: &'static str, params: Value) {
        self.initializing = Some(method);
        // An agent that exited before the write gives its diagnosis at EOF.
        self.write(
            json!({"jsonrpc":"2.0","method":method,"id":method,"params":params}),
            NativeWrite::Control,
        )
        .ok();
    }

    fn hello(&mut self) {
        self.emit(Event::Hello(HostHello {
            protocol: self.config.protocol,
            session: self.session.as_ref().expect("initialized").to_string(),
            incarnation: self.incarnation.clone(),
            view: self.view(),
            active: self.prompt.clone(),
            submitted: self.submitted,
        }));
    }

    fn detach(&mut self) {
        if let Some(old) = self.client.take() {
            // An already disconnected client is just as detached.
            old.shutdown(std::net::Shutdown::Both).ok();
        }
        self.first = None;
        self.queued.clear();
    }

    fn emit(&mut self, event: Event) {
        if let Some(client) = self.client.as_ref()
            && wire::frame(&event)
                .and_then(|bytes| {
                    crate::socket::send_until(client, &bytes, Instant::now() + HOST_WAIT)
                })
                .is_err()
        {
            self.detach();
        }
    }

    fn view(&self) -> View {
        View {
            question: self.questions.front().cloned(),
            waiting: self.queued.len() + self.claude_turns.saturating_sub(1),
            busy: self.prompt.is_some() || self.claude_turns != 0,
            turn: self
                .prompt
                .as_ref()
                .map(|_| format!("{}.{}", self.incarnation, self.submitted)),
        }
    }

    fn publish(&mut self) {
        let Some(session) = &self.session else { return };
        let view = self.view();
        let word = if view.question.is_some() {
            "blocked"
        } else if view.busy {
            "busy"
        } else {
            "idle"
        };
        if word != self.word {
            self.word = word;
            status_line(
                &mut self.status,
                &self.config,
                session,
                self.identity.as_ref(),
                "HostedStatus",
                Some(word),
                None,
            );
        }
        if view.waiting != self.waiting {
            self.waiting = view.waiting;
            status_line(
                &mut self.status,
                &self.config,
                session,
                self.identity.as_ref(),
                "HostedQueued",
                None,
                Some(view.waiting),
            );
        }
        retry_status(&mut self.status, &self.config);
    }

    /// The turn running now: the oldest prompt without a result.
    fn running_turn(&self) -> Option<String> {
        let open = match self.config.protocol {
            StdioProtocol::ClaudeStreamJson => self.claude_turns as u64,
            StdioProtocol::Acp => u64::from(self.prompt.is_some()),
        };
        (open != 0).then(|| format!("{}.{}", self.incarnation, self.submitted - open + 1))
    }

    /// Writes stream lines, and those an earlier failure kept.
    fn write_stream(&mut self, lines: &[Value]) -> io::Result<()> {
        match &self.config.spool {
            Some(spool) => self.stream.append(spool, &self.status.boot, lines),
            None => Ok(()),
        }
    }

    /// Records the agent's message. The turn's end carries the counts of
    /// the ticks and parts that have no line of their own.
    fn record(&mut self, message: &Value) {
        use polylogue_sources::harness_stream;
        let (Some(session), Some(_)) = (self.session.clone(), &self.config.spool) else {
            return;
        };
        let (fact, ends) = match self.config.protocol {
            StdioProtocol::ClaudeStreamJson => {
                (harness_stream::claude(message), message["type"] == "result")
            }
            StdioProtocol::Acp => (
                harness_stream::acp(message),
                message.get("method").is_none() && self.prompt.is_some(),
            ),
        };
        let turn = self.running_turn();
        let mut lines = self.facts.received(&session, turn.as_deref(), fact);
        if ends
            && let Some(line) = lines.last_mut()
            && let Some(counted) = self.facts.take_counted()
        {
            line["payload"]["not_recorded"] = counted;
        }
        // PendingLines keeps a line whose write failed for the next one.
        self.write_stream(&lines).ok();
    }

    /// Records what this side wrote to the agent.
    fn record_sent(&mut self, name: &str, turn: Option<&str>, data: Value) {
        if let Some(session) = self.session.clone() {
            let line = self.facts.own(&session, turn, name, "sent", data);
            // As above, a failed write is retried with the next line.
            self.write_stream(&[line]).ok();
        }
    }

    /// Bytes the agent printed that are no message of its protocol.
    pub(super) fn unreadable(&mut self, bytes: usize) {
        if let Some(session) = self.session.clone() {
            let turn = self.running_turn();
            let line = self.facts.own(
                &session,
                turn.as_deref(),
                "unreadable_output",
                "received",
                json!({ "bytes": bytes }),
            );
            // As above, a failed write is retried with the next line.
            self.write_stream(&[line]).ok();
        }
    }

    pub(super) fn finish(&mut self, reason: &str) -> io::Result<()> {
        self.drop_queue("the host connection closed before the queued prompt was sent");
        let turn = self.running_turn();
        let closing = self.session.clone().map(|session| {
            let partial = self.facts.end_parts(&session, turn.as_deref(), false);
            let counted = self.facts.take_counted();
            let data = json!({ "reason": reason, "turn_open": turn.is_some(),
                "not_recorded": counted });
            let closed = self
                .facts
                .own(&session, turn.as_deref(), "closed", "observed", data);
            partial.into_iter().chain([closed]).collect::<Vec<_>>()
        });
        let stream = self.write_stream(closing.as_deref().unwrap_or_default());
        if let Some(session) = &self.session {
            status_line(
                &mut self.status,
                &self.config,
                session,
                self.identity.as_ref(),
                "HostedEnded",
                Some(reason),
                None,
            );
        }
        let result = flush_spool(&mut self.status, &self.config).and(stream);
        self.emit(Event::Ended(reason.into()));
        self.detach();
        result
    }

    fn call(&mut self, call: Call) -> Option<mpsc::Receiver<()>> {
        let result = match call {
            _ if self.session.is_none() => Err(refused("the native session is not ready")),
            Call::View => Ok(Reply::View(self.view())),
            Call::Queued(id) => Ok(Reply::Queued(
                self.queued.iter().any(|(delivery, _)| delivery == &id),
            )),
            Call::StopEmpty if self.submitted == 0 => {
                stop_agent(self.pid);
                Ok(Reply::Done)
            }
            Call::StopEmpty => Err(refused("the session has already received a turn")),
            Call::Send { first: true, .. } if self.submitted != 0 => {
                Err(refused("the first prompt was already submitted"))
            }
            Call::Send {
                delivery,
                text,
                first,
                before,
            } => {
                let sent = self.send(delivery, text, before);
                if first && matches!(sent, Ok(true) | Err(SendFailure::Unknown(_))) {
                    let (sender, receiver) = mpsc::channel();
                    self.first = Some(sender);
                    return Some(receiver);
                }
                sent.map(Reply::Sent)
            }
            Call::Answer {
                question,
                approve,
                text,
            } => self
                .answer(&question, approve, text.as_deref())
                .map(Reply::Answered),
            Call::Interrupt { turn } => self.interrupt(turn).map(|()| Reply::Done),
        };
        self.emit(Event::Reply(result));
        None
    }

    fn write(&mut self, message: Value, operation: NativeWrite) -> Result<(), SendFailure> {
        let mut bytes = serde_json::to_vec(&message).map_err(|e| refused(e.to_string()))?;
        bytes.push(b'\n');
        // A client can disappear while a queued prompt is being encoded.
        // Native replies (including local method refusals) need no daemon.
        if matches!(operation, NativeWrite::Prompt(_))
            && !self.client.as_ref().is_some_and(connected)
        {
            return Err(refused(
                "the submitting connection closed before the native write",
            ));
        }
        let input = self
            .input
            .as_mut()
            .ok_or_else(|| refused("the native input is closed"))?;
        if let NativeWrite::Prompt(Some(deadline)) = operation
            && Timestamp::from(jiff::Timestamp::now()) >= deadline
        {
            return Err(refused("hosted send deadline expired"));
        }
        if let Err(error) = write_pipe(input, &self.closed, &bytes) {
            // Never append another native message to a possibly partial line.
            self.input = None;
            return Err(SendFailure::Unknown(error.to_string()));
        }
        Ok(())
    }

    fn send(
        &mut self,
        delivery: String,
        text: String,
        before: Option<Timestamp>,
    ) -> Result<bool, SendFailure> {
        if before.is_some()
            && (self.view().busy || !self.queued.is_empty() || !self.questions.is_empty())
        {
            return Err(refused(
                "the hosted session cannot accept an immediate prompt",
            ));
        }
        if self.prompt.is_some() {
            self.queued.push_back((delivery, text));
            return Ok(false);
        }
        let session = self
            .session
            .as_ref()
            .ok_or_else(|| refused("no native session"))?;
        let message = match self.config.protocol {
            StdioProtocol::ClaudeStreamJson => {
                json!({"type":"user","message":{"role":"user","content":[{"type":"text","text":text}]},"parent_tool_use_id":null,"session_id":""})
            }
            StdioProtocol::Acp => {
                json!({"jsonrpc":"2.0","id":format!("delivery:{delivery}"),"method":"session/prompt","params":{
                    "sessionId":session.native().as_str(),"prompt":[{"type":"text","text":text}]
                }})
            }
        };
        let result = self.write(message, NativeWrite::Prompt(before));
        if !matches!(result, Err(SendFailure::NotSent(_))) {
            self.submitted += 1;
        }
        result?;
        let turn = format!("{}.{}", self.incarnation, self.submitted);
        self.record_sent(
            "prompt",
            Some(&turn),
            json!({ "delivery": delivery, "text": text }),
        );
        match self.config.protocol {
            StdioProtocol::ClaudeStreamJson => self.claude_turns += 1,
            StdioProtocol::Acp => self.prompt = Some(delivery),
        }
        Ok(true)
    }

    fn answer(
        &mut self,
        question: &Question,
        approve: bool,
        text: Option<&str>,
    ) -> Result<Option<AnswerCancellation>, SendFailure> {
        let pending = self
            .questions
            .front()
            .filter(|id| *id == question)
            .ok_or_else(|| {
                refused("the displayed request is no longer pending; nothing was answered")
            })?;
        let request = pending
            .request
            .as_ref()
            .ok_or_else(|| refused("missing permission request"))?;
        let reply = answer_message(self.config.protocol, request, approve, text);
        let request_id = match self.config.protocol {
            StdioProtocol::ClaudeStreamJson => request["request_id"].clone(),
            StdioProtocol::Acp => request["id"].clone(),
        };
        let cancellation =
            (reply["result"]["outcome"]["outcome"] == "cancelled").then(|| AnswerCancellation {
                options: request["params"]["options"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|option| option["kind"].as_str().map(str::to_owned))
                    .collect(),
            });
        let written = self.write(reply, NativeWrite::Control);
        if !matches!(written, Err(SendFailure::NotSent(_))) {
            self.questions.pop_front();
        }
        written?;
        let turn = self.running_turn();
        let data = json!({ "request_id": request_id, "approved": approve,
            "cancelled": cancellation.is_some() });
        self.record_sent("answer", turn.as_deref(), data);
        Ok(cancellation)
    }

    fn drop_queue(&mut self, reason: &str) {
        for (delivery, _) in std::mem::take(&mut self.queued) {
            self.emit(Event::Sent(delivery, Err(refused(reason))));
        }
    }

    fn interrupt(&mut self, turn: Option<String>) -> Result<(), SendFailure> {
        if turn.is_some() && self.view().turn != turn {
            return Err(refused("the bound prompt is no longer running"));
        }
        let running = self.running_turn();
        match self.config.protocol {
            StdioProtocol::ClaudeStreamJson => {
                let id = uuid::Uuid::new_v4().to_string();
                let message = json!({"type":"control_request","request_id":id,
                    "request":{"subtype":"interrupt"}});
                self.write(message, NativeWrite::Control)?;
                self.record_sent("interrupt", running.as_deref(), json!({ "request_id": id }));
                Ok(())
            }
            StdioProtocol::Acp => {
                if self.prompt.is_none() {
                    return Err(refused("no prompt is running"));
                }
                self.drop_queue("the running prompt was interrupted before it was sent");
                let session = self
                    .session
                    .as_ref()
                    .expect("initialized")
                    .native()
                    .as_str();
                let cancel = json!({"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":session}});
                self.write(cancel, NativeWrite::Control)?;
                self.record_sent("interrupt", running.as_deref(), Value::Null);
                for question in std::mem::take(&mut self.questions) {
                    let Some(request) = question.request else {
                        continue;
                    };
                    let reply = json!({"jsonrpc":"2.0","id":request["id"],
                        "result":{"outcome":{"outcome":"cancelled"}}});
                    self.write(reply, NativeWrite::Control)?;
                }
                Ok(())
            }
        }
    }

    fn ask(&mut self, message: Value) {
        self.ordinal += 1;
        self.questions.push_back(Question {
            incarnation: self.incarnation.clone(),
            ordinal: self.ordinal,
            request: Some(message),
        });
    }

    fn first_output(&mut self, error: Option<String>) {
        if self.first.take().is_some() {
            self.emit(Event::Reply(Ok(
                error.map_or(Reply::Sent(true), Reply::FirstFailed)
            )));
        }
    }

    pub(super) fn absorb(&mut self, message: Value) {
        self.record(&message);
        match self.config.protocol {
            StdioProtocol::ClaudeStreamJson => {
                if self.claude_turns != 0 && message["type"].is_string() {
                    let error =
                        (message["type"] == "result" && message["is_error"] == true).then(|| {
                            message["result"]
                                .as_str()
                                .or_else(|| message["subtype"].as_str())
                                .unwrap_or("the harness answered its first turn with an error")
                                .to_owned()
                        });
                    self.first_output(error);
                }
                match message["type"].as_str() {
                    Some("control_request")
                        if message["request"]["subtype"] == "can_use_tool"
                            && message.get("request_id").is_some() =>
                    {
                        self.ask(message)
                    }
                    Some("control_cancel_request") => self.questions.retain(|q| {
                        q.request
                            .as_ref()
                            .is_none_or(|r| r["request_id"] != message["request_id"])
                    }),
                    Some("result") => {
                        self.claude_turns = self.claude_turns.saturating_sub(1);
                        self.questions.clear();
                    }
                    _ => {}
                }
            }
            StdioProtocol::Acp => self.acp(message),
        }
        self.publish();
    }

    fn acp(&mut self, message: Value) {
        if let Some(method) = message.get("method") {
            let same = self.session.as_ref().is_some_and(|s| {
                message["params"]["sessionId"].as_str() == Some(s.native().as_str())
            });
            if same && method == "session/request_permission" && message.get("id").is_some() {
                self.first_output(None);
                self.ask(message);
            } else if message.get("id").is_some() {
                let refusal = json!({"jsonrpc":"2.0","id":message["id"],
                    "error":{"code":-32601,"message":"Polylogue does not provide this method"}});
                // As for initialization, EOF supplies the native agent's exit diagnosis.
                self.write(refusal, NativeWrite::Control).ok();
            } else if same && method == "session/update" {
                self.first_output(None);
            }
            return;
        }
        if self.session.is_none() {
            let Some(id) = self.initializing else { return };
            if message["id"] != id {
                return;
            }
            self.initializing = None;
            match message["id"].as_str() {
                Some("initialize" | "session/new") if message.get("error").is_some() => {
                    self.emit(Event::Ended(format!(
                        "the agent refused {}: {}",
                        message["id"], message["error"]
                    )))
                }
                Some("initialize") => self.initialize(
                    "session/new",
                    json!({"cwd":self.config.cwd,"mcpServers":[]}),
                ),
                Some("session/new") => {
                    self.session = message["result"]["sessionId"].as_str().and_then(|id| {
                        SessionId::parse(&format!("{}:{id}", self.config.harness)).ok()
                    });
                    if self.session.is_some() {
                        self.hello();
                    } else {
                        self.emit(Event::Ended("session/new named no session".into()));
                    }
                }
                _ => {}
            }
            return;
        }
        let Some(delivery) = message["id"]
            .as_str()
            .and_then(|id| id.strip_prefix("delivery:"))
        else {
            return;
        };
        if self.prompt.as_deref() != Some(delivery) {
            return;
        }
        let error = message.get("error").map(Value::to_string);
        if self.first.is_some() {
            self.first_output(error);
        } else if let Some(detail) = error {
            self.emit(Event::Failed(delivery.into(), detail));
        }
        self.prompt = None;
        self.questions.clear();
        self.publish();
        if let Some((delivery, text)) = self.queued.pop_front() {
            let sent = self.send(delivery.clone(), text, None).map(drop);
            let failed = sent.is_err();
            self.emit(Event::Sent(delivery, sent));
            if failed {
                self.drop_queue("the native input is closed");
            }
        }
    }
}

fn connected(socket: &UnixStream) -> bool {
    use rustix::net::{RecvFlags, recv};
    let mut byte = [0; 1];
    match recv(socket, &mut byte[..], RecvFlags::DONTWAIT | RecvFlags::PEEK) {
        Ok((n, _)) => n > 0,
        Err(error) => error == rustix::io::Errno::AGAIN,
    }
}

fn write_pipe(
    input: &mut std::process::ChildStdin,
    closed: &UnixStream,
    mut bytes: &[u8],
) -> io::Result<()> {
    use rustix::event::{PollFd, PollFlags, Timespec, poll};
    let until = Instant::now() + HOST_WAIT;
    while !bytes.is_empty() {
        let left = until
            .checked_duration_since(Instant::now())
            .ok_or(io::ErrorKind::TimedOut)?;
        match input.write(bytes) {
            Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
            Ok(n) => bytes = &bytes[n..],
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                let mut fds = [
                    PollFd::new(&*input, PollFlags::OUT),
                    PollFd::new(closed, PollFlags::IN),
                ];
                let timeout = Timespec::try_from(left).map_err(io::Error::other)?;
                match poll(&mut fds, Some(&timeout)) {
                    Ok(0) => return Err(io::ErrorKind::TimedOut.into()),
                    Ok(_) if !fds[1].revents().is_empty() => {
                        return Err(io::ErrorKind::BrokenPipe.into());
                    }
                    Ok(_) | Err(rustix::io::Errno::INTR) => continue,
                    Err(e) => return Err(e.into()),
                }
            }
            Err(e) => return Err(e),
        }
    }
    Ok(())
}
