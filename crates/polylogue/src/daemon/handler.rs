//! One function answers every request on every transport.
//!
//! [`answer`] takes the shared request, the [`Caller`] its transport made
//! and the transport's [`Output`], and runs the row's [`Operation`] on the
//! calling thread: the socket's connection thread, a blocking task of the
//! HTTP listener, a web view or a test. [`ask`] is the same path for
//! in-process callers, with typed arguments and a typed answer. Each row
//! names its operation as one erased [`Row`] built from the operation's
//! type, so a row without an operation does not compile and nothing joins
//! two tables by name.
use super::Failure;
use super::output::{CollectedReply, Output};
use super::service::Daemon;
use crate::commands::Command;
use crate::operation::Caller;
use crate::protocol::ProductCode as _;
use command_surface::{
    Answer, Deadline, DeclarationsBuilder, JsonSchema, Outcome, RunnableRequest, TextStyle,
    TokenBudget,
};
use polylogue_model::authorship::Channel;
use polylogue_reading::operation::{Context, Invocation};
pub(crate) use polylogue_store::ConnectionClass;
use polylogue_store::read::limit::ReadLimit;
use serde::{Serialize, de::DeserializeOwned};
use serde_json::Value;
use std::any::TypeId;
use std::cell::RefCell;
use std::io::Write;
use std::marker::PhantomData;
use std::sync::Arc;

/// One daemon operation: its argument and reply types, how a request is
/// treated, and what answers it.
pub(crate) trait Operation: 'static {
    type Arguments: Serialize + DeserializeOwned + JsonSchema;
    type Reply: Serialize + DeserializeOwned + JsonSchema;
    /// The reply as text for a person or a model.
    const PRINT: fn(&Self::Reply, TextStyle) -> String = crate::print::json::<Self::Reply>;
    /// How this request is treated, decided from its typed arguments and the
    /// channel that carried it. A refusal here runs nothing.
    fn policy(arguments: &Self::Arguments, channel: Channel) -> Result<Policy, Failure>;
    fn run(arguments: Self::Arguments, call: &Call<'_>) -> Result<Answer<Self::Reply>, Failure>;
    /// The same request answered as one reply, for a caller that cannot
    /// hold a stream; none when it does not stream.
    fn without_stream(_arguments: &Self::Arguments) -> Option<Self::Arguments> {
        None
    }
}

/// How one request is treated before and while it runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Policy {
    /// Refused while writes are blocked; over HTTP only by POST.
    pub changes_archive: bool,
    /// Writes authored records or reaches a session: refused while the
    /// archive holds authored writes.
    pub authors: bool,
    pub bound: ReadTimeLimit,
    /// A read's reply must remain in the index instance it started in.
    pub pin_scope: bool,
    /// Which readers it may take.
    pub class: ConnectionClass,
    pub late: DeadlineAnswer,
    /// Continues a page from the request's cursor.
    pub pages: bool,
    /// Prepares context within the request's token budget.
    pub budgeted: bool,
    /// The latency class of these arguments, when it is not the row's:
    /// a line's class follows its steps.
    pub latency: Option<command_surface::LatencyClass>,
}

impl Policy {
    /// The latency class the request is held to.
    pub(crate) fn latency(&self, row: &Command) -> command_surface::LatencyClass {
        self.latency.unwrap_or(row.latency)
    }

    /// A transport waits through a committed write, but its preceding reads
    /// have the same time as those of a read-only request.
    pub(crate) fn read_duration(
        &self,
        deadline: Deadline,
        class: command_surface::LatencyClass,
    ) -> Option<std::time::Duration> {
        match (self.bound, deadline) {
            (ReadTimeLimit::None, _) | (ReadTimeLimit::CallerOnly, Deadline::Default) => None,
            _ => deadline.duration(Some(
                crate::commands::deadlines()
                    .get(class)
                    .unwrap_or_else(super::execution::default_read_deadline),
            )),
        }
    }
}

/// How long a request's reads may run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReadTimeLimit {
    /// The caller's deadline, else its class's, else 30 s. A request that
    /// also changes the archive meets it until its write is handed to the
    /// writer; the write then answers with its committed result.
    Whole,
    /// Only a deadline the caller names: a stream, idle-priority work.
    CallerOnly,
    /// A write: no deadline; it answers with its committed result.
    None,
}

/// What a request whose limit runs out answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DeadlineAnswer {
    /// A deadline refusal naming the stage that ran out.
    Refuse,
    /// Its empty answer, within the optional advisory's cap.
    AnswerEmpty,
}

impl Policy {
    /// A read.
    pub(crate) const READ: Policy = Policy {
        changes_archive: false,
        authors: false,
        bound: ReadTimeLimit::Whole,
        pin_scope: true,
        class: ConnectionClass::Ordinary,
        late: DeadlineAnswer::Refuse,
        pages: false,
        budgeted: false,
        latency: None,
    };

    /// A write.
    pub(crate) const WRITE: Policy = Policy {
        changes_archive: true,
        authors: true,
        bound: ReadTimeLimit::None,
        ..Self::READ
    };

    /// A write of captured input, vectors or the index, none of it authored.
    pub(crate) const DERIVED_WRITE: Policy = Policy {
        authors: false,
        ..Self::WRITE
    };
}

/// What an operation works with beside its typed arguments.
pub(crate) struct Call<'a> {
    pub permit: &'a super::service::RunningRequest,
    pub daemon: &'a Daemon,
    pub caller: &'a Caller,
    /// The request as accepted, with its clock and authorship.
    pub invocation: &'a Invocation,
    /// The caller's retry identity for writes.
    pub request_id: &'a str,
    /// Position in the line, independent of the request ID a retry may reuse.
    pub step_index: usize,
    /// Display candidates for this reply only.
    pub progress: &'a RefCell<super::verbs::read::Progress>,
    /// The page a continuing request resumes from.
    pub cursor: Option<&'a str>,
    pub budget: TokenBudget,
    /// The request's one read limit.
    pub limit: &'a ReadLimit,
    pub class: ConnectionClass,
    /// The archive position a preceding write needs the next reader to see.
    pub after_write: Option<polylogue_store::archive::writer::Position>,
    /// A step whose full line intent and population have been journaled.
    pub accepted_line: Option<crate::daemon::service::line::AcceptedLine<'a>>,
    /// Where the request's events go; its final answer is the return value.
    pub output: &'a dyn Events,
    /// The query the request runs, which a deadline refusal narrows.
    pub query: &'a RefCell<Option<String>>,
}

impl Call<'_> {
    /// The evaluation context (clock, logical day, Sinex context) of this request.
    pub fn context(&self) -> Result<Arc<Context>, Failure> {
        self.daemon
            .resolve_operation_context(self.invocation.clone())
    }

    /// The request's reader, taken in its connection class: under its limit while it
    /// reads, and only under its cancellation once a write was handed over
    /// or for a write, so a committed result is read back whatever the time.
    pub fn reader(&self) -> Result<polylogue_store::Reader<'_>, Failure> {
        let reads = &self.daemon.reads;
        let limit = ReadLimit::current()
            .unwrap_or_else(|| ReadLimit::without_deadline(self.limit.cancellation.clone()));
        Ok(match self.after_write {
            Some(position) => {
                reads.checkout_after(&self.daemon.writer(), position, self.class, &limit)?
            }
            None => reads.checkout(self.class, &limit)?,
        })
    }

    /// Runs `wait`, which holds no reader, without counting as foreground
    /// work, so idle-priority work (verification, schema inference) runs
    /// while a quiet follow waits for its next commit.
    pub fn waiting<T>(&self, wait: impl FnOnce() -> T) -> T {
        self.permit.waiting(wait)
    }

    /// Records the query this request runs, for a deadline refusal to narrow.
    pub fn runs_query(&self, text: &str) {
        self.query.replace(Some(text.to_owned()));
    }

    /// The request's events as a writer of server-sent-event frames.
    pub fn events(&self) -> EventWriter<'_> {
        EventWriter(self.output)
    }

    /// A directory the caller named, made absolute against its working
    /// directory; without one, the caller's working directory.
    pub fn directory(
        &self,
        named: Option<&std::path::Path>,
    ) -> Result<std::path::PathBuf, Failure> {
        match (named, &self.caller.cwd) {
            (Some(dir), Some(base)) => Ok(base.join(dir)),
            (Some(dir), None) if dir.is_absolute() => Ok(dir.into()),
            (Some(_), None) => Err(Failure::bad_request("`cwd` must be an absolute path")),
            (None, Some(base)) => Ok(base.clone()),
            (None, None) => Err(Failure::bad_request("`cwd` is required")),
        }
    }

    /// A path the caller named, made absolute against its working directory.
    pub fn path(&self, path: &std::path::Path, what: &str) -> Result<std::path::PathBuf, Failure> {
        resolve_path(self.caller.cwd.as_deref(), path, what)
    }
}

impl<'a> Call<'a> {
    /// A line step's call, with a request ID of its own. The line's cursor
    /// belongs to its listing, so a step starts without it.
    pub(crate) fn for_step(&self, index: usize, request_id: &'a str) -> Self {
        Self {
            request_id,
            step_index: index,
            cursor: None,
            ..*self
        }
    }
}

impl Clone for Call<'_> {
    fn clone(&self) -> Self {
        *self
    }
}
impl Copy for Call<'_> {}

/// Ends the read phase of the request this thread answers before its write
/// is handed over. An already expired read refuses the hand-over.
pub(crate) fn hand_over(stage: &'static str) -> Result<(), Failure> {
    ReadLimit::finish_scope(stage).map_err(Failure::from)
}

/// A path a caller named, made absolute against its working directory; a
/// caller without one (HTTP) names an absolute path.
fn resolve_path(
    cwd: Option<&std::path::Path>,
    path: &std::path::Path,
    what: &str,
) -> Result<std::path::PathBuf, Failure> {
    if path.is_absolute() {
        return Ok(path.into());
    }
    cwd.map(|base| base.join(path)).ok_or_else(|| {
        Failure::bad_request(format!(
            "a relative {what} requires the caller's working directory; supply an absolute path"
        ))
    })
}

/// Where a request writes its events. Every write first checks the
/// request's limit and the read scope it was accepted under, so a
/// cancelled, expired or revoked stream stops at its next event.
pub(crate) trait Events {
    fn write(&self, frames: &[u8]) -> std::io::Result<()>;
    /// Sends what the client has not yet taken, waiting for it until
    /// `until`; a producer calls it before waiting for more. A request's
    /// own events wait until its deadline.
    fn flush(&self, until: Option<std::time::Instant>) -> std::io::Result<()>;
}

/// [`Call::events`]: the request's events as `std::io::Write`.
pub(crate) struct EventWriter<'a>(&'a dyn Events);

impl Write for EventWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.write(bytes)?;
        Ok(bytes.len())
    }
    /// Events wait for the client only through [`Events::flush`], which a
    /// producer calls when it holds no reader.
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// A transport's output as the events of one request.
struct Transport<'o> {
    output: RefCell<&'o mut dyn Output>,
}

impl Events for Transport<'_> {
    fn write(&self, frames: &[u8]) -> std::io::Result<()> {
        self.output.borrow_mut().events(frames)
    }
    fn flush(&self, until: Option<std::time::Instant>) -> std::io::Result<()> {
        self.output.borrow_mut().flush(until)
    }
}

/// One row's operation, erased: its declaration, its policy and its answer
/// over the wire's JSON, all derived from the operation's type.
pub(crate) trait Row: Sync {
    fn operation(&self) -> TypeId;
    fn declare(&self, declarations: &mut DeclarationsBuilder, row: &'static Command);
    /// Decodes the arguments and states how they are treated.
    fn policy(&self, arguments: &Value, channel: Channel) -> Result<Policy, Failure>;
    /// Decodes the arguments once for a client: their policy on `channel`
    /// and, when the request would stream, the same request answered as one
    /// reply.
    fn inspect(&self, arguments: &Value, channel: Channel) -> Result<Inspection, Failure>;
    fn respond(&self, request: &AcceptedRequest<'_>, events: &dyn Events) -> Answer<Value>;
}

/// A client's view of one request, from one decode of its arguments.
pub(crate) struct Inspection {
    pub policy: Policy,
    /// The request answered as one reply, when it would stream.
    pub without_stream: Option<Value>,
}

struct OperationRow<O>(PhantomData<fn() -> O>);

/// The row of operation `O`.
pub(crate) const fn daemon<O: Operation>() -> &'static dyn Row {
    &OperationRow::<O>(PhantomData)
}

impl<O: Operation> Row for OperationRow<O> {
    fn operation(&self) -> TypeId {
        TypeId::of::<O>()
    }

    fn declare(&self, declarations: &mut DeclarationsBuilder, row: &'static Command) {
        let spec = crate::commands::specification::<O::Arguments>(row);
        let declared = if row.read_stdin.is_some() {
            declarations.declare_stdin::<O::Arguments, O::Reply>(spec, O::PRINT)
        } else {
            declarations.declare::<O::Arguments, O::Reply>(spec, O::PRINT)
        };
        declared.expect("declared command is unique");
    }

    fn policy(&self, arguments: &Value, channel: Channel) -> Result<Policy, Failure> {
        O::policy(&decode::<O::Arguments>(arguments)?, channel)
    }

    fn inspect(&self, arguments: &Value, channel: Channel) -> Result<Inspection, Failure> {
        let arguments = decode::<O::Arguments>(arguments)?;
        Ok(Inspection {
            policy: O::policy(&arguments, channel)?,
            without_stream: O::without_stream(&arguments)
                .map(|arguments| serde_json::to_value(arguments).map_err(Failure::internal))
                .transpose()?,
        })
    }

    fn respond(&self, request: &AcceptedRequest<'_>, events: &dyn Events) -> Answer<Value> {
        let arguments = match decode::<O::Arguments>(&request.request.arguments) {
            Ok(arguments) => arguments,
            Err(failure) => return failure.answer(),
        };
        let answer = respond::<O>(request, arguments, events);
        let mut problem = None;
        let value = answer.map(|reply| {
            serde_json::to_value(reply)
                .map_err(|error| problem = Some(error))
                .unwrap_or_default()
        });
        match problem {
            Some(error) => Failure::internal(error).answer(),
            None => value,
        }
    }
}

fn decode<T: DeserializeOwned>(arguments: &Value) -> Result<T, Failure> {
    if !(arguments.is_object() || arguments.is_null()) {
        return Err(Failure::bad_request("arguments must be an object"));
    }
    T::deserialize(arguments).map_err(Failure::bad_request)
}

/// The policy of a request for `row`, decoded from its JSON arguments;
/// clients ask it before sending, and a ready call before it is offered.
pub(crate) fn policy(
    row: &Command,
    arguments: &Value,
    channel: Channel,
) -> Result<Policy, Failure> {
    match row.run {
        crate::commands::CommandRunner::Daemon(operation) => operation.policy(arguments, channel),
        _ => Err(Failure::bad_request(format!(
            "{} runs in the calling process",
            row.name
        ))),
    }
}

/// A request accepted by its transport, before its operation decodes it.
pub(crate) struct AcceptedRequest<'a> {
    permit: &'a super::service::RunningRequest,
    daemon: &'a Daemon,
    row: &'static Command,
    request: &'a RunnableRequest,
    caller: &'a Caller,
    progress: &'a RefCell<super::verbs::read::Progress>,
    timing: &'a std::cell::OnceCell<(ReadLimit, std::time::Duration)>,
    /// The request's deadline, which also bounds sending its reply.
    send_until: &'a std::cell::Cell<Option<std::time::Instant>>,
}

/// The request with an MCP call's derived ID made its author's
/// ([`RunnableRequest::scoped_to`]): two sessions asking the same thing are
/// two requests, and the same session asking it again is a repeat. The
/// author is the one the daemon computed for the call (a subagent's call is
/// the subagent's), never the MCP server's guess.
pub(crate) fn scoped(request: &RunnableRequest, caller: &Caller) -> RunnableRequest {
    let shared = match command_surface::Author::parse(&caller.authorship.author.to_string()) {
        Some(author) if caller.channel() == Channel::Mcp => command_surface::Caller::default()
            .with_authorship(command_surface::Authorship {
                author,
                via: command_surface::Via::Mcp,
            }),
        _ => return request.clone(),
    };
    request.clone().scoped_to(&shared)
}

/// Answers one request on the calling thread: its events and then its
/// final answer go to `output`. This is the only way an operation runs.
pub(crate) fn answer(
    daemon: &Daemon,
    request: &RunnableRequest,
    caller: &Caller,
    output: &mut dyn Output,
) -> super::verbs::read::Progress {
    let progress = RefCell::default();
    let started = std::time::Instant::now();
    let timing = std::cell::OnceCell::new();
    let send_until = std::cell::Cell::new(None);
    let mut flight = super::execution::flight::Request::start(caller.channel());
    let request = &scoped(request, caller);
    let mut operation_name = "refused";
    let permit = match daemon.requests.enter() {
        Ok(permit) => permit,
        Err(failure) => {
            let sent = output.answer(failure.answer(), None);
            flight.finish(
                operation_name,
                if sent.is_err() { "unsent" } else { "failed" },
                None,
            );
            if let Err(error) = sent {
                log_unsent(request, &error);
            }
            return Default::default();
        }
    };
    let answer = match accept(request) {
        Ok((row, operation)) => {
            operation_name = row.name;
            let events = Transport {
                output: RefCell::new(&mut *output),
            };
            let accepted = AcceptedRequest {
                permit: &permit,
                daemon,
                row,
                request,
                caller,
                progress: &progress,
                timing: &timing,
                send_until: &send_until,
            };
            flight.run(operation_name, || operation.respond(&accepted, &events))
        }
        Err(failure) => failure.answer(),
    };
    // A deadline or a revoked scope can replace a prepared page with a refusal.
    let carries_value = answer.value().is_some();
    // Sending holds no reader and no foreground turn: a client that stops
    // reading never holds back idle-priority work.
    permit.foreground(false);
    let degraded = matches!(answer.outcome, Outcome::Degraded { .. });
    let failed = answer.is_error();
    let deadline = matches!(&answer.outcome,
        Outcome::Error(f) | Outcome::ErrorAfter {error:f,..} if f.is(polylogue_model::Code::DeadlineExceeded));
    if let Some((limit, _)) = timing.get() {
        limit.scope(|| ReadLimit::set_stage("sending reply"));
    }
    let sent = output.answer(answer, send_until.get());
    flight.finish(
        operation_name,
        if sent.is_err() {
            "unsent"
        } else if deadline {
            "deadline"
        } else if failed {
            "failed"
        } else if degraded {
            "degraded"
        } else {
            "ok"
        },
        timing.get(),
    );
    if let Some((limit, budget)) = timing.into_inner()
        && let Some(message) = super::execution::read_record(
            started.elapsed(),
            request.operation.as_str(),
            &request.request_id,
            super::execution::ReadOutcome {
                degraded,
                failed: failed || sent.is_err(),
                deadline,
                budget,
            },
            &limit,
        )
    {
        polylogue_store::log!(info, "{message}");
    }
    if let Err(error) = sent {
        log_unsent(request, &error);
        return Default::default();
    }
    let mut progress = progress.into_inner();
    if !carries_value {
        progress.retain_emitted();
    }
    progress.hold_for_display(permit);
    progress
}

fn log_unsent(request: &RunnableRequest, error: &std::io::Error) {
    if !matches!(
        error.kind(),
        std::io::ErrorKind::BrokenPipe
            | std::io::ErrorKind::ConnectionReset
            | std::io::ErrorKind::TimedOut
            | std::io::ErrorKind::WouldBlock
    ) {
        polylogue_store::log!(
            warning,
            "the answer to {} ({}) was not sent: {error}",
            request.operation,
            request.request_id
        );
    }
}

/// The row a request names, once its envelope is checked, while the daemon
/// counts it as running.
pub(crate) fn accept(
    request: &RunnableRequest,
) -> Result<(&'static Command, &'static dyn Row), Failure> {
    let row = crate::commands::command(&request.operation)
        .ok_or_else(|| Failure::bad_request(format!("unknown operation {}", request.operation)))?;
    let crate::commands::CommandRunner::Daemon(operation) = row.run else {
        return Err(Failure::bad_request(format!(
            "{} runs in the calling process",
            row.name
        )));
    };
    check_envelope(row, request)?;
    Ok((row, operation))
}

/// What the shared request format promises before an operation decodes its
/// arguments: a request ID, only the envelope options the product takes,
/// only declared arguments and well-formed steps.
fn check_envelope(row: &Command, request: &RunnableRequest) -> Result<(), Failure> {
    if request.request_id.is_empty() {
        return Err(Failure::bad_request("request_id must not be empty"));
    }
    let declarations = crate::commands::declarations();
    if let Some(option) = command_surface::RequestOption::ALL
        .into_iter()
        .find(|option| option.used_by(request) && !declarations.accepts(*option))
    {
        return Err(Failure::bad_request(format!(
            "{} does not take {}",
            crate::commands::PRODUCT,
            option.name()
        )));
    }
    let Some(object) = request.arguments.as_object() else {
        return Err(Failure::bad_request("arguments must be an object"));
    };
    if let Some(description) = declarations
        .descriptions()
        .iter()
        .find(|description| description.spec.name == row.name)
        && let Some(properties) = description.input_schema["properties"].as_object()
        && let Some(key) = object.keys().find(|key| !properties.contains_key(*key))
    {
        return Err(Failure::bad_request(format!("unknown argument {key}")));
    }
    for (argument, value) in object {
        let (Some(steps), Value::Array(values)) = (declarations.steps(row.name, argument), value)
        else {
            continue;
        };
        for (index, step) in values.iter().enumerate() {
            steps.validate_step(step).map_err(|mut failure| {
                failure.message = format!("{argument}[{index}]: {}", failure.message);
                Failure::from(failure)
            })?;
        }
    }
    Ok(())
}

/// The row whose operation is `O`.
pub(crate) fn row_of<O: Operation>() -> Option<&'static Command> {
    crate::commands::COMMANDS.iter().find(|row| {
        matches!(row.run, crate::commands::CommandRunner::Daemon(operation) if operation.operation() == TypeId::of::<O>())
    })
}

/// The steps every request takes once decoded: its policy, its checks, its
/// one read limit, then its operation on this thread under that limit.
fn respond<O: Operation>(
    accepted: &AcceptedRequest<'_>,
    arguments: O::Arguments,
    events: &dyn Events,
) -> Answer<O::Reply> {
    let AcceptedRequest {
        permit,
        daemon,
        row,
        request,
        caller,
        progress,
        send_until,
        timing,
    } = *accepted;
    let policy = match O::policy(&arguments, caller.channel()) {
        Ok(policy) => policy,
        Err(failure) => return failure.answer(),
    };
    if let Err(failure) = refused_options(row, &policy, request)
        .and_then(|()| crate::corpus::check_request(&daemon.config.paths, request))
    {
        return failure.answer();
    }
    if policy.authors
        && let Err(error) = daemon.archive.write_hold().admit()
    {
        return Failure::store(&error).answer();
    }
    let class = policy.latency(row);
    let limit = limit(request.deadline, &policy, class, caller);
    if policy.pages
        && !policy.changes_archive
        && (policy.bound == ReadTimeLimit::Whole || limit.deadline().is_some())
    {
        use command_surface::LatencyClass;
        let budget = crate::commands::first_page_budget(class).unwrap_or_else(|| {
            std::time::Duration::from_millis(match class {
                LatencyClass::Brief => 300,
                LatencyClass::Aggregate => 400,
                LatencyClass::Completion => 50,
                LatencyClass::Status => 100,
                _ => 1000,
            })
        });
        limit.record_timeline();
        timing.get_or_init(|| (limit.clone(), budget));
    }
    send_until.set(limit.deadline());
    let scope = if policy.changes_archive || !policy.pin_scope {
        None
    } else {
        match daemon.reads.scope_token() {
            Ok(scope) => Some(scope),
            Err(error) => return Failure::store(&error).answer(),
        }
    };
    // A read meets the caller's bound in its limit; a write meets it when
    // the writer is about to take it.
    let invocation = caller.invocation(daemon, request);
    let guarded = ScopedEvents {
        inner: events,
        limit: limit.clone(),
        scope: scope.clone(),
        stopped: RefCell::new(None),
    };
    let query = RefCell::new(None);
    let call = Call {
        permit,
        daemon,
        caller,
        invocation: &invocation,
        request_id: &request.request_id,
        step_index: 0,
        progress,
        cursor: request.cursor.as_deref(),
        budget: request.budget_tokens,
        limit: &limit,
        class: policy.class,
        after_write: None,
        accepted_line: None,
        output: &guarded,
        query: &query,
    };
    permit.foreground(policy.class != ConnectionClass::Background);
    let _doing: polylogue_store::activity::ActivityGuard =
        polylogue_store::activity::doing_on("answering a request", row.name);
    let mut answer = within_limit(
        &limit,
        policy.bound != ReadTimeLimit::None,
        policy.late == DeadlineAnswer::AnswerEmpty,
        row.name,
        &|| query.borrow().clone(),
        || {
            polylogue_model::caught(|| O::run(arguments, &call))
                .unwrap_or_else(|panic| Err(Failure::from(panic)))
                .unwrap_or_else(Failure::answer)
        },
    );
    if let Some(failure) = guarded.stopped.take() {
        let stopped = match limit.check() {
            Err(error) => {
                super::execution::stopped_read(&error, row.name, query.borrow().as_deref(), &limit)
            }
            Ok(()) => failure.answer(),
        };
        answer = match (answer.outcome, stopped.outcome) {
            (Outcome::ErrorAfter { value, .. }, Outcome::Error(error)) => Answer {
                outcome: Outcome::ErrorAfter { value, error },
                envelope: answer.envelope,
            },
            (_, outcome) => Answer {
                outcome,
                envelope: stopped.envelope,
            },
        };
    }
    if let Outcome::Error(failure) | Outcome::ErrorAfter { error: failure, .. } =
        &mut answer.outcome
    {
        // Only an envelope cursor can restart this way. Replaying a whole
        // line with a stale read step could also repeat earlier writes.
        if request.cursor.is_some()
            && failure.is(polylogue_model::Code::StaleCursor)
            && failure.suggestion().is_none()
        {
            let mut start_over = request.clone();
            start_over.request_id = polylogue_store::user_writes::new_request_id();
            start_over.cursor = None;
            *failure = failure
                .clone()
                .with_suggestion(command_surface::Suggestion::Request(start_over));
        }
        // A read stopped by its deadline offers the same request without
        // one, unless the request runs a query that ranks its rows or may.
        if failure.is(polylogue_model::Code::DeadlineExceeded)
            && request.deadline != Deadline::None
            && policy.late == DeadlineAnswer::Refuse
            && may_lift_deadline(&limit, query.borrow().is_some())
        {
            let mut lifted = request.clone();
            lifted.deadline = Deadline::None;
            answer = answer.with_next("complete without a deadline", lifted);
        }
    }
    let mut answer = match scope.as_ref().map(polylogue_store::ReadScopeToken::check) {
        Some(Err(error)) => Failure::store(&error).answer(),
        _ => answer,
    };
    let degraded = matches!(answer.outcome, Outcome::Degraded { .. });
    answer.envelope.mark_lower_bounds(degraded);
    if timing.get().is_some() {
        limit.scope(|| ReadLimit::set_stage("encoding reply"));
    }
    answer
}

/// The envelope options a request's policy does not take: a page cursor
/// belongs to an operation that pages, a token budget to one that prepares
/// context.
pub(crate) fn refused_options(
    row: &Command,
    policy: &Policy,
    request: &RunnableRequest,
) -> Result<(), Failure> {
    let refused = [
        (request.cursor.is_some() && !policy.pages, "cursor"),
        (
            !request.budget_tokens.is_default() && !policy.budgeted,
            "budget_tokens",
        ),
    ];
    match refused.into_iter().find(|(used, _)| *used) {
        Some((_, option)) => Err(Failure::bad_request(format!(
            "{} does not take {option}",
            row.name
        ))),
        None => Ok(()),
    }
}

/// The events of one request, checked against its own limit and scope.
struct ScopedEvents<'e> {
    inner: &'e dyn Events,
    limit: ReadLimit,
    scope: Option<polylogue_store::ReadScopeToken>,
    stopped: RefCell<Option<Failure>>,
}

impl Events for ScopedEvents<'_> {
    fn write(&self, frames: &[u8]) -> std::io::Result<()> {
        let checked = self
            .limit
            .check()
            .and_then(|()| self.scope.as_ref().map_or(Ok(()), |scope| scope.check()));
        if let Err(error) = checked {
            self.stopped.replace(Some(Failure::store(&error)));
            return Err(std::io::Error::other(error));
        }
        self.inner.write(frames)
    }
    fn flush(&self, _: Option<std::time::Instant>) -> std::io::Result<()> {
        self.inner.flush(self.limit.deadline())
    }
}

/// The one read limit of a request: the caller's deadline, else its
/// latency class's, else the 30 s default, while it reads; within the
/// transport's bound; for the optional advisory, within its 20 ms cap.
pub(crate) fn limit(
    deadline: Deadline,
    policy: &Policy,
    class: command_surface::LatencyClass,
    caller: &Caller,
) -> ReadLimit {
    #[cfg(test)]
    if let Some(limit) = &caller.read_limit {
        return limit.clone();
    }
    let cancellation = caller.stop.child();
    if policy.bound == ReadTimeLimit::None {
        return ReadLimit::without_deadline(cancellation);
    }
    let duration = policy.read_duration(deadline, class);
    let now = std::time::Instant::now();
    let cap = (policy.late == DeadlineAnswer::AnswerEmpty).then(|| now + crate::advisory::BUDGET);
    let limit = match [
        duration.and_then(|duration| now.checked_add(duration)),
        caller.outer_deadline,
        cap,
    ]
    .into_iter()
    .flatten()
    .min()
    {
        Some(at) => ReadLimit::at(at, cancellation),
        None => ReadLimit::without_deadline(cancellation),
    };
    // Under the default deadline a ready page leaves inside its class: what
    // the reply can go without ends at the class's budget less the reply's
    // share of it. A deadline the caller chose bounds that work instead.
    match crate::commands::first_page_budget(class) {
        Some(budget) if deadline == Deadline::Default => {
            limit.with_optional_until(now + budget - super::service::answer_reserve(budget))
        }
        _ => limit,
    }
}

/// Whether a request stopped by its deadline may be offered again without
/// one. A query that ranks its rows can, without a deadline, score or read
/// its whole selection, so the offer stands only when every program the
/// request ran keeps its rows unranked. A request that `runs_query` and
/// stopped before lowering it (waiting for a reader, say) cannot tell what
/// its retry would run, and gets no offer; one that runs no query does.
pub(crate) fn may_lift_deadline(limit: &ReadLimit, runs_query: bool) -> bool {
    limit.unranked().unwrap_or(!runs_query)
}

/// Runs `work` under the request's read limit. A read phase that has
/// already run out is refused before the work starts and, unless the
/// request answers empty when late, after it ends; a write without a read
/// phase runs outside the limit.
pub(crate) fn within_limit<T>(
    limit: &ReadLimit,
    read_phase: bool,
    fails_open: bool,
    stage: &str,
    query: &dyn Fn() -> Option<String>,
    work: impl FnOnce() -> Answer<T>,
) -> Answer<T> {
    if !read_phase {
        return work();
    }
    if fails_open {
        return limit.scope(work);
    }
    limit.scope(|| {
        if let Err(error) = limit.check() {
            return super::execution::stopped_read(&error, stage, query().as_deref(), limit);
        }
        let response = work();
        // A writer hand-over ends required reads; an answer prepared after
        // it keeps its result.
        if !matches!(response.outcome, Outcome::ErrorAfter { .. })
            && ReadLimit::current().is_some()
            && let Err(error) = limit.check()
        {
            return super::execution::stopped_read(&error, stage, query().as_deref(), limit);
        }
        response
    })
}

/// Answers one request on the calling thread for an in-process caller that
/// has only JSON: tests and the demo. Events are returned beside the answer.
pub(crate) fn answer_collected(
    daemon: &Daemon,
    request: &RunnableRequest,
    caller: &Caller,
) -> (Vec<u8>, Answer<Value>) {
    let mut output = CollectedReply::default();
    answer(daemon, request, caller, &mut output);
    (
        output.events,
        output
            .answer
            .unwrap_or_else(|| Failure::internal("the request ended without an answer").answer()),
    )
}

#[cfg(test)]
mod tests;
