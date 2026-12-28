//! The hook command a harness calls on its events (`polylogue internal hook
//! <Event> [--harness NAME]`, the event's JSON on stdin), for Claude Code
//! (the default), Codex, Gemini CLI and Hermes.
//!
//! Each harness process writes one line per event to its hook spool segments,
//! before the hook asks the daemon for anything. The record names the harness,
//! session and process identity (pid, start time and boot), which the live-state
//! update uses as its session's root process. Some events also ask for context:
//!
//! - the session's start (`SessionStart`; Hermes: `pre_llm_call` on its
//!   first turn): the session-start brief. `POLYLOGUE_HOOK_CONTEXT=off`
//!   keeps capture and permission handling, without delivering context.
//!   After compaction the brief carries every prompt the operator
//!   typed in the session.
//! - a prompt (`UserPromptSubmit`; Hermes: `pre_llm_call`): a session ID
//!   or supported web link pasted into it brings that session's brief.
//!
//! Claude Code, Codex and Gemini CLI take context as `hookSpecificOutput.additionalContext`,
//! Hermes as `{"context": ...}`. Other events are only recorded. Hooks fail
//! open: a timeout emits an unreferenced failure notice and the harness
//! carries on. The original preparation is acknowledged only once it is confirmed.

pub(crate) mod open_calls;
mod spool;

use crate::brief::StartSource;
use crate::protocol::ProductCode as _;
use base64::Engine as _;
use polylogue_model::DeliveryOutcome;
use polylogue_model::JsonExt as _;
use polylogue_model::SessionId;
use polylogue_model::live::channel::{HookEvent, HookRole};
use polylogue_sources::origin::by_name;
use polylogue_sources::session_references;
use polylogue_store::paths::HomePaths;
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

/// How long a hook that brings context waits for the daemon. A brief's
/// reads are bounded by what it reports and its sections stop before this
/// deadline, so the hook gets the sections ready in time rather than
/// nothing; session start never waits longer than this.
const CONTEXT_BUDGET: Duration = Duration::from_millis(1_500);
/// How long an event's line waits for what the hook reads of the repository.
const OBSERVATION_BUDGET: Duration = Duration::from_millis(750);
const TIMEOUT_NOTICE: &str =
    "Polylogue context timed out; continue with the current task and local instructions.";
/// How long the hook waits to hand a delivery's outcome to the daemon,
/// which queues it and answers at once.
const DELIVERED_BUDGET: Duration = Duration::from_millis(20);
/// After this long a claim the daemon has not recorded never reached it.
const CLAIM_LOST: Duration = Duration::from_secs(600);

/// A harness that calls the hook command.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    command_surface::JsonSchema,
)]
#[serde(rename_all = "kebab-case")]
pub enum Harness {
    ClaudeCode,
    Codex,
    GeminiCli,
    Hermes,
}

impl Harness {
    /// In the order of the harness declarations
    /// ([`polylogue_model::live::channel::HARNESSES`]).
    pub const ALL: [Self; 4] = [Self::ClaudeCode, Self::Codex, Self::GeminiCli, Self::Hermes];

    /// What the harness declares: its name, programs and hook events.
    pub fn declaration(self) -> &'static polylogue_model::live::channel::Harness {
        &polylogue_model::live::channel::HARNESSES[self as usize]
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|harness| harness.origin() == name)
    }

    /// The origin whose sessions its hook events belong to.
    pub fn origin(self) -> &'static str {
        self.declaration().name
    }
}

/// What a hook reads of the deployment. It leaves out what only the daemon
/// needs (the listener, its token, the archive's mode, notices, prices, the
/// logical day), so neither a file a hook does not use nor the time it takes
/// to read one can keep an event from being recorded.
pub struct Setup {
    pub paths: crate::config::Paths,
    pub archive: PathBuf,
    pub roots: polylogue_engine::Roots,
    pub host: String,
    pub clock: polylogue_model::WallClock,
    pub inputs: Inputs,
}

impl Setup {
    /// The directory of the hook spool.
    fn spool(&self) -> PathBuf {
        self.roots.spool_dir(polylogue_sources::hook_spool::ORIGIN)
    }

    /// The socket of the archive's daemon.
    fn socket(&self) -> PathBuf {
        self.paths.socket(&self.archive)
    }
}

/// Terminal adapter facts resolved from the binary's captured environment.
#[derive(Debug, Clone)]
pub struct Inputs {
    pub capture_only: bool,
    pub kitty_pid: Option<u32>,
    pub kitty_window: Option<String>,
}

/// Appends one event line to the spool of the harness process that
/// called the hook (this process's parent), naming the session the event
/// belongs to when the payload names one.
fn append_to_spool(
    dir: &Path,
    harness: Harness,
    event: &str,
    payload: &Value,
    observed: &Value,
    setup: &Setup,
) -> std::io::Result<String> {
    append_record(
        dir,
        harness,
        event,
        RecordedPayload::Json(payload),
        observed,
        event_session(EventUse::Capture, harness, payload, setup),
        setup,
    )
}

enum RecordedPayload<'a> {
    Json(&'a Value),
    Unreadable { bytes: &'a [u8], reason: &'a str },
}

fn append_record(
    dir: &Path,
    harness: Harness,
    event: &str,
    payload: RecordedPayload<'_>,
    observed: &Value,
    session: Option<SessionId>,
    setup: &Setup,
) -> std::io::Result<String> {
    let caller = crate::client::this_process();
    let process = caller
        .harness_pid
        .filter(|_| {
            caller
                .harness
                .as_ref()
                .is_some_and(|caller_harness| caller_harness.as_str() == harness.origin())
        })
        .unwrap_or_else(std::os::unix::process::parent_id);
    let at = setup.clock.now();
    let ns = at.as_nanosecond();
    let event_id = request_id(at)?;
    let proc_identity = crate::live_events::identity(process);
    let mut line = json!({
        "event_id": event_id,
        "at_ns": ns.to_string(),
        "event": event,
        "harness_pid": process,
        "harness_start": proc_identity.as_ref().map(|i| i.start),
        "provider": harness.origin(),
    });
    if let Some(identity) = &proc_identity {
        line[polylogue_model::live::usage::HARNESS_READING] =
            json!(crate::live_events::read_usage(identity));
    }
    match payload {
        RecordedPayload::Json(payload) => {
            let mut payload = payload.clone();
            // Hermes sends the whole conversation with every turn; its transcript
            // is read from its own database.
            if harness == Harness::Hermes
                && let Some(extra) = payload.get_mut("extra").and_then(Value::as_object_mut)
            {
                extra.remove("conversation_history");
            }
            line["payload"] = payload;
        }
        RecordedPayload::Unreadable { bytes, reason } => {
            line["unreadable_payload"] = json!({
                "bytes_base64": base64::engine::general_purpose::STANDARD.encode(bytes),
                "reason": reason,
            });
        }
    }
    if let Some(observed) = observed.as_object() {
        for (key, value) in observed {
            line[key] = value.clone();
        }
    }
    if let Some(session) = session {
        line["session_id"] = json!(session.native().to_string());
    }
    let mut line = serde_json::to_vec(&line)?;
    line.push(b'\n');
    let key = spool::ProcessKey::from_identity(process, proc_identity.as_ref());
    spool::append(dir, &key, &line)?;
    Ok(event_id)
}

/// Records each context output the harness took, separate from transcript attribution.
struct EmissionRecorder<'a> {
    dir: &'a Path,
    harness: Harness,
    event: &'a str,
    invocation: Option<&'a str>,
    session: Option<SessionId>,
    observed: &'a Value,
    setup: &'a Setup,
}
impl EmissionRecorder<'_> {
    fn emit(
        &self,
        deliveries: &[String],
        text: &str,
        output: impl FnOnce(Harness, &str, &str) -> bool,
    ) -> bool {
        if !output(self.harness, self.event, text) {
            return false;
        }
        if let (Some(invocation), Some(session)) = (self.invocation, self.session.as_ref()) {
            let emission = polylogue_model::HookContextEmission {
                invocation: invocation.into(),
                session: session.clone(),
                hook_event: self.event.into(),
                deliveries: deliveries
                    .iter()
                    .map(|id| polylogue_model::Reference::Delivery(id.clone()))
                    .collect(),
            };
            let record = serde_json::to_value(emission)
                .map_err(std::io::Error::other)
                .and_then(|payload| {
                    append_record(
                        self.dir,
                        self.harness,
                        polylogue_sources::hook_spool::CONTEXT_EMITTED,
                        RecordedPayload::Json(&payload),
                        self.observed,
                        Some(session.clone()),
                        self.setup,
                    )
                });
            if let Err(error) = record {
                spool_error(&format!("emitted context for {session}"), &error);
            }
        }
        true
    }
}

fn request_id(at: jiff::Timestamp) -> std::io::Result<String> {
    let ns = at.as_nanosecond();
    let seconds = u64::try_from(ns.div_euclid(1_000_000_000)).map_err(|error| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("hook clock precedes the UUID epoch: {error}"),
        )
    })?;
    let nanos = u32::try_from(ns.rem_euclid(1_000_000_000)).expect("subseconds fit u32");
    Ok(uuid::Uuid::new_v7(uuid::Timestamp::from_unix(uuid::NoContext, seconds, nanos)).to_string())
}

/// Why a hook has no usable answer from the daemon. Each cause prints
/// differently, so a hook that cannot reach the daemon says why.
#[derive(Debug)]
pub(crate) enum HookNoAnswer {
    /// Nothing listens on the socket; the failure says why (not running,
    /// opening, stopping, stopped for a storage failure).
    NotRunning(command_surface::Failure),
    ArchiveUnavailable(PathBuf),
    /// The daemon did not answer within the hook's budget.
    TimedOut(Duration),
    /// The answer arrived but is not what the operation answers.
    Undecodable(String),
    /// The daemon answered with a failure.
    Failed(command_surface::Failure),
    /// Any other failure of the exchange.
    Exchange(std::io::Error),
}

impl std::fmt::Display for HookNoAnswer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotRunning(failure) => write!(f, "{}", failure.message),
            Self::ArchiveUnavailable(path) => write!(
                f,
                "no archive at {}; check the archive path",
                path.display()
            ),
            Self::TimedOut(budget) => write!(
                f,
                "the daemon did not answer within {} ms",
                budget.as_millis()
            ),
            Self::Undecodable(error) => {
                write!(f, "the daemon's answer could not be decoded: {error}")
            }
            Self::Failed(failure) => match &failure.code {
                Some(code) => write!(f, "the daemon refused ({code}): {}", failure.message),
                None => write!(f, "the daemon refused: {}", failure.message),
            },
            Self::Exchange(error) => write!(f, "the exchange with the daemon failed: {error}"),
        }
    }
}

impl HookNoAnswer {
    fn of(error: std::io::Error, budget: Duration) -> Self {
        use std::io::ErrorKind;
        match error.kind() {
            ErrorKind::TimedOut => Self::TimedOut(budget),
            ErrorKind::InvalidData | ErrorKind::UnexpectedEof => {
                Self::Undecodable(error.to_string())
            }
            _ => Self::Exchange(error),
        }
    }

    fn timed_out(&self) -> bool {
        match self {
            Self::TimedOut(_) => true,
            Self::Failed(failure) => {
                failure.is(polylogue_model::Code::DeadlineExceeded)
                    || failure.kind == command_surface::FailureKind::Timeout
            }
            _ => false,
        }
    }
}

/// The hook keeps the actual cutoff and sends the matching allowance to the daemon.
#[derive(Clone, Copy)]
struct HookDeadline {
    until: Instant,
    allowance: Duration,
}

/// Now, once the socket protocol's identity is ready. Every request a hook
/// sends carries it, and computing it (when no cache file holds it, as on
/// the first run after an upgrade) takes longer than a hook's shortest
/// budget, so a budget starts only after it.
fn ready_now() -> Instant {
    let _ = crate::protocol::wire::identity();
    Instant::now()
}

impl HookDeadline {
    fn before(until: Instant) -> Self {
        Self::before_at(until, ready_now())
    }

    /// The budget left at `now` before `until`.
    fn before_at(until: Instant, now: Instant) -> Self {
        Self {
            until,
            allowance: until.saturating_duration_since(now),
        }
    }

    fn capped(until: Instant, cap: Duration) -> Self {
        let now = ready_now();
        let until = until.min(now + cap);
        Self {
            until,
            allowance: until.saturating_duration_since(now),
        }
    }

    fn after(allowance: Duration) -> Self {
        Self {
            until: ready_now() + allowance,
            allowance,
        }
    }

    fn request(
        self,
        operation: &str,
        arguments: Value,
        request_id: String,
    ) -> command_surface::RunnableRequest {
        let mut request = command_surface::RunnableRequest::new(operation, arguments, request_id);
        request.deadline = command_surface::Deadline::Milliseconds(
            u64::try_from(self.allowance.as_millis()).unwrap_or(u64::MAX),
        );
        request
    }
}

/// One exchange with the daemon on `socket`, its budget covering all of it.
/// An answer that carries a failure is that failure.
fn exchange(
    socket: &Path,
    request: &command_surface::RunnableRequest,
    deadline: HookDeadline,
) -> Result<Value, HookNoAnswer> {
    let answer = crate::client::call_before(socket, request, deadline.until)
        .map_err(|error| HookNoAnswer::of(error, deadline.allowance))?;
    crate::protocol::into_value(answer).map_err(|failure| {
        if failure.is(polylogue_model::Code::NotRunning) {
            HookNoAnswer::NotRunning(failure)
        } else {
            HookNoAnswer::Failed(failure)
        }
    })
}

/// Sends one request with a time budget for the whole exchange.
fn ask_daemon(
    setup: &Setup,
    operation: &str,
    arguments: Value,
    request_id: String,
    deadline: HookDeadline,
) -> Result<Value, HookNoAnswer> {
    let request = deadline.request(operation, arguments, request_id);
    exchange(&setup.socket(), &request, deadline)
}

fn report(what: &str, cause: &impl std::fmt::Display) {
    eprintln!(
        "{}",
        polylogue_render::terminal::escape(&format!("polylogue hook: {what}: {cause}"))
    );
}

/// A Hermes caller's session as Polylogue names it: Hermes's own session ID
/// is qualified by the profile of its `state.db` (under `HERMES_HOME`, else
/// `HOME/.hermes`); a session no profile names is left unknown.
pub(crate) fn hermes_session(
    caller: &mut command_surface::CallerEvidence,
    variable: impl Fn(&str) -> Option<std::ffi::OsString>,
) {
    let Some(native) = caller
        .session
        .as_ref()
        .filter(|session| session.harness.as_str() == polylogue_sources::hermes::ORIGIN)
        .map(|session| session.native.clone())
    else {
        return;
    };
    let state = variable("HERMES_HOME")
        .map(|home| Path::new(&home).join("state.db"))
        .or_else(|| variable("HOME").map(|home| Path::new(&home).join(".hermes/state.db")));
    caller.session = state
        .and_then(|state| polylogue_sources::hermes::session_at(&state, &native))
        .and_then(|session| command_surface::AgentSession::parse(&session.to_string()));
}

/// The session a hook payload names, as Polylogue names it.
fn session_of(harness: Harness, payload: &Value, setup: &Setup) -> Option<SessionId> {
    let id = payload["session_id"].as_str().filter(|id| !id.is_empty())?;
    match harness {
        Harness::Hermes => {
            let origin = by_name(harness.origin())?;
            let location = origin
                .locations
                .iter()
                .find(|location| **location == "state.db")?;
            let state_db = setup.roots.root(origin.root).join(location);
            polylogue_sources::hermes::session_at(&state_db, id)
        }
        _ => SessionId::parse(&format!("{}:{id}", harness.origin())).ok(),
    }
}

/// The session a hook event belongs to for `purpose`
/// ([`event_session::session_for`] decides it for every use).
fn event_session(
    purpose: EventUse,
    harness: Harness,
    payload: &Value,
    setup: &Setup,
) -> Option<SessionId> {
    let root = session_of(harness, payload, setup)?;
    event_session::session_for(purpose, harness, root, payload["agent_id"].as_str())
}

/// Who composed a prompt no person typed. A harness hands its hooks such
/// messages as prompts too, and says nowhere but in the text whose they are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ComposedBy {
    /// A notice of the harness: a background task ended.
    Harness,
    /// Another agent's message.
    Agent,
}

/// Who composed `prompt`, by how it opens; `None` for a person's.
fn composed_by(prompt: &str) -> Option<ComposedBy> {
    const OPENINGS: [(&str, ComposedBy); 5] = [
        ("<task-notification>", ComposedBy::Harness),
        ("<cross-session-message", ComposedBy::Agent),
        ("<agent-message", ComposedBy::Agent),
        ("<teammate-message", ComposedBy::Agent),
        ("Another Claude session sent a message", ComposedBy::Agent),
    ];
    let prompt = prompt.trim_start();
    if let Some(author) = handed_over::author(prompt) {
        return (author != "operator").then_some(ComposedBy::Agent);
    }
    OPENINGS
        .iter()
        .find(|(opening, _)| prompt.starts_with(opening))
        .map(|(_, by)| *by)
}

/// Session references and prefixes pasted into a prompt, in given order.
fn pasted_sessions(prompt: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut push = |reference| {
        if !out.contains(&reference) {
            out.push(reference);
        }
    };
    for word in session_references::words(prompt) {
        if let Some(id) = session_references::named(word) {
            push(format!("session:{id}"));
        } else if polylogue_query::defaults::id_shaped(word) {
            push(word.to_owned());
        }
    }
    out
}

/// A session-start result uses the same stored input as the hook event.
fn record_start_context(
    setup: &Setup,
    harness: Harness,
    session: Option<SessionId>,
    payload: Value,
) {
    let spool = setup.spool();
    if let Err(error) = append_record(
        &spool,
        harness,
        "SessionContext",
        RecordedPayload::Json(&payload),
        &json!({}),
        session.clone(),
        setup,
    ) {
        spool_error(
            &format!(
                "session context for {}",
                session.map_or("unknown session".into(), |session| session.to_string())
            ),
            &error,
        );
    }
}

/// Read the stored start outcomes through the same event query callers use.
pub(crate) fn missing_context(
    reader: &polylogue_store::Reader<'_>,
) -> Result<crate::protocol::status::MissingContext, crate::daemon::Failure> {
    use std::ops::ControlFlow::{Break, Continue};

    let mut missing = crate::protocol::status::MissingContext::default();
    let mut last_given: Option<polylogue_model::Timestamp> = None;
    // Event ordering uses milliseconds. First find the latest successful
    // start's full timestamp, then count only failures after it.
    for counting in [false, true] {
        let mut invalid_time = false;
        reader.visit_events_by_kind("hook_session_context", |event| {
            let data = event.data;
            let Some(at) = data
                .str("at_ns")
                .and_then(|s| s.parse().ok())
                .and_then(polylogue_model::Timestamp::from_unix_ns)
            else {
                invalid_time = true;
                return Break(());
            };
            if last_given.is_some_and(|given| at.unix_ms() < given.unix_ms()) {
                return Break(());
            }
            if !counting && data["outcome"] == "given" {
                last_given = Some(last_given.map_or(at, |given| given.max(at)));
            }
            if counting
                && data["outcome"] == "not_given"
                && last_given.is_none_or(|given| at > given)
            {
                let cause = data.str("cause").unwrap_or("unknown");
                *missing.causes.entry(cause.into()).or_default() += 1;
                missing.since = Some(missing.since.map_or(at, |since| since.min(at)));
            }
            Continue(())
        })?;
        if invalid_time {
            return Err(crate::daemon::Failure::internal(
                "stored session context outcome has no time",
            ));
        }
    }
    Ok(missing)
}

fn spool_error(what: &str, error: &std::io::Error) {
    let message = format!("polylogue hook: could not record {what}: {error}");
    eprintln!("{}", polylogue_render::terminal::escape(&message));
    // The spool cannot record its own failed write. Send one native journal
    // entry without waiting for the journal to answer.
    if let Ok(socket) = std::os::unix::net::UnixDatagram::unbound()
        && socket.set_nonblocking(true).is_ok()
    {
        // Stderr already carries the diagnostic if the journal cannot receive it.
        socket
            .send_to(
                format!("PRIORITY=3\nSYSLOG_IDENTIFIER=polylogue-hook\nMESSAGE={message}\n")
                    .as_bytes(),
                "/run/systemd/journal/socket",
            )
            .ok();
    }
}

/// The brief a hook asks the daemon for.
#[derive(Debug, Clone, PartialEq)]
enum BriefAsk {
    /// The brief at session start, resume, clear or after compaction.
    SessionStart {
        cwd: PathBuf,
        session: Option<SessionId>,
        source: StartSource,
    },
    /// The sessions named in one prompt.
    Mentions {
        sessions: Vec<String>,
        for_session: Option<SessionId>,
    },
}

/// A delivery the hook hands the harness: its ID and, for context the
/// daemon prepared for this hook, the record its receipt carries, since
/// that context becomes a delivery only once it is written.
#[derive(Debug, Clone, PartialEq)]
struct HookDelivery {
    id: String,
    record: Option<polylogue_model::user::Delivery>,
}

/// Context the hook hands the harness, with the deliveries it carries.
#[derive(Debug, PartialEq)]
struct Context {
    deliveries: Vec<HookDelivery>,
    text: String,
    /// The text is the timeout notice alone, not prepared context.
    timed_out: bool,
}

impl Context {
    fn timed_out() -> Self {
        Self {
            deliveries: Vec::new(),
            text: TIMEOUT_NOTICE.into(),
            timed_out: true,
        }
    }

    fn prepared(reply: crate::brief::BriefReply) -> Self {
        Self {
            // An unreferenced missing-session notice still belongs in hook output.
            deliveries: reply
                .delivery
                .map(|id| HookDelivery {
                    id,
                    record: reply.record,
                })
                .into_iter()
                .collect(),
            text: reply.prepared.text,
            timed_out: false,
        }
    }

    /// This context followed by `other`.
    fn join(self, other: Self) -> Self {
        Self {
            deliveries: [self.deliveries, other.deliveries].concat(),
            text: format!("{}\n\n{}", self.text, other.text),
            timed_out: false,
        }
    }
}

/// One context request to the daemon within `allowance`. A stopped daemon
/// with no archive at the configured path is reported as a wrong path.
fn ask_for_context(
    setup: &Setup,
    operation: &str,
    arguments: Value,
    request_id: String,
    budget_tokens: Option<u32>,
    deadline: HookDeadline,
) -> Result<Value, HookNoAnswer> {
    let mut request = deadline.request(operation, arguments, request_id);
    if let Some(tokens) = budget_tokens {
        request.budget_tokens = command_surface::TokenBudget::Tokens(tokens);
    }
    let archive = HomePaths::of(&setup.archive);
    let socket = setup.socket();
    exchange(&socket, &request, deadline).map_err(|cause| {
        if matches!(cause, HookNoAnswer::NotRunning(_)) && !archive.archive_json().is_file() {
            HookNoAnswer::ArchiveUnavailable(archive.home().to_path_buf())
        } else {
            cause
        }
    })
}

/// A file advisory for a prompt: one pointer line, or nothing. It waits at
/// most its own cap and never reports a timeout.
fn advisory(
    setup: &Setup,
    prompt: &str,
    cwd: &str,
    session: &SessionId,
    until: Instant,
) -> Option<Context> {
    let deadline = HookDeadline::capped(until, crate::advisory::BUDGET);
    if deadline.allowance.is_zero() {
        return None;
    }
    let request_id = match request_id(setup.clock.now()) {
        Ok(id) => id,
        Err(error) => {
            report("no context", &error);
            return None;
        }
    };
    let answer = ask_for_context(
        setup,
        "internal advisory",
        json!({"prompt": prompt, "cwd": cwd, "session": session}),
        request_id,
        None,
        deadline,
    )
    .and_then(|data| {
        serde_json::from_value::<crate::brief::BriefReply>(data)
            .map_err(|error| HookNoAnswer::Undecodable(error.to_string()))
    });
    match answer {
        Ok(answer) => (!answer.prepared.empty).then(|| Context::prepared(answer)),
        Err(cause) if cause.timed_out() => None,
        Err(cause) => {
            report("no context", &cause);
            None
        }
    }
}

/// Asks for a brief and returns it, recorded as delivered once the caller
/// hands it to the harness. A brief that cannot be had is none, and the
/// hook says why on its standard error; a timeout gives the timeout notice.
fn context(
    setup: &Setup,
    ask: BriefAsk,
    budget_tokens: Option<u32>,
    until: Instant,
) -> Option<Context> {
    let start = match &ask {
        BriefAsk::SessionStart {
            session,
            cwd,
            source,
        } => Some((session.clone(), cwd.clone(), *source)),
        _ => None,
    };
    let unavailable = |cause: &str, detail: String| {
        if let Some((session, cwd, source)) = &start {
            let harness = session
                .as_ref()
                .and_then(|s| Harness::parse(s.origin().as_str()));
            let Some(harness) = harness else {
                return;
            };
            record_start_context(
                setup,
                harness,
                session.clone(),
                json!({
                    "outcome": "not_given", "cause": cause, "detail": detail, "cwd": cwd, "source": source,
                }),
            );
        }
    };
    let request_id = match request_id(setup.clock.now()) {
        Ok(id) => id,
        Err(error) => {
            unavailable("request", error.to_string());
            report("no context", &error);
            return None;
        }
    };
    let arguments = match ask {
        BriefAsk::SessionStart {
            cwd,
            session,
            source,
        } => json!({"steps": [{"verb": "brief", "cwd": cwd, "for": session, "source": source}]}),
        BriefAsk::Mentions {
            sessions,
            for_session,
        } => json!({
            "steps": [{"verb": "brief", "mentions": sessions, "for": for_session}],
        }),
    };
    let deadline = HookDeadline::before(until);
    if deadline.allowance.is_zero() {
        unavailable("timeout", TIMEOUT_NOTICE.into());
        return Some(Context::timed_out());
    }
    let answer = ask_for_context(
        setup,
        "rows",
        arguments,
        request_id.clone(),
        budget_tokens,
        deadline,
    )
    .and_then(brief_of);
    let answer = match answer {
        Ok(answer) => answer,
        Err(cause) if cause.timed_out() => {
            // Nothing was written, so there is no delivery to record.
            unavailable("timeout", cause.to_string());
            return Some(Context::timed_out());
        }
        Err(cause) => {
            let reason = match &cause {
                HookNoAnswer::NotRunning(_) => "daemon_unreachable",
                HookNoAnswer::ArchiveUnavailable(_) => "archive_path",
                HookNoAnswer::Failed(_) => "refusal",
                HookNoAnswer::Undecodable(_) => "answer",
                _ => "exchange",
            };
            unavailable(reason, cause.to_string());
            report("no context", &cause);
            return None;
        }
    };
    if answer.prepared.empty {
        unavailable("empty", "the daemon returned no context".into());
        return None;
    }
    Some(Context::prepared(answer))
}

/// The brief a one-step `rows` line answered, or why there is none.
fn brief_of(data: Value) -> Result<crate::brief::BriefReply, HookNoAnswer> {
    use crate::protocol::line::{LineAnswer, StepAnswer, StepOutcome};
    let line = serde_json::from_value::<LineAnswer>(data)
        .map_err(|error| HookNoAnswer::Undecodable(error.to_string()))?;
    let LineAnswer::Steps(mut answer) = line else {
        return Err(HookNoAnswer::Undecodable(
            "the line answered rows, not its brief step".into(),
        ));
    };
    match answer.steps.pop().map(|step| step.outcome) {
        Some(StepOutcome::Done {
            reply: StepAnswer::Brief(prepared),
            ..
        }) => Ok(*prepared),
        Some(StepOutcome::Failed { error }) => Err(HookNoAnswer::Failed(error)),
        _ => Err(HookNoAnswer::Undecodable(
            "the line has no brief step answer".into(),
        )),
    }
}

/// Hands the daemon the receipt of a delivery the hook has written: with
/// its record for context prepared for this hook, which is recorded only
/// now.
fn delivered(setup: &Setup, receipt: &HookDelivery, deadline: HookDeadline) {
    let accepted = request_id(setup.clock.now())
        .map_err(HookNoAnswer::Exchange)
        .and_then(|request_id| {
            let mut arguments = json!({
                "delivery": receipt.id,
                "outcome": DeliveryOutcome::Delivered,
                "detail": "written to the harness hook output",
            });
            if let Some(record) = &receipt.record {
                arguments["record"] = serde_json::to_value(record)
                    .map_err(|error| HookNoAnswer::Exchange(std::io::Error::other(error)))?;
            }
            ask_daemon(
                setup,
                "internal delivery-event",
                arguments,
                request_id,
                deadline,
            )
        });
    if let Err(cause) = accepted {
        report(
            &format!(
                "could not hand delivery outcome {} to the daemon",
                receipt.id
            ),
            &cause,
        );
    }
}

/// The hook output carrying context for the model.
fn output_for(harness: Harness, event: &str, text: &str) -> Value {
    match harness {
        Harness::Hermes => json!({ "context": text }),
        Harness::ClaudeCode | Harness::Codex | Harness::GeminiCli => json!({
            "hookSpecificOutput": {
                "hookEventName": event,
                "additionalContext": text,
            }
        }),
    }
}

fn emit(harness: Harness, event: &str, text: &str) -> bool {
    write_context(&mut std::io::stdout().lock(), harness, event, text)
}

fn write_context(stdout: &mut impl Write, harness: Harness, event: &str, text: &str) -> bool {
    let text = polylogue_render::terminal::escape(text);
    let out = output_for(harness, event, &text);
    writeln!(stdout, "{}", polylogue_render::terminal::json(&out, false)).is_ok()
        && stdout.flush().is_ok()
}

/// The brief for a session starting in the payload's directory.
fn start(
    harness: Harness,
    payload: &Value,
    source: StartSource,
    setup: &Setup,
    until: Instant,
) -> Option<Context> {
    let Some(cwd) = payload["cwd"].as_str().map(PathBuf::from) else {
        record_start_context(
            setup,
            harness,
            event_session(EventUse::Context, harness, payload, setup),
            json!({
                "outcome":"not_given", "cause":"directory", "detail":"the hook payload names no working directory",
            }),
        );
        return None;
    };
    context(
        setup,
        BriefAsk::SessionStart {
            cwd,
            session: event_session(EventUse::Context, harness, payload, setup),
            source,
        },
        None,
        until,
    )
}

fn prompt_context(
    harness: Harness,
    payload: &Value,
    prompt: &str,
    setup: &Setup,
    until: Instant,
) -> Option<Context> {
    // The IDs in a composed message are its envelope's: the sender, the
    // task, a file of output. Nobody pasted them to have them briefed.
    let sessions = match composed_by(prompt) {
        Some(ComposedBy::Harness) => return None,
        Some(ComposedBy::Agent) => Vec::new(),
        None => pasted_sessions(prompt),
    };
    if !sessions.is_empty() {
        return context(
            setup,
            BriefAsk::Mentions {
                sessions,
                for_session: event_session(EventUse::Context, harness, payload, setup),
            },
            None,
            until,
        );
    }
    if crate::advisory::paths(prompt).is_empty() {
        return None;
    }
    let session = event_session(EventUse::Context, harness, payload, setup)?;
    let cwd = payload.str("cwd")?;
    advisory(setup, prompt, cwd, &session, until)
}

#[derive(Debug, PartialEq)]
struct HookContext {
    deliveries: Vec<HookDelivery>,
    text: String,
    session_start: bool,
}

/// Session-start and pasted-session context for an event, with its deliveries.
fn respond(
    harness: Harness,
    event: &str,
    payload: &Value,
    setup: &Setup,
    until: Instant,
) -> Option<HookContext> {
    let (reply, session_start) = match (harness, role(harness, event)?) {
        (_, HookRole::SessionStart) => {
            let source = payload["source"].as_str().unwrap_or("startup");
            // A fork carries its parent's context already.
            if source == "fork" {
                return None;
            }
            (
                start(harness, payload, StartSource::parse(source), setup, until),
                true,
            )
        }
        (Harness::ClaudeCode | Harness::Codex | Harness::GeminiCli, HookRole::Prompt) => (
            prompt_context(harness, payload, payload["prompt"].as_str()?, setup, until),
            false,
        ),
        // Hermes's first turn may carry both its start brief and pasted sessions.
        (Harness::Hermes, HookRole::Prompt) => {
            let extra = &payload["extra"];
            let prompt = extra["user_message"].as_str().unwrap_or("");
            let brief = (extra["is_first_turn"].as_bool() == Some(true))
                .then(|| start(harness, payload, StartSource::Startup, setup, until))
                .flatten();
            let pasted = if brief.as_ref().is_some_and(|brief| brief.timed_out) {
                None
            } else {
                prompt_context(harness, payload, prompt, setup, until)
            };
            let session_start = brief.as_ref().is_some_and(|brief| !brief.timed_out);
            let reply = match (brief, pasted) {
                (Some(brief), Some(pasted)) => Some(brief.join(pasted)),
                (one, other) => one.or(other),
            };
            (reply, session_start)
        }
        _ => return None,
    };
    reply.map(|context| HookContext {
        session_start: session_start && !context.timed_out,
        deliveries: context.deliveries,
        text: context.text,
    })
}

pub fn run(harness: Harness, event: &str, setup: &Setup) -> ExitCode {
    let until = deadline_of_a_process(crate::live_events::own_age().unwrap_or_default());
    let mut input = Vec::new();
    let payload = std::io::stdin()
        .read_to_end(&mut input)
        .map_err(|error| format!("could not read the hook payload: {error}"))
        .and_then(|_| {
            serde_json::from_slice(&input)
                .map_err(|error| format!("hook payload is not JSON: {error}"))
        });
    let reason = match payload {
        Ok(payload) => return run_event(harness, event, payload, setup, until, emit),
        Err(reason) => reason,
    };
    let spool = setup.spool();
    let record = append_record(
        &spool,
        harness,
        event,
        RecordedPayload::Unreadable {
            bytes: &input,
            reason: &reason,
        },
        &Value::Null,
        None,
        setup,
    );
    if let Err(error) = record {
        spool_error(
            &format!("unreadable {event} for {}", harness.origin()),
            &error,
        );
    } else {
        eprintln!(
            "{}",
            polylogue_render::terminal::escape(&format!("polylogue hook: {event}: {reason}"))
        );
    }
    ExitCode::SUCCESS
}

/// The deadline of a hook whose process has existed for `age`. The harness
/// counts from there, so a hook that came to run late records its event and
/// asks for nothing.
fn deadline_of_a_process(age: Duration) -> Instant {
    Instant::now() + CONTEXT_BUDGET.saturating_sub(age)
}

pub(crate) fn run_event(
    harness: Harness,
    event: &str,
    payload: Value,
    setup: &Setup,
    until: Instant,
    output: impl FnOnce(Harness, &str, &str) -> bool,
) -> ExitCode {
    let observing = until.min(Instant::now() + OBSERVATION_BUDGET);
    let mut observed = environment::snapshot(
        role(harness, event),
        &payload,
        &environment::Environment::observe(&setup.host, &setup.inputs),
        &setup.paths,
        observing,
    );
    let when = match role(harness, event) {
        Some(HookRole::ToolStart) => Some(head_log::When::Before),
        Some(HookRole::ToolEnd | HookRole::ToolFailure) => Some(head_log::When::After {
            now: setup.clock.now().as_second(),
        }),
        _ => None,
    };
    if let Some(logs) = when.and_then(|when| head_log::read(&payload, when, observing)) {
        observed[polylogue_model::live::head_log::HEAD_LOG] = json!(logs);
    }
    let spool = setup.spool();
    let invocation = match append_to_spool(&spool, harness, event, &payload, &observed, setup) {
        Ok(invocation) => invocation,
        Err(error) => {
            spool_error(
                &format!(
                    "{event} for {}:{}",
                    harness.origin(),
                    payload.str("session_id").unwrap_or("unknown")
                ),
                &error,
            );
            return ExitCode::SUCCESS;
        }
    };
    if role(harness, event) == Some(HookRole::Permission)
        && let Some(asking) = event_session(EventUse::StandingAnswer, harness, &payload, setup)
    {
        permission(setup, &asking, &payload, &invocation, until);
        return ExitCode::SUCCESS;
    }
    let addressee = event_session(EventUse::Context, harness, &payload, setup);
    let dir = crate::mailbox::dir(&setup.paths, &setup.archive);
    if harness == Harness::ClaudeCode
        && let Some(session) = &addressee
        && crate::mailbox::raised(&crate::mailbox::observing(&dir), session)
        && Instant::now() < until
    {
        // This hook cannot infer inclusion from its own output. Wait for
        // the daemon to publish any new independent transcript evidence.
        if let Err(error) = ask_daemon(
            setup,
            "internal mail-claim",
            json!({"session":session,"observe_only":true}),
            polylogue_store::user_writes::new_request_id(),
            HookDeadline::before(until),
        ) {
            report("could not observe mail delivery", &error);
        }
    }
    if setup.inputs.capture_only {
        return ExitCode::SUCCESS;
    }
    let recorder = EmissionRecorder {
        dir: &spool,
        harness,
        event,
        invocation: Some(&invocation),
        session: addressee.clone(),
        observed: &observed,
        setup,
    };
    let mail = addressee
        .as_ref()
        .filter(|_| accepts_mail(harness, event))
        .filter(|s| crate::mailbox::raised(&dir, s) || crate::mailbox::has_open_claim(&dir, s))
        .and_then(|s| {
            claim(
                setup,
                s,
                addressee_transcript(harness, &payload),
                &invocation,
                until,
            )
        });
    let responded = respond(harness, event, &payload, setup, until);
    let mut receipts: Vec<HookDelivery> = Vec::new();
    let mut texts: Vec<String> = Vec::new();
    if let Some(context) = &responded {
        receipts.extend(context.deliveries.iter().cloned());
        texts.push(context.text.clone());
    }
    if let Some(mail) = &mail {
        receipts.extend(mail.ids.iter().map(|id| HookDelivery {
            id: id.clone(),
            record: None,
        }));
        texts.push(mail.text.clone());
    }
    let ids: Vec<String> = receipts.iter().map(|receipt| receipt.id.clone()).collect();
    let emitted = !texts.is_empty() && recorder.emit(&ids, &texts.join("\n\n"), output);
    if emitted && let Some(mail) = mail {
        // Before anything else: from here on the text must not come again.
        finish(mail.claims);
    }
    if responded
        .as_ref()
        .is_some_and(|context| context.session_start)
    {
        record_start_context(
            setup,
            harness,
            addressee.clone(),
            json!({
                "outcome": if emitted { "given" } else { "not_given" },
                "cause": if emitted { Value::Null } else { json!("output") },
                "invocation": invocation, "cwd": payload["cwd"],
            }),
        );
    }
    if emitted {
        // One allowance for all of them: the harness is waiting.
        let deadline = HookDeadline::after(DELIVERED_BUDGET);
        for receipt in &receipts {
            delivered(setup, receipt, deadline);
        }
    }
    ExitCode::SUCCESS
}

/// The transcript a Claude Code hook event's context enters: the payload's
/// `transcript_path` for the main conversation; for a subagent (`agent_id`),
/// its own file beside it, `<session>/subagents/agent-<id>.jsonl`, or under
/// a workflow's directory there once it appears
/// (resolved by the observer). Other harnesses name none.
fn addressee_transcript(harness: Harness, payload: &Value) -> Option<PathBuf> {
    if harness != Harness::ClaudeCode {
        return None;
    }
    let main = PathBuf::from(
        payload["transcript_path"]
            .as_str()
            .filter(|p| !p.is_empty())?,
    );
    let Some(agent) = payload["agent_id"].as_str().filter(|id| !id.is_empty()) else {
        return Some(main);
    };
    Some(
        main.with_extension("")
            .join("subagents")
            .join(format!("agent-{agent}.jsonl")),
    )
}

/// Whether the harness process `process` has run Polylogue's hook: its
/// spool file in `spool`, which the hook appends to as it runs, holds a line.
pub(crate) fn ran_in(spool: &Path, process: &polylogue_model::live::ProcessIdentity) -> bool {
    let key = spool::ProcessKey::from_identity(process.pid, Some(process));
    std::fs::metadata(spool::path(spool, &key)).is_ok_and(|meta| meta.len() > 0)
}

/// The events at which a harness accepts context between steps: after a
/// tool result and at a prompt, never before a tool runs. Declared with
/// the harness's other channels (`polylogue_model::live::channel`).
fn accepts_mail(harness: Harness, event: &str) -> bool {
    harness
        .declaration()
        .hook_event(event)
        .is_some_and(HookEvent::takes_mail)
}

fn role(harness: Harness, event: &str) -> Option<HookRole> {
    Some(harness.declaration().hook_event(event)?.role)
}

/// What a hook took for its session and has still to hand over.
struct Mail {
    ids: Vec<String>,
    text: String,
    claims: Vec<crate::mailbox::OpenClaim>,
}

fn finish(claims: Vec<crate::mailbox::OpenClaim>) {
    for claim in claims {
        if let Err(error) = claim.finish() {
            report("could not finish a mail claim", &error);
        }
    }
}

/// Takes the session's pending messages and notices from the daemon, and
/// again those of an earlier hook that ended without handing them over: that
/// hook's claim is still open. A claim is finished once its text is written.
fn claim(
    setup: &Setup,
    session: &SessionId,
    transcript: Option<PathBuf>,
    invocation: &str,
    until: Instant,
) -> Option<Mail> {
    use crate::mailbox::OpenClaim;
    let deadline = HookDeadline::before(until);
    if deadline.allowance.is_zero() {
        return None;
    }
    let mailbox = crate::mailbox::dir(&setup.paths, &setup.archive);
    let earlier = OpenClaim::abandoned(&mailbox, session);
    let own = match OpenClaim::begin(&mailbox, session, invocation) {
        Ok(own) => own,
        // Without it a late answer would lose the messages. They stay
        // pending for the next hook.
        Err(error) => {
            report("no mail claimed", &error);
            return None;
        }
    };
    let unanswered: Vec<&str> = earlier.iter().map(OpenClaim::id).collect();
    let data = match ask_daemon(
        setup,
        "internal mail-claim",
        json!({ "session": session, "transcript": transcript, "unanswered": unanswered }),
        invocation.to_owned(),
        deadline,
    )
    .and_then(|data| {
        serde_json::from_value::<crate::protocol::acts::ClaimedDeliveries>(data)
            .map_err(|error| HookNoAnswer::Undecodable(error.to_string()))
    }) {
        Ok(data) => data,
        Err(cause) => {
            report("no mail claimed", &cause);
            return None;
        }
    };
    let now = setup.clock.now();
    let mut claims = vec![own];
    claims.extend(earlier.into_iter().filter(|claim| {
        data.settled.iter().any(|settled| settled == claim.id()) || lost(claim.id(), now)
    }));
    if data.deliveries.is_empty() {
        finish(claims);
        return None;
    }
    let (ids, texts): (Vec<_>, Vec<_>) = data
        .deliveries
        .into_iter()
        .map(|delivery| (delivery.id, delivery.text))
        .unzip();
    Some(Mail {
        ids,
        text: texts.join("\n\n"),
        claims,
    })
}

/// Whether the claim `id` is so old that it cannot reach the daemon any more.
/// The ID holds its time ([`request_id`]).
fn lost(id: &str, now: jiff::Timestamp) -> bool {
    let made = uuid::Uuid::parse_str(id)
        .ok()
        .and_then(|id| id.get_timestamp())
        .and_then(|at| i64::try_from(at.to_unix().0).ok());
    made.is_none_or(|made| {
        now.as_second().saturating_sub(made) > CLAIM_LOST.as_secs().cast_signed()
    })
}

/// Claude Code's synchronous permission hook: a decision given ahead for
/// the same tool and input is returned at once; with none, nothing is
/// printed and the harness shows its own prompt.
fn permission(
    setup: &Setup,
    session: &SessionId,
    payload: &Value,
    invocation: &str,
    until: Instant,
) {
    let deadline = HookDeadline::before(until);
    if deadline.allowance.is_zero() {
        return;
    }
    if payload.get("tool_input").is_none()
        || payload["tool_name"].as_str().is_none_or(str::is_empty)
    {
        return;
    }
    let data = match ask_daemon(
        setup,
        "internal permission",
        json!({
            "session": session,
            "tool": payload["tool_name"],
            "input": payload["tool_input"],
        }),
        invocation.to_owned(),
        deadline,
    ) {
        Ok(data) => data,
        Err(cause) => {
            report("no permission decision", &cause);
            return;
        }
    };
    if let Some(output) = permission_output(&data) {
        let mut stdout = std::io::stdout().lock();
        let written = writeln!(
            stdout,
            "{}",
            polylogue_render::terminal::json(&output, false)
        )
        .and_then(|()| stdout.flush());
        drop(stdout);
        if written.is_ok()
            && let Some(delivery) = data["delivery"].as_str()
        {
            let receipt = HookDelivery {
                id: delivery.to_owned(),
                record: None,
            };
            delivered(setup, &receipt, HookDeadline::after(DELIVERED_BUDGET));
        }
    }
}

/// The hook output for a daemon decision, or `None` without one.
fn permission_output(data: &Value) -> Option<Value> {
    let behavior = match data["decision"].as_str()? {
        "approve" => "allow",
        "deny" => "deny",
        _ => return None,
    };
    let mut decision = json!({ "behavior": behavior });
    if let Some(text) = data["text"].as_str() {
        decision["message"] = json!(polylogue_render::terminal::escape(text));
    }
    Some(json!({
        "hookSpecificOutput": {
            "hookEventName": "PermissionRequest",
            "decision": decision,
        }
    }))
}

pub(crate) mod environment;
pub(crate) mod event_session;
mod head_log;
use event_session::EventUse;
pub(crate) mod handed_over;
mod settings;
pub use settings::{
    HarnessVersion, Settings, hermes_config, hermes_config_path, probe_version, settings_path,
};

#[cfg(test)]
mod tests;
