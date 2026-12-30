//! One accepted invocation, extended with its evaluation context when needed.
use crate::Error;
#[cfg(test)]
use polylogue_model::user::UserWrite;
use polylogue_model::{
    Timestamp,
    authorship::{Authorship, Channel},
    context::{RunContext, SinexContext},
    user::UserRequest,
};
use query_language::time::{Clock, DaySetting};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Server run identity is entropy, independent of the captured invocation time.
pub fn new_run_id() -> polylogue_model::RunId {
    polylogue_model::RunId::parse(&uuid::Uuid::new_v4().hyphenated().to_string())
        .expect("a generated UUID is a valid run identity")
}

pub use polylogue_store::writer::ParentLifetime;

/// Whether the caller may wake or start a session on its own behalf, as the
/// transport that accepted the request established it from the calling
/// process; nothing the request says counts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Wake {
    /// The operator at a command line on this machine.
    Operator,
    /// An agent session on this machine: its harness process is an ancestor
    /// of the calling process, and the harness's own record of that process
    /// names the session.
    Agent(String),
    /// Nothing established it; why.
    Refused(String),
}

impl Default for Wake {
    fn default() -> Self {
        Self::Refused("no calling process was identified".into())
    }
}

/// Clock-free writes capture this once without requiring Sinex's logical day.
#[derive(Clone)]
pub struct Invocation {
    pub at: Timestamp,
    pub machine: String,
    pub authorship: Authorship,
    wake: Wake,
    allows_model_calls: bool,
    calling_session: Option<String>,
    process_session: Option<String>,
    working_directory: Option<std::path::PathBuf>,
    accepted_request: Option<Arc<command_surface::RunnableRequest>>,
    parent: Option<Arc<ParentLifetime>>,
}
impl std::fmt::Debug for Invocation {
    fn fmt(&self, format: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        format
            .debug_struct("Invocation")
            .field("at", &self.at)
            .field("machine", &self.machine)
            .field("authorship", &self.authorship)
            .finish()
    }
}
impl Invocation {
    pub fn new(at: Timestamp, machine: String, authorship: Authorship) -> Self {
        Self {
            at,
            machine,
            authorship,
            wake: Wake::default(),
            allows_model_calls: true,
            calling_session: None,
            process_session: None,
            working_directory: None,
            accepted_request: None,
            parent: None,
        }
    }
    /// Restrict read evaluation to already available evidence.
    pub fn with_model_calls(mut self, allows_model_calls: bool) -> Self {
        self.allows_model_calls = allows_model_calls;
        self
    }
    pub fn allows_model_calls(&self) -> bool {
        self.allows_model_calls
    }
    pub fn with_wake(mut self, wake: Wake) -> Self {
        self.wake = wake;
        self
    }
    pub fn wake(&self) -> &Wake {
        &self.wake
    }
    /// The session whose request is being evaluated, independent of its author.
    pub fn with_calling_session(mut self, session: Option<String>) -> Self {
        self.calling_session = session;
        self
    }
    pub fn calling_session(&self) -> Option<&str> {
        self.calling_session.as_deref()
    }
    /// The session whose harness process runs the call, when that is not
    /// the calling session: a subagent's parent.
    pub fn with_process_session(mut self, session: Option<String>) -> Self {
        self.process_session = session;
        self
    }
    pub fn process_session(&self) -> Option<&str> {
        self.process_session.as_deref()
    }
    pub fn with_working_directory(mut self, directory: Option<std::path::PathBuf>) -> Self {
        self.working_directory = directory;
        self
    }
    pub fn working_directory(&self) -> Option<&std::path::Path> {
        self.working_directory.as_deref()
    }
    pub fn with_accepted_request(
        mut self,
        request: Option<Arc<command_surface::RunnableRequest>>,
    ) -> Self {
        self.accepted_request = request;
        self
    }
    pub fn accepted_request(&self) -> Option<&command_surface::RunnableRequest> {
        self.accepted_request.as_deref()
    }
    /// The accepted request as a run's record keeps it.
    pub fn accepted_value(&self) -> serde_json::Result<Option<serde_json::Value>> {
        self.accepted_request()
            .map(serde_json::to_value)
            .transpose()
    }
    /// The record of a run this call begins, over the archive at `read_position`.
    pub fn begin_run(
        &self,
        id: polylogue_model::RunId,
        query_id: Option<query_language::identity::QueryId>,
        read_position: polylogue_model::ReadPosition,
        binding: polylogue_model::query_objects::RunBinding,
    ) -> polylogue_model::query_objects::QueryRun {
        polylogue_model::query_objects::QueryRun {
            id,
            query_id,
            at: self.at,
            read_position,
            machine: self.machine.clone(),
            authorship: self.authorship.clone(),
            binding,
        }
    }
    pub fn with_parent(mut self, parent: Option<Arc<ParentLifetime>>) -> Self {
        self.parent = parent;
        self
    }
    pub fn parent_lifetime(&self) -> Option<Arc<ParentLifetime>> {
        self.parent.clone()
    }
    /// Check only before accepting new work, never after a write is handed over or for owned cleanup.
    pub fn check_parent_lifetime(&self) -> polylogue_store::Result<()> {
        self.parent.as_ref().map_or(Ok(()), |parent| parent.check())
    }
    pub fn capture(
        metadata: &polylogue_model::user::RequestMetadata,
        authorship: &Authorship,
    ) -> Self {
        Self::new(
            metadata.now(),
            metadata.machine().into(),
            authorship.clone(),
        )
    }
    pub fn request<W>(&self, id: String, write: W) -> UserRequest<W> {
        UserRequest {
            id,
            machine: self.machine.clone(),
            authorship: self.authorship.clone(),
            at: self.at,
            write,
        }
    }
}

/// The evaluation context of one accepted invocation: its clock, authorship,
/// calling session and parent lifetime. The accepted request and
/// calling session stay out of `Debug` output and the run context.
#[derive(Clone)]
pub struct Context {
    invocation: Invocation,
    pub clock: Clock,
}
impl std::fmt::Debug for Context {
    fn fmt(&self, format: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        format
            .debug_struct("Context")
            .field("run_context", &self.run_context())
            .finish()
    }
}
impl Context {
    pub fn standalone(invocation: Invocation, day: DaySetting) -> Self {
        let clock = Clock::new(invocation.at.into(), day);
        Self { invocation, clock }
    }
    pub fn invocation(&self) -> &Invocation {
        &self.invocation
    }
    /// The deadline a continuation or a fresh start inherits from the caller.
    pub fn deadline(&self) -> command_surface::Deadline {
        self.invocation
            .accepted_request()
            .map_or(Default::default(), |request| request.deadline)
    }
    pub fn run_context(&self) -> RunContext {
        RunContext {
            ran_at: self.invocation.at,
            clock: self.clock.wire(),
            machine: self.invocation.machine.clone(),
            authorship: self.invocation.authorship.clone(),
            sinex: SinexContext::Standalone,
        }
    }
    /// Callers authenticate the cursor and compare these versions before replay.
    pub fn cursor_versions(&self) -> BTreeMap<String, String> {
        let value = serde_json::json!({"sinex":{"mode":"standalone"},"day":self.clock.day.wire()});
        [(
            "operation_context".into(),
            canonical_json::canonical_hash("polylogue-operation-context", &value)
                .expect("a JSON value has a canonical form")
                .to_hex()
                .to_string(),
        )]
        .into()
    }
    /// Only an authenticated evaluation clock may be replayed; capture time stays current.
    pub fn rerun_clock(&self, clock: Clock) -> Result<Self, Error> {
        if clock.day != self.clock.day {
            return Err(Error::StaleCursor {
                changed: "the logical day setting changed since this cursor was issued".into(),
            });
        }
        let mut replay = self.clone();
        replay.clock = clock;
        Ok(replay)
    }
    pub fn worker_authorship(program: &str) -> Authorship {
        Authorship {
            author: polylogue_model::Author::Script(program.into()),
            via: Channel::Daemon,
        }
    }
}

#[cfg(test)]
mod tests;
