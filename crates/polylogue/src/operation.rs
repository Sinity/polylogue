//! Who is asking: one record, made once by the transport that accepted a
//! request.
use polylogue_model::authorship::{Authorship, Channel};
use polylogue_reading::operation::{Invocation, ParentLifetime};
use polylogue_store::cancellation::Cancellation;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// Who is asking, how, from where, and what bounds the request's life.
#[derive(Clone, Debug)]
pub struct Caller {
    /// Computed once from the peer's evidence and the channel; its `via`
    /// is the channel that carried the request.
    pub authorship: Authorship,
    /// Whether this reader may record display progress or request a new model call.
    pub(crate) allows_read_effects: bool,
    /// Whether it may wake or start a session ([`crate::wake`]).
    pub wake: polylogue_reading::operation::Wake,
    pub calling_session: Option<String>,
    /// The session whose harness process runs the call, when it is not the
    /// calling session: a subagent's parent, as the harness's hook record
    /// of the call names it.
    pub process_session: Option<String>,
    /// The caller's working directory, against which relative paths
    /// resolve; HTTP callers have none and name absolute paths.
    pub cwd: Option<PathBuf>,
    /// Ends the request: a child of its connection's cancellation, itself a
    /// child of the daemon's stop.
    pub stop: Cancellation,
    /// The transport's bound on the whole request, when the caller gave one.
    pub outer_deadline: Option<Instant>,
    /// A test's moment of acceptance in place of the daemon's clock.
    #[cfg(test)]
    pub accepted_at: Option<polylogue_model::Timestamp>,
    /// A test's read limit, observed by the test, in place of the one the
    /// request would compute.
    #[cfg(test)]
    pub read_limit: Option<polylogue_store::read::limit::ReadLimit>,
}

impl Caller {
    /// A caller whose author is computed from the peer's facts, how it came,
    /// and the open tool call of the peer's harness, if one matches; whether
    /// it may wake a session is checked against the harnesses' own records.
    pub fn from_peer(
        open_calls: &crate::hook::open_calls::OpenCalls,
        checks: &crate::wake::Checks<'_>,
        evidence: &command_surface::CallerEvidence,
        via: command_surface::Via,
        stop: Cancellation,
    ) -> Self {
        // `self` names the session the call is the author of: a subagent's
        // call that names its tool call (every MCP call) is the subagent's,
        // not the process's starting session.
        let called = open_calls.author(evidence, via);
        let authorship: Authorship = called.authorship.into();
        let wake = crate::wake::decide(evidence, called.hook.as_ref(), &authorship, checks);
        let calling_session = called.session.as_ref().map(ToString::to_string);
        let process_session = called
            .hook
            .as_ref()
            .map(|hook| hook.process_session.to_string())
            .filter(|process| Some(process) != calling_session.as_ref());
        Self {
            authorship,
            allows_read_effects: true,
            wake,
            calling_session,
            process_session,
            cwd: None,
            stop,
            outer_deadline: None,
            #[cfg(test)]
            accepted_at: None,
            #[cfg(test)]
            read_limit: None,
        }
    }

    /// A caller with no peer process: the web views, the daemon's own
    /// pages, tests.
    pub fn local(via: command_surface::Via, stop: Cancellation) -> Self {
        Self {
            authorship: command_surface::author_of(
                &command_surface::CallerEvidence::default(),
                via,
                None,
            )
            .into(),
            allows_read_effects: true,
            wake: polylogue_reading::operation::Wake::default(),
            calling_session: None,
            process_session: None,
            cwd: None,
            stop,
            outer_deadline: None,
            #[cfg(test)]
            accepted_at: None,
            #[cfg(test)]
            read_limit: None,
        }
    }

    pub fn channel(&self) -> Channel {
        self.authorship.via
    }

    /// The request as accepted: its clock, authorship, calling session and
    /// working directory, and the caller's bound and cancellation, which a
    /// write checks before the writer takes it.
    pub fn invocation(
        &self,
        daemon: &crate::daemon::service::Daemon,
        request: &command_surface::RunnableRequest,
    ) -> Invocation {
        #[cfg_attr(not(test), allow(unused_mut))]
        let mut invocation = daemon.invocation(&self.authorship);
        #[cfg(test)]
        if let Some(at) = self.accepted_at {
            invocation.at = at;
        }
        invocation
            .with_model_calls(self.allows_read_effects)
            .with_wake(self.wake.clone())
            .with_accepted_request(Some(Arc::new(request.clone())))
            .with_calling_session(self.calling_session.clone())
            .with_process_session(self.process_session.clone())
            .with_working_directory(self.cwd.clone())
            .with_parent(Some(ParentLifetime::capture(
                self.outer_deadline,
                self.stop.clone(),
            )))
    }
}

/// Whether a channel is the command line or a process like it: anything
/// but MCP, HTTP and a hook. Only there are terminal options taken.
pub fn command_line(channel: Channel) -> bool {
    !matches!(channel, Channel::Mcp | Channel::Web | Channel::Hook)
}
