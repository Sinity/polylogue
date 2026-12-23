//! Whether a session runs, how it can be reached, and who may wake it.
use super::record::now;
use crate::daemon::service::{Daemon, Failure};
use crate::live_acts::probe;
use polylogue_model::SessionId;
use polylogue_reading::operation::{Invocation, Wake};

/// What an act needs to know of a session: its live state, live facts and
/// directory, and whether it runs inside another session.
pub(crate) struct Reach {
    pub state: polylogue_model::live::LiveState,
    pub facts: polylogue_model::live::LiveFacts,
    pub cwd: Option<String>,
    /// A subagent: no channel addresses it on its own.
    pub subagent: bool,
    /// Its live state is settled ([`live_settled`]).
    pub settled: bool,
}

/// Whether a session runs, as every act that would resume it or start
/// another instance in its place asks: by its harness's own live record
/// when there is one (a live record is found only for a running process,
/// whatever the archive's lagging state says), by its open hosted
/// connection, and otherwise by its live state once settled.
#[derive(Debug)]
pub(crate) enum Running {
    /// The harness's own live record names it ([`crate::inbox::find`]).
    LiveRecord(crate::inbox::Inbox),
    /// Polylogue hosts it.
    Hosted,
    /// Its settled live state says it runs.
    Archive,
    /// Its settled live state says it stopped.
    Stopped,
    /// Its live state is not settled: it may be running.
    Unsettled,
    /// No live state, with the index caught up.
    Absent,
}

pub(crate) fn running(
    d: &Daemon,
    reader: &polylogue_store::Reader<'_>,
    session: &SessionId,
    state: Option<&polylogue_store::LiveSession>,
) -> Running {
    match running_apart_from_hosting(d, session, state, || {
        !crate::daemon::service::status::catching_up_in(reader)
    }) {
        Running::LiveRecord(inbox) => Running::LiveRecord(inbox),
        _ if d.acts.is_hosted(session) => Running::Hosted,
        other => other,
    }
}

/// [`running`] leaving out Polylogue's own hosting: what letting go of a
/// hosted session's connection asks, since that connection is what makes
/// it hosted.
pub(super) fn running_apart_from_hosting(
    d: &Daemon,
    session: &SessionId,
    state: Option<&polylogue_store::LiveSession>,
    index_current: impl FnOnce() -> bool,
) -> Running {
    if let Some(inbox) =
        crate::inbox::find(&d.acts.claude_sessions(), session, &d.acts.inbox_host())
    {
        return Running::LiveRecord(inbox);
    }
    match state {
        Some(state) if state.summary_pending => Running::Unsettled,
        _ if !index_current() => Running::Unsettled,
        Some(state) if state.view.state.running() => Running::Archive,
        Some(_) => Running::Stopped,
        None => Running::Absent,
    }
}

/// Whether a session's live state is settled: its summary does not wait to
/// be computed again and the index has caught up with the archive, so its
/// facts are computed from all its rows. While the index catches up, a
/// session with no recorded live events may be a hook session whose hook
/// events are not read yet rather than one of a harness without hooks.
/// Whether the index has caught up is read in `reader`'s snapshot
/// ([`crate::daemon::service::status::catching_up_in`]), not from the cached status snapshot.
pub(super) fn live_settled(
    reader: &polylogue_store::Reader<'_>,
    state: &polylogue_store::LiveSession,
) -> bool {
    !state.summary_pending && !crate::daemon::service::status::catching_up_in(reader)
}

impl Reach {
    pub(crate) fn probe(
        &self,
        acts: &crate::live_acts::LiveActs,
        session: &SessionId,
    ) -> polylogue_model::live::channel::Probe {
        probe(
            acts,
            session,
            &self.facts,
            self.subagent,
            self.settled,
            self.state.running() || !self.settled,
        )
    }
}

/// Whether a session runs inside another: the archive says it is a
/// subagent, or, before its transcript is captured, it is named the way
/// Claude Code names its subagents (`agent-<id>`).
pub(super) fn is_subagent(
    reader: &polylogue_store::Reader<'_>,
    session: &SessionId,
) -> Result<bool, Failure> {
    if session.origin().as_str() == crate::hook::Harness::ClaudeCode.origin()
        && session.native().as_str().starts_with("agent-")
    {
        return Ok(true);
    }
    Ok(reader
        .session(session)?
        .is_some_and(|row| row.kind == polylogue_model::SessionKind::Subagent))
}

/// A session's state for an act: from the archive, or, for a session
/// Polylogue just started and still hosts, no live events yet and state
/// `unknown`. A subagent not captured yet is `unknown` too, so the act is
/// refused for being a subagent rather than for being missing.
pub(crate) fn session_state(
    d: &Daemon,
    session: &SessionId,
    now: i64,
) -> Result<Option<Reach>, Failure> {
    let reader = d.reads.reader()?;
    let subagent = is_subagent(&reader, session)?;
    let unknown = || Reach {
        state: polylogue_model::live::LiveState::Unknown,
        facts: polylogue_model::live::LiveFacts::default(),
        cwd: None,
        subagent,
        settled: false,
    };
    match reader.live_state(&session.to_string(), now)? {
        Some(s) => Ok(Some(Reach {
            state: s.view.state,
            settled: live_settled(&reader, &s),
            facts: s.facts,
            cwd: s.cwd,
            subagent,
        })),
        None if subagent || d.acts.is_hosted(session) => Ok(Some(unknown())),
        None => Ok(None),
    }
}

/// `resume` of a running session is refused `session_running`, offering the
/// lines that reach the running session instead; one whose live state is
/// not settled may be running, and is refused `session_unsettled`
/// (`polylogue_model::live::channel::resumable`).
pub(crate) fn refuse_running_resume(d: &Daemon, session: &SessionId) -> Result<(), Failure> {
    let reader = d.reads.reader()?;
    let state = reader.live_state(&session.to_string(), now(d))?;
    let how = match running(d, &reader, session, state.as_ref()) {
        Running::Stopped | Running::Absent => return Ok(()),
        Running::Unsettled => {
            return Err(Failure::refused(
                "session_unsettled: its live state is not settled yet and it may be running; resume it once it is",
            ));
        }
        Running::LiveRecord(_) => "running by its harness's own record",
        Running::Hosted => "hosted here",
        Running::Archive => state.as_ref().map_or("running", |s| s.view.state.as_str()),
    };
    Err(Failure::refused(format!(
        "session_running: the session is {how}; read it with `polylogue {session} read --follow` or send to it with `polylogue {session} send 'TEXT'`"
    )))
}

/// Whether the caller may wake or start a session: deliver to an idle one
/// through its inbox, resume an ended one, start a hosted one (a start, a
/// role's new instance, a continuation in another harness). The transport
/// established who may from the calling process ([`crate::wake`]); the
/// refusal names why this caller may not.
pub(crate) fn may_wake(invocation: &Invocation) -> Result<(), String> {
    match invocation.wake() {
        Wake::Operator | Wake::Agent(_) => Ok(()),
        Wake::Refused(why) => Err(format!(
            "waking or starting a session is for the operator's command line and agent sessions on this machine: {why}"
        )),
    }
}

/// [`may_wake`] as a refusal of the whole act.
pub(super) fn refuse_wake(invocation: &Invocation) -> Result<(), Failure> {
    may_wake(invocation).map_err(|why| Failure::refused(format!("unsupported: {why}")))
}
