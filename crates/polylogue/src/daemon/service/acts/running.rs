//! Whether a session runs, how it can be reached, and who may wake it.
use super::record::now;
use crate::daemon::service::{Daemon, Failure};
use crate::live_acts::probe;
use polylogue_model::SessionId;
use polylogue_model::live::channel::Running;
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
    pub found: Found,
}

/// Whether a session runs, with the harness's own live record when that says
/// so.
#[derive(Debug)]
pub(crate) struct Found {
    pub running: Running,
    pub inbox: Option<crate::inbox::Inbox>,
}

pub(crate) fn running(
    d: &Daemon,
    reader: &polylogue_store::Reader<'_>,
    session: &SessionId,
    state: Option<&polylogue_store::LiveSession>,
) -> Found {
    let mut found = running_apart_from_hosting(d, session, state, || {
        !crate::daemon::service::status::catching_up_in(reader)
    });
    if found.inbox.is_none() && d.acts.is_hosted(session) {
        found.running = Running::Hosted;
    }
    found
}

/// [`running`] leaving out Polylogue's own hosting: what letting go of a
/// hosted session's connection asks, since that connection is what makes
/// it hosted.
pub(super) fn running_apart_from_hosting(
    d: &Daemon,
    session: &SessionId,
    state: Option<&polylogue_store::LiveSession>,
    index_current: impl FnOnce() -> bool,
) -> Found {
    let inbox = crate::inbox::find(&d.acts.claude_sessions(), session, &d.acts.inbox_host());
    let running = match state {
        _ if inbox.is_some() => Running::LiveRecord,
        Some(state) if state.summary_pending => Running::Unsettled,
        _ if !index_current() => Running::Unsettled,
        Some(state) => Running::by_settled(state.view.state),
        None => Running::Absent,
    };
    Found { running, inbox }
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
        probe(acts, session, &self.facts, self.subagent, &self.found)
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
/// `unknown`. So is a session the archive does not hold: whether it may be
/// running all the same is in `found`.
pub(crate) fn session_state(d: &Daemon, session: &SessionId, now: i64) -> Result<Reach, Failure> {
    let reader = d.reads.reader()?;
    let subagent = is_subagent(&reader, session)?;
    let state = reader.live_state(&session.to_string(), now)?;
    let found = running(d, &reader, session, state.as_ref());
    Ok(match state {
        Some(s) => Reach {
            state: s.view.state,
            settled: live_settled(&reader, &s),
            facts: s.facts,
            cwd: s.cwd,
            subagent,
            found,
        },
        None => Reach {
            state: polylogue_model::live::LiveState::Unknown,
            facts: polylogue_model::live::LiveFacts::default(),
            cwd: None,
            subagent,
            settled: false,
            found,
        },
    })
}

/// `resume` of a running session is refused `session_running`, offering the
/// lines that reach the running session instead; one whose live state is
/// not settled may be running, and is refused `session_unsettled`.
pub(crate) fn refuse_running_resume(d: &Daemon, session: &SessionId) -> Result<(), Failure> {
    let reader = d.reads.reader()?;
    let state = reader.live_state(&session.to_string(), now(d))?;
    let how = match running(d, &reader, session, state.as_ref()).running {
        Running::Stopped | Running::Absent => return Ok(()),
        Running::Unsettled => {
            return Err(Failure::refused(
                "session_unsettled: its live state is not settled yet and it may be running; resume it once it is",
            ));
        }
        Running::LiveRecord => "running by its harness's own record",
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
