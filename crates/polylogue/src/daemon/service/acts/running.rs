//! Whether a session runs, how it can be reached, and who may wake it.
use super::record::now;
use crate::daemon::service::{Daemon, Failure};
use crate::hook::open_calls::HookPresence;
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
    /// The summary is complete and the index has caught up in this snapshot.
    pub settled: bool,
    pub found: Found,
}

/// Whether a session runs, with the harness's own live record when that says
/// so.
#[derive(Debug)]
pub(crate) struct Found {
    pub running: Running,
    pub inbox: Option<crate::inbox::Inbox>,
    pub hook: bool,
    pub codex_idle: Option<bool>,
}

/// Decide catch-up lazily once per reader snapshot, including when a role
/// or mailbox pass considers several sessions. A new admission or transport
/// check opens its own reader and must observe any intervening changes.
pub(super) fn index_current(reader: &polylogue_store::Reader<'_>) -> impl Fn() -> bool {
    let current = std::cell::OnceCell::new();
    move || *current.get_or_init(|| !crate::daemon::service::status::catching_up_in(reader))
}

pub(super) fn running(
    d: &Daemon,
    session: &SessionId,
    state: Option<&polylogue_store::LiveSession>,
    index_current: impl FnOnce() -> bool,
) -> Found {
    resolve(d, session, state, index_current, d.acts.is_hosted(session))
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
    resolve(d, session, state, index_current, false)
}

fn resolve(
    d: &Daemon,
    session: &SessionId,
    state: Option<&polylogue_store::LiveSession>,
    index_current: impl FnOnce() -> bool,
    hosted: bool,
) -> Found {
    let inbox = crate::inbox::find(&d.acts.claude_sessions(), session, &d.acts.inbox_host());
    let codex = session.origin().as_str() == crate::hook::Harness::Codex.origin();
    let presence = if !hosted
        && inbox.is_none()
        && crate::hook::Harness::parse(session.origin().as_str()).is_some()
    {
        d.callers.current_hook(session)
    } else {
        HookPresence::Absent
    };
    let hook = matches!(presence, HookPresence::Main | HookPresence::IdleCodex);
    let probe_server = !hosted && codex && d.acts.codex().try_exists().unwrap_or(true);
    let thread = if probe_server {
        d.acts
            .codex_for_act()
            .and_then(|socket| crate::live_events::CodexConnection::open(&socket))
            .and_then(|mut connection| connection.loaded_thread(session.native().as_str()))
    } else {
        Ok(None)
    };
    let running = match state {
        _ if inbox.is_some() || matches!(thread, Ok(Some(_))) => Running::LiveRecord,
        _ if hosted => Running::Hosted,
        _ if hook => Running::Hook,
        _ if thread.is_err() || presence == HookPresence::Subagent => Running::Unsettled,
        Some(state) if state.summary_pending => Running::Unsettled,
        _ if !index_current() => Running::Unsettled,
        Some(state) => Running::by_settled(state.view.state),
        None => Running::Absent,
    };
    Found {
        running,
        inbox,
        hook,
        codex_idle: match thread {
            Ok(None) if probe_server && presence == HookPresence::IdleCodex => Some(true),
            other => other.ok().flatten(),
        },
    }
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
    let current = index_current(&reader);
    let found = running(d, session, state.as_ref(), &current);
    Ok(match state {
        Some(s) => Reach {
            state: s.view.state,
            settled: !s.summary_pending && current(),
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
    let how = match running(d, session, state.as_ref(), index_current(&reader)).running {
        Running::Stopped | Running::Absent => return Ok(()),
        Running::Unsettled => {
            return Err(Failure::refused(
                "session_unsettled: its live state is not settled yet and it may be running; resume it once it is",
            ));
        }
        Running::Hook => "running by its current hook process",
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
