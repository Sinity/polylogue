//! Whose a hook event is. A harness calls its hooks for the session it runs
//! and, inside it, for its subagents: Claude Code and Codex name the
//! parent in `session_id` and add the subagent's `agent_id`. Every use of a
//! hook event's session asks [`session_for`], so each use and each harness
//! has exactly one rule, and a harness or use without one does not compile.
use super::Harness;
use polylogue_model::SessionId;

/// What a hook event's session is taken for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EventUse {
    /// The session the hook spool records the event under, which capture
    /// and live state read (a subagent's permission requests among them).
    Capture,
    /// The session whose model context the hook's output enters: the mail
    /// it claims, the record of the context it emitted, where that context
    /// is looked for in a transcript, and the briefs it gives.
    Context,
    /// The session whose answers given ahead (`answer --standing`) a
    /// permission request takes.
    StandingAnswer,
    /// The author of a call made from the event's tool call, and the
    /// identity an MCP call's derived request ID is qualified with.
    Authorship,
}

impl EventUse {
    #[cfg(test)]
    pub(crate) const ALL: [Self; 4] = [
        Self::Capture,
        Self::Context,
        Self::StandingAnswer,
        Self::Authorship,
    ];
}

/// The session a hook event of `harness` belongs to for `purpose`, from the
/// session the payload names (`root`, already in Polylogue's naming) and
/// the subagent's `agent_id`, if any.
///
/// - Capture records the event under the payload's session: live state and
///   ingest attribute a subagent's events to the process's session.
/// - Context and authorship follow the subagent: Claude Code names its
///   subagent sessions `agent-<agent_id>`, Codex names a subagent thread by
///   its own ID, which is the `agent_id`. Gemini CLI and Hermes have no
///   subagent rule: their main-thread events are the payload's session's,
///   and an event that names a subagent is no one's (`None`).
/// - A standing answer is the payload's session's: the harness reports a
///   subagent's permission request under its parent's session, so live
///   state shows the parent waiting and the operator answers the parent; a
///   subagent runs with its parent's permissions, and the answer applies to
///   the next request for the same tool and input from either.
pub(crate) fn session_for(
    purpose: EventUse,
    harness: Harness,
    root: SessionId,
    agent_id: Option<&str>,
) -> Option<SessionId> {
    let agent = agent_id.filter(|id| !id.is_empty());
    let subagent =
        |native: String| SessionId::parse(&format!("{}:{native}", harness.origin())).ok();
    match (purpose, harness, agent) {
        (EventUse::Capture | EventUse::StandingAnswer, _, _) => Some(root),
        (EventUse::Context | EventUse::Authorship, Harness::ClaudeCode, Some(agent)) => {
            subagent(format!("agent-{agent}"))
        }
        (EventUse::Context | EventUse::Authorship, Harness::Codex, Some(agent)) => {
            subagent(agent.to_owned())
        }
        // A subagent of a harness whose subagents have no rule here is no
        // one's: its event takes no mail and names no author, rather than
        // being taken for its parent.
        (
            EventUse::Context | EventUse::Authorship,
            Harness::GeminiCli | Harness::Hermes,
            Some(_),
        ) => None,
        (
            EventUse::Context | EventUse::Authorship,
            Harness::ClaudeCode | Harness::Codex | Harness::GeminiCli | Harness::Hermes,
            None,
        ) => Some(root),
    }
}

#[cfg(test)]
mod tests;
