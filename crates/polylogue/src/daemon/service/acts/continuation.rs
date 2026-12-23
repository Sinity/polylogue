//! Continuing a session's work in a new hosted session (`resume --in`).
use super::control::interrupt_turn;
use super::record::{accepted_act, confirmed_or_degraded, unconfirmed};
use super::running::refuse_wake;
use super::start::{NewSession, first_turn_of, start_session};
use crate::daemon::service::{Daemon, Failure, error};
use crate::hosting::SendFailure;
use crate::protocol::acts::ContinueReply;
use command_surface::Answer;
use polylogue_model::live::channel::Channel;
use polylogue_model::{DeliveryEvent, Reason, SessionId};
use polylogue_reading::operation::Invocation;

/// The new session `resume --in` starts: its harness, its directory, the
/// message it continues from, and whether the source is interrupted.
pub(crate) struct Continuation<'a> {
    pub request_id: &'a str,
    pub source: &'a SessionId,
    pub harness: &'a str,
    /// Where the new session runs, when not where the source ran.
    pub cwd: Option<&'a std::path::Path>,
    pub at: Option<&'a str>,
    pub stop_source: bool,
}

/// What a continuation's new session is briefed with: the source's
/// session brief and the line naming the message to continue from.
pub(crate) struct Briefing {
    /// Where the new session runs; none when the source recorded no
    /// directory that exists here.
    pub cwd: Option<std::path::PathBuf>,
    pub at: Option<polylogue_model::Reference>,
    pub text: String,
    pub refs: Vec<String>,
}

/// The briefing of a continuation, read and prepared; nothing starts.
pub(crate) fn briefing(
    d: &Daemon,
    invocation: &Invocation,
    c: &Continuation<'_>,
) -> Result<Briefing, Failure> {
    let reader = d.reads.reader()?;
    let Some(source) = reader.session(c.source)? else {
        return Err(Failure::not_found(format!("no session {}", c.source)));
    };
    let cwd = match c.cwd {
        Some(cwd) => Some(cwd.to_owned()),
        None => source
            .cwd
            .last()
            .cloned()
            .map(std::path::PathBuf::from)
            .filter(|c| c.is_dir()),
    };
    let at =
        c.at.map(polylogue_model::Reference::parse)
            .transpose()
            .map_err(|problem| {
                Failure::refusal(Reason::BadReference {
                    text: c.at.unwrap_or_default().to_owned(),
                    problem: problem.to_string(),
                })
            })?;
    let operation = d.resolve_operation_context(invocation.clone())?;
    let prepared = crate::brief::prepare(
        crate::brief::BriefContext {
            reader: &reader,
            pending_deliveries: &[],
            coverage: None,
            delivery_id: Some(c.request_id),
            context: &operation,
            ranking_identity: None,
            near: None,
            checks: None,
        },
        &[],
        &crate::brief::BriefRequest::Sessions {
            continuation: None,
            sessions: vec![c.source.clone()],
            follow_continuations: false,
            unresolved: Vec::new(),
            for_session: None,
        },
        Default::default(),
    )?;
    drop(reader);
    let mut text = format!("Hand-off from {}", c.source);
    if let Some(at) = &at {
        text.push_str(&format!(", continuing from {at}"));
    }
    text.push_str(":\n");
    text.push_str(&prepared.text);
    let mut refs = vec![format!("session:{}", c.source)];
    refs.extend(at.as_ref().map(polylogue_model::Reference::to_string));
    refs.extend(prepared.refs.iter().cloned());
    Ok(Briefing {
        cwd,
        at,
        text,
        refs,
    })
}

/// Continues a session's work in a new hosted session in any harness: the
/// new session starts in the source's directory with the source's session
/// brief and a line naming the message to continue from (`at`), its first
/// turn carrying the brief's delivery reference, and records the source as
/// what it was briefed from. It is a new session, never a resume or a fork
/// of the source. `stop_source` then interrupts the source.
pub(crate) fn resume_in(
    d: &Daemon,
    invocation: &Invocation,
    c: &Continuation<'_>,
) -> Result<Answer<ContinueReply>, Failure> {
    let _act: crate::live_acts::ActLock<'_> = d.acts.act_lock(c.request_id);
    // A repeat does not read the source again: its brief may have grown, or
    // its directory gone, since.
    let mut source_turn = Err(SendFailure::NotSent(
        "no turn was bound for this continuation".into(),
    ));
    let accepted = accepted_act(d, invocation, c.request_id, DeliveryEvent::FirstTurn)?;
    let (first, at, repeated) = match accepted {
        Some(act) => {
            let at = act
                .prepared
                .refs
                .get(1)
                .filter(|r| r.starts_with("message:"))
                .cloned();
            (first_turn_of(&act, true)?, at, true)
        }
        None => {
            refuse_wake(invocation)?;
            if c.stop_source {
                source_turn = d.acts.source_turn(c.source);
            }
            let briefing = briefing(d, invocation, c)?;
            let Some(cwd) = briefing.cwd else {
                return Ok(error(
                    polylogue_model::Code::Refused,
                    format!(
                        "{} recorded no working directory that exists here; give one with --cwd",
                        c.source
                    ),
                ));
            };
            let first = match start_session(
                d,
                invocation,
                NewSession {
                    request_id: c.request_id,
                    harness: c.harness,
                    cwd: &cwd,
                    text: briefing.text,
                    refs: briefing.refs,
                },
            )? {
                Ok(first) => first,
                Err(refused) => return Ok(refused.answer()),
            };
            (first, briefing.at.map(|at| at.to_string()), false)
        }
    };
    // The interrupt is its own act under `<request>-stop`, so a repeat
    // repeats it and never interrupts the source's newer turn. A repeat
    // whose first call never got to the interrupt (the daemon stopped
    // between) interrupts nothing now: the source's turn may have moved on.
    let stop = format!("{}-stop", c.request_id);
    let stop_source = if !c.stop_source {
        None
    } else if repeated && accepted_act(d, invocation, &stop, DeliveryEvent::Control)?.is_none() {
        Some(error(
            polylogue_model::Code::Refused,
            format!(
                "not_sent: {} was not interrupted when this continuation started, and a repeat does not interrupt it now, since its turn may have moved on",
                c.source
            ),
        ))
    } else {
        Some(
            interrupt_turn(d, invocation, &stop, c.source, Some(source_turn))
                .unwrap_or_else(Failure::answer),
        )
    };
    let missing = unconfirmed(&first);
    Ok(confirmed_or_degraded(
        ContinueReply {
            session: first.session,
            delivery: c.request_id.to_owned(),
            channel: Channel::Protocol,
            outcome: first.outcome,
            note: first.note,
            briefed_from: c.source.clone(),
            at,
            stop_source,
            undo: "none: the new session runs on its own; interrupt it to stop it".into(),
        },
        missing,
    ))
}
