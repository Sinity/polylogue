//! New hosted sessions and their first turns.
use super::recipients::{annotation_reference, role, role_of, role_reference, role_text};
use super::record::{
    Waiting, accepted_act, act_state, author, confirmed_or_degraded, conflict, hosted_facts,
    record_outcome, repeat_note, unconfirmed,
};
use super::running::refuse_wake;
use crate::daemon::service::{Daemon, Failure};
use crate::hosting::SendFailure;
use crate::protocol::acts::{ActOutcome, StartedSession};
use command_surface::Answer;
use polylogue_model::authored::DeliveryRecord;
use polylogue_model::live::channel::Channel;
use polylogue_model::user::{Delivery, UserWrite};
use polylogue_model::{DeliveryEvent, DeliverySender, Reason, SessionId};
use polylogue_reading::operation::Invocation;

/// A new session Polylogue starts and hosts, and what its first turn
/// carries.
pub(super) struct NewSession<'a> {
    pub(super) request_id: &'a str,
    pub(super) harness: &'a str,
    pub(super) cwd: &'a std::path::Path,
    /// The first turn's text, without its delivery line.
    pub(super) text: String,
    /// What the first turn refers to: the role revision, the hand-off's
    /// source, the message.
    pub(super) refs: Vec<String>,
}

/// What came of a first turn: the session it started and the outcome its
/// delivery records.
pub(crate) struct FirstTurn {
    pub session: SessionId,
    pub outcome: ActOutcome,
    pub note: Option<String>,
    /// The role whose instance it started, from the turn's references.
    pub role: Option<String>,
}

/// A hosted session created and waiting for its first turn.
pub(super) enum Created {
    Codex(crate::live_acts::HostedCodex),
    Stdio(crate::hosting::CreatedStdio),
}

/// Starts a hosted session on the harness's control protocol, its first
/// turn opening with the delivery reference. The act is accepted before
/// anything reaches the harness: the session is created (which names it but
/// sends nothing) with a record naming this request, its `first_turn`
/// delivery is committed, and only then is the turn submitted, its outcome
/// committed as evidence before the reply. A session whose acceptance fails
/// is ended; one left by a daemon that stopped before acceptance is ended at
/// the next start ([`recover_host_submissions`]). Callers hold the request's
/// act lock and have found no first turn recorded under it.
/// The channel is [`polylogue_model::live::channel::host_protocol`]'s.
pub(super) fn start_session(
    d: &Daemon,
    invocation: &Invocation,
    new: NewSession<'_>,
) -> Result<Result<FirstTurn, Failure>, Failure> {
    use polylogue_model::live::channel::host_protocol;
    let protocol = match host_protocol(new.harness) {
        Ok(protocol) => protocol,
        Err(refusal) => {
            return Ok(Err(Failure::refused(format!(
                "{}: {}",
                refusal.reason.as_str(),
                refusal.detail
            ))));
        }
    };
    if !new.cwd.is_dir() {
        return Ok(Err(Failure::refusal(Reason::NotADirectory {
            path: new.cwd.display().to_string(),
        })));
    }
    let failed = |e: std::io::Error| Failure::io(format!("{}: {e}", protocol.as_str()));
    let (created, session) = match crate::hosting::StdioProtocol::of(protocol) {
        None => {
            let hosted = d
                .acts
                .codex_for_act()
                .and_then(|socket| {
                    crate::live_acts::HostedCodex::create(&socket, &new.cwd.to_string_lossy())
                })
                .map_err(failed)?;
            let session =
                match d
                    .acts
                    .record_codex(&hosted, &invocation.authorship.author, new.request_id)
                {
                    Ok(session) => session,
                    Err(error) => {
                        hosted.abandon();
                        return Err(failed(error));
                    }
                };
            (Created::Codex(hosted), session)
        }
        Some(stdio) => {
            let (created, session) = crate::hosting::HostedStdio::create(
                new.harness,
                stdio,
                &d.acts.hosts,
                new.cwd,
                d.captures_sources.then_some(d.acts.spool.as_path()),
                &invocation.authorship.author,
                new.request_id,
                d.acts.reports.clone(),
            )
            .map_err(failed)?;
            (Created::Stdio(created), session)
        }
    };
    let first = polylogue_model::delivery::first_turn(new.request_id, &new.text);
    let role = role_of(&new.refs);
    let accepted = author(
        d,
        invocation,
        new.request_id.to_owned(),
        UserWrite::Deliver(Delivery {
            recipient_kind: "session".into(),
            recipient_id: Some(session.to_string()),
            sender: DeliverySender::Act,
            event: DeliveryEvent::FirstTurn,
            cwd: Some(new.cwd.to_string_lossy().into_owned()),
            text: first.clone(),
            refs: new.refs,
            left_out: Vec::new(),
            read_position: None,
            channel: Some(Channel::Protocol),
            control: None,
            chat: None,
        }),
    );
    if let Err(failure) = accepted {
        // Nothing was sent: the session goes with the act that failed.
        match created {
            Created::Stdio(created) => created.abandon(),
            Created::Codex(hosted) => {
                hosted.abandon();
                d.acts.release_host(&session);
            }
        }
        return Err(failure);
    }
    let submitted = match created {
        Created::Codex(mut hosted) => {
            let sent = hosted.send(&first);
            match &sent {
                // A turn the app-server refused never ran: the empty thread
                // goes with it.
                Err(SendFailure::NotSent(_)) => {
                    hosted.abandon();
                    d.acts.release_host(&session);
                }
                _ => d.acts.hold(
                    &session,
                    crate::live_acts::HostedSession::Codex(Box::new(hosted)),
                ),
            }
            sent
        }
        Created::Stdio(created) => created.first_turn(&first, new.request_id).map(|hosted| {
            d.acts
                .hold(&session, crate::live_acts::HostedSession::Stdio(hosted));
        }),
    };
    let facts = hosted_facts(
        submitted.clone(),
        format!(
            "the first turn of a session hosted over {}",
            protocol.as_str()
        ),
        "the first turn",
    );
    record_outcome(d, invocation, new.request_id, facts)?;
    match submitted {
        Ok(()) => Ok(Ok(FirstTurn {
            session,
            outcome: ActOutcome::Delivered,
            note: None,
            role,
        })),
        Err(SendFailure::NotSent(message) | SendFailure::Unknown(message)) => {
            Err(Failure::io(format!("{}: {message}", protocol.as_str())))
        }
    }
}

/// What an accepted first turn says came of it. `repeated` marks the reply
/// as the repeat of an earlier request.
pub(super) fn first_turn_of(record: &DeliveryRecord, repeated: bool) -> Result<FirstTurn, Failure> {
    let session = record
        .prepared
        .recipient_id
        .as_deref()
        .filter(|_| record.prepared.event == DeliveryEvent::FirstTurn)
        .and_then(|id| SessionId::parse(id).ok())
        .ok_or_else(|| Failure::internal("the first turn names no session"))?;
    let state = act_state(record, Waiting::Nowhere)?;
    let note = state
        .reason
        .as_ref()
        .map(ToString::to_string)
        .or(state.note);
    Ok(FirstTurn {
        session,
        outcome: state.outcome,
        note: if repeated {
            repeat_note(record.at, note)
        } else {
            note
        },
        role: role_of(&record.prepared.refs),
    })
}

/// Whether an accepted first turn is the start a repeated request asks
/// for: the same harness (when named), role, directory and text. A role's
/// first turn holds the role's instructions as they were then, so only its
/// name and the text after the instructions are compared.
pub(super) fn same_start_asked(
    record: &DeliveryRecord,
    request_id: &str,
    harness: Option<&str>,
    role_name: Option<&str>,
    cwd: &std::path::Path,
    text: &str,
) -> bool {
    let record = &record.prepared;
    let origin = record
        .recipient_id
        .as_deref()
        .and_then(|id| SessionId::parse(id).ok())
        .map(|session| session.origin().as_str().to_owned());
    let same_text = match role_name {
        Some(_) => record.text.ends_with(&format!("\n\n{text}")),
        None => record.text == polylogue_model::delivery::first_turn(request_id, text),
    };
    record.cwd.as_deref() == Some(cwd.to_string_lossy().as_ref())
        && role_of(&record.refs).as_deref() == role_name
        && harness.is_none_or(|harness| origin.as_deref() == Some(harness))
        && same_text
}

/// Starts a session Polylogue hosts, on the harness's control protocol:
/// its approvals, questions and turns can then be answered, steered and
/// interrupted from anywhere. With a role, the role's harness runs with
/// the role's instructions, and the session records the role revision.
pub(super) fn start(
    d: &Daemon,
    invocation: &Invocation,
    request_id: &str,
    harness: Option<&str>,
    role_name: Option<&str>,
    cwd: &std::path::Path,
    text: &str,
) -> Result<Answer<StartedSession>, Failure> {
    let _act: crate::live_acts::ActLock<'_> = d.acts.act_lock(request_id);
    // A request ID already accepted repeats its first turn and starts
    // nothing, before the role is read again: it may have been edited since,
    // and the start runs the revision it accepted. The same ID asking for
    // another start is a conflict.
    if let Some(act) = accepted_act(d, invocation, request_id, DeliveryEvent::FirstTurn)? {
        if !same_start_asked(&act, request_id, harness, role_name, cwd, text) {
            return Err(conflict(request_id));
        }
        return Ok(started_reply(first_turn_of(&act, true)?, request_id));
    }
    refuse_wake(invocation)?;
    let role = role_name
        .map(|name| role(d, invocation, name))
        .transpose()?;
    let harness = match (harness, &role) {
        (Some(harness), Some(role)) if harness != role.harness => {
            return Err(Reason::RoleRunsAnotherHarness {
                role: role.name.clone(),
                runs: role.harness.clone(),
                asked: harness.to_owned(),
            }
            .into());
        }
        (Some(harness), _) => harness.to_owned(),
        (None, Some(role)) => role.harness.clone(),
        (None, None) => return Err(Reason::StartNeedsHarnessOrRole {}.into()),
    };
    let (text, refs) = match &role {
        Some(role) => (
            role_text(role, text),
            vec![
                role_reference(&role.name),
                annotation_reference(&role.annotation),
            ],
        ),
        None => (text.to_owned(), Vec::new()),
    };
    let new = NewSession {
        request_id,
        harness: &harness,
        cwd,
        text,
        refs,
    };
    let first = match start_session(d, invocation, new)? {
        Ok(first) => first,
        Err(refused) => return Ok(refused.answer()),
    };
    Ok(started_reply(first, request_id))
}

/// The reply to `start`: the session and what its first turn's delivery
/// records.
pub(super) fn started_reply(first: FirstTurn, request_id: &str) -> Answer<StartedSession> {
    let missing = unconfirmed(&first);
    confirmed_or_degraded(
        StartedSession {
            session: first.session,
            delivery: request_id.to_owned(),
            channel: Channel::Protocol,
            outcome: first.outcome,
            note: first.note,
            role: first.role,
            undo: "none: interrupt it, or let it finish".into(),
        },
        missing,
    )
}
