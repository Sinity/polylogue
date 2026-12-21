//! Live-session acts: messages (one session, a role's running instance, or
//! every session a query selects when sent; a web chat's turns are in
//! [`web_chat`]), signal notices to sessions,
//! the mailbox claim a hook makes, answers to permission requests,
//! interrupts, and new hosted sessions (`start`, role instances,
//! `resume --in`). Each act is recorded as a delivery with its computed
//! author, and reaches its session only through the channel
//! [`polylogue_model::live::channel::channel`] chooses; a new session
//! starts on the protocol [`polylogue_model::live::channel::host_protocol`]
//! names.
use super::{Daemon, Failure, authored_preparation, error};
use crate::daemon::handler::{Call, Operation, Policy};
use crate::hook::handed_over::{Progress, TranscriptOffset, Transcripts, Watch};
use crate::hosting::SendFailure;
use crate::live_acts::{ResumeRun, probe};
use crate::protocol::acts::{
    ActOutcome, AnswerCancellation, AnswerReply, Claim, ClaimedDeliveries, ClaimedDelivery,
    ContinueReply, DeliveredSession, InterruptReply, NotSentReason, Permission, PermissionDecision,
    SendReply, Start, StartReply, StartedSession,
};
use command_surface::{Answer, TextStyle};
use polylogue_model::authored::{DeliveryFacts, DeliveryRecord};
use polylogue_model::delivery::Control;
use polylogue_model::live::channel::{Channel, SessionAct, channel};
use polylogue_model::user::{Delivery, UserOutcome, UserWrite};
use polylogue_model::{DeliveryEvent, DeliveryOutcome, DeliverySender, Reason, SessionId};
use polylogue_reading::operation::{Invocation, Wake};
use polylogue_store::user_writes::{MailRequest, Mailbox, Taken, new_request_id};
use serde_json::{Value, json};
use std::cell::OnceCell;
use std::collections::BTreeMap;
use std::sync::mpsc;
use std::time::Duration;

#[cfg(test)]
mod tests;
pub(crate) mod web_chat;

/// `internal mail-claim`: a hook takes the messages and notices pending for
/// its session.
pub(crate) struct MailClaim;
impl Operation for MailClaim {
    type Arguments = Claim;
    type Reply = ClaimedDeliveries;
    const PRINT: fn(&Self::Reply, TextStyle) -> String = crate::cli::print::claimed;
    fn policy(_: &Claim, channel: polylogue_model::authorship::Channel) -> Result<Policy, Failure> {
        hook_only("internal mail-claim", channel)?;
        Ok(Policy::WRITE)
    }
    fn run(arguments: Claim, call: &Call<'_>) -> Result<Answer<ClaimedDeliveries>, Failure> {
        claim(call, arguments)
    }
}

/// `internal permission`: the synchronous permission hook asks for a
/// decision given ahead.
pub(crate) struct StandingPermission;
impl Operation for StandingPermission {
    type Arguments = Permission;
    type Reply = PermissionDecision;
    const PRINT: fn(&Self::Reply, TextStyle) -> String = crate::cli::print::decided;
    fn policy(
        _: &Permission,
        channel: polylogue_model::authorship::Channel,
    ) -> Result<Policy, Failure> {
        hook_only("internal permission", channel)?;
        Ok(Policy::WRITE)
    }
    fn run(a: Permission, call: &Call<'_>) -> Result<Answer<PermissionDecision>, Failure> {
        permission(call, a)
    }
}

/// A session's hook takes its own mail and standing answers; nothing else
/// may take them for it.
fn hook_only(
    operation: &str,
    channel: polylogue_model::authorship::Channel,
) -> Result<(), Failure> {
    if channel == polylogue_model::authorship::Channel::Hook {
        return Ok(());
    }
    Err(Failure::refused(format!(
        "{operation} is called by a session's own hook, not from {}",
        channel.as_str()
    )))
}

/// `start`: a session Polylogue hosts, or a web chat's new conversation.
pub(crate) struct StartSession;
impl Operation for StartSession {
    type Arguments = Start;
    type Reply = StartReply;
    const PRINT: fn(&Self::Reply, TextStyle) -> String = crate::cli::print::start;
    fn policy(_: &Start, _: polylogue_model::authorship::Channel) -> Result<Policy, Failure> {
        Ok(Policy::WRITE)
    }
    fn run(a: Start, call: &Call<'_>) -> Result<Answer<StartReply>, Failure> {
        if let Some(provider) = a
            .harness
            .as_deref()
            .and_then(polylogue_sources::origin::web_chat_name)
        {
            return Ok(web_chat::start(call, provider, a)?.map(StartReply::WebChat));
        }
        // These options reach web chats; for a harness session they are
        // designed and not built.
        let web_chat_only = [
            (a.submit, "--submit"),
            (a.model.is_some(), "--model"),
            (a.effort.is_some(), "--effort"),
            (a.project.is_some(), "--project"),
            (!a.attach.is_empty(), "--attach"),
        ];
        if let Some((_, option)) = web_chat_only.into_iter().find(|(used, _)| *used) {
            return Err(crate::protocol::not_built(
                &format!("start {option} in a harness session"),
                "session-control.md#start",
            )
            .into());
        }
        if a.harness.is_none() && a.role.is_none() {
            return Err(Reason::StartNeedsHarnessOrRole {}.into());
        }
        let cwd = call.directory(a.cwd.as_deref())?;
        Ok(start(
            call.daemon,
            call.invocation,
            call.request_id,
            a.harness.as_deref(),
            a.role.as_deref(),
            &cwd,
            &a.text,
        )?
        .map(StartReply::Hosted))
    }
}

fn now(d: &Daemon) -> i64 {
    d.config.requests.now().unix_ms()
}

/// Writes one authored record and returns what the writer reports.
pub(super) fn author(
    d: &Daemon,
    invocation: &Invocation,
    request_id: String,
    write: UserWrite,
) -> Result<UserOutcome, Failure> {
    let writes = &d.writer();
    invocation.check_parent_lifetime()?;
    let request = invocation.request(request_id, write);
    if matches!(
        &request.write,
        UserWrite::Deliver(_) | UserWrite::Delivered(_) | UserWrite::DeliveryEvent { .. }
    ) {
        Ok(writes
            .archive()
            .accept_delivery(request)?
            .recv()
            .map_err(|std::sync::mpsc::RecvError| polylogue_store::StoreError::WriterGone)??
            .outcome
            .outcome)
    } else {
        Ok(writes
            .archive()
            .user(polylogue_store::writer::CheckedRequest {
                request,
                scope: None,
                preparation: Some(authored_preparation()),
                parent: None,
            })?)
    }
}

/// Records an act's outcome and waits for the commit, so the reply never
/// states an outcome a repeat of the request could not read back.
fn record_outcome(
    d: &Daemon,
    invocation: &Invocation,
    delivery: &str,
    facts: DeliveryFacts,
) -> Result<(), Failure> {
    d.writer()
        .archive()
        .accept_delivery(outcome_request(invocation, delivery, facts))?
        .recv()
        .map_err(|std::sync::mpsc::RecvError| polylogue_store::StoreError::WriterGone)??;
    Ok(())
}

fn conflict(request_id: &str) -> Failure {
    polylogue_store::StoreError::Conflict(request_id.into()).into()
}

/// The act a request ID already accepted: its delivery record with every
/// event recorded so far. The same ID from another author is a conflict,
/// and so is one that recorded something other than an act.
fn accepted_act(
    d: &Daemon,
    invocation: &Invocation,
    request_id: &str,
) -> Result<Option<DeliveryRecord>, Failure> {
    let Some(accepted) = d.writer().archive().accepted_delivery(request_id)? else {
        return Ok(None);
    };
    if accepted.request.authorship != invocation.authorship
        || !matches!(accepted.request.write, UserWrite::Deliver(_))
    {
        return Err(conflict(request_id));
    }
    accepted
        .delivery
        .map(Some)
        .ok_or_else(|| conflict(request_id))
}

/// The record of a delivery this act has just accepted, read back with
/// the events its channel reported: what the reply is derived from.
fn act_record(d: &Daemon, delivery: &str) -> Result<DeliveryRecord, Failure> {
    d.writer()
        .archive()
        .accepted_delivery(delivery)?
        .and_then(|accepted| accepted.delivery)
        .ok_or_else(|| Failure::internal(format!("the accepted act {delivery} has no record")))
}

/// The note a repeated request's reply carries beside its outcome's own.
fn repeat_note(at: polylogue_model::Timestamp, note: Option<String>) -> Option<String> {
    let repeat = format!(
        "repeats the act this request ID accepted at {at}; nothing was sent again (a new request ID acts again)"
    );
    Some(match note {
        Some(note) => format!("{note}; {repeat}"),
        None => repeat,
    })
}

fn outcome_request(
    invocation: &Invocation,
    delivery: &str,
    facts: DeliveryFacts,
) -> polylogue_model::user::UserRequest {
    invocation.request(
        polylogue_store::user_writes::new_request_id(),
        UserWrite::delivery_event(delivery, facts),
    )
}

fn consume(
    d: &Daemon,
    invocation: &Invocation,
    request: &str,
    session: &SessionId,
    action: Mailbox,
) -> Result<Taken, Failure> {
    invocation.check_parent_lifetime()?;
    Ok(d.writer().archive().consume(
        polylogue_model::user::UserRequest {
            id: request.to_owned(),
            machine: invocation.machine.clone(),
            authorship: invocation.authorship.clone(),
            at: invocation.at,
            write: MailRequest {
                session: session.clone(),
                action,
            },
        },
        invocation.parent_lifetime(),
    )?)
}

/// Who an address names when it is sent.
enum Recipients {
    /// Sessions: one reference, or every session a quoted query selects
    /// then (a broadcast fixed when sent: sessions that start matching later
    /// receive nothing).
    Sessions(Vec<SessionId>),
    /// A role with no running instance: a message starts one; a notice does
    /// not.
    NewInstance(Role),
}

/// A role as its current revision defines it.
#[derive(Debug, Clone)]
pub(crate) struct Role {
    pub name: String,
    /// The exact revision, which the sessions it starts record.
    pub annotation: String,
    pub instructions: String,
    pub harness: String,
}

/// The current revision of the role `name`.
pub(crate) fn role(d: &Daemon, invocation: &Invocation, name: &str) -> Result<Role, Failure> {
    use polylogue_model::annotation::values;
    let operation = d.resolve_operation_context(invocation.clone())?;
    let reader = d.reads.reader()?;
    let conditions = format!(
        "kind:role key:{}",
        crate::daemon::query::annotations::quoted(name)
    );
    let found = crate::daemon::query::annotations::list(&reader, &conditions, &operation)?;
    let Some(annotation) = found.into_iter().next() else {
        return Err(Failure::not_found(format!("no role {name}")));
    };
    let Ok(values::Value::Role(role)) = annotation.fact.validate() else {
        return Err(Failure::bad_value(format!(
            "the role {name} has no instructions and harness"
        )));
    };
    Ok(Role {
        name: name.to_owned(),
        annotation: annotation.fact.id.clone(),
        instructions: role.instructions.clone(),
        harness: role.harness.as_str().to_owned(),
    })
}

/// The reference every session a role starts records.
fn role_reference(name: &str) -> String {
    format!("role:{name}")
}

/// `annotation:<root>` for an annotation family.
fn annotation_reference(root: &str) -> String {
    polylogue_model::Reference::Annotation(polylogue_model::RevisionReference {
        root: root.into(),
        revision: None,
    })
    .to_string()
}

/// What a role address finds among the sessions Polylogue started for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RoleInstance {
    /// The newest instance that runs and whose first turn reached it.
    Running(SessionId),
    /// The newest instance may run, but its first turn is not known to have
    /// reached it: no message goes to it and no other instance starts.
    Starting(SessionId),
    /// No instance may run.
    None,
}

/// The newest running instance of a role: the newest session Polylogue
/// started for it that it still hosts or whose live state is running.
pub(crate) fn role_instance(d: &Daemon, name: &str, now: i64) -> Result<RoleInstance, Failure> {
    let reader = d.reads.reader()?;
    for started in reader.sessions_started_with(&role_reference(name))? {
        let Ok(id) = SessionId::parse(&started.session) else {
            continue;
        };
        let outcome = reader
            .delivery(&started.first_turn)?
            .and_then(|(row, _)| row.outcome);
        // A first turn not yet answered, or given to the harness with
        // nothing confirming it, may still reach a running instance.
        let instructed = matches!(
            outcome,
            Some(DeliveryOutcome::Delivered | DeliveryOutcome::InConversation)
        );
        let uncertain = matches!(outcome, None | Some(DeliveryOutcome::Unknown));
        if !instructed && !uncertain {
            continue;
        }
        // A second instance starts only once the first is known to have
        // stopped; an instance the index has not taken in yet, with the
        // index caught up, never ran.
        let state = reader.live_state(&started.session, now)?;
        if !matches!(
            running(d, &reader, &id, state.as_ref()),
            Running::Stopped | Running::Absent
        ) {
            return Ok(if instructed {
                RoleInstance::Running(id)
            } else {
                RoleInstance::Starting(id)
            });
        }
    }
    Ok(RoleInstance::None)
}

/// The refusal of a role address while its newest instance may run with
/// its first turn unconfirmed.
pub(crate) fn instance_starting(name: &str, session: &SessionId) -> Failure {
    Failure::refused(format!(
        "instance_starting: the role {name}'s instance {session} may be running, but its first turn is not known to have reached it; retry once it settles"
    ))
}

/// Where a role's new instance runs when an address starts one: where its
/// latest instance ran.
pub(crate) fn role_cwd(d: &Daemon, name: &str) -> Result<Option<std::path::PathBuf>, Failure> {
    Ok(d.reads
        .reader()?
        .sessions_started_with(&role_reference(name))?
        .into_iter()
        .find_map(|started| started.cwd)
        .map(std::path::PathBuf::from))
}

/// Who an address names now: a session reference, `@[role:NAME]` (its
/// newest running instance), or `@[QUERY]`.
/// An address without its bracketed-send markup.
fn address(target: &str) -> &str {
    target
        .trim()
        .strip_prefix("@[")
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(target.trim())
}

fn recipients(
    d: &Daemon,
    invocation: &Invocation,
    target: &str,
    now: i64,
    exact: bool,
) -> Result<Recipients, Failure> {
    if exact {
        let session = SessionId::parse(target).map_err(Failure::bad_value)?;
        return Ok(Recipients::Sessions(vec![session]));
    }
    let address = address(target);
    if let Some(alias) = address.strip_prefix('@') {
        let session = d
            .reads
            .reader()?
            .member_session(alias, caller_session(invocation))?;
        return Ok(Recipients::Sessions(vec![session]));
    }
    if let Some(name) = address.strip_prefix("role:") {
        let role = role(d, invocation, name)?;
        return Ok(match role_instance(d, name, now)? {
            RoleInstance::Running(session) => Recipients::Sessions(vec![session]),
            RoleInstance::Starting(session) => return Err(instance_starting(name, &session)),
            RoleInstance::None => Recipients::NewInstance(role),
        });
    }
    if let Ok(session) = SessionId::parse(address) {
        return Ok(Recipients::Sessions(vec![session]));
    }
    let operation = d.resolve_operation_context(invocation.clone())?;
    let reader = d.reads.reader()?;
    Ok(Recipients::Sessions(
        super::follow::selected(&reader, &operation, address, now)?
            .iter()
            .map(|id| SessionId::parse(id).map_err(Failure::internal))
            .collect::<Result<_, _>>()?,
    ))
}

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
    match running_apart_from_hosting(d, session, state, || !super::status::catching_up_in(reader)) {
        Running::LiveRecord(inbox) => Running::LiveRecord(inbox),
        _ if d.acts.is_hosted(session) => Running::Hosted,
        other => other,
    }
}

/// [`running`] leaving out Polylogue's own hosting: what letting go of a
/// hosted session's connection asks, since that connection is what makes
/// it hosted.
fn running_apart_from_hosting(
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
/// ([`super::status::catching_up_in`]), not from the cached status snapshot.
fn live_settled(
    reader: &polylogue_store::Reader<'_>,
    state: &polylogue_store::LiveSession,
) -> bool {
    !state.summary_pending && !super::status::catching_up_in(reader)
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
fn is_subagent(reader: &polylogue_store::Reader<'_>, session: &SessionId) -> Result<bool, Failure> {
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

pub(crate) fn check_hosted_send(
    d: &Daemon,
    session: &SessionId,
    reach: Option<&Reach>,
    before: polylogue_model::Timestamp,
) -> Result<(), NotSentReason> {
    check_send_deadline(d, before).map_err(|error| NotSentReason::Failed {
        message: error.to_string(),
    })?;
    let reach = reach.ok_or(NotSentReason::SessionMissing)?;
    if !reach.settled || reach.state == polylogue_model::live::LiveState::Unknown {
        return Err(NotSentReason::SessionUnsettled);
    }
    if !reach.state.active() {
        return Err(NotSentReason::SessionNotLive { state: reach.state });
    }
    if reach.subagent || !d.acts.is_hosted(session) {
        return Err(NotSentReason::Unsupported {
            message: "an exact, reachable hosted session is required".into(),
        });
    }
    Ok(())
}

fn check_send_deadline(d: &Daemon, before: polylogue_model::Timestamp) -> std::io::Result<()> {
    if d.config.requests.now() >= before {
        return Err(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            "hosted send deadline expired",
        ));
    }
    Ok(())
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

/// Submits a new hosted message and records the result before confirming
/// a direct submission. On loss of the connection after writing began,
/// the prepared record still prevents a retry from submitting it again.
/// Answers where the message waits when the connection queued it.
fn protocol_send(
    d: &Daemon,
    invocation: &Invocation,
    session: &SessionId,
    delivery: &str,
    pack: &str,
    hosted_before: Option<polylogue_model::Timestamp>,
) -> Result<Waiting, Failure> {
    let channel = Some(Channel::Protocol);
    let check = |before| {
        invocation
            .check_parent_lifetime()
            .map_err(std::io::Error::other)?;
        check_send_deadline(d, before)
    };
    if let Some(before) = hosted_before {
        let eligible = check(before)
            .map_err(Failure::io)
            .and_then(|()| session_state(d, session, now(d)))
            .map_err(|failure| NotSentReason::Failed {
                message: failure.error.message,
            })
            .and_then(|reach| check_hosted_send(d, session, reach.as_ref(), before));
        // The delivery is already accepted, but no transport has taken
        // it. Even a cancelled eligibility read has a known outcome.
        if let Err(reason) = eligible {
            record_outcome(
                d,
                invocation,
                delivery,
                DeliveryFacts::not_sent(reason, channel),
            )?;
            return Ok(Waiting::Nowhere);
        }
    }
    let before_submit = hosted_before.map(|before| move || check(before));
    let check = before_submit
        .as_ref()
        .map(|check| check as &crate::hosting::BeforeSend<'_>);
    let facts = match d
        .acts
        .host_send(session, pack, delivery, hosted_before.zip(check))
    {
        Ok(true) => DeliveryFacts::new(
            DeliveryOutcome::Delivered,
            channel,
            "sent over the hosted connection",
        ),
        Ok(false) => return Ok(Waiting::HostQueue),
        Err(SendFailure::NotSent(message)) => {
            DeliveryFacts::not_sent(NotSentReason::Failed { message }, channel)
        }
        Err(SendFailure::Unknown(message)) => DeliveryFacts::new(
            DeliveryOutcome::Unknown,
            channel,
            format!("submission could not be confirmed: {message}"),
        ),
    };
    record_outcome(d, invocation, delivery, facts)?;
    Ok(Waiting::Nowhere)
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
fn refuse_wake(invocation: &Invocation) -> Result<(), Failure> {
    may_wake(invocation).map_err(|why| Failure::refused(format!("unsupported: {why}")))
}

/// Only a verified peer may receive the message. An inbox acknowledges
/// nothing. The caller waits for independent transcript evidence.
fn inbox_send(
    d: &Daemon,
    invocation: &Invocation,
    session: &SessionId,
    delivery: &str,
    pack: &str,
) -> Result<bool, Failure> {
    let channel = Some(Channel::Inbox);
    let not_sent = |message: String| -> Result<bool, Failure> {
        record_outcome(
            d,
            invocation,
            delivery,
            DeliveryFacts::not_sent(NotSentReason::Failed { message }, channel),
        )?;
        Ok(false)
    };
    let Some(inbox) = crate::inbox::find(&d.acts.claude_sessions(), session, &d.acts.inbox_host())
    else {
        return not_sent("the session's inbox is gone".into());
    };
    let mut pinned = None;
    let begin = || {
        pinned = inbox
            .transcript
            .as_deref()
            .and_then(|path| transcript_offset(d, session, path));
        consume(
            d,
            invocation,
            &new_request_id(),
            session,
            Mailbox::BeginInbox {
                id: delivery.to_owned(),
                anchor: pinned
                    .as_ref()
                    .map(TranscriptOffset::encode)
                    .transpose()
                    .map_err(Failure::io)?,
            },
        )?;
        invocation.check_parent_lifetime()?;
        Ok(())
    };
    match crate::inbox::send(
        &inbox,
        &d.acts.claude_sessions(),
        session,
        &d.acts.inbox_host(),
        pack,
        begin,
    ) {
        Err(crate::inbox::SendError::Unclaimed(error)) => return Err(error),
        Err(crate::inbox::SendError::NotSent(message)) => return not_sent(message),
        Err(crate::inbox::SendError::Unknown(message)) => record_outcome(
            d,
            invocation,
            delivery,
            DeliveryFacts::new(DeliveryOutcome::Unknown, channel, message),
        )?,
        Ok(()) => {}
    }
    if let Some(anchor) = pinned {
        register(
            d,
            session,
            Channel::Inbox,
            anchor,
            vec![delivery.to_owned()],
        );
        return Ok(true);
    }
    Ok(false)
}

/// Ask the single observer to advance. Only a committed confirmation
/// removes a delivery from the wait. The observer continues after timeout.
fn await_inbox_seen(
    d: &Daemon,
    invocation: &Invocation,
    mut watches: Vec<(SessionId, String)>,
) -> Vec<String> {
    let wait = d.acts.inbox_seen_wait();
    let start = std::time::Instant::now();
    let mut until = start + wait;
    // Leave the reply time to go out before the caller's own deadline.
    if let Some(deadline) = invocation
        .parent_lifetime()
        .and_then(|parent| parent.deadline())
    {
        until = until.min(
            deadline
                .checked_sub(std::time::Duration::from_millis(250))
                .unwrap_or(start),
        );
    }
    while !watches.is_empty() && invocation.check_parent_lifetime().is_ok() {
        let remaining = until.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() {
            break;
        }
        let Some(reply) = observe(d, now(d), Scope::Inbox(watches.clone())) else {
            break;
        };
        loop {
            let remaining = until.saturating_duration_since(std::time::Instant::now());
            if remaining.is_zero() || invocation.check_parent_lifetime().is_err() {
                return watches.into_iter().map(|(_, id)| id).collect();
            }
            match reply.recv_timeout(remaining.min(Duration::from_millis(50))) {
                Ok(pending) => {
                    watches = pending;
                    break;
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return watches.into_iter().map(|(_, id)| id).collect();
                }
            }
        }
        if !watches.is_empty() {
            std::thread::sleep(
                until
                    .saturating_duration_since(std::time::Instant::now())
                    .min(Duration::from_millis(50)),
            );
        }
    }
    watches.into_iter().map(|(_, id)| id).collect()
}

/// How long the Codex queue route waits for a turn to take what it queued.
const QUEUE_TAKEN: std::time::Duration = std::time::Duration::from_secs(2);

/// Puts an accepted message in a Codex thread's queue on the shared
/// app-server (`thread/queue/add`, with the delivery ID as the client
/// message ID), on a connection subscribed to the thread first
/// (`thread/resume`, which subscribes a connection to a thread's
/// notifications). The queue's answer says only that the submission is
/// queued, and a queued submission can still be edited or dropped, so it is
/// recorded `unknown`. It is `delivered` only when the app-server reports
/// the user message item that carries this delivery's client ID (a
/// `userMessage` item whose `clientId` is the delivery) starting on the
/// thread. With no such report within a moment, or a connection that closes
/// while waiting, the reply is `unknown` as recorded, as a repeat of the
/// request reports it; the thread's rollout is then watched from its end
/// before the submission, and the user message item Codex completes there
/// for this client ID moves the delivery `in_conversation` whenever a turn
/// takes it (true when that watch is registered). A refusal is `not_sent`; an answer lost after the
/// request was written is `unknown`. Codex does not deduplicate client
/// message IDs, so nothing is submitted again for this delivery.
fn codex_queue_send(
    d: &Daemon,
    invocation: &Invocation,
    session: &SessionId,
    delivery: &str,
    pack: &str,
) -> Result<bool, Failure> {
    use crate::live_events::{CodexConnection, CodexRefusal, WaitOutcome};
    let channel = Some(Channel::Inbox);
    let record = |outcome, detail| {
        record_outcome(
            d,
            invocation,
            delivery,
            DeliveryFacts::new(outcome, channel, detail),
        )
    };
    let not_sent = |message| {
        record_outcome(
            d,
            invocation,
            delivery,
            DeliveryFacts::not_sent(NotSentReason::Failed { message }, channel),
        )
        .map(|()| false)
    };
    let thread = session.native().as_str();
    let subscribed = d
        .acts
        .codex_for_act()
        .and_then(|socket| CodexConnection::open_experimental(&socket))
        .and_then(|mut connection| {
            let resumed = connection.call("thread/resume", json!({"threadId": thread}))?;
            Ok((connection, resumed))
        });
    let (mut connection, resumed) = match subscribed {
        Ok(subscribed) => subscribed,
        Err(error) => {
            return not_sent(format!(
                "Codex's app-server could not be reached or subscribed to the thread: {error}"
            ));
        }
    };
    // The rollout's end before the submission: the item Codex completes
    // when a turn takes it lands after this.
    let pinned = resumed
        .pointer("/thread/path")
        .and_then(Value::as_str)
        .map(std::path::Path::new)
        .and_then(|path| transcript_offset(d, session, path));
    let added = connection.call(
        "thread/queue/add",
        json!({
            "threadId": thread,
            "clientUserMessageId": delivery,
            "input": [{"type": "text", "text": pack, "text_elements": []}],
        }),
    );
    let submission = match added {
        Ok(answer) => answer
            .pointer("/queuedSubmission/id")
            .and_then(Value::as_str)
            .unwrap_or("unnamed")
            .to_owned(),
        Err(error)
            if error
                .get_ref()
                .is_some_and(|cause| cause.downcast_ref::<CodexRefusal>().is_some()) =>
        {
            return not_sent(error.to_string());
        }
        Err(error) => {
            let detail = format!("the thread queue's answer was lost: {error}");
            return record(DeliveryOutcome::Unknown, detail).map(|()| false);
        }
    };
    let queued = format!(
        "queued on the thread by Codex's app-server as submission {submission}; a queued submission can still be dropped, so it is not yet delivered"
    );
    record(DeliveryOutcome::Unknown, queued.clone())?;
    // A turn may take the submission long after this reply: the rollout
    // records it, and the transcript observer settles the delivery then.
    let watched = match pinned {
        Some(anchor) => {
            let data = anchor.encode().map_err(Failure::io)?;
            record(DeliveryOutcome::Tracking, data)?;
            register(
                d,
                session,
                Channel::Inbox,
                anchor,
                vec![delivery.to_owned()],
            );
            true
        }
        None => false,
    };
    let taken = |message: &Value| started_user_message(message, thread, delivery);
    let mut started = connection.take_pending().iter().any(taken);
    let until = std::time::Instant::now() + QUEUE_TAKEN;
    let never = crossbeam_channel::never();
    let mut closed = false;
    while !started {
        let left = until.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            break;
        }
        match connection.next(left, &never) {
            WaitOutcome::Arrived(message) => started = taken(&message),
            WaitOutcome::Closed => {
                closed = true;
                break;
            }
            _ => break,
        }
    }
    closed |= !started && !connection.is_running();
    if !started {
        if closed {
            record(
                DeliveryOutcome::Unknown,
                format!("{queued}; the app-server's connection closed before any turn took it"),
            )?;
        }
        return Ok(watched);
    }
    record(
        DeliveryOutcome::Delivered,
        format!("a turn on the thread took submission {submission}"),
    )?;
    Ok(watched)
}

/// Whether `message` is the app-server reporting, on `thread`, the user
/// message item whose client ID is `delivery`: an `item/started` or
/// `item/completed` notification of that item, or a `turn/started` whose
/// items hold it. Any other notification, whatever text it carries, is not.
fn started_user_message(message: &Value, thread: &str, delivery: &str) -> bool {
    let ours = |item: &Value| item["type"] == "userMessage" && item["clientId"] == delivery;
    let params = &message["params"];
    if params["threadId"] != thread {
        return false;
    }
    match message["method"].as_str() {
        Some("item/started" | "item/completed") => ours(&params["item"]),
        Some("turn/started") => params["turn"]["items"]
            .as_array()
            .is_some_and(|items| items.iter().any(ours)),
        _ => false,
    }
}

/// Settles what the hosted sessions connected again at start can tell:
/// prompts their hosts still run are recorded `delivered`; a session whose
/// start was never accepted (the daemon stopped between creating it and
/// recording its first turn) is ended; a first turn accepted but never
/// given to the harness is recorded `not_sent` and its session ended. A
/// first turn the host was given with no outcome recorded stays `unknown`:
/// the host cannot say whether the harness took it, and only the
/// session's transcript can.
pub(super) fn recover_host_submissions(d: &Daemon) {
    let invocation = d.invocation(&polylogue_reading::operation::Context::worker_authorship(
        "hosted",
    ));
    for reattached in d.acts.reattach() {
        for delivery in &reattached.accepted {
            if let Err(error) =
                recover_host_submission(d, &invocation, &reattached.session, delivery)
            {
                d.acts.delivery_write_failed(delivery, &error.message);
            }
        }
        if let Some(start) = &reattached.start_request
            && let Err(error) = settle_start(d, &invocation, &reattached, start)
        {
            d.acts.delivery_write_failed(start, &error.message);
        }
    }
}

fn settle_start(
    d: &Daemon,
    invocation: &Invocation,
    reattached: &crate::live_acts::Reattached,
    start: &str,
) -> Result<(), Failure> {
    let session = &reattached.session;
    let Some(accepted) = d.writer().archive().accepted_delivery(start)? else {
        if reattached.submitted.is_some_and(|count| count > 0) {
            return Err(Failure::internal(format!(
                "the host for {session} has submitted work without a matching start"
            )));
        }
        d.acts.abandon_host(session);
        polylogue_store::log!(
            warning,
            "ended hosted session {session}: its start {start} was never accepted, so it never got a turn"
        );
        return Ok(());
    };
    let unresolved = accepted
        .delivery
        .is_some_and(|record| record.outcome().is_none());
    if unresolved
        && !reattached.accepted.iter().any(|id| id == start)
        && reattached.submitted == Some(0)
    {
        record_outcome(
            d,
            invocation,
            start,
            DeliveryFacts::not_sent(
                NotSentReason::Failed {
                    message: "the daemon stopped before the first turn was given to the harness"
                        .into(),
                },
                Some(Channel::Protocol),
            ),
        )?;
        d.acts.abandon_host(session);
        polylogue_store::log!(
            warning,
            "ended hosted session {session}: its first turn {start} was accepted but never given to the harness"
        );
    }
    Ok(())
}

fn recover_host_submission(
    d: &Daemon,
    invocation: &Invocation,
    session: &SessionId,
    delivery: &str,
) -> Result<(), Failure> {
    let Some(prepared) = d
        .writer()
        .archive()
        .accepted_delivery(delivery)?
        .and_then(|accepted| accepted.delivery)
    else {
        return Ok(());
    };
    if prepared.prepared.sender == DeliverySender::Act
        && prepared.prepared.channel == Some(Channel::Protocol)
        && matches!(
            prepared.prepared.event,
            DeliveryEvent::Message | DeliveryEvent::FirstTurn
        )
        && prepared.prepared.recipient_id.as_deref() == Some(session.to_string().as_str())
        // The host's record is the acknowledgement an unconfirmed
        // submission lacked.
        && matches!(
            prepared.outcome(),
            None | Some(DeliveryOutcome::Unknown)
        )
    {
        record_outcome(
            d,
            invocation,
            delivery,
            DeliveryFacts::new(
                DeliveryOutcome::Delivered,
                Some(Channel::Protocol),
                "the reattached host identified the accepted delivery",
            ),
        )?;
    }
    Ok(())
}

/// Repeats only the receipt. The record already chose the recipient and
/// channel, even if the current connection or live state has changed.
fn previous_send(
    d: &Daemon,
    invocation: &Invocation,
    delivery: &str,
    session: &SessionId,
) -> Result<Option<DeliveredSession>, Failure> {
    let Some(record) = accepted_act(d, invocation, delivery)? else {
        return Ok(None);
    };
    if record.prepared.event != DeliveryEvent::Message
        || record.prepared.recipient_id.as_deref() != Some(session.to_string().as_str())
    {
        return Err(conflict(delivery));
    }
    let mut row = delivered_session(session, &record, waiting_now(d, &record))?;
    row.note = repeat_note(record.at, row.note);
    Ok(Some(row))
}

/// Records what happened to a message that waited for a hosted session's
/// running prompt.
fn record_sent(d: &Daemon, delivery: &str, sent: Result<(), SendFailure>) {
    let invocation = d.invocation(&polylogue_reading::operation::Context::worker_authorship(
        "hosted",
    ));
    let channel = Some(Channel::Protocol);
    let facts = match sent {
        Ok(()) => DeliveryFacts::new(
            DeliveryOutcome::Delivered,
            channel,
            "sent over the hosted connection after the running prompt",
        ),
        Err(SendFailure::NotSent(message)) => {
            DeliveryFacts::not_sent(NotSentReason::Failed { message }, channel)
        }
        Err(SendFailure::Unknown(reason)) => DeliveryFacts::new(
            DeliveryOutcome::Unknown,
            channel,
            format!("submission could not be confirmed: {reason}"),
        ),
    };
    if let Err(error) = record_outcome(d, &invocation, delivery, facts) {
        d.acts.delivery_write_failed(delivery, &error.message);
    }
}

/// How the recipient reaches the sender with a reply. A subagent is
/// addressed by no channel on its own, so a message a subagent wrote names
/// its parent, the session whose process runs it, as where a reply goes;
/// with no parent known, the note on the message is the reply.
fn reply_line(invocation: &Invocation) -> String {
    use polylogue_model::Author;
    let send = "with a `send` step (tool `polylogue_act`)";
    match (&invocation.authorship.author, invocation.process_session()) {
        (Author::Agent(Some(_)), Some(parent)) => {
            format!("Sent by a subagent of {parent}; reply to {parent} {send}.")
        }
        (Author::Agent(Some(session)), None)
            if session.origin().as_str() == crate::hook::Harness::ClaudeCode.origin()
                && session.native().as_str().starts_with("agent-") =>
        {
            "Sent by a subagent, which a send cannot reach; reply with the note.".into()
        }
        _ => format!("Reach the sender {send}."),
    }
}

/// The message pack: the text, what it is about, how to answer, and the
/// delivery reference.
fn message_text(
    delivery: &str,
    message: &str,
    author: &str,
    reply: &str,
    text: &str,
    about: Option<&str>,
) -> String {
    let family = annotation_reference(message);
    let first = polylogue_model::Reference::Annotation(polylogue_model::RevisionReference::exact(
        message.into(),
        message.into(),
    ));
    let mut pack = format!(
        "{}\n{text}\n",
        crate::hook::handed_over::message_header(author, delivery, &family)
    );
    if let Some(about) = about {
        pack.push_str(&format!("About: {about}\n"));
    }
    let arguments = json!({
        "selection": first.to_string(),
        "steps": [{"verb":"note", "as":"finding", "text":"Your answer", "replies_to":[first.to_string()]}]
    });
    pack.push_str(&format!(
        "To record a reply, use `polylogue_write` with operation `rows` and replace the answer text in `{arguments}`. {reply}"
    ));
    pack
}

/// The session the caller is, when it is an agent session: a sender is
/// never its own recipient.
fn caller_session(invocation: &Invocation) -> Option<&SessionId> {
    match &invocation.authorship.author {
        polylogue_model::Author::Agent(Some(session)) => Some(session),
        _ => None,
    }
}

/// Sends `text` to whom `target` names. The act is accepted before anything
/// reaches a harness: the recipients are resolved and recorded with the text
/// (the message annotation, then one delivery per recipient, refused and
/// missing recipients included), so a repeat of the request ID repeats each
/// recipient's record and reaches no one.
#[allow(clippy::too_many_arguments)]
pub(crate) fn send(
    d: &Daemon,
    invocation: &Invocation,
    request_id: &str,
    target: &str,
    text: &str,
    live: bool,
    about: Option<String>,
    hosted_before: Option<polylogue_model::Timestamp>,
) -> Result<Answer<SendReply>, Failure> {
    if text.trim().is_empty() {
        return Err(Reason::MessageNeedsText {}.into());
    }
    let _act: crate::live_acts::ActLock<'_> = d.acts.act_lock(request_id);
    // A role address is decided, and any instance it starts launched, one
    // send at a time: a send arriving during a launch then finds it.
    let _role: Option<crate::live_acts::ActLock<'_>> = address(target)
        .strip_prefix("role:")
        .map(|name| d.acts.act_lock(&format!("\0role:{name}")));
    let now = now(d);
    let author_name = invocation.authorship.author.to_string();
    // An accepted request repeats what it did: the role instance it started,
    // or the sessions its message went to. Resolving the address again could
    // now name someone else.
    if let Some(first) = accepted_act(d, invocation, request_id)? {
        let role = role_of(&first.prepared.refs);
        let pack = new_instance_message_text(
            request_id,
            &author_name,
            &reply_line(invocation),
            text,
            about.as_deref(),
        );
        let addressed = address(target).strip_prefix("role:").map(str::to_owned);
        if hosted_before.is_some()
            || first.prepared.event != DeliveryEvent::FirstTurn
            || role.is_none()
            || addressed != role
            || !first.prepared.text.ends_with(&pack)
        {
            return Err(conflict(request_id));
        }
        let role = role.unwrap_or_default();
        return Ok(Answer::ok(new_instance_reply(
            first_turn_of(&first, true)?,
            request_id,
            &role,
        )));
    }
    let sessions = match recorded_recipients(
        d,
        invocation,
        request_id,
        target,
        text,
        about.as_deref(),
        hosted_before,
    )? {
        Some(sessions) => sessions,
        None => match recipients(d, invocation, target, now, hosted_before.is_some())? {
            Recipients::Sessions(mut sessions) => {
                if let Some(me) = caller_session(invocation) {
                    if sessions.len() == 1 && sessions[0] == *me {
                        return Ok(error(
                            polylogue_model::Code::Refused,
                            "the sender is never its own recipient",
                        ));
                    }
                    sessions.retain(|session| session != me);
                }
                sessions
            }
            Recipients::NewInstance(role) => {
                return message_new_instance(
                    d,
                    invocation,
                    request_id,
                    &role,
                    text,
                    about.as_deref(),
                );
            }
        },
    };
    if sessions.is_empty() {
        return Ok(error(
            polylogue_model::Code::NotFound,
            "the address names no session",
        ));
    }
    let subject = about
        .as_deref()
        .map(polylogue_model::Reference::parse)
        .transpose()
        .map_err(Failure::bad_value)?;
    let annotation = polylogue_model::annotation::NewAnnotation {
        kind: polylogue_model::annotation::AnnotationKind::Message,
        key: None,
        value: Some(json!(polylogue_model::annotation::values::SentMessage {
            text: text.to_owned(),
            subject,
            reply_to: None,
            hosted_before,
        })),
        valid_until: None,
        links: sessions
            .iter()
            .map(|s| polylogue_model::annotation::NewAnnotationLink {
                role: polylogue_model::annotation::LinkRole::About,
                reference: polylogue_model::Reference::Session(s.clone()),
            })
            .collect(),
    };
    let message = author(
        d,
        invocation,
        format!("{request_id}-message"),
        UserWrite::Assert {
            annotations: vec![annotation],
        },
    )?;
    // Each recipient's row is derived from its record once every channel
    // has reported, by the code a repeat of the request uses.
    let mut rows: Vec<Result<DeliveredSession, (String, Waiting)>> = Vec::new();
    let mut watches = Vec::new();
    for (n, session) in sessions.iter().enumerate() {
        let delivery = format!("{request_id}-{n}");
        if message.repeat
            && let Some(previous) = previous_send(d, invocation, &delivery, session)?
        {
            rows.push(Ok(previous));
            continue;
        }
        let pack = message_text(
            &delivery,
            &message.id,
            &author_name,
            &reply_line(invocation),
            text,
            about.as_deref(),
        );
        let reach = session_state(d, session, now)?;
        // The channel the act takes, or why none does: decided, and
        // recorded with the delivery, before anything is attempted.
        let chosen = match (hosted_before, &reach) {
            (Some(before), reach) => {
                check_hosted_send(d, session, reach.as_ref(), before).map(|()| Channel::Protocol)
            }
            (None, None) => Err(NotSentReason::SessionMissing),
            (None, Some(reach)) => match channel(
                SessionAct::Send { live },
                reach.state,
                &reach.probe(&d.acts, session),
            ) {
                // Waking an idle session or resuming an ended one is the
                // wake rule's.
                Ok(Channel::Inbox | Channel::Resume) if may_wake(invocation).is_err() => {
                    Err(NotSentReason::Unsupported {
                        message: may_wake(invocation).err().unwrap_or_default(),
                    })
                }
                Ok(chosen) => Ok(chosen),
                Err(refusal) => Err(refused(&refusal, reach.state)),
            },
        };
        let direct =
            hosted_before.is_some() || matches!(chosen, Ok(Channel::Protocol | Channel::Inbox));
        let prepared = author(
            d,
            invocation,
            delivery.clone(),
            UserWrite::Deliver(Delivery {
                recipient_kind: "session".into(),
                recipient_id: Some(session.to_string()),
                sender: if direct {
                    DeliverySender::Act
                } else {
                    DeliverySender::Send
                },
                event: DeliveryEvent::Message,
                cwd: reach.as_ref().and_then(|reach| reach.cwd.clone()),
                text: pack.clone(),
                refs: vec![annotation_reference(&message.id)],
                left_out: Vec::new(),
                read_position: None,
                channel: chosen.as_ref().ok().copied(),
                control: None,
            }),
        )?;
        if prepared.repeat {
            let previous = previous_send(d, invocation, &delivery, session)?
                .ok_or_else(|| Failure::internal("the repeated send has no delivery record"))?;
            rows.push(Ok(previous));
            continue;
        }
        let not_sent = |reason: NotSentReason, channel: Option<Channel>| {
            record_outcome(
                d,
                invocation,
                &delivery,
                DeliveryFacts::not_sent(reason, channel),
            )
            .map(|()| Waiting::Nowhere)
        };
        let waiting = match chosen {
            Err(reason) => not_sent(reason, None)?,
            Ok(Channel::Hook) => {
                d.acts.hand_to_hook(session).map_err(Failure::io)?;
                Waiting::Mailbox
            }
            Ok(Channel::Resume) => resume_send(d, invocation, session, &delivery, &pack)?,
            Ok(Channel::Protocol) => {
                protocol_send(d, invocation, session, &delivery, &pack, hosted_before)?
            }
            Ok(Channel::Inbox) if session.origin().as_str() == "codex" => {
                if codex_queue_send(d, invocation, session, &delivery, &pack)? {
                    watches.push((session.clone(), delivery.clone()));
                }
                Waiting::Nowhere
            }
            Ok(Channel::Inbox) => {
                if inbox_send(d, invocation, session, &delivery, &pack)? {
                    watches.push((session.clone(), delivery.clone()));
                }
                Waiting::Nowhere
            }
        };
        rows.push(Err((delivery, waiting)));
    }
    let unseen = await_inbox_seen(d, invocation, watches);
    let wait = d.acts.inbox_seen_wait();
    let deliveries = rows
        .into_iter()
        .zip(&sessions)
        .map(|(row, session)| {
            let (delivery, waiting) = match row {
                Ok(previous) => return Ok(previous),
                Err(fresh) => fresh,
            };
            let mut row = delivered_session(session, &act_record(d, &delivery)?, waiting)?;
            if unseen.contains(&delivery)
                && let Some(note) = &mut row.note
            {
                note.push_str(&format!(
                    "; not shown within {:.1} s of the write",
                    wait.as_secs_f64()
                ));
            }
            Ok(row)
        })
        .collect::<Result<_, Failure>>()?;
    Ok(Answer::ok(SendReply {
        message: Some(message.id),
        deliveries,
        undo: "none: a sent message cannot be taken back".into(),
    }))
}

/// Resumes an ended session headlessly with the message: started (its
/// `delivered` is committed before the start is reported), queued behind
/// the session's running resume, or not sent for a missing harness resume
/// or directory, or a harness that would not start.
fn resume_send(
    d: &Daemon,
    invocation: &Invocation,
    session: &SessionId,
    delivery: &str,
    pack: &str,
) -> Result<Waiting, Failure> {
    let argv = crate::live_acts::headless_resume(session, pack);
    let cwd = d
        .reads
        .reader()
        .and_then(|reader| reader.resume_directory(session));
    let reason = match (argv, cwd) {
        (Ok(None), _) => NotSentReason::Unsupported {
            message: format!("{} has no headless resume", session.origin()),
        },
        (_, Err(error)) => NotSentReason::Failed {
            message: error.to_string(),
        },
        (_, Ok(None)) => NotSentReason::DirectoryUnknown,
        (_, Ok(Some(dir))) if !std::path::Path::new(&dir).is_dir() => {
            NotSentReason::DirectoryMissing { path: dir.into() }
        }
        // An imported file can name any ID; one the harness does not issue
        // is never put in its command line.
        (Err(unsafe_id), Ok(Some(_))) => NotSentReason::Failed {
            message: unsafe_id.to_string(),
        },
        (Ok(Some(argv)), Ok(Some(cwd))) => {
            let run = ResumeRun {
                session: session.clone(),
                delivery: delivery.to_owned(),
                argv,
                cwd: cwd.into(),
            };
            record_outcome(
                d,
                invocation,
                delivery,
                DeliveryFacts::new(
                    DeliveryOutcome::Routed,
                    Some(Channel::Resume),
                    "queued for headless resume",
                ),
            )?;
            match d.acts.resume(run) {
                Ok(None) => return Ok(Waiting::Resume),
                Ok(Some(started)) => match started.recv() {
                    Ok(Ok(())) => return Ok(Waiting::Nowhere),
                    Ok(Err(message)) => NotSentReason::Failed { message },
                    Err(error) => {
                        record_outcome(
                            d,
                            invocation,
                            delivery,
                            DeliveryFacts::new(
                                DeliveryOutcome::Unknown,
                                Some(Channel::Resume),
                                format!(
                                    "the resume worker stopped before confirming launch: {error}"
                                ),
                            ),
                        )?;
                        return Ok(Waiting::Nowhere);
                    }
                },
                Err(message) => NotSentReason::Failed { message },
            }
        }
    };
    record_outcome(
        d,
        invocation,
        delivery,
        DeliveryFacts::not_sent(reason, Some(Channel::Resume)),
    )?;
    Ok(Waiting::Nowhere)
}

/// Why a channel refused an act, as the reason its delivery records.
fn refused(
    refusal: &polylogue_model::live::channel::Refusal,
    state: polylogue_model::live::LiveState,
) -> NotSentReason {
    match refusal.reason {
        "session_unsettled" => NotSentReason::SessionUnsettled,
        "session_not_live" => NotSentReason::SessionNotLive { state },
        "unsupported" => NotSentReason::Unsupported {
            message: refusal.detail.clone(),
        },
        other => NotSentReason::Unsupported {
            message: format!("{other}: {}", refusal.detail),
        },
    }
}

fn transcript_offset(
    d: &Daemon,
    session: &SessionId,
    path: &std::path::Path,
) -> Option<TranscriptOffset> {
    TranscriptOffset::before(session, path)
        .map_err(|error| {
            d.acts
                .mailbox_failed("pin the recipient's transcript", error)
        })
        .ok()
}

fn claim(call: &Call<'_>, arguments: Claim) -> Result<Answer<ClaimedDeliveries>, Failure> {
    let d = call.daemon;
    let session = &arguments.session;
    if arguments.observe_only {
        if let Some(done) = observe(d, now(d), Scope::Hook(session.clone())) {
            // A hook cannot hold the client past its observation window.
            // The observer owns delivery tracking even after that window.
            if let Err(mpsc::RecvTimeoutError::Disconnected) =
                done.recv_timeout(Duration::from_millis(500))
            {
                d.acts.mailbox_failed("observe hook", "observer stopped");
            }
        }
        return Ok(Answer::ok(ClaimedDeliveries { deliveries: vec![] }));
    }
    let anchor = arguments
        .transcript
        .as_deref()
        .and_then(|path| transcript_offset(d, session, path));
    let action = Mailbox::Mail {
        anchor: anchor
            .as_ref()
            .map(TranscriptOffset::encode)
            .transpose()
            .map_err(Failure::io)?,
    };
    // Lower before the writer reads. A later message raises its own hint.
    crate::mailbox::lower(d.acts.mail(), session).map_err(Failure::io)?;
    let taken =
        consume(d, call.invocation, call.request_id, session, action).inspect_err(|error| {
            d.acts.mailbox_failed("claim mail", &error.message);
            // Re-arm failures are counted and retried by hand_to_hook.
            // The original claim failure belongs to the caller.
            d.acts.hand_to_hook(session).ok();
        })?;
    if let Some(anchor) = anchor
        && !taken.changed.is_empty()
    {
        register(d, session, Channel::Hook, anchor, taken.changed);
    }
    Ok(Answer::ok(ClaimedDeliveries {
        deliveries: taken
            .mail
            .into_iter()
            .map(|(id, text)| ClaimedDelivery { id, text })
            .collect(),
    }))
}

fn transfer(
    d: &Daemon,
    invocation: &Invocation,
    session: &SessionId,
    id: String,
) -> Result<(), Failure> {
    consume(
        d,
        invocation,
        &new_request_id(),
        session,
        Mailbox::Transfer { id },
    )?;
    d.acts.hand_to_hook(session).map_err(Failure::io)
}

/// Messages and notices still pending for sessions that stopped running
/// reach no hook: each is recorded `not_sent:session_<state>` (`ended`,
/// `stale`, or `missing` when the session has no live state) and the flag
/// lowered, once the index has caught up with the archive; until then their
/// flags are raised. Run by the live worker after each change, and at start
/// for every session with pending items (a resumed run queued when the
/// daemon stopped is among them).
/// `starting` reads every session with pending items and only raises their
/// flags: the index has not caught up at start, so nothing is closed and no
/// live state or catch-up counts are read, which would cost the archive's
/// size before the daemon serves. Otherwise only sessions whose flag is up
/// are looked at. Items already handed out are left to their hook or run.
pub(crate) fn finish_ended(d: &Daemon, now: i64, starting: bool) {
    let invocation = d.invocation(&polylogue_reading::operation::Context::worker_authorship(
        "mailbox",
    ));
    if let Err(error) = finish_pending(d, &invocation, now, starting) {
        d.acts
            .retry_mail
            .store(true, std::sync::atomic::Ordering::Relaxed);
        d.acts
            .mailbox_failed("settle pending deliveries", &error.message);
    }
    if !starting
        && let Some(done) = observe(d, now, Scope::Refresh)
        && let Err(error) = done.recv()
    {
        d.acts.mailbox_failed("refresh observation", error);
    }
}

fn finish_pending(
    d: &Daemon,
    invocation: &Invocation,
    now: i64,
    starting: bool,
) -> Result<(), Failure> {
    let writes = d.writer();
    let archive = writes.archive();
    if starting {
        // Startup runs before new messages are taken. Only a committed queue entry
        // without a launch claim can switch routes.
        for (session, id) in archive.pending_mail(true, None)? {
            if let Ok(session) = SessionId::parse(&session)
                && let Err(error) = transfer(d, invocation, &session, id)
            {
                d.acts
                    .mailbox_failed("transfer queued resume", &error.message);
            }
        }
    }
    let hosted = d.acts.hosted_sessions();
    let flagged = crate::mailbox::flagged(d.acts.mail()).map_err(Failure::io)?;
    let refresh = starting
        || d.acts
            .retry_mail
            .swap(false, std::sync::atomic::Ordering::Relaxed);
    if !refresh && flagged.is_empty() && hosted.is_empty() {
        return Ok(());
    }
    let mut sessions = BTreeMap::<SessionId, Vec<String>>::new();
    let scope = (!refresh).then_some(flagged.as_slice());
    for id in &flagged {
        sessions.insert(id.clone(), vec![]);
    }
    for (session, id) in archive.pending_mail(false, scope)? {
        if let Ok(session) = SessionId::parse(&session) {
            sessions.entry(session).or_default().push(id);
        }
    }
    if starting {
        for (session, ids) in sessions {
            if !ids.is_empty() {
                // hand_to_hook records a failed flag and schedules another
                // pass. Keep restoring flags for the other pending sessions.
                d.acts.hand_to_hook(&session).ok();
            }
        }
        return Ok(());
    }
    let reader = d.reads.reader()?;
    // Every decision in this pass uses the same snapshot. An absent or
    // apparently stopped session could still be running while files wait
    // to be parsed, so confirm catch-up once, when a decision needs it.
    let caught_up = OnceCell::new();
    let index_current = || *caught_up.get_or_init(|| !super::status::catching_up_in(&reader));
    for session in hosted {
        let state = match reader.live_state(&session.to_string(), now) {
            Ok(state) => state,
            Err(error) => {
                d.acts
                    .mailbox_failed(&format!("read live state for {session}"), error);
                continue;
            }
        };
        if state
            .as_ref()
            .is_some_and(|s| s.stopped() && s.view.state == polylogue_model::live::LiveState::Ended)
            && matches!(
                running_apart_from_hosting(d, &session, state.as_ref(), index_current),
                Running::Stopped
            )
        {
            d.acts.release_host(&session);
        }
    }
    let mut stopped = Vec::new();
    for (id, pending) in sessions {
        let session = id.to_string();
        // A session the caught-up index does not know is missing; one it
        // knows ends only by `stopped`; neither while it runs by its live
        // harness record or its hosted connection.
        let ended = if !d.acts.is_hosted(&id) {
            let state = match reader.live_state(&session, now) {
                Ok(state) => state,
                Err(error) => {
                    d.acts
                        .mailbox_failed(&format!("read live state for {session}"), error);
                    continue;
                }
            };
            if state
                .as_ref()
                .is_none_or(polylogue_store::LiveSession::stopped)
            {
                match running_apart_from_hosting(d, &id, state.as_ref(), index_current) {
                    Running::Absent if !d.acts.is_hosted(&id) => Some(None),
                    Running::Stopped if !d.acts.is_hosted(&id) => {
                        Some(state.map(|state| state.view.state))
                    }
                    _ => None,
                }
            } else {
                None
            }
        } else {
            None
        };
        match ended {
            Some(state) => stopped.push((id, state, pending)),
            None => {
                if !pending.is_empty() {
                    // A failed hint is retried by hand_to_hook. Continue
                    // settling the other sessions in this snapshot.
                    d.acts.hand_to_hook(&id).ok();
                }
            }
        }
    }
    drop(reader);
    for (session, state, expected) in stopped {
        let reason = state.map_or(NotSentReason::SessionMissing, |state| {
            NotSentReason::SessionNotLive { state }
        });
        // Clear before the transaction, then re-arm any message queued outside
        // this snapshot, including one just before the clear.
        crate::mailbox::lower(d.acts.mail(), &session).map_err(Failure::io)?;
        let closed = consume(
            d,
            invocation,
            &new_request_id(),
            &session,
            Mailbox::Close { expected, reason },
        )
        .inspect_err(|_| {
            // Preserve the close failure. hand_to_hook handles flag retries.
            d.acts.hand_to_hook(&session).ok();
        })?;
        if closed.still_pending {
            // A failed flag is counted and retried independently of the
            // remaining closes in this batch.
            d.acts.hand_to_hook(&session).ok();
        }
    }
    Ok(())
}

pub(crate) const CLOSE_HANDED_OVER_MS: i64 = 60 * 60 * 1000;

pub(crate) enum Scope {
    Refresh,
    Hook(SessionId),
    Inbox(Vec<(SessionId, String)>),
}

pub(crate) enum Observation {
    Register {
        session: SessionId,
        ids: Vec<String>,
        channel: Channel,
        anchor: TranscriptOffset,
    },
    Check {
        now: i64,
        scope: Scope,
        done: mpsc::SyncSender<Vec<(SessionId, String)>>,
    },
}

fn register(
    d: &Daemon,
    session: &SessionId,
    channel: Channel,
    anchor: TranscriptOffset,
    ids: Vec<String>,
) {
    // Only a hint. Restart loads the actual obligations from authored rows.
    let dir = crate::mailbox::observing(d.acts.mail());
    if let Err(error) = crate::mailbox::raise(&dir, session) {
        d.acts.mailbox_failed("raise observation hint", error);
    }
    d.acts
        .reports
        .send(crate::live_acts::Report::Observe(Observation::Register {
            session: session.clone(),
            ids,
            channel,
            anchor,
        }));
}

fn observe(d: &Daemon, now: i64, scope: Scope) -> Option<mpsc::Receiver<Vec<(SessionId, String)>>> {
    let (done, wait) = mpsc::sync_channel(1);
    d.acts
        .reports
        .send(crate::live_acts::Report::Observe(Observation::Check {
            now,
            scope,
            done,
        }))
        .then_some(wait)
}

/// The existing acts worker owns all cursors. No client reads a tail or
/// removes a watch. Restart and lost replies replay only committed transcript offsets.
#[derive(Default)]
struct Observer {
    watches: BTreeMap<SessionId, BTreeMap<String, Watch>>,
    transcripts: Transcripts,
}

impl Observer {
    fn start(d: &Daemon) -> Self {
        let mut observer = Self::default();
        match d.writer().archive().transcript_watches() {
            Ok(watches) => {
                for polylogue_store::user_writes::TranscriptWatch {
                    session,
                    delivery: id,
                    channel,
                    anchor: detail,
                } in watches
                {
                    let (Ok(session), Ok(anchor), Some(channel)) = (
                        SessionId::parse(&session),
                        serde_json::from_str::<TranscriptOffset>(&detail),
                        Channel::from_name(&channel),
                    ) else {
                        d.acts
                            .mailbox_failed("read transcript offset", "invalid stored identity");
                        continue;
                    };
                    observer.add(d, session, vec![id], channel, anchor);
                }
            }
            Err(error) => d.acts.mailbox_failed("read transcript offsets", error),
        }
        observer
    }

    fn add(
        &mut self,
        d: &Daemon,
        session: SessionId,
        ids: Vec<String>,
        channel: Channel,
        anchor: TranscriptOffset,
    ) {
        let dir = crate::mailbox::observing(d.acts.mail());
        if let Err(error) = crate::mailbox::raise(&dir, &session) {
            d.acts.mailbox_failed("raise observation hint", error);
        }
        let open = self.watches.entry(session).or_default();
        for id in ids {
            open.insert(
                id,
                Watch {
                    channel,
                    anchor: anchor.clone(),
                    stopped_since: None,
                },
            );
        }
    }

    fn check(&mut self, d: &Daemon, now: i64, scope: Scope) -> Vec<(SessionId, String)> {
        let invocation = d.invocation(&polylogue_reading::operation::Context::worker_authorship(
            "transcript",
        ));
        let record = |id: &str, facts| match record_outcome(d, &invocation, id, facts) {
            Ok(()) => true,
            Err(error) => {
                d.acts.delivery_write_failed(id, &error.message);
                false
            }
        };
        self.watches.retain(|session, open| {
            match &scope {
                Scope::Hook(id) if id != session => return true,
                Scope::Inbox(ids) if !ids.iter().any(|(id, _)| id == session) => return true,
                _ => {}
            }
            let progress = self.transcripts.observe(
                session,
                open,
                |id, channel, anchor| {
                    anchor.encode().is_ok_and(|data| {
                        record(
                            id,
                            DeliveryFacts::new(DeliveryOutcome::Tracking, Some(channel), data),
                        )
                    })
                },
                |id, offset| {
                    record(
                        id,
                        DeliveryFacts::new(
                            DeliveryOutcome::InConversation,
                            None,
                            format!("in the recipient's transcript at byte {offset}"),
                        ),
                    )
                },
            );
            let state = if matches!(scope, Scope::Refresh)
                && progress.values().any(|v| *v != Progress::Seen)
            {
                d.reads.reader().ok().and_then(|reader| {
                    let live = reader.live_state(&session.to_string(), now).ok()?;
                    Some(running(d, &reader, session, live.as_ref()))
                })
            } else {
                None
            };
            open.retain(|id, watch| {
                if progress[id] == Progress::Seen {
                    return false;
                }
                let Some(state) = &state else { return true };
                if !matches!(state, Running::Stopped | Running::Absent) {
                    watch.stopped_since = None;
                    return true;
                }
                let since = watch.stopped_since.get_or_insert(now);
                if (matches!(state, Running::Stopped) && progress[id] == Progress::Complete)
                    || (progress[id] != Progress::Pending
                        && now.saturating_sub(*since) >= CLOSE_HANDED_OVER_MS)
                {
                    return !record(
                        id,
                        DeliveryFacts::new(
                            DeliveryOutcome::Closed,
                            None,
                            "session stopped without evidence of transcript inclusion",
                        ),
                    );
                }
                true
            });
            if open.is_empty()
                && let Err(error) =
                    crate::mailbox::lower(&crate::mailbox::observing(d.acts.mail()), session)
            {
                d.acts.mailbox_failed("lower observation hint", error);
            }
            !open.is_empty()
        });
        self.transcripts
            .retain(self.watches.values().flat_map(|w| w.values()));
        match scope {
            Scope::Inbox(mut ids) => {
                ids.retain(|(session, id)| {
                    self.watches
                        .get(session)
                        .is_some_and(|open| open.contains_key(id))
                });
                ids
            }
            _ => vec![],
        }
    }
}

/// The pending request an answer is about, as `request:<session>#<at>`.
fn request_reference(session: &SessionId, at: i64) -> String {
    format!("request:{session}#{at}")
}

/// Whether `author` may allow another session's request: allowing spends
/// the operator's trust in the asking session, so it is his, or that of the
/// author who started the hosted session here (`starter`); an unknown
/// author is no one's match. A denial is anyone's.
fn may_allow(author: &polylogue_model::Author, starter: Option<&polylogue_model::Author>) -> bool {
    use polylogue_model::Author;
    *author == Author::Operator
        || (!matches!(author, Author::Unattributed | Author::Agent(None))
            && starter == Some(author))
}

/// An answer to a session's pending permission request, or, with
/// `standing`, to the same tool and input whenever it asks next. Accepted
/// before it reaches the harness; a repeat of the request ID repeats the
/// accepted answer and its outcome, whatever the session waits on now.
#[allow(clippy::too_many_arguments)]
pub(crate) fn answer(
    d: &Daemon,
    invocation: &Invocation,
    request_id: &str,
    session: &SessionId,
    approve: bool,
    text: Option<String>,
    standing: bool,
) -> Result<Answer<AnswerReply>, Failure> {
    let _act: crate::live_acts::ActLock<'_> = d.acts.act_lock(request_id);
    if let Some(record) = accepted_act(d, invocation, request_id)? {
        let same = record.prepared.event == DeliveryEvent::Control
            && record.prepared.recipient_id.as_deref() == Some(session.to_string().as_str())
            && matches!(
                &record.prepared.control,
                Some(Control::Answer { approve: a, text: t, standing: s, .. })
                    if *a == approve && *t == text && *s == standing
            );
        if !same {
            return Err(conflict(request_id));
        }
        return answer_reply(&record, waiting_now(d, &record), true);
    }
    let now = now(d);
    let Some(reach) = session_state(d, session, now)? else {
        return Ok(error(
            polylogue_model::Code::NotFound,
            format!("no session {session}"),
        ));
    };
    let chosen = match channel(
        SessionAct::Answer,
        reach.state,
        &reach.probe(&d.acts, session),
    ) {
        Ok(chosen) => chosen,
        // Nothing is recorded: no answer was accepted. The reason is the
        // one a send or an interrupt records for the same channel refusal.
        Err(refusal) => {
            return Ok(Failure::refusal(Reason::ActNotSent {
                delivery: request_id.to_owned(),
                reason: refused(&refusal, reach.state),
            })
            .answer());
        }
    };
    // A hosted session's requests come to Polylogue's connection; an
    // observed one's from its permission hook, into its live facts.
    let (reference, tool, input, shown) = if chosen == Channel::Protocol {
        let Some(request) = d.acts.host_request(session).map_err(Failure::io)? else {
            return Ok(error(
                polylogue_model::Code::Refused,
                "the hosted session has no pending request to answer",
            ));
        };
        (request.reference(session), None, Value::Null, Some(request))
    } else {
        let Some(pending) = reach.facts.pending_request else {
            return Ok(error(
                polylogue_model::Code::Refused,
                "the session has no pending permission request to answer",
            ));
        };
        (
            request_reference(session, pending.at),
            Some(pending.tool),
            pending.input,
            None,
        )
    };
    let starter = shown
        .as_ref()
        .and_then(|question| d.acts.host_starter(session, question));
    if approve && !may_allow(&invocation.authorship.author, starter.as_ref()) {
        return Err(Failure::refusal(Reason::AllowNeedsOperator {
            session: session.to_string(),
        }));
    }
    if !standing && chosen == Channel::Hook {
        return Ok(error(
            polylogue_model::Code::Refused,
            "the harness already shows its own prompt for this request: answer it in the terminal, \
             or answer ahead with --standing for the same tool and input next time",
        ));
    }
    let written = author(
        d,
        invocation,
        request_id.to_owned(),
        UserWrite::Deliver(Delivery {
            recipient_kind: "session".into(),
            recipient_id: Some(session.to_string()),
            sender: DeliverySender::Act,
            event: DeliveryEvent::Control,
            cwd: reach.cwd,
            text: text.clone().unwrap_or_default(),
            refs: vec![reference.clone()],
            left_out: Vec::new(),
            read_position: None,
            channel: Some(chosen),
            control: Some(Control::Answer {
                request: reference,
                approve,
                text: text.clone(),
                standing,
                tool,
                input,
            }),
        }),
    )?;
    let accepted = act_record(d, request_id)?;
    if written.repeat || accepted.deciding_event().is_some() {
        return answer_reply(&accepted, waiting_now(d, &accepted), written.repeat);
    }
    let waiting = if chosen == Channel::Protocol {
        let result = match &shown {
            Some(shown) => d.acts.host_answer(session, shown, approve, text.as_deref()),
            None => Err(SendFailure::NotSent(
                "the hosted session showed no request".into(),
            )),
        };
        let channel = Some(Channel::Protocol);
        let facts = match result {
            Ok(None) => DeliveryFacts::new(
                DeliveryOutcome::Delivered,
                channel,
                "answered over the hosted connection",
            ),
            Ok(Some(cancellation)) => DeliveryFacts::not_sent(
                NotSentReason::Cancelled {
                    options: cancellation.options,
                },
                channel,
            ),
            Err(SendFailure::NotSent(message)) => {
                DeliveryFacts::not_sent(NotSentReason::Failed { message }, channel)
            }
            Err(SendFailure::Unknown(reason)) => DeliveryFacts::new(
                DeliveryOutcome::Unknown,
                channel,
                format!("the answer could not be confirmed: {reason}"),
            ),
        };
        record_outcome(d, invocation, request_id, facts)?;
        Waiting::Nowhere
    } else {
        Waiting::Mailbox
    };
    answer_reply(&act_record(d, request_id)?, waiting, false)
}

const STANDING_NOTE: &str = "applies when the session next asks for the same tool and input";

fn already_answered<T>(reference: &str, answer: &str) -> Answer<T> {
    error(
        polylogue_model::Code::Conflict,
        format!("already_answered: {reference} was answered by delivery:{answer}"),
    )
}

/// The reply to an answer, from its record: what came of it, or a conflict
/// naming the earlier answer that won. `repeated` marks the reply as the
/// repeat of an accepted request.
fn answer_reply(
    record: &DeliveryRecord,
    waiting: Waiting,
    repeated: bool,
) -> Result<Answer<AnswerReply>, Failure> {
    let Some(Control::Answer { request, .. }) = &record.prepared.control else {
        return Err(Failure::internal(format!(
            "{} records no answer",
            record.id
        )));
    };
    let state = act_state(record, waiting)?;
    if let Some(NotSentReason::AlreadyAnswered { delivery }) = &state.reason {
        return Ok(already_answered(request, delivery));
    }
    let mut note = state
        .reason
        .as_ref()
        .map(ToString::to_string)
        .or(state.note);
    // An answer recorded before channels were typed, whose text names none.
    if state.channel.is_none() {
        note = Some(match note {
            Some(note) => format!("its channel is not recorded; {note}"),
            None => "its channel is not recorded".into(),
        });
    }
    Ok(Answer::ok(AnswerReply {
        delivery: record.id.clone(),
        request: request.clone(),
        channel: state.channel,
        outcome: state.outcome,
        cancellation: state.cancellation,
        note: if repeated {
            repeat_note(record.at, note)
        } else {
            note
        },
        undo: "none: an answer cannot be taken back".into(),
    }))
}

/// The synchronous permission hook asks for a decision: a standing answer
/// for the same tool and input. The hook records delivery after writing it.
fn permission(call: &Call<'_>, a: Permission) -> Result<Answer<PermissionDecision>, Failure> {
    if a.session.origin().as_str() != crate::hook::Harness::ClaudeCode.origin() || a.tool.is_empty()
    {
        return Err(Failure::bad_value(
            "expected a Claude Code permission request",
        ));
    }
    let taken = consume(
        call.daemon,
        call.invocation,
        call.request_id,
        &a.session,
        Mailbox::Standing {
            tool: a.tool,
            input: a.input,
        },
    )?;
    let Some((id, approve, text)) = taken.permission else {
        return Ok(Answer::ok(PermissionDecision {
            decision: None,
            text: None,
            delivery: None,
        }));
    };
    Ok(Answer::ok(PermissionDecision {
        decision: Some(if approve { "approve" } else { "deny" }.to_owned()),
        text,
        delivery: Some(id),
    }))
}

/// Stops a session's turn, recorded as a `control` delivery with its
/// outcome. A repeat of the request ID repeats that record and interrupts
/// nothing, so it never stops a turn that started since.
pub(crate) fn interrupt(
    d: &Daemon,
    invocation: &Invocation,
    request_id: &str,
    session: &SessionId,
) -> Result<Answer<InterruptReply>, Failure> {
    interrupt_turn(d, invocation, request_id, session, None)
}

fn interrupt_turn(
    d: &Daemon,
    invocation: &Invocation,
    request_id: &str,
    session: &SessionId,
    source: Option<Result<String, SendFailure>>,
) -> Result<Answer<InterruptReply>, Failure> {
    let _act: crate::live_acts::ActLock<'_> = d.acts.act_lock(request_id);
    if let Some(record) = accepted_act(d, invocation, request_id)? {
        if record.prepared.event != DeliveryEvent::Control
            || record.prepared.recipient_id.as_deref() != Some(session.to_string().as_str())
            || record.prepared.control != Some(Control::Interrupt)
        {
            return Err(conflict(request_id));
        }
        return interrupt_reply(session, &record, true);
    }
    let now = now(d);
    let Some(reach) = session_state(d, session, now)? else {
        return Ok(error(
            polylogue_model::Code::NotFound,
            format!("no session {session}"),
        ));
    };
    let chosen = channel(
        SessionAct::Interrupt,
        reach.state,
        &reach.probe(&d.acts, session),
    )
    .map_err(|refusal| refused(&refusal, reach.state));
    author(
        d,
        invocation,
        request_id.to_owned(),
        UserWrite::Deliver(Delivery {
            recipient_kind: "session".into(),
            recipient_id: Some(session.to_string()),
            sender: DeliverySender::Act,
            event: DeliveryEvent::Control,
            cwd: reach.cwd.clone(),
            text: String::new(),
            refs: Vec::new(),
            left_out: Vec::new(),
            read_position: None,
            channel: chosen.as_ref().ok().copied(),
            control: Some(Control::Interrupt),
        }),
    )?;
    let channel = Some(Channel::Protocol);
    let facts = match chosen {
        Ok(_) => match source
            .transpose()
            .and_then(|bound| d.acts.host_interrupt(session, bound))
        {
            Ok(()) => DeliveryFacts::new(
                DeliveryOutcome::Delivered,
                channel,
                "interrupted over the hosted connection",
            ),
            Err(SendFailure::NotSent(message)) => {
                DeliveryFacts::not_sent(NotSentReason::Failed { message }, channel)
            }
            Err(SendFailure::Unknown(reason)) => DeliveryFacts::new(
                DeliveryOutcome::Unknown,
                channel,
                format!("the interrupt could not be confirmed: {reason}"),
            ),
        },
        Err(reason) => DeliveryFacts::not_sent(reason, None),
    };
    record_outcome(d, invocation, request_id, facts)?;
    interrupt_reply(session, &act_record(d, request_id)?, false)
}

/// The reply to an interrupt, from its record: refused with the reason it
/// was not sent, or what came of it.
fn interrupt_reply(
    session: &SessionId,
    record: &DeliveryRecord,
    repeated: bool,
) -> Result<Answer<InterruptReply>, Failure> {
    let state = act_state(record, Waiting::Nowhere)?;
    if state.outcome == ActOutcome::NotSent {
        let why = match (state.reason, &state.note) {
            (Some(reason), _) => {
                return Ok(Failure::refusal(Reason::ActNotSent {
                    delivery: record.id.clone(),
                    reason,
                })
                .answer());
            }
            (None, Some(note)) => note.clone(),
            (None, None) => "why it was not sent is not recorded".into(),
        };
        return Ok(error(
            polylogue_model::Code::Refused,
            format!("not_sent: {why}"),
        ));
    }
    Ok(Answer::ok(InterruptReply {
        session: session.clone(),
        delivery: record.id.clone(),
        channel: Channel::Protocol,
        outcome: state.outcome,
        note: if repeated {
            repeat_note(record.at, state.note)
        } else {
            state.note
        },
        undo: "none: an interrupted turn is not resumed".into(),
    }))
}

/// The acts worker: records the outcomes hosted connections report and
/// starts each session's resumed runs on a thread of that session's own,
/// so one session's run never delays another's.
pub(crate) fn run_reports(
    daemon: std::sync::Arc<Daemon>,
    reports: std::sync::mpsc::Receiver<crate::live_acts::Report>,
) {
    use crate::live_acts::Report;
    let mut observer = Observer::start(&daemon);
    while let Ok(report) = reports.recv() {
        match report {
            Report::Observe(Observation::Register {
                session,
                ids,
                channel,
                anchor,
            }) => observer.add(&daemon, session, ids, channel, anchor),
            Report::Observe(Observation::Check { now, scope, done }) => {
                // A timed-out hook drops the reply but still needs the check.
                done.send(observer.check(&daemon, now, scope)).ok();
            }
            Report::Sent { delivery, sent } => record_sent(&daemon, &delivery, sent),
            Report::Failed { delivery, detail } => {
                let invocation = daemon.invocation(
                    &polylogue_reading::operation::Context::worker_authorship("hosted"),
                );
                if let Err(error) = record_outcome(
                    &daemon,
                    &invocation,
                    &delivery,
                    DeliveryFacts::new(
                        DeliveryOutcome::Failed,
                        None,
                        format!("the agent answered the prompt with an error: {detail}"),
                    ),
                ) {
                    daemon.acts.delivery_write_failed(&delivery, &error.message);
                }
            }
            Report::Resume(run, started) => resume_session(&daemon, run, started),
            Report::DeliveryWrite { id, written } => match written.recv() {
                Ok(Ok(_)) => {}
                Ok(Err(error)) => daemon.acts.delivery_write_failed(&id, error),
                Err(error) => daemon.acts.delivery_write_failed(&id, error),
            },
        }
    }
}

/// Runs a session's resumed run, then each run queued behind it.
fn resume_session(
    daemon: &std::sync::Arc<Daemon>,
    run: ResumeRun,
    started: std::sync::mpsc::Sender<Result<(), String>>,
) {
    let session = run.session.clone();
    let owner = std::sync::Arc::downgrade(daemon);
    let spawned = polylogue_model::spawn_named("polylogue-resume", move || {
        let session = run.session.clone();
        let mut next = Some(run);
        let mut started = Some(started);
        while let Some(run) = next.take() {
            let Some(daemon) = owner.upgrade() else {
                return;
            };
            let Some(child) = daemon
                .acts
                .reports
                .while_open(|| resume_once(&daemon, &run, started.take()))
            else {
                return;
            };
            // Reap the native child even after a restart. It retains no
            // daemon, control socket, writer or ability to launch a successor.
            drop(daemon);
            let failure = child.and_then(resume_failure);
            let Some(daemon) = owner.upgrade() else {
                return;
            };
            if let Some(detail) = failure {
                let invocation = daemon.invocation(
                    &polylogue_reading::operation::Context::worker_authorship("resume"),
                );
                if daemon
                    .acts
                    .reports
                    .while_open(|| {
                        if let Err(error) = record_outcome(
                            &daemon,
                            &invocation,
                            &run.delivery,
                            DeliveryFacts::new(DeliveryOutcome::Failed, None, detail),
                        ) {
                            daemon
                                .acts
                                .delivery_write_failed(&run.delivery, &error.message);
                        }
                    })
                    .is_none()
                {
                    return;
                }
            }
            let ended_at = daemon.clock.now_ms();
            // A queued message stays queued until its session's live state
            // has settled after the run that just ended: it is resumed if
            // the session stopped, or handed to the session's next hook if
            // it runs again (resumed by hand).
            while let Some(queued) = daemon.acts.queued_resume(&session) {
                let Some(next_step) = settled(&daemon, &session, ended_at) else {
                    // The daemon stops: the message stays pending, and the
                    // next start raises its session's flag.
                    return;
                };
                daemon.acts.resume_finished(&session);
                if next_step == QueuedRun::Resume {
                    next = Some(queued);
                    break;
                }
                let Some(handed) = daemon.acts.reports.while_open(|| {
                    let invocation = daemon.invocation(
                        &polylogue_reading::operation::Context::worker_authorship("resume"),
                    );
                    transfer(&daemon, &invocation, &session, queued.delivery)
                }) else {
                    return;
                };
                if let Err(error) = handed {
                    daemon
                        .acts
                        .mailbox_failed("transfer resume to hook", &error.message);
                }
            }
        }
    });
    if let Err(error) = spawned {
        let invocation = daemon.invocation(
            &polylogue_reading::operation::Context::worker_authorship("resume"),
        );
        while let Some(queued) = daemon.acts.resume_finished(&session) {
            if let Err(write_error) = record_outcome(
                daemon,
                &invocation,
                &queued.delivery,
                DeliveryFacts::not_sent(
                    NotSentReason::Failed {
                        message: error.to_string(),
                    },
                    Some(Channel::Resume),
                ),
            ) {
                daemon
                    .acts
                    .delivery_write_failed(&queued.delivery, &write_error.message);
            }
        }
    }
}

/// What a resumed run queued behind a finished one does next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QueuedRun {
    /// Its session stopped running: resume it.
    Resume,
    /// Its session runs again, resumed by hand: its next hook takes the
    /// message.
    Hook,
    /// Its live state has not settled yet.
    Wait,
}

/// How often a waiting queued run looks again with nothing committed: a
/// view by transcript growth ends when its window passes, with no commit.
const SETTLE_LOOK: std::time::Duration = std::time::Duration::from_secs(2);

/// Decides a queued run of `session` from whether it runs ([`running`]),
/// with its live state `state` read after the run before it ended at
/// `ended_at` (Unix ms). A session that stopped is resumed. One its
/// harness's own live record names runs, resumed by hand: its hook takes
/// the message when its process has run Polylogue's hook, and otherwise the
/// message waits until the process ends, so it is never resumed on top of
/// it. Live state that is absent or not settled says nothing either way. A
/// session running by its live state with no activity after `ended_at`
/// runs only by the finished run's own recent growth or events, whose end
/// the index has not taken in yet. Recorded live facts are not required: a
/// harness without hooks has only its transcript's growth, and its view
/// turns `ended` once the growth window passes, so requiring facts would
/// keep its message waiting for good.
fn queued_run(
    d: &Daemon,
    reader: &polylogue_store::Reader<'_>,
    session: &SessionId,
    state: Option<&polylogue_store::LiveSession>,
    ended_at: i64,
) -> QueuedRun {
    match running(d, reader, session, state) {
        Running::Stopped => QueuedRun::Resume,
        Running::Unsettled | Running::Absent => QueuedRun::Wait,
        Running::LiveRecord(inbox) if crate::hook::ran_in(&d.acts.spool, &inbox.process) => {
            QueuedRun::Hook
        }
        Running::LiveRecord(_) => QueuedRun::Wait,
        Running::Hosted | Running::Archive => {
            let active_since = state.is_some_and(|state| {
                state
                    .facts
                    .last_at
                    .into_iter()
                    .chain(state.last_active_at)
                    .any(|at| at > ended_at)
            });
            if active_since {
                QueuedRun::Hook
            } else {
                QueuedRun::Wait
            }
        }
    }
}

/// Waits until a queued run of `session` is decided ([`queued_run`]),
/// looking again at each change the daemon reports and every
/// [`SETTLE_LOOK`]; `None` once the daemon stops, which starts no run and
/// hands nothing to a hook. The wait has no other
/// bound: expiring would have to pick resume or hook without the evidence.
fn settled(daemon: &Daemon, session: &SessionId, ended_at: i64) -> Option<QueuedRun> {
    let stop = daemon.archive.stop();
    loop {
        if stop.is_cancelled() {
            return None;
        }
        let seen = daemon.status.changes();
        // An unreadable index or live state establishes no launch authority.
        if let Ok(reader) = daemon.reads.reader() {
            let state = reader.live_state(&session.to_string(), daemon.clock.now_ms());
            if let Ok(state) = state {
                match queued_run(daemon, &reader, session, state.as_ref(), ended_at) {
                    QueuedRun::Wait => {}
                    decided => return Some(decided),
                }
            }
        }
        daemon
            .status
            .wait_past(seen, std::time::Instant::now() + SETTLE_LOOK, Some(stop));
    }
}

/// Spend the exact queued delivery before spawning, even if the worker
/// dies before it can report what the operating system did.
fn resume_once(
    d: &Daemon,
    run: &ResumeRun,
    started: Option<std::sync::mpsc::Sender<Result<(), String>>>,
) -> Option<std::process::Child> {
    let invocation = d.invocation(&polylogue_reading::operation::Context::worker_authorship(
        "resume",
    ));
    let record = |facts: DeliveryFacts| {
        if let Err(error) = record_outcome(d, &invocation, &run.delivery, facts) {
            d.acts.delivery_write_failed(&run.delivery, &error.message);
        }
    };
    let resume = Some(Channel::Resume);
    if let Err(error) = consume(
        d,
        &invocation,
        &new_request_id(),
        &run.session,
        Mailbox::BeginResume {
            id: run.delivery.clone(),
        },
    ) {
        d.acts.delivery_write_failed(&run.delivery, &error.message);
        return None;
    }
    let child = std::process::Command::new(&run.argv[0])
        .args(&run.argv[1..])
        .current_dir(&run.cwd)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn();
    let child = match child {
        Ok(child) => child,
        Err(error) => {
            let problem = format!("{} in {}: {error}", run.argv[0], run.cwd.display());
            // A listening caller records the refusal. If it left during
            // launch, the worker must record the failed delivery itself.
            if let Some(started) = started
                && started.send(Err(problem.clone())).is_ok()
            {
                return None;
            }
            record(DeliveryFacts::not_sent(
                NotSentReason::Failed { message: problem },
                resume,
            ));
            return None;
        }
    };
    // Committed before the sender hears `started`, so a repeat of its
    // request reads it back.
    if let Err(error) = record_outcome(
        d,
        &invocation,
        &run.delivery,
        DeliveryFacts::new(
            DeliveryOutcome::Delivered,
            resume,
            format!("resumed headlessly ({} pid {})", run.argv[0], child.id()),
        ),
    ) {
        d.acts.delivery_write_failed(&run.delivery, &error.message);
    }
    if let Some(started) = started {
        // Losing this acknowledgement cannot undo the recorded launch.
        started.send(Ok(())).ok();
    }
    Some(child)
}

fn resume_failure(mut child: std::process::Child) -> Option<String> {
    let stderr = crate::hosting::stderr_tail(child.stderr.take().expect("piped stderr"));
    match child.wait() {
        Ok(status) if status.success() => None,
        Ok(status) => Some(crate::hosting::exit_reason(status, stderr)),
        Err(error) => Some(error.to_string()),
    }
}

/// A new session Polylogue starts and hosts, and what its first turn
/// carries.
struct NewSession<'a> {
    request_id: &'a str,
    harness: &'a str,
    cwd: &'a std::path::Path,
    /// The first turn's text, without its delivery line.
    text: String,
    /// What the first turn refers to: the role revision, the hand-off's
    /// source, the message.
    refs: Vec<String>,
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
enum Created {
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
fn start_session(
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
                refusal.reason, refusal.detail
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
    let first = format!("delivery:{}\n{}", new.request_id, new.text);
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
    let channel = Some(Channel::Protocol);
    let facts = match &submitted {
        Ok(()) => DeliveryFacts::new(
            DeliveryOutcome::Delivered,
            channel,
            format!(
                "the first turn of a session hosted over {}",
                protocol.as_str()
            ),
        ),
        Err(SendFailure::NotSent(message)) => DeliveryFacts::not_sent(
            NotSentReason::Failed {
                message: message.clone(),
            },
            channel,
        ),
        Err(SendFailure::Unknown(message)) => DeliveryFacts::new(
            DeliveryOutcome::Unknown,
            channel,
            format!("the first turn could not be confirmed: {message}"),
        ),
    };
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
fn first_turn_of(record: &DeliveryRecord, repeated: bool) -> Result<FirstTurn, Failure> {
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
fn same_start_asked(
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
        None => record.text == format!("delivery:{request_id}\n{text}"),
    };
    record.event == DeliveryEvent::FirstTurn
        && record.sender == DeliverySender::Act
        && record.cwd.as_deref() == Some(cwd.to_string_lossy().as_ref())
        && role_of(&record.refs).as_deref() == role_name
        && harness.is_none_or(|harness| origin.as_deref() == Some(harness))
        && same_text
}

/// The role a first turn's references name (`role:NAME`).
fn role_of(refs: &[String]) -> Option<String> {
    refs.iter()
        .find_map(|r| r.strip_prefix("role:"))
        .map(str::to_owned)
}

/// The sessions a request's message was addressed to when it was accepted:
/// the message annotation's subjects. A retry sends to these, never to what
/// the address would resolve to now. The same request ID with another text,
/// subject, or explicitly named session is a conflict.
fn recorded_recipients(
    d: &Daemon,
    invocation: &Invocation,
    request_id: &str,
    target: &str,
    text: &str,
    about: Option<&str>,
    hosted_before: Option<polylogue_model::Timestamp>,
) -> Result<Option<Vec<SessionId>>, Failure> {
    let message = format!("{request_id}-message");
    let Some(receipt) = d.writer().archive().committed_for(&message)? else {
        return Ok(None);
    };
    if receipt.request.authorship != invocation.authorship {
        return Err(conflict(&message));
    }
    let UserWrite::Assert { annotations } = receipt.request.write else {
        return Err(conflict(&message));
    };
    let subject = about
        .map(polylogue_model::Reference::parse)
        .transpose()
        .map_err(Failure::bad_value)?
        .map(|subject| subject.to_string());
    let sessions: Vec<SessionId> = annotations
        .iter()
        .flat_map(|annotation| &annotation.links)
        .filter(|link| link.role == polylogue_model::annotation::LinkRole::About)
        .filter_map(|link| match &link.reference {
            polylogue_model::Reference::Session(session) => Some(session.clone()),
            _ => None,
        })
        .collect();
    let same_content = annotations.iter().all(|annotation| {
        annotation.value.as_ref().is_some_and(|value| {
            value["text"] == text
                && value["subject"].as_str() == subject.as_deref()
                && value["hosted_before"] == json!(hosted_before)
        })
    });
    let named = SessionId::parse(address(target)).ok();
    if !same_content || named.is_some_and(|named| sessions != [named]) {
        return Err(conflict(request_id));
    }
    Ok(Some(sessions))
}

/// Where an act with no deciding event waits now, which says what its lack
/// of events means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Waiting {
    /// In the session's mailbox until its hook claims it.
    Mailbox,
    /// In a hosted connection's queue behind the running prompt.
    HostQueue,
    /// Behind the session's running headless resume.
    Resume,
    /// Nowhere: it was handed toward its channel and the daemon stopped
    /// before the answer was committed.
    Nowhere,
}

/// Only committed routing evidence can transfer an unspent resume. A
/// missing child or empty queue does not establish that it never ran.
fn waiting_now(d: &Daemon, record: &DeliveryRecord) -> Waiting {
    let session = record
        .prepared
        .recipient_id
        .as_deref()
        .and_then(|id| SessionId::parse(id).ok());
    match record.prepared.channel {
        Some(Channel::Hook) => Waiting::Mailbox,
        Some(Channel::Resume) => {
            let routed = |channel| {
                record.events.iter().any(|e| {
                    e.facts.outcome == DeliveryOutcome::Routed && e.facts.channel == Some(channel)
                })
            };
            if routed(Channel::Hook) {
                Waiting::Mailbox
            } else if routed(Channel::Resume) {
                Waiting::Resume
            } else {
                Waiting::Nowhere
            }
        }
        Some(Channel::Protocol)
            if session.is_some_and(|session| d.acts.host_queued(&session, &record.id)) =>
        {
            Waiting::HostQueue
        }
        _ => Waiting::Nowhere,
    }
}

/// What an act's record says came of it: the channel, the outcome and its
/// reason, cancellation or note. Every reply to an act, the first and any
/// repeat, is derived here from the one stored record.
struct ActState {
    channel: Option<Channel>,
    outcome: ActOutcome,
    reason: Option<NotSentReason>,
    cancellation: Option<AnswerCancellation>,
    note: Option<String>,
}

fn act_state(record: &DeliveryRecord, waiting: Waiting) -> Result<ActState, Failure> {
    let events = &record.events;
    let deciding = record.deciding_event();
    let state = deciding.map(|event| event.facts.outcome);
    let detail = deciding.and_then(|event| event.facts.detail.clone());
    // The channel that last handed it over, else the one it was accepted
    // for; one still pending in the mailbox waits for the session's hook.
    let transferred = record.events.iter().any(|e| {
        e.facts.outcome == DeliveryOutcome::Routed && e.facts.channel == Some(Channel::Hook)
    });
    let channel = match (state, waiting) {
        _ if transferred => Some(Channel::Hook),
        (None, Waiting::Mailbox) => Some(Channel::Hook),
        _ => events
            .iter()
            .rev()
            .find_map(|event| event.facts.channel)
            .or(record.prepared.channel),
    };
    let resumed = channel == Some(Channel::Resume);
    let inbox = channel == Some(Channel::Inbox);
    let answer = matches!(record.prepared.control, Some(Control::Answer { .. }));
    let mut out = ActState {
        channel,
        outcome: ActOutcome::Unknown,
        reason: None,
        cancellation: None,
        note: None,
    };
    match state {
        Some(DeliveryOutcome::Delivered) if resumed => out.outcome = ActOutcome::Started,
        Some(DeliveryOutcome::Delivered) => out.outcome = ActOutcome::Delivered,
        Some(DeliveryOutcome::InConversation) => {
            out.outcome = ActOutcome::InConversation;
            out.note = inbox.then(|| {
                "written to the session's inbox; its transcript shows the turn the harness made of it".into()
            });
        }
        Some(DeliveryOutcome::Failed) => {
            out.outcome = if resumed {
                ActOutcome::Started
            } else {
                ActOutcome::Delivered
            };
            out.note = Some(format!(
                "the run it started then failed: {}",
                detail.unwrap_or_default()
            ));
        }
        Some(DeliveryOutcome::NotSent) => {
            match deciding.and_then(|event| event.facts.reason.clone()) {
                Some(NotSentReason::Cancelled { options }) => {
                    out.outcome = ActOutcome::Cancelled;
                    out.cancellation = Some(AnswerCancellation { options });
                }
                Some(reason) => {
                    out.outcome = ActOutcome::NotSent;
                    out.reason = Some(reason);
                }
                // Recorded before reasons were typed, with text that names
                // none exactly.
                None => {
                    out.outcome = ActOutcome::NotSent;
                    out.note = Some(match detail {
                        Some(detail) => {
                            format!("why it was not sent is not recorded; its note says: {detail}")
                        }
                        None => "why it was not sent is not recorded".into(),
                    });
                }
            }
        }
        Some(DeliveryOutcome::Unknown) => {
            out.note = match (detail, inbox) {
                (Some(detail), true) => Some(format!(
                    "{detail}; the harness gives it to the session (an idle one starts a turn) as its inbound setting allows, and it is recorded in_conversation once the session's transcript shows it"
                )),
                (detail, _) => detail,
            };
        }
        // `state` never answers `used`: no event decided it.
        None
        | Some(
            DeliveryOutcome::Used
            | DeliveryOutcome::Routed
            | DeliveryOutcome::Tracking
            | DeliveryOutcome::Closed,
        ) => match waiting {
            Waiting::Mailbox => {
                out.outcome = ActOutcome::Prepared;
                out.note = Some(
                    if answer {
                        STANDING_NOTE
                    } else {
                        "reaches the session at its next tool result or prompt"
                    }
                    .into(),
                );
            }
            Waiting::HostQueue => {
                out.outcome = ActOutcome::Prepared;
                out.note = Some("waits for the running prompt; recorded when it is sent".into());
            }
            Waiting::Resume => out.outcome = ActOutcome::Queued,
            Waiting::Nowhere => {
                out.note = Some(
                    "accepted and handed toward the harness, but no outcome was recorded: the daemon stopped before the harness's answer was committed"
                        .into(),
                );
            }
        },
    }
    Ok(out)
}

/// One recipient's row of a send, from its delivery's record.
fn delivered_session(
    session: &SessionId,
    record: &DeliveryRecord,
    waiting: Waiting,
) -> Result<DeliveredSession, Failure> {
    let state = act_state(record, waiting)?;
    Ok(DeliveredSession {
        session: session.clone(),
        delivery: Some(record.id.clone()),
        channel: state.channel,
        outcome: state.outcome,
        reason: state.reason,
        note: state.note,
        started: None,
    })
}

/// The first turn of a role's instance: the role's instructions, then the
/// work.
fn role_text(role: &Role, text: &str) -> String {
    format!(
        "You run as the role `{}` (annotation:{}):\n{}\n\n{}",
        role.name, role.annotation, role.instructions, text
    )
}

/// Starts a session Polylogue hosts, on the harness's control protocol:
/// its approvals, questions and turns can then be answered, steered and
/// interrupted from anywhere. With a role, the role's harness runs with
/// the role's instructions, and the session records the role revision.
fn start(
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
    if let Some(act) = accepted_act(d, invocation, request_id)? {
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
fn started_reply(first: FirstTurn, request_id: &str) -> Answer<StartedSession> {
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

/// The first turn's message text for a new role instance, which has no message
/// annotation to answer: the reply goes as a note replying to the
/// delivery, or as a message to the sender.
fn new_instance_message_text(
    delivery: &str,
    author: &str,
    reply: &str,
    text: &str,
    about: Option<&str>,
) -> String {
    let mut pack = format!("Message from {author}:\n{text}\n");
    if let Some(about) = about {
        pack.push_str(&format!("About: {about}\n"));
    }
    pack.push_str(&format!(
        "To record a reply, include `\"replies_to\":[\"delivery:{delivery}\"]` in the `note` step of `polylogue_write`. {reply}"
    ));
    pack
}

/// A message to a role with no running instance starts one, in the directory
/// its latest instance ran in, with the message as its first turn.
fn message_new_instance(
    d: &Daemon,
    invocation: &Invocation,
    request_id: &str,
    role: &Role,
    text: &str,
    about: Option<&str>,
) -> Result<Answer<SendReply>, Failure> {
    refuse_wake(invocation)?;
    let Some(cwd) = role_cwd(d, &role.name)? else {
        return Ok(error(
            polylogue_model::Code::Refused,
            format!(
                "no_live_instance: the role {} has no running session and none ran before to take a directory from; start one with `polylogue start --role {} --cwd DIR TEXT`",
                role.name, role.name
            ),
        ));
    };
    let author_name = invocation.authorship.author.to_string();
    let pack = new_instance_message_text(
        request_id,
        &author_name,
        &reply_line(invocation),
        text,
        about,
    );
    let first = match start_session(
        d,
        invocation,
        NewSession {
            request_id,
            harness: &role.harness,
            cwd: &cwd,
            text: role_text(role, &pack),
            refs: vec![
                role_reference(&role.name),
                annotation_reference(&role.annotation),
            ],
        },
    )? {
        Ok(first) => first,
        Err(refused) => return Ok(refused.answer()),
    };
    Ok(Answer::ok(new_instance_reply(
        first, request_id, &role.name,
    )))
}

/// The reply to a message that started a role's instance.
fn new_instance_reply(first: FirstTurn, request_id: &str, role: &str) -> SendReply {
    SendReply {
        message: None,
        deliveries: vec![DeliveredSession {
            session: first.session,
            delivery: Some(request_id.to_owned()),
            channel: Some(Channel::Protocol),
            outcome: first.outcome,
            reason: None,
            note: first.note,
            started: Some(role.to_owned()),
        }],
        undo: "none: a sent message cannot be taken back".into(),
    }
}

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
    // A request ID already used must have started this same continuation,
    // which it repeats without reading the source again (its brief may have
    // grown, or its directory gone, since).
    let mut source_turn = Err(SendFailure::NotSent(
        "no turn was bound for this continuation".into(),
    ));
    let (first, at, repeated) = match accepted_act(d, invocation, c.request_id)? {
        Some(act) => {
            let record = &act.prepared;
            let source = format!("session:{}", c.source);
            let same = record.event == DeliveryEvent::FirstTurn
                && record.sender == DeliverySender::Act
                && record.refs.first() == Some(&source)
                && c.cwd
                    .is_none_or(|cwd| record.cwd.as_deref() == cwd.to_str())
                && record
                    .recipient_id
                    .as_deref()
                    .and_then(|id| SessionId::parse(id).ok())
                    .is_some_and(|session| session.origin().as_str() == c.harness);
            let at = record
                .refs
                .get(1)
                .filter(|r| r.starts_with("message:"))
                .cloned();
            if !same || c.at.is_some_and(|asked| at.as_deref() != Some(asked)) {
                return Err(Reason::ContinuationRequestUsed {}.into());
            }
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
    } else if repeated && accepted_act(d, invocation, &stop)?.is_none() {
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

/// What a first turn's reply lacks when its delivery is not confirmed.
fn unconfirmed(first: &FirstTurn) -> Option<String> {
    (first.outcome != ActOutcome::Delivered).then(|| {
        format!(
            "the first turn of {} is {}",
            first.session,
            first.outcome.as_str()
        )
    })
}

/// A reply, degraded (exit 5) when what it reports was not confirmed.
fn confirmed_or_degraded<T>(reply: T, missing: Option<String>) -> Answer<T> {
    match missing {
        None => Answer::ok(reply),
        Some(missing) => Answer {
            outcome: command_surface::Outcome::Degraded {
                value: reply,
                missing: vec![missing],
            },
            envelope: Default::default(),
        },
    }
}
