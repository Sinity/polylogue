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
use crate::daemon::handler::{Call, Operation, Policy};
use crate::daemon::service::{Daemon, Failure};
use crate::protocol::acts::{
    ActReply, Claim, ClaimedDeliveries, Permission, PermissionDecision, Start,
};
use command_surface::{Answer, TextStyle};
use hosted::record_sent;
use mailbox::{claim, permission};
use observer::Observer;
use polylogue_model::authored::DeliveryFacts;
use polylogue_model::{DeliveryOutcome, Reason};
use record::{report_outcome, worker};
use resume::resume_session;
use start::start;

mod codex_queue;
mod continuation;
mod control;
mod hosted;
mod inbox;
mod mailbox;
mod observer;
mod recipients;
mod record;
mod resume;
mod running;
mod send;
mod start;
#[cfg(test)]
mod tests;
pub(crate) mod web_chat;

pub(crate) use continuation::{Continuation, briefing, resume_in};
pub(crate) use control::{answer, check_answer, interrupt};
pub(super) use hosted::recover_host_submissions;
pub(crate) use mailbox::finish_ended;
pub(crate) use observer::Observation;
pub(crate) use recipients::{RoleInstance, instance_starting, role, role_cwd, role_instance};
#[cfg(test)]
pub(super) use record::author;
pub(crate) use running::{Found, may_wake, refuse_running_resume, session_state};
pub(crate) use send::{Message, send_channel, send_message};
#[cfg(test)]
pub(crate) use tests::send;

/// `internal mail-claim`: a hook takes the messages and notices pending for
/// its session.
pub(crate) struct MailClaim;

impl Operation for MailClaim {
    type Arguments = Claim;
    type Reply = ClaimedDeliveries;
    const PRINT: fn(&Self::Reply, TextStyle) -> String = crate::print::claimed;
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
    const PRINT: fn(&Self::Reply, TextStyle) -> String = crate::print::decided;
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
    type Reply = ActReply;
    const PRINT: fn(&Self::Reply, TextStyle) -> String = crate::print::act;
    fn policy(_: &Start, _: polylogue_model::authorship::Channel) -> Result<Policy, Failure> {
        Ok(Policy::WRITE)
    }
    fn run(a: Start, call: &Call<'_>) -> Result<Answer<ActReply>, Failure> {
        if let Some(provider) = a
            .harness
            .as_deref()
            .and_then(polylogue_sources::origin::web_chat_name)
        {
            return Ok(web_chat::start(call, provider, a)?.map(ActReply::WebChat));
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
        .map(|report| ActReply::Session(Box::new(report))))
    }
}

/// The acts worker: records the outcomes hosted connections report and
/// starts each session's resumed runs on a thread of that session's own,
/// so one session's run never delays another's.
pub(crate) fn run_reports(
    daemon: std::sync::Arc<Daemon>,
    reports: std::sync::mpsc::Receiver<crate::live_acts::Report>,
) {
    use crate::live_acts::Report;
    // Reports wait in their channel; a stop ends the wait and they are read.
    daemon
        .archive
        .write_hold()
        .wait_accepted(daemon.archive.stop());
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
                report_outcome(
                    &daemon,
                    &worker(&daemon, "hosted"),
                    &delivery,
                    DeliveryFacts::new(
                        DeliveryOutcome::Failed,
                        None,
                        format!("the agent answered the prompt with an error: {detail}"),
                    ),
                );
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
