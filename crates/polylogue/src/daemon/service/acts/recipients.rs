//! Whom an address names when it is sent: a session, a role's running
//! instance, or every session a query selects then.
use super::record::conflict;
use super::running::{Running, running};
use crate::daemon::service::{Daemon, Failure};
use polylogue_model::user::UserWrite;
use polylogue_model::{DeliveryOutcome, SessionId};
use polylogue_reading::operation::Invocation;

/// Who an address names when it is sent.
pub(super) enum Recipients {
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
pub(super) fn role_reference(name: &str) -> String {
    format!("role:{name}")
}

/// `annotation:<root>` for an annotation family.
pub(super) fn annotation_reference(root: &str) -> String {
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
pub(super) fn address(target: &str) -> &str {
    target
        .trim()
        .strip_prefix("@[")
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(target.trim())
}

pub(super) fn recipients(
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
        crate::daemon::service::follow::selected(&reader, &operation, address, now)?
            .iter()
            .map(|id| SessionId::parse(id).map_err(Failure::internal))
            .collect::<Result<_, _>>()?,
    ))
}

/// The session the caller is, when it is an agent session: a sender is
/// never its own recipient.
pub(super) fn caller_session(invocation: &Invocation) -> Option<&SessionId> {
    match &invocation.authorship.author {
        polylogue_model::Author::Agent(Some(session)) => Some(session),
        _ => None,
    }
}

/// The role a first turn's references name (`role:NAME`).
pub(super) fn role_of(refs: &[String]) -> Option<String> {
    refs.iter()
        .find_map(|r| r.strip_prefix("role:"))
        .map(str::to_owned)
}

/// The sessions a request's message was addressed to when it was accepted:
/// the message annotation's subjects. A retry sends to these, never to what
/// the address would resolve to now.
pub(super) fn recorded_recipients(
    d: &Daemon,
    invocation: &Invocation,
    request_id: &str,
) -> Result<Option<Vec<SessionId>>, Failure> {
    let message = format!("{request_id}-message");
    let Some(receipt) = d.writer().archive().committed_for(&message)? else {
        return Ok(None);
    };
    let UserWrite::Assert { annotations } = receipt.request.write else {
        return Err(conflict(&message));
    };
    if receipt.request.authorship != invocation.authorship {
        return Err(conflict(&message));
    }
    Ok(Some(
        annotations
            .into_iter()
            .flat_map(|annotation| annotation.links)
            .filter(|link| link.role == polylogue_model::annotation::LinkRole::About)
            .filter_map(|link| match link.reference {
                polylogue_model::Reference::Session(session) => Some(session),
                _ => None,
            })
            .collect(),
    ))
}

/// The first turn of a role's instance: the role's instructions, then the
/// work.
pub(super) fn role_text(role: &Role, text: &str) -> String {
    format!(
        "You run as the role `{}` (annotation:{}):\n{}\n\n{}",
        role.name, role.annotation, role.instructions, text
    )
}
