//! Web chats as recipients of the acts: `send` into a web-chat session (or a
//! pasted conversation URL not yet archived), `start --in chatgpt` for a new
//! conversation, and the operator's `answer allow|deny` on a held turn,
//! which the popup's Allow and Deny also give. Each turn is a chat action
//! row that the browser extension claims and carries out
//! ([`polylogue_store::chat_actions`]); its reply comes back as a capture.
use super::super::browser as chat;
use super::Failure;
use crate::browser::actions::{self, ChatFile, ChatRequest};
use crate::daemon::handler::Call;
use crate::protocol::acts::Start;
use crate::protocol::browser::ChatAnswer;
use command_surface::Answer;
use polylogue_model::SessionId;
use polylogue_model::authorship::Author;
use polylogue_model::user::{ChatStatus, UserWrite};
use std::path::{Path, PathBuf};

#[cfg(test)]
mod tests;

/// The web chat a session is a conversation of: the extension's name for
/// the provider and the provider's conversation ID.
pub(crate) fn conversation(session: &SessionId) -> Option<(&'static str, String)> {
    let web = polylogue_sources::origin::by_name(&session.origin().to_string())?
        .web
        .as_ref()?;
    Some((web.extension_names.first()?, session.native().to_string()))
}

/// `send TEXT` to a web-chat session: a turn into its conversation, always
/// held for the operator's answer, whoever sent it.
pub(crate) fn send(
    call: &Call<'_>,
    session: &SessionId,
    text: &str,
    attach: &[String],
) -> Result<Answer<ChatAnswer>, Failure> {
    let request = send_request(session, text)?;
    let attach: Vec<PathBuf> = attach.iter().map(PathBuf::from).collect();
    queue(call, request, &attach)
}

pub(crate) fn preview_send(
    call: &Call<'_>,
    session: &SessionId,
    text: &str,
    attach: &[String],
) -> Result<(), Failure> {
    let request = send_request(session, text)?;
    let attach: Vec<PathBuf> = attach.iter().map(PathBuf::from).collect();
    check_queue(call, &request, &attach).map(|_| ())
}

fn send_request(session: &SessionId, text: &str) -> Result<ChatRequest, Failure> {
    let (provider, conversation) = chat_address(session)?;
    Ok(ChatRequest {
        provider: provider.to_owned(),
        conversation: Some(conversation),
        project: None,
        text: text.to_owned(),
        model: None,
        effort: None,
        submit: true,
    })
}

fn chat_address(session: &SessionId) -> Result<(&'static str, String), Failure> {
    conversation(session)
        .ok_or_else(|| Failure::bad_request(format!("{session} is not a web-chat conversation")))
}

/// `start TEXT --in chatgpt`: a new conversation the extension drafts, or
/// with `--submit` sends. A submit by anyone but the operator is held for
/// the operator's answer.
pub(crate) fn start(
    call: &Call<'_>,
    provider: &str,
    a: Start,
) -> Result<Answer<ChatAnswer>, Failure> {
    if a.role.is_some() || a.cwd.is_some() {
        return Err(Failure::bad_request(
            "--role and --cwd start harness sessions; a web conversation takes --model, --effort, --project, --attach and --submit",
        ));
    }
    queue(
        call,
        ChatRequest {
            provider: provider.to_owned(),
            conversation: None,
            project: a.project,
            text: a.text,
            model: a.model,
            effort: a.effort,
            submit: a.submit,
        },
        &a.attach,
    )
}

/// Stores the attached files and queues the chat action; the request ID is
/// its idempotency key. The answer is the action as the extension sees it.
fn queue(
    call: &Call<'_>,
    request: ChatRequest,
    attach: &[PathBuf],
) -> Result<Answer<ChatAnswer>, Failure> {
    let files = check_queue(call, &request, attach)?;
    let stored = chat::store_files(call.daemon, &files)?;
    Ok(
        match actions::new_action(
            call.request_id,
            &request,
            stored,
            &call.invocation.authorship.author,
        ) {
            Ok(new) => chat::chat_then_view(
                call.daemon,
                call.invocation,
                UserWrite::ChatEnqueue(new),
                None,
            ),
            Err(refusal) => super::super::browser_refusal(refusal),
        },
    )
}

fn check_queue(
    call: &Call<'_>,
    request: &ChatRequest,
    attach: &[PathBuf],
) -> Result<Vec<ChatFile>, Failure> {
    let reader = call.reader()?;
    let on = chat::enabled(call.invocation, &reader)?;
    drop(reader);
    if !on {
        return Err(Failure::new(
            polylogue_model::Code::BrowserActionsOff,
            "chat actions are off; turn them on with `polylogue set browser.actions on`",
        ));
    }
    actions::check_request(request)
        .map_err(|refusal| Failure::new(refusal.0, refusal.0.as_str()))?;
    attach
        .iter()
        .map(|path| read_file(&call.path(path, "attachment")?))
        .collect()
}

/// A file attached to a turn, read on the daemon's host.
fn read_file(path: &Path) -> Result<ChatFile, Failure> {
    let bytes = std::fs::read(path)
        .map_err(|e| Failure::bad_value(format!("cannot read {}: {e}", path.display())))?;
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .ok_or_else(|| Failure::bad_value(format!("{} names no file", path.display())))?;
    if let Err(refusal) = actions::check_file_name(&name) {
        return Err(Failure::new(refusal.0, refusal.0.as_str()));
    }
    Ok(ChatFile {
        media_type: media_type(&name).to_owned(),
        name,
        bytes,
    })
}

/// The media type a file's extension names; the provider checks the bytes.
fn media_type(name: &str) -> &'static str {
    let extension = name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase());
    match extension.as_deref() {
        Some("txt" | "md") => "text/plain",
        Some("json") => "application/json",
        Some("pdf") => "application/pdf",
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("gif") => "image/gif",
        Some("webp") => "image/webp",
        Some("csv") => "text/csv",
        Some("html") => "text/html",
        _ => "application/octet-stream",
    }
}

/// `answer allow|deny` on a web-chat session: the operator's answer to the
/// oldest turn held for it.
pub(crate) fn answer(
    call: &Call<'_>,
    session: &SessionId,
    value: &str,
    reason: Option<String>,
) -> Result<Answer<ChatAnswer>, Failure> {
    let (provider, _) = chat_address(session)?;
    let approve = check_answer(call, value)?;
    Ok(chat::chat_then_view(
        call.daemon,
        call.invocation,
        UserWrite::ChatDecideConversation {
            session: session.clone(),
            provider: provider.to_owned(),
            approve,
            by: call.invocation.authorship.author.to_string(),
            detail: reason,
        },
        Some(call.request_id),
    ))
}

pub(crate) fn preview_answer(
    call: &Call<'_>,
    session: &SessionId,
    value: &str,
) -> Result<(), Failure> {
    let (provider, _) = chat_address(session)?;
    check_answer(call, value)?;
    call.reader()?
        .held_chat_turn(session, provider, call.invocation.at.unix_ms())?;
    Ok(())
}

fn check_answer(call: &Call<'_>, value: &str) -> Result<bool, Failure> {
    let approve = match value {
        "allow" => true,
        "deny" => false,
        other => {
            return Err(Failure::bad_value(format!(
                "a held turn is answered allow or deny, not {other:?}"
            )));
        }
    };
    if call.caller.channel() == polylogue_model::authorship::Channel::Mcp
        || call.invocation.authorship.author != Author::Operator
    {
        return Err(Failure::refused(
            "a held web chat turn is the operator's to answer: approve it in the browser or terminal",
        ));
    }
    Ok(approve)
}

/// The operator's answer to one held chat action, from `answer` or the
/// popup. Over MCP it is refused: the hold exists so that the operator sees
/// what is posted under the operator's account. The first answer wins; a
/// later one is refused with what won. On an action refused before
/// submission, `allow` queues it again; `deny` cancels a blocked one.
pub(crate) fn answer_action(
    call: &Call<'_>,
    id: &str,
    value: &str,
    reason: Option<String>,
) -> Result<Answer<ChatAnswer>, Failure> {
    let approve = check_answer(call, value)?;
    let now = call.invocation.at.unix_ms();
    let Some(action) = call.reader()?.chat_action(id)? else {
        return Ok(super::super::browser_refusal(actions::ChatActionRefusal(
            polylogue_model::Code::UnknownChatAction,
        )));
    };
    if !matches!(
        action.status(now).0,
        ChatStatus::AwaitingApproval | ChatStatus::Blocked | ChatStatus::Failed
    ) {
        return Err(Failure::conflict(action.answer_conflict()));
    }
    Ok(chat::chat_then_view(
        call.daemon,
        call.invocation,
        UserWrite::ChatDecide {
            action: id.to_owned(),
            approve,
            by: call.invocation.authorship.author.to_string(),
            detail: reason,
        },
        Some(call.request_id),
    ))
}
