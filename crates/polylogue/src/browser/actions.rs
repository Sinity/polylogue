//! Web-chat turns as `send`, `start --in` and `answer` make them and the
//! extension sees them. Each is a delivery through the browser extension,
//! whose steps the daemon's writer checks ([`polylogue_store::chat_turns`]);
//! this module checks requests and shapes the answers.
//!
//! A new conversation drafts unless it asks to submit; a turn into an
//! existing conversation, and a submit by anyone but the operator, waits
//! for the operator's answer. One turn is handed out
//! at a time, as a claim that expires and returns the turn to the queue
//! if the extension goes quiet before sending. Once a send may have begun,
//! an expired claim has an unknown outcome and is not queued again. Replies
//! come back only through the usual capture.

use polylogue_model::BlobHash;
use polylogue_model::authored::DeliveryRecord;
use polylogue_model::chat::{CHAT_CLAIM_MS, ChatAttachment, ChatStatus, ChatStepKind, ChatTurn};
use polylogue_model::live::channel::Channel;
use polylogue_model::user::Delivery;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;

/// The providers whose pages the extension can draft and submit on, by
/// the extension's names for them.
pub fn providers() -> impl Iterator<Item = &'static str> {
    providers_where(|web| web.actions)
}

/// The extension's names for the providers whose web declaration passes `keep`.
pub(super) fn providers_where(
    keep: impl Fn(&polylogue_sources::origin::WebChat) -> bool,
) -> impl Iterator<Item = &'static str> {
    polylogue_sources::origin::ORIGINS
        .iter()
        .filter_map(|o| o.web.as_ref())
        .filter(move |w| keep(w))
        .filter_map(|w| w.extension_names.first().copied())
}

/// A refusal with its stable code; the daemon's operation boundary maps
/// the code to an HTTP status.
#[derive(Debug, PartialEq, Eq)]
pub struct ChatActionRefusal(pub polylogue_model::Code);

impl ChatActionRefusal {
    /// What the refusal means and what to do, in plain words.
    pub fn message(&self) -> String {
        use polylogue_model::Code;
        match self.0 {
            Code::UnsupportedProvider => format!(
                "this provider cannot be driven from the browser; use one of: {}",
                providers().collect::<Vec<_>>().join(", ")
            ),
            Code::EmptyText => "the message is empty; give the text to send".into(),
            Code::ModelRequired => {
                "an effort needs a model: name the model as the provider's menu shows it".into()
            }
            Code::AttachmentNameNotABasename => {
                "an attachment's name must be a plain file name, not a path".into()
            }
            Code::InvalidAction => {
                "the request could not be recorded: its fields must be plain text and its attachments named files, with no value JSON cannot hold exactly".into()
            }
            Code::SinceIsADateOrTime => {
                "`since` must be a date (2026-10-01) or a timestamp (2026-10-01T12:00:00Z)".into()
            }
            Code::UnknownChatAction => {
                "no chat action has this ID; list the pending ones and use an ID from there".into()
            }
            Code::UnknownImportJob => {
                "no import job has this ID; start an import, or use the ID its start returned"
                    .into()
            }
            code => code.as_str().replace('_', " "),
        }
    }
}

/// A request to draft or submit one turn in a chat web page.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ChatRequest {
    pub provider: String,
    /// The conversation to reply in; none starts a new one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conversation: Option<String>,
    /// The provider's project to start a new conversation in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    pub text: String,
    /// The model as the provider's model menu names it; none keeps what
    /// the page has selected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The reasoning effort as the provider's menu names it, where it
    /// offers one; it is chosen in the model's menu, so it needs a model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    /// Submit the turn; without it the extension fills the composer and
    /// stops, leaving a draft.
    #[serde(default)]
    pub submit: bool,
}

/// A file attached to a turn, with its bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ChatFile {
    pub name: String,
    pub media_type: String,
    pub bytes: Vec<u8>,
}

/// An attachment's name must be a plain file name, so it cannot name a path.
pub fn check_file_name(name: &str) -> Result<(), ChatActionRefusal> {
    let basename = Path::new(name).file_name().is_some_and(|n| n == name);
    if !basename || name.chars().any(char::is_control) {
        return Err(ChatActionRefusal(
            polylogue_model::Code::AttachmentNameNotABasename,
        ));
    }
    Ok(())
}

pub(crate) fn check_request(req: &ChatRequest) -> Result<(), ChatActionRefusal> {
    if !providers().any(|p| p == req.provider) {
        return Err(ChatActionRefusal(
            polylogue_model::Code::UnsupportedProvider,
        ));
    }
    if req.text.trim().is_empty() {
        return Err(ChatActionRefusal(polylogue_model::Code::EmptyText));
    }
    if req.effort.is_some() && req.model.as_deref().is_none_or(|m| m.trim().is_empty()) {
        return Err(ChatActionRefusal(polylogue_model::Code::ModelRequired));
    }
    Ok(())
}

/// Checks a request and makes the delivery the writer stores. `files` are
/// already stored as blobs. The destination and authenticated author
/// determine whether the operator must approve a submit.
pub fn new_turn(
    request: ChatRequest,
    files: Vec<ChatAttachment>,
    authorship: &polylogue_model::authorship::Authorship,
) -> Result<Delivery, ChatActionRefusal> {
    use polylogue_model::{DeliveryEvent, DeliverySender};
    check_request(&request)?;
    for file in &files {
        check_file_name(&file.name)?;
    }
    let recipient = (request.conversation.as_deref()).and_then(|conversation| {
        polylogue_sources::browser_capture::session_for(&request.provider, conversation)
    });
    Ok(Delivery {
        recipient_kind: "session".into(),
        recipient_id: recipient.map(|session| session.to_string()),
        sender: DeliverySender::Act,
        event: if request.conversation.is_some() {
            DeliveryEvent::Message
        } else {
            DeliveryEvent::FirstTurn
        },
        cwd: None,
        text: request.text,
        refs: Vec::new(),
        left_out: Vec::new(),
        read_position: None,
        channel: Some(Channel::Browser),
        control: None,
        chat: Some(Box::new(ChatTurn {
            needs_approval: request.submit
                && (request.conversation.is_some() || !authorship.may_approve_chat()),
            provider: request.provider,
            conversation: request.conversation,
            project: request.project,
            model: request.model,
            effort: request.effort,
            submit: request.submit,
            attachments: files,
        })),
    })
}

pub(super) fn iso(ms: i64) -> Option<String> {
    jiff::Timestamp::from_millisecond(ms)
        .ok()
        .map(|t| t.to_string())
}

/// One web-chat turn as the CLI and the extension read it: the request as
/// queued, then where it stands.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ActionSummary {
    #[serde(flatten)]
    pub request: ChatRequest,
    /// The delivery that carries the turn.
    pub id: String,
    pub attachments: Vec<AttachmentSummary>,
    pub status: ChatStatus,
    pub created_at: Option<String>,
    pub updated_at: Option<String>,
    /// The extension instance whose claim has not expired.
    pub claimed_by: Option<String>,
    pub claim_expires_at: Option<String>,
    pub needs_approval: bool,
    /// Why the extension stopped before submitting, while that still holds
    /// the turn.
    pub last_error: Option<String>,
    /// What the extension reported last about the drafted or sent turn.
    pub receipt: Option<Value>,
}

/// A file a turn attaches, without its bytes.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AttachmentSummary {
    /// Its position in the turn, from 0.
    pub id: String,
    pub name: String,
    pub media_type: String,
    pub size: u64,
    /// The hash of its stored bytes.
    pub hash: String,
}

/// The web-chat turn `record` carries, at `now`; none for another delivery.
pub fn view(record: &DeliveryRecord, now: i64) -> Option<ActionSummary> {
    let turn = record.prepared.chat.as_deref()?;
    let (status, holder) = record.chat_status(now);
    let claim = record
        .chat_steps()
        .rev()
        .find(|(_, step)| holder.is_some() && step.step.holds_claim());
    let refused = record
        .chat_steps()
        .rev()
        .find(|(_, step)| step.step == ChatStepKind::Refused)
        .filter(|_| matches!(status, ChatStatus::Failed | ChatStatus::Blocked));
    let last = record.events.last().map_or(record.at, |event| event.at);
    Some(ActionSummary {
        request: ChatRequest {
            provider: turn.provider.clone(),
            conversation: turn.conversation.clone(),
            project: turn.project.clone(),
            text: record.prepared.text.clone(),
            model: turn.model.clone(),
            effort: turn.effort.clone(),
            submit: turn.submit,
        },
        id: record.id.clone(),
        attachments: turn
            .attachments
            .iter()
            .enumerate()
            .map(|(position, file)| AttachmentSummary {
                id: position.to_string(),
                name: file.name.clone(),
                media_type: file.media_type.clone(),
                size: file.size,
                hash: file.blob.to_string(),
            })
            .collect(),
        status,
        created_at: iso(record.at.unix_ms()),
        updated_at: iso(last.unix_ms()),
        claimed_by: holder.map(str::to_owned),
        claim_expires_at: claim
            .and_then(|(event, _)| iso(event.at.unix_ms().saturating_add(CHAT_CLAIM_MS))),
        needs_approval: turn.needs_approval,
        last_error: refused.and_then(|(event, _)| event.facts.detail.clone()),
        receipt: record
            .chat_steps()
            .rev()
            .find_map(|(_, step)| step.receipt.clone()),
    })
}

#[cfg(test)]
mod tests;
