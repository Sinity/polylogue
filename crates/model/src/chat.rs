//! A turn for a web chat, which the browser extension drafts or sends. It is
//! a delivery through [`Channel::Browser`](crate::live::channel::Channel):
//! [`ChatTurn`] is what the delivery carries besides its text, and each
//! thing that happened to it is a delivery event with a [`ChatStep`]. The
//! steps in order give where the turn stands ([`ChatState`]); the delivery
//! outcome of a step ([`ChatStepKind::outcome`]) gives the delivery's.

use crate::authored::DeliveryRecord;
use crate::{BlobHash, DeliveryOutcome};
use serde::{Deserialize, Serialize};

/// What a delivery through the browser extension carries besides its text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChatTurn {
    /// The web chat, by the extension's name for it.
    pub provider: String,
    /// The conversation it replies in; none starts a new one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conversation: Option<String>,
    /// The provider's project a new conversation starts in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// The model as the provider's menu names it; none keeps the page's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The reasoning effort as the provider's menu names it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    /// Send the turn; otherwise the extension fills the composer and stops.
    pub submit: bool,
    /// Nothing is handed out before the operator allows it.
    pub needs_approval: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<ChatAttachment>,
}

/// A file a turn sends before its text, as a blob in the archive.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChatAttachment {
    pub blob: BlobHash,
    pub name: String,
    pub media_type: String,
    pub size: u64,
}

/// The originating claim request distinguishes successive runs by one profile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChatClaim {
    pub by: String,
    pub generation: String,
}

/// The document and provider account checked at the end of preparation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChatBinding {
    pub tab: u64,
    pub document: String,
    pub scope: String,
}

stored_names! {
    /// Why the extension stopped before it submitted anything.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum ChatFailure {
        ProviderWarning => "provider_warning",
        RateLimited => "rate_limited",
        SafetyLocked => "safety_locked",
        AuthChallenge => "auth_challenge",
        CapabilityMismatch => "capability_mismatch",
        ProviderDrift => "provider_drift",
        NetworkError => "network_error",
        Failed => "failed",
    }
}

impl ChatFailure {
    /// `blocked` when the provider stopped the turn, `failed` otherwise.
    fn status(self) -> ChatStatus {
        match self {
            Self::RateLimited
            | Self::AuthChallenge
            | Self::SafetyLocked
            | Self::ProviderWarning => ChatStatus::Blocked,
            Self::Failed | Self::NetworkError | Self::CapabilityMismatch | Self::ProviderDrift => {
                ChatStatus::Failed
            }
        }
    }
}

/// Only BeginSubmit spends permission. A confirmation carries the actual
/// capture coordinate, even if it arrives after the worker lost its reply.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "outcome", rename_all = "snake_case", deny_unknown_fields)]
pub enum ChatUpdate {
    Renew {},
    BeginSubmit {
        binding: ChatBinding,
    },
    Drafted {
        url: String,
        model: Option<String>,
        effort: Option<String>,
        project: Option<String>,
        attachment_count: u64,
    },
    FailedBeforeTransfer {
        reason: ChatFailure,
        detail: String,
    },
    OutcomeUnknown {
        detail: String,
    },
    Submitted {
        binding: ChatBinding,
        conversation: String,
        turn: String,
        capture: Box<crate::capture_log::Receipt>,
        evidence: serde_json::Value,
    },
}

/// How long an extension's claim on a turn lasts, in milliseconds.
pub const CHAT_CLAIM_MS: i64 = 180_000;

/// What one delivery event says of a web-chat turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChatStep {
    pub step: ChatStepKind,
    /// The extension instance, or who answered a held turn.
    pub by: String,
    /// Only with `refused`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<ChatFailure>,
    /// What the extension reported of the drafted or sent turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt: Option<serde_json::Value>,
}

stored_names! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum ChatStepKind {
        Approved => "approved",
        Declined => "declined",
        /// The operator released a turn refused before submission.
        Resumed => "resumed",
        Claimed => "claimed",
        Renewed => "renewed",
        /// The one permission to submit was spent.
        BeginSubmit => "begin_submit",
        /// The extension stopped before submitting; [`ChatStep::failure`]
        /// says why.
        Refused => "refused",
        Drafted => "drafted",
        Submitted => "submitted",
        OutcomeUnknown => "outcome_unknown",
    }
}

impl ChatStepKind {
    /// What the step says of the hand-over. From `begin_submit` on the turn
    /// may have reached the provider, so its delivery is `unknown` until a
    /// capture proves it. A refused turn is not `not_sent`: the operator can
    /// still release it.
    pub const fn outcome(self) -> DeliveryOutcome {
        match self {
            Self::Approved | Self::Resumed | Self::Claimed | Self::Renewed | Self::Refused => {
                DeliveryOutcome::Progress
            }
            Self::Declined => DeliveryOutcome::NotSent,
            Self::BeginSubmit | Self::OutcomeUnknown => DeliveryOutcome::Unknown,
            Self::Drafted | Self::Submitted => DeliveryOutcome::Delivered,
        }
    }

    /// Whether the step is the holder's: it renews an unexpired claim.
    pub const fn holds_claim(self) -> bool {
        matches!(self, Self::Claimed | Self::Renewed | Self::BeginSubmit)
    }
}

stored_names! {
    /// Where a web-chat turn stands.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum ChatStatus {
        AwaitingApproval => "awaiting_approval",
        Queued => "queued",
        Claimed => "claimed",
        Drafted => "drafted",
        Submitted => "submitted",
        OutcomeUnknown => "outcome_unknown",
        Blocked => "blocked",
        Failed => "failed",
        Cancelled => "cancelled",
    }
}

impl ChatStatus {
    pub const fn finished(self) -> bool {
        matches!(
            self,
            Self::Drafted | Self::Submitted | Self::Failed | Self::Cancelled
        )
    }
}

/// Where a turn stands after its steps so far. The same constant-space fold
/// serves a record's events and the ordered SQL aggregate; the writer checks
/// a claim's generation before it appends a step.
pub struct ChatState<S> {
    status: ChatStatus,
    claim: Option<(S, i64)>,
    sending_by: Option<S>,
}

impl<S: Clone + Eq> ChatState<S> {
    pub fn new(needs_approval: bool) -> Self {
        Self {
            status: if needs_approval {
                ChatStatus::AwaitingApproval
            } else {
                ChatStatus::Queued
            },
            claim: None,
            sending_by: None,
        }
    }

    pub fn observe(&mut self, step: ChatStepKind, failure: Option<ChatFailure>, by: S, at: i64) {
        use ChatStepKind as K;
        let expires = at.saturating_add(CHAT_CLAIM_MS);
        match step {
            K::Approved => self.status = ChatStatus::Queued,
            K::Resumed
                if self.sending_by.is_none()
                    && matches!(self.status, ChatStatus::Blocked | ChatStatus::Failed) =>
            {
                self.status = ChatStatus::Queued;
            }
            K::Claimed
                if self.sending_by.is_none()
                    && matches!(self.status, ChatStatus::Queued | ChatStatus::Claimed) =>
            {
                self.status = ChatStatus::Claimed;
                self.claim = Some((by, expires));
            }
            K::Resumed | K::Claimed => {}
            K::Renewed | K::BeginSubmit => {
                if self.status == ChatStatus::Claimed
                    && let Some((holder, until)) = &mut self.claim
                    && by == *holder
                    && at <= *until
                {
                    if step == K::BeginSubmit {
                        self.sending_by.get_or_insert_with(|| holder.clone());
                    }
                    *until = expires;
                }
            }
            K::Declined => self.end(ChatStatus::Cancelled),
            K::Drafted => self.end(ChatStatus::Drafted),
            K::Submitted => self.end(ChatStatus::Submitted),
            K::OutcomeUnknown => self.end(ChatStatus::OutcomeUnknown),
            K::Refused => self.end(failure.unwrap_or(ChatFailure::Failed).status()),
        }
    }

    fn end(&mut self, status: ChatStatus) {
        self.status = status;
        self.claim = None;
    }

    /// Where it stands at `now`, and the instance holding an unexpired claim.
    pub fn status(&self, now: i64) -> (ChatStatus, Option<S>) {
        match (self.status, &self.claim) {
            (ChatStatus::Claimed, Some((by, until))) if *until >= now => {
                (self.status, Some(by.clone()))
            }
            (ChatStatus::Claimed, _) if self.sending_by.is_some() => {
                (ChatStatus::OutcomeUnknown, None)
            }
            (ChatStatus::Claimed, _) => (ChatStatus::Queued, None),
            _ => (self.status, None),
        }
    }
}

/// A delivery's events that are steps of a web-chat turn, in order.
impl DeliveryRecord {
    pub fn chat_steps(
        &self,
    ) -> impl DoubleEndedIterator<Item = (&crate::authored::DeliveryEvent, &ChatStep)> {
        self.events
            .iter()
            .filter_map(|event| Some((event, event.facts.chat.as_deref()?)))
    }

    fn chat_state(&self) -> ChatState<&str> {
        let needs_approval = (self.prepared.chat.as_ref()).is_some_and(|turn| turn.needs_approval);
        let mut state = ChatState::new(needs_approval);
        for (event, step) in self.chat_steps() {
            state.observe(
                step.step,
                step.failure,
                step.by.as_str(),
                event.at.unix_ms(),
            );
        }
        state
    }

    /// Where the web-chat turn it carries stands at `now`, and the extension
    /// instance holding an unexpired claim.
    pub fn chat_status(&self, now: i64) -> (ChatStatus, Option<&str>) {
        self.chat_state().status(now)
    }

    /// The event that spent the permission to submit.
    pub fn began_submission(&self) -> Option<&crate::authored::DeliveryEvent> {
        self.chat_steps()
            .find(|(_, step)| step.step == ChatStepKind::BeginSubmit)
            .map(|(event, _)| event)
    }

    /// Whether the web-chat turn waits for the operator at `now`: held for
    /// approval, or refused before anything was submitted.
    pub fn awaits_answer(&self, now: i64) -> bool {
        match self.chat_status(now).0 {
            ChatStatus::AwaitingApproval => true,
            ChatStatus::Blocked | ChatStatus::Failed => self.began_submission().is_none(),
            _ => false,
        }
    }

    /// Why a fresh answer cannot be applied to a turn that is not waiting.
    pub fn answer_conflict(&self) -> String {
        let id = &self.id;
        let answer = self.chat_steps().rev().find_map(|(_, step)| {
            let answer = match step.step {
                ChatStepKind::Approved => "allowed",
                ChatStepKind::Resumed => "released",
                ChatStepKind::Declined => "denied",
                _ => return None,
            };
            Some((answer, &step.by))
        });
        match answer {
            Some((answer, by)) => {
                format!("already_answered: the held turn {id} was {answer} by {by}")
            }
            None => format!("the web chat turn {id} is not held for an answer"),
        }
    }
}

#[cfg(test)]
mod tests;
