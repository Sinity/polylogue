//! Immutable authored effects prepared against one confirmed view. Resolution
//! belongs to the store; transport, replay and bundles carry these same values.
use crate::user::{
    ChatAction, ChatEvent, Delivery, ImportJob, ImportJobEvent, UserOutcome, UserRequest,
};
use crate::{Author, DeliveryOutcome, Timestamp};
use serde::{Deserialize, Serialize};

stored_names! {
    /// Whether an action may run here. Actions restored from another archive keep
    /// their state but never run: the receiving host computes this, never a bundle.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum RunsHere {
        Live => "live",
        Historical => "historical",
    }
}

/// Computed from the local bundle ingress and authenticated importing channel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImportAttribution {
    /// The receiving machine, computed by the import boundary.
    pub machine: String,
    pub input: String,
    pub chain: i64,
    pub actor: Author,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PreparedRequest {
    pub request: UserRequest,
    pub outcome: UserOutcome,
    pub effect: AuthoredEffect,
}

/// A request may insert several linked records; empty effects still preserve
/// an entity-deduplicated request's identity and original outcome.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AuthoredEffect {
    pub annotations: Vec<crate::annotation::AnnotationFact>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notice_checkpoints: Vec<crate::notice::Checkpoint>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notice_events: Vec<crate::notice::EventRecord>,
    pub alternates: crate::AlternateEffect,
    pub saved_rows: Vec<SavedResult>,
    pub deliveries: Vec<DeliveryChange>,
    pub chats: Vec<ChatChange>,
    pub import_jobs: Vec<ImportJobChange>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SavedResult {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub query: String,
    pub ran_at: Timestamp,
    pub read_position: String,
    pub rows_json: String,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DeliveryEvent {
    pub request: String,
    pub at: Timestamp,
    #[serde(flatten)]
    pub facts: DeliveryFacts,
}
/// What one event says happened to a delivery: its outcome, the channel
/// that handed it over (none for evidence such as `in_conversation`, and
/// where an event recorded before channels were typed did not say), why it
/// was not sent (only with `not_sent`; none where an event recorded before
/// reasons were typed did not say), and a note for people that nothing
/// reads back.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DeliveryFacts {
    pub outcome: DeliveryOutcome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel: Option<crate::live::channel::Channel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<crate::delivery::NotSentReason>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}
impl DeliveryFacts {
    /// An outcome handed over (or seen) through `channel`, with a note.
    pub fn new(
        outcome: DeliveryOutcome,
        channel: Option<crate::live::channel::Channel>,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            outcome,
            channel,
            reason: None,
            detail: Some(detail.into()),
        }
    }
    /// `not_sent`, for `reason`, on `channel` when one took it.
    pub fn not_sent(
        reason: crate::delivery::NotSentReason,
        channel: Option<crate::live::channel::Channel>,
    ) -> Self {
        Self {
            outcome: DeliveryOutcome::NotSent,
            channel,
            reason: Some(reason),
            detail: None,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DeliveryRecord {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signal: Option<crate::notice::Metadata>,
    pub id: String,
    pub prepared: Delivery,
    pub at: Timestamp,
    pub events: Vec<DeliveryEvent>,
}

impl DeliveryRecord {
    pub fn deciding_event(&self) -> Option<&DeliveryEvent> {
        crate::delivery::deciding_event(&self.events)
    }

    pub fn outcome(&self) -> Option<DeliveryOutcome> {
        self.deciding_event().map(|event| event.facts.outcome)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DeliveryChange {
    pub delivery: DeliveryRecord,
    pub added_events: Vec<DeliveryEvent>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ChatChange {
    pub action: ChatAction,
    pub added_events: Vec<ChatEvent>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImportJobChange {
    pub job: ImportJob,
    pub added_events: Vec<ImportJobEvent>,
}
