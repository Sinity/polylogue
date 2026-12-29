//! Immutable authored effects prepared against one confirmed view. Resolution
//! belongs to the store; transport, replay and bundles carry these same values.
use crate::user::{Delivery, ImportJob, ImportJobEvent, UserOutcome, UserRequest};
use crate::{Author, BlobHash, DeliveryOutcome, Timestamp};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
    /// Always empty. Stored receipts are digests of this encoding, from when
    /// web-chat turns had a record of their own.
    #[serde(default)]
    pub chats: [(); 0],
    pub import_jobs: Vec<ImportJobChange>,
    /// The line owner's exact accepted child receipts. Only a ResolveLine
    /// carries these portable associations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line_receipts: Option<LineStepDigests>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LineStepDigests {
    /// Digests of complete prepared requests by one-based step ordinal.
    pub steps: BTreeMap<u32, BlobHash>,
}

/// The accepted line position of one authored step, supplied by the
/// trusted line executor. The writer independently verifies its owner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LineStep {
    pub line: String,
    pub ordinal: u32,
}

impl LineStep {
    pub fn id_for(line: &str, ordinal: u32) -> String {
        format!("{line}-{ordinal}")
    }

    pub fn request_id(&self) -> String {
        Self::id_for(&self.line, self.ordinal)
    }

    pub fn of_id(id: &str) -> Option<Self> {
        let (line, ordinal) = id.rsplit_once('-')?;
        let step = Self {
            line: line.into(),
            ordinal: ordinal.parse().ok()?,
        };
        (step.ordinal != 0 && step.request_id() == id).then_some(step)
    }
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
    /// Of a table made outside; its `query` is then empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<crate::saved_result::Origin>,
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
/// reasons were typed did not say), and an optional detail. Tracking events encode the native transcript
/// boundary there. Other details are explanatory text only.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DeliveryFacts {
    pub outcome: DeliveryOutcome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel: Option<crate::live::channel::Channel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<crate::delivery::NotSentReason>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// The step of a web-chat turn it records.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat: Option<Box<crate::chat::ChatStep>>,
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
            chat: None,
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
            chat: None,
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

    /// The channel it was routed to last, or was accepted for. None for a
    /// held message, which is routed to no channel.
    pub fn route(&self) -> Option<crate::live::channel::Channel> {
        self.routed()
            .map_or(self.prepared.channel, |event| event.facts.channel)
    }

    fn routed(&self) -> Option<&DeliveryEvent> {
        self.events
            .iter()
            .rev()
            .find(|event| event.facts.outcome == DeliveryOutcome::Routed)
    }

    /// Whether this message was routed last to no channel: it waits until its
    /// session's live state is settled. The channel it was accepted for says
    /// how far it may go then: `resume` to an ended session too, `inbox` to
    /// an idle one, and none only to the hook of a running one.
    pub fn was_held(&self) -> bool {
        self.routed()
            .is_some_and(|event| event.facts.channel.is_none())
    }

    pub fn held(&self) -> bool {
        self.deciding_event().is_none() && self.was_held()
    }
}

// What one request changed of a record: the record as it was made, and the
// events this request added. Changes stored before 2027 repeat in the
// record's `events` every event it held by then.

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DeliveryChange {
    pub delivery: DeliveryRecord,
    pub added_events: Vec<DeliveryEvent>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImportJobChange {
    pub job: ImportJob,
    pub added_events: Vec<ImportJobEvent>,
}
