//! Authored request payloads and their portable values. Storage and the
//! clock that creates a request belong to the caller.

use crate::{BlobHash, DeliveryOutcome, Timestamp, authorship::Authorship};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

/// Trusted host and wall-clock inputs captured by the binary. Authored writes
/// receive one timestamp from this handle; storage never samples another clock.
#[derive(Debug, Clone)]
pub struct RequestMetadata {
    machine: String,
    clock: crate::WallClock,
}
impl RequestMetadata {
    pub fn new(machine: String, clock: crate::WallClock) -> Self {
        Self { machine, clock }
    }
    pub fn request(&self, id: String, write: UserWrite, authorship: Authorship) -> UserRequest {
        UserRequest {
            id,
            machine: self.machine.clone(),
            authorship,
            at: self.clock.now().into(),
            write,
        }
    }
    pub fn now(&self) -> crate::Timestamp {
        self.clock.now().into()
    }
    pub fn machine(&self) -> &str {
        &self.machine
    }
}

/// Accepted inputs for the line. Each occurrence keeps its evidence at the
/// same ordinal as its reference. Only the declared native paths may refresh.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LineSelection {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<crate::RunId>,
    pub binding: crate::query_objects::ExecutionBinding,
    /// The output description and fixed cells, including empty schemas.
    pub relation: Option<LineRelation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_fields: Option<Vec<String>>,
    pub matches: Option<LineMatches>,
}

/// The accepted output in saved-body order. Compiler and presentation
/// declarations are opaque here. Occurrences, keys and hits are indexed
/// together, including when native cells can be read by key later.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LineRelation {
    pub unit: String,
    pub shape: String,
    pub columns: Value,
    pub rows: Vec<Value>,
    pub query: String,
    pub now: Timestamp,
    pub read_position: Value,
    pub definitions: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ranked: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incomplete: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identities: Option<Vec<Vec<Value>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub match_columns: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matches: Option<Vec<LineMatch>>,
    pub output_metadata: crate::saved_result::OutputMetadata,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "line_hits"
    )]
    pub hits: BTreeMap<usize, crate::Reference>,
}

// Internally tagged UserWrite buffers keys as strings. Decode JSON object
// keys through the JSON deserializer so ordinals remain numeric.
fn line_hits<'de, D: serde::Deserializer<'de>>(
    input: D,
) -> Result<BTreeMap<usize, crate::Reference>, D::Error> {
    serde_json::from_value(Value::deserialize(input)?).map_err(serde::de::Error::custom)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LineMatches {
    pub rows: Vec<LineMatch>,
    pub columns: Value,
    pub schema: Option<query_language::catalog::OutputSchema>,
}

/// The matches relation declares a parent address before the match,
/// position, step and any projected child fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct LineMatch {
    pub parent: String,
    #[serde(flatten)]
    pub cells: serde_json::Map<String, Value>,
}

impl LineSelection {
    /// A mark names one original ordinal. Equal targets may occur more
    /// than once, but the same mark cannot be submitted twice.
    pub fn choose(
        &mut self,
        targets: &[crate::Reference],
        ordinals: &[usize],
        named: &[crate::Reference],
    ) -> Option<()> {
        let relation = self.relation.as_mut()?;
        let mut seen = BTreeSet::new();
        if ordinals.len() != named.len()
            || ordinals
                .iter()
                .zip(named)
                .any(|(&index, target)| targets.get(index) != Some(target) || !seen.insert(index))
            || (!relation.rows.is_empty() && relation.rows.len() != targets.len())
            || relation
                .identities
                .as_ref()
                .is_some_and(|keys| keys.len() != targets.len())
        {
            return None;
        }
        if !relation.rows.is_empty() {
            relation.rows = ordinals
                .iter()
                .map(|&index| relation.rows[index].take())
                .collect();
        }
        if let Some(keys) = &mut relation.identities {
            *keys = ordinals
                .iter()
                .map(|&index| std::mem::take(&mut keys[index]))
                .collect();
        }
        relation.hits = ordinals
            .iter()
            .enumerate()
            .filter_map(|(chosen, index)| relation.hits.remove(index).map(|hit| (chosen, hit)))
            .collect();
        // Only an unstaged native question produces a separate match
        // table. Its parent address is unique before narrowing.
        if let Some(matches) = &mut self.matches {
            let parent = |target: &crate::Reference| match target {
                // The matches relation identifies the particular annotation
                // fact, while its read address also names the family.
                crate::Reference::Annotation(crate::RevisionReference {
                    revision: Some(id),
                    ..
                }) => crate::Reference::Annotation(crate::RevisionReference {
                    root: id.clone(),
                    revision: None,
                })
                .to_string(),
                _ => target.to_string(),
            };
            let mut parents: BTreeMap<_, Vec<_>> = named
                .iter()
                .map(|target| (parent(target), Vec::new()))
                .collect();
            for row in std::mem::take(&mut matches.rows) {
                if let Some(group) = parents.get_mut(&row.parent) {
                    group.push(row);
                }
            }
            matches.rows = named
                .iter()
                .flat_map(|target| parents.remove(&parent(target)).unwrap_or_default())
                .collect();
        }
        Some(())
    }
}

/// One Save step's accepted rows and optional named query and watch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Save {
    pub name: Option<String>,
    pub query: String,
    pub denominator: Option<String>,
    pub rows_json: String,
    pub read_position: String,
    pub watch: Option<SaveWatch>,
    pub outcomes: Option<SaveReport>,
}
/// The exact objects the accepting Save wrote or reused.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SaveReport {
    pub request: String,
    pub saved: Option<SavedPart>,
    pub saved_rows: crate::saved_queries::SavedResultSummary,
    pub watch: Option<WatchPart>,
    pub repeat: bool,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SavedPart {
    /// The actual accepted annotation revision, including a reused revision.
    pub id: String,
    pub name: String,
    pub revision: u32,
    pub new_revision: bool,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WatchPart {
    /// The actual accepted annotation revision, including a reused rule.
    pub id: String,
    pub name: String,
    pub new_rule: bool,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SaveWatch {
    pub hold: Option<String>,
    pub notify: bool,
}

/// One reader's displayed position in a target, using the captured change position.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SeenMark {
    pub target: String,
    pub item: Option<String>,
    pub at: crate::ReadPosition,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "write", rename_all = "snake_case", deny_unknown_fields)]
pub enum UserWrite {
    /// Advances only this computed author's displayed positions.
    MarkSeen {
        marks: Vec<SeenMark>,
    },
    /// Names and keeps one accepted selection in one transaction.
    Save(Box<Save>),
    /// A line's accepted intent and fixed population, shared by every step and retry.
    ResolveLine {
        request: serde_json::Value,
        /// The calling session the transport bound `self` to; the same
        /// request from another session is another line.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session: Option<String>,
        resolved: Option<Vec<crate::Reference>>,
        retained: Option<Box<LineSelection>>,
    },
    /// A trusted daemon checkpoint with its immutable signal pending_delivery and receipts.
    NoticeCommit(Box<crate::notice::Commit>),
    Alternate {
        alternate: crate::NewAlternate,
    },
    Assert {
        annotations: Vec<crate::annotation::NewAnnotation>,
    },
    AssertQuery {
        query: String,
        annotation: crate::annotation::NewAnnotation,
        resolved: Vec<crate::Reference>,
    },
    ReviseAnnotations {
        #[serde(with = "crate::reference::annotation_revisions")]
        #[schemars(with = "Vec<crate::Reference>")]
        bases: Vec<crate::RevisionReference>,
        patch: crate::annotation::AnnotationPatch,
        /// One patch per base, in the order of `bases`, in place of `patch`:
        /// a working copy's check-in revises each block with its own text.
        /// Each family still gets one revision, and a stale base is refused
        /// alone.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        patches: Vec<crate::annotation::AnnotationPatch>,
        /// New statements in the same edit, numbered before revisions so
        /// their references remain stable when a stale revision is skipped.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        additions: Vec<crate::annotation::NewAnnotation>,
    },
    WithdrawAnnotations {
        targets: Vec<crate::Reference>,
        reason: Option<String>,
    },
    /// Text queued for a recipient before it is handed over (a message in
    /// the mailbox, an act about to be sent), with its exact text.
    Deliver(Delivery),
    /// Context a hook has written to its harness (a brief, an advisory),
    /// recorded with its `delivered` outcome in one write.
    Delivered(Delivery),
    /// What happened to a prepared delivery.
    DeliveryEvent {
        delivery: String,
        outcome: DeliveryOutcome,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        channel: Option<crate::live::channel::Channel>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<crate::delivery::NotSentReason>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
    SetSetting {
        key: String,
        value: String,
        /// `None` for an archive-wide key, otherwise this machine.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        machine: Option<String>,
    },
    /// A chat action the operator queued; a resent request finds the
    /// action it made.
    ChatEnqueue(NewChatAction),
    /// The extension instance `by` takes the oldest queued chat action;
    /// `NotFound` when none is queued or another is out.
    ChatClaim {
        by: String,
    },
    ChatUpdate {
        action: String,
        claim: ChatClaim,
        update: Box<ChatUpdate>,
    },
    /// Immutable inputs of earlier authored requests. Their canonical hashes
    /// include the supplied phase. Never admitted as new reports.
    #[serde(rename = "chat_report")]
    HistoricalChatReport {
        action: String,
        by: String,
        outcome: String,
        phase: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        receipt: Option<serde_json::Value>,
    },
    /// The operator approves or declines a held submit.
    ChatDecide {
        action: String,
        approve: bool,
        by: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
    /// Resolve a conversation's held turn when first accepting the answer.
    ChatDecideConversation {
        session: crate::SessionId,
        provider: String,
        approve: bool,
        by: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
    /// The operator starts an import job; the provider's job that has not
    /// ended is found instead of a second one.
    ImportJobStart(NewImportJob),
    /// The extension instance `by` takes the job it holds or the oldest
    /// waiting one; `NotFound` when there is none.
    ImportJobClaim {
        by: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        deferred: Vec<String>,
    },
    /// What the instance holding an import job's claim reports.
    ImportJobReport {
        job: String,
        by: String,
        report: ImportJobReport,
    },
    /// The operator stops an import job.
    ImportJobCancel {
        job: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Delivery {
    pub recipient_kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipient_id: Option<String>,
    pub sender: crate::DeliverySender,
    pub event: crate::DeliveryEvent,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    pub text: String,
    pub refs: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub left_out: Vec<LeftOut>,
    /// The read position the content was prepared from: its `authored`
    /// commit is what the recipient's next brief counts notes as already
    /// seen through. Absent where it was not recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_position: Option<crate::ReadPosition>,
    /// The channel an act chose for it when it was accepted; none for a
    /// delivery refused before any channel took it, and for context a hook
    /// wrote itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel: Option<crate::live::channel::Channel>,
    /// The act a `control` delivery carries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control: Option<crate::delivery::Control>,
}

/// A reference or section a delivery did not include, and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct LeftOut {
    pub item: String,
    pub reason: String,
}

impl UserWrite {
    /// One event on the delivery `delivery`.
    pub fn delivery_event(
        delivery: impl Into<String>,
        facts: crate::authored::DeliveryFacts,
    ) -> Self {
        let crate::authored::DeliveryFacts {
            outcome,
            channel,
            reason,
            detail,
        } = facts;
        Self::DeliveryEvent {
            delivery: delivery.into(),
            outcome,
            channel,
            reason,
            detail,
        }
    }

    /// The caller's content, without data resolved when the write runs.
    pub fn intent(&self) -> Self {
        let mut intent = match self {
            Self::ResolveLine {
                request, session, ..
            } => Self::ResolveLine {
                request: request.clone(),
                session: session.clone(),
                resolved: None,
                retained: None,
            },
            Self::Save(save) => Self::Save(Box::new(Save {
                name: save.name.clone(),
                query: save.query.clone(),
                denominator: save.denominator.clone(),
                rows_json: String::new(),
                read_position: String::new(),
                watch: save.watch.clone(),
                outcomes: None,
            })),
            Self::Deliver(delivery) | Self::Delivered(delivery) => {
                let mut delivery = delivery.clone();
                delivery.read_position = None;
                if matches!(self, Self::Deliver(_)) {
                    Self::Deliver(delivery)
                } else {
                    Self::Delivered(delivery)
                }
            }
            _ => self.clone(),
        };
        if let Self::AssertQuery { resolved, .. } = &mut intent {
            resolved.clear();
        }
        intent
    }
}

/// What a user write created, or found already created by the same
/// request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct UserOutcome {
    /// The note, delivery or setting row the request wrote.
    pub id: String,
    /// The request had already been written; nothing changed.
    pub repeat: bool,
}

/// A bulk annotation retains the exact resolved target population count.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AssertQueryOutcome {
    /// Absent when every row was already tagged and the step changed no tags.
    pub id: Option<String>,
    pub repeat: bool,
    pub targets: usize,
    /// Revisions in the accepting request's recorded effects.
    pub written: usize,
    /// Human reference spellings for targets skipped by the original request.
    pub already: Vec<String>,
}
impl AssertQueryOutcome {
    pub fn new(
        outcome: UserOutcome,
        targets: usize,
        written: usize,
        already: Vec<crate::Reference>,
    ) -> Self {
        Self {
            id: Some(outcome.id),
            repeat: outcome.repeat,
            targets,
            written,
            already: already.iter().map(ToString::to_string).collect(),
        }
    }
    pub fn all_tagged(already: Vec<crate::Reference>) -> Self {
        Self {
            id: None,
            repeat: false,
            targets: already.len(),
            written: 0,
            already: already.iter().map(ToString::to_string).collect(),
        }
    }
}

/// An `edit` over several rows: one revision per family. A row whose base
/// was no longer current is refused alone, naming the current revisions;
/// the other rows commit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReviseOutcome {
    pub id: String,
    pub repeat: bool,
    /// Revisions the request created.
    pub written: usize,
    /// Selected rows that were not revised because their base was stale.
    pub refused: Vec<StaleBase>,
}

/// A selected revision that is no longer current, and what is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StaleBase {
    pub reference: String,
    pub current: Vec<String>,
}

/// One user write with the request that carries it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UserRequest<W = UserWrite> {
    pub id: String,
    pub machine: String,
    pub authorship: Authorship,
    pub at: Timestamp,
    pub write: W,
}

/// In-flight commands. Only the resolved UserWrite is serializable.
pub enum StepWrite {
    Ready(UserWrite),
    Append(crate::page::Append),
}

impl From<UserWrite> for StepWrite {
    fn from(write: UserWrite) -> Self {
        Self::Ready(write)
    }
}

impl<W> UserRequest<W> {
    pub fn map_write<T>(self, f: impl FnOnce(W) -> T) -> UserRequest<T> {
        UserRequest {
            id: self.id,
            machine: self.machine,
            authorship: self.authorship,
            at: self.at,
            write: f(self.write),
        }
    }
}

/// A new chat action, as the writer stores it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct NewChatAction {
    pub id: String,
    /// The request's idempotency key: a resent request is the same action.
    pub request_key: String,
    /// BLAKE3 of the request's JSON.
    pub request_hash: BlobHash,
    pub request: serde_json::Value,
    pub stage_only: bool,
    pub needs_approval: bool,
    pub attachments: Vec<ChatAttachment>,
}

/// A file attached to a chat action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ChatAttachment {
    pub id: String,
    pub blob: BlobHash,
    pub name: String,
    pub media_type: String,
    pub size: u64,
}

/// A new import job, as the writer stores it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct NewImportJob {
    pub id: String,
    /// The web chat, by the extension's name for it.
    pub provider: String,
    /// Only conversations the provider changed at or after this time (ms).
    pub since: Option<i64>,
}

/// Conversations a job has handled so far.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct ImportJobCounts {
    /// Listed by the provider.
    pub listed: u64,
    /// Captured and stored.
    pub captured: u64,
    /// Already in the archive as the provider has them.
    pub unchanged: u64,
    /// Could not be captured.
    pub failed: u64,
}

/// Only the browser holding a new claim receives its generation and the
/// result of the first accepted listing. A profile is not a provider identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImportClaim {
    pub generation: String,
    pub binding: ImportBinding,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ImportBinding {
    Unbound,
    Provider {
        scope: String,
    },
    Local {
        by: String,
    },
    /// Work predating scope evidence cannot be attributed retrospectively.
    Unknown,
}

/// An authored report. Preserve accepted request hashes, including any
/// historical cursor. Live requests must name a generation and omit it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImportJobReport {
    /// `verified`, `progress`, `paused`, `finished`, `incomplete` or `failed`.
    pub kind: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub generation: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    #[serde(rename = "position", default, skip_serializing_if = "Option::is_none")]
    pub historical_position: Option<String>,
    pub counts: ImportJobCounts,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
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

crate::stored_names! {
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

/// How long an extension's chat claim lasts, in milliseconds.
pub const CHAT_CLAIM_MS: i64 = 180_000;
/// One thing that happened to a chat action.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ChatEvent {
    pub request: String,
    pub at: i64,
    pub kind: String,
    pub phase: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt: Option<serde_json::Value>,
}

crate::stored_names! {
    /// Where a chat action stands.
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
    pub fn finished(self) -> bool {
        matches!(
            self,
            Self::Drafted | Self::Submitted | Self::Failed | Self::Cancelled
        )
    }
}

crate::stored_names! {
    /// What a chat action event records, besides a [`ChatFailure`], whose
    /// name is the event's kind. The writer, the fold, its SQL aggregate and
    /// the views read these names and no others.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum ChatEventKind {
        /// Queued needing the operator's approval.
        AwaitingApproval => "awaiting_approval",
        /// Queued for the extension.
        Queued => "queued",
        Approved => "approved",
        Declined => "declined",
        /// The operator released an action blocked before submission.
        Resumed => "resumed",
        Claimed => "claimed",
        Renew => "renew",
        /// Archived inputs only: an older extension's renewal, which with
        /// phase `sending` began submission.
        Progress => "progress",
        BeginSubmit => "begin_submit",
        Drafted => "drafted",
        Submitted => "submitted",
        OutcomeUnknown => "outcome_unknown",
    }
}

impl ChatEventKind {
    /// Whether the event is the holder's: it renews an unexpired claim.
    pub fn holds_claim(self) -> bool {
        matches!(
            self,
            Self::Claimed | Self::Renew | Self::Progress | Self::BeginSubmit
        )
    }

    /// Whether the event spent permission to submit.
    pub fn began_submission(self, phase: &str) -> bool {
        self == Self::BeginSubmit || (self == Self::Progress && phase == "sending")
    }

    /// Whether the event is an operator's answer.
    pub fn is_answer(self) -> bool {
        matches!(self, Self::Approved | Self::Declined | Self::Resumed)
    }
}

/// Terminal and uncertain outcomes in the retained event history.
pub fn chat_outcome(kind: &str) -> Option<ChatStatus> {
    Some(match ChatEventKind::from_name(kind) {
        Some(ChatEventKind::Drafted) => ChatStatus::Drafted,
        Some(ChatEventKind::Submitted) => ChatStatus::Submitted,
        Some(ChatEventKind::OutcomeUnknown) => ChatStatus::OutcomeUnknown,
        Some(_) => return None,
        None => match ChatFailure::from_name(kind)? {
            ChatFailure::RateLimited
            | ChatFailure::AuthChallenge
            | ChatFailure::SafetyLocked
            | ChatFailure::ProviderWarning => ChatStatus::Blocked,
            ChatFailure::Failed
            | ChatFailure::NetworkError
            | ChatFailure::CapabilityMismatch
            | ChatFailure::ProviderDrift => ChatStatus::Failed,
        },
    })
}

/// A stored chat action with everything that happened to it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ChatAction {
    pub id: String,
    pub request_key: String,
    pub request_hash: BlobHash,
    pub request: serde_json::Value,
    pub stage_only: bool,
    pub needs_approval: bool,
    pub created_at: i64,
    pub execution: crate::authored::RunsHere,
    pub attachments: Vec<ChatAttachment>,
    pub events: Vec<ChatEvent>,
}

impl ChatAction {
    /// Why a fresh decision cannot be applied to a turn that is no longer held.
    pub fn answer_conflict(&self) -> String {
        let id = &self.id;
        let Some(event) = self
            .events
            .iter()
            .rev()
            .find(|e| ChatEventKind::from_name(&e.kind).is_some_and(ChatEventKind::is_answer))
        else {
            return format!("the chat action {id} is not held for an answer");
        };
        let decision = match event.kind.as_str() {
            "approved" => "allowed",
            "resumed" => "released",
            _ => "denied",
        };
        let by = event.by.as_deref().unwrap_or("someone");
        format!("already_answered: the held turn {id} was {decision} by {by}")
    }

    /// The state at `now`, and the instance holding an unexpired claim.
    pub fn status(&self, now: i64) -> (ChatStatus, Option<&str>) {
        chat_state(self.needs_approval, &self.events).status(now)
    }

    /// The instance that started sending may still confirm the outcome, without
    /// renewing its claim.
    pub fn unconfirmed_submitter(&self, now: i64) -> Option<&str> {
        let state = chat_state(self.needs_approval, &self.events);
        (state.status(now).0 == ChatStatus::OutcomeUnknown)
            .then_some(state.sending_by)
            .flatten()
    }
}

/// The same constant-space fold serves history and ordered SQL aggregates.
/// The writer checks generations before appending live facts. A historical
/// sending phase also spends permission, even if later progress changed it.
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

    pub fn observe(&mut self, kind: &str, phase: &str, by: Option<S>, at: i64) {
        use ChatEventKind as K;
        let expires = at.saturating_add(CHAT_CLAIM_MS);
        let Some(named) = K::from_name(kind) else {
            if let Some(next) = chat_outcome(kind) {
                self.status = next;
                self.claim = None;
            }
            return;
        };
        match named {
            K::Approved => self.status = ChatStatus::Queued,
            // The operator releases an action refused before submission,
            // blocked or final. Approval stays in its history.
            K::Resumed
                if self.sending_by.is_none()
                    && matches!(self.status, ChatStatus::Blocked | ChatStatus::Failed) =>
            {
                self.status = ChatStatus::Queued;
            }
            K::Declined => self.status = ChatStatus::Cancelled,
            K::Claimed
                if self.sending_by.is_none()
                    && matches!(self.status, ChatStatus::Queued | ChatStatus::Claimed) =>
            {
                self.status = ChatStatus::Claimed;
                self.claim = by.map(|by| (by, expires));
            }
            K::Renew | K::Progress | K::BeginSubmit => {
                if self.status == ChatStatus::Claimed
                    && let Some((holder, until)) = &mut self.claim
                    && by.as_ref() == Some(&*holder)
                    && at <= *until
                {
                    if named.began_submission(phase) {
                        self.sending_by.get_or_insert_with(|| holder.clone());
                    }
                    *until = expires;
                }
            }
            K::Drafted | K::Submitted | K::OutcomeUnknown => {
                if let Some(next) = chat_outcome(kind) {
                    self.status = next;
                    self.claim = None;
                }
            }
            K::AwaitingApproval | K::Queued | K::Resumed | K::Claimed => {}
        }
    }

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

fn chat_state(needs_approval: bool, events: &[ChatEvent]) -> ChatState<&str> {
    let mut state = ChatState::new(needs_approval);
    for e in events {
        state.observe(&e.kind, &e.phase, e.by.as_deref(), e.at);
    }
    state
}

/// How long an extension's import job claim lasts, in milliseconds.
pub const IMPORT_JOB_CLAIM_MS: i64 = 180_000;
/// One thing that happened to an import job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImportJobEvent {
    pub request: String,
    pub at: i64,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position: Option<String>,
    pub counts: ImportJobCounts,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

crate::stored_names! {
    /// Where an import job stands.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum ImportJobStatus {
        /// Started and not held by an extension instance.
        Waiting => "waiting",
        Running => "running",
        /// Stopped by the provider refusing the browser's sign-in; not claimed
        /// until the operator starts the import again, which resumes it from
        /// its saved position.
        Paused => "paused",
        Finished => "finished",
        Incomplete => "incomplete",
        Failed => "failed",
        Cancelled => "cancelled",
    }
}

impl ImportJobStatus {
    pub fn ended(self) -> bool {
        matches!(
            self,
            Self::Finished | Self::Incomplete | Self::Failed | Self::Cancelled
        )
    }
}

/// What the extension instance holding a job may report, and the state
/// each report leaves; `progress` renews the claim.
pub fn import_job_report_status(kind: &str) -> Option<ImportJobStatus> {
    Some(match kind {
        "verified" | "progress" => ImportJobStatus::Running,
        "paused" => ImportJobStatus::Paused,
        "finished" => ImportJobStatus::Finished,
        "incomplete" => ImportJobStatus::Incomplete,
        "failed" => ImportJobStatus::Failed,
        _ => return None,
    })
}

/// A stored import job with everything that happened to it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImportJob {
    pub id: String,
    pub provider: String,
    pub since: Option<i64>,
    pub created_at: i64,
    pub execution: crate::authored::RunsHere,
    pub events: Vec<ImportJobEvent>,
}

impl ImportJob {
    /// The state at `now`, and the instance holding an unexpired claim.
    pub fn status(&self, now: i64) -> (ImportJobStatus, Option<&str>) {
        import_job_status(&self.events, now)
    }

    /// When the latest claim or renewal lapses.
    pub fn claim_expires(&self) -> Option<i64> {
        self.events
            .iter()
            .rev()
            .find(|event| matches!(event.kind.as_str(), "claimed" | "verified" | "progress"))
            .map(|event| event.at.saturating_add(IMPORT_JOB_CLAIM_MS))
    }

    /// The totals in the latest event.
    pub fn progress(&self) -> ImportJobCounts {
        self.events
            .last()
            .map(|event| event.counts)
            .unwrap_or_default()
    }
}

/// The state at `now` that `events` leave an import job in, and the
/// instance holding an unexpired claim.
pub fn import_job_status(events: &[ImportJobEvent], now: i64) -> (ImportJobStatus, Option<&str>) {
    for event in events.iter().rev() {
        match event.kind.as_str() {
            "claimed" | "verified" | "progress" => {
                let holder = event
                    .by
                    .as_deref()
                    .filter(|_| event.at + IMPORT_JOB_CLAIM_MS >= now);
                return holder.map_or((ImportJobStatus::Waiting, None), |by| {
                    (ImportJobStatus::Running, Some(by))
                });
            }
            "cancelled" => return (ImportJobStatus::Cancelled, None),
            "resumed" | "started" => return (ImportJobStatus::Waiting, None),
            kind => {
                if let Some(status) = import_job_report_status(kind) {
                    return (status, None);
                }
            }
        }
    }
    (ImportJobStatus::Waiting, None)
}

#[cfg(test)]
mod tests;
