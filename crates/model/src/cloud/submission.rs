//! A message that a program sent to a cloud session, as that program
//! recorded it.
//!
//! The record proves that the provider's client took the message for its
//! queue, or that the launch of the session has a receipt. It does not prove
//! that the session got the message, read it or worked on it. Only a record
//! of the session that holds the same message shows that.

use crate::{Json, Message};
use serde::{Deserialize, Serialize};

/// The format of one such record.
pub const SUBMISSION_SCHEMA: &str = "agentctl-confirmed-submission/1";

/// The attribute that keeps a [`Submission`] with its message.
const ATTRIBUTE: &str = "submission";
const NAME: &str = "submission:";

/// What the record says beside the text.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Submission {
    /// `launch`, `external_launch` or `followup`; any other kind as it is
    /// written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    /// The turn the message began, by the ID it has in `hosted-session/1`
    /// ([`super::Turn::id`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt_sha256: Option<String>,
}

impl Submission {
    /// What the message is known from, when that is such a record.
    pub fn of(message: &Message) -> Option<Self> {
        Self::read(message.attrs.get(ATTRIBUTE)?)
    }

    pub fn read(kept: &Json) -> Option<Self> {
        Self::deserialize(kept).ok()
    }

    pub fn keep_with(&self, message: &mut Message) {
        let kept = serde_json::to_value(self).expect("a submission is JSON");
        message.attrs.insert(ATTRIBUTE.into(), kept);
    }

    /// Whether the session began with the message.
    pub fn launched(&self) -> bool {
        matches!(self.kind.as_deref(), Some("launch" | "external_launch"))
    }

    /// What is known of the message as long as no record of the session
    /// holds it.
    pub fn describe(&self) -> String {
        let kind = match self.kind.as_deref() {
            Some("followup") => "a follow-up".to_owned(),
            Some(_) if self.launched() => "the launch".to_owned(),
            Some(other) => format!("of kind `{other}`"),
            None => "of no stated kind".to_owned(),
        };
        format!(
            "sent, acknowledged; delivery not shown ({kind}; no record of the session here holds it)"
        )
    }
}

/// The name of the message a submission is, within its session. `content`
/// stands for what the record says of the sending.
pub fn submission(content: &str) -> String {
    format!("{NAME}{content}")
}

/// Whether the ID is one of a [`submission`].
pub fn is_submission(id: &str) -> bool {
    id.rsplit_once('#')
        .is_some_and(|(_, name)| name.starts_with(NAME))
}
