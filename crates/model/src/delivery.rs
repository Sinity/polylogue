//! The closed sets a delivery record is stored and queried by.

stored_names! {
    /// What a delivery answered.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum DeliveryEvent {
        SessionStart => "session_start",
        Resume => "resume",
        Compaction => "compaction",
        SessionBrief => "session_brief",
        SearchBrief => "search_brief",
        Signal => "signal",
        /// A hint just before a tool runs.
        Advice => "advice",
        /// An addressed message to a session.
        Message => "message",
        /// A signal rule's notice to a session.
        Notice => "notice",
        /// A live-session act: an answer to a pending request, an interrupt.
        Control => "control",
        /// The first turn of a session Polylogue starts: a role's text, a
        /// hand-off's context, the text it was started with.
        FirstTurn => "first_turn",
    }
}

stored_names! {
    /// What handed a delivery over. A brief a caller asks for itself, on
    /// any surface, is no delivery.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum DeliverySender {
        /// A harness hook wrote it to the harness: a brief, an advisory.
        Hook => "hook",
        Signal => "notice",
        /// A message, from whichever surface its author used.
        Send => "send",
        /// A live-session act from the command line, MCP or the web.
        Act => "act",
    }
}

stored_names! {
    /// One thing that happened to a delivery, recorded as an event.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum DeliveryOutcome {
        /// Handed over and acknowledged: a hook wrote it to its harness,
        /// the hosted connection accepted it, or the headless harness
        /// started with it.
        Delivered => "delivered",
        /// The delivery's reference appeared in the recipient's own
        /// conversation record (its transcript, not a subagent's) after it
        /// was handed over: the harness put it in front of the model.
        InConversation => "in_conversation",
        /// A handed-over run that then failed.
        Failed => "failed",
        /// Known never to have reached the recipient; the detail says why.
        NotSent => "not_sent",
        /// Handed toward the recipient (claimed by its hook, written to a
        /// connection) with no acknowledgement: it may have arrived. It is
        /// never sent again.
        Unknown => "unknown",
        /// The recipient's later message or tool call referred to it. It
        /// says nothing about the hand-over.
        Used => "used",
        /// A queued resume or its committed transfer to the hook.
        Routed => "routed",
        /// A native transcript observation opened before handoff.
        Tracking => "tracking",
        /// Observation ended without proof of inclusion.
        Closed => "closed",
        /// A step before the hand-over: a held web-chat turn was allowed,
        /// the extension took it, or it stopped before submitting.
        Progress => "progress",
    }
}

impl DeliveryOutcome {
    /// Whether this state says the delivery reached its recipient's
    /// harness: `delivered`, or the later `in_conversation`.
    pub const fn handed_over(self) -> bool {
        matches!(self, Self::Delivered | Self::InConversation)
    }

    /// Which event decides a delivery's state when it has several: a
    /// further stage of the hand-over wins, whatever the events' times, so
    /// two events at the same millisecond give one state. `used` never
    /// decides.
    pub const fn precedence(self) -> Option<u8> {
        match self {
            Self::Unknown => Some(1),
            Self::NotSent => Some(2),
            Self::Delivered => Some(3),
            Self::InConversation => Some(4),
            Self::Failed => Some(5),
            Self::Used | Self::Routed | Self::Tracking | Self::Closed | Self::Progress => None,
        }
    }
}

/// The furthest acknowledged stage decides. Equal stages at the same
/// timestamp are ordered by the request identity, as in the archive query.
pub(crate) fn deciding_event(
    events: &[crate::authored::DeliveryEvent],
) -> Option<&crate::authored::DeliveryEvent> {
    events
        .iter()
        .filter_map(|event| Some((event.facts.outcome.precedence()?, event)))
        .max_by(|(rank_a, a), (rank_b, b)| {
            (rank_a, a.at, &a.request).cmp(&(rank_b, b.at, &b.request))
        })
        .map(|(_, event)| event)
}

/// Why a delivery is known never to have reached its recipient: the typed
/// fact a `not_sent` event records.
#[derive(
    Debug,
    Clone,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    schemars::JsonSchema,
    thiserror::Error,
)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NotSentReason {
    #[error("session_missing")]
    SessionMissing,
    #[error("session_not_live: the session is {}", state.as_str())]
    SessionNotLive { state: crate::live::LiveState },
    /// Its live state is not settled yet, so it may be running: it
    /// is neither resumed nor reached through a channel it may lack.
    #[error("session_unsettled")]
    SessionUnsettled,
    #[error("unsupported: {message}")]
    Unsupported { message: String },
    #[error("directory_unknown")]
    DirectoryUnknown,
    #[error("directory_missing({})", path.display())]
    DirectoryMissing { path: std::path::PathBuf },
    #[error("failed({message})")]
    Failed { message: String },
    /// A hosted permission request's answer matched none of the options
    /// the harness offered (their kinds), so the request was cancelled.
    #[error("cancelled: no option matched among {}", options.join(", "))]
    Cancelled { options: Vec<String> },
    /// The operator denied a held web-chat turn.
    #[error("declined")]
    Declined,
    /// An earlier answer to the same request counts: that delivery won.
    #[error("already_answered by delivery:{delivery}")]
    AlreadyAnswered { delivery: String },
}

/// What a live-session act that carries no text for a model does: the
/// typed body of a `control` delivery.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(tag = "act", rename_all = "snake_case", deny_unknown_fields)]
pub enum Control {
    /// An answer to a pending permission request, `request:SESSION#AT`.
    /// `standing` answers the same tool and input the next time the
    /// session asks; `tool` and `input` are the request's as the session's
    /// live facts showed it (none for a hosted request).
    Answer {
        request: String,
        approve: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        text: Option<String>,
        standing: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tool: Option<String>,
        #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
        input: serde_json::Value,
    },
    /// Stop the session's current turn.
    Interrupt,
}

/// A delivery's state names: `prepared` while no event decides it, then
/// the deciding outcomes in order of precedence.
pub const DELIVERY_STATES: &[&str] = &[
    "prepared",
    "unknown",
    "not_sent",
    "delivered",
    "in_conversation",
    "failed",
];

#[cfg(test)]
mod tests;
