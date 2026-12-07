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
            Self::Used => None,
        }
    }
}

/// A delivery's state from its events: the event of highest
/// [`DeliveryOutcome::precedence`], or `None` (`prepared`, waiting to be
/// handed over) when no event decides.
pub fn state(outcomes: impl IntoIterator<Item = DeliveryOutcome>) -> Option<DeliveryOutcome> {
    outcomes
        .into_iter()
        .filter_map(|outcome| Some((outcome.precedence()?, outcome)))
        .max_by_key(|(rank, _)| *rank)
        .map(|(_, outcome)| outcome)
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
