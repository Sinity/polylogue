//! Built-in questions. An authored definition of the same name takes precedence.

pub struct ShippedQuery {
    pub name: &'static str,
    pub text: &'static str,
    pub help: &'static str,
}

pub const SHIPPED_QUERIES: &[ShippedQuery] = &[
    ShippedQuery {
        name: "running",
        text: "sessions where running:true | sort by live_rank, last_event_at desc",
        help: "Sessions running now",
    },
    ShippedQuery {
        name: "waiting",
        text: "sessions where waiting:true | sort by live_since",
        help: "Sessions waiting for a permission, answer or held turn",
    },
    ShippedQuery {
        name: "recent",
        // The unit's time sort breaks ties by ID in the same direction.
        // Keep this a shaped query, like other ordered saved selections.
        text: "sessions | sort by last_active desc",
        help: "Logical conversations by last recorded message, newest first",
    },
    ShippedQuery {
        name: "unfinished",
        text: "sessions where repo:here ends_open:true | sort by last_event_at desc",
        help: "Unanswered prompts, unfinished calls, open todos, handoffs and partial outcomes here",
    },
    ShippedQuery {
        name: "notices",
        text: "deliveries where sender:notice | sort by at desc",
        help: "Signal notices, newest first",
    },
    ShippedQuery {
        name: "review",
        text: "annotations where NOT author:operator judged:unknown | sort by at desc",
        help: "Unjudged annotations written by someone else",
    },
    ShippedQuery {
        name: "questions",
        text: "annotations where kind:question answered:false",
        help: "Questions without a current answer",
    },
    ShippedQuery {
        name: "triage",
        text: "sessions where triage_score > 0 | sort by triage_score desc",
        help: "Sessions with unresolved failures, outliers, corrections or open items",
    },
    ShippedQuery {
        name: "saved",
        text: "queries where name:* | sort by saved_at desc",
        help: "Named questions, most recently saved first",
    },
    ShippedQuery {
        name: "open",
        text: "annotations where kind:(question|goal|problem) open:true",
        help: "Open questions, goals and problems",
    },
];

/// A named query's authored history and its immutable saved results.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct SavedQueryRecord {
    pub name: String,
    pub revisions: Vec<SavedRevision>,
    pub saved_rows: Vec<SavedResultSummary>,
    pub watch: Option<String>,
    pub dependents: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct SavedRevision {
    pub standing: crate::annotation::RevisionStanding,
    pub revision: u32,
    pub reference: String,
    pub text: String,
    pub hash: String,
    pub saved_at: Option<crate::Timestamp>,
    pub author: String,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct SavedResultSummary {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registration: Option<Box<Registration>>,
    pub result: String,
    pub rows: u64,
    pub at: crate::Timestamp,
}

/// The current authored definition behind an explicit dependent re-save call.
#[derive(Debug, Clone)]
pub struct DependentSavedQuery {
    pub name: String,
    pub revision: crate::RevisionReference,
    pub value: crate::annotation::values::SavedQuery,
}

/// A projection of original question and authored times. Never a mutable
/// property of the name under which the result happens to be kept.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct Registration {
    pub question: crate::Reference,
    pub registered_by: Option<crate::Reference>,
}

impl Registration {
    pub fn pre_registered(&self) -> bool {
        self.registered_by.is_some()
    }
}
impl std::fmt::Display for Registration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.registered_by {
            Some(reference) => write!(f, "{} pre-registered by {reference}", self.question),
            None => write!(f, "{} not pre-registered", self.question),
        }
    }
}
