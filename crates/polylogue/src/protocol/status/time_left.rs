//! How long the pending work of each kind will take, as status reports it.
use polylogue_model::missing::time_left;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

polylogue_model::stored_names! {
    /// A kind of pending work status estimates.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum WorkKind {
        Parsing => "parsing",
        ParsingHooks => "parsing_hooks",
        SessionDetails => "session_details",
        Search => "search",
        Recompute => "recompute",
    }
}

impl WorkKind {
    /// The work in words, after "left for".
    pub(crate) fn words(self) -> &'static str {
        match self {
            Self::Parsing => "parsing conversation files",
            Self::ParsingHooks => "parsing hook event files",
            Self::SessionDetails => "titles and counts",
            Self::Search => "search",
            Self::Recompute => "recomputing tables",
        }
    }

    /// The unit it is paid in.
    pub(crate) fn unit(self) -> &'static str {
        match self {
            Self::Parsing => "messages",
            Self::ParsingHooks => "files",
            Self::SessionDetails => "sessions",
            Self::Search => "texts",
            Self::Recompute => "rows",
        }
    }
}

/// One kind's estimate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct KindLeft {
    pub kind: WorkKind,
    /// Work pending in `unit`.
    pub pending: u64,
    pub unit: String,
    /// `pending` is computed from stored bytes and the messages per byte
    /// of files already read.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub estimated: bool,
    /// `pending` stopped at its bound, so the drain rate is unknown.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub at_least: bool,
    /// Units per second over the window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_second: Option<f64>,
    /// The seconds the rate was measured over.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate_seconds: Option<f64>,
    /// Seconds left, soonest and latest; absent without sustained drain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left_seconds: Option<[u64; 2]>,
    /// The estimate in words, as the view prints it.
    pub words: String,
}

/// The time left of every kind, and overall.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TimeLeft {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kinds: Vec<KindLeft>,
    /// Soonest and latest for all of it: the longest kind, since they run
    /// at once; absent when a kind still pending has no number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left_seconds: Option<[u64; 2]>,
    /// The estimate for the measured backlog in words.
    pub words: String,
}

impl TimeLeft {
    pub(crate) fn of(kinds: Vec<KindLeft>) -> Self {
        let left_seconds = if kinds.is_empty() {
            None
        } else {
            kinds
                .iter()
                .try_fold([0_u64, 0], |[soonest, latest], kind| {
                    kind.left_seconds
                        .map(|[s, l]| [soonest.max(s), latest.max(l)])
                })
        };
        let words = match (&left_seconds, kinds.is_empty()) {
            (_, true) => "nothing left to do".to_owned(),
            (Some(left), false) => format!("{} for queued work", time_left(*left)),
            (None, false) => "not enough yet to estimate the queued work".to_owned(),
        };
        Self {
            kinds,
            left_seconds,
            words,
        }
    }

    /// The overall time left, as the headline and missing items carry it.
    pub fn of_kind(&self, kind: WorkKind) -> Option<[u64; 2]> {
        self.kinds
            .iter()
            .find(|k| k.kind == kind)
            .and_then(|k| k.left_seconds)
    }
}
