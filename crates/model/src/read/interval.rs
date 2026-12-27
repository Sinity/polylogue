//! Recorded session intervals. Durations use compatible, increasing endpoints only.
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

crate::stored_names! {
    #[derive(Debug,Clone,Copy,PartialEq,Eq,PartialOrd,Ord)]
    pub enum Party {
        Human => "human",
        Model => "model",
        Tool => "tool",
        Unattributed => "unattributed",
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Interval {
    pub message: String,
    pub position: Option<i64>,
    pub call: Option<String>,
    pub party: Party,
    pub activity: String,
    pub mode: Option<String>,
    pub start: Option<i64>,
    pub end: Option<i64>,
    pub evidence: String,
    pub cause: Option<String>,
    pub tokens: Option<i64>,
    pub censored: bool,
    pub next_check: Option<String>,
}

impl Interval {
    pub fn duration_ms(&self) -> Option<i64> {
        if self.censored || self.evidence == "coarse_clock" {
            return None;
        }
        self.end?.checked_sub(self.start?).filter(|ms| *ms > 0)
    }
    pub fn coverage(&self) -> &'static str {
        if self.evidence == "coarse_clock" {
            return "coarse_clock";
        }
        match (self.censored, self.start.zip(self.end)) {
            (true, _) => "censored",
            (_, None) => "untimed",
            (_, Some((a, b))) if a > b => "reversed",
            (_, Some((a, b))) if a == b => "same_timestamp",
            _ => "observed",
        }
    }
}
