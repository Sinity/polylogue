//! Native change feed replies. Only a complete batch gives its reader a
//! new position. Both JSON lines and SSE carry the same typed payload.
use serde::{Deserialize, Serialize};

pub(crate) const BEGIN_EVENT: &str = "begin";
pub(crate) const CHANGE_EVENT: &str = "record";
pub(crate) const COMPLETE_EVENT: &str = "complete";

#[derive(Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Line {
    Begin {
        position: Option<String>,
        index_instance: String,
        replacement: bool,
        index_instance_changed: bool,
        archive_replacement: bool,
    },
    Change {
        position: Option<String>,
        component: Component,
        change: Change,
    },
    Complete {
        position: String,
        count: u64,
        replacement: bool,
    },
}

impl Line {
    pub(crate) fn event_name(&self) -> &'static str {
        match self {
            Self::Begin { .. } => BEGIN_EVENT,
            Self::Change { .. } => CHANGE_EVENT,
            Self::Complete { .. } => COMPLETE_EVENT,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Component {
    Archive,
    Index,
}

#[derive(Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub(crate) struct Change {
    pub kind: Kind,
    #[serde(rename = "ref")]
    pub reference: String,
    pub seq: i64,
    pub live_changed: Option<i64>,
    pub annotation_kind: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Kind {
    Annotation,
    Delivery,
    Session,
    Removed,
}
