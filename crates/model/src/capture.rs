//! One completed discovery walk, aggregated by declared source areas.
use crate::Timestamp;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileWalk {
    pub version: u8,
    pub machine: String,
    pub observed_at: Timestamp,
    pub roots: Vec<RootFileCounts>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RootFileCounts {
    /// Native path bytes; displays are derived without replacing invalid bytes.
    pub path_bytes: Vec<u8>,
    /// Origins configured here, even when no file could be discovered.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub origins: Vec<String>,
    /// Current failures installing watches below this root.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub watch_errors: Vec<String>,
    pub status: Accessibility,
    pub entries: Vec<PatternFileCount>,
    /// Files found here that could not be stored when the walk ended.
    #[serde(default)]
    pub unstored: u64,
    pub unavailable_paths: Vec<Vec<u8>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Accessibility {
    Accessible,
    Absent,
    Unavailable,
    Incomplete,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Classification {
    Collected,
    Ignored,
    /// Matched by a location, but its origin does not claim it (its first
    /// bytes are not the origin's, or could not be read); not stored.
    Declined,
    Unrecognized,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PatternFileCount {
    pub class: Classification,
    pub pattern: String,
    /// The source declaration that matched at discovery, if recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// One unrecognized file's name below the root, to tell what these are.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub example: Option<String>,
    pub files: u64,
    pub bytes: u64,
    pub newest_mtime_ms: Option<u64>,
}

impl FileWalk {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.version != 1 {
            return Err("unsupported coverage version");
        }
        if self.machine.is_empty() {
            return Err("coverage machine is empty");
        }
        let mut roots = std::collections::BTreeSet::new();
        for root in &self.roots {
            if root.path_bytes.is_empty() || !roots.insert(&root.path_bytes) {
                return Err("coverage roots must be nonempty and unique");
            }
            // An entry is its class and its pattern or reason: the built-in
            // ignore rules that match any path share the pattern `**` and
            // differ by reason.
            let mut entries = std::collections::BTreeSet::new();
            for entry in &root.entries {
                if !entries.insert((entry.class, &entry.pattern, &entry.origin, &entry.reason)) {
                    return Err("coverage entries must be unique within a root");
                }
                if matches!(
                    entry.class,
                    Classification::Ignored | Classification::Declined
                ) && entry.reason.as_deref().is_none_or(str::is_empty)
                {
                    return Err("ignored or declined coverage needs a reason");
                }
            }
        }
        Ok(())
    }
}
