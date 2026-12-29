//! How status describes the latest source observations and their limits.
use command_surface::JsonSchema;
use polylogue_model::capture::{
    Accessibility, Classification, FileWalk, PatternFileCount, RootFileCounts,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Source observation is independent of catch-up for already stored inputs.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SourceCoverage {
    /// Whether this daemon is configured to look at live sources.
    pub watching: bool,
    pub walks: SourceWalks,
    /// Drive was collected before and its token is gone.
    pub drive_authorization_needed: bool,
    pub drive_revisions: DriveRevisions,
}

/// The latest recorded walk for each machine. The scope is watched local
/// roots and the files seen on those walks.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum SourceWalks {
    NotObserved,
    Observed { machines: Vec<MachineScan> },
    Unavailable { error: String },
}

impl SourceWalks {
    pub(crate) fn from_observations(
        walks: &Result<Vec<FileWalk>, String>,
        details: bool,
        errors: &[polylogue_model::Failure],
        local_machine: &str,
        host: &str,
    ) -> Self {
        let walks = match walks {
            Ok(walks) if walks.is_empty() => return Self::NotObserved,
            Ok(walks) => walks,
            Err(error) => {
                return Self::Unavailable {
                    error: error.clone(),
                };
            }
        };
        Self::Observed {
            machines: walks
                .iter()
                .map(|walk| {
                    let (machine, errors) = if walk.machine == local_machine {
                        (host.to_owned(), errors)
                    } else {
                        (walk.machine.clone(), &[][..])
                    };
                    MachineScan {
                        machine,
                        observed_at: walk.observed_at,
                        roots: walk
                            .roots
                            .iter()
                            .map(|root| Root::from_walk(root, errors, details))
                            .collect(),
                    }
                })
                .collect(),
        }
    }
}

/// Revision bodies the Drive collector knows were refused.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum DriveRevisions {
    NotObserved,
    Observed { undownloadable: usize },
    Unavailable { error: String },
}

impl DriveRevisions {
    pub(crate) fn note(&self) -> Option<String> {
        match self {
            Self::Observed {
                undownloadable: count,
            } if *count > 0 => {
                let noun = if *count == 1 { "revision" } else { "revisions" };
                Some(format!(
                    "Drive declined to serve {count} historical AI Studio prompt {noun}"
                ))
            }
            _ => None,
        }
    }
}

/// The last scan on one machine.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct MachineScan {
    pub machine: String,
    pub observed_at: polylogue_model::Timestamp,
    pub roots: Vec<Root>,
}

/// One watched root, with pattern counts only when requested.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct Root {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path_bytes: Option<Vec<u8>>,
    pub status: Accessibility,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// The configured and observed origins in this area.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub origins: Vec<String>,
    pub collected: u64,
    pub ignored: u64,
    /// Matched by a location but not claimed by its origin; not stored.
    pub declined: u64,
    pub unrecognized: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unrecognized_paths: Vec<String>,
    pub unreadable: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub entries: Vec<PatternFileCount>,
}

impl Root {
    fn from_walk(
        root: &RootFileCounts,
        errors: &[polylogue_model::Failure],
        details: bool,
    ) -> Self {
        let path = String::from_utf8_lossy(&root.path_bytes).into_owned();
        let subject = format!("source root {path}");
        let mut origins = root.origins.iter().cloned().collect::<BTreeSet<_>>();
        let (mut collected, mut ignored, mut declined, mut unrecognized) = (0, 0, 0, 0);
        for entry in &root.entries {
            match entry.class {
                Classification::Collected => {
                    collected += entry.files;
                    origins.extend(entry.origin.iter().cloned());
                }
                Classification::Ignored => ignored += entry.files,
                Classification::Declined => declined += entry.files,
                Classification::Unrecognized => unrecognized += entry.files,
            }
        }
        Self {
            error: errors
                .iter()
                .find(|error| error.subject == subject)
                .map(ToString::to_string)
                .or_else(|| (!root.watch_errors.is_empty()).then(|| root.watch_errors.join(", "))),
            path,
            path_bytes: std::str::from_utf8(&root.path_bytes)
                .is_err()
                .then(|| root.path_bytes.clone()),
            status: root.status,
            origins: origins.into_iter().collect(),
            collected,
            ignored,
            declined,
            unrecognized,
            unrecognized_paths: if details {
                root.unrecognized_paths.clone()
            } else {
                Vec::new()
            },
            unreadable: root.unavailable_paths.len(),
            entries: if details {
                root.entries.clone()
            } else {
                Vec::new()
            },
        }
    }
}
