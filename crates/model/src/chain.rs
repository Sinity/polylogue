//! A chain's state in the index, what the archive says of it, and the one
//! answer to whether it is pending and how it is shown. The index stores the
//! state (`parse_state`); the facts are read from the archive and never
//! copied into the index, so no reader judges a chain from a second copy.

use crate::{ChainFailure, ChainFailureKind, Json};
use serde::{Deserialize, Serialize};

/// What a parser carries from its last complete record to the next one,
/// stored with the chain's state at the byte it stands after. `None` is a
/// parser that carries nothing.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ParserState(pub Option<Json>);

/// What an export's parse carries between two of its deliveries: how many
/// are committed, and the length of the export they are from. Another length
/// is another order of the same items.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Delivered {
    deliveries: u64,
    of_length: u64,
}

impl ParserState {
    /// `deliveries` of an export of `of_length` bytes are committed.
    pub fn delivered(deliveries: u64, of_length: u64) -> Self {
        Self(Some(serde_json::json!(Delivered {
            deliveries,
            of_length
        })))
    }
}

impl ChainState {
    /// How many deliveries of an export of `length` bytes the parse holds.
    pub fn deliveries(&self, length: u64) -> u64 {
        self.resume()
            .and_then(|state| Delivered::deserialize(state.0.as_ref()?).ok())
            .filter(|delivered| delivered.of_length == length)
            .map_or(0, |delivered| delivered.deliveries)
    }
}

/// How a chain's records ended so far: the three outcome counts, which sum
/// to the records read.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct Outcomes {
    pub used: u64,
    pub skipped: u64,
    pub unreadable: u64,
}

impl Outcomes {
    pub fn records(&self) -> u64 {
        self.used + self.skipped + self.unreadable
    }

    /// The counts of `counts` added to these.
    pub fn plus(self, counts: &crate::RecordCounts) -> Option<Self> {
        let sum = |map: &std::collections::BTreeMap<String, u64>| -> Option<u64> {
            map.values().try_fold(0u64, |a, b| a.checked_add(*b))
        };
        Some(Self {
            used: self.used.checked_add(sum(&counts.used)?)?,
            skipped: self.skipped.checked_add(sum(&counts.skipped)?)?,
            unreadable: self.unreadable.checked_add(sum(&counts.unreadable)?)?,
        })
    }
}

/// A chain's state in the index: one row of `parse_state`, or none.
/// A planning read uses `()` for continuation presence. A resuming read
/// carries the actual parser state.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum ChainState<Continuation = ParserState> {
    /// No row: never parsed, or its parse left because a newer chain of
    /// its input repeats it.
    #[default]
    Unparsed,
    /// The parse holds every complete record within `parsed_to` bytes
    /// under `version`. `seen_to` is the stored length the parser saw; when
    /// it is past `parsed_to`, a record is still being written there.
    Parsed {
        version: String,
        parsed_to: u64,
        seen_to: u64,
        resume: Option<Continuation>,
        counts: Outcomes,
    },
    /// The parser could not go on at `parsed_to` over the `seen_to` stored
    /// bytes; the rows of the records before it are kept. Only the chain's
    /// bytes under this version fail it.
    Failed {
        version: String,
        parsed_to: u64,
        seen_to: u64,
        failure: ChainFailure,
        counts: Outcomes,
    },
}

impl<Continuation> ChainState<Continuation> {
    /// The byte after the last complete record the index holds.
    pub fn parsed_to(&self) -> u64 {
        match self {
            Self::Unparsed => 0,
            Self::Parsed { parsed_to, .. } | Self::Failed { parsed_to, .. } => *parsed_to,
        }
    }

    /// The parser version the state is of.
    pub fn version(&self) -> Option<&str> {
        match self {
            Self::Unparsed => None,
            Self::Parsed { version, .. } | Self::Failed { version, .. } => Some(version),
        }
    }

    /// The stored length the parser saw.
    pub fn seen_to(&self) -> u64 {
        match self {
            Self::Unparsed => 0,
            Self::Parsed { seen_to, .. } | Self::Failed { seen_to, .. } => *seen_to,
        }
    }

    pub fn counts(&self) -> Outcomes {
        match self {
            Self::Unparsed => Outcomes::default(),
            Self::Parsed { counts, .. } | Self::Failed { counts, .. } => *counts,
        }
    }

    /// The parser's carried state at `parsed_to`, when the chain can go on
    /// from there.
    pub fn resume(&self) -> Option<&Continuation> {
        match self {
            Self::Parsed { resume, .. } => resume.as_ref(),
            _ => None,
        }
    }
}

/// What the archive says of a chain, and what the origin's declaration
/// says of its parser. Read from the archive and the origin registry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainFacts {
    /// The chain's stored length.
    pub stored: u64,
    /// The parser version of the chain's origin; `None`: it has no parser.
    pub parser: Option<String>,
    /// An import or export member: the end of its bytes ends its last
    /// record.
    pub finished: bool,
    /// Why the chosen import kept a member intact instead of expanding it.
    pub not_expanded: Option<String>,
}

/// What a chain needs, from its state and the archive's facts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParseNeed {
    No,
    /// Parse on from the stored state at `from`.
    Extend {
        from: u64,
    },
    /// Parse from the first byte and replace the parse whole.
    Whole,
}

/// The one answer to whether a chain is pending. A chain is read when its
/// stored length or its parser's version differs from what its state
/// names, or when it is finished and its state still waits at a suffix
/// (the end of a finished chain's bytes ends its last record), and for no
/// other cause.
pub fn parse_need<Continuation>(state: &ChainState<Continuation>, facts: &ChainFacts) -> ParseNeed {
    let Some(parser) = facts.parser.as_deref() else {
        return ParseNeed::No;
    };
    match state {
        ChainState::Unparsed if facts.stored == 0 => ParseNeed::No,
        ChainState::Unparsed => ParseNeed::Whole,
        ChainState::Parsed { version, .. } | ChainState::Failed { version, .. }
            if version != parser =>
        {
            ParseNeed::Whole
        }
        // The chain became finished after it was parsed with a record
        // still being written: that record is now whole.
        ChainState::Parsed {
            parsed_to,
            seen_to,
            resume: Some(_),
            ..
        } if facts.finished && parsed_to < seen_to && *seen_to == facts.stored => {
            ParseNeed::Extend { from: *parsed_to }
        }
        ChainState::Parsed {
            parsed_to, seen_to, ..
        } if facts.finished && parsed_to < seen_to && *seen_to == facts.stored => ParseNeed::Whole,
        ChainState::Parsed { seen_to, .. } | ChainState::Failed { seen_to, .. }
            if *seen_to == facts.stored =>
        {
            ParseNeed::No
        }
        ChainState::Parsed {
            parsed_to,
            resume: Some(_),
            ..
        } if *parsed_to <= facts.stored => ParseNeed::Extend { from: *parsed_to },
        _ => ParseNeed::Whole,
    }
}

/// How a chain is shown in `status` and in completeness.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChainStatus {
    /// Due a parse.
    Parsing,
    /// Its origin has no parser.
    NoParser,
    Done,
    /// A record is still being written past the last complete one.
    Waiting {
        length: u64,
    },
    /// The input failed its origin's shape check.
    Refused {
        reason: String,
    },
    Failed {
        error: String,
    },
}

stored_names! {
    /// The words of [`ChainStatus`], as status and the CLI show them.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum ChainStatusName {
        Parsing => "parsing",
        NoParser => "no_parser",
        Done => "done",
        Waiting => "waiting",
        Refused => "refused",
        Failed => "failed",
    }
}

impl ChainStatus {
    pub fn name(&self) -> ChainStatusName {
        match self {
            Self::Parsing => ChainStatusName::Parsing,
            Self::NoParser => ChainStatusName::NoParser,
            Self::Done => ChainStatusName::Done,
            Self::Waiting { .. } => ChainStatusName::Waiting,
            Self::Refused { .. } => ChainStatusName::Refused,
            Self::Failed { .. } => ChainStatusName::Failed,
        }
    }
}

/// How a chain is shown: due is `parsing` whatever its state; otherwise
/// its state at the stored length.
pub fn status<Continuation>(state: &ChainState<Continuation>, facts: &ChainFacts) -> ChainStatus {
    if facts.parser.is_none() {
        return match &facts.not_expanded {
            Some(reason) => ChainStatus::Refused {
                reason: reason.clone(),
            },
            None => ChainStatus::NoParser,
        };
    }
    if parse_need(state, facts) != ParseNeed::No {
        return ChainStatus::Parsing;
    }
    match state {
        ChainState::Unparsed => ChainStatus::Done,
        ChainState::Parsed {
            parsed_to, seen_to, ..
        } if parsed_to < seen_to => ChainStatus::Waiting { length: *seen_to },
        ChainState::Parsed { .. } => ChainStatus::Done,
        ChainState::Failed { failure, .. } if failure.kind == ChainFailureKind::Refused => {
            ChainStatus::Refused {
                reason: failure.detail.clone(),
            }
        }
        ChainState::Failed { failure, .. } => ChainStatus::Failed {
            error: failure.detail.clone(),
        },
    }
}

#[cfg(test)]
mod tests;
