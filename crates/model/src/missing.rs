//! What a reply is missing: work the daemon has not finished yet that the
//! reply depends on. Every item ends by itself, so an empty list is a reply
//! over current data. What waiting does not end (a file that could not be
//! read, an origin this version does not know, files with no reader yet) is
//! a problem `status` lists, never an item here.
use serde::{Deserialize, Serialize};

/// The names of the stages that end each kind of missing work, as status,
/// the log and the stage record spell them.
pub mod stages {
    pub const PARSING: &str = "parsing stored files";
    pub const SESSION_DETAILS: &str = "computing titles and counts";
    pub const SEARCH: &str = "filling search";
    pub const SESSIONS_AGAIN: &str = "putting sessions together again";
    pub const LIVE_STATES: &str = "replaying live session states";
    pub const CAPTURE_FACTS: &str = "refilling repository names and file order";
    pub const CHECKING: &str = "checking watched folders";
    pub const IMPORT: &str = "importing";
    pub const OPENING: &str = "opening";
    pub const STOPPING: &str = "stopping";
}

stored_names! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum MissingKind {
        /// The first check of the watched folders since the start has not
        /// finished; files it has not reached are not stored yet.
        FoldersBeingChecked => "folders_being_checked",
        /// Stored files never read.
        FilesNotRead => "files_not_read",
        /// Stored files being read again by an updated reader.
        FilesReadAgain => "files_read_again",
        /// Stored files that grew; the new part is not read yet.
        NewLinesNotRead => "new_lines_not_read",
        /// The file counts are the ones stored before the restart; the
        /// first count of this run is not in yet. A note, never a degraded
        /// reply.
        CountFromPreviousRun => "count_from_previous_run",
        /// Titles and message counts not computed yet.
        SessionDetails => "session_details",
        /// Texts not in the search index yet.
        SearchText => "search_text",
        /// Live session states being replayed after an upgrade.
        LiveStates => "live_states",
        /// The index started empty (a new archive, or a version whose
        /// base or parse tables changed) and is being filled from the
        /// stored files, newest first. It stands in a reply for the
        /// stored files not parsed yet, of every origin.
        IndexBuilding => "index_building",
    }
}

/// One piece of work a reply is missing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Missing {
    pub kind: MissingKind,
    /// The origin the files belong to, for the file kinds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,
    /// How many, in the kind's unit: files, sessions or texts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub count: Option<u64>,
    /// `count` stopped at its bound: there are at least this many.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub at_least: bool,
    /// Seconds until the stage that ends it finishes, soonest and latest;
    /// equal for a steady rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left_seconds: Option<[u64; 2]>,
    /// For [`MissingKind::IndexBuilding`]: the activity time the
    /// newest-first walk has reached. Every session last active after it
    /// is parsed or queued; of those last active before it, not all are
    /// in the index yet.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reached: Option<crate::Timestamp>,
}

impl Missing {
    pub fn new(kind: MissingKind) -> Self {
        Self {
            kind,
            origin: None,
            count: None,
            at_least: false,
            left_seconds: None,
            reached: None,
        }
    }

    /// `count` stored files of `origin`.
    pub fn files(kind: MissingKind, origin: &str, count: u64) -> Self {
        Self {
            origin: Some(origin.to_owned()),
            count: Some(count),
            ..Self::new(kind)
        }
    }

    /// `count` sessions or texts, at least that many when `at_least`.
    pub fn counted(kind: MissingKind, count: u64, at_least: bool) -> Self {
        Self {
            count: Some(count),
            at_least,
            ..Self::new(kind)
        }
    }

    /// A note beside a complete reply, never a degraded one.
    pub fn is_note(&self) -> bool {
        self.kind == MissingKind::CountFromPreviousRun
    }

    /// The stage whose time left this item takes.
    pub fn stage(&self) -> Option<&'static str> {
        use MissingKind::*;
        Some(match self.kind {
            FoldersBeingChecked => stages::CHECKING,
            FilesNotRead | FilesReadAgain | NewLinesNotRead | IndexBuilding => stages::PARSING,
            SessionDetails => stages::SESSION_DETAILS,
            SearchText => stages::SEARCH,
            LiveStates => stages::LIVE_STATES,
            CountFromPreviousRun => return None,
        })
    }

    /// The one wording a person reads.
    pub fn sentence(&self) -> String {
        use MissingKind::*;
        let n = self.count.unwrap_or(0);
        let files = || files_of(self.origin.as_deref(), n);
        let left = self.left();
        let many = |one: &str, more: &str| {
            if self.at_least {
                format!("more than {} {more}", thousands(n))
            } else if n == 1 {
                format!("1 {one}")
            } else {
                format!("{} {more}", thousands(n))
            }
        };
        let (is, has, they, show, them) = if n == 1 && !self.at_least {
            ("is", "has", "it is", "it shows", "it")
        } else {
            ("are", "have", "they are", "they show", "them")
        };
        match self.kind {
            FoldersBeingChecked => format!(
                "watched folders are still being checked for new files since the start; files not reached yet are not in this reply{left}"
            ),
            FilesNotRead => format!(
                "{} {is} stored but not parsed yet; {they} being parsed now, newest first{left}",
                files()
            ),
            FilesReadAgain => format!(
                "{} {is} being parsed again by the updated {} reader; until then {show} what the earlier reader found{left}",
                files(),
                self.origin.as_deref().unwrap_or("origin's")
            ),
            NewLinesNotRead => format!(
                "{} {has} new lines not parsed yet; {}",
                files(),
                if left.is_empty() {
                    format!("{they} parsed within seconds")
                } else {
                    format!("{they} being parsed{left}")
                }
            ),
            CountFromPreviousRun => "the file counts are from before the restart; this run's count is still being made".to_owned(),
            SessionDetails => format!(
                "titles and message counts of {} are still being computed{left}",
                many("session", "sessions")
            ),
            SearchText => format!(
                "{} {is} not in the search index yet, so a search can miss matches in {them}; search fills newest first{left}",
                many("text", "texts")
            ),
            LiveStates => "live session states are being replayed after the upgrade; a running session can show as finished for a few seconds".to_owned(),
            IndexBuilding => {
                let mut said = Vec::new();
                if self.count.is_some() {
                    said.push(format!("{} left to parse", files_of(None, n)));
                }
                if let Some(left) = self.left_seconds {
                    said.push(time_left(left));
                }
                format!(
                    "the index is being filled from the stored files, newest first: {}{}",
                    match self.reached {
                        Some(reached) => format!(
                            "sessions last active before {} are not all in it yet",
                            utc_minute(reached)
                        ),
                        None => "this reply covers only the part indexed so far".to_owned(),
                    },
                    if said.is_empty() {
                        String::new()
                    } else {
                        format!(" ({})", said.join("; "))
                    }
                )
            }
        }
    }

    /// The time left as a clause: " (about 9 min left)", " (5 to 12 min
    /// left)", or nothing.
    fn left(&self) -> String {
        match self.left_seconds {
            Some(left) => format!(" ({})", time_left(left)),
            None => String::new(),
        }
    }
}

/// Whether an origin read as stored bytes only holds the side files of a
/// tool (tool outputs, file history, todos, ...) rather than sessions of a
/// tool with no reader yet (`pi`, `llm`).
pub fn is_side_file_origin(origin: &str) -> bool {
    matches!(origin, "tool-context" | "tool-database")
}

/// `missing` without one unit of `kind`: the item's count is one less, and
/// an item left with none is removed. A count at its bound stays as it is.
pub fn leave_out_one(missing: &mut Vec<Missing>, kind: MissingKind) {
    let Some(at) = missing.iter().position(|item| item.kind == kind) else {
        return;
    };
    let item = &mut missing[at];
    if item.at_least {
        return;
    }
    match item.count {
        Some(n) if n > 1 => item.count = Some(n - 1),
        _ => {
            missing.remove(at);
        }
    }
}

/// Whether a reply with these items is degraded: some item is not a note.
pub fn degrades(missing: &[Missing]) -> bool {
    missing.iter().any(|item| !item.is_note())
}

/// `missing` as a reply carries it: the stored files not parsed yet, or
/// whose new lines are not, become one item of each kind whatever their
/// origins, and while the index is being filled from empty (`filling`,
/// with the activity time its walk has reached) one
/// [`MissingKind::IndexBuilding`] item stands for both, there even before
/// this run has counted the files. Each folded item takes the latest time left of
/// those it stands for, soonest and latest bound apart. `status` keeps the
/// items by origin.
pub fn folded(missing: Vec<Missing>, filling: Option<Option<crate::Timestamp>>) -> Vec<Missing> {
    use MissingKind::*;
    let mut out: Vec<Missing> = Vec::with_capacity(missing.len());
    for item in missing {
        let kind = match item.kind {
            FilesNotRead | NewLinesNotRead if filling.is_some() => IndexBuilding,
            kind @ (FilesNotRead | NewLinesNotRead) => kind,
            _ => {
                out.push(item);
                continue;
            }
        };
        match out.iter_mut().find(|folded| folded.kind == kind) {
            Some(folded) => {
                folded.count = Some(folded.count.unwrap_or(0) + item.count.unwrap_or(0));
                folded.left_seconds = match (folded.left_seconds, item.left_seconds) {
                    (Some([s, l]), Some([s2, l2])) => Some([s.max(s2), l.max(l2)]),
                    (one, other) => one.or(other),
                };
            }
            None => out.push(Missing {
                kind,
                origin: None,
                reached: filling.flatten().filter(|_| kind == IndexBuilding),
                ..item
            }),
        }
    }
    if let Some(reached) = filling
        && !out.iter().any(|item| item.kind == IndexBuilding)
    {
        out.insert(
            0,
            Missing {
                reached,
                ..Missing::new(IndexBuilding)
            },
        );
    }
    out
}

/// The sentences of the items that degrade a reply, and of its notes.
pub fn sentences(missing: &[Missing]) -> (Vec<String>, Vec<String>) {
    let (notes, gaps): (Vec<&Missing>, Vec<&Missing>) = missing.iter().partition(|m| m.is_note());
    (
        gaps.into_iter().map(Missing::sentence).collect(),
        notes.into_iter().map(Missing::sentence).collect(),
    )
}

/// Time left in words: `about 26 min left`, `20 to 45 min left`, `about 1 h
/// 5 min left`; the bounds are soonest and latest.
pub fn time_left([soonest, latest]: [u64; 2]) -> String {
    if soonest == latest || latest == 0 {
        format!("about {} left", minutes(soonest))
    } else {
        format!(
            "{} to {} left",
            minutes_bare(soonest, latest),
            minutes(latest)
        )
    }
}

/// Seconds as `26 min`, `1 h 5 min`; under a minute, `1 min`.
pub fn minutes(seconds: u64) -> String {
    let minutes = seconds.div_ceil(60).max(1);
    if minutes < 60 {
        format!("{minutes} min")
    } else {
        format!("{} h {} min", minutes / 60, minutes % 60)
    }
}

/// [`minutes`] without the unit when the other bound carries it in the
/// same unit: `20 to 45 min`, but `50 min to 1 h 10 min`.
fn minutes_bare(seconds: u64, other: u64) -> String {
    let minutes = seconds.div_ceil(60).max(1);
    if minutes < 60 && other.div_ceil(60) < 60 {
        minutes.to_string()
    } else {
        self::minutes(seconds)
    }
}

/// `21 codex files`, `1 codex file`, `2 hook event logs`.
fn files_of(origin: Option<&str>, n: u64) -> String {
    let (one, many, prefix) = match origin {
        Some("hook-spool") => ("hook event log", "hook event logs", false),
        Some("browser-capture") => ("browser capture", "browser captures", false),
        Some("llm" | "codex-database" | "antigravity-database" | "tool-database") => {
            ("database copy", "database copies", true)
        }
        _ => ("file", "files", true),
    };
    let noun = if n == 1 { one } else { many };
    match origin.filter(|_| prefix) {
        Some(origin) => format!("{} {origin} {noun}", thousands(n)),
        None => format!("{} {noun}", thousands(n)),
    }
}

/// `2 Dec 2026 11:53 UTC`: a reply's sentences are composed without the
/// reader's zone, so the time says its own.
fn utc_minute(at: crate::Timestamp) -> String {
    jiff::Timestamp::from_millisecond(at.unix_ms())
        .map(|at| at.strftime("%-d %b %Y %H:%M UTC").to_string())
        .unwrap_or_default()
}

/// A count with thousands separators.
pub fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests;
