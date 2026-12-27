//! Where a repository's HEAD went during a tool call, by Git's own log.
//!
//! Git appends one line to a worktree's HEAD log at every move of HEAD, with
//! both full commit IDs. A hook reads the log's size before a call and its
//! last entries after it. An entry past the first size appeared during the
//! call. That does not say the call made it: another process can move the same
//! HEAD at the same time, and some leave no hook line at all (a person in a
//! terminal, a job, a command left running by an earlier call).

use super::HOOK_PREFIX;
use super::usage::{Edge, edge};
use crate::{Json, JsonExt};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The object holding the HEAD logs on a tool call's hook lines.
pub const HEAD_LOG: &str = "head_log";
/// The most directories one hook line reads.
pub const MOST_DIRECTORIES: usize = 8;

/// Why a call that ran Git somewhere unread may overlap any other's entries.
pub const UNRESOLVED: &str = "the command runs Git in a directory it does not name outright";
pub const CUT: &str = "the command names more directories than one hook line reads";
/// A call that failed where no hook reports failures, was stopped or refused.
pub const NO_END: &str = "no hook line reported the call's end";

/// What one hook line saw.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeadLogs {
    /// One per worktree among the directories the call names.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub logs: Vec<HeadLog>,
    /// The named directories that were in no repository. A worktree found in
    /// one of them at the call's end was made during the call.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outside: Vec<String>,
    /// The command runs Git in a directory it does not name outright.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unresolved: bool,
    /// Directories named beyond [`MOST_DIRECTORIES`], which were not read.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub omitted: usize,
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde passes a reference"
)]
fn is_zero(n: &usize) -> bool {
    *n == 0
}

/// One worktree's HEAD log as a hook found it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeadLog {
    /// The log's path. It names the worktree: each has its own.
    pub log: String,
    /// The directory it was found from, as the call names it.
    pub directory: String,
    /// Bytes up to the end of the last whole line; zero when there is no log
    /// yet, absent when it could not be read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
    /// Where the entries given start: everything from here to `size` is in
    /// `entries`. Absent on the line before a call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub entries: Vec<HeadMove>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unavailable: Option<String>,
}

/// One entry of a HEAD log, without the committer's name and address and
/// without the subject.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeadMove {
    /// The byte its line starts at.
    pub position: u64,
    pub before: String,
    pub after: String,
    /// Unix seconds, as Git writes them.
    pub at: i64,
    /// What moved HEAD, as Git names it: `commit (amend)`, `rebase (pick)`.
    pub action: String,
}

impl HeadMove {
    /// Reads one line of a HEAD log.
    pub fn parse(position: u64, line: &str) -> Option<Self> {
        let (who, message) = line.split_once('\t').unwrap_or((line, ""));
        let (before, rest) = who.split_once(' ')?;
        let (after, rest) = rest.split_once(' ')?;
        let id = |id: &str| {
            matches!(id.len(), 40 | 64)
                && id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        };
        // The name may hold anything but `>`, so the time follows the last one.
        let at = rest.rsplit_once('>')?.1.split_whitespace().next()?;
        (id(before) && id(after)).then(|| Self {
            position,
            before: before.to_owned(),
            after: after.to_owned(),
            at: at.parse().unwrap_or_default(),
            action: message.split(':').next().unwrap_or("").to_owned(),
        })
    }

    /// Whether HEAD came to a commit this entry's action creates. A checkout
    /// or a reset goes to one that was there.
    pub fn creates(&self) -> bool {
        let word = self.action.split([' ', '(']).next().unwrap_or("");
        match word {
            "commit" | "cherry-pick" | "revert" | "am" => true,
            // `rebase (start)` and `(finish)` only move; a fast-forward too.
            "rebase" => !self.action.contains("(start)") && !self.action.contains("(finish)"),
            _ => false,
        }
    }
}

/// What the hook lines around one call say of one HEAD log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeadWindow {
    pub call_id: String,
    /// Empty for a call that ran Git where no hook could look.
    pub log: String,
    /// Empty when the call's start was not seen.
    pub started_at: Option<i64>,
    pub ended_at: i64,
    /// Why the entries during the call are not known; absent when they are.
    pub unavailable: Option<String>,
    pub moves: Vec<HeadMove>,
}

/// The tool calls of a session that have started and not ended.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenWindows(BTreeMap<String, Started>);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Started {
    at: i64,
    /// The subagent that made the call; absent for the session's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    agent: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    logs: Option<HeadLogs>,
}

impl OpenWindows {
    /// Takes one live event, in session order, and gives the windows of the
    /// calls that it ends. Lines from before HEAD logs were read give none.
    pub fn apply(&mut self, kind: &str, at: i64, data: &Json) -> Vec<HeadWindow> {
        let Some(event) = kind.strip_prefix(HOOK_PREFIX) else {
            return Vec::new();
        };
        let agent = data.str("agent_id").filter(|id| !id.is_empty());
        let Some(edge) = edge(event) else {
            return match event {
                // A compaction starts the session again under its subagents.
                "session_start" if data.str("source") != Some("compact") => self.leave(at, None),
                "session_end" => self.leave(at, None),
                // An agent waits for its calls, so none outlives its turn. A
                // prompt is no such end: one can arrive during a turn.
                "stop" | "stop_failure" | "interrupt" | "subagent_stop" | "after_agent" => {
                    self.leave(at, Some(agent))
                }
                _ => Vec::new(),
            };
        };
        let Some(id) = data.str("tool_use_id").filter(|id| !id.is_empty()) else {
            return Vec::new();
        };
        let logs = data
            .get(HEAD_LOG)
            .and_then(|logs| serde_json::from_value(logs.clone()).ok());
        match edge {
            Edge::Start => {
                let agent = agent.map(str::to_owned);
                self.0.insert(id.to_owned(), Started { at, agent, logs });
                Vec::new()
            }
            Edge::End => {
                let start = self.0.remove(id);
                let end: Option<HeadLogs> = logs;
                if end.is_none() && start.as_ref().is_none_or(|start| start.logs.is_none()) {
                    return Vec::new();
                }
                windows(id, start, at, end.unwrap_or_default())
            }
        }
    }

    /// Ends the calls of one agent, or of all, that nothing reported the end
    /// of. What they did is not known, and they may have moved any HEAD they
    /// could reach.
    fn leave(&mut self, at: i64, of: Option<Option<&str>>) -> Vec<HeadWindow> {
        let mut found = Vec::new();
        self.0.retain(|id, start| {
            if of.is_some_and(|agent| agent != start.agent.as_deref()) {
                return true;
            }
            let Some(logs) = &start.logs else {
                return false;
            };
            let unread = logs.unresolved || logs.omitted > 0;
            let read = logs.logs.iter().map(|log| log.log.as_str());
            found.extend(read.chain(unread.then_some("")).map(|log| HeadWindow {
                call_id: id.clone(),
                log: log.to_owned(),
                started_at: Some(start.at),
                ended_at: at,
                unavailable: Some(NO_END.into()),
                moves: Vec::new(),
            }));
            false
        });
        found
    }
}

fn windows(call_id: &str, start: Option<Started>, ended_at: i64, end: HeadLogs) -> Vec<HeadWindow> {
    let started_at = start.as_ref().map(|start| start.at);
    let before = start.and_then(|start| start.logs);
    let window = |log: &str, seen: Result<Vec<HeadMove>, String>| {
        let (moves, unavailable) = match seen {
            Ok(moves) => (moves, None),
            Err(reason) => (Vec::new(), Some(reason)),
        };
        HeadWindow {
            call_id: call_id.to_owned(),
            log: log.to_owned(),
            started_at,
            ended_at,
            unavailable,
            moves,
        }
    };
    let mut found: Vec<HeadWindow> = end
        .logs
        .iter()
        .map(|log| window(&log.log, during(before.as_ref(), log)))
        .collect();
    // A log read before the call and gone after it: a removed worktree.
    for log in before.iter().flat_map(|logs| &logs.logs) {
        if !end.logs.iter().any(|end| end.log == log.log) {
            found.push(window(
                &log.log,
                Err("the HEAD log was not read at the call's end".into()),
            ));
        }
    }
    let either = |test: fn(&HeadLogs) -> bool| test(&end) || before.as_ref().is_some_and(test);
    if either(|logs| logs.unresolved) {
        found.push(window("", Err(UNRESOLVED.into())));
    } else if either(|logs| logs.omitted > 0) {
        found.push(window("", Err(CUT.into())));
    }
    found
}

/// The entries of `end` that were not there before the call.
fn during(before: Option<&HeadLogs>, end: &HeadLog) -> Result<Vec<HeadMove>, String> {
    let before = before.ok_or("the HEAD log was not read at the call's start")?;
    let (Some(size), Some(from)) = (end.size, end.from) else {
        return Err(end
            .unavailable
            .clone()
            .unwrap_or_else(|| "the HEAD log was not read".into()));
    };
    let was = match before.logs.iter().find(|log| log.log == end.log) {
        None if before.outside.contains(&end.directory) => 0,
        // The call's directory can differ between its two lines.
        None => return Err("the HEAD log was not read at the call's start".into()),
        Some(log) => log.size.ok_or_else(|| {
            log.unavailable
                .clone()
                .unwrap_or_else(|| "the HEAD log was not read".into())
        })?,
    };
    if size < was {
        return Err("the HEAD log got shorter during the call".into());
    }
    if from > was {
        return Err("the HEAD log grew by more than one hook line reads".into());
    }
    Ok(end
        .entries
        .iter()
        .filter(|entry| entry.position >= was)
        .cloned()
        .collect())
}

#[cfg(test)]
mod tests;
