//! What a process has used, as the kernel counts it, and what one tool call
//! used by the counters read at its start and its end.
//!
//! Every counter runs from the process's start and only grows. It includes
//! what children the process has waited for used, so a child that starts and
//! exits between two readings is counted in the process that waited for it,
//! and the counters of a parent and its finished children must not be added.

use super::{HOOK_PREFIX, ProcessIdentity};
use crate::{Json, JsonExt};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The object holding a reading on a process line.
pub const PROCESS_READING: &str = "usage";
/// The object holding the harness process's reading on a hook line.
pub const HARNESS_READING: &str = "harness_usage";

/// One reading of a process's counters. An absent counter was not read; it
/// is never zero.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Counters {
    /// Bytes returned by read calls: files in the page cache, pipes and
    /// terminals included.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logical_read_bytes: Option<u64>,
    /// Bytes passed to write calls, whatever they were written to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logical_write_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_calls: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub write_calls: Option<u64>,
    /// Bytes the kernel fetched from storage for the process.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub storage_read_bytes: Option<u64>,
    /// Bytes the process caused to be sent to storage, counted when it
    /// changed the cached page.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub storage_write_bytes: Option<u64>,
    /// Counted storage writes that never happened, because the changed pages
    /// were dropped first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancelled_write_bytes: Option<u64>,
    /// Processor time, user and system.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_ms: Option<u64>,
}

impl Counters {
    /// The columns the index keeps them in, in the order of [`Self::values`].
    pub const NAMES: [&'static str; 8] = [
        "logical_read_bytes",
        "logical_write_bytes",
        "read_calls",
        "write_calls",
        "storage_read_bytes",
        "storage_write_bytes",
        "cancelled_write_bytes",
        "cpu_ms",
    ];

    pub fn values(&self) -> [Option<u64>; 8] {
        [
            self.logical_read_bytes,
            self.logical_write_bytes,
            self.read_calls,
            self.write_calls,
            self.storage_read_bytes,
            self.storage_write_bytes,
            self.cancelled_write_bytes,
            self.cpu_ms,
        ]
    }

    pub fn from_values(values: [Option<u64>; 8]) -> Self {
        let [
            logical_read_bytes,
            logical_write_bytes,
            read_calls,
            write_calls,
            storage_read_bytes,
            storage_write_bytes,
            cancelled_write_bytes,
            cpu_ms,
        ] = values;
        Self {
            logical_read_bytes,
            logical_write_bytes,
            read_calls,
            write_calls,
            storage_read_bytes,
            storage_write_bytes,
            cancelled_write_bytes,
            cpu_ms,
        }
    }

    /// What was used between `earlier` and this reading of one process. A
    /// counter that either reading lacks, or that shrank, is not known.
    pub fn since(&self, earlier: &Self) -> Self {
        let (now, before) = (self.values(), earlier.values());
        Self::from_values(std::array::from_fn(|i| now[i]?.checked_sub(before[i]?)))
    }
}

/// A reading as a line carries it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Reading {
    #[serde(flatten)]
    pub counters: Counters,
    /// Memory resident when it was read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resident_bytes: Option<u64>,
    /// When it was read, when that was before the line's own time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_at_ms: Option<i64>,
    /// Why counters are absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unavailable: Option<String>,
}

impl Reading {
    pub fn unavailable(reason: impl Into<String>) -> Self {
        Self {
            unavailable: Some(reason.into()),
            ..Self::default()
        }
    }

    fn of(data: &Json, name: &str) -> Option<Self> {
        let value = data.get(name)?;
        Some(serde_json::from_value(value.clone()).unwrap_or_else(|_| {
            Self::unavailable("the recorded counters are not in a form this version reads")
        }))
    }
}

/// The reading a process line or a hook line outside a tool call carries,
/// with the process it is of. A tool call's readings give its [`CallUsage`].
pub fn process_reading(kind: &str, data: &Json) -> Option<(ProcessIdentity, Reading)> {
    if let Some(event) = kind.strip_prefix(HOOK_PREFIX) {
        if edge(event).is_some() {
            return None;
        }
        let of = ProcessIdentity::from_line(data, "harness_pid", "harness_start")?;
        return Some((of, Reading::of(data, HARNESS_READING)?));
    }
    kind.strip_prefix(super::PROCESS_PREFIX)?;
    let of = ProcessIdentity::from_line(data, "pid", "start")?;
    Some((of, Reading::of(data, PROCESS_READING)?))
}

pub(super) enum Edge {
    Start,
    End,
}

/// Which end of a tool call a hook event reports.
pub(super) fn edge(event: &str) -> Option<Edge> {
    match event {
        "pre_tool_use" | "before_tool" | "pre_tool_call" => Some(Edge::Start),
        "post_tool_use" | "post_tool_use_failure" | "after_tool" | "post_tool_call" => {
            Some(Edge::End)
        }
        _ => None,
    }
}

/// A tool call whose start was read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct StartedCall {
    at: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    process: Option<ProcessIdentity>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reading: Option<Reading>,
    /// Another call of the session ran during it.
    overlapped: bool,
    /// The turn it started in is over, so nothing says it still runs.
    left: bool,
}

/// What the harness process and the children it waited for used between a
/// tool call's start and end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallUsage {
    pub call_id: String,
    pub process: ProcessIdentity,
    /// Empty when the call's start was not seen.
    pub started_at: Option<i64>,
    pub ended_at: i64,
    pub overlapped: bool,
    pub used: Counters,
    pub unavailable: Option<String>,
}

/// The tool calls of a session that have started and not ended.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunningCalls(BTreeMap<String, StartedCall>);

impl RunningCalls {
    /// Takes one live event, in session order, and gives what a call that it
    /// ends used. A line from before counters were recorded gives nothing.
    pub fn apply(&mut self, kind: &str, at: i64, data: &Json) -> Option<CallUsage> {
        let event = kind.strip_prefix(HOOK_PREFIX)?;
        let Some(edge) = edge(event) else {
            match event {
                "session_start" | "session_end" => self.0.clear(),
                "stop" | "after_agent" | "stop_failure" | "interrupt" => {
                    for call in self.0.values_mut() {
                        call.left = true;
                    }
                }
                _ => {}
            }
            return None;
        };
        let id = data.str("tool_use_id").filter(|id| !id.is_empty())?;
        let process = ProcessIdentity::from_line(data, "harness_pid", "harness_start");
        let reading = Reading::of(data, HARNESS_READING);
        match edge {
            Edge::Start => {
                // Two installed hooks can report one start: the later reading
                // leaves less of the hooks' own work in the call.
                let before = self.0.remove(id);
                let mut overlapped = before.is_some_and(|call| call.overlapped);
                for call in self.0.values_mut().filter(|call| !call.left) {
                    call.overlapped = true;
                    overlapped = true;
                }
                self.0.insert(
                    id.to_owned(),
                    StartedCall {
                        at,
                        process,
                        reading,
                        overlapped,
                        left: false,
                    },
                );
                None
            }
            Edge::End => {
                let started = self.0.remove(id);
                let (process, end) = (process?, reading?);
                let mut usage = CallUsage {
                    call_id: id.to_owned(),
                    started_at: started.as_ref().map(|call| call.at),
                    ended_at: at,
                    overlapped: started.as_ref().is_some_and(|call| call.overlapped),
                    used: Counters::default(),
                    unavailable: None,
                    process,
                };
                match started {
                    None => usage.unavailable = Some("the call's start was not recorded".into()),
                    Some(call) if call.process.as_ref() != Some(&usage.process) => {
                        usage.unavailable =
                            Some("another harness process ended the call than started it".into());
                    }
                    Some(call) => match call.reading {
                        None => {
                            usage.unavailable =
                                Some("no counters were read at the call's start".into());
                        }
                        Some(start) => {
                            usage.used = end.counters.since(&start.counters);
                            usage.unavailable = end.unavailable.or(start.unavailable);
                        }
                    },
                }
                Some(usage)
            }
        }
    }
}

#[cfg(test)]
mod tests;
