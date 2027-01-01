//! Interpret the same observations for cold starts, restarts and stored replays.
//! The daemon can settle even if some of the requested population is missing.
use super::super::{compare, sql};
use super::*;

pub(super) struct Verdict {
    pub outcome: &'static str,
    pub failure: Option<String>,
    pub incomplete_imports: usize,
    pub gaps: Vec<Value>,
}

impl Verdict {
    pub fn judge(
        stopped: &'static str,
        failure: Option<String>,
        imports: &[Value],
        gaps: Vec<Value>,
        status: &Value,
        expected: Option<u64>,
    ) -> Self {
        let incomplete_imports = imports
            .iter()
            .filter(|item| item["incomplete"] == true)
            .count();
        let mut result = Self {
            outcome: stopped,
            failure,
            incomplete_imports,
            gaps,
        };
        if !matches!(stopped, "completed" | "window") {
            return result;
        }
        let store = &status["store"];
        if incomplete_imports > 0 {
            result.outcome = "imports_incomplete";
        } else if !result.gaps.is_empty() {
            result.outcome = "sources_incomplete";
        } else if let Some(expected) = expected
            && (store["messages"] != expected
                || store["summaries_pending"] != 0
                || store["search_pending"] != 0)
        {
            result.outcome = "failed";
            result.failure = Some(format!(
                "expected {expected} settled messages, observed {}",
                store["messages"]
            ));
        }
        result
    }

    pub fn covered(&self) -> bool {
        self.incomplete_imports == 0 && self.gaps.is_empty()
    }

    pub fn check(&self, workload: &str, path: &Path) -> Result<(), String> {
        if matches!(self.outcome, "completed" | "window") {
            return Ok(());
        }
        Err(format!(
            "{workload} {}: {} (report {})",
            self.outcome,
            self.failure.as_deref().unwrap_or("incomplete work"),
            path.display()
        ))
    }
}

pub(super) struct Trace<'a> {
    pub observations: &'a [Observation],
    pub imports: &'a [Value],
    pub imports_done: Option<f64>,
    pub restarts: &'a [Value],
    pub timings: &'a [foreground::ReadTiming],
    pub first_status_seconds: f64,
    pub end_seconds: f64,
    pub accounting: Accounting,
    pub idle: Option<Accounting>,
    pub memory_events: MemoryEvents,
    pub instructions: Option<f64>,
    pub reparsed_chains: Option<u64>,
}

pub(super) struct Measurement {
    pub figures: Figures,
    pub input_bytes: Option<u64>,
    pub accepted_inputs_settled_seconds: Option<f64>,
    pub time_left: Value,
    pub reads: Value,
}

impl Trace<'_> {
    pub fn measure(
        self,
        archive: &Path,
        sample: Option<&Sample>,
        last_process: &str,
        last_status: &Value,
        verdict: &Verdict,
    ) -> Measurement {
        let Self {
            observations,
            imports,
            imports_done,
            restarts,
            timings,
            first_status_seconds,
            end_seconds,
            accounting,
            idle,
            memory_events,
            instructions,
            reparsed_chains,
        } = self;
        let found = milestones(observations, imports_done);
        let covered = verdict.covered();
        let converged = found.converged.filter(|_| verdict.outcome == "completed");
        let mut figures = Figures::default();
        let input_bytes = if let Some(sample) = sample {
            Some(sample.bytes)
        } else {
            store_number(last_status, "stored_bytes")
        }
        .filter(|bytes| *bytes > 0);
        accounting_figures(&mut figures, accounting, instructions, input_bytes);
        memory_figures(&mut figures, memory_events);
        if let Some(idle) = idle {
            figures.phase("idle.", idle);
        }
        // The most the archive took at any poll, with what was removed later.
        figures.work(
            "archive_peak_bytes",
            observations
                .iter()
                .map(|o| o.archive_files.values().sum::<u64>())
                .max()
                .map(|bytes| bytes as f64),
        );
        if let Some((files, input)) = observations
            .last()
            .map(|o| &o.archive_files)
            .zip(input_bytes)
        {
            for (name, bytes) in files {
                figures.work(
                    format!("files.{name}_per_input_byte"),
                    Some(*bytes as f64 / input as f64),
                );
            }
        }
        // The writer's own record, with the per-message and per-byte figures
        // that compare runs of any size.
        // A daemon that ended before the stop request may already have written
        // its counters. Never take them from an earlier process after a restart.
        counter_figures(&mut figures, last_status);
        let writer = unit::writer_record(last_process);
        for (name, value) in &writer {
            figures.work(format!("writer.{name}"), Some(*value));
        }
        if let Some(messages) = writer.get("messages").filter(|m| **m > 0.0) {
            for (name, per) in [
                ("statements", "statements_per_message"),
                ("vm_steps", "vm_steps_per_message"),
                ("pages_written", "pages_written_per_message"),
            ] {
                figures.work(
                    format!("writer.{per}"),
                    writer.get(name).map(|v| v / messages),
                );
            }
            if let Some(files) = observations.last().map(|o| &o.archive_files) {
                figures.work(
                    "index_bytes_per_message",
                    files.get("index").map(|b| *b as f64 / messages),
                );
            }
        }
        // The daemon's own counters since it started, as it reports them.
        for (name, value) in product_counters(&last_status["since_start"]) {
            figures.work(format!("product.{name}"), Some(value));
        }
        figures.work(
            "archive_bytes_per_input_byte",
            input_bytes
                .map(|bytes| entry_sizes(archive).values().sum::<u64>() as f64 / bytes as f64),
        );
        figures.work(
            "sessions",
            store_number(last_status, "sessions").map(|n| n as f64),
        );
        figures.work(
            "messages",
            store_number(last_status, "messages").map(|n| n as f64),
        );
        if let Some(messages) = store_number(last_status, "messages").filter(|n| *n > 0) {
            figures.work(
                "bytes_written_per_stored_message",
                accounting
                    .written_bytes
                    .map(|bytes| bytes as f64 / messages as f64),
            );
            figures.time(
                "messages_per_second",
                converged.map(|seconds| messages as f64 / seconds),
            );
        }
        figures.time("first_status_seconds", Some(first_status_seconds));
        figures.time("parsed_seconds", found.parsed.filter(|_| covered));
        figures.time(
            "search_complete_seconds",
            found.search_complete.filter(|_| covered),
        );
        figures.time(
            "summaries_complete_seconds",
            found.summaries_complete.filter(|_| covered),
        );
        figures.time("converged_seconds", converged);
        for (origin, seconds) in &found.first_session {
            figures.time(format!("first_session.{origin}"), Some(*seconds));
        }
        for (origin, seconds) in &found.newest_session_complete {
            figures.time(format!("newest_session_complete.{origin}"), Some(*seconds));
        }
        for (index, import) in imports.iter().enumerate() {
            let took = import["returned_seconds"]
                .as_f64()
                .zip(import["offered_seconds"].as_f64())
                .map(|(r, o)| r - o);
            figures.time(format!("import.{index}.seconds"), took);
        }
        if let Some(chains) = reparsed_chains {
            figures.work("reparse.chains", Some(chains as f64));
        }
        for (index, restart) in restarts.iter().enumerate() {
            figures.time(
                format!("restart.{index}.back_where_it_was_seconds"),
                restart["back_where_it_was_seconds"].as_f64(),
            );
            figures.work(
                format!("restart.{index}.cpu_seconds_getting_back"),
                restart["spent_getting_back"]["cpu_seconds"].as_f64(),
            );
            figures.work(
                format!("restart.{index}.read_bytes_getting_back"),
                restart["spent_getting_back"]["read_bytes"].as_f64(),
            );
        }
        // The maximum across daemon lifetimes, including before a restart.
        let max_wait = observations
            .iter()
            .filter_map(|o| o.status.as_ref()?["since_start"]["max_parse_wait_ms"].as_u64())
            .max();
        figures.time(
            "max_parse_wait_seconds",
            max_wait.map(|ms| ms as f64 / 1000.0),
        );
        let reads = foreground::read_figures(&mut figures, timings);
        let time_left = time_left_check(observations, converged);
        for (point, check) in time_left["at"].as_object().into_iter().flatten() {
            figures.time(
                format!("time_left.at_{point}.actual_over_midpoint"),
                check["actual_over_midpoint"].as_f64(),
            );
        }
        figures.time("wall_seconds", Some(converged.unwrap_or(end_seconds)));
        figures.time("elapsed_seconds", Some(end_seconds));

        Measurement {
            figures,
            input_bytes,
            reads,
            time_left,
            accepted_inputs_settled_seconds: found.converged.filter(|_| !covered),
        }
    }
}

pub(super) fn writer_costs(
    figures: &mut Figures,
    args: &ColdArgs,
    dir: &Path,
    archive: &Path,
    last_status: &Value,
    settled: bool,
    reindex: bool,
) -> Result<Value, String> {
    let mut statement_costs = Value::Null;
    if args.writer_profile {
        let path = dir.join("writer.json");
        if path.exists() {
            let contents = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let sql: Value = serde_json::from_slice(&contents).map_err(|e| e.to_string())?;
            statement_costs = sql::costs(&sql, &archive.join("index/index.db"))?;
            let messages = store_number(last_status, "messages").filter(|count| *count > 0);
            for key in [
                "vm_steps",
                "full_scan_steps",
                "busy_wait_us",
                "busy_retries",
                "wal_frames",
            ] {
                let value = sql[key].as_f64();
                figures.work(format!("sqlite.{key}"), value);
                if settled && reindex && key != "wal_frames" {
                    figures.work(
                        format!("sqlite.{key}_per_visible_message"),
                        value.zip(messages).map(|(n, count)| n / count as f64),
                    );
                }
            }
            if args.expected_messages.is_some() && sql["vm_steps"].as_u64().unwrap_or_default() == 0
            {
                return Err("no measured writer statements".into());
            }
        } else if args.expected_messages.is_some() {
            return Err("missing writer profile".into());
        }
    }
    if let Some((seconds, sql)) = compare::slow_writer(last_status) {
        figures.time(
            "sqlite.longest_statement_lower_bound_seconds",
            Some(seconds),
        );
        eprintln!("slow writer statement took at least {seconds:.2}s across executions: {sql}");
    }

    Ok(statement_costs)
}

/// Whether status lists anything of `kinds` that replies lack until its work
/// in hand ends.
fn missing_any(status: &Value, kinds: &[&str]) -> bool {
    rows(status)
        .flat_map(|row| row["missing"].as_array().into_iter().flatten())
        .any(|m| m["kind"].as_str().is_some_and(|k| kinds.contains(&k)))
}

/// Status's work in hand, which it leaves out when there is none.
fn rows(status: &Value) -> impl Iterator<Item = &Value> {
    status["work"].as_array().into_iter().flatten()
}

/// Missing work that means some stored or discovered file is not read.
const UNREAD: &[&str] = &[
    "folders_being_checked",
    "files_not_read",
    "files_read_again",
    "new_lines_not_read",
    "index_building",
];

/// Whether status shows the watched folders being checked.
fn checking(status: &Value) -> bool {
    missing_any(status, &["folders_being_checked"])
}

/// What a poll is judged by: its status, and whether an earlier poll (or
/// this one) showed the first check of the watched folders finished. The
/// daemon checks the folders again every few seconds, and status names
/// each later check `folders_being_checked` too, which is not missing work
/// once the first check is done.
#[derive(Debug, Clone, Copy)]
pub struct Judged<'a> {
    pub status: &'a Value,
    pub walked: bool,
}

impl Judged<'_> {
    fn unread(&self) -> &'static [&'static str] {
        if self.walked { &UNREAD[1..] } else { UNREAD }
    }

    /// Parsing settles independently of search and session details.
    pub fn parsed(&self) -> bool {
        // Replaying stored originals never scans source folders. Waiting
        // for caught_up there would fold all summary time into parsing.
        let initial_scan_ended = self.walked
            || self.status["caught_up"] == true
            || self.status["sources"]["watching"] == false;
        initial_scan_ended
            && self.status["store"].is_object()
            && !missing_any(self.status, self.unread())
    }

    pub fn searched(&self) -> bool {
        self.parsed()
            && !missing_any(self.status, &["search_text"])
            && self.status["store"]["search_pending"] == 0
    }

    pub fn summarized(&self) -> bool {
        self.parsed()
            && !missing_any(self.status, &["session_details"])
            && self.status["store"]["summaries_pending"] == 0
            && self.status["store"]["messages"].is_u64()
    }
}

/// One poll of a running daemon.
#[derive(Debug, Clone, Default)]
pub struct Observation {
    pub seconds: f64,
    pub status: Option<Value>,
    pub origins: BTreeMap<String, u64>,
    pub newest: BTreeMap<String, String>,
    /// Bytes of each top-level entry of the archive directory (databases,
    /// their logs, search files, segments), for write rates per file.
    pub archive_files: BTreeMap<String, u64>,
}

impl Observation {
    pub(super) fn to_json(&self) -> Value {
        json!({"seconds": self.seconds, "status": self.status,
               "sessions_by_origin": self.origins, "newest_session_by_origin": self.newest,
               "archive_files": self.archive_files})
    }
}

/// A short-lived reservation may have returned to zero by the last poll.
/// Keep the first observation of each maximum, with the process reading
/// from that same status. Missing usage is distinct from observed zero.
pub(super) fn sampled_memory(observations: &[Observation]) -> Value {
    let mut peaks = BTreeMap::new();
    for poll in observations {
        let Some(memory) = poll.status.as_ref().map(|s| &s["memory"]) else {
            continue;
        };
        let Some(components) = memory["components"].as_array() else {
            continue;
        };
        for component in components {
            let (Some(name), Some(bytes)) =
                (component["name"].as_str(), component["used_bytes"].as_u64())
            else {
                continue;
            };
            if peaks.get(name).is_some_and(|(prior, _, _)| *prior >= bytes) {
                continue;
            }
            peaks.insert(
                name,
                (
                    bytes,
                    poll.seconds,
                    memory["process"]["anonymous_bytes"].as_u64(),
                ),
            );
        }
    }
    Value::Object(peaks.into_iter().map(|(name, (bytes, seconds, anonymous))| {
        (name.to_owned(), json!({"used_bytes":bytes, "seconds":seconds, "process_anonymous_bytes":anonymous}))
    }).collect())
}

#[test]
fn memory_maxima_keep_the_corresponding_poll_even_after_settlement() {
    let poll = |seconds, reserved, cache, anonymous: Option<u64>| Observation {
        seconds,
        status: Some(json!({"memory":{"components":[
            {"name":"reserved","used_bytes":reserved},
            {"name":"cache","used_bytes":cache},
            {"name":"unused","used_bytes":0},
            {"name":"unmeasured","limit_bytes":100}],
            "process":{"anonymous_bytes":anonymous}}})),
        ..Observation::default()
    };
    let peaks = sampled_memory(&[
        poll(1., 90, 12, Some(120)),
        Observation::default(),
        poll(3., 90, 15, Some(125)),
        poll(4., 0, 17, None),
    ]);
    assert_eq!(
        peaks,
        json!({
            "reserved":{"used_bytes":90,"seconds":1.0,"process_anonymous_bytes":120},
            "cache":{"used_bytes":17,"seconds":4.0,"process_anonymous_bytes":null},
            "unused":{"used_bytes":0,"seconds":1.0,"process_anonymous_bytes":120}
        })
    );
}

/// When each end state was first seen.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Milestones {
    pub parsed: Option<f64>,
    pub search_complete: Option<f64>,
    pub summaries_complete: Option<f64>,
    /// The first poll that showed the daemon caught up.
    pub converged: Option<f64>,
    /// When an origin first had a readable session.
    pub first_session: BTreeMap<String, f64>,
    /// When an origin's most recently active session first read as it does
    /// at the end of the run.
    pub newest_session_complete: BTreeMap<String, f64>,
}

/// The milestones of a run's polls. Status milestones count only from
/// `imports_done` (`None`: the imports never returned).
pub fn milestones(observations: &[Observation], imports_done: Option<f64>) -> Milestones {
    let mut found = Milestones::default();
    let last_newest = observations
        .iter()
        .rev()
        .find(|o| !o.newest.is_empty())
        .map(|o| &o.newest);
    let mut walked = false;
    for observation in observations {
        for (origin, count) in &observation.origins {
            if *count > 0 {
                found
                    .first_session
                    .entry(origin.clone())
                    .or_insert(observation.seconds);
            }
        }
        if let Some(last) = last_newest {
            for (origin, newest) in &observation.newest {
                if last.get(origin) == Some(newest) {
                    found
                        .newest_session_complete
                        .entry(origin.clone())
                        .or_insert(observation.seconds);
                }
            }
        }
        let Some(status) = observation.status.as_ref() else {
            continue;
        };
        // A scan seen before the last import still establishes that later
        // checks are routine. Never rescan the trace for each new poll.
        walked |= !checking(status)
            && (caught_up(status) || status["full_scans"].as_u64().is_some_and(|count| count > 0));
        if !imports_done.is_some_and(|done| observation.seconds >= done) {
            continue;
        }
        let first = |slot: &mut Option<f64>, reached: bool| {
            if reached && slot.is_none() {
                *slot = Some(observation.seconds);
            }
        };
        let judged = Judged { status, walked };
        first(&mut found.parsed, judged.parsed());
        first(&mut found.search_complete, judged.searched());
        first(&mut found.summaries_complete, judged.summarized());
        first(&mut found.converged, caught_up(status));
    }
    found
}

/// How status's time-left estimate (the longest `left_seconds` of the work
/// replies wait for, soonest and latest) compared with the time actually left until convergence: at 10%,
/// 50% and 90% of the run, the estimate shown by the last poll at or before
/// that point, whether the actual time left fell inside it, and the actual
/// over the estimate's midpoint; the share of polls that gave no number,
/// and when the first number came. For the kind counted in messages, its
/// pending messages against the messages the daemon wrote from that poll to
/// convergence (`counters.writer.messages`, including retries, within one process).
pub fn time_left_check(observations: &[Observation], converged: Option<f64>) -> Value {
    let Some(end) = converged else {
        return Value::Null;
    };
    let polls: Vec<(&Observation, Vec<&Value>)> = observations
        .iter()
        .filter(|o| o.seconds <= end)
        .filter_map(|o| {
            let waited = rows(o.status.as_ref()?).filter(|row| row["missing"].is_array());
            Some((o, waited.collect::<Vec<_>>())).filter(|(_, waited)| !waited.is_empty())
        })
        .collect();
    // The work runs at once: the longest, unless some has no number.
    let range = |waited: &[&Value]| {
        waited
            .iter()
            .try_fold((0.0_f64, 0.0_f64), |(soonest, latest), row| {
                let left = &row["left_seconds"];
                Some((
                    soonest.max(left[0].as_f64()?),
                    latest.max(left[1].as_f64()?),
                ))
            })
    };
    let written = |o: &Observation| {
        o.status.as_ref().and_then(|s| {
            Some((
                s["pid"].as_u64()?,
                s["counters"]["writer"]["messages"].as_u64()?,
            ))
        })
    };
    let written_at_end = observations
        .iter()
        .filter(|o| o.seconds >= end)
        .find_map(written);
    let mut at = serde_json::Map::new();
    for (name, fraction) in [("10", 0.1), ("50", 0.5), ("90", 0.9)] {
        let point = end * fraction;
        let Some((poll, left)) = polls
            .iter()
            .rev()
            .find(|(o, l)| o.seconds <= point && range(l).is_some())
        else {
            continue;
        };
        let (soonest, latest) = range(left).expect("found with a range");
        let actual = end - poll.seconds;
        let messages = left.iter().find(|row| row["unit"] == "messages").map(|row| {
            let pending = row["total"].as_u64().zip(row["done"].as_u64());
            let remaining = written_at_end.zip(written(poll))
                .filter(|((end_pid, _), (pid, _))| end_pid == pid)
                .and_then(|((_, end), (_, start))| end.checked_sub(start));
            json!({"pending": pending.map(|(total, done)| total - done), "estimated": row["estimated"],
                   "written_until_converged": remaining.map(|n| n as f64)})
        });
        at.insert(
            name.into(),
            json!({
                "poll_seconds": poll.seconds, "soonest": soonest, "latest": latest,
                "actual_left": actual, "inside": soonest <= actual && actual <= latest,
                "actual_over_midpoint": actual / ((soonest + latest) / 2.0).max(1e-9),
                "messages": messages,
            }),
        );
    }
    let without = polls.iter().filter(|(_, l)| range(l).is_none()).count();
    json!({
        "at": at,
        "polls": polls.len(),
        "share_without_a_number": without as f64 / polls.len().max(1) as f64,
        "first_number_seconds": polls.iter().find(|(_, l)| range(l).is_some()).map(|(o, _)| o.seconds),
    })
}

/// Figures every daemon workload reports from its units' accounting.
fn accounting_figures(
    figures: &mut Figures,
    accounting: Accounting,
    instructions: Option<f64>,
    input_bytes: Option<u64>,
) {
    let per_input = |bytes: Option<u64>| {
        bytes
            .zip(input_bytes)
            .map(|(b, input)| b as f64 / input as f64)
    };
    figures.phase("", accounting);
    figures.work("instructions", instructions);
    figures.work("read_per_input_byte", per_input(accounting.read_bytes));
    figures.work(
        "written_per_input_byte",
        per_input(accounting.written_bytes),
    );
    figures.work(
        "memory_peak_bytes",
        accounting.memory_peak.map(|b| b as f64),
    );
}

/// How often the daemon's memory reached the unit's limits.
fn memory_figures(figures: &mut Figures, events: MemoryEvents) {
    figures.work("memory.max_events", Some(events.max as f64));
    figures.work("memory.high_events", Some(events.high as f64));
    figures.work("memory.oom_kills", Some(events.oom_kill as f64));
}

#[cfg(test)]
mod tests;
