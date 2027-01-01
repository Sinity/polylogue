//! The live summary: each session's live events (hook, process, registry
//! and git lines with a time) folded in row order, which is their time (they
//! name no message), then the line's place in its input, then its ID, so
//! lines at one instant fold alike in every arrival order and a rebuild
//! orders them as catch-up does. The fold gives the session's `live_facts`
//! ([`polylogue_model::live::apply_live_event`]); the intervals each event
//! closes go to `live_interval` and process lines to `process`, each row
//! with the place of the event that wrote it, so a run from a stored state
//! replaces exactly the rows the events after that state wrote.

use super::Output;
use super::ordered::{Context, Key, OrderedSummary, ResumeCheck, SessionRow};
use crate::Result;
use crate::cell::Cell;
use polylogue_model::Json;
use polylogue_model::live::head_log::{HeadWindow, OpenWindows};
use polylogue_model::live::usage::{self, CallUsage, Counters, Reading, RunningCalls};
use polylogue_model::live::{self, LiveFacts, LiveInterval, ProcessIdentity};
use rusqlite::{Connection, OptionalExtension, params};

pub(crate) struct Live;

#[derive(Default, serde::Serialize, serde::Deserialize)]
pub(crate) struct State {
    facts: LiveFacts,
    #[serde(default)]
    calls: RunningCalls,
    #[serde(default)]
    windows: OpenWindows,
}

/// What a run of the live summary writes: the intervals and process lines
/// of the events it folded, each with the event's place, and the facts
/// after every event.
#[derive(Default)]
pub(crate) struct LiveSummaryOutput {
    intervals: Vec<(LiveInterval, Key)>,
    lines: Vec<(String, i64, Json, Key)>,
    usage: Vec<UsageRow>,
    windows: Vec<(HeadWindow, Key)>,
    facts: Option<LiveFacts>,
}

impl LiveSummaryOutput {
    /// Applying this suffix removes later openings and endings, then
    /// writes process lines in order. Even a session end has a line.
    pub(super) fn process_bound(&self, after: &Key) -> Key {
        self.lines
            .last()
            .map_or_else(|| after.clone(), |line| line.3.clone())
    }

    /// Process lines depend on the event alone. Keep replaying the other
    /// live outputs from the checkpoint, including interval and usage state.
    pub(super) fn skip_published_processes(&mut self, from: &Key) {
        let n = self.lines.partition_point(|line| &line.3 < from);
        self.lines.drain(..n);
    }

    /// The interval and process streams each follow session order.
    pub(super) fn first_row(&self) -> Option<&Key> {
        self.intervals
            .first()
            .map(|(_, key)| key)
            .into_iter()
            .chain(self.lines.first().map(|(_, _, _, key)| key))
            .min()
    }
}

#[test]
fn a_process_or_session_end_advances_the_process_bound() {
    let mut out = LiveSummaryOutput::default();
    let before = Key(vec![1]);
    assert_eq!(out.process_bound(&before), before);
    for (n, kind) in [(2, "process_started"), (3, SESSION_END)] {
        let key = Key(vec![n]);
        out.lines
            .push((kind.to_owned(), 42, Json::Null, key.clone()));
        assert_eq!(out.process_bound(&before), key);
    }
    let changed = Key(vec![3]);
    out.skip_published_processes(&changed);
    assert_eq!(out.first_row(), Some(&changed));
    assert_eq!(out.process_bound(&before), changed);
}

impl OrderedSummary for Live {
    type State = State;
    const NAME: &'static str = "live";
    const VERSION: i64 = 3;

    fn step(
        state: &mut State,
        row: &SessionRow,
        cx: &Context<'_>,
        out: &mut Output,
    ) -> Result<ResumeCheck> {
        let SessionRow::Event(e) = row else {
            return Ok(ResumeCheck::Continue);
        };
        // A line without a time cannot be ordered against the others.
        let Some(at) = e.at.filter(|_| live::is_live_event(&e.kind)) else {
            return Ok(ResumeCheck::Continue);
        };
        let data: Json = cx.json(e.data)?;
        let closed = live::apply_live_event(&mut state.facts, &e.kind, at, &data);
        out.live
            .intervals
            .extend(closed.into_iter().map(|i| (i, e.key.clone())));
        out.live
            .usage
            .extend(usage_rows(&mut state.calls, &e.kind, at, &data, &e.key));
        let windows = state.windows.apply(&e.kind, at, &data);
        out.live
            .windows
            .extend(windows.into_iter().map(|window| (window, e.key.clone())));
        if e.kind == SESSION_END || e.kind.starts_with(live::PROCESS_PREFIX) {
            out.live
                .lines
                .push((e.kind.clone(), at, data, e.key.clone()));
        }
        Ok(ResumeCheck::Continue)
    }

    fn end(state: &State, _: &Context<'_>, out: &mut Output) -> Result<()> {
        out.live.facts = Some(state.facts.clone());
        Ok(())
    }
}

pub(super) const SESSION_END: &str = "hook_session_end";

/// A counter row an event gives, by the table it goes to: a process's
/// reading or a finished tool call.
pub(super) enum UsageRow {
    Reading {
        process: ProcessIdentity,
        at: i64,
        reading: Reading,
        key: Key,
    },
    Call {
        call: CallUsage,
        key: Key,
    },
}

/// The rows one live event gives, in session order.
pub(super) fn usage_rows(
    calls: &mut RunningCalls,
    kind: &str,
    at: i64,
    data: &Json,
    key: &Key,
) -> impl Iterator<Item = UsageRow> {
    let call = calls.apply(kind, at, data).map(|call| UsageRow::Call {
        call,
        key: key.clone(),
    });
    let reading = usage::process_reading(kind, data).map(|(process, reading)| UsageRow::Reading {
        process,
        at: reading.read_at_ms.unwrap_or(at),
        reading,
        key: key.clone(),
    });
    call.into_iter().chain(reading)
}

/// `live_reading` and `live_call`: their columns after `session_pk`.
pub(super) const READING_COLUMNS: [&str; 15] = with_counters(
    ["observed", "boot_id", "pid", "start", "at"],
    ["resident_bytes", "unavailable"],
);
pub(super) const CALL_COLUMNS: [&str; 17] = with_counters(
    [
        "call_id",
        "boot_id",
        "pid",
        "start",
        "started_at",
        "ended_at",
        "overlapped",
    ],
    ["unavailable", "finished"],
);

const fn with_counters<const A: usize, const B: usize, const N: usize>(
    before: [&'static str; A],
    after: [&'static str; B],
) -> [&'static str; N] {
    assert!(N == A + Counters::NAMES.len() + B);
    let mut all = [""; N];
    let mut i = 0;
    while i < N {
        all[i] = if i < A {
            before[i]
        } else if i < A + Counters::NAMES.len() {
            Counters::NAMES[i - A]
        } else {
            after[i - A - Counters::NAMES.len()]
        };
        i += 1;
    }
    all
}

/// A count as stored. One beyond SQLite's integers is not known.
fn count(value: Option<u64>) -> Cell {
    value.and_then(|v| i64::try_from(v).ok()).into()
}

impl UsageRow {
    fn key(&self) -> &Key {
        match self {
            Self::Reading { key, .. } | Self::Call { key, .. } => key,
        }
    }

    /// The row's cells, in the order of its table's columns.
    pub(super) fn cells(&self) -> Vec<Cell> {
        match self {
            Self::Reading {
                process,
                at,
                reading,
                key,
            } => [
                key.0.clone().into(),
                process.boot.clone().into(),
                i64::from(process.pid).into(),
                count(Some(process.start)),
                (*at).into(),
            ]
            .into_iter()
            .chain(reading.counters.values().map(count))
            .chain([
                count(reading.resident_bytes),
                reading.unavailable.clone().into(),
            ])
            .collect(),
            Self::Call { call, key } => [
                call.call_id.clone().into(),
                call.process.boot.clone().into(),
                i64::from(call.process.pid).into(),
                count(Some(call.process.start)),
                call.started_at.into(),
                call.ended_at.into(),
                call.overlapped.into(),
            ]
            .into_iter()
            .chain(call.used.values().map(count))
            .chain([call.unavailable.clone().into(), key.0.clone().into()])
            .collect(),
        }
    }
}

/// `live_head_window` and `live_head_move`: their columns after `session_pk`.
pub(super) const WINDOW_COLUMNS: [&str; 6] = [
    "call_id",
    "log",
    "started_at",
    "ended_at",
    "unavailable",
    "finished",
];
pub(super) const MOVE_COLUMNS: [&str; 9] = [
    "call_id",
    "log",
    "position",
    "before_id",
    "after_id",
    "at",
    "action",
    "creates",
    "finished",
];

/// A window's cells in the order of [`WINDOW_COLUMNS`], and those of each
/// entry in it in the order of [`MOVE_COLUMNS`].
pub(super) fn window_cells(window: &HeadWindow, key: &Key) -> (Vec<Cell>, Vec<Vec<Cell>>) {
    let moves = window
        .moves
        .iter()
        .map(|entry| {
            vec![
                window.call_id.clone().into(),
                window.log.clone().into(),
                count(Some(entry.position)),
                entry.before.clone().into(),
                entry.after.clone().into(),
                entry.at.saturating_mul(1000).into(),
                entry.action.clone().into(),
                entry.creates().into(),
                key.0.clone().into(),
            ]
        })
        .collect();
    let row = vec![
        window.call_id.clone().into(),
        window.log.clone().into(),
        window.started_at.into(),
        window.ended_at.into(),
        window.unavailable.clone().into(),
        key.0.clone().into(),
    ];
    (row, moves)
}

fn insert(table: &str, columns: &[&str]) -> String {
    format!(
        "INSERT OR IGNORE INTO {table}(session_pk, {}) VALUES (?{})",
        columns.join(", "),
        ", ?".repeat(columns.len())
    )
}

/// Replaces the HEAD log rows of the calls that ended after `after`, up to
/// `until`, as [`apply_usage`] does its own.
fn apply_windows(
    tx: &Connection,
    session_pk: i64,
    after: &Key,
    until: Option<&Key>,
    emitted: &LiveSummaryOutput,
) -> Result<()> {
    tx.prepare_cached("DELETE FROM live_head_window WHERE session_pk = ?1 AND finished > ?2")?
        .execute(params![session_pk, after.0])?;
    tx.prepare_cached("DELETE FROM live_head_move WHERE session_pk = ?1 AND finished > ?2")?
        .execute(params![session_pk, after.0])?;
    if emitted.windows.is_empty() {
        return Ok(());
    }
    let mut windows = tx.prepare_cached(&insert("live_head_window", &WINDOW_COLUMNS))?;
    let mut entries = tx.prepare_cached(&insert("live_head_move", &MOVE_COLUMNS))?;
    let pk = || std::iter::once(Cell::from(session_pk));
    for (window, key) in &emitted.windows {
        if until.is_some_and(|until| key > until) {
            continue;
        }
        let (row, moves) = window_cells(window, key);
        // A call has one end: a second report of it adds nothing.
        if windows.execute(rusqlite::params_from_iter(pk().chain(row)))? == 0 {
            continue;
        }
        for entry in moves {
            entries.execute(rusqlite::params_from_iter(pk().chain(entry)))?;
        }
    }
    Ok(())
}

/// Replaces the counter rows of the events after `after`, up to `until`.
/// Each row follows from the events before it, so a fold whose session has
/// grown since can still store the rows before the state it keeps.
pub(super) fn apply_usage(
    tx: &Connection,
    session_pk: i64,
    after: &Key,
    until: Option<&Key>,
    emitted: &LiveSummaryOutput,
) -> Result<()> {
    tx.prepare_cached("DELETE FROM live_reading WHERE session_pk = ?1 AND observed > ?2")?
        .execute(params![session_pk, after.0])?;
    tx.prepare_cached("DELETE FROM live_call WHERE session_pk = ?1 AND finished > ?2")?
        .execute(params![session_pk, after.0])?;
    apply_windows(tx, session_pk, after, until, emitted)?;
    if emitted.usage.is_empty() {
        return Ok(());
    }
    let mut reading = tx.prepare_cached(&insert("live_reading", &READING_COLUMNS))?;
    let mut call = tx.prepare_cached(&insert("live_call", &CALL_COLUMNS))?;
    for row in &emitted.usage {
        if until.is_some_and(|until| row.key() > until) {
            continue;
        }
        // A call has one end: a second report of it is ignored.
        let statement = match row {
            UsageRow::Reading { .. } => &mut reading,
            UsageRow::Call { .. } => &mut call,
        };
        let cells = std::iter::once(Cell::from(session_pk)).chain(row.cells());
        statement.execute(rusqlite::params_from_iter(cells))?;
    }
    Ok(())
}

/// Process identities are indexed by session, not by opening or closing
/// key. A plain append needs neither of the writer's two history scans.
pub(super) fn processes_after(conn: &Connection, pk: i64, after: &Key) -> Result<bool> {
    if after.is_start() {
        return Ok(true);
    }
    Ok(conn
        .prepare_cached(
            "SELECT EXISTS(SELECT 1 FROM live_process
                       WHERE session_pk=?1 AND (opened>?2 OR ended>?2))",
        )?
        .query_row(params![pk, after.0], |row| row.get(0))?)
}

/// Writes a run's live rows: those the events after `after` wrote before
/// are replaced by the run's, and the facts are stored when they changed.
pub(super) fn apply(
    tx: &Connection,
    session_pk: i64,
    after: &Key,
    replace_processes: bool,
    emitted: &LiveSummaryOutput,
    counter: i64,
) -> Result<()> {
    tx.prepare_cached("DELETE FROM live_interval WHERE session_pk = ?1 AND closed > ?2")?
        .execute(params![session_pk, after.0])?;
    if replace_processes {
        tx.prepare_cached("DELETE FROM live_process WHERE session_pk = ?1 AND opened > ?2")?
            .execute(params![session_pk, after.0])?;
        tx.prepare_cached(
        "UPDATE live_process SET ended_at = NULL, ended_by = NULL, ended = NULL WHERE session_pk = ?1 AND ended > ?2",
    )?
    .execute(params![session_pk, after.0])?;
    }
    apply_usage(tx, session_pk, after, None, emitted)?;
    let mut interval = tx.prepare_cached(
        "INSERT OR REPLACE INTO live_interval(session_pk, aspect, value, started_at, ended_at, closed_by, closed)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
    )?;
    for (i, key) in &emitted.intervals {
        interval.execute(params![
            session_pk,
            i.aspect.as_str(),
            i.value,
            i.start,
            i.end,
            i.closed_by,
            key.0
        ])?;
    }
    for (kind, at, data, key) in &emitted.lines {
        record_process(tx, session_pk, kind, *at, data, key)?;
    }
    let Some(facts) = &emitted.facts else {
        return Ok(());
    };
    let text = (facts != &LiveFacts::default())
        .then(|| serde_json::to_string(facts))
        .transpose()?;
    let stored: Option<(Option<String>, Option<i64>)> = tx
        .prepare_cached("SELECT live_facts, live_last_at FROM session WHERE pk = ?1")?
        .query_row([session_pk], |r| <(_, _)>::try_from(r))
        .optional()?;
    if stored != Some((text.clone(), facts.last_at)) {
        tx.prepare_cached(
            "UPDATE session SET live_facts = ?2, live_last_at = ?3, live_commit_number = ?4 WHERE pk = ?1",
        )?
        .execute(params![session_pk, text, facts.last_at, counter])?;
    }
    Ok(())
}

pub(super) const SESSION_ENDED: &str = "session_ended";

/// Why a process line ends its process's row: the watcher saw it exit, or it
/// still ran when the harness did and is watched no longer.
pub(super) fn ended_by(event: &str) -> Option<&'static str> {
    match event {
        "ended" | "root_gone" => Some("exit"),
        "unwatched" => Some("harness_exited"),
        _ => None,
    }
}

/// Keeps `process` rows from process lines: one row per process identity,
/// with its exit when seen, or the session's end.
fn record_process(
    tx: &Connection,
    session_pk: i64,
    kind: &str,
    at: i64,
    data: &Json,
    key: &Key,
) -> Result<()> {
    if kind == SESSION_END {
        // The session's end closes the rows of its processes: the watcher
        // stops watching an ended session, so nothing else would.
        tx.prepare_cached(
            "UPDATE live_process SET ended_at = ?2, ended = ?3, ended_by = ?4
             WHERE session_pk = ?1 AND ended_at IS NULL",
        )?
        .execute(params![session_pk, at, key.0, SESSION_ENDED])?;
        return Ok(());
    }
    let Some(event) = kind.strip_prefix(live::PROCESS_PREFIX) else {
        return Ok(());
    };
    let (Some(boot), Some(pid), Some(start)) = (
        data.get("boot_id").and_then(Json::as_str),
        data.get("pid").and_then(Json::as_i64),
        data.get("start").and_then(Json::as_i64),
    ) else {
        return Ok(());
    };
    match event {
        "started" => {
            let argv = data.get("argv").map(Json::to_string);
            tx.prepare_cached(
                "INSERT INTO live_process(session_pk, boot_id, pid, start, parent_pid, comm, argv, cwd,
                                     started_at, role, opened)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
                 ON CONFLICT DO UPDATE SET parent_pid = excluded.parent_pid, comm = excluded.comm,
                     argv = excluded.argv, cwd = excluded.cwd, role = excluded.role,
                     started_at = MIN(started_at, excluded.started_at)",
            )?
            .execute(params![
                session_pk,
                boot,
                pid,
                start,
                data.get("ppid").and_then(Json::as_i64),
                data.get("comm").and_then(Json::as_str),
                argv,
                data.get("cwd").and_then(Json::as_str),
                at,
                data.get("role").and_then(Json::as_str).unwrap_or("child"),
                key.0,
            ])?;
        }
        _ => {
            let Some(ended_by) = ended_by(event) else {
                return Ok(());
            };
            tx.prepare_cached(
                "UPDATE live_process SET ended_at = ?5, ended = ?6, ended_by = ?7
                 WHERE session_pk = ?1 AND boot_id = ?2 AND pid = ?3 AND start = ?4
                     AND ended_at IS NULL",
            )?
            .execute(params![session_pk, boot, pid, start, at, key.0, ended_by])?;
        }
    }
    Ok(())
}
