//! A session's live facts, closed intervals and processes from its live
//! events (hook, process, registry and git lines with a time), taken in
//! session order, which is their time.

use super::{Cell, Connection, Key, Result, Rows};
use crate::content::{ContentRange, Reader};
use crate::summary::live::{
    SESSION_END, SESSION_ENDED, UsageRow, ended_by, usage_rows, window_cells,
};
use polylogue_model::Json;
use polylogue_model::live::head_log::OpenWindows;
use polylogue_model::live::usage::RunningCalls;
use polylogue_model::live::{self, LiveFacts};
use rusqlite::params;
use std::collections::BTreeMap;

pub(super) struct Live {
    /// `live_facts` and `live_last_at`.
    pub facts: [Cell; 2],
    pub intervals: Rows,
    pub processes: Rows,
    pub readings: Rows,
    pub calls: Rows,
    pub windows: Rows,
    pub moves: Rows,
}

/// One process, named by its boot, its PID and its start.
struct Process {
    parent: Option<i64>,
    comm: Option<String>,
    argv: Option<String>,
    cwd: Option<String>,
    role: String,
    started_at: i64,
    opened: Vec<u8>,
    /// When it ended, why, and the event that says so.
    ended: Option<(i64, &'static str, Vec<u8>)>,
}

pub(super) fn live(conn: &Connection, pk: i64) -> Result<Live> {
    let mut facts = LiveFacts::default();
    let mut intervals = Rows::new();
    let mut processes = BTreeMap::new();
    let mut running = RunningCalls::default();
    let mut readings = Rows::new();
    let mut calls = Rows::new();
    let mut open = OpenWindows::default();
    let mut windows = Rows::new();
    let mut moves = Rows::new();
    let mut content = Reader::default();
    let mut statement = conn.prepare_cached(&format!(
        "SELECT e.id, e.session_order, e.kind, e.at, s.content_group,
                s.content_start + s.content_length, s.data_length
         FROM event e INDEXED BY event_session_order JOIN event_parse s ON s.pk = e.statement_pk
         WHERE e.session_pk = ?1 AND e.at IS NOT NULL
           AND (e.kind GLOB '{}*' OR e.kind GLOB '{}*' OR e.kind GLOB '{}*' OR e.kind GLOB '{}*')
         ORDER BY e.session_order, e.id",
        live::HOOK_PREFIX,
        live::PROCESS_PREFIX,
        live::REGISTRY_PREFIX,
        live::GIT_PREFIX,
    ))?;
    let mut events = statement.query(params![pk])?;
    while let Some(row) = events.next()? {
        let id: String = row.get(0)?;
        let key = Key::event(&row.get::<_, Vec<u8>>(1)?, &id);
        let kind: String = row.get(2)?;
        let at: i64 = row.get(3)?;
        let data: Json = content.json(
            conn,
            ContentRange {
                group: row.get(4)?,
                start: row.get(5)?,
                length: row.get(6)?,
            },
        )?;
        for closed in live::apply_live_event(&mut facts, &kind, at, &data) {
            intervals.insert(
                vec![closed.aspect.as_str().into(), closed.start.into()],
                vec![
                    closed.value.into(),
                    closed.end.into(),
                    closed.closed_by.into(),
                    key.0.clone().into(),
                ],
            );
        }
        for row in usage_rows(&mut running, &kind, at, &data, &key) {
            let rows = match row {
                UsageRow::Reading { .. } => &mut readings,
                UsageRow::Call { .. } => &mut calls,
            };
            let mut cells = row.cells();
            let values = cells.split_off(1);
            rows.entry(cells).or_insert(values);
        }
        for window in open.apply(&kind, at, &data) {
            let (mut row, entries) = window_cells(&window, &key);
            let values = row.split_off(2);
            if windows.contains_key(&row) {
                continue;
            }
            windows.insert(row, values);
            for mut entry in entries {
                let values = entry.split_off(3);
                moves.insert(entry, values);
            }
        }
        process(&mut processes, &kind, at, &data, key);
    }
    let text = (facts != LiveFacts::default())
        .then(|| serde_json::to_string(&facts))
        .transpose()?;
    Ok(Live {
        facts: [text.into(), facts.last_at.into()],
        intervals,
        readings,
        calls,
        windows,
        moves,
        processes: processes
            .into_iter()
            .map(|((boot, pid, start), p)| {
                let (ended_at, ended_by, ended) = match p.ended {
                    Some((at, by, key)) => (Some(at), Some(by.to_owned()), Some(key)),
                    None => (None, None, None),
                };
                (
                    vec![boot.into(), pid.into(), start.into()],
                    vec![
                        p.parent.into(),
                        p.comm.into(),
                        p.argv.into(),
                        p.cwd.into(),
                        p.started_at.into(),
                        ended_at.into(),
                        ended_by.into(),
                        p.role.into(),
                        p.opened.into(),
                        ended.into(),
                    ],
                )
            })
            .collect(),
    })
}

/// Keeps one process per identity, with its exit when seen, or the
/// session's end: the watcher stops watching an ended session, so nothing
/// else would close its processes.
fn process(
    processes: &mut BTreeMap<(String, i64, i64), Process>,
    kind: &str,
    at: i64,
    data: &Json,
    key: Key,
) {
    if kind == SESSION_END {
        for process in processes.values_mut() {
            process
                .ended
                .get_or_insert_with(|| (at, SESSION_ENDED, key.0.clone()));
        }
        return;
    }
    let Some(event) = kind.strip_prefix(live::PROCESS_PREFIX) else {
        return;
    };
    let text = |name: &str| data.get(name).and_then(Json::as_str).map(str::to_owned);
    let number = |name: &str| data.get(name).and_then(Json::as_i64);
    let (Some(boot), Some(pid), Some(start)) = (text("boot_id"), number("pid"), number("start"))
    else {
        return;
    };
    let identity = (boot, pid, start);
    match event {
        "started" => {
            let before = processes.remove(&identity);
            let started_at = before.as_ref().map_or(at, |b| b.started_at.min(at));
            let (opened, ended) = match before {
                Some(before) => (before.opened, before.ended),
                None => (key.0, None),
            };
            processes.insert(
                identity,
                Process {
                    parent: number("ppid"),
                    comm: text("comm"),
                    argv: data.get("argv").map(Json::to_string),
                    cwd: text("cwd"),
                    role: text("role").unwrap_or_else(|| "child".into()),
                    started_at,
                    opened,
                    ended,
                },
            );
        }
        _ => {
            if let Some(by) = ended_by(event)
                && let Some(process) = processes.get_mut(&identity)
            {
                process.ended.get_or_insert((at, by, key.0));
            }
        }
    }
}
