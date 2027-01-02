//! A session's figures: what its row and the tables beside it hold that is
//! computed from its messages, calls and events. [`figures`] computes all of
//! them from the session's rows, whole; [`changes`] gives the rows in which
//! they differ from the stored ones. Links and lineage are not among them:
//! they follow from other rows than the session's own.

mod live;

use super::ordered::{Key, Rows as SessionRows};
use super::{counts, session, title, tokens, triage, values, work};
use crate::Result;
use crate::cell::Cell;
use crate::measure::time;
use polylogue_model::derived::CLUSTER_GAP_MS;
use rusqlite::Connection;
use std::collections::BTreeMap;

/// The rows of one session in one table, by the key they have there.
pub(crate) type Rows = BTreeMap<Vec<Cell>, Vec<Cell>>;

/// Where figures of one kind are stored.
pub(crate) struct Table {
    name: &'static str,
    /// The column that names the session.
    session: &'static str,
    /// The columns that name a row of the session; none when it has one row.
    key: &'static [&'static str],
    values: &'static [&'static str],
}

const COUNTS: Table = Table {
    name: "session",
    session: "pk",
    key: &[],
    values: &[
        "message_count",
        "human_prompt_count",
        "human_command_count",
        "word_count",
        "human_word_count",
        "model_word_count",
        "thinking_count",
        "compaction_count",
        "tool_call_count",
        "error_count",
        "tool_counts",
        "prompt_title",
        "last_active_at",
        "last_active_until",
        "last_active_precision",
    ],
};
const FACTS: Table = Table {
    name: "session",
    session: "pk",
    key: &[],
    values: &crate::session_row::COLUMNS,
};
const LIVE: Table = Table {
    name: "session",
    session: "pk",
    key: &[],
    values: &["live_facts", "live_last_at"],
};
const VALUES: Table = Table {
    name: "session_field_count",
    session: "session_pk",
    key: &["field", "value"],
    values: &["count"],
};
const TIMING: Table = Table {
    name: "session_timing",
    session: "session_pk",
    key: &[],
    values: &time::SPAN_COLUMNS,
};
const ACTIVE: Table = Table {
    name: "session_active",
    session: "session_pk",
    key: &["start_at"],
    values: &["end_at"],
};
const PARTIES: Table = Table {
    name: "session_party_time",
    session: "session_pk",
    key: &["party", "key"],
    values: &["ms"],
};
const TRIAGE: Table = Table {
    name: "session_triage",
    session: "session_pk",
    key: &[],
    values: &[
        "unanswered_prompt",
        "unfinished_tool_call",
        "unrecovered_failures",
        "failure_streak",
    ],
};
const TOKENS: Table = Table {
    name: "session_tokens",
    session: "session_pk",
    key: &tokens::KEY,
    values: &tokens::SUMS,
};
const SPANS: Table = Table {
    name: "work_span",
    session: "session_pk",
    key: &["from_order"],
    values: &["places", "basis"],
};
const PLACES: Table = Table {
    name: "session_place",
    session: "session_pk",
    key: &["directory"],
    values: &["calls", "mentions", "at"],
};
const INTERVALS: Table = Table {
    name: "live_interval",
    session: "session_pk",
    key: &["aspect", "started_at"],
    values: &["value", "ended_at", "closed_by", "closed"],
};
const PROCESSES: Table = Table {
    name: "live_process",
    session: "session_pk",
    key: &["boot_id", "pid", "start"],
    values: &[
        "parent_pid",
        "comm",
        "argv",
        "cwd",
        "started_at",
        "ended_at",
        "ended_by",
        "role",
        "opened",
        "ended",
    ],
};

const READINGS: Table = Table {
    name: "live_reading",
    session: "session_pk",
    key: super::live::READING_COLUMNS.split_at(1).0,
    values: super::live::READING_COLUMNS.split_at(1).1,
};
const CALLS: Table = Table {
    name: "live_call",
    session: "session_pk",
    key: super::live::CALL_COLUMNS.split_at(1).0,
    values: super::live::CALL_COLUMNS.split_at(1).1,
};
const WINDOWS: Table = Table {
    name: "live_head_window",
    session: "session_pk",
    key: super::live::WINDOW_COLUMNS.split_at(2).0,
    values: super::live::WINDOW_COLUMNS.split_at(2).1,
};
const MOVES: Table = Table {
    name: "live_head_move",
    session: "session_pk",
    key: super::live::MOVE_COLUMNS.split_at(3).0,
    values: super::live::MOVE_COLUMNS.split_at(3).1,
};

/// The figures of one session, by table.
pub(crate) type Figures = Vec<(&'static Table, Rows)>;

fn one(values: impl IntoIterator<Item = Cell>) -> Rows {
    Rows::from([(Vec::new(), values.into_iter().collect())])
}

/// Every figure of the session `pk`, from its rows.
pub(crate) fn figures(conn: &Connection, pk: i64) -> Result<Figures> {
    let mut counts = counts::Value::default();
    let mut calls: BTreeMap<(Option<String>, String), i64> = BTreeMap::new();
    let mut values = values::State::default();
    let mut title = title::State::default();
    let mut inputs = session::Spans::default();
    let mut work = work::State::default();
    let mut found = work::Found::default();
    let mut rows = SessionRows::after(pk, &Key::start());
    while let Some(m) = rows.next_message(conn)? {
        counts.add(&m);
        values.add(&m)?;
        title.add(conn, &m)?;
        inputs.add(conn, &m)?;
        work.add(&m, &mut found);
        if !m.own {
            continue;
        }
        for call in m.calls.iter().filter(|call| call.counted) {
            counts.tool_calls += 1;
            if call.outcome == "error" {
                counts.errors += 1;
            }
            *calls
                .entry((call.tool.clone(), call.outcome.clone()))
                .or_default() += 1;
        }
    }
    work.end(&mut found);
    counts.compactions = conn
        .prepare_cached("SELECT count(*) FROM event WHERE session_pk = ?1 AND kind = 'compaction'")?
        .query_row([pk], |r| r.get(0))?;
    let (timing, parties) = time::compute(conn, pk, CLUSTER_GAP_MS)?;
    let facts = session::facts(conn, pk, &inputs)?;
    let (at, until, precision) = facts.last_active;
    let calls = (!calls.is_empty())
        .then(|| {
            serde_json::to_string(
                &calls
                    .into_iter()
                    .map(|((tool, outcome), count)| (tool, outcome, count))
                    .collect::<Vec<_>>(),
            )
        })
        .transpose()?;
    let live = live::live(conn, pk)?;
    Ok(vec![
        (
            &COUNTS,
            one([
                counts.messages.into(),
                counts.human_prompts.into(),
                counts.human_commands.into(),
                counts.words.into(),
                counts.human_words.into(),
                counts.model_words.into(),
                counts.thinking_messages.into(),
                counts.compactions.into(),
                counts.tool_calls.into(),
                counts.errors.into(),
                calls.into(),
                title.title().into(),
                at.into(),
                until.into(),
                precision.into(),
            ]),
        ),
        (&FACTS, one(crate::session_row::cells(&facts.session)?)),
        (&LIVE, one(live.facts)),
        (
            &VALUES,
            values
                .finish()?
                .counts
                .into_iter()
                .flat_map(|(field, counts)| {
                    counts.into_iter().map(move |(value, count)| {
                        (
                            vec![field.as_str().into(), value.into()],
                            vec![count.into()],
                        )
                    })
                })
                .collect(),
        ),
        (&TIMING, one(timing.cells())),
        (
            &ACTIVE,
            timing
                .active
                .iter()
                .map(|&(start, end)| (vec![start.into()], vec![end.into()]))
                .collect(),
        ),
        (
            &PARTIES,
            parties
                .into_iter()
                .map(|p| {
                    (
                        vec![p.party.as_str().into(), p.key.into()],
                        vec![p.ms.into()],
                    )
                })
                .collect(),
        ),
        (
            &TRIAGE,
            one(triage::facts(conn, pk)?.0.into_iter().map(Cell::from)),
        ),
        (&TOKENS, read(conn, &TOKENS, &tokens::rows_sql(), pk)?),
        (
            &SPANS,
            found
                .spans
                .into_iter()
                .map(|span| {
                    Ok((
                        vec![span.from.0.into()],
                        vec![
                            serde_json::to_string(&span.places)?.into(),
                            span.basis.as_str().into(),
                        ],
                    ))
                })
                .collect::<Result<_>>()?,
        ),
        (
            &PLACES,
            found
                .used
                .into_iter()
                .map(|(directory, used)| {
                    (
                        vec![directory.into()],
                        vec![used.calls.into(), used.mentions.into(), used.at.into()],
                    )
                })
                .collect(),
        ),
        (&INTERVALS, live.intervals),
        (&PROCESSES, live.processes),
        (&READINGS, live.readings),
        (&CALLS, live.calls),
        (&WINDOWS, live.windows),
        (&MOVES, live.moves),
    ])
}

/// The rows a statement gives for the session, whose columns are `table`'s
/// key and values.
fn read(conn: &Connection, table: &Table, sql: &str, pk: i64) -> Result<Rows> {
    let keys = table.key.len();
    Ok(conn
        .prepare_cached(sql)?
        .query_map([pk], |row| {
            let cells = |columns: std::ops::Range<usize>| {
                columns
                    .map(|i| row.get(i))
                    .collect::<rusqlite::Result<Vec<Cell>>>()
            };
            Ok((cells(0..keys)?, cells(keys..keys + table.values.len())?))
        })?
        .collect::<rusqlite::Result<_>>()?)
}

/// A row to write: its new values, or `None` when the session no longer has
/// it.
pub(crate) struct Change {
    pub table: &'static Table,
    pub key: Vec<Cell>,
    pub before: Option<Vec<Cell>>,
    pub after: Option<Vec<Cell>>,
}

/// The rows in which the stored figures of the session `pk` differ from
/// `figures`.
pub(crate) fn changes(conn: &Connection, pk: i64, figures: Figures) -> Result<Vec<Change>> {
    let mut changes = Vec::new();
    for (table, rows) in figures {
        let columns = [table.key, table.values].concat().join(", ");
        let mut stored = read(
            conn,
            table,
            &format!(
                "SELECT {columns} FROM {} WHERE {} = ?1",
                table.name, table.session
            ),
            pk,
        )?;
        for (key, after) in rows {
            let before = stored.remove(&key);
            if before.as_ref() != Some(&after) {
                changes.push(Change {
                    table,
                    key,
                    before,
                    after: Some(after),
                });
            }
        }
        changes.extend(stored.into_iter().map(|(key, before)| Change {
            table,
            key,
            before: Some(before),
            after: None,
        }));
    }
    Ok(changes)
}

/// The index commit that last changed the session `s`.
const CHANGED: &str = "max(s.commit_number, coalesce(s.summary_commit_number, 0), \
                       coalesce(s.live_commit_number, 0))";

/// Which figures of a growing index have been compared with its rows.
#[derive(Default)]
pub(crate) struct Checked {
    index: std::path::PathBuf,
    /// The index commit from which a change is still to be checked.
    next: i64,
    /// The number of sessions when all of them were last checked.
    whole_at: i64,
    /// Whether a check since then left sessions out.
    partial: bool,
}

/// Up to this many sessions, every check takes all of them.
const FEW_SESSIONS: i64 = 16;

impl Checked {
    /// Every changed session whose summaries are current has the figures its
    /// rows give. All sessions are checked while they are few and whenever
    /// their number has doubled, which finds a write that changed another
    /// session's figures without marking it changed; the cost stays in
    /// proportion to the sessions stored.
    pub fn check(&mut self, index: &std::path::Path) {
        if self.index != index {
            *self = Self {
                index: index.to_owned(),
                ..Self::default()
            };
        }
        let mut conn =
            Connection::open_with_flags(index, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
        crate::sql_functions::register(&conn).unwrap();
        let conn = conn.transaction().unwrap();
        if super::unread_fill::running(&conn).unwrap() {
            return;
        }
        let (count, newest): (i64, i64) = conn
            .query_row(
                &format!("SELECT count(*), coalesce(max({CHANGED}), 0) FROM session s"),
                [],
                |r| r.try_into(),
            )
            .unwrap();
        let whole = count <= FEW_SESSIONS || count >= 2 * self.whole_at;
        assert_stored(&conn, if whole { 0 } else { self.next });
        // A session left out because its summaries were not current is
        // changed again by the write that makes them so.
        self.next = newest + 1;
        self.partial = !whole;
        if whole {
            self.whole_at = count;
        }
    }

    /// Checks every session when the last check left some out.
    pub fn end(&mut self) {
        if self.partial && self.index.exists() {
            self.whole_at = 0;
            let index = self.index.clone();
            self.check(&index);
        }
    }
}

/// Every session changed by index commit `after` or a later one, and whose
/// summaries are current, has the figures its rows give.
fn assert_stored(conn: &Connection, after: i64) {
    let sessions: Vec<(i64, String)> = conn
        .prepare(&format!(
            "SELECT s.pk, s.id FROM session s WHERE {CHANGED} >= ?1 AND {}",
            super::rules()
                .map(|rule| crate::session_sql::current("s", rule.name))
                .collect::<Vec<_>>()
                .join(" AND ")
        ))
        .unwrap()
        .query_map([after], |r| <(_, _)>::try_from(r))
        .unwrap()
        .collect::<rusqlite::Result<_>>()
        .unwrap();
    for (pk, id) in sessions {
        let differ: Vec<String> = changes(conn, pk, figures(conn, pk).unwrap())
            .unwrap()
            .into_iter()
            .map(|c| {
                format!(
                    "{} {:?}: {:?} -> {:?}",
                    c.table.name, c.key, c.before, c.after
                )
            })
            .collect();
        assert!(
            differ.is_empty(),
            "the figures of {id} are not those its rows give: {differ:#?}"
        );
    }
}

#[cfg(test)]
mod tests;
