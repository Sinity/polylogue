//! Tool-call measures: outcomes kept apart, which call follows which, and
//! the commands whose latest run in a repository failed.

use super::Selection;
use crate::row::{Rows as _, Statement, row};
use crate::{Reader, Result};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::ops::ControlFlow;

/// Tool outcomes kept apart: they never collapse into one success figure.
#[derive(schemars::JsonSchema, Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Outcomes {
    pub ok: u64,
    pub error: u64,
    /// The call has no result record yet, and nothing later in its session
    /// rules one out; read as pending while the session is live.
    pub no_result: u64,
    /// The call has no result record and the session went on past it, so
    /// none will come.
    pub passed_without_result: u64,
    /// Any other unknown outcome.
    pub unknown: u64,
}

impl Outcomes {
    fn observe(
        &mut self,
        outcome: rusqlite::types::ValueRef<'_>,
        reason: rusqlite::types::ValueRef<'_>,
    ) {
        use rusqlite::types::ValueRef::Text;
        match (outcome, reason) {
            (Text(b"ok"), _) => self.ok += 1,
            (Text(b"error"), _) => self.error += 1,
            (Text(b"unknown"), Text(b"no_result")) => self.no_result += 1,
            (Text(b"unknown"), Text(b"passed_without_result")) => self.passed_without_result += 1,
            _ => self.unknown += 1,
        }
    }
}

/// The selected rows are a subset of this same snapshot's time window.
/// If there is no (n+1)th call in the window, the two sets are equal.
/// A short prefix can disprove coverage early, never establish it.
fn covers_window(
    conn: &rusqlite::Connection,
    selection: &Selection<'_>,
    window: &str,
    params: &[crate::SqlValue],
    n: u64,
) -> Result<bool> {
    if selection.origins.is_some() {
        return Ok(false);
    }
    match selection.members {
        super::Members::Archive => return Ok(true),
        super::Members::Stored { .. } if !selection.undated => {}
        _ => return Ok(false),
    }
    let timed = format!("FROM tool_call m INDEXED BY tool_call_time WHERE {window}");
    Ok(conn.query_row(
        &format!(
            "SELECT CASE WHEN EXISTS(
               SELECT 1 FROM (SELECT session_pk {timed} LIMIT 32)
               WHERE session_pk NOT IN (SELECT pk FROM temp.measure_member)
             ) THEN 0 ELSE NOT EXISTS(SELECT 1 {timed} LIMIT 1 OFFSET {n}) END"
        ),
        rusqlite::params_from_iter(params.iter()),
        |row| row.get(0),
    )?)
}

pub fn outcomes(reader: &Reader<'_>, selection: &Selection) -> Result<Outcomes> {
    // tool_call carries its message's session and time, including retimings.
    // Only an unresolved call can need the rest of the transcript.
    let (cond, params) = selection.condition();
    let conn = reader.conn()?;
    // Count the selected calls from an index before reading wide rows.
    // Reuse the same population and snapshot for the exception lookup.
    let mut source = format!("tool_call m WHERE {cond}");
    let mut successes_by_difference = None;
    let mut counts = Outcomes::default();
    if !conn.is_autocommit() && !matches!(selection.members, super::Members::One(_)) {
        let n: u64 = conn.query_row(
            &format!("SELECT count(*) FROM {source}"),
            rusqlite::params_from_iter(params.iter()),
            |row| row.get(0),
        )?;
        if n == 0 {
            return Ok(Outcomes::default());
        }
        if n >= 1024 {
            // The index orders result presence, outcome, then time. Match
            // each stored exception by equality so SQLite can seek into
            // the window even with a long history of errors. The column
            // is open text, so retain the gaps for unfamiliar outcomes.
            let (time, mut probe) = selection.time_clauses();
            let window = time.join(" AND ");
            let matching = |test: &str| {
                format!(
                    "SELECT pk FROM tool_call m INDEXED BY tool_call_outcome_time
                     WHERE (result_message_id IS NULL) IN (0,1)
                       AND NULLIF(outcome,'unknown') {test} AND {window}"
                )
            };
            let errors = matching("='error'");
            let other = [
                "IS NULL",
                "<'error'",
                ">'error' AND NULLIF(outcome,'unknown')<'ok'",
                ">'ok'",
            ]
            .map(matching)
            .join(" UNION ALL ");
            let exceptions = format!("{errors} UNION ALL {other}");
            // Probe at most one index entry per eight selected calls. If
            // exceptions are common, scan the selection directly instead.
            probe.to_mut().push(crate::SqlValue::Int(
                i64::try_from(n / 8).expect("one eighth of u64 fits i64"),
            ));
            let many: bool = conn.query_row(
                &format!(
                    "SELECT EXISTS({exceptions} LIMIT 1 OFFSET ?{})",
                    probe.len()
                ),
                rusqlite::params_from_iter(probe.iter()),
                |row| row.get(0),
            )?;
            if !many {
                source = if covers_window(conn, selection, &window, &params, n)? {
                    // Errors need no reason. Other exceptions still need
                    // the call row and sometimes later transcript evidence.
                    counts.error = conn.query_row(
                        &format!("SELECT count(*) FROM ({errors})"),
                        rusqlite::params_from_iter(params.iter()),
                        |row| row.get(0),
                    )?;
                    format!("tool_call m NOT INDEXED WHERE m.pk IN ({other})")
                } else {
                    format!("tool_call m NOT INDEXED WHERE m.pk IN ({exceptions}) AND {cond}")
                };
                successes_by_difference = Some(n);
            }
        }
    }
    let mut stmt = conn.prepare(&format!(
        "SELECT m.outcome, CASE WHEN m.outcome='unknown' THEN {} END FROM {source}",
        crate::session_sql::unknown_call_reason("m", None)
    ))?;
    let mut rows = stmt.query(rusqlite::params_from_iter(params.iter()))?;
    while let Some(row) = rows.next()? {
        counts.observe(row.get_ref(0)?, row.get_ref(1)?);
    }
    if let Some(total) = successes_by_difference {
        counts.ok =
            total - counts.error - counts.no_result - counts.passed_without_result - counts.unknown;
    }
    Ok(counts)
}

/// Normalized stages extracted from the submitted text of recorded shell calls.
#[derive(schemars::JsonSchema, Debug, Default, Serialize)]
pub struct PipelineCommands {
    pub shell_calls: u64,
    pub calls_without_recognized_stages: u64,
    pub stages: BTreeMap<String, PipelineCommandCount>,
}

#[derive(schemars::JsonSchema, Debug, Default, Serialize)]
pub struct PipelineCommandCount {
    pub occurrences: u64,
    pub calls: u64,
    pub sessions: u64,
    #[serde(skip)]
    last_seen: Option<(i64, i64)>,
}

pub fn pipeline_commands(reader: &Reader<'_>, selection: &Selection) -> Result<PipelineCommands> {
    let (condition, params) = selection.condition();
    // Visit the selected sessions in index order without sorting their command text.
    let mut statement = reader.conn()?.prepare(&format!(
        "SELECT t.session_pk, t.pk, t.command
         FROM tool_call t INDEXED BY tool_call_session
         JOIN block b ON b.pk = t.call_block_pk
         JOIN message m ON m.pk = b.message_pk AND m.session_pk = t.session_pk
         WHERE t.action = 'shell' AND {condition}
         ORDER BY t.session_pk"
    ))?;
    let mut rows = statement.query(rusqlite::params_from_iter(params.iter()))?;
    let mut report = PipelineCommands::default();
    while let Some(row) = rows.next()? {
        reader.check()?;
        let session: i64 = row.get(0)?;
        let call: i64 = row.get(1)?;
        let command: Option<String> = row.get(2)?;
        let stages = command
            .as_deref()
            .map(polylogue_model::command::effective_commands)
            .unwrap_or_default();
        report.shell_calls += 1;
        if stages.is_empty() {
            report.calls_without_recognized_stages += 1;
        }
        for stage in stages {
            let count = report.stages.entry(stage.normalized()).or_default();
            count.occurrences += 1;
            // A call contributes one row, and the rows of a session are contiguous.
            if count.last_seen != Some((session, call)) {
                count.calls += 1;
                if count
                    .last_seen
                    .is_none_or(|(previous, _)| previous != session)
                {
                    count.sessions += 1;
                }
                count.last_seen = Some((session, call));
            }
        }
    }
    Ok(report)
}

#[derive(schemars::JsonSchema, Debug, Clone, PartialEq, Serialize)]
pub struct Transition {
    pub from: String,
    pub to: String,
    pub count: u64,
    /// Of `count`, how many followed a failed `from` call.
    pub after_failure: u64,
}

/// A failed call and the call that came next in the same session, as both
/// tools recorded them.
#[derive(schemars::JsonSchema, Debug, Clone, PartialEq, Serialize)]
pub struct FailureExample {
    pub session: String,
    pub failed: String,
    pub next: String,
}

#[derive(schemars::JsonSchema, Debug, Clone, PartialEq, Serialize)]
pub struct Transitions {
    pub sessions: u64,
    pub calls: u64,
    /// Calls with no time; order still comes from their place in the
    /// transcript, never from the clock.
    pub calls_without_time: u64,
    pub outcomes: Outcomes,
    pub transitions: Vec<Transition>,
    /// The most frequent runs of three consecutive actions.
    pub common_sequences: Vec<(String, u64)>,
    pub failure_examples: Vec<FailureExample>,
}

/// Directly-follows relations between tool calls within each session, in
/// transcript order (message order key, then block position): two calls
/// with the same time keep their transcript order and nothing is inferred
/// from timestamps. Calls are named by action and command or tool.
pub fn transitions(reader: &Reader<'_>, selection: &Selection, top: usize) -> Result<Transitions> {
    let (cond, params) = selection.condition();
    let mut stmt = reader.conn()?.prepare(&format!(
        "SELECT s.id, t.action, coalesce(t.command_norm, t.tool), t.outcome, t.at, {}
         FROM tool_call t JOIN block b ON b.pk = t.call_block_pk
         JOIN message m ON m.pk = b.message_pk JOIN session s ON s.pk = m.session_pk
         WHERE {cond}
         ORDER BY m.session_pk, m.session_order, m.id, b.position",
        crate::session_sql::call_reason("t", "m")
    ))?;
    let mut rows = stmt.query(rusqlite::params_from_iter(params.iter()))?;
    let mut outcomes = Outcomes::default();
    let mut pairs: HashMap<(String, String), (u64, u64)> = HashMap::new();
    let mut triples: HashMap<String, u64> = HashMap::new();
    let mut examples = vec![];
    let (mut calls, mut untimed, mut sessions) = (0u64, 0u64, 0u64);
    let mut prev: Option<(String, String, String)> = None;
    let mut prev2: Option<String> = None;
    while let Some(row) = rows.next()? {
        let (session, action, what, outcome, at) =
            <(String, String, Option<String>, String, Option<i64>)>::try_from(row)?;
        outcomes.observe(row.get_ref(3)?, row.get_ref(5)?);
        calls += 1;
        untimed += u64::from(at.is_none());
        // A call whose source names neither its command nor its tool is
        // named by its action alone.
        let name = match what {
            Some(what) => format!("{action}:{what}"),
            None => action,
        };
        match &prev {
            Some((s, p, o)) if *s == session => {
                let e = pairs.entry((p.clone(), name.clone())).or_default();
                e.0 += 1;
                if o == "error" {
                    e.1 += 1;
                    if examples.len() < top {
                        examples.push(FailureExample {
                            session: session.clone(),
                            failed: p.clone(),
                            next: name.clone(),
                        });
                    }
                }
                if let Some(p2) = &prev2 {
                    *triples.entry(format!("{p2} → {p} → {name}")).or_default() += 1;
                }
                prev2 = Some(p.clone());
            }
            _ => {
                sessions += 1;
                prev2 = None;
            }
        }
        prev = Some((session, name, outcome));
    }
    let mut transitions: Vec<Transition> = pairs
        .into_iter()
        .map(|((from, to), (count, after_failure))| Transition {
            from,
            to,
            count,
            after_failure,
        })
        .collect();
    transitions.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.from.cmp(&b.from)));
    transitions.truncate(top);
    let mut common_sequences: Vec<(String, u64)> = triples.into_iter().collect();
    common_sequences.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    common_sequences.truncate(top);
    Ok(Transitions {
        sessions,
        calls,
        calls_without_time: untimed,
        outcomes,
        transitions,
        common_sequences,
        failure_examples: examples,
    })
}

/// A command whose most recent run in a repository failed: what is left to
/// fix there. A run counts by its
/// decided outcome (ok or error); a run with an unknown outcome decides
/// nothing.
#[derive(schemars::JsonSchema, Debug, Clone, PartialEq, Serialize)]
pub struct FailingCommand {
    /// The repository's key (its normalised remote, else `root:` and its
    /// root commit), or `cwd:<dir>` for sessions in no known repository.
    pub repository: String,
    /// Its remote, else its name, when known.
    pub repo: Option<String>,
    pub command: String,
    /// The failing run: when, in which session, with which exit code.
    pub at: Option<i64>,
    pub session: String,
    pub exit_code: Option<i64>,
    /// Failed runs since the last run that succeeded.
    pub failures_since_ok: u64,
    /// The last run that succeeded, if any did.
    pub last_ok_at: Option<i64>,
}

/// Every repository's unresolved commands in the selection, most recent first.
pub fn failing_commands(reader: &Reader<'_>, selection: &Selection) -> Result<Vec<FailingCommand>> {
    let (cond, params) = selection.condition();
    let runs = crate::session_sql::command_runs(&cond);
    let order = crate::session_sql::RUN_ORDER;
    // A session's latest known clock positions its untimed successors among
    // other sessions. Preserve the actual (possibly absent) time in the reply.
    let sql = format!(
        "WITH runs AS MATERIALIZED ({runs}), places AS MATERIALIZED (
           SELECT s.pk, {key} AS key, {repo} AS repo FROM session s
           WHERE s.pk IN (SELECT session_pk FROM runs)),
         placed AS (
           SELECT *, coalesce(key, 'cwd:' || cwd) AS repository, max(at) OVER (PARTITION BY session,command ORDER BY {order}) AS anchor
           FROM runs JOIN places ON places.pk = runs.session_pk WHERE coalesce(key, cwd) IS NOT NULL),
         ranked AS (
           SELECT *, lead(outcome) OVER w AS following,
                  sum(outcome='ok') OVER w AS successes,
                  max(CASE WHEN outcome='ok' THEN at END) OVER w AS last_ok
           FROM placed WINDOW w AS (PARTITION BY repository,command ORDER BY anchor,session,{order})),
         counted AS (
           SELECT *, sum(outcome='error') OVER (PARTITION BY repository,command,successes) AS failures
           FROM ranked)
         SELECT repository,repo,command,at,session,exit_code,last_ok,failures
         FROM counted WHERE following IS NULL AND outcome='error'
         ORDER BY at DESC NULLS LAST,repository,command",
        key = crate::places::attribution::session("s", "key"),
        repo = crate::places::attribution::session("s", "repo"),
    );
    let mut stmt = reader.conn()?.prepare(&sql)?;
    let rows = stmt.query_map(rusqlite::params_from_iter(params.iter()), |r| {
        Ok(FailingCommand {
            repository: r.get(0)?,
            repo: r.get(1)?,
            command: r.get(2)?,
            at: r.get(3)?,
            session: r.get(4)?,
            exit_code: r.get(5)?,
            last_ok_at: r.get(6)?,
            failures_since_ok: r.get::<_, i64>(7)? as u64,
        })
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

row! {
    struct AttemptPair {
        session: String,
        cwd: Option<String>,
        command: String,
        first_message: String,
        first_position: i64,
        first_call: Option<String>,
        first_at: Option<i64>,
        message: String,
        position: i64,
        call_id: Option<String>,
        at: Option<i64>,
        outcome: String,
        session_pk: i64,
        first_order: Vec<u8>,
        session_order: Vec<u8>,
        first_ordinal: String,
    }
}

row! {
    #[derive(schemars::JsonSchema, Serialize)]
    pub struct Edit {
        pub message: String,
        pub position: i64,
        pub path: Option<String>,
    }
    statements {
        const BETWEEN = "SELECT m.id AS message,b.position,t.path FROM message m JOIN block b ON b.message_pk=m.pk
           JOIN tool_call t ON t.call_block_pk=b.pk
         WHERE m.session_pk=?1 AND (m.session_order,m.id,b.position)>(?2,?3,?4)
           AND (m.session_order,m.id,b.position)<(?5,?6,?7)
           AND t.action IN ('file_edit','file_write')
         ORDER BY m.session_order,m.id,b.position";
    }
}

row! {
    struct Charges {
        model_cost_nusd: Option<i64>,
        unpriced_responses: u64,
    }
}

#[derive(schemars::JsonSchema, Debug, Serialize)]
pub struct RunRef {
    pub message: String,
    pub position: i64,
    pub call_id: Option<String>,
    pub at: Option<i64>,
}

#[derive(schemars::JsonSchema, Debug, Serialize)]
pub struct Rerun {
    pub session: String,
    pub cwd: Option<String>,
    pub command: String,
    pub failed: RunRef,
    pub next_attempt: RunRef,
    pub outcome: &'static str,
    pub elapsed_ms: Option<i64>,
    pub parties: Option<Vec<super::time::PartyTime>>,
    pub error_line: Option<String>,
    pub matched_terms: usize,
    pub edits: Vec<Edit>,
    pub model_cost_nusd: Option<i64>,
    pub unpriced_responses: u64,
}

fn attempt_pairs(runs: &str) -> Statement<AttemptPair> {
    let order = crate::session_sql::RUN_ORDER;
    Statement::built(format!(
        "WITH runs AS ({runs}), pairs AS (
          SELECT *, lag(outcome) OVER w AS prior, lag(session_order) OVER w AS first_order,
             lag(message) OVER w AS first_message,lag(position) OVER w AS first_position,
             lag(ordinal) OVER w AS first_ordinal,lag(call_id) OVER w AS first_call,lag(at) OVER w AS first_at
          FROM runs WINDOW w AS (PARTITION BY session,command ORDER BY {order}))
         SELECT session,cwd,command,first_message,first_position,first_call,first_at,
                message,position,call_id,at,outcome,session_pk,first_order,session_order,first_ordinal
         FROM pairs WHERE prior='error' ORDER BY session,{order}"
    ))
}

fn charges() -> Statement<Charges> {
    Statement::built(format!(
        "SELECT sum({cost}) AS model_cost_nusd, count(*)-count({cost}) AS unpriced_responses FROM message m
         WHERE m.session_pk=?1 AND (m.session_order,m.id)>(?2,?3)
           AND (m.session_order,m.id)<=(?4,?5)
           AND {response}",
        cost = crate::cost::COST,
        response = super::usage::own_responses()
    ))
}

#[cfg(test)]
pub(crate) fn declared_rows(check: &mut crate::row::Check<'_>) {
    check.row::<Edit>();
    let pairs = attempt_pairs(&crate::session_sql::command_runs("1"));
    crate::row::check_reads::<AttemptPair>("reruns", &check.conn.prepare(pairs.sql()).unwrap())
        .unwrap();
    crate::row::check_reads::<Charges>(
        "rerun charges",
        &check.conn.prepare(charges().sql()).unwrap(),
    )
    .unwrap();
}

/// Each edge of a failure chain. A pass ends the chain without implying
/// which intervening action, if any, caused it.
pub fn reruns(reader: &Reader<'_>, selection: &Selection, query: &str) -> Result<Vec<Rerun>> {
    let (cond, params) = selection.condition();
    let runs = crate::session_sql::command_runs(&cond);
    let conn = reader.conn()?;
    let pairs = attempt_pairs(&runs);
    // Charge the response asking for the next attempt once, excluding the original
    // failed request. Two calls in a single response add no new charge.
    let costs = charges();
    let terms = query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase)
        .collect::<std::collections::BTreeSet<_>>();
    let mut timeline = None;
    let mut result = Vec::new();
    // The visit pairs every failed call with its rerun; it never stops early.
    let _flow = conn.each(&pairs, rusqlite::params_from_iter(params.iter()), |row| {
        let failed = RunRef {
            message: row.first_message,
            position: row.first_position,
            call_id: row.first_call,
            at: row.first_at,
        };
        let next_attempt = RunRef {
            message: row.message,
            position: row.position,
            call_id: row.call_id,
            at: row.at,
        };
        let session_pk = row.session_pk;
        let start = row.first_order;
        let end = row.session_order;
        let command = row.command;
        let mut error_line = None;
        let mut matched_terms = 0;
        if !terms.is_empty() {
            let message = polylogue_model::MessageId::parse(&failed.message)
                .map_err(|e| crate::StoreError::stored_data(e.to_string()))?;
            let ordinal = row.first_ordinal.parse().map_err(|error| {
                crate::StoreError::stored_data(format!(
                    "invalid call ordinal {:?}: {error}",
                    row.first_ordinal
                ))
            })?;
            error_line = reader
                .message_tool_pair_header(&message, ordinal)?
                .and_then(|pair| pair.error_line);
            let text =
                format!("{} {}", command, error_line.as_deref().unwrap_or_default()).to_lowercase();
            let words = text
                .split(|c: char| !c.is_alphanumeric())
                .collect::<std::collections::BTreeSet<_>>();
            matched_terms = terms
                .iter()
                .filter(|term| words.contains(term.as_str()))
                .count();
            if matched_terms == 0 || row.outcome != "ok" {
                return Ok(ControlFlow::Continue(()));
            }
        }
        let parties = if let Some((a, b)) = failed.at.zip(next_attempt.at).filter(|(a, b)| b >= a) {
            let intervals = match &timeline {
                Some((pk, intervals)) if *pk == session_pk => intervals,
                _ => {
                    &timeline
                        .insert((session_pk, super::time::Timeline::read(conn, session_pk)?))
                        .1
                }
            };
            Some(intervals.between(a, b))
        } else {
            None
        };
        let changes = conn.all(
            &Edit::BETWEEN,
            rusqlite::params![
                session_pk,
                start,
                failed.message,
                failed.position,
                end,
                next_attempt.message,
                next_attempt.position
            ],
        )?;
        let Charges {
            model_cost_nusd,
            unpriced_responses,
        } = conn.one(
            &costs,
            rusqlite::params![session_pk, start, failed.message, end, next_attempt.message],
        )?;
        result.push(Rerun {
            session: row.session,
            cwd: row.cwd,
            command,
            parties,
            error_line,
            matched_terms,
            elapsed_ms: failed
                .at
                .zip(next_attempt.at)
                .and_then(|(a, b)| b.checked_sub(a))
                .filter(|d| *d >= 0),
            failed,
            next_attempt,
            outcome: if row.outcome == "ok" {
                "later passed"
            } else {
                "failed again"
            },
            edits: changes,
            model_cost_nusd,
            unpriced_responses,
        });
        Ok(ControlFlow::Continue(()))
    })?;
    if !terms.is_empty() {
        result.sort_by_key(|r| std::cmp::Reverse((r.matched_terms, r.failed.at)));
    }
    Ok(result)
}
