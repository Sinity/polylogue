//! Tool-call measures: outcomes kept apart, which call follows which, and
//! the commands whose latest run in a repository failed.

use super::Selection;
use crate::{Reader, Result};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};

/// Tool outcomes kept apart: they never collapse into one success figure.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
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

pub fn outcomes(reader: &Reader<'_>, selection: &Selection) -> Result<Outcomes> {
    let (cond, params) = selection.condition();
    Ok(reader.conn()?.query_row(
        &format!(
            "SELECT sum(outcome = 'ok'), sum(outcome = 'error'),
                    sum(outcome = 'unknown' AND reason = 'no_result'),
                    sum(outcome = 'unknown' AND reason = 'passed_without_result'),
                    sum(outcome = 'unknown'
                        AND coalesce(reason, '') NOT IN ('no_result', 'passed_without_result'))
             FROM (SELECT t.outcome, {} AS reason
                   FROM tool_call t JOIN block b ON b.pk = t.call_block_pk
                   JOIN message m ON m.pk = b.message_pk
                   WHERE {cond})",
            crate::session_sql::call_reason("t", "m")
        ),
        rusqlite::params_from_iter(params),
        |r| {
            let n = |i| r.get::<_, Option<i64>>(i).map(|v| v.unwrap_or(0) as u64);
            Ok(Outcomes {
                ok: n(0)?,
                error: n(1)?,
                no_result: n(2)?,
                passed_without_result: n(3)?,
                unknown: n(4)?,
            })
        },
    )?)
}

/// Normalized stages extracted from the submitted text of recorded shell calls.
#[derive(Debug, Default, Serialize)]
pub struct PipelineCommands {
    pub shell_calls: u64,
    pub calls_without_recognized_stages: u64,
    pub stages: BTreeMap<String, PipelineCommandCount>,
}

#[derive(Debug, Default, Serialize)]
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
    let mut rows = statement.query(rusqlite::params_from_iter(params))?;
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

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Transition {
    pub from: String,
    pub to: String,
    pub count: u64,
    /// Of `count`, how many followed a failed `from` call.
    pub after_failure: u64,
}

/// A failed call and the call that came next in the same session, as both
/// tools recorded them.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FailureExample {
    pub session: String,
    pub failed: String,
    pub next: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Process {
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
pub fn process(reader: &Reader<'_>, selection: &Selection, top: usize) -> Result<Process> {
    let (cond, params) = selection.condition();
    let mut stmt = reader.conn()?.prepare(&format!(
        "SELECT s.id, t.action, coalesce(t.command_norm, t.tool), t.outcome, t.at
         FROM tool_call t JOIN block b ON b.pk = t.call_block_pk
         JOIN message m ON m.pk = b.message_pk JOIN session s ON s.pk = m.session_pk
         WHERE {cond}
         ORDER BY m.session_pk, m.session_order, m.id, b.position"
    ))?;
    let rows = stmt.query_map(rusqlite::params_from_iter(params.iter()), |r| {
        <(String, String, Option<String>, String, Option<i64>)>::try_from(r)
    })?;
    let mut pairs: HashMap<(String, String), (u64, u64)> = HashMap::new();
    let mut triples: HashMap<String, u64> = HashMap::new();
    let mut examples = vec![];
    let (mut calls, mut untimed, mut sessions) = (0u64, 0u64, 0u64);
    let mut prev: Option<(String, String, String)> = None;
    let mut prev2: Option<String> = None;
    for row in rows {
        let (session, action, what, outcome, at) = row?;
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
    Ok(Process {
        sessions,
        calls,
        calls_without_time: untimed,
        outcomes: outcomes(reader, selection)?,
        transitions,
        common_sequences,
        failure_examples: examples,
    })
}

/// A command whose most recent run in a repository failed: what is left to
/// fix there. A run counts by its
/// decided outcome (ok or error); a run with an unknown outcome decides
/// nothing.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FailingCommand {
    /// The repository's root commit, or `cwd:<dir>` for sessions in no
    /// known repository.
    pub repository: String,
    /// Its remote or name, when known.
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
        "WITH runs AS ({runs}), placed AS (
           SELECT *, max(at) OVER (PARTITION BY session,command ORDER BY {order}) AS anchor
           FROM runs WHERE repository IS NOT NULL),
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
         ORDER BY at DESC NULLS LAST,repository,command"
    );
    let mut stmt = reader.conn()?.prepare(&sql)?;
    let rows = stmt.query_map(rusqlite::params_from_iter(params), |r| {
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

#[derive(Debug, Serialize)]
pub struct RunRef {
    pub message: String,
    pub position: i64,
    pub call_id: Option<String>,
    pub at: Option<i64>,
}

#[derive(Debug, Serialize)]
pub struct Retry {
    pub session: String,
    pub cwd: Option<String>,
    pub command: String,
    pub failed: RunRef,
    pub retry: RunRef,
    pub outcome: &'static str,
    pub elapsed_ms: Option<i64>,
    pub parties: Option<Vec<super::time::PartyTime>>,
    pub error_line: Option<String>,
    pub matched_terms: usize,
    pub edits: Vec<(String, i64, Option<String>)>,
    pub model_cost_nusd: Option<i64>,
    pub unpriced_responses: u64,
}

/// Each edge of a failure chain. A pass ends the chain without implying
/// which intervening action, if any, caused it.
pub fn reruns(reader: &Reader<'_>, selection: &Selection, query: &str) -> Result<Vec<Retry>> {
    let (cond, params) = selection.condition();
    let runs = crate::session_sql::command_runs(&cond);
    let order = crate::session_sql::RUN_ORDER;
    let conn = reader.conn()?;
    let mut stmt = conn.prepare(&format!(
        "WITH runs AS ({runs}), pairs AS (
          SELECT *, lag(outcome) OVER w AS prior, lag(session_order) OVER w AS first_order,
             lag(message) OVER w AS first_message,lag(position) OVER w AS first_position,
             lag(ordinal) OVER w AS first_ordinal,lag(call_id) OVER w AS first_call,lag(at) OVER w AS first_at
          FROM runs WINDOW w AS (PARTITION BY session,command ORDER BY {order}))
         SELECT session,cwd,command,first_message,first_position,first_call,first_at,
                message,position,call_id,at,outcome,session_pk,first_order,session_order,first_ordinal
         FROM pairs WHERE prior='error' ORDER BY session,{order}"
    ))?;
    let mut edits = conn.prepare(
        "SELECT m.id,b.position,t.path FROM message m JOIN block b ON b.message_pk=m.pk
           JOIN tool_call t ON t.call_block_pk=b.pk
         WHERE m.session_pk=?1 AND (m.session_order,m.id,b.position)>(?2,?3,?4)
           AND (m.session_order,m.id,b.position)<(?5,?6,?7)
           AND t.action IN ('file_edit','file_write')
         ORDER BY m.session_order,m.id,b.position",
    )?;
    // Charge the response asking for the retry once, excluding the original
    // failed request. Two calls in a single response add no new charge.
    let mut costs = conn.prepare(&format!(
        "SELECT sum({cost}), count(*)-count({cost}) FROM message m
         WHERE m.session_pk=?1 AND (m.session_order,m.id)>(?2,?3)
           AND (m.session_order,m.id)<=(?4,?5)
           AND {response}",
        cost = crate::cost::COST,
        response = super::usage::own_responses()
    ))?;
    let mut rows = stmt.query(rusqlite::params_from_iter(params))?;
    let terms = query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase)
        .collect::<std::collections::BTreeSet<_>>();
    let mut timeline = None;
    let mut result = Vec::new();
    while let Some(row) = rows.next()? {
        let reference = |i: usize| -> rusqlite::Result<RunRef> {
            Ok(RunRef {
                message: row.get(i)?,
                position: row.get(i + 1)?,
                call_id: row.get(i + 2)?,
                at: row.get(i + 3)?,
            })
        };
        let failed = reference(3)?;
        let retry = reference(7)?;
        let session_pk: i64 = row.get(12)?;
        let start: Vec<u8> = row.get(13)?;
        let end: Vec<u8> = row.get(14)?;
        let command: String = row.get(2)?;
        let mut error_line = None;
        let mut matched_terms = 0;
        if !terms.is_empty() {
            let message = polylogue_model::MessageId::parse(&failed.message)
                .map_err(|e| crate::StoreError::stored_data(e.to_string()))?;
            let ordinal = row
                .get::<_, String>(15)?
                .parse()
                .map_err(|_| crate::StoreError::stored_data("invalid call ordinal"))?;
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
            if matched_terms == 0 || row.get::<_, String>(11)? != "ok" {
                continue;
            }
        }
        let parties = if let Some((a, b)) = failed.at.zip(retry.at).filter(|(a, b)| b >= a) {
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
        let changes = edits
            .query_map(
                rusqlite::params![
                    session_pk,
                    start,
                    failed.message,
                    failed.position,
                    end,
                    retry.message,
                    retry.position
                ],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let (model_cost_nusd, unpriced_responses) = costs.query_row(
            rusqlite::params![session_pk, start, failed.message, end, retry.message],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        result.push(Retry {
            session: row.get(0)?,
            cwd: row.get(1)?,
            command,
            parties,
            error_line,
            matched_terms,
            elapsed_ms: failed
                .at
                .zip(retry.at)
                .and_then(|(a, b)| b.checked_sub(a))
                .filter(|d| *d >= 0),
            failed,
            retry,
            outcome: if row.get::<_, String>(11)? == "ok" {
                "later passed"
            } else {
                "failed again"
            },
            edits: changes,
            model_cost_nusd,
            unpriced_responses,
        });
    }
    if !terms.is_empty() {
        result.sort_by_key(|r| std::cmp::Reverse((r.matched_terms, r.failed.at)));
    }
    Ok(result)
}
