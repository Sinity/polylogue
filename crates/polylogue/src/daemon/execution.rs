//! Deadlines as callers name them, and the refusal of a read that ran out.
//! Only read work is interrupted; a committed write keeps its result.
pub(crate) mod flight;
use command_surface::Answer;
use polylogue_store::read::limit::ReadLimit;
use std::time::Duration;

pub const DEFAULT_READ_DEADLINE_MS: u64 = 30_000;
pub(crate) struct ReadOutcome {
    pub degraded: bool,
    pub failed: bool,
    pub deadline: bool,
    pub budget: Duration,
}

pub fn default_read_deadline() -> Duration {
    Duration::from_millis(DEFAULT_READ_DEADLINE_MS)
}

#[cfg(test)]
pub fn deadline(duration: Duration) -> i64 {
    jiff::Timestamp::now()
        .as_millisecond()
        .saturating_add(i64::try_from(duration.as_millis()).unwrap_or(i64::MAX))
}

/// The time left until `deadline_ms`, none once it has passed.
pub fn remaining(deadline_ms: i64) -> Duration {
    Duration::from_millis(
        deadline_ms
            .saturating_sub(jiff::Timestamp::now().as_millisecond())
            .max(0) as u64,
    )
}

/// A socket timeout has no statement to suggest, but obeys the same
/// deadline and scope rules as a stopped daemon read.
pub(crate) fn timeout_hint(may_lift: bool, one_session: bool) -> &'static str {
    match (may_lift, one_session) {
        (true, true) => {
            "rerun without a deadline (`deadline: null`; `--deadline none` on the command line)"
        }
        (true, false) => {
            "rerun without a deadline (`deadline: null`; `--deadline none` on the command line), or narrow to one session"
        }
        (false, true) => "narrow to a shorter time range",
        (false, false) => "narrow to one session or a shorter time range",
    }
}

/// A stopped read names its stage and any shorter query suited to the caller.
pub fn stopped_read<T>(
    error: &polylogue_store::StoreError,
    stage: &str,
    text: Option<&str>,
    limit: &ReadLimit,
) -> Answer<T> {
    let (failure, notes) = describe_stop(crate::protocol::store_failure(error), stage, text, limit);
    let mut answer = Answer::error(failure);
    answer.envelope.notes = notes;
    answer
}

/// A failed step needs the same guidance without replacing the line's receipts.
pub(crate) fn describe_stop(
    mut failure: command_surface::Failure,
    stage: &str,
    text: Option<&str>,
    limit: &ReadLimit,
) -> (command_surface::Failure, Vec<String>) {
    let context = stage == "context";
    let stage = limit
        .stage()
        .map_or_else(|| stage.to_owned(), str::to_owned);
    let query = (!context && matches!(stage.as_str(), "page" | "similarity"))
        .then(|| text.and_then(narrower))
        .flatten();
    // A query of one session cannot be narrowed to one.
    let one_session = !context && text.is_some_and(names_session);
    let hint = if let Some(query) = query {
        failure = failure.with_suggestion(command_surface::Suggestion::Query(query));
        if one_session {
            "restrict the query to a shorter time range"
        } else {
            "restrict the query to a shorter time range or one session"
        }
    } else {
        timeout_hint(
            crate::daemon::handler::may_lift_deadline(limit, text.is_some()),
            one_session,
        )
    };
    failure.hint = Some(hint.into());
    failure.retryable = true;
    let steps = limit.statement_steps();
    let mut notes = vec![format!(
        "stopped during {stage} after {steps} SQLite steps; rows scanned are unknown"
    )];
    notes.extend(
        limit
            .stage_timings()
            .into_iter()
            .map(|(stage, spent)| format!("{stage} took {:.1} ms", spent.as_secs_f64() * 1000.0)),
    );
    (failure, notes)
}

/// The costliest statements a read record lists, and how much of each
/// statement's text.
const STATEMENTS_SHOWN: usize = 6;
const STATEMENT_TEXT_SHOWN: usize = 240;

/// How many slow reads status keeps, the most recent.
pub(crate) const SLOW_READS_KEPT: usize = 32;

static SLOW_READS: std::sync::Mutex<std::collections::VecDeque<crate::protocol::status::SlowRead>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

/// The kept slow reads, oldest first.
pub(crate) fn slow_reads() -> Vec<crate::protocol::status::SlowRead> {
    use polylogue_model::LockExt as _;
    SLOW_READS.locked().iter().cloned().collect()
}

/// One record for a completed finite read that was slow, or for any one
/// while the performance log is on, using only daemon labels, clock
/// measurements and a safe correlation key. A slow read is also kept for
/// `status`, from the same measurements the record prints.
pub(crate) fn read_record(
    elapsed: Duration,
    operation: &str,
    request_id: &str,
    outcome: ReadOutcome,
    limit: &ReadLimit,
) -> Option<String> {
    // With the performance log on, every finite read is recorded, so a
    // benchmark reads each call's cost from the daemon itself.
    let slow = outcome.deadline || elapsed >= outcome.budget;
    if !slow && !polylogue_store::log::performance_enabled() {
        return None;
    }
    let read = slow_read(elapsed, operation, request_id, outcome, limit);
    let mut message = format!("{}read {}", if slow { "slow " } else { "" }, read.summary());
    for cost in limit.statement_costs().into_iter().take(STATEMENTS_SHOWN) {
        let counters = cost.counters;
        let sql = cost.sql.split_whitespace().collect::<Vec<_>>().join(" ");
        let sql = sql.chars().take(STATEMENT_TEXT_SHOWN).collect::<String>();
        message.push_str(&format!(
            " | statement: {} steps, {} in full scans, {} sorts, {} runs, {:.1} ms: {sql}",
            counters.steps,
            counters.scan_steps,
            counters.sorts,
            cost.runs,
            cost.elapsed.as_secs_f64() * 1000.0,
        ));
    }
    if slow {
        use polylogue_model::LockExt as _;
        let mut kept = SLOW_READS.locked();
        if kept.len() == SLOW_READS_KEPT {
            kept.pop_front();
        }
        kept.push_back(read);
    }
    Some(message)
}

fn slow_read(
    elapsed: Duration,
    operation: &str,
    request_id: &str,
    outcome: ReadOutcome,
    limit: &ReadLimit,
) -> crate::protocol::status::SlowRead {
    let request = uuid::Uuid::parse_str(request_id).map_or_else(
        |_| blake3::hash(request_id.as_bytes()).to_hex()[..16].to_owned(),
        |uuid| uuid.to_string(),
    );
    // Each static stage occurs once, even across many pages. A short
    // stage must not disappear when another one takes longer.
    let mut stages = limit.stage_timings();
    stages.sort_by_key(|(_, elapsed)| std::cmp::Reverse(*elapsed));
    crate::protocol::status::SlowRead {
        at: polylogue_model::Timestamp::from_unix_ms(jiff::Timestamp::now().as_millisecond()),
        operation: operation.to_owned(),
        request,
        degraded: outcome.degraded,
        failed: outcome.failed,
        milliseconds: elapsed.as_secs_f64() * 1000.0,
        sqlite_steps: limit.statement_steps(),
        stages: stages
            .into_iter()
            .map(|(name, spent)| crate::protocol::status::StageTime {
                stage: name.to_owned(),
                milliseconds: spent.as_secs_f64() * 1000.0,
            })
            .collect(),
    }
}

/// Whether every row of `query` is of a session it names.
pub(crate) fn names_session(query: &str) -> bool {
    if matches!(
        polylogue_model::Reference::parse(query),
        Ok(polylogue_model::Reference::Session(_))
    ) {
        return true;
    }
    use polylogue_query::ast::{ConditionKind, Source};
    let Ok(parsed) = polylogue_query::parse(query) else {
        return false;
    };
    let Source::Unit {
        condition: Some(condition),
        ..
    } = &parsed.source
    else {
        return false;
    };
    polylogue_query::selection::top_level_refs(condition)
        .iter()
        .any(|condition| match &condition.kind {
            ConditionKind::Match { field, .. } => {
                field.eq_ignore_ascii_case("session") || field.eq_ignore_ascii_case("session.id")
            }
            ConditionKind::Reference { reference } => reference.starts_with("session:"),
            _ => false,
        })
}

pub(crate) fn narrower(query: &str) -> Option<String> {
    use polylogue_query::ast::{ConditionKind, Expression, Source, Unit};
    let parsed = polylogue_query::parse(query).ok()?;
    if let Source::Unit {
        unit,
        condition: Some(condition),
        ..
    } = &parsed.source
    {
        let time =
            Unit::from_name(unit).and_then(|unit| polylogue_query::units::spec(unit).main_time);
        let is_time = |expression: &Expression| matches!(expression, Expression::Field { name } if time.is_some_and(|time| name.eq_ignore_ascii_case(time)));
        if polylogue_query::selection::top_level(condition)
            .iter()
            .any(|condition| match &condition.kind {
                ConditionKind::Since { .. } | ConditionKind::Until { .. } => true,
                ConditionKind::Compare { left, right, .. } => is_time(left) || is_time(right),
                ConditionKind::Between { left, .. } | ConditionKind::TimeRange { left, .. } => {
                    is_time(left)
                }
                _ => false,
            })
        {
            return None;
        }
    }
    let suggestion = match parsed.source {
        Source::Unit {
            condition: Some(cond),
            ..
        } => {
            let span = cond.span;
            let condition = &query[span.start..span.end];
            let trimmed = condition.trim_end();
            format!(
                "{}({trimmed}) since:1d{}{}",
                &query[..span.start],
                &condition[trimmed.len()..],
                &query[span.end..]
            )
        }
        Source::Unit {
            condition: None, ..
        } => {
            let start = query.len() - query.trim_start().len();
            let end = query[start..]
                .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .map_or(query.len(), |end| start + end);
            format!("{} where since:1d{}", &query[..end], &query[end..])
        }
        _ => return None,
    };
    polylogue_query::parse(&suggestion).ok().map(|_| suggestion)
}

#[cfg(test)]
mod tests;
