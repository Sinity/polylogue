//! Series over the operator's logical days: a daily series with its
//! baseline and level changes, and prompts by weekday and hour.

use super::{Selection, usage};
use crate::{Reader, Result, session_sql};
use query_language::time::DaySetting;
use serde::Serialize;
use std::collections::BTreeMap;

/// A change in the level of a daily series.
#[derive(schemars::JsonSchema, Debug, Clone, PartialEq, Serialize)]
pub struct Change {
    /// The first day of the new level.
    pub day: String,
    pub mean_before: f64,
    pub mean_after: f64,
}

#[derive(schemars::JsonSchema, Debug, Clone, PartialEq, Serialize)]
pub struct Series {
    pub metric: String,
    /// `recorded`, or `recorded_known_values` when rows without a value
    /// are left out of the sum.
    pub covers: &'static str,
    /// The days are those of each source record's time.
    pub timed_by: &'static str,
    pub incomplete: bool,
    pub response_completeness_unknown: bool,
    pub unknown_spend_time: bool,
    /// Validated measured observations lacking a source record time.
    pub unplaced_observations: u64,
    /// What each day's integer value counts: `nusd` (API-equivalent cost in
    /// nano-USD), `tokens` or `count`.
    pub unit: &'static str,
    pub days: Vec<(String, i64)>,
    /// Mean of the 7 days before each day; `None` for the first week.
    pub baseline_7d: Vec<Option<f64>>,
    pub changes: Vec<Change>,
}

/// Splits a series where its mean shifts, by binary segmentation: a split
/// is kept when it lowers the squared error by more than a BIC-style
/// penalty, and each side is searched again. Returns the split indices.
fn changepoints(xs: &[f64], min_len: usize) -> Vec<usize> {
    fn cost(xs: &[f64]) -> f64 {
        let n = xs.len() as f64;
        let mean = xs.iter().sum::<f64>() / n;
        xs.iter().map(|x| (x - mean).powi(2)).sum()
    }
    let n = xs.len();
    if n < 2 * min_len {
        return vec![];
    }
    let var = cost(xs) / n as f64;
    let penalty = 2.0 * var.max(f64::MIN_POSITIVE) * (n as f64).ln();
    let mut out = vec![];
    let mut stack = vec![(0usize, n)];
    while let Some((a, b)) = stack.pop() {
        if b - a < 2 * min_len {
            continue;
        }
        let whole = cost(&xs[a..b]);
        let best = (a + min_len..=b - min_len)
            .map(|k| (k, cost(&xs[a..k]) + cost(&xs[k..b])))
            .min_by(|x, y| x.1.total_cmp(&y.1));
        if let Some((k, c)) = best
            && whole - c > penalty
        {
            out.push(k);
            stack.push((a, k));
            stack.push((k, b));
        }
    }
    out.sort_unstable();
    out
}

/// The daily series: name, the value each message (or row) adds, and the
/// rows it is read from. Each series reads its own population
/// ([`population`]).
const DAILY: [(&str, &str, &str); 6] = [
    (
        "tokens",
        "coalesce(m.input_tokens,0)+coalesce(m.cache_read_tokens,0)+coalesce(m.cache_write_tokens,0)
         +coalesce(m.output_tokens,0)+coalesce(m.reasoning_tokens,0)",
        "message m",
    ),
    ("api_cost", concat!("coalesce(", crate::cost::cost_sql!(), ", 0)"), "message m"),
    ("sessions", "0", "message m"),
    ("physical_sessions", "0", "message m"),
    (
        "prompts",
        "(m.written_by = 'human' AND m.prompt_kind = 'prose')",
        "message m",
    ),
    (
        "tool_errors",
        "1",
        "tool_call t JOIN block b ON b.pk = t.call_block_pk JOIN message m ON m.pk = b.message_pk",
    ),
];

const fn daily_names() -> [&'static str; DAILY.len()] {
    let mut out = [""; DAILY.len()];
    let mut i = 0;
    while i < DAILY.len() {
        out[i] = DAILY[i].0;
        i += 1;
    }
    out
}

static DAILY_NAMES: [&str; DAILY.len()] = daily_names();

/// The metrics [`daily`] takes.
pub static DAILY_METRICS: &[&str] = &DAILY_NAMES;

/// The rows a daily series counts (docs/measures.md, populations): tokens
/// and cost sum each own response once, on and off the active path; tool
/// errors are the counted failed calls; every other series reads the shown
/// messages.
fn population(metric: &str) -> String {
    match metric {
        "tokens" | "api_cost" => session_sql::own_responses(),
        "tool_errors" => session_sql::failed_calls("t", "m"),
        _ => session_sql::own_messages("m", None),
    }
}

type SessionsByDay = BTreeMap<jiff::civil::Date, std::collections::HashSet<i64>>;

/// A missed seek proves nothing about gaps: order time can differ from
/// message time. Return the range still needing evidence, if any.
fn occupied_days(
    sessions: &mut SessionsByDay,
    witness: &mut rusqlite::Statement<'_>,
    pk: i64,
    owner: i64,
    day: &DaySetting,
    [start, stop]: [i64; 2],
    [first, last]: [bool; 2],
) -> Result<Option<[jiff::civil::Date; 2]>> {
    use polylogue_model::session_order::time_prefix;
    let left = crate::calendar::date(day, start)?;
    let right = crate::calendar::date(day, stop)?;
    // Preserve both proven endpoints even when a middle day is missing.
    if first {
        sessions.entry(left).or_default().insert(owner);
    }
    if last {
        sessions.entry(right).or_default().insert(owner);
    }
    let mut date = left;
    loop {
        if !sessions
            .get(&date)
            .is_some_and(|seen| seen.contains(&owner))
        {
            let Ok(range) = day.day(date) else {
                return Ok(Some([date, right]));
            };
            let a = range.start.as_millisecond().max(start);
            let b = range.end.as_millisecond().min(stop.saturating_add(1));
            if !witness.query_row(
                rusqlite::params![pk, time_prefix(a), time_prefix(b), a, b],
                |r| r.get::<_, bool>(0),
            )? {
                return Ok(Some([date, right]));
            }
            sessions.entry(date).or_default().insert(owner);
        }
        if date == right {
            return Ok(None);
        }
        date = date.tomorrow().map_err(crate::StoreError::internal)?;
    }
}

enum Gaps {
    Covered,
    One(jiff::civil::Date),
    Several,
}

/// A later part can supply some or all of the missing observations.
/// Stop as soon as a single date can no longer resolve the session.
fn gaps(sessions: &SessionsByDay, owner: i64, [mut date, end]: [jiff::civil::Date; 2]) -> Gaps {
    let mut missing = Gaps::Covered;
    loop {
        if !sessions
            .get(&date)
            .is_some_and(|seen| seen.contains(&owner))
        {
            if matches!(missing, Gaps::One(_)) {
                return Gaps::Several;
            }
            missing = Gaps::One(date);
        }
        if date == end {
            return missing;
        }
        let Ok(next) = date.tomorrow() else {
            return Gaps::Several;
        };
        date = next;
    }
}

/// Selected parts of one logical session missing the same day.
#[derive(Default)]
struct MissingDay {
    parts: Vec<i64>,
    estimate: i64,
}

/// The first seek can have stopped on an earlier gap that a sibling
/// subsequently filled. Check the exact clipped interval for all parts
/// before excluding those order keys from the recorded-time search.
fn day_witness(
    conn: &rusqlite::Connection,
    missing: &MissingDay,
    selection: &Selection<'_>,
    day: &DaySetting,
    date: jiff::civil::Date,
) -> Result<Option<bool>> {
    use polylogue_model::session_order::time_prefix;
    let Ok(range) = day.day(date) else {
        return Ok(None);
    };
    let start = range
        .start
        .as_millisecond()
        .max(selection.since.unwrap_or(i64::MIN));
    let end = range
        .end
        .as_millisecond()
        .min(selection.until.unwrap_or(i64::MAX));
    let dated = "SELECT pk,session_order FROM message INDEXED BY message_time
                 WHERE at>=?2 AND at<?3";
    // The time index carries the order key and rowid. Only rows with
    // displaced order keys can still match. Verify both columns in the
    // session index before reading the message, even for tied keys.
    let selected = format!(
        "SELECT 1 FROM message m INDEXED BY message_session
         WHERE m.session_pk IN (SELECT value FROM json_each(?1)) AND {}",
        population("sessions")
    );
    // A highly reordered day can also be expensive. After 1024 displaced
    // keys a hit still proves presence, but a miss needs the direct scan.
    let sql = format!(
        "SELECT CASE
           WHEN EXISTS({selected} AND m.session_order>=?5 AND m.session_order<?6
                                  AND m.at>=?2 AND m.at<?3) THEN 1
           WHEN EXISTS({dated} LIMIT 1 OFFSET ?4) THEN NULL
           ELSE (SELECT CASE
                   WHEN count(*) FILTER (WHERE EXISTS({selected} AND m.session_order=t.session_order
                                                                AND m.pk=t.pk))>0 THEN 1
                   WHEN count(*)<1025 THEN 0 END
                 FROM ({dated} AND (session_order<?5 OR session_order>=?6) LIMIT 1025) t)
         END"
    );
    // Bound the probe once for the group. A single part retains the
    // original budget. Multiple parts can share up to two such budgets.
    let limit = missing.estimate.min(if missing.parts.len() == 1 {
        32_768
    } else {
        65_536
    }) * 2;
    let params = rusqlite::params![
        serde_json::to_string(&missing.parts)?,
        start,
        end,
        limit,
        time_prefix(start),
        time_prefix(end)
    ];
    Ok(conn
        .prepare_cached(&sql)?
        .query_row(params, |row| row.get(0))?)
}

/// A stored lower bound is an observed start. The upper bound is also
/// observed for exact spans, but can include the rest of a time bucket
/// for an uncertain window. Count a day only with an observed witness.
fn session_days(
    reader: &Reader<'_>,
    selection: &Selection<'_>,
    logical: bool,
    day: &DaySetting,
) -> Result<BTreeMap<jiff::civil::Date, i64>> {
    // When the closure already supplied the IDs in key order, read
    // ancestry directly from that set. A current own span below still
    // rejects every session wholly before the window.
    let with_ids = selection.until.is_none()
        && matches!(selection.members, super::Members::Stored { with_ids: true });
    let mut membership = Selection {
        since: None,
        until: None,
        undated: false,
        ..selection.clone()
    };
    let source = if with_ids {
        membership.members = super::Members::Archive;
        "temp.measure_member"
    } else {
        "session"
    };
    let (mut condition, mut params) = membership.member_condition("s.pk")?;
    let current = session_sql::current("s", "values");
    // The ordered fold publishes last_active_at from every dated message
    // alongside the narrower own span. Only a current fold can rule a
    // session out before looking up that span. A pending session may have
    // just received its first dated message.
    if let Some(since) = selection.since.filter(|_| !selection.undated && !with_ids) {
        params.to_mut().push(crate::SqlValue::Int(since));
        condition.push_str(&format!(
            " AND (s.last_active_at >= ?{} OR NOT {current})",
            params.len()
        ));
    }
    let conn = reader.conn()?;
    // Resolve ancestry while visiting the selected session, once even
    // when it occupies many days. The physical series needs no ancestry.
    let root = if logical {
        crate::query::fields::logical_root_id("s")
    } else {
        "NULL".into()
    };
    let bounded = selection.since.is_some() && selection.until.is_some() && !selection.undated;
    let estimate = if bounded { "s.message_count" } else { "NULL" };
    let mut roots = std::collections::HashMap::new();
    let mut statement = conn.prepare(&format!(
        "SELECT s.pk, {current}, b.value, b.field IS 'own_span', {root}, {estimate}
         FROM {source} s LEFT JOIN session_field_count b ON b.session_pk=s.pk AND b.field IN ('own_span','own_window')
         WHERE {condition}"
    ))?;
    let rows = statement.query_map(rusqlite::params_from_iter(params.iter()), |r| {
        <(i64, bool, Option<String>, bool, Option<String>, Option<i64>)>::try_from(r)
    })?;
    let mut sessions = SessionsByDay::new();
    // Order time is only a seek hint. A hit must also have a recorded
    // time on that day and belong to the same population as the fallback.
    let mut witness = conn.prepare(&format!(
        "SELECT EXISTS(SELECT 1 FROM message m INDEXED BY message_session
         WHERE m.session_pk=?1 AND m.session_order>=?2 AND m.session_order<?3
           AND m.at>=?4 AND m.at<?5 AND {})",
        population("sessions")
    ))?;
    let mut candidates = Vec::new();
    for row in rows {
        let (pk, current, span, exact, root, estimate) = row?;
        // Use the first selected part as a local key for this root.
        // Physical counts keep each part's own key.
        let owner = root.map_or(pk, |id| *roots.entry(id).or_insert(pk));
        let gap = if current && !selection.undated {
            // A current fold with no range saw no dated own message.
            let Some(span) = span else { continue };
            let [lo, hi]: [i64; 2] = serde_json::from_str(&span)?;
            if selection.since.is_some_and(|from| hi < from)
                || selection.until.is_some_and(|end| lo >= end)
            {
                continue;
            }
            let first = selection.since.is_none_or(|from| lo >= from);
            let last = exact && selection.until.is_none_or(|end| hi < end);
            // An exclusive end clips the last possible millisecond. The
            // disjointness test above guarantees that end > lo here.
            let start = selection.since.map_or(lo, |from| from.max(lo));
            let stop = selection.until.map_or(hi, |end| (end - 1).min(hi));
            if start > stop {
                continue;
            }
            let Some(gap) = occupied_days(
                &mut sessions,
                &mut witness,
                pk,
                owner,
                day,
                [start, stop],
                [first, last],
            )?
            else {
                continue;
            };
            Some(gap)
        } else {
            None
        };
        candidates.push((pk, owner, gap, estimate));
    }
    let mut missing = BTreeMap::<_, MissingDay>::new();
    let mut unresolved = Vec::new();
    let mut owners = std::collections::HashMap::new();
    let mut estimated_rows = 0_i64;
    let mut scan = |pk, owner| {
        unresolved.push(pk);
        if owner != pk {
            owners.insert(pk, owner);
        }
    };
    for (pk, owner, gap, estimate) in candidates {
        if let Some(range) = gap {
            match gaps(&sessions, owner, range) {
                Gaps::Covered => continue,
                Gaps::One(date) if let Some(n) = estimate.filter(|&n| n >= 8192) => {
                    let group = missing.entry((owner, date)).or_default();
                    group.parts.push(pk);
                    group.estimate = group.estimate.saturating_add(n);
                    continue;
                }
                _ => {}
            }
        }
        scan(pk, owner);
        // Even a pending session's old count can inform the plan. It
        // never supplies an answer or rules a message in or out.
        estimated_rows = estimated_rows.saturating_add(estimate.unwrap_or_default());
    }
    for ((owner, date), group) in missing {
        match day_witness(conn, &group, selection, day, date)? {
            Some(true) => {
                sessions.entry(date).or_default().insert(owner);
            }
            Some(false) => {}
            None => {
                estimated_rows = estimated_rows.saturating_add(group.estimate);
                for pk in group.parts {
                    scan(pk, owner);
                }
            }
        }
    }
    if !unresolved.is_empty() {
        // Membership, including origin and structural descendants, has already
        // been applied. Read uncertain sessions together with the same window.
        let keys = [crate::SqlValue::Text(serde_json::to_string(&unresolved)?)];
        let fallback = Selection {
            members: super::Members::Query("SELECT value FROM json_each(?1)", &keys),
            origins: None,
            ..selection.clone()
        };
        // An order hint can miss a day in a long session. When the
        // entire recorded-time window is smaller, intersect covering
        // keys before reading message rows. Bound both the index probe
        // and the temporary set. Unary + keeps the session scan in charge.
        let mut intersect = String::new();
        if estimated_rows >= 1024 {
            let (time, bindings) = fallback.time_clauses();
            let timed = format!(
                "SELECT m.pk FROM message m INDEXED BY message_time WHERE {}",
                time.join(" AND ")
            );
            // A broad week can contain hundreds of thousands of messages.
            // Reject it after a small fixed probe, even for long sessions.
            let wide: bool = conn.query_row(
                &format!("SELECT EXISTS({timed} LIMIT 1 OFFSET 512)"),
                rusqlite::params_from_iter(bindings.iter()),
                |row| row.get(0),
            )?;
            if !wide {
                intersect = format!("+m.pk IN ({timed}) AND ");
            }
        }
        let (condition, params) = fallback.condition();
        let mut statement = conn.prepare(&format!(
            "SELECT m.at, m.session_pk FROM message m INDEXED BY message_session
             WHERE {intersect}m.at IS NOT NULL AND {} AND {condition}",
            population("sessions")
        ))?;
        let rows = statement.query_map(rusqlite::params_from_iter(params.iter()), |r| {
            <(i64, i64)>::try_from(r)
        })?;
        for row in rows {
            let (at, pk) = row?;
            sessions
                .entry(crate::calendar::date(day, at)?)
                .or_default()
                .insert(owners.get(&pk).copied().unwrap_or(pk));
        }
    }
    Ok(sessions
        .into_iter()
        .map(|(date, seen)| (date, seen.len() as i64))
        .collect())
}

/// A daily series of `metric` (one of [`DAILY_METRICS`]) over logical
/// days. A day with no activity is 0.
pub fn daily(
    reader: &Reader<'_>,
    selection: &Selection,
    metric: &str,
    day: &DaySetting,
) -> Result<Series> {
    let (cond, params) = selection.condition();
    let Some((_, expr, from)) = DAILY.iter().find(|(name, _, _)| *name == metric) else {
        return Err(polylogue_model::Reason::UnknownChoice {
            field: "a daily series".into(),
            value: metric.into(),
            known: DAILY_METRICS.iter().collect(),
        }
        .into());
    };
    let measured = matches!(metric, "tokens" | "api_cost");
    let mut response_unknown = measured
        && (usage::unknown_scope(reader, selection)?
            || usage::unknown_items(reader, &cond, &params)? > 0);
    let mut incomplete = response_unknown;
    let mut unknown_spend_time = false;
    let mut unplaced_observations = 0;
    let known_rows = population(metric);
    let missing = match metric {
        "tokens" => {
            "m.input_tokens IS NULL OR m.output_tokens IS NULL OR m.cache_read_tokens IS NULL OR m.cache_write_tokens IS NULL OR m.reasoning_tokens IS NULL"
        }
        "api_cost" => concat!(crate::cost::cost_sql!(), " IS NULL"),
        _ => "0",
    };
    if measured {
        let untimed = Selection {
            since: None,
            until: None,
            ..selection.clone()
        };
        let (condition, values) = untimed.condition();
        incomplete |= reader.conn()?.query_row(&format!("SELECT EXISTS(SELECT 1 FROM message m WHERE {known_rows} AND m.at IS NULL AND {condition})"),rusqlite::params_from_iter(values.iter()),|r|r.get::<_,bool>(0))?;
    }
    let session_metric = matches!(metric, "sessions" | "physical_sessions");
    let mut by_day = if session_metric {
        session_days(reader, selection, metric == "sessions", day)?
    } else {
        BTreeMap::new()
    };
    let mut add = |date: jiff::civil::Date, value: i64| -> Result<()> {
        let sum = by_day.entry(date).or_default();
        *sum = sum.checked_add(value).ok_or_else(|| {
            crate::StoreError::stored_data(format!("daily {metric} sum exceeds i64"))
        })?;
        Ok(())
    };
    if !session_metric {
        let mut stmt = reader.conn()?.prepare(&format!(
            "SELECT m.at, {expr}, ({missing}) FROM {from} WHERE m.at IS NOT NULL AND {known_rows} AND {cond}"
        ))?;
        let rows = stmt.query_map(rusqlite::params_from_iter(params.iter()), |r| {
            <(i64, i64, bool)>::try_from(r)
        })?;
        for row in rows {
            let (at, v, missing) = row?;
            incomplete |= missing;
            add(crate::calendar::date(day, at)?, v)?;
        }
    }
    if measured {
        let recorded = usage::recorded_with(reader, selection, |at, observation, cost| {
            let Some(at) = at else {
                unplaced_observations += 1;
                return Ok(());
            };
            let value = if metric == "api_cost" {
                cost
            } else {
                let u = &observation.usage;
                let mut sum = None::<u64>;
                for n in [
                    u.input,
                    u.cached_input,
                    u.cache_write,
                    u.output,
                    u.reasoning,
                ]
                .into_iter()
                .flatten()
                {
                    sum = Some(sum.unwrap_or(0).checked_add(n).ok_or_else(|| {
                        crate::StoreError::stored_data("daily recorded token sum exceeds u64")
                    })?);
                }
                sum.map(|n| {
                    crate::ResultExt::or_stored(
                        i64::try_from(n),
                        "daily recorded token sum exceeds i64",
                    )
                })
                .transpose()?
            };
            if let Some(value) = value {
                add(crate::calendar::date(day, at)?, value)?;
            } else {
                incomplete = true;
            }
            Ok(())
        })?;
        unknown_spend_time = recorded.untimed_observations > 0;
        response_unknown |= recorded.observations > 0;
        incomplete |= response_unknown
            || unknown_spend_time
            || recorded.unconfirmed_observations > 0
            || unplaced_observations > 0;
    }
    let mut days = vec![];
    if let (Some(first), Some(last)) =
        (by_day.keys().next().copied(), by_day.keys().last().copied())
    {
        let mut d = first;
        while d <= last {
            days.push((d.to_string(), by_day.get(&d).copied().unwrap_or(0)));
            d = d.tomorrow().map_err(crate::StoreError::internal)?;
        }
    }
    let xs: Vec<f64> = days.iter().map(|d| d.1 as f64).collect();
    let baseline_7d = (0..xs.len())
        .map(|i| (!incomplete && i >= 7).then(|| xs[i - 7..i].iter().sum::<f64>() / 7.0))
        .collect();
    let cuts = if incomplete {
        vec![]
    } else {
        changepoints(&xs, 7)
    };
    let mut edges = vec![0];
    edges.extend(&cuts);
    edges.push(xs.len());
    let mean = |a: usize, b: usize| xs[a..b].iter().sum::<f64>() / (b - a) as f64;
    let changes = cuts
        .iter()
        .enumerate()
        .map(|(i, &k)| Change {
            day: days[k].0.clone(),
            mean_before: mean(edges[i], k),
            mean_after: mean(k, edges[i + 2]),
        })
        .collect();
    Ok(Series {
        metric: metric.to_owned(),
        covers: if measured {
            "recorded_known_values"
        } else {
            "recorded"
        },
        timed_by: "source_record_time",
        incomplete,
        response_completeness_unknown: response_unknown,
        unknown_spend_time,
        unplaced_observations,
        unit: match metric {
            "api_cost" => "nusd",
            "tokens" => "tokens",
            _ => "count",
        },
        days,
        baseline_7d,
        changes,
    })
}

/// Human prompts by logical weekday (Monday first) and civil clock hour.
#[derive(schemars::JsonSchema, Debug, Clone, PartialEq, Serialize)]
pub struct Rhythm {
    pub zone: String,
    pub prompts: u64,
    pub grid: [[u64; 24]; 7],
}

pub fn rhythm(reader: &Reader<'_>, selection: &Selection, day: &DaySetting) -> Result<Rhythm> {
    let (cond, params) = selection.condition();
    let mut stmt = reader.conn()?.prepare(&format!(
        "SELECT m.at FROM message m WHERE m.at IS NOT NULL AND m.written_by = 'human'
           AND m.prompt_kind = 'prose' AND {} AND {cond}",
        session_sql::own_messages("m", None)
    ))?;
    let rows = stmt.query_map(rusqlite::params_from_iter(params.iter()), |r| {
        r.get::<_, i64>(0)
    })?;
    let zone = day.zone();
    let mut grid = [[0u64; 24]; 7];
    let mut prompts = 0;
    for at in rows {
        let Ok(ts) = jiff::Timestamp::from_millisecond(at?) else {
            continue;
        };
        let local = ts.to_zoned(zone.clone());
        let wd = day
            .logical_day(ts)
            .map_err(crate::StoreError::internal)?
            .weekday()
            .to_monday_zero_offset() as usize;
        grid[wd][local.hour() as usize] += 1;
        prompts += 1;
    }
    Ok(Rhythm {
        zone: day.zone_name().to_string(),
        prompts,
        grid,
    })
}

#[cfg(test)]
mod tests;
