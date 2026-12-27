//! Page-local windows. Count starts once and clip elapsed time at each boundary.
use super::*;
use query_language::time::DaySetting;

#[derive(Debug, Serialize, schemars::JsonSchema)]
pub struct Window {
    pub buckets: Vec<Bucket>,
    pub runs: Vec<Run>,
    pub densest: Vec<Band>,
    pub lanes: Vec<Lane>,
}
#[derive(Debug, Serialize, schemars::JsonSchema)]
pub struct Lane {
    pub party: Party,
    pub sum_ms: i64,
    pub union_ms: i64,
    pub overlap_ms: i64,
    pub unknown: usize,
}
#[derive(Debug, Serialize, schemars::JsonSchema)]
pub struct Bucket {
    pub start: i64,
    pub end: i64,
    pub sessions: usize,
    pub messages: usize,
    pub calls: usize,
    pub milliseconds: BTreeMap<Party, i64>,
    pub dominant: Option<Party>,
}
#[derive(Debug, Serialize, schemars::JsonSchema)]
pub struct Run {
    pub start: i64,
    pub end: i64,
    pub party: Party,
}
#[derive(Debug, Serialize, schemars::JsonSchema)]
pub struct Band {
    pub start: i64,
    pub end: i64,
    pub events: usize,
}

pub fn window(
    reader: &Reader<'_>,
    sessions: &[SessionTime],
    selection: &Selection<'_>,
    day: &DaySetting,
    hour: bool,
) -> Result<Window> {
    let spans = || sessions.iter().filter_map(|s| s.span.as_ref());
    let mut result = Window {
        buckets: vec![],
        runs: vec![],
        densest: vec![],
        lanes: vec![],
    };
    let Some(mut start) = selection
        .since
        .or_else(|| spans().filter_map(|s| s.first_at).min())
    else {
        return Ok(result);
    };
    let Some(until) = selection.until.or_else(|| {
        spans()
            .filter_map(|s| s.last_at)
            .max()
            .map(|t| t.saturating_add(1))
    }) else {
        return Ok(result);
    };
    while start < until {
        let range = day.day(crate::calendar::date(day, start)?).map_err(|e| {
            polylogue_model::Reason::OutsideCalendar {
                problem: e.to_string(),
            }
        })?;
        let mut end = range.end.as_millisecond().min(until);
        if hour {
            let base = range.start.as_millisecond();
            end = end.min(base + ((start - base) / 3600000 + 1) * 3600000);
        }
        result.buckets.push(Bucket {
            start,
            end,
            sessions: 0,
            messages: 0,
            calls: 0,
            milliseconds: BTreeMap::new(),
            dominant: None,
        });
        start = end;
    }
    let Some(first) = result.buckets.first().map(|b| b.start) else {
        return Ok(result);
    };
    let mut lanes = BTreeMap::<Party, (Vec<(i64, i64)>, usize)>::new();
    let conn = reader.conn()?;
    let mut lookup = conn.prepare_cached("SELECT pk FROM session WHERE id=?")?;
    for session in sessions {
        let pk = lookup.query_row([&session.session], |r| r.get(0))?;
        let rows = read_rows(conn, pk)?;
        let timeline = rows.timeline();
        for (at, call) in rows
            .messages
            .iter()
            .filter_map(|m| m.at.map(|at| (at, false)))
            .chain(
                rows.tools
                    .iter()
                    .filter_map(|t| t.start.map(|at| (at, true))),
            )
        {
            if at < first || at >= until {
                continue;
            }
            let n = result.buckets.partition_point(|b| b.end <= at);
            if call {
                result.buckets[n].calls += 1;
            } else {
                result.buckets[n].messages += 1;
            }
        }
        for fact in rows.facts {
            let (intervals, unknown) = lanes.entry(fact.party).or_default();
            if let Some((a, b)) = fact
                .start
                .zip(fact.end)
                .filter(|_| fact.duration_ms().is_some())
            {
                if a < until && b > first {
                    intervals.push((a.max(first), b.min(until)));
                }
            } else {
                *unknown += 1;
            }
        }
        let Some((a, b)) = session
            .span
            .as_ref()
            .and_then(|s| s.first_at.zip(s.last_at))
        else {
            continue;
        };
        let lower = result.buckets.partition_point(|bucket| bucket.end <= a);
        for bucket in result.buckets[lower..]
            .iter_mut()
            .take_while(|bucket| bucket.start <= b)
        {
            bucket.sessions += 1;
            for part in timeline.between(a.max(bucket.start), b.min(bucket.end)) {
                *bucket.milliseconds.entry(part.party).or_default() += part.ms;
            }
        }
    }
    for (party, (intervals, unknown)) in lanes {
        let sum_ms = intervals.iter().map(|(a, b)| b - a).sum();
        let union_ms = union_ms(intervals);
        result.lanes.push(Lane {
            party,
            sum_ms,
            union_ms,
            overlap_ms: sum_ms - union_ms,
            unknown,
        });
    }
    let peak = result
        .buckets
        .iter()
        .map(|b| b.messages + b.calls)
        .max()
        .unwrap_or_default();
    for b in &mut result.buckets {
        if let Some(max) = b.milliseconds.values().max() {
            let mut winners = b
                .milliseconds
                .iter()
                .filter(|(_, ms)| *ms == max)
                .map(|(party, _)| *party);
            if let Some(party) = winners.next()
                && winners.next().is_none()
            {
                b.dominant = Some(party);
                if let Some(last) = result
                    .runs
                    .last_mut()
                    .filter(|r| r.end == b.start && r.party == party)
                {
                    last.end = b.end;
                } else {
                    result.runs.push(Run {
                        start: b.start,
                        end: b.end,
                        party,
                    });
                }
            }
        }
        if peak > 0 && b.messages + b.calls == peak {
            if let Some(last) = result.densest.last_mut().filter(|r| r.end == b.start) {
                last.end = b.end;
                last.events += peak;
            } else {
                result.densest.push(Band {
                    start: b.start,
                    end: b.end,
                    events: peak,
                });
            }
        }
    }
    Ok(result)
}
