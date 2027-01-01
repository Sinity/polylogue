//! Subscription quota: for each tool's
//! 5-hour and weekly windows, how much is used, how fast it is burning, and
//! when it runs out. Windows come from what the tool reported (Codex sends
//! its windows with every token count; Claude Code records a limit only
//! when it refuses a turn); a window nothing reported is inferred and
//! labelled so. A figure no source gives is `None`.

pub(crate) mod resume;

use super::{Selection, UsageMeasure, usage};
use crate::{Reader, Result};
use polylogue_model::{QuotaLimit, QuotaSample, Timestamp};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

const MINUTE: i64 = 60_000;
const HOUR: i64 = 60 * MINUTE;

/// The subscription a window belongs to: the tool's limit name.
#[derive(schemars::JsonSchema, Debug, Clone, PartialEq, Serialize)]
pub struct Observation {
    /// Record/emission time, not necessarily when the provider measured it.
    pub at: Option<i64>,
    pub measured_at: Option<i64>,
    /// The origin that reported it (`claude-code`, `codex`).
    pub tool: String,
    /// The tool's name for the limit (`codex`, `five_hour`, `seven_day`, …).
    pub limit: String,
    pub window_minutes: i64,
    /// The window starts with the first response after the previous one
    /// ended.
    pub from_first_response: bool,
    pub used_percent: Option<f64>,
    /// Unix ms.
    pub resets_at: Option<i64>,
    /// Claude Code: `allowed`, `allowed_warning` or `rejected`.
    pub status: Option<String>,
}

#[derive(schemars::JsonSchema, Debug, Clone, PartialEq, Serialize)]
pub struct Credits {
    pub balance: String,
    pub measured_at: Option<i64>,
    pub recorded_at: Option<i64>,
}

#[derive(schemars::JsonSchema, Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowSource {
    /// The tool reported this window's reset.
    Reported,
    /// Projected from an earlier reported reset by the window's length.
    Projected,
    /// Built from message times alone.
    Inferred,
}

#[derive(schemars::JsonSchema, Debug, Clone, PartialEq, Serialize)]
pub struct Window {
    pub tool: String,
    pub limit: String,
    pub window_minutes: i64,
    pub source: WindowSource,
    pub starts_at: i64,
    pub resets_at: i64,
    /// The latest report inside this window.
    pub measured_at: Option<i64>,
    pub used_percent: Option<f64>,
    pub remaining_percent: Option<f64>,
    /// Percent per hour, from two or more observations in the window.
    pub burn_percent_per_hour: Option<f64>,
    /// When the window was or will be used up, if before its reset.
    pub exhausted_at: Option<i64>,
    /// Burn known and the window lasts to its reset.
    pub lasts_to_reset: bool,
    pub status: Option<String>,
    pub usage: Option<UsageMeasure>,
    /// Tokens of every kind per hour since the window's first response.
    pub tokens_per_hour: Option<f64>,
    /// API-equivalent money per hour, over priced responses.
    pub api_cost_per_hour: Option<polylogue_model::money::Amount>,
    /// Tokens at reset if the burn so far continues.
    pub projected_tokens: Option<u64>,
}

#[derive(schemars::JsonSchema, Debug, Clone, PartialEq, Serialize)]
pub struct ToolQuota {
    pub tool: String,
    pub plan: Option<String>,
    pub credits: Option<Credits>,
    pub windows: Vec<Window>,
    /// Samples that cannot be placed in a provider window.
    pub unplaced: Vec<Observation>,
    /// Samples whose reset is earlier than the sample itself: ignored for
    /// windows and burn.
    pub stale_samples: usize,
    /// Recorded usage whose spend time cannot be assigned to a window.
    pub recorded_usage: usage::RecordedUsage,
}

#[derive(schemars::JsonSchema, Debug, Clone, PartialEq, Serialize)]
pub struct Quota {
    pub now: i64,
    pub tools: Vec<ToolQuota>,
}

/// Every limit reading of one response. A sample whose window length is
/// not a positive number of minutes whose arithmetic fits cannot place a
/// window and is left out.
fn observations(tool: &str, at: Option<i64>, sample: &QuotaSample) -> Vec<Observation> {
    sample
        .windows
        .iter()
        .filter(|w| w.limit.minutes > 0 && w.limit.minutes.checked_mul(4 * MINUTE).is_some())
        .map(|w| Observation {
            at,
            measured_at: at,
            tool: tool.to_owned(),
            limit: w.limit.limit.to_string(),
            window_minutes: w.limit.minutes,
            from_first_response: w.limit.from_first_response,
            used_percent: w.used_percent,
            resets_at: w.resets_at.map(Timestamp::unix_ms),
            status: w.status.clone(),
        })
        .collect()
}

/// The window containing `now` for one limit, from its observations
/// (sorted by time). `None` when nothing was ever reported for it.
fn current_window(obs: &[Observation], now: i64) -> Option<(WindowSource, i64, i64)> {
    let len = obs.first()?.window_minutes * MINUTE;
    let latest_reset = obs.iter().filter_map(|o| o.resets_at).max()?;
    if latest_reset > now {
        return Some((WindowSource::Reported, latest_reset - len, latest_reset));
    }
    // Windows of a fixed-schedule limit follow one another; step from the
    // last reported reset to the one after now.
    let steps = (now - latest_reset) / len + 1;
    let end = latest_reset + steps * len;
    Some((WindowSource::Projected, end - len, end))
}

/// Five-hour blocks from response times (sorted), the way the tools bill
/// them: a block starts at the hour of the first response after the
/// previous block ended and lasts `len`. Reported windows (`reported_windows`) are
/// fixed and win: a response inside one belongs to it, and an inferred
/// block ends where a reported one begins, so a response before a reported
/// reset never moves the windows after it.
fn blocks(
    times: &[i64],
    reported_windows: &[(i64, i64)],
    len: i64,
) -> Vec<(WindowSource, i64, i64)> {
    let mut reported_windows: Vec<(i64, i64)> = reported_windows.to_vec();
    reported_windows.sort_unstable();
    reported_windows.dedup();
    let mut out: Vec<(WindowSource, i64, i64)> = reported_windows
        .iter()
        .map(|&(s, e)| (WindowSource::Reported, s, e))
        .collect();
    let mut open: Option<(i64, i64)> = None;
    for &t in times {
        if reported_windows.iter().any(|&(s, e)| s <= t && t < e) {
            continue;
        }
        if let Some((_, end)) = open
            && t < end
        {
            continue;
        }
        let start = t - t.rem_euclid(HOUR);
        let next_reported_start = reported_windows
            .iter()
            .map(|&(s, _)| s)
            .filter(|&s| s > start)
            .min();
        let end = next_reported_start.map_or(start + len, |a| a.min(start + len));
        open = Some((start, end));
        out.push((WindowSource::Inferred, start, end));
    }
    out.sort_by_key(|&(_, s, _)| s);
    out
}

/// The quota samples of the archive, embedded in responses or recorded as
/// reports, by tool.
#[derive(Default)]
struct QuotaSamples {
    obs: Vec<Observation>,
    plans: Vec<(String, String)>,
    credits: Vec<(String, Credits)>,
    tools: Vec<String>,
}

impl QuotaSamples {
    /// One sample of `tool`, emitted at `recorded_at` and measured at
    /// `measured_at`.
    fn add(
        &mut self,
        tool: &str,
        recorded_at: Option<i64>,
        measured_at: Option<i64>,
        sample: &QuotaSample,
    ) {
        if let Some(plan) = &sample.plan {
            self.plans.push((tool.to_owned(), plan.clone()));
        }
        if let Some(balance) = &sample.credits {
            self.credits.push((
                tool.to_owned(),
                Credits {
                    balance: balance.clone(),
                    measured_at,
                    recorded_at,
                },
            ));
        }
        for mut observation in observations(tool, recorded_at, sample) {
            observation.measured_at = measured_at;
            self.obs.push(observation);
        }
        if !self.tools.iter().any(|t| t == tool) {
            self.tools.push(tool.to_owned());
        }
    }
}

pub(super) fn visit_samples(
    reader: &Reader<'_>,
    selection: &Selection<'_>,
    mut visit: impl FnMut(&str, Option<i64>, Option<i64>, &QuotaSample),
) -> Result<()> {
    {
        let (condition, params) = selection.condition();
        let mut stmt = reader.conn()?.prepare(&format!(
            "SELECT s.origin, m.at, json_extract(m.attrs_json, '$.production.quota')
             FROM message m JOIN session s ON s.pk = m.session_pk
             WHERE {condition} AND m.at IS NOT NULL
               AND json_extract(m.attrs_json, '$.production.quota') IS NOT NULL
             ORDER BY m.at"
        ))?;
        let rows = stmt.query_map(rusqlite::params_from_iter(params.iter()), |r| {
            <(String, i64, String)>::try_from(r)
        })?;
        for row in rows {
            let (tool, at, sample) = row?;
            let sample: QuotaSample = serde_json::from_str(&sample)?;
            visit(&tool, Some(at), Some(at), &sample);
        }
    }
    super::reports::visit::<polylogue_model::QuotaReport>(
        reader,
        selection,
        polylogue_model::reports::QUOTA_REPORT,
        |tool, recorded_at, value| {
            // Unknown emission time sorts before timed records; no provider
            // timing is inferred from it.
            visit(
                tool,
                recorded_at,
                value.measured_at.map(Timestamp::unix_ms),
                &value.sample,
            );
            Ok(())
        },
    )
}

/// Reads every quota reading and builds the report for `now`. `known` names
/// the tools that have a subscription quota and the limits each has
/// whether or not a sample named them.
pub fn quota(reader: &Reader<'_>, now: i64, known: &[(&str, &[QuotaLimit])]) -> Result<Quota> {
    let mut samples = QuotaSamples {
        tools: known.iter().map(|(t, _)| (*t).to_owned()).collect(),
        ..QuotaSamples::default()
    };
    visit_samples(
        reader,
        &Selection::default(),
        |tool, at, measured, sample| {
            samples.add(tool, at, measured, sample);
        },
    )?;
    let QuotaSamples {
        mut obs,
        plans,
        credits,
        tools,
    } = samples;
    // Provider measurement time orders samples; emission time stands in
    // where the provider gave none.
    obs.sort_by_key(|o| o.measured_at.or(o.at));
    let (obs, stale): (Vec<Observation>, Vec<Observation>) = obs.into_iter().partition(
        |o| !matches!((o.resets_at, o.measured_at.or(o.at)), (Some(reset), Some(at)) if reset < at),
    );
    let mut out = vec![];
    for tool in &tools {
        let tool = tool.as_str();
        let mine: Vec<&Observation> = obs.iter().filter(|o| o.tool == tool).collect();
        let stale_samples = stale.iter().filter(|o| o.tool == tool).count();
        let mut limits: Vec<(String, i64, bool)> = mine
            .iter()
            .map(|o| (o.limit.clone(), o.window_minutes, o.from_first_response))
            .collect();
        limits.sort();
        limits.dedup();
        let declared = known
            .iter()
            .filter(|(t, _)| *t == tool)
            .flat_map(|(_, l)| *l);
        for want in declared {
            if !limits.iter().any(|(_, m, _)| *m == want.minutes) {
                limits.push((
                    want.limit.to_string(),
                    want.minutes,
                    want.from_first_response,
                ));
            }
        }
        let boundaries_unknown =
            usage::unknown_scope(reader, &Selection::default().for_origin(tool))?;
        let mut windows = vec![];
        for (limit, minutes, from_first_response) in limits {
            let these: Vec<Observation> = mine
                .iter()
                .filter(|o| o.limit == limit && o.window_minutes == minutes)
                .map(|o| (*o).clone())
                .collect();
            let window = match current_window(&these, now) {
                Some(w) if w.0 == WindowSource::Reported || !from_first_response => Some(w),
                // A window that starts with the first response after the
                // previous one ended.
                _ if from_first_response => {
                    // Each block starts after the one before it ended, so
                    // the phase depends on every response since the chain began.
                    let times = response_times(reader, tool, i64::MIN, now)?;
                    let reported_windows: Vec<(i64, i64)> = these
                        .iter()
                        .filter_map(|o| o.resets_at)
                        .map(|r| (r - minutes * MINUTE, r))
                        .collect();
                    blocks(&times, &reported_windows, minutes * MINUTE)
                        .into_iter()
                        .find(|&(_, s, e)| s <= now && now < e)
                }
                _ if boundaries_unknown => None,
                _ => Some((WindowSource::Inferred, now - minutes * MINUTE, now)),
            };
            if let Some((source, start, end)) = window {
                windows.push(build(
                    reader, tool, &limit, minutes, source, start, end, now, &these,
                )?);
            }
        }
        out.push(ToolQuota {
            tool: tool.to_owned(),
            plan: plans
                .iter()
                .rev()
                .find(|p| p.0 == tool)
                .map(|p| p.1.clone()),
            credits: credits
                .iter()
                .rev()
                .find(|c| c.0 == tool)
                .map(|c| c.1.clone()),
            windows,
            unplaced: mine
                .iter()
                .filter(|o| o.resets_at.is_none() && o.measured_at.is_none())
                .map(|o| (*o).clone())
                .collect(),
            stale_samples,
            recorded_usage: usage::recorded(reader, &Selection::default().for_origin(tool))?,
        });
    }
    Ok(Quota { now, tools: out })
}

fn response_times(reader: &Reader<'_>, tool: &str, since: i64, until: i64) -> Result<Vec<i64>> {
    let mut stmt = reader.conn()?.prepare_cached(&format!(
        "SELECT m.at FROM message m JOIN session s ON s.pk = m.session_pk
         WHERE s.origin = ?1 AND {} AND m.at >= ?2 AND m.at < ?3
         ORDER BY m.at",
        usage::response_rows()
    ))?;
    let rows = stmt.query_map(rusqlite::params![tool, since, until], |r| r.get(0))?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

#[allow(clippy::too_many_arguments)]
fn build(
    reader: &Reader<'_>,
    tool: &str,
    limit: &str,
    minutes: i64,
    source: WindowSource,
    start: i64,
    end: i64,
    now: i64,
    obs: &[Observation],
) -> Result<Window> {
    let inside: Vec<&Observation> = obs
        .iter()
        .filter(|o| match o.measured_at {
            Some(at) => start <= at && at < end,
            None => o.resets_at == Some(end),
        })
        .collect();
    let last = inside.last();
    let used = last.and_then(|o| o.used_percent);
    let burn = last
        .and_then(|o| o.measured_at)
        .and_then(|_| percent_burn(&inside));
    let exhausted_at = inside
        .iter()
        .find(|o| o.used_percent.is_some_and(|p| p >= 100.0))
        .and_then(|o| o.measured_at)
        .or_else(|| {
            let (rate, o) = (burn?, last?);
            let left = 100.0 - o.used_percent?;
            (rate > 0.0)
                .then(|| {
                    o.measured_at
                        .and_then(|at| at.checked_add((left / rate * HOUR as f64) as i64))
                })
                .flatten()
                .filter(|&t| t < end)
        });
    let usage = usage::usage(
        reader,
        &Selection {
            since: Some(start),
            until: Some(now.min(end)),
            ..Selection::default()
        }
        .for_origin(tool),
    )?;
    let first = response_times(reader, tool, start, now.min(end))?
        .first()
        .copied();
    let hours = first.map(|f| (now.min(end) - f) as f64 / HOUR as f64);
    let tokens = total_tokens(&usage);
    let per_hour = |x: f64| hours.filter(|&h| h > 0.0).map(|h| x / h);
    let unknown_time =
        usage::recorded(reader, &Selection::default().for_origin(tool))?.untimed_observations > 0;
    let tokens_per_hour = (!unknown_time && usage.messages.is_some())
        .then(|| per_hour(tokens as f64))
        .flatten();
    // Integer nano-USD over whole milliseconds, rounded once.
    let elapsed_ms = first.map(|f| now.min(end) - f).filter(|&ms| ms > 0);
    let api_cost_per_hour = (!unknown_time && usage.messages.is_some())
        .then(|| {
            let (known, ms) = (usage.api_cost.known?, elapsed_ms?);
            let per_hour = polylogue_model::money::rounded_quotient(
                i128::from(known.nusd()).checked_mul(i128::from(HOUR))?,
                i128::from(ms),
            )?;
            i64::try_from(per_hour)
                .ok()
                .map(polylogue_model::money::Amount)
        })
        .flatten();
    let projected_tokens =
        tokens_per_hour.map(|r| tokens + (r * (end - now).max(0) as f64 / HOUR as f64) as u64);
    Ok(Window {
        tool: tool.to_owned(),
        limit: limit.to_owned(),
        window_minutes: minutes,
        source,
        starts_at: start,
        resets_at: end,
        measured_at: last.and_then(|o| o.measured_at),
        used_percent: used,
        remaining_percent: used.map(|u| (100.0 - u).max(0.0)),
        burn_percent_per_hour: burn,
        lasts_to_reset: burn.is_some() && exhausted_at.is_none(),
        exhausted_at,
        status: last.and_then(|o| o.status.clone()),
        usage: (!unknown_time).then_some(usage),
        tokens_per_hour,
        api_cost_per_hour,
        projected_tokens,
    })
}

/// Percent per hour between the first and last reported use in the window,
/// when they are at least five minutes apart. A sample lower than the one
/// before it starts the burn over from itself.
fn percent_burn(inside: &[&Observation]) -> Option<f64> {
    let mut with: Vec<&&Observation> = inside
        .iter()
        .filter(|o| o.used_percent.is_some() && o.measured_at.is_some())
        .collect();
    if let Some(restart) = (1..with.len())
        .rev()
        .find(|&i| with[i].used_percent < with[i - 1].used_percent)
    {
        with.drain(..restart);
    }
    let (a, b) = (with.first()?, with.last()?);
    let span = b.measured_at? - a.measured_at?;
    (span >= 5 * MINUTE).then(|| {
        (b.used_percent.unwrap_or(0.0) - a.used_percent.unwrap_or(0.0)).max(0.0)
            / (span as f64 / HOUR as f64)
    })
}

fn total_tokens(u: &UsageMeasure) -> u64 {
    let l = &u.tokens;
    l.input.tokens
        + l.cached_input.tokens
        + l.cache_write.tokens
        + l.output.tokens
        + l.reasoning.tokens
}

/// One subscription limit as status shows it: the latest reading in the
/// window that contains now, or why there is none.
#[derive(Debug, Clone, PartialEq, Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct CurrentWindow {
    /// The origin whose subscription it is (`claude-code`, `codex`).
    pub tool: String,
    /// The tool's name for the limit (`five_hour`, `seven_day`, …).
    pub limit: String,
    pub window_minutes: i64,
    #[serde(flatten)]
    pub state: CurrentUse,
}

#[derive(Debug, Clone, PartialEq, Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum CurrentUse {
    Measured {
        used_percent: f64,
        /// When the tool measured it.
        measured_at: Timestamp,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        resets_at: Option<Timestamp>,
        /// The tool's own word for the state (`allowed`, `rejected`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        status: Option<String>,
    },
    NotMeasured {
        reason: NotMeasured,
    },
}

/// Why a limit has no use to show.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Serialize, serde::Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum NotMeasured {
    /// Nothing reported the limit within its window's length.
    NoSample,
    /// The latest reading says the state but not how much is used (Claude
    /// Code records a percent only when it refuses a turn).
    NoPercent,
    /// The window of the latest reading has ended; the next reading
    /// measures the new one.
    WindowReset,
}

impl CurrentWindow {
    /// The same limit at `now`: a measurement whose window has ended by
    /// then is no longer the current one.
    pub fn at(mut self, now: i64) -> Self {
        if let CurrentUse::Measured {
            measured_at,
            resets_at,
            ..
        } = &self.state
        {
            let ends = resets_at.map_or_else(
                || {
                    measured_at
                        .unix_ms()
                        .saturating_add(self.window_minutes.saturating_mul(MINUTE))
                },
                Timestamp::unix_ms,
            );
            if ends <= now {
                self.state = CurrentUse::NotMeasured {
                    reason: NotMeasured::WindowReset,
                };
            }
        }
        self
    }
}

/// The newest quota reports, and the latest embedded samples of recent
/// sessions, keyed by their index generation, session row and content
/// revision.
#[derive(Default)]
pub struct CurrentQuotaSamples {
    index: String,
    sessions: HashMap<i64, SessionQuotaSamples>,
    reports: Option<NewestReports>,
    offered: Option<std::time::Instant>,
}

struct SessionQuotaSamples {
    changed: i64,
    since: i64,
    latest: Arc<[Observation]>,
}

type Key = (String, String, i64);

/// When a sample was measured, unless its window had already ended then.
fn measured(sample: &Observation) -> Option<i64> {
    let at = sample.measured_at.or(sample.at)?;
    sample
        .resets_at
        .is_none_or(|reset| reset >= at)
        .then_some(at)
}

fn key(sample: &Observation) -> Key {
    (
        sample.tool.clone(),
        sample.limit.clone(),
        sample.window_minutes,
    )
}

fn offer(newest: &mut BTreeMap<Key, Observation>, sample: Observation) {
    let Some(at) = measured(&sample) else {
        return;
    };
    let key = key(&sample);
    if newest
        .get(&key)
        .is_none_or(|held| held.measured_at.or(held.at) < Some(at))
    {
        newest.insert(key, sample);
    }
}

/// Counts the changes and removals of stored quota reports
/// (`index/parse/0005-quota_reports.sql`).
const REPORTS_REVISION: &str = "quota_reports_revision";

/// The newest report of every limit among the events since `since`. Reports
/// added later are read by event key, which only grows; a report changed or
/// removed moves the revision, and then all of them are read again.
struct NewestReports {
    /// The index commit it was read at.
    position: i64,
    revision: i64,
    since: i64,
    /// Every event with a key up to this one is taken in.
    through: i64,
    newest: BTreeMap<Key, Report>,
}

/// One report's reading of a limit. The order of `place` (when it was
/// measured, recorded, and its event's ID) decides which one is newest, so
/// it does not depend on the order they were read in.
#[derive(Clone)]
struct Report {
    event: i64,
    place: (i64, i64, String),
    sample: Observation,
}

impl NewestReports {
    /// Whether adding the newer events to this gives what reading all of
    /// them gives. A limit whose newest report has left the span may have an
    /// older measurement recorded inside it.
    fn continues(&self, position: i64, revision: i64, since: i64) -> bool {
        self.position <= position
            && self.revision == revision
            && self.since <= since
            && self.newest.values().all(|held| held.place.1 >= since)
    }

    fn read(
        reader: &Reader<'_>,
        position: i64,
        since: i64,
        held: Option<&Self>,
        rows: Option<&resume::Rows>,
    ) -> crate::Result<Self> {
        let conn = reader.conn()?;
        let (revision, last): (i64, i64) = conn
            .prepare_cached(
                "SELECT coalesce((SELECT CAST(value AS INTEGER) FROM main.meta WHERE key=?1),0),
                        coalesce((SELECT max(pk) FROM event),0)",
            )?
            .query_row([REPORTS_REVISION], |row| Ok((row.get(0)?, row.get(1)?)))?;
        let held = held.filter(|held| held.continues(position, revision, since));
        let rows = rows.filter(|rows| rows.covers(revision, since));
        let through = held.map_or_else(|| rows.map_or(0, |rows| rows.through), |held| held.through);
        let mut newest = held.map_or_else(BTreeMap::new, |held| held.newest.clone());
        if held.is_none() || last > through {
            // The time index also supplies the ID tie-break, but walks every
            // recent event to find the quota reports.
            let (events, after) = if held.is_some() {
                ("event m NOT INDEXED", "m.pk > ?3")
            } else if rows.is_some() {
                (
                    "event m NOT INDEXED",
                    "(m.pk > ?3 OR m.pk IN (SELECT value FROM json_each(?4)))",
                )
            } else {
                ("event m INDEXED BY event_kind", "?3 = 0")
            };
            // The report's place, including the event ID, settles ties.
            // Read ranges in storage order so neighboring reports share
            // one decoded group even when their clocks are interleaved.
            let mut content = crate::content::Reader::default();
            let mut stmt = conn.prepare_cached(&format!(
                "SELECT s.origin, m.at, m.id, p.content_group,
                        p.content_start + p.content_length, p.data_length, m.pk
                 FROM {events}
                 CROSS JOIN event_parse p ON p.pk=m.statement_pk
                 CROSS JOIN session s ON s.pk=m.session_pk
                 WHERE m.kind=?1 AND m.at>=?2 AND {after}
                 ORDER BY p.content_group",
            ))?;
            let kind = polylogue_model::reports::QUOTA_REPORT;
            let mut rows = match rows {
                Some(rows) => stmt.query(rusqlite::params![
                    kind,
                    since,
                    through,
                    serde_json::to_string(&rows.events)?
                ])?,
                None => stmt.query(rusqlite::params![kind, since, through])?,
            };
            while let Some(row) = rows.next()? {
                let tool: String = row.get(0)?;
                let at: i64 = row.get(1)?;
                let id: String = row.get(2)?;
                let report: polylogue_model::QuotaReport = content.json(
                    conn,
                    crate::content::ContentRange {
                        group: row.get(3)?,
                        start: row.get(4)?,
                        length: row.get(5)?,
                    },
                )?;
                for mut sample in observations(&tool, Some(at), &report.sample) {
                    sample.measured_at = report.measured_at.map(Timestamp::unix_ms).or(Some(at));
                    let Some(measured) = measured(&sample) else {
                        continue;
                    };
                    let place = (measured, at, id.clone());
                    let key = key(&sample);
                    if newest.get(&key).is_none_or(|held| held.place < place) {
                        newest.insert(
                            key,
                            Report {
                                event: row.get(6)?,
                                place,
                                sample,
                            },
                        );
                    }
                }
            }
        }
        Ok(Self {
            position,
            revision,
            since,
            through: through.max(last),
            newest,
        })
    }
}

/// The current window of every limit `known` declares and every limit a
/// reading names, from the newest reading of each. Only samples within the
/// longest window's length can be in a current window, so this reads the
/// quota events of that span (by kind and time) and the messages of the
/// sessions active in it, newest first, and skips a session once every
/// limit of its tool has a sample at least as new as its last activity:
/// its cost follows the recent samples, not the archive's size. `cache`
/// keeps the newest reports and the embedded samples of unchanged sessions
/// between calls, so a later call reads what was added since.
pub fn current_cached(
    reader: &Reader<'_>,
    now: i64,
    known: &[(&str, &[QuotaLimit])],
    cache: &mut CurrentQuotaSamples,
) -> Result<Vec<CurrentWindow>> {
    let position = reader.read_position()?;
    let index = position.index_instance;
    let mut sessions_seen = HashMap::new();
    let longest = known
        .iter()
        .flat_map(|(_, limits)| limits.iter().map(|limit| limit.minutes))
        .chain([polylogue_model::WEEK_MINUTES])
        .max()
        .unwrap_or(polylogue_model::WEEK_MINUTES);
    let since = now.saturating_sub(longest.saturating_mul(MINUTE));
    let conn = reader.conn()?;
    let held = cache.reports.as_ref().filter(|_| cache.index == index);
    let restart = if held.is_none() {
        resume::Rows::load(reader, &index, position.index, since)?
    } else {
        None
    };
    let reports = NewestReports::read(reader, position.index, since, held, restart.as_ref())?;
    let mut newest: BTreeMap<Key, Observation> = reports
        .newest
        .iter()
        .map(|(key, held)| (key.clone(), held.sample.clone()))
        .collect();
    // Only transcripts can hold embedded message samples. Visit each
    // origin separately so that once its limits are settled, no older
    // sessions of that origin need to be opened or even enumerated.
    let mut sessions = conn.prepare_cached(
        "SELECT pk, last_active_at, commit_number FROM session INDEXED BY session_origin_activity
         WHERE has_transcript=1 AND origin=?1 AND last_active_at>=?2
         ORDER BY last_active_at DESC, id DESC",
    )?;
    for tool in known.iter().map(|(tool, _)| *tool).collect::<BTreeSet<_>>() {
        let recent = sessions.query_map(rusqlite::params![tool, since], |row| {
            <(i64, i64, i64)>::try_from(row)
        })?;
        // A time range here would revisit every other session's messages
        // for each session whose samples need refreshing.
        let mut samples = conn.prepare_cached(
            "SELECT at, json_extract(attrs_json, '$.production.quota')
             FROM message INDEXED BY message_session
             WHERE session_pk = ?1 AND at >= ?2
               AND json_extract(attrs_json, '$.production.quota') IS NOT NULL",
        )?;
        for session in recent {
            let (session, last_activity, changed) = session?;
            // Each limit of the tool, declared or read, is settled once a
            // reading of it is at least as new as this session's last
            // activity, which bounds every sample the session holds.
            let as_new = |held: &Observation| {
                held.measured_at
                    .or(held.at)
                    .is_some_and(|at| at >= last_activity)
            };
            let mine = || newest.iter().filter(|((t, _, _), _)| *t == tool);
            let mut declared = known
                .iter()
                .filter(|(t, _)| *t == tool)
                .flat_map(|(_, limits)| limits.iter())
                .peekable();
            let any = declared.peek().is_some() || mine().next().is_some();
            let settled =
                any && declared.all(|limit| {
                    mine().any(|((_, _, minutes), held)| *minutes == limit.minutes && as_new(held))
                }) && mine().all(|(_, held)| as_new(held));
            if settled {
                break;
            }
            let held = cache.sessions.get(&session).filter(|held| {
                cache.index == index && held.changed == changed && held.since <= since
            });
            let (latest, read_since) = if let Some(held) = held {
                (Arc::clone(&held.latest), held.since)
            } else if restart
                .as_ref()
                .is_some_and(|rows| rows.empty.get(&session) == Some(&changed))
            {
                (Arc::from([]), since)
            } else {
                let mut latest = BTreeMap::new();
                let rows = samples.query_map(rusqlite::params![session, since], |row| {
                    <(i64, String)>::try_from(row)
                })?;
                for row in rows {
                    let (at, sample) = row?;
                    let sample: QuotaSample = serde_json::from_str(&sample)?;
                    for sample in observations(tool, Some(at), &sample) {
                        offer(&mut latest, sample);
                    }
                }
                (latest.into_values().collect(), since)
            };
            for sample in latest.iter().filter(|sample| sample.at >= Some(since)) {
                offer(&mut newest, sample.clone());
            }
            sessions_seen.insert(
                session,
                SessionQuotaSamples {
                    changed,
                    since: read_since,
                    latest,
                },
            );
        }
    }
    reader.check()?;
    cache.index = index;
    cache.sessions = sessions_seen;
    if cache
        .offered
        .is_none_or(|at| at.elapsed() >= std::time::Duration::from_secs(60))
    {
        resume::Rows::offer(reader, cache, &reports)?;
        cache.offered = Some(std::time::Instant::now());
    }
    cache.reports = Some(reports);
    let mut windows: Vec<CurrentWindow> = Vec::new();
    for (tool, limits) in known {
        for limit in *limits {
            if !newest
                .keys()
                .any(|(t, _, minutes)| t == tool && *minutes == limit.minutes)
            {
                windows.push(CurrentWindow {
                    tool: (*tool).to_owned(),
                    limit: limit.limit.to_string(),
                    window_minutes: limit.minutes,
                    state: CurrentUse::NotMeasured {
                        reason: NotMeasured::NoSample,
                    },
                });
            }
        }
    }
    for ((tool, limit, window_minutes), sample) in newest {
        let measured_at = sample
            .measured_at
            .or(sample.at)
            .and_then(Timestamp::from_unix_ms);
        let state = match (sample.used_percent, measured_at) {
            (Some(used_percent), Some(measured_at)) => CurrentUse::Measured {
                used_percent,
                measured_at,
                resets_at: sample.resets_at.and_then(Timestamp::from_unix_ms),
                status: sample.status,
            },
            _ => CurrentUse::NotMeasured {
                reason: NotMeasured::NoPercent,
            },
        };
        windows.push(CurrentWindow {
            tool,
            limit,
            window_minutes,
            state,
        });
    }
    windows.sort_by(|a, b| {
        (&a.tool, a.window_minutes, &a.limit).cmp(&(&b.tool, b.window_minutes, &b.limit))
    });
    Ok(windows.into_iter().map(|window| window.at(now)).collect())
}

#[cfg(test)]
pub(crate) mod tests;
