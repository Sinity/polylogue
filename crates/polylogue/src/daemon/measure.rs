//! `| measure WHAT`: tokens by kind and cost, subscription quota and the
//! analyses, over the sessions a query selects (every session when it names
//! no conditions). The query program chooses the sessions; this runs the
//! measurement over them. [`MEASURES`] is the one list: the `query` help,
//! the plain-text view and the error for an unknown name all read it.

use super::Failure;
use polylogue_render::measures as text;
use polylogue_store::Reader;
use polylogue_store::measure::{self, Selection, daily, quota, survival, tool_calls};
use polylogue_store::measure::{Access, Grain, Page};
use polylogue_store::query::Program;
use query_language::time::DaySetting;
use serde::Serialize;
use serde_json::Value;
use serde_json::json;

pub use polylogue_store::measure::Paging;

pub struct Measure {
    /// The name after `| measure` and `polylogue measure`.
    pub name: &'static str,
    pub help: &'static str,
    /// Covers every session: refused after conditions.
    pub whole_archive: bool,
    /// Counts messages: a selection bounded by `since:`/`until:` counts only
    /// the messages inside the bounds, and a session's figures include the
    /// whole logical session.
    pub grain: Grain,
    /// Optional colon-separated arguments, also exposed as --option.
    pub argument: Option<&'static str>,
    /// Closed series choices, for measures such as daily:tokens.
    pub metrics: &'static [&'static str],
    pub compute: MeasureCompute,
    /// The answer as text for a person.
    pub text: fn(&Value, &jiff::tz::TimeZone) -> String,
}

/// How a measure's data is computed.
pub enum MeasureCompute {
    /// In one call over the selected sessions.
    Once(fn(&Reader<'_>, &MeasureInput<'_>) -> polylogue_store::Result<Value>),
    /// Several statements over one membership.
    Whole(fn(&Reader<'_>, &MeasureInput<'_>) -> polylogue_store::Result<Value>),
    /// One page of the query's rows at a time, continued by its cursor.
    Paged(
        Paging,
        fn(&Reader<'_>, &MeasureInput<'_>, Vec<Value>) -> Result<Value, Failure>,
    ),
}

impl Measure {
    /// How the query cursor pages it; none when it answers in one call.
    pub fn paging(&self) -> Option<Paging> {
        match self.compute {
            MeasureCompute::Whole(_) | MeasureCompute::Once(_) => None,
            MeasureCompute::Paged(paging, _) => Some(paging),
        }
    }
}

pub struct Output {
    pub data: Value,
    pub count: Option<u64>,
    pub next: Option<Vec<Value>>,
}

/// What a measurement runs over.
pub struct MeasureInput<'a> {
    pub selection: &'a Selection<'a>,
    pub now: i64,
    pub day: &'a DaySetting,
    /// The measure's series or named options.
    pub metric: &'a str,
}

fn json<T: Serialize>(r: polylogue_store::Result<T>) -> polylogue_store::Result<Value> {
    Ok(serde_json::to_value(r?)?)
}

pub static MEASURES: &[Measure] = &[
    Measure {
        name: "ranking",
        help: "Rank current comparisons per dimension and connected group, with uncertain neighbours",
        whole_archive: false,
        grain: Grain::Annotations,
        argument: None,
        metrics: &[],
        compute: MeasureCompute::Once(ranking),
        text: |data, _| text::json(data),
    },
    Measure {
        name: "agreement",
        help: "Agreement of current rubric values with a reference judge, by field and overall",
        whole_archive: false,
        grain: Grain::Annotations,
        argument: Some("judge"),
        metrics: &[],
        compute: MeasureCompute::Once(|reader, input| {
            json(measure::judging::agreement(
                reader,
                input.selection,
                input.metric,
            ))
        }),
        text: |data, _| text::json(data),
    },
    Measure {
        name: "facets",
        help: "Paged read-time session counts by family and value, with global counts, IDF and lift; basic, deep or one family",
        whole_archive: false,
        grain: Grain::Sessions,
        argument: Some("family"),
        metrics: &[],
        compute: MeasureCompute::Paged(Paging::Facets, facets_page),
        text: |data, _| text::json(data),
    },
    Measure {
        name: "outlook",
        help: "Billing estimate from dated plan.<provider> settings: provider:method (linear, trailing-7d-mean); money in nano-USD",
        whole_archive: false,
        grain: Grain::Sessions,
        argument: Some("provider:method"),
        metrics: &[],
        compute: MeasureCompute::Whole(|r, x| {
            json(measure::outlook::outlook(r, x.selection, x.now, x.metric))
        }),
        text: |data, _| text::outlook(data),
    },
    Measure {
        name: "time",
        help: "Recorded session clocks and wall-time per party; clustering gap 5 minutes; query cursor pages sessions",
        whole_archive: false,
        grain: Grain::Sessions,
        argument: None,
        metrics: &[],
        compute: MeasureCompute::Paged(Paging::Sessions, time_page),
        text: |data, _| text::json(data),
    },
    Measure {
        name: "compare",
        help: "Recorded session fields side by side, with varying fields and unknown counts; optional comma-separated fields",
        whole_archive: false,
        grain: Grain::Sessions,
        argument: Some("fields"),
        metrics: &[],
        compute: MeasureCompute::Paged(Paging::Sessions, compare_page),
        text: |data, _| text::json(data),
    },
    Measure {
        name: "usage",
        help: "Tokens by kind and cost by model, over a sessions query or everything",
        whole_archive: false,
        grain: Grain::Messages,
        argument: None,
        metrics: &[],
        compute: MeasureCompute::Whole(|r, x| json(measure::usage(r, x.selection))),
        text: |data, _| text::usage(data),
    },
    Measure {
        name: "responses",
        help: "The responses usage counts, one row each with time, model, tokens by kind and cost, in time order; an optional model, or unknown for none recorded",
        whole_archive: false,
        grain: Grain::Messages,
        argument: Some("model"),
        metrics: &[],
        compute: MeasureCompute::Paged(Paging::Responses, responses_page),
        text: |data, zone| text::responses(data, zone),
    },
    Measure {
        name: "sessions",
        help: "Each session's tokens and cost, own (its own responses) and with_parents (what it shows, inherited responses included)",
        whole_archive: false,
        grain: Grain::Sessions,
        argument: None,
        metrics: &[],
        compute: MeasureCompute::Once(|r, x| json(measure::sessions(r, x.selection))),
        text: |data, _| text::json(data),
    },
    Measure {
        name: "quota",
        help: "The 5-hour and weekly subscription windows: burn and forecast",
        whole_archive: true,
        grain: Grain::Sessions,
        argument: None,
        metrics: &[],
        compute: MeasureCompute::Whole(|r, x| json(quota::quota(r, x.now, &quota_limits()))),
        text: |data, _| text::quota(data),
    },
    Measure {
        name: "outcomes",
        help: "Tool outcomes: ok, error, no result and unknown, never one rate",
        whole_archive: false,
        grain: Grain::Messages,
        argument: None,
        metrics: &[],
        compute: MeasureCompute::Once(|r, x| json(tool_calls::outcomes(r, x.selection))),
        text: |data, _| text::json(data),
    },
    Measure {
        name: "shell-stages",
        help: "Normalized stages extracted from submitted shell text, with occurrence, distinct call and distinct session counts",
        whole_archive: false,
        grain: Grain::Messages,
        argument: None,
        metrics: &[],
        compute: MeasureCompute::Once(|r, x| json(tool_calls::pipeline_commands(r, x.selection))),
        text: |data, _| text::json(data),
    },
    Measure {
        name: "reruns",
        help: "Failed commands and their next decided attempts, with edits, elapsed time and model charges",
        whole_archive: false,
        grain: Grain::Messages,
        argument: Some("terms"),
        metrics: &[],
        compute: MeasureCompute::Once(|r, x| json(tool_calls::reruns(r, x.selection, x.metric))),
        text: |data, _| text::json(data),
    },
    Measure {
        name: "failing",
        help: "Per repository, the commands whose most recent run failed",
        whole_archive: false,
        grain: Grain::Messages,
        argument: None,
        metrics: &[],
        compute: MeasureCompute::Once(|r, x| json(tool_calls::failing_commands(r, x.selection))),
        text: text::failing,
    },
    Measure {
        name: "unanswered",
        help: "Time to a session ending on an unanswered prompt after 6 quiet hours (Kaplan-Meier)",
        whole_archive: false,
        grain: Grain::Sessions,
        argument: None,
        metrics: &[],
        compute: MeasureCompute::Whole(|r, x| {
            json(survival::unanswered_end(r, x.selection, x.now))
        }),
        text: |data, _| text::json(data),
    },
    Measure {
        name: "survival",
        help: "Time to a session's first failed tool call, in minutes (Kaplan-Meier)",
        whole_archive: false,
        grain: Grain::Sessions,
        argument: None,
        metrics: &[],
        compute: MeasureCompute::Whole(|r, x| json(survival::first_failure(r, x.selection, false))),
        text: |data, _| text::json(data),
    },
    Measure {
        name: "survival-turns",
        help: "Time to a session's first failed tool call, in human prompts (Kaplan-Meier)",
        whole_archive: false,
        grain: Grain::Sessions,
        argument: None,
        metrics: &[],
        compute: MeasureCompute::Whole(|r, x| json(survival::first_failure(r, x.selection, true))),
        text: |data, _| text::json(data),
    },
    Measure {
        name: "daily",
        help: "A daily series with its 7-day baseline and level changes",
        whole_archive: false,
        grain: Grain::Messages,
        argument: None,
        metrics: daily::DAILY_METRICS,
        compute: MeasureCompute::Whole(|r, x| json(daily::daily(r, x.selection, x.metric, x.day))),
        text: |data, _| text::json(data),
    },
    Measure {
        name: "process",
        help: "Which tool call follows which, and what follows a failure",
        whole_archive: false,
        grain: Grain::Messages,
        argument: None,
        metrics: &[],
        compute: MeasureCompute::Once(|r, x| json(tool_calls::process(r, x.selection, 20))),
        text: |data, _| text::json(data),
    },
    Measure {
        name: "rhythm",
        help: "Prompts by weekday and hour",
        whole_archive: false,
        grain: Grain::Messages,
        argument: None,
        metrics: &[],
        compute: MeasureCompute::Once(|r, x| json(daily::rhythm(r, x.selection, x.day))),
        text: |data, _| text::json(data),
    },
];

/// The measure `what` names (`daily:tokens` names `daily`), and its series.
pub fn find(what: &str) -> Option<(&'static Measure, &str)> {
    let (name, metric) = what.split_once(':').unwrap_or((what, ""));
    MEASURES
        .iter()
        .find(|m| m.name == name)
        .map(|m| (m, metric))
}

/// Execute the terminal measure under the accepted selection's ranking,
/// clock and scope. Captures consume the whole projection in one read.
pub fn run(reader: &Reader<'_>, program: &Program, page: Page<'_>) -> Result<Output, Failure> {
    let measure = program.measure.as_ref().expect("terminal measure");
    let (m, metric) = find_checked(&measure.what)?;
    let expected = if m.grain == Grain::Annotations {
        polylogue_query::ast::Unit::Annotations
    } else {
        polylogue_query::ast::Unit::Sessions
    };
    if program.unit != expected {
        return Err(Failure::bad_request(format!(
            "{} measures {}",
            m.name,
            expected.name()
        )));
    }
    if m.whole_archive && !measure.everything {
        return Err(Failure::bad_request(format!(
            "{0} covers every session; measure it without conditions (`sessions | measure {0}`)",
            m.name
        )));
    }
    if page.size == Some(0) {
        return Err(Failure::bad_request("page size must be positive"));
    }
    polylogue_store::read::limit::ReadLimit::set_stage("measure");
    let access = match m.compute {
        MeasureCompute::Once(_) => Access::Once,
        MeasureCompute::Whole(_) => Access::Repeated,
        MeasureCompute::Paged(paging, _) => Access::Page(paging),
    };
    reader.with_measure(program, m.grain, access, page, |selection| {
        let input = MeasureInput {
            selection,
            now: program.clock.now.as_millisecond(),
            day: &program.clock.day,
            metric,
        };
        Ok(match m.compute {
            MeasureCompute::Whole(compute) | MeasureCompute::Once(compute) => Output {
                data: with_zone(compute(reader, &input)?, input.day),
                count: None,
                next: None,
            },
            MeasureCompute::Paged(paging, assemble) => {
                let transfer = paging.project(reader, selection, page, metric)?;
                Output {
                    data: assemble(reader, &input, transfer.rows)?,
                    count: Some(transfer.count),
                    next: transfer.next,
                }
            }
        })
    })
}

/// An object answer names the zone its days were counted in.
fn with_zone(mut answer: Value, day: &DaySetting) -> Value {
    if let Some(object) = answer.as_object_mut() {
        object
            .entry("zone")
            .or_insert_with(|| Value::from(day.zone_name()));
    }
    answer
}

fn facets_page(
    reader: &Reader<'_>,
    _: &MeasureInput<'_>,
    mut values: Vec<Value>,
) -> Result<Value, Failure> {
    let summary = measure::facets::summary(reader)?;
    measure::facets::weights(&mut values, &summary);
    Ok(json!({"summary": summary, "values": values}))
}

/// One row per response; amounts travel as nano-USD and exact dollars.
fn responses_page(
    _: &Reader<'_>,
    _: &MeasureInput<'_>,
    rows: Vec<Value>,
) -> Result<Value, Failure> {
    let responses: Vec<Value> = rows
        .into_iter()
        .map(|mut row| {
            if let Some(row) = row.as_object_mut() {
                row.remove("time_order");
                for (stored, shown) in [
                    ("cost_nusd", "cost"),
                    ("provider_cost_nusd", "provider_cost"),
                ] {
                    let amount = row
                        .remove(stored)
                        .and_then(|v| v.as_i64())
                        .map(polylogue_model::money::Amount);
                    row.insert(shown.into(), json!(amount));
                }
            }
            row
        })
        .collect();
    Ok(json!({ "responses": responses }))
}

fn time_page(
    reader: &Reader<'_>,
    input: &MeasureInput<'_>,
    _: Vec<Value>,
) -> Result<Value, Failure> {
    let sessions = measure::time::times(reader, input.selection)?;
    let ids: Vec<String> = sessions.iter().map(|s| s.session.clone()).collect();
    Ok(json!({
        "commands": measure::time::command_times(reader, &ids)?,
        "sessions": sessions,
        "pending": measure::time::pending(reader, input.selection)?,
        "together": measure::time::together(reader, input.selection)?,
    }))
}

fn compare_page(
    reader: &Reader<'_>,
    input: &MeasureInput<'_>,
    _: Vec<Value>,
) -> Result<Value, Failure> {
    Ok(with_zone(
        json(measure::comparison::compare(
            reader,
            input.selection,
            input.metric,
        ))?,
        input.day,
    ))
}

pub fn find_checked(what: &str) -> Result<(&'static Measure, &str), Failure> {
    let Some((m, metric)) = find(what) else {
        let mut known = MEASURES
            .iter()
            .map(|measure| measure.name)
            .collect::<Vec<_>>();
        known.sort_unstable();
        return Err(Failure::refusal(polylogue_model::Reason::UnknownMeasure {
            value: what.to_owned(),
            known: known.into_iter().collect(),
        }));
    };
    if m.argument.is_none() && m.metrics.is_empty() && !metric.is_empty() {
        return Err(Failure::bad_request(format!(
            "{} takes no arguments",
            m.name
        )));
    }
    Ok((m, metric))
}

/// The origins that run under a subscription quota, with the limits each
/// always has.
pub(crate) fn quota_limits() -> Vec<(&'static str, &'static [polylogue_model::QuotaLimit])> {
    polylogue_sources::ORIGINS
        .iter()
        .filter_map(|origin| Some((origin.name, origin.quota?)))
        .collect()
}

#[cfg(test)]
mod tests;

fn ranking(reader: &Reader<'_>, input: &MeasureInput<'_>) -> polylogue_store::Result<Value> {
    let dimensions = measure::judging::ranking(reader, input.selection)?;
    let mut result = serde_json::to_value(&dimensions)?;
    for (i, dimension) in dimensions.iter().enumerate() {
        for (j, group) in dimension.groups.iter().enumerate() {
            for (k, pair) in group.uncertain.iter().enumerate() {
                let mut lines = Vec::new();
                for choice in ["@1", "@2", "tie"] {
                    let request = command_surface::RunnableRequest::new(
                        "rows",
                        json!({"references":pair.references,"steps":[{"verb":"judge","verdict":choice,"on":dimension.dimension}]}),
                        polylogue_reading::operation::new_run_id().to_string(),
                    );
                    lines.push(
                        crate::commands::declarations()
                            .cli_command(&request)
                            .map_err(polylogue_store::StoreError::internal)?,
                    );
                }
                result[i]["groups"][j]["uncertain"][k]["judge"] = json!(lines);
            }
        }
    }
    Ok(json!({"dimensions":result}))
}
