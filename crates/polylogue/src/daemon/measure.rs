//! `| measure WHAT`: tokens by kind and cost, subscription quota and the
//! analyses, over the sessions a query selects (every session when it names
//! no conditions). The query program chooses the sessions; this runs the
//! measurement over them. [`MEASURES`] is the one list: the `query` help,
//! the plain-text view and the error for an unknown name all read it.

use super::Failure;
use crate::protocol::measures as reply;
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
    compute: MeasureCompute,
    /// The answer as text for a person.
    pub text: Text,
}

pub enum Text {
    Json,
    Usage,
    Failing,
    Responses,
    Outlook,
    Quota,
}

// The return type of the producer also owns the published wire schema.
// Only the transport erases it, after the measure has been computed.
trait Producer: Sync {
    fn schema(&self) -> schemars::Schema;
    fn run(
        &self,
        reader: &Reader<'_>,
        input: &MeasureInput<'_>,
        rows: Vec<Value>,
    ) -> Result<Value, Failure>;
}
struct Typed<T>(fn(&Reader<'_>, &MeasureInput<'_>, Vec<Value>) -> Result<T, Failure>);
impl<T: Serialize + schemars::JsonSchema> Producer for Typed<T> {
    fn schema(&self) -> schemars::Schema {
        schemars::generate::SchemaSettings::draft2020_12()
            .for_serialize()
            .into_generator()
            .into_root_schema_for::<T>()
    }
    fn run(
        &self,
        reader: &Reader<'_>,
        input: &MeasureInput<'_>,
        rows: Vec<Value>,
    ) -> Result<Value, Failure> {
        Ok(serde_json::to_value((self.0)(reader, input, rows)?)
            .map_err(polylogue_store::StoreError::from)?)
    }
}
enum MeasureCompute {
    Once(&'static dyn Producer),
    Whole(&'static dyn Producer),
    Paged(Paging, &'static dyn Producer),
}
impl Measure {
    pub fn schema(&self) -> schemars::Schema {
        match self.compute {
            MeasureCompute::Once(p) | MeasureCompute::Whole(p) | MeasureCompute::Paged(_, p) => {
                p.schema()
            }
        }
    }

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

pub static MEASURES: &[Measure] = &[
    Measure {
        name: "ranking",
        help: "Rank current comparisons per dimension and connected group, with uncertain neighbours",
        whole_archive: false,
        grain: Grain::Annotations,
        argument: None,
        metrics: &[],
        compute: MeasureCompute::Once(&Typed(ranking)),
        text: Text::Json,
    },
    Measure {
        name: "agreement",
        help: "Agreement of answers with a reference judge, by field and overall",
        whole_archive: false,
        grain: Grain::Annotations,
        argument: Some("judge"),
        metrics: &[],
        compute: MeasureCompute::Once(&Typed(|reader, input, _| {
            Ok(measure::judging::agreement(
                reader,
                input.selection,
                input.metric,
            )?)
        })),
        text: Text::Json,
    },
    Measure {
        name: "facets",
        help: "Paged read-time session counts by family and value, with global counts, IDF and lift; basic, deep or one family",
        whole_archive: false,
        grain: Grain::Sessions,
        argument: Some("family"),
        metrics: &[],
        compute: MeasureCompute::Paged(Paging::Facets, &Typed(facets_page)),
        text: Text::Json,
    },
    Measure {
        name: "outlook",
        help: "Billing estimate from dated plan.<provider> settings: provider:method (linear, trailing-7d-mean); money in nano-USD",
        whole_archive: false,
        grain: Grain::Sessions,
        argument: Some("provider:method"),
        metrics: &[],
        compute: MeasureCompute::Whole(&Typed(|r, x, _| {
            Ok(measure::outlook::outlook(r, x.selection, x.now, x.metric)?)
        })),
        text: Text::Outlook,
    },
    Measure {
        name: "time",
        help: "Recorded session clocks and wall-time per party; clustering gap 5 minutes; query cursor pages sessions",
        whole_archive: false,
        grain: Grain::Sessions,
        argument: None,
        metrics: &["hour", "day"],
        compute: MeasureCompute::Paged(Paging::Sessions, &Typed(time_page)),
        text: Text::Json,
    },
    Measure {
        name: "contrast",
        help: "Recorded session fields side by side, with varying fields and unknown counts; optional comma-separated fields",
        whole_archive: false,
        grain: Grain::Sessions,
        argument: Some("fields"),
        metrics: &[],
        compute: MeasureCompute::Paged(Paging::Sessions, &Typed(contrast_page)),
        text: Text::Json,
    },
    Measure {
        name: "usage",
        help: "Tokens by kind and cost by model, over a sessions query or everything",
        whole_archive: false,
        grain: Grain::Messages,
        argument: None,
        metrics: &[],
        compute: MeasureCompute::Whole(&Typed(|r, x, _| Ok(measure::usage(r, x.selection)?))),
        text: Text::Usage,
    },
    Measure {
        name: "responses",
        help: "The responses usage counts, one row each with time, model, tokens by kind and cost, in time order; an optional model, or unknown for none recorded",
        whole_archive: false,
        grain: Grain::Messages,
        argument: Some("model"),
        metrics: &[],
        compute: MeasureCompute::Paged(Paging::Responses, &Typed(responses_page)),
        text: Text::Responses,
    },
    Measure {
        name: "hooks",
        help: "Declared hook events, last seen, counts during the last seven days and session coverage by harness",
        whole_archive: false,
        grain: Grain::Sessions,
        argument: None,
        metrics: &[],
        compute: MeasureCompute::Once(&Typed(|r, x, _| {
            Ok(measure::hooks::hooks(r, x.selection, x.now)?)
        })),
        text: Text::Json,
    },
    Measure {
        name: "quota",
        help: "The 5-hour and weekly subscription windows: burn and forecast",
        whole_archive: true,
        grain: Grain::Sessions,
        argument: None,
        metrics: &[],
        compute: MeasureCompute::Whole(&Typed(|r, x, _| {
            Ok(quota::quota(r, x.now, &quota_limits())?)
        })),
        text: Text::Quota,
    },
    Measure {
        name: "outcomes",
        help: "Tool outcomes: ok, error, no result and unknown, never one rate",
        whole_archive: false,
        grain: Grain::Messages,
        argument: None,
        metrics: &[],
        compute: MeasureCompute::Whole(&Typed(|r, x, _| Ok(tool_calls::outcomes(r, x.selection)?))),
        text: Text::Json,
    },
    Measure {
        name: "shell-stages",
        help: "Normalized stages extracted from submitted shell text, with occurrence, distinct call and distinct session counts",
        whole_archive: false,
        grain: Grain::Messages,
        argument: None,
        metrics: &[],
        compute: MeasureCompute::Once(&Typed(|r, x, _| {
            Ok(tool_calls::pipeline_commands(r, x.selection)?)
        })),
        text: Text::Json,
    },
    Measure {
        name: "reruns",
        help: "Failed commands and their next decided attempts, with edits, elapsed time and model charges",
        whole_archive: false,
        grain: Grain::Messages,
        argument: Some("terms"),
        metrics: &[],
        compute: MeasureCompute::Once(&Typed(|r, x, _| {
            Ok(tool_calls::reruns(r, x.selection, x.metric)?)
        })),
        text: Text::Json,
    },
    Measure {
        name: "failing",
        help: "Per repository, the commands whose most recent run failed",
        whole_archive: false,
        grain: Grain::Messages,
        argument: None,
        metrics: &[],
        compute: MeasureCompute::Once(&Typed(|r, x, _| {
            Ok(tool_calls::failing_commands(r, x.selection)?)
        })),
        text: Text::Failing,
    },
    Measure {
        name: "unanswered",
        help: "Time to a session ending on an unanswered prompt after 6 quiet hours (Kaplan-Meier)",
        whole_archive: false,
        grain: Grain::Sessions,
        argument: None,
        metrics: &[],
        compute: MeasureCompute::Whole(&Typed(|r, x, _| {
            Ok(survival::unanswered_end(r, x.selection, x.now)?)
        })),
        text: Text::Json,
    },
    Measure {
        name: "survival",
        help: "Time to first failed tool call in minutes or human prompts (turns), with censoring",
        whole_archive: false,
        grain: Grain::Sessions,
        argument: None,
        metrics: &["minutes", "turns"],
        compute: MeasureCompute::Whole(&Typed(|r, x, _| {
            Ok(survival::first_failure(
                r,
                x.selection,
                x.metric == "turns",
            )?)
        })),
        text: Text::Json,
    },
    Measure {
        name: "daily",
        help: "A daily series with its 7-day baseline and level changes",
        whole_archive: false,
        grain: Grain::Messages,
        argument: None,
        metrics: daily::DAILY_METRICS,
        compute: MeasureCompute::Whole(&Typed(|r, x, _| {
            Ok(daily::daily(r, x.selection, x.metric, x.day)?)
        })),
        text: Text::Json,
    },
    Measure {
        name: "transitions",
        help: "Which tool call follows which, and what follows a failure",
        whole_archive: false,
        grain: Grain::Messages,
        argument: None,
        metrics: &[],
        compute: MeasureCompute::Once(&Typed(|r, x, _| {
            Ok(tool_calls::transitions(r, x.selection, 20)?)
        })),
        text: Text::Json,
    },
    Measure {
        name: "rhythm",
        help: "Prompts by weekday and hour",
        whole_archive: false,
        grain: Grain::Messages,
        argument: None,
        metrics: &[],
        compute: MeasureCompute::Once(&Typed(|r, x, _| Ok(daily::rhythm(r, x.selection, x.day)?))),
        text: Text::Json,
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
                data: with_zone(compute.run(reader, &input, Vec::new())?, input.day),
                count: None,
                next: None,
            },
            MeasureCompute::Paged(paging, assemble) => {
                let transfer = paging.project(reader, selection, page, metric)?;
                Output {
                    data: with_zone(assemble.run(reader, &input, transfer.rows)?, input.day),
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
) -> Result<reply::Facets, Failure> {
    let summary = measure::facets::summary(reader)?;
    measure::facets::weights(&mut values, &summary);
    Ok(reply::Facets {
        summary,
        values: rows(values)?,
    })
}

fn rows<T: serde::de::DeserializeOwned>(values: Vec<Value>) -> Result<Vec<T>, Failure> {
    values
        .into_iter()
        .map(|value| {
            serde_json::from_value(value)
                .map_err(polylogue_store::StoreError::from)
                .map_err(Failure::from)
        })
        .collect()
}

fn responses_page(
    _: &Reader<'_>,
    _: &MeasureInput<'_>,
    values: Vec<Value>,
) -> Result<reply::Responses, Failure> {
    Ok(reply::Responses {
        responses: rows(values)?,
    })
}

fn time_page(
    reader: &Reader<'_>,
    input: &MeasureInput<'_>,
    _: Vec<Value>,
) -> Result<reply::Time, Failure> {
    let sessions = measure::time::times(reader, input.selection)?;
    let ids = sessions
        .iter()
        .map(|s| s.session.clone())
        .collect::<Vec<_>>();
    Ok(reply::Time {
        window: if input.metric.is_empty() {
            None
        } else {
            Some(measure::time::window(
                reader,
                &sessions,
                input.selection,
                input.day,
                input.metric == "hour",
            )?)
        },
        commands: measure::time::command_times(reader, &ids, None)?,
        sessions,
        pending: measure::time::pending(reader, input.selection)?,
        together: measure::time::together(reader, input.selection)?,
    })
}

fn contrast_page(
    reader: &Reader<'_>,
    input: &MeasureInput<'_>,
    _: Vec<Value>,
) -> Result<measure::comparison::Comparison, Failure> {
    Ok(measure::comparison::compare(
        reader,
        input.selection,
        input.metric,
    )?)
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
    if matches!(m.name, "survival" | "time") && !metric.is_empty() && !m.metrics.contains(&metric) {
        return Err(Failure::refusal(polylogue_model::Reason::UnknownChoice {
            field: m.name.into(),
            value: metric.into(),
            known: m.metrics.iter().collect(),
        }));
    }
    Ok((m, metric))
}

fn quota_sources() -> impl Iterator<Item = (&'static str, polylogue_sources::QuotaSource)> {
    polylogue_sources::ORIGINS
        .iter()
        .filter_map(|origin| Some((origin.name, origin.quota?)))
}

/// List subscribed tools even when their first report has yet to arrive.
fn quota_limits() -> Vec<(&'static str, &'static [polylogue_model::QuotaLimit])> {
    quota_sources()
        .map(|(name, source)| {
            let limits = match source {
                polylogue_sources::QuotaSource::Reports => &[][..],
                polylogue_sources::QuotaSource::Messages(limits) => limits,
            };
            (name, limits)
        })
        .collect()
}

/// Status reads all report events independently of these message lookups.
pub(crate) fn embedded_quota_limits() -> Vec<(&'static str, &'static [polylogue_model::QuotaLimit])>
{
    quota_sources()
        .filter_map(|(name, source)| match source {
            polylogue_sources::QuotaSource::Reports => None,
            polylogue_sources::QuotaSource::Messages(limits) => Some((name, limits)),
        })
        .collect()
}

#[cfg(test)]
mod tests;

fn ranking(
    reader: &Reader<'_>,
    input: &MeasureInput<'_>,
    _: Vec<Value>,
) -> Result<reply::Ranking, Failure> {
    let mut dimensions = measure::judging::ranking(reader, input.selection)?;
    for dimension in &mut dimensions {
        for group in &mut dimension.groups {
            for pair in &mut group.uncertain {
                let mut lines = Vec::new();
                for choice in ["@1", "@2", "tie"] {
                    let request = command_surface::RunnableRequest::new(
                        "rows",
                        json!({"references":pair.references,"steps":[{"verb":"judge","verdict":choice,"on":dimension.dimension}]}),
                        polylogue_reading::operation::new_run_id().to_string(),
                    );
                    lines.push(
                        polylogue_render::commands::cli_command(
                            crate::commands::declarations(),
                            &request,
                        )
                        .map_err(polylogue_store::StoreError::internal)?,
                    );
                }
                pair.judge = lines;
            }
        }
    }
    Ok(reply::Ranking { dimensions })
}
