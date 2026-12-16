//! `save [NAME]`: name the question and keep this line's rows; `--watch`
//! also watches the question.
use super::{RowRule, Selection, StepDone, Verb};
use crate::commands::ToolAccess;
use crate::daemon::Failure;
use crate::daemon::handler::Call;
use crate::daemon::service::handlers;
use crate::protocol::line::StepAnswer;
use crate::protocol::steps::SaveStep;

pub(crate) struct Save;
impl Verb for Save {
    type Step = SaveStep;
    const NAME: &'static str = "save";
    const ROWS: RowRule = RowRule::Any;
    const ACCESS: ToolAccess = ToolAccess::Write;
    const EXAMPLES: &'static [&'static str] = &[
        "polylogue 'tool_calls where outcome:error since:7d' save failing-calls",
        "polylogue 'sessions where outlier:true' save outliers --watch --hold 20m --notify",
        "polylogue 'sessions where repo:morrow since:7d' save page:morrow-week --section Sessions --as card",
        "polylogue 'sessions where repo:morrow since:7d' save page:morrow-week --live --as table",
    ];
    fn run(step: SaveStep, selection: &Selection, call: &Call<'_>) -> Result<StepDone, Failure> {
        if on_page(&step)? {
            return super::page::save(&step, selection, call);
        }
        let accepted = call
            .accepted_line
            .ok_or_else(|| Failure::internal("Save has no accepted line"))?;
        let registration = selection
            .retained
            .as_ref()
            .filter(|s| s.run.is_some())
            .map(|s| {
                let binding = &s.binding.replay.context;
                Ok::<_, Failure>(
                    call.reader()?
                        .registration(binding.query, binding.clock.now.into())?,
                )
            })
            .transpose()?;
        let receipt = accepted.receipt(&call.reader()?, call)?;
        if let Some(receipt) = receipt {
            if !receipt.bound {
                // An old Save record does not establish the accepted saved rows
                // and values. Its frozen result remains readable through its own ID.
                return Err(super::annotate::unproved_receipt(call));
            }
            return reply(
                command_surface::Answer::ok(receipt.committed),
                call,
                registration,
            );
        }
        check(&step, selection)?;
        let rows = selection
            .query_text()
            .ok_or_else(|| Failure::bad_request("save needs rows"))?;
        let mut query = selection.query.clone().unwrap_or_else(|| rows.clone());
        if let (Some(name), Some(retained), super::LineSubject::Query(selected)) =
            (&step.name, selection.retained.as_deref(), &selection.given)
            && (selected == name || selected.strip_prefix("query:") == Some(name.as_str()))
            && let Some(definition) = retained
                .binding
                .replay
                .definitions
                .iter()
                .find(|definition| definition.name == *name)
        {
            let reader = call.reader()?;
            let reference = polylogue_model::RevisionReference {
                root: definition.root.clone(),
                revision: Some(definition.revision.clone()),
            };
            let saved = reader
                .annotation(&reference)?
                .ok_or_else(|| Failure::not_found(format!("query:{name} accepted revision")))?;
            let value: polylogue_model::annotation::values::SavedQuery = serde_json::from_value(
                saved
                    .fact
                    .value
                    .ok_or_else(|| Failure::internal("saved query has no value"))?,
            )
            .map_err(|error| Failure::internal(error.to_string()))?;
            query = value.text;
        }
        reply(
            handlers::save_selection(step, query, selection, call)?,
            call,
            registration,
        )
    }

    fn would(step: &SaveStep, selection: &Selection, _: &Call<'_>) -> Result<String, Failure> {
        if on_page(step)? {
            return Ok(format!(
                "would place {} on {}",
                if step.live {
                    "the question as a query slot".into()
                } else {
                    selection.described()
                },
                step.name.as_deref().unwrap_or_default()
            ));
        }
        check(step, selection)?;
        Ok(match &step.name {
            Some(name) if step.watch => {
                format!(
                    "would save and watch {name} and keep {}",
                    selection.described()
                )
            }
            Some(name) => format!("would save {name} and keep {}", selection.described()),
            None => format!("would keep {}", selection.described()),
        })
    }
}

fn reply(
    answer: command_surface::Answer<
        polylogue_store::archive::writer::Committed<polylogue_store::user_writes::WriteResult>,
    >,
    call: &Call<'_>,
    registration: Option<polylogue_model::saved_queries::Registration>,
) -> Result<StepDone, Failure> {
    super::committed_step(answer, call, |result| {
        let mut report = result
            .save
            .expect("Save transaction returns its resolved outcomes");
        report.saved_rows.registration = registration.map(Box::new);
        report.repeat |= result.outcome.repeat;
        StepAnswer::Saved(report)
    })
}

/// Whether the step places rows on a page (`save page:NAME`). The options
/// that place belong to it alone.
fn on_page(step: &SaveStep) -> Result<bool, Failure> {
    let page = step.places();
    if !page && let Some(option) = super::page::save_options(step) {
        return Err(Failure::bad_request(format!(
            "save --{option} places rows on a page: save page:NAME --{option}"
        )));
    }
    Ok(page)
}

fn check(step: &SaveStep, selection: &Selection) -> Result<(), Failure> {
    if let Some(name) = &step.name {
        let catalog = polylogue_query::catalog::catalog(&[]);
        let captured = if crate::commands::is_cli_command(name) {
            Some("command")
        } else if crate::daemon::verbs::declarations()
            .verbs()
            .iter()
            .any(|verb| verb.verb() == name)
        {
            Some("verb")
        } else if catalog.units.iter().any(|unit| unit.name == *name) {
            Some("unit")
        } else if polylogue_query::catalog::REFERENCE_WORDS.contains(&name.as_str()) {
            Some("reserved word")
        } else if ["query", "result"].contains(&name.as_str())
            || catalog.references.iter().any(|reference| {
                matches!(reference,
                query_language::catalog::ReferenceForm::Prefix { prefix, .. }
                    if prefix.strip_suffix(':') == Some(name.as_str()))
            })
        {
            Some("reference prefix")
        } else if polylogue_query::defaults::id_shaped(name) {
            Some("native ID prefix")
        } else {
            None
        };
        if let Some(kind) = captured {
            return Err(Failure::bad_value(format!(
                "{name:?} names a {kind}; choose another saved query name"
            )));
        }
    }

    if let Some(name) = &step.name
        && !polylogue_model::annotation::policy::valid_saved_name(name)
    {
        return Err(Failure::bad_value(format!(
            "{name:?} is not a saved query name: use lowercase letters, digits and hyphens, starting with a letter"
        )));
    }
    if !step.watch {
        for (given, option) in [(step.hold.is_some(), "hold"), (step.notify, "notify")] {
            if given {
                return Err(Failure::bad_request(format!(
                    "save --{option} needs --watch"
                )));
            }
        }
    }
    if step.watch
        && let Some(hold) = &step.hold
        && crate::notices::duration(hold).is_none()
    {
        return Err(Failure::invalid(format!(
            "--hold {hold:?} is not a duration such as 20m"
        )));
    }
    if step.watch && step.name.is_none() {
        let query = selection
            .query
            .clone()
            .or_else(|| selection.query_text())
            .unwrap_or_else(|| "QUERY".into());
        let line =
            crate::cli::line::shell_line(&[query, "save".into(), "NAME".into(), "--watch".into()]);
        return Err(Failure::bad_request(format!(
            "a watch needs a name: {line}"
        )));
    }
    if step.denominator.is_some() && step.name.is_none() {
        return Err(Failure::bad_request("a figure needs a saved query name"));
    }
    Ok(())
}
