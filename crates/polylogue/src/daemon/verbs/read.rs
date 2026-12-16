//! `read`: the rows' content, a page at a time, or one checked range of an
//! attachment's bytes. Its next pages are `rows` calls carrying the same
//! step with the next cursor, so a reading continues in the grammar it
//! started in.
use super::{LineSubject, RowRule, Selection, StepDone, Verb};
use crate::commands::ToolAccess;
use crate::daemon::Failure;
use crate::daemon::handler::Call;
use crate::daemon::service::Daemon;
use crate::protocol::line::{Rows, Step, StepAnswer};
use crate::protocol::steps::ReadStep;
use command_surface::{Answer, Deadline, RunnableRequest};
use polylogue_model::read::{Format, HeaderKind, ReadBudget, ReadFooter, ReadPage, ReadyCall};
use polylogue_model::{Reason, Reference};
use polylogue_reading::{Error, ReadRequest, operation::Context};
use std::sync::Arc;

pub(crate) mod views;

pub(crate) struct Read;
impl Verb for Read {
    type Step = ReadStep;
    const NAME: &'static str = "read";
    const EXAMPLES: &'static [&'static str] = &[
        "polylogue latest read --view dialogue",
        "polylogue 'tool_calls where outcome:error since:1d' read --around 2",
    ];
    const ROWS: RowRule = RowRule::Any;
    const ACCESS: ToolAccess = ToolAccess::Read;
    fn run(
        mut step: ReadStep,
        selection: &Selection,
        call: &Call<'_>,
    ) -> Result<StepDone, Failure> {
        // A step without its own budget reads within the call's.
        if step.budget.is_default() {
            step.budget = match call.budget {
                command_surface::TokenBudget::Tokens(tokens) => ReadBudget::Tokens(tokens.into()),
                command_surface::TokenBudget::Unlimited => ReadBudget::Unlimited,
                command_surface::TokenBudget::Default => ReadBudget::Default,
            };
        }
        if step.options.view == polylogue_model::read::View::Compare {
            return super::compare::read(step, selection, call);
        }
        if step.follow {
            return Err(Reason::FollowStreams {}.into());
        }
        if step.options.view == polylogue_model::read::View::Contents
            && super::page::selected(selection)?.is_none()
        {
            return Err(Failure::bad_request(
                "read --view contents needs one page:NAME",
            ));
        }
        if let LineSubject::Reference(Reference::Attachment {
            message,
            block,
            attachment,
        }) = &selection.given
        {
            return bytes(step, message, *block, *attachment, call);
        }
        if let Some(page) = super::page::selected(selection)? {
            return super::page::read(step, page, call);
        }
        let fixed_run = step.fixed_run.clone();
        let request = request(step, selection)?;
        Ok(page(request, fixed_run, call)?
            .map(|page| StepAnswer::Read(Box::new(page)))
            .into())
    }
    fn would(step: &ReadStep, selection: &Selection, _: &Call<'_>) -> Result<String, Failure> {
        check(step)?;
        Ok(format!(
            "would read {} in the {} view",
            selection.described(),
            step.options.view
        ))
    }
}

/// An attachment reads as one checked range of its bytes; `next` is the
/// cursor of the following range.
fn bytes(
    step: ReadStep,
    message: &polylogue_model::MessageId,
    block: u64,
    attachment: u64,
    call: &Call<'_>,
) -> Result<StepDone, Failure> {
    let ReadStep {
        format,
        input,
        budget,
        cursor,
        ..
    } = step.clone();
    let rest = ReadStep {
        format: None,
        input: None,
        budget: ReadBudget::Default,
        cursor: None,
        delivery: Default::default(),
        ..step
    };
    if rest != ReadStep::default() {
        return Err(Reason::AttachmentReadOptions {}.into());
    }
    if format.as_deref().is_some_and(|format| format != "bytes") {
        return Err(Reason::AttachmentReadFormat {}.into());
    }
    let index = |value: u64, field: &str| match usize::try_from(value) {
        Ok(index) => Ok(index),
        Err(_) => Err(Failure::refusal(Reason::TooLarge {
            field: field.into(),
        })),
    };
    let length = match budget {
        ReadBudget::Tokens(tokens) => {
            index(tokens.saturating_mul(BYTES_PER_TOKEN).max(1), "budget")?
        }
        ReadBudget::Unlimited | ReadBudget::Default => crate::daemon::attachment::PAGE_BYTES,
    };
    Ok(crate::daemon::attachment::read(
        crate::daemon::attachment::Range {
            message: message.clone(),
            block: index(block, "block")?,
            attachment: index(attachment, "attachment")?,
            input,
            length,
            cursor,
        },
        call.daemon,
    )
    .map(|page| StepAnswer::Attachment(Box::new(page)))
    .into())
}

/// Base64 carries three bytes in four characters, about one token.
const BYTES_PER_TOKEN: u64 = 3;

/// The text a read selects.
pub(crate) fn target(selection: &Selection) -> Result<String, Failure> {
    if let Some([reference]) = selection.resolved.as_deref() {
        return Ok(reference.selection_text());
    }
    // The fixed empty population supplies membership; its question still
    // supplies the reading's unit and recorded query identity.
    if selection.resolved.as_ref().is_some_and(Vec::is_empty)
        && let Some(query) = &selection.query
    {
        return Ok(query.clone());
    }
    selection
        .query_text()
        .ok_or_else(|| Reason::ReadNeedsRows {}.into())
}

/// The step's document encoding, once its options are checked.
pub(super) fn check(step: &ReadStep) -> Result<Option<Format>, Failure> {
    let ReadStep {
        options,
        follow: _,
        format,
        budget: _,
        cursor: _,
        fixed_run: _,
        delivery: _,
        input,
    } = step;
    if input.is_some() {
        return Err(Reason::InputNeedsAttachment {}.into());
    }
    options
        .validate()
        .map_err(|error| Failure::from(Error::Layout(error)))?;
    format
        .as_deref()
        .map(|name| {
            Format::parse(name).ok_or_else(|| match name {
                "citation" => crate::protocol::not_built(
                    "read --format citation",
                    "page-text.md#citation-lines",
                )
                .into(),
                "bytes" => Failure::bad_value(
                    "--format bytes reads an attachment's bytes: select attachment:MESSAGE#N",
                ),
                _ => Failure::refusal(Reason::UnknownReadFormat {
                    format: name.into(),
                }),
            })
        })
        .transpose()
}

/// The reading a step asks for over the line's rows.
pub(crate) fn request(step: ReadStep, selection: &Selection) -> Result<ReadRequest, Failure> {
    if step.fixed_run.is_some() {
        return request_for(step, String::new());
    }
    let target = match selection.resolved.as_deref() {
        Some(references) if references.len() > 1 => {
            format!("{} selected references", references.len())
        }
        _ => target(selection)?,
    };
    let mut request = request_for(step, target)?;
    request.references = selection.resolved.clone();
    if request.references.as_ref().is_some_and(Vec::is_empty) {
        request.accepted_question = selection
            .retained
            .as_ref()
            .map(|retained| retained.binding.replay.clone());
    }
    Ok(request)
}

/// The reading a step asks for of `target`.
pub(crate) fn request_for(step: ReadStep, target: String) -> Result<ReadRequest, Failure> {
    let format = check(&step)?;
    let mut request = ReadRequest::new(target, step.options);
    request.delivery = step.delivery;
    request.format = format.unwrap_or(Format::Json);
    request.budget = step.budget;
    request.cursor = step.cursor;
    Ok(request)
}

/// The step that reads `request` again from `cursor`: the step it came
/// from, with the alternates and the time it resolved kept.
pub(crate) fn step_from(request: &ReadRequest, cursor: Option<String>) -> ReadStep {
    ReadStep {
        options: request.options.clone(),
        format: Some(request.format.name().to_owned()),
        budget: request.budget,
        cursor,
        fixed_run: request.fixed_run.as_ref().map(|run| run.id.clone()),
        delivery: request.delivery,
        ..ReadStep::default()
    }
}

/// Bind ready calls to this page's accepted request. Only an acknowledged
/// display of the page can advance its seen marks.
pub(crate) fn page(
    mut request: ReadRequest,
    fixed_run: Option<polylogue_model::RunId>,
    call: &Call<'_>,
) -> Result<Answer<ReadPage>, Failure> {
    let history = if fixed_run.is_none()
        && request.cursor.is_none()
        && !polylogue_reading::is_object_read(&request)
    {
        Some(call.daemon.writer().archive().reserve_history()?)
    } else {
        None
    };
    let reader = call.reader()?;
    polylogue_store::read::limit::ReadLimit::set_stage("read resolve");
    let context = call.context()?;
    if let Some(id) = fixed_run {
        let invocation = context.invocation();
        let population =
            reader.fixed_read_population(&id, &invocation.machine, &invocation.authorship)?;
        request.target = format!("{} selected references", population.references.len());
        request.references = Some(population.references);
        request.fixed_run = Some(polylogue_reading::FixedRun {
            id,
            identity: population.identity,
        });
    } else if history.is_some()
        && let Some(references @ [_, _, ..]) = request.references.as_deref()
    {
        request.fixed_run = Some(polylogue_reading::FixedRun {
            id: polylogue_reading::operation::new_run_id(),
            identity: polylogue_model::query_objects::FixedReadPopulation::identity(references)
                .map_err(Failure::internal)?,
        });
    }
    polylogue_reading::resolve_start(&reader, &context, &mut request)
        .map_err(|error| failure(error, &request, context.invocation().accepted_request()))?;
    let request = polylogue_reading::with_alternates(&reader, call.daemon, request.clone())
        .map_err(|error| failure(error, &request, context.invocation().accepted_request()))?;
    let (page, marks) = polylogue_reading::page(&reader, call.daemon, &request, &context, history)
        .map_err(|error| failure(error, &request, context.invocation().accepted_request()))?;
    use polylogue_model::authorship::Channel;
    if !marks.is_empty()
        && call.caller.allows_read_effects
        && matches!(call.caller.channel(), Channel::Cli | Channel::Mcp)
    {
        let write = call.invocation.request(
            polylogue_store::user_writes::new_request_id(),
            polylogue_model::user::UserWrite::MarkSeen { marks },
        );
        call.progress
            .borrow_mut()
            .candidates
            .push((call.step_index, write));
    }
    let pending = page.snapshot.missing.clone();
    let missing = page.snapshot.incomplete.clone();
    let empty = page.document.footer.shown == 0
        && page.document.footer.coverage.is_empty()
        && matches!(&page.document.header.kind, HeaderKind::Query { .. });
    let mut answer = crate::protocol::read(page, &pending);
    if !missing.is_empty() {
        answer.outcome = match answer.outcome {
            command_surface::Outcome::Ok(value) | command_surface::Outcome::Empty(value) => {
                command_surface::Outcome::Degraded { value, missing }
            }
            command_surface::Outcome::Degraded {
                value,
                missing: mut notes,
            } => {
                notes.extend(missing);
                command_surface::Outcome::Degraded {
                    value,
                    missing: notes,
                }
            }
            error => error,
        };
    } else if empty {
        if let command_surface::Outcome::Ok(value) = answer.outcome {
            answer.outcome = command_surface::Outcome::Empty(value);
        }
        answer.envelope.notes.push("no rows matched".into());
    }
    Ok(answer)
}

/// Prepared at the page snapshot. Only the connection that delivered this
/// reply can consume a candidate, once. Closing it drops everything left.
#[derive(Default)]
pub(crate) struct Progress {
    permit: Option<crate::daemon::service::RunningRequest>,
    candidates: Vec<(usize, polylogue_model::user::UserRequest)>,
    emitted: usize,
}

impl Progress {
    /// Output has finished, so no reader or foreground turn is needed.
    /// Keep admission until the last proposed display is acknowledged or
    /// the connection abandons this reply.
    pub(in crate::daemon) fn hold_for_display(
        &mut self,
        permit: crate::daemon::service::RunningRequest,
    ) {
        if !self.candidates.is_empty() {
            permit.foreground(false);
            self.permit = Some(permit);
        }
    }

    /// All candidates prepared so far belong to reports the stream accepted.
    pub(crate) fn reports_emitted(&mut self) {
        self.emitted = self.candidates.len();
    }

    /// A final refusal carries no page, but earlier reports can still be acknowledged.
    pub(crate) fn retain_emitted(&mut self) {
        self.candidates.truncate(self.emitted);
    }

    pub(crate) fn acknowledge(
        &mut self,
        daemon: &Daemon,
        displayed: crate::protocol::wire::Displayed,
    ) {
        use crate::protocol::wire::Displayed;
        use polylogue_store::writer::SubmitOutcome;
        for (_, request) in self
            .candidates
            .extract_if(.., |(index, _)| match displayed {
                Displayed::Answer => true,
                Displayed::Step(step) => *index == step,
            })
        {
            match daemon.writer().archive().try_submit(request) {
                // The writer owns the commit and reports failures.
                Ok(SubmitOutcome::Committing(_)) => {}
                Ok(SubmitOutcome::Full(_)) => {
                    polylogue_store::log!(warning, "seen marks: writer queue is full")
                }
                Err(error) => polylogue_store::log!(error, "seen marks: {error}"),
            }
        }
        if self.candidates.is_empty() {
            self.permit.take();
        }
    }
}

/// A read as a stream of events.
pub(crate) fn stream(
    mut request: ReadRequest,
    call: &Call<'_>,
    context: &Arc<Context>,
    output: &mut dyn std::io::Write,
) -> Result<Answer<ReadFooter>, Failure> {
    let reader = call.reader()?;
    polylogue_store::read::limit::ReadLimit::set_stage("read resolve");
    polylogue_reading::resolve_start(&reader, context, &mut request)
        .map_err(|error| failure(error, &request, context.invocation().accepted_request()))?;
    let request = polylogue_reading::with_alternates(&reader, call.daemon, request.clone())
        .map_err(|error| failure(error, &request, context.invocation().accepted_request()))?;
    let missing = call.daemon.missing(&reader)?;
    let footer = polylogue_reading::stream(&reader, call.daemon, &request, context, output)
        .map_err(|error| failure(error, &request, context.invocation().accepted_request()))?;
    if footer.counts.is_empty()
        && footer.coverage.is_empty()
        && !polylogue_model::missing::degrades(&missing)
    {
        Ok(Answer::empty(footer))
    } else {
        Ok(crate::protocol::read(footer, &missing))
    }
}

fn reference_names(request: &ReadRequest) -> Vec<String> {
    request
        .references
        .as_deref()
        .unwrap_or_default()
        .iter()
        .map(ToString::to_string)
        .collect()
}

/// A stale cursor names the reading to start again, from its beginning,
/// as a sentence and as a ready call.
fn failure(error: Error, request: &ReadRequest, accepted: Option<&RunnableRequest>) -> Failure {
    let stale = error.code() == polylogue_model::Code::StaleCursor;
    let mut failure = Failure::from(error);
    if !stale {
        return failure;
    }
    failure.error.hint = None;
    if let Some(changed) = failure
        .error
        .message
        .strip_suffix("; run the query again without its cursor")
    {
        failure.error.message = changed.to_owned();
    }
    let mut target = request.target.clone();
    if let polylogue_reading::ReadStart::Bound(bound) = &request.start
        && bound.from_seen
    {
        target = if bound.logical {
            format!("root:{}", bound.session)
        } else {
            Reference::Session(bound.session.clone()).to_string()
        };
    }
    // A single resolved reference is still a direct selector.
    let fixed = matches!(request.references.as_deref(), Some([_, _, ..]));
    let references = if fixed && request.fixed_run.is_none() {
        reference_names(request)
    } else {
        Vec::new()
    };
    // A restart begins at the original selection even if the cursor was
    // issued from a seen mark.
    let mut again = step_from(request, None);
    if again.options.from.as_deref() == Some("seen") {
        again.options.from = None;
    }
    let view = match again.options.view {
        polylogue_model::read::View::Transcript => String::new(),
        view => format!(" --view {view}"),
    };
    let subject = if fixed {
        "-".into()
    } else {
        polylogue_render::shell_quote(&target)
    };
    let mut command = match &again.fixed_run {
        Some(run) => format!("polylogue read --fixed-run {run}{view}"),
        None => format!("polylogue {subject} read{view}"),
    };
    for (flag, value) in [
        ("--from", again.options.from_position()),
        ("--until", again.options.until.as_deref()),
    ] {
        if let Some(value) = value {
            command.push_str(&format!(" {flag} {}", polylogue_render::shell_quote(value)));
        }
    }
    let input = if fixed && request.fixed_run.is_none() {
        " with the original references on standard input"
    } else {
        ""
    };
    failure
        .error
        .message
        .push_str(&format!("; run `{command}` again{input} to start over"));
    let rows = Rows {
        all: accepted.is_some_and(|accepted| accepted.arguments["all"] == true),
        selection: (!fixed).then_some(target),
        references,
        steps: vec![Step::Read(Box::new(again))],
        ..Rows::default()
    };
    match serde_json::to_value(rows) {
        Ok(arguments) => {
            failure.error = failure
                .error
                .with_suggestion(command_surface::Suggestion::Request({
                    let mut again = accepted.cloned().unwrap_or_else(|| {
                        RunnableRequest::new("rows", serde_json::Value::Null, String::new())
                    });
                    again.operation = "rows".into();
                    again.arguments = arguments;
                    again.request_id = polylogue_store::user_writes::new_request_id();
                    again.cursor = None;
                    again
                }));
        }
        Err(error) => failure
            .error
            .message
            .push_str(&format!("; fresh request options: {error}")),
    }
    failure
}

/// Turn a read position into the declared request a caller can execute.
pub(crate) fn ready_read(
    request: &ReadRequest,
    cursor: Option<String>,
    operation: &Context,
    deadline: Deadline,
) -> Result<ReadyCall, Error> {
    let accepted = operation.invocation().accepted_request();
    let original: Option<Rows> = accepted
        .filter(|accepted| accepted.operation == "rows")
        .map(|accepted| serde::Deserialize::deserialize(&accepted.arguments))
        .transpose()
        .map_err(|error: serde_json::Error| Error::Internal(error.to_string()))?;
    let rows = Rows {
        all: original.is_some_and(|rows| rows.all),
        selection: request.references.is_none().then(|| request.target.clone()),
        references: if request.fixed_run.is_some() {
            Vec::new()
        } else {
            reference_names(request)
        },
        steps: vec![Step::Read(Box::new(step_from(request, cursor)))],
        ..Rows::default()
    };
    let arguments =
        serde_json::to_value(rows).map_err(|error| Error::Internal(error.to_string()))?;
    let identity = canonical_json::canonical_hash("polylogue-rows-call", &arguments)
        .map_err(|error| Error::Internal(error.to_string()))?;
    let request = RunnableRequest {
        operation: "rows".into(),
        arguments,
        request_id: format!("rows-page-{}", identity.to_hex()),
        deadline,
        budget_tokens: accepted.map_or(Default::default(), |accepted| accepted.budget_tokens),
        cursor: None,
        fresh: accepted.is_some_and(|accepted| accepted.fresh),
        format: accepted.map_or(Default::default(), |accepted| accepted.format),
    };
    // A continuation obeys the same declared options as its first page.
    let row = crate::commands::command(&request.operation).expect("rows is a row");
    crate::daemon::handler::policy(
        row,
        &request.arguments,
        polylogue_model::authorship::Channel::Cli,
    )
    .map_err(|failure| Error::Operation(failure.error))?;
    Ok(ReadyCall { request })
}

#[cfg(test)]
mod tests;
