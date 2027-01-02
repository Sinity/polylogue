//! The `rows` operation: one line. Its selection is resolved once, before
//! the first step, and every step acts on those rows in order, each its own
//! request (`<line request ID>-<n>`, so a retried line repeats each write
//! once). A failing step stops the line; earlier steps keep their effects.
//! A selection with no steps is the listing; a line ending in a streamed
//! read streams.
use super::{Failure, answers};
use crate::commands::ToolAccess;
use crate::daemon::handler::{Call, Operation, Policy, ReadTimeLimit};
use crate::daemon::verbs::{self, LineSubject, RowRule, Selection, StepDone, refused_pick};
use crate::protocol::ProductCode as _;
use crate::protocol::line::{
    Candidate, LineAnswer, LineExplanation, ResolvedRows, Rows, SelectionForm, Step, StepAnswer,
    StepExplanation, StepOutcome, StepReport, StepsAnswer,
};
use command_surface::{Answer, Envelope, Outcome, TextStyle};
use polylogue_model::authorship::Channel;
use polylogue_model::user::UserWrite;
use polylogue_model::{Code, Reference};
use polylogue_reading::operation::Context;
use polylogue_store::read::{SessionSteps, limit::ReadLimit};
use std::cell::RefCell;
use std::io::Write;
use std::sync::Arc;
use std::time::{Duration, Instant};

mod absent;
mod discovery;
pub(crate) mod sends;

pub(crate) struct Line;

impl Operation for Line {
    type Arguments = Rows;
    type Reply = LineAnswer;
    const PRINT: fn(&Self::Reply, TextStyle) -> String = crate::print::line;
    /// Each read pages instead of streaming or following.
    fn without_stream(rows: &Rows) -> Option<Rows> {
        if !streams(rows) || picking(rows) {
            return None;
        }
        let mut paged = rows.clone();
        for step in &mut paged.steps {
            if let Step::Read(read) = step {
                read.follow = false;
                read.delivery = polylogue_model::read::ReadDelivery::Page;
            }
        }
        Some(paged)
    }
    /// A line changes the archive when a step writes or acts (a brief writes nothing: a hook's brief becomes a
    /// delivery with its receipt); a line with a streamed read, or one that
    /// writes or acts, takes only a deadline its caller names.
    fn policy(rows: &Rows, _: Channel) -> Result<Policy, Failure> {
        let changes_archive = rows.access() > ToolAccess::Read;
        Ok(Policy {
            changes_archive,
            authors: changes_archive && !rows.dry_run,
            // A waiting listing is bounded by its wait, like a stream by
            // its caller: the default read deadline would end it early.
            // The interactive read deadline would end a write or an act
            // under load before it is decided, and a retry must then repeat
            // its exact text under the same request ID.
            bound: if streams_read(rows) || rows.wait.is_some() || changes_archive {
                ReadTimeLimit::CallerOnly
            } else {
                ReadTimeLimit::Whole
            },
            pages: true,
            budgeted: true,
            latency: Some(latency(rows)),
            ..Policy::READ
        })
    }
    fn run(rows: Rows, call: &Call<'_>) -> Result<Answer<LineAnswer>, Failure> {
        let exact_send = rows
            .steps
            .iter()
            .any(|step| matches!(step, Step::Send(send) if send.hosted_before.is_some()));
        if exact_send && rows.steps.len() != 1 {
            return Err(Failure::bad_request(
                "send --hosted-before must be the only step on the line",
            ));
        }
        // A query selection is recorded before any reader is taken, so a
        // deadline that expires while waiting for one knows a query was to
        // run; a saved query's name then replaces it.
        let mut given = given(&rows)?;
        let mut saved = None;
        if let LineSubject::Query(text) = &mut given
            && member_alias(text).is_none()
        {
            call.runs_query(text);
            // A standalone brief resolves a saved name on its own snapshot.
            if !standalone_brief(&rows)
                && let Some(query) =
                    saved_word(text, |word| Ok(call.reader()?.saved_query_named(word)?))?
            {
                saved = Some(text.trim().to_owned());
                *text = query;
                call.runs_query(text);
            } else if !standalone_brief(&rows)
                && let Some(query) = plain_search(text)
            {
                *text = query;
                call.runs_query(text);
            }
        }
        if let Some(failure) = refused_surface(&rows, call)? {
            let next = match failure.suggestion() {
                Some(command_surface::Suggestion::Request(request)) => Some(request.clone()),
                _ => None,
            };
            let answer = failure.answer();
            return Ok(match next {
                Some(request) => answer.with_next("read", request),
                None => answer,
            });
        }
        ReadLimit::set_stage("resolving the selection");
        if exact_send {
            match &given {
                LineSubject::Reference(Reference::Session(_)) => {}
                LineSubject::References(references)
                    if matches!(references.as_slice(), [Reference::Session(_)]) => {}
                _ => {
                    return Err(Failure::bad_request(
                        "send --hosted-before requires one exact session reference",
                    ));
                }
            }
        }
        if rows.explain {
            let given = expand_sessions(given, exact_send, call)?;
            return explain(&rows, given, saved, call);
        }
        if picking(&rows) && call.caller.channel() != Channel::Cli {
            return Err(refused_pick());
        }
        check(&rows, &given)?;
        absent::prioritize(&rows, &given, call)?;
        if picking(&rows) {
            match (&given, rows.steps.as_slice()) {
                (LineSubject::None, [Step::Resume(step), Step::Pick(_)]) => {
                    let mut output = call.events();
                    let count = verbs::resume::candidates(step, call, |candidate| {
                        emit(&mut output, candidate)
                    })?;
                    return Ok(gathered(count));
                }
                (LineSubject::Query(text), [Step::Pick(_)]) => {
                    return gather(&rows, text, call);
                }
                _ => {}
            }
        }
        let named = given.named_rows().map(<[_]>::to_vec).unwrap_or_default();
        if rows.steps.is_empty() {
            return expand_sessions(given, exact_send, call)
                .and_then(|given| {
                    let suggestion = saved
                        .is_none()
                        .then(|| discovery::text(&rows, &given, call))
                        .flatten();
                    listing(rows, given, call, suggestion)
                })
                .map_err(|failure| not_indexed_yet(failure, &named, call));
        }
        let limit = ReadLimit::current();
        let (selection, accepted_line) = match prepare(&rows, given, exact_send, call) {
            Err(failure) if failure.is(Code::NeedsAll) => {
                let mut answer = failure.answer();
                if let Some(command_surface::Suggestion::Request(next)) =
                    answer.failure().and_then(|error| error.suggestion())
                {
                    let next = next.clone();
                    answer = answer.with_next("act on all matching rows", next);
                }
                return Ok(answer);
            }
            result => result.map_err(|failure| not_indexed_yet(failure, &named, call))?,
        };
        let call = &Call {
            accepted_line,
            ..*call
        };
        if streams(&rows) {
            let context = call.context()?;
            let mut events = call.events();
            let pick = pick_position(&rows);
            let mut steps = rows.steps;
            if let Some(boundary) = pick {
                steps.truncate(boundary);
            }
            let mut answer = execute_steps(
                steps,
                &selection,
                call,
                limit.as_ref(),
                Some(Stream {
                    context: &context,
                    output: &mut events,
                    progress: call.progress,
                }),
            )?;
            if pick.is_some()
                && let Outcome::Ok(steps)
                | Outcome::Empty(steps)
                | Outcome::Degraded { value: steps, .. } = &mut answer.outcome
            {
                let reader = call.reader()?;
                steps.resolved = summary(&selection);

                crate::daemon::query::picked_rows(&reader, &context, &selection, |candidate| {
                    emit(&mut events, candidate)
                })?;
            }
            return Ok(answer.map(LineAnswer::Steps));
        }
        if rows.dry_run {
            let resolved = visible_rows(&selection, &rows.steps);
            let steps = rows
                .steps
                .iter()
                .enumerate()
                .map(|(index, step)| {
                    let request_id = step_request(call.request_id, index);
                    let step_call = call.for_step(index, &request_id);
                    let outcome = match verbs::would(step, &selection, &step_call) {
                        Ok(would) => StepOutcome::WouldDo {
                            would,
                            refusal: None,
                        },
                        Err(failure) => StepOutcome::WouldDo {
                            would: format!("would {} {}", step.verb(), selection.described()),
                            refusal: Some(failure.error),
                        },
                    };
                    StepReport {
                        verb: step.verb().into(),
                        request_id: Some(request_id),
                        outcome,
                    }
                })
                .collect();
            return Ok(Answer::ok(LineAnswer::Steps(StepsAnswer {
                resolved,
                steps,
            })));
        }
        let answer = execute_steps(rows.steps, &selection, call, limit.as_ref(), None)?;
        Ok(answer.map(LineAnswer::Steps))
    }
}

fn standalone_brief(rows: &Rows) -> bool {
    rows.picked.is_none()
        && !rows.explain
        && !rows.dry_run
        && matches!(rows.steps.as_slice(), [Step::Brief(_)])
}

fn member_alias(text: &str) -> Option<&str> {
    text.trim()
        .strip_prefix('@')
        .filter(|alias| !alias.is_empty() && !alias.contains(char::is_whitespace))
}

fn expand_sessions(
    given: LineSubject,
    exact: bool,
    call: &Call<'_>,
) -> Result<LineSubject, Failure> {
    if let LineSubject::Query(text) = &given
        && let Some(alias) = member_alias(text)
    {
        return Ok(LineSubject::Reference(Reference::Session(
            call.reader()?.member_session(alias, None)?,
        )));
    }
    let has_session = match &given {
        LineSubject::Reference(Reference::Session(_)) => true,
        LineSubject::References(refs) => refs.iter().any(|r| matches!(r, Reference::Session(_))),
        _ => false,
    };
    if exact || !has_session {
        return Ok(given);
    }
    expand_named(given, &call.reader()?)
}

/// Resolve a standalone brief's subject and the line's description of
/// named rows together, before presentation excludes the recipient or
/// collapses repeated references.
pub(crate) fn brief_subject(
    given: &LineSubject,
    reader: &polylogue_store::Reader<'_>,
) -> Result<(LineSubject, Option<ResolvedRows>), Failure> {
    let subject = match given {
        LineSubject::Query(text) => {
            if let Some(alias) = member_alias(text) {
                LineSubject::Reference(Reference::Session(reader.member_session(alias, None)?))
            } else {
                let saved = saved_word(text, |word| Ok(reader.saved_query_named(word)?))?;
                LineSubject::Query(saved.unwrap_or_else(|| text.clone()))
            }
        }
        other => expand_named(other.clone(), reader)?,
    };
    let named = subject.named_rows().map(named_rows);
    Ok((subject, named))
}

fn expand_named(
    given: LineSubject,
    reader: &polylogue_store::Reader<'_>,
) -> Result<LineSubject, Failure> {
    Ok(match given {
        LineSubject::Reference(reference) => {
            LineSubject::Reference(whole_session(reference, reader)?)
        }
        LineSubject::References(references) => LineSubject::References(
            references
                .into_iter()
                .map(|reference| whole_session(reference, reader))
                .collect::<Result<_, _>>()?,
        ),
        other => other,
    })
}

fn pick_position(rows: &Rows) -> Option<usize> {
    if rows.dry_run || rows.explain {
        return None;
    }
    rows.steps
        .iter()
        .position(|step| matches!(step, Step::Pick(_)))
}

fn picking(rows: &Rows) -> bool {
    pick_position(rows).is_some()
}

fn prefix(rows: &Rows) -> &[Step] {
    &rows.steps[..pick_position(rows).unwrap_or(rows.steps.len())]
}

fn emit(output: &mut dyn Write, candidate: Candidate) -> Result<(), Failure> {
    crate::protocol::stream::event(output, "candidate", &candidate).map_err(Failure::io)
}

fn gathered(count: usize) -> Answer<LineAnswer> {
    Answer::ok(LineAnswer::Steps(StepsAnswer {
        resolved: Some(ResolvedRows {
            query: None,
            count: count as u64,
            named: false,
            first: Vec::new(),
        }),
        steps: vec![],
    }))
}

/// A nonblank filter needs the entire population in one reader scope.
/// It never follows the cursors of an ordinary live listing.
fn gather(rows: &Rows, text: &str, call: &Call<'_>) -> Result<Answer<LineAnswer>, Failure> {
    use crate::daemon::query::{QueryRequest, SelectionUse, accept_selection, with_ranking};
    crate::daemon::query::prefetch_ranking(call, text);
    let reader = call.reader()?;
    let daemon = call.daemon;
    let mut output = call.events();
    with_ranking(
        &reader,
        &daemon.warm,
        &daemon.config,
        call.invocation.allows_model_calls(),
        |identity, near| {
            let mut ask = QueryRequest::new(text, call.context()?).ranked(identity, near);
            ask.fields = &rows.fields;
            let mut count = 0;
            accept_selection(
                &reader,
                &ask,
                Some(daemon),
                SelectionUse::Gather(&mut |candidate| {
                    emit(&mut output, candidate)?;
                    count += 1;
                    Ok(())
                }),
            )?;
            Ok(gathered(count))
        },
    )
}

/// One streamed read makes the line an ordered stream; a follow remains last.
pub(crate) fn streams(rows: &Rows) -> bool {
    picking(rows) || streams_read(rows)
}

fn streams_read(rows: &Rows) -> bool {
    !rows.explain
        && !rows.dry_run
        && rows.steps.iter().any(|step| {
            matches!(step,
        Step::Read(read) if read.follow || read.delivery.streams())
        })
}

/// A bare search on the command line, MCP or web uses the same order as
/// an explicit fusion. Restrict both lists before assigning their ranks.
fn plain_search(text: &str) -> Option<String> {
    use polylogue_query::ast::{ConditionKind, Source, TextMode};
    let word = text.trim();
    if word.contains(char::is_whitespace)
        || polylogue_query::defaults::id_shaped(word)
        || polylogue_query::catalog::REFERENCE_WORDS.contains(&word)
    {
        return None;
    }
    let Source::Unit {
        implicit: true,
        condition: Some(condition),
        ..
    } = polylogue_query::parse(word).ok()?.source
    else {
        return None;
    };
    let ConditionKind::Text {
        text,
        mode: TextMode::Word,
    } = &condition.kind
    else {
        return None;
    };
    (text == word).then(|| format!(
        "sessions where {word} | fuse (sessions where {word} | sort by last_active desc, id desc)"
    ))
}

/// The saved query a selection of one plain word names, as `query:WORD`:
/// the fifth rule of the first word, read here so that the command line,
/// MCP and the web run the same query for the same word. A current saved
/// query of the archive comes before a shipped one of the same name, which
/// `query:WORD` itself decides. No saved name is a unit, a reserved word or
/// a reference shape, so no other reading of the word competes with this.
fn saved_word(
    text: &str,
    recorded: impl FnOnce(&str) -> Result<bool, Failure>,
) -> Result<Option<String>, Failure> {
    let word = text.trim();
    if !polylogue_model::annotation::policy::valid_saved_name(word) {
        return Ok(None);
    }
    let saved = polylogue_model::saved_queries::SHIPPED_QUERIES
        .iter()
        .any(|query| query.name == word)
        || recorded(word)?;
    Ok(saved.then(|| format!("query:{word}")))
}

pub(super) fn parse_selection_reference(
    text: &str,
) -> Result<Reference, polylogue_model::ReferenceError> {
    Reference::parse_with_origins(text.trim(), |kind| {
        polylogue_sources::origin::by_name(kind).is_some()
    })
}

/// Scope references filter listings and readings. A verb such as tag
/// can still address the scope itself.
fn named_selection(text: &str, steps: &[Step]) -> Option<Reference> {
    named(text).filter(|reference| {
        !matches!(reference, Reference::Repo(_) | Reference::Cwd(_))
            || !matches!(steps, [] | [Step::Read(_)] | [Step::Brief(_)])
    })
}

/// A reference that names rows one by one: a session, message, block,
/// annotation, alternate, attachment, page, role, tool call or saved result,
/// or a provider conversation URL, which names its web-chat session whether
/// or not the archive holds it yet. Any other text, a saved query's name
/// included, is a query.
fn named(text: &str) -> Option<Reference> {
    if let Some(session) = polylogue_sources::origin::conversation_reference(text) {
        return Some(Reference::Session(session));
    }
    parse_selection_reference(text).ok().filter(|reference| {
        if let Reference::Result { row, .. } = reference {
            // A whole result can also be a query source. An exact row address
            // already parsed above may contain query punctuation in its ID.
            return row.is_some()
                || query_language::parse::sole_result_source(
                    text,
                    &polylogue_query::catalog::catalog(&[]),
                )
                .is_some_and(|source| !source.quoted && !source.explicit_part);
        }
        polylogue_query::catalog::reference_unit(reference).is_some()
            || matches!(
                reference,
                Reference::Cwd(_)
                    | Reference::Repo(_)
                    | Reference::File { .. }
                    | Reference::Page(_)
                    | Reference::Role(_)
                    | Reference::Study(_)
                    | Reference::Alternate { .. }
                    | Reference::Attachment { .. }
            )
    })
}

/// A session reference as written, or the session it is the short form of
/// (`codex:019d0f2a`, docs/references.md): when no stored session has the
/// ID, the one session whose ID starts with it. Several are refused as
/// ambiguous with the candidates; none leaves the reference as written, for
/// whatever reads it to report (a web chat the archive does not hold yet is
/// still a session to send to). Read here, so a short reference a reply
/// printed resolves the same way on every surface.
fn whole_session(
    reference: Reference,
    reader: &polylogue_store::Reader<'_>,
) -> Result<Reference, Failure> {
    let Reference::Session(id) = &reference else {
        return Ok(reference);
    };
    // A sixth candidate only says that there are more than five.
    let candidates = reader.session_ids_starting(&id.to_string(), 6)?;
    match candidates.as_slice() {
        [] => Ok(reference),
        [first, ..] if first == id => Ok(reference),
        [only] => Ok(Reference::Session(only.clone())),
        several => Err(crate::protocol::failure(
            Code::Ambiguous,
            format!(
                "{}{} sessions have an ID starting with {id}; write more of it",
                if several.len() > 5 { "more than " } else { "" },
                several.len().min(5)
            ),
        )
        .with_candidates(
            several
                .iter()
                .take(5)
                .map(|session| Reference::Session(session.clone()).to_string())
                .collect(),
        )
        .into()),
    }
}

/// What the line names before looking up saved words and aliases.
fn given(rows: &Rows) -> Result<LineSubject, Failure> {
    for text in rows.selection.iter().chain(&rows.references) {
        let text = text.trim();
        if text.is_empty() {
            return Err(Failure::bad_request("selection must not be empty"));
        }
        if text == "@all"
            || text
                .strip_prefix('@')
                .is_some_and(|tail| tail.starts_with(|c: char| c.is_ascii_digit()))
        {
            return Err(Failure::new(
                Code::RowNumbersOffTerminal,
                "row numbers are resolved by the command line; use the references printed above",
            ));
        }
    }
    match (&rows.selection, rows.references.as_slice()) {
        (Some(_), [_, ..]) => Err(Failure::bad_request(
            "a line takes a selection or references, not both",
        )),
        (None, []) => Ok(LineSubject::None),
        (None, references) => references
            .iter()
            .map(|text| parse_selection_reference(text).map_err(Failure::bad_value))
            .collect::<Result<_, _>>()
            .map(LineSubject::References),
        (Some(text), []) => Ok(
            if let Some(reference) = named_selection(text, &rows.steps) {
                LineSubject::Reference(reference)
            } else {
                LineSubject::Query(text.clone())
            },
        ),
    }
}

/// What the rows are, in the plural: the kind their references share
/// (`sessions`, `messages`, `annotations`), else `rows`.
fn plural_kind(references: &[Reference]) -> String {
    let Some(first) = references.first().map(Reference::kind) else {
        return "rows".into();
    };
    if references.iter().any(|reference| reference.kind() != first) {
        return "rows".into();
    }
    let first = first.as_str();
    match first.strip_suffix('y') {
        Some(stem) => format!("{stem}ies"),
        None => format!("{first}s"),
    }
}

/// The request to continue this line, retaining its envelope options.
fn repeated(rows: &Rows, call: &Call<'_>) -> Result<command_surface::RunnableRequest, Failure> {
    let context = call.context()?;
    let mut request = context
        .invocation()
        .accepted_request()
        .cloned()
        .unwrap_or_else(|| command_surface::RunnableRequest {
            operation: "rows".into(),
            arguments: serde_json::Value::Null,
            request_id: call.request_id.into(),
            deadline: Default::default(),
            budget_tokens: call.budget,
            cursor: call.cursor.map(str::to_owned),
            fresh: false,
            format: Default::default(),
        });
    if request.operation == "rows"
        && serde_json::from_value::<Rows>(request.arguments.clone())
            .is_ok_and(|original| original == *rows)
    {
        return Ok(request);
    }
    request.operation = "rows".into();
    request.arguments = serde_json::to_value(rows).map_err(Failure::internal)?;
    Ok(request)
}

/// Refusals that offer a finite read of the requested rows.
fn refused_surface(rows: &Rows, call: &Call<'_>) -> Result<Option<Failure>, Failure> {
    // The call's cursor pages a listing; a step continues from the cursor
    // in its own fields, so one beside steps would be dropped unread.
    if call.cursor.is_some() && !rows.steps.is_empty() {
        return Ok(Some(Failure::bad_request(
            "cursor pages a listing; a step continues from its own cursor: put it in the step (steps[N].cursor), as the step's next call does",
        )));
    }
    if let Some(id) = rows
        .selection
        .as_deref()
        .and_then(|text| text.trim().strip_prefix("answer:"))
    {
        let mut read = Rows {
            selection: Some(format!("run:{id}")),
            ..Rows::default()
        };
        read.steps.push(Step::Read(Box::default()));
        let failure = Failure::bad_request(format!(
            "answer references are query runs; use polylogue run:{id} read"
        ));
        return Ok(Some(
            failure
                .error
                .with_suggestion(command_surface::Suggestion::Request(repeated(&read, call)?))
                .into(),
        ));
    }
    if let Some(reference) = rows
        .selection
        .iter()
        .chain(&rows.references)
        .filter_map(|text| Reference::parse(text.trim()).ok())
        .find(|reference| matches!(reference, Reference::Run(_)))
        && rows.steps.iter().any(|step| !matches!(step, Step::Read(_)))
    {
        let mut read = Rows {
            selection: Some(reference.to_string()),
            ..Rows::default()
        };
        read.steps.push(Step::Read(Box::default()));
        return Ok(Some(
            Failure::bad_request(format!(
                "a run holds no rows; use polylogue {reference} read"
            ))
            .error
            .with_suggestion(command_surface::Suggestion::Request(repeated(&read, call)?))
            .into(),
        ));
    }
    if call.caller.channel() == Channel::Mcp
        && rows
            .steps
            .iter()
            .any(|step| matches!(step, Step::Read(read) if read.follow))
    {
        let mut read = rows.clone();
        for step in &mut read.steps {
            if let Step::Read(read) = step {
                read.follow = false;
            }
        }
        let failure = Failure::bad_request("a model cannot hold a stream; read again to continue");
        return Ok(Some(
            failure
                .error
                .with_suggestion(command_surface::Suggestion::Request(repeated(&read, call)?))
                .into(),
        ));
    }
    Ok(None)
}

/// The refusals of a line's shape, before anything resolves.
fn check(rows: &Rows, given: &LineSubject) -> Result<(), Failure> {
    for step in &rows.steps {
        if let Step::Read(read) = step
            && read.options.view == polylogue_model::read::View::Compare
            && (read.delivery.streams() || read.follow || read.fixed_run.is_some())
        {
            return Err(Failure::bad_request("compare needs a paged reading"));
        }
        if (matches!(step,Step::Read(r) if r.options.blind)
            || matches!(step,Step::Judge(j) if j.seed.is_some()))
            && (rows.steps.len() != 1
                || !matches!(
                    given,
                    LineSubject::Reference(Reference::Result { row: None, .. })
                ))
        {
            return Err(Failure::bad_request(
                "blind comparisons need a single step on a kept result. First run save, then result:ID read --view compare --blind",
            ));
        }
    }
    if rows.picked.is_some()
        && (!matches!(given, LineSubject::References(_)) || rows.steps.is_empty() || picking(rows))
    {
        return Err(Failure::bad_request(
            "picked positions need a suffix over named references",
        ));
    }
    if let Some(index) = pick_position(rows)
        && rows.steps[index + 1..]
            .iter()
            .any(|step| matches!(step, Step::Pick(_)))
    {
        return Err(Failure::bad_request("a line takes one picker"));
    }
    if let Some(position) = rows
        .steps
        .iter()
        .position(|step| matches!(step, Step::Read(read) if read.follow))
        && position + 1 != rows.steps.len()
    {
        return Err(Failure::bad_request("read --follow must be the last step"));
    }
    if rows.wait.is_some() && !rows.steps.is_empty() {
        return Err(Failure::bad_request("--wait needs a listing without verbs"));
    }
    if matches!(given, LineSubject::Reference(Reference::Page(_)))
        && streams(rows)
        && !matches!(rows.steps.as_slice(), [Step::Read(read)] if !read.follow && read.delivery == polylogue_model::read::ReadDelivery::Bundle)
    {
        return Err(crate::protocol::not_built(
            "a streamed or followed read of a page (it reads whole: redirect standard output)",
            "pages.md#reading",
        )
        .into());
    }
    if rows
        .steps
        .iter()
        .any(|step| matches!(step, Step::Read(read) if read.fixed_run.is_some()))
    {
        if *given != LineSubject::None
            || !matches!(rows.steps.as_slice(), [Step::Read(read)] if !read.follow && !read.delivery.streams())
        {
            return Err(Failure::bad_request(
                "--fixed-run requires a single paged read with no selection",
            ));
        }
        return Ok(());
    }
    if let Some(step) = rows.steps.iter().find(|step| step.names_its_rows()) {
        if *given != LineSubject::None || rows.steps.len() != 1 {
            return Err(Failure::bad_request(format!(
                "{} takes no selection and runs alone",
                step.verb()
            )));
        }
        return Ok(());
    }
    if *given == LineSubject::None {
        match rows.steps.as_slice() {
            [] => return Err(Failure::bad_request("a listing needs a selection")),
            [Step::Brief(_) | Step::Resume(_)] => {}
            [Step::Resume(step), Step::Pick(_)]
                if step.harness.is_none() && step.cursor.is_none() => {}
            [Step::Read(_)] => {
                return Err(Failure::bad_request(
                    "read needs rows: name a selection; on a terminal the command line opens the picker",
                ));
            }
            [first, ..] => {
                return Err(Failure::bad_request(format!(
                    "{} needs rows first: name a selection",
                    first.verb()
                )));
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) struct AcceptedLine<'a> {
    request_id: &'a str,
}

impl AcceptedLine<'_> {
    pub(crate) fn association(
        self,
        step: &Call<'_>,
    ) -> Result<polylogue_model::authored::LineStep, Failure> {
        let ordinal = step
            .request_id
            .strip_prefix(self.request_id)
            .and_then(|tail| tail.strip_prefix('-'))
            .and_then(|number| number.parse().ok())
            .ok_or_else(|| Failure::internal("invalid accepted line step identity"))?;
        let association = polylogue_model::authored::LineStep {
            line: self.request_id.into(),
            ordinal,
        };
        if association.request_id() != step.request_id {
            return Err(Failure::internal("invalid accepted line step identity"));
        }
        Ok(association)
    }

    pub(crate) fn receipt(
        self,
        reader: &polylogue_store::Reader<'_>,
        step: &Call<'_>,
    ) -> Result<Option<polylogue_store::StepResult>, Failure> {
        Ok(reader.line_step_result(
            &self.association(step)?,
            &step.invocation.machine,
            &step.invocation.authorship,
        )?)
    }
}

/// The selection resolved once, refused when a write or act would reach
/// several rows of a query without `all`.
fn prepare<'a>(
    rows: &Rows,
    given: LineSubject,
    exact_send: bool,
    call: &Call<'a>,
) -> Result<(Selection, Option<AcceptedLine<'a>>), Failure> {
    if standalone_brief(rows) {
        // Preserve the original spelling until the brief has its reader.
        // Explicit expressions can warm their ranking before checkout, but
        // a bare word could still denote a different saved query.
        if let LineSubject::Query(text) = &given
            && !polylogue_model::annotation::policy::valid_saved_name(text.trim())
        {
            crate::daemon::query::prefetch_ranking(call, text);
        }
        return Ok((
            Selection {
                given,
                resolved: None,
                retained: None,
            },
            None,
        ));
    }
    let intended = if !rows.dry_run && rows.access() > ToolAccess::Read {
        // The reply's format is how the caller reads the answer, not what
        // the line does: a retry asking for JSON is the same line.
        let mut request = command_surface::RunnableRequest {
            format: Default::default(),
            ..repeated(rows, call)?
        };
        // The accepted identity must bind even malformed lines, but their
        // contents must never enter the archive. The step holds only valid facts.
        if let [Step::ImportLines(input)] = rows.steps.as_slice() {
            request.arguments["steps"][0]["lines"] = serde_json::Value::String(
                polylogue_model::BlobHash::of(input.lines.as_bytes()).to_string(),
            );
        }
        if let [Step::Fill(_)] = rows.steps.as_slice() {
            let answers = &mut request.arguments["steps"][0]["answers"];
            *answers = serde_json::Value::String(
                polylogue_model::BlobHash::of(answers.to_string().as_bytes()).to_string(),
            );
        }
        Some(UserWrite::ResolveLine {
            request: serde_json::to_value(request).map_err(Failure::internal)?,
            session: call.invocation.calling_session().map(str::to_owned),
            resolved: None,
            retained: None,
        })
    } else {
        None
    };
    if let Some(intended) = &intended
        && let Some(original) = answers::accepted_write(intended, call)?
    {
        let UserWrite::ResolveLine {
            resolved, retained, ..
        } = original
        else {
            return Err(Failure::internal("accepted line has another request kind"));
        };
        let selection = Selection {
            given,
            resolved,
            retained,
        };
        return Ok((
            selection,
            Some(AcceptedLine {
                request_id: call.request_id,
            }),
        ));
    }
    let selection = if let Some(picked) = &rows.picked {
        chosen(picked, given, call)?
    } else {
        resolve(expand_sessions(given, exact_send, call)?, rows, call)?
    };
    if let (LineSubject::Query(query), Some(resolved)) = (&selection.given, &selection.resolved)
        && resolved.len() > 1
        && !rows.all
        && prefix(rows)
            .iter()
            .any(|step| step.access() > ToolAccess::Read)
        && !live_page_slots(prefix(rows))
    {
        // The refusal carries this same line with `all` set, ready to run.
        let mut retry = repeated(rows, call)?;
        retry.arguments["all"] = serde_json::Value::Bool(true);
        return Err(crate::protocol::failure(
            Code::NeedsAll,
            format!(
                "{} {} of {query:?} match. Choose one reference below as your selection. To act on every match, use all (`all: true`, `--all` on the command line)",
                resolved.len(),
                plural_kind(resolved)
            ),
        )
        .with_candidates(resolved.iter().take(5).map(ToString::to_string).collect())
        .with_suggestion(command_surface::Suggestion::Request(retry))
        .into());
    }
    if let Some(
        intended @ UserWrite::ResolveLine {
            request, session, ..
        },
    ) = &intended
    {
        let accepted = answers::write(
            call.daemon,
            call.invocation,
            call.request_id.into(),
            UserWrite::ResolveLine {
                request: request.clone(),
                session: session.clone(),
                resolved: selection.resolved,
                retained: selection.retained,
            },
        );
        if let Outcome::Error(error) = accepted.outcome {
            return Err(error.into());
        }
        // A concurrent equal request may have accepted another snapshot first.
        // Read back the journal's body rather than keeping our speculative rows.
        if let Some(UserWrite::ResolveLine {
            resolved, retained, ..
        }) = answers::accepted_write(intended, call)?
        {
            return Ok((
                Selection {
                    resolved,
                    retained,
                    ..selection
                },
                Some(AcceptedLine {
                    request_id: call.request_id,
                }),
            ));
        }
        return Err(Failure::internal(
            "accepted line is missing from the request journal",
        ));
    }
    Ok((selection, None))
}

/// A live slot binds the question without reading its current population.
fn live_page_slots(steps: &[Step]) -> bool {
    steps
        .iter()
        .all(|step| matches!(step, Step::Save(save) if save.places() && save.live))
}

/// Resolves the rows when the line has two or more steps, a step that
/// writes or acts, a one-row step or a sheet, which picks among them. A single read-only step is not
/// resolved: it reads the selection as it streams.
fn resolve(given: LineSubject, rows: &Rows, call: &Call<'_>) -> Result<Selection, Failure> {
    let steps = rows.steps.as_slice();
    let pick = picking(rows);
    // An exact saved name with withdrawal denotes its authored record. Query
    // expressions (including parameters, revisions and pipelines) denote results.
    if prefix(rows)
        .iter()
        .any(|step| matches!(step, Step::Withdraw(_)))
        && let LineSubject::Query(text) = &given
        && let Ok(query) = polylogue_query::parse::parse(text)
        && query.attach.is_empty()
        && query.transforms.is_empty()
        && let polylogue_query::ast::Source::Saved {
            name,
            arguments,
            condition,
            ..
        } = &query.source
        && arguments.is_empty()
        && condition.is_none()
        && !name.contains('@')
        && (Reference::Query {
            key: name.clone(),
            parameters: vec![],
        })
        .query_id()
        .is_none()
    {
        let target = call.reader()?.saved_query_target(name)?.ok_or_else(|| {
            Failure::not_found(format!("no current authored saved query query:{name}"))
        })?;
        let mut selection = resolve(LineSubject::Reference(target), rows, call)?;
        selection.given = given;
        return Ok(selection);
    }
    // This is a new resolution. A journaled line has already chosen its
    // rows and cannot request another vector for that selection.
    if let LineSubject::Query(text) = &given
        && (pick || !live_page_slots(steps))
    {
        crate::daemon::query::prefetch_ranking(call, text);
    }
    // Fixed placements name the kept result itself.
    let binds_result = matches!(
        &given,
        LineSubject::Reference(Reference::Result { row: None, .. })
    ) && matches!(steps, [Step::Save(save)] if save.places() && save.fixed && !save.live);
    let compare=steps.iter().any(|step|matches!(step,Step::Read(read) if read.options.view==polylogue_model::read::View::Compare));
    let result_rows = matches!(&given, LineSubject::Reference(Reference::Result { .. }))
        && !binds_result
        && (compare
            || steps.len() > 1
            || steps
                .iter()
                .any(|step| step.access() > ToolAccess::Read || matches!(step, Step::Sheet(_))));
    // Keeping rows as a saved result retains them; placing them on a page
    // takes their references only.
    let keeps_rows = steps
        .iter()
        .any(|step| matches!(step, Step::Save(save) if !save.places()));
    let capture = pick || result_rows || keeps_rows;
    let needed = compare
        || steps.len() > 1
        || steps.iter().any(|step| {
            (step.access() > ToolAccess::Read
                && !matches!(step, Step::Save(save) if save.places() && save.live))
                || verbs::rows(step) == RowRule::One
                || matches!(step, Step::Sheet(_))
        });
    let fixed = match &given {
        LineSubject::Reference(Reference::Result { .. }) if capture => None,
        _ => given.named_rows(),
    };
    if matches!(given, LineSubject::None) || (!capture && (!needed || fixed.is_some())) {
        return Ok(Selection {
            resolved: fixed.map(<[_]>::to_vec),
            given,
            retained: None,
        });
    }
    // An explicit list supplies its occurrences; its unit supplies only
    // the projection, exactly as a listing of the same list reads it.
    let text = match (&given, fixed) {
        (LineSubject::Query(text), _) => text.clone(),
        (LineSubject::References(_), Some(references)) => fixed_projection(references)?,
        (LineSubject::Reference(reference), Some(references))
            if polylogue_query::catalog::reference_unit(reference).is_some() =>
        {
            fixed_projection(references)?
        }
        (LineSubject::Reference(reference), _) => reference.selection_text(),
        (LineSubject::References(_) | LineSubject::None, _) => unreachable!(),
    };
    use crate::daemon::query::{QueryRequest, SelectionUse, accept_selection, with_ranking};
    let reader = call.reader()?;
    let daemon = call.daemon;
    let history = matches!(
        given,
        LineSubject::Query(_) | LineSubject::Reference(Reference::Query { .. })
    )
    .then_some(daemon);
    let usage = if capture {
        if pick {
            SelectionUse::Pick(fixed)
        } else {
            SelectionUse::Capture(fixed)
        }
    } else {
        SelectionUse::Targets
    };
    let accepted = with_ranking(
        &reader,
        &daemon.warm,
        &daemon.config,
        call.invocation.allows_model_calls(),
        |identity, near| {
            let mut ask = QueryRequest::new(&text, call.context()?).ranked(identity, near);
            // Kept rows hold the columns that were asked for.
            if capture {
                ask.fields = &rows.fields;
            }
            accept_selection(&reader, &ask, history, usage)
        },
    )?;
    if accepted.references.is_none() {
        if pick {
            return Err(Failure::bad_request(
                "pick needs archive rows with native identities",
            ));
        }
        if let Some(step) = steps.iter().find(|step| verbs::rows(step) != RowRule::Any) {
            return Err(Failure::bad_request(format!(
                "{} needs archive rows; the selection is grouped or measured",
                step.verb()
            )));
        }
    }
    Ok(Selection {
        given,
        resolved: accepted.references,
        retained: accepted.retained,
    })
}

fn visible_rows(selection: &Selection, steps: &[Step]) -> Option<ResolvedRows> {
    if steps.iter().any(|s| {
        matches!(s,Step::Read(r) if r.options.blind)
            || matches!(s,Step::Judge(j) if j.seed.is_some())
    }) {
        return None;
    }
    summary(selection)
}

/// The resolved rows as the answer states them.
fn summary(selection: &Selection) -> Option<ResolvedRows> {
    let resolved = selection.resolved.as_ref()?;
    let mut result = named_rows(resolved);
    result.query = selection.given.query().map(str::to_owned);
    result.named = !matches!(selection.given, LineSubject::Query(_));
    Some(result)
}

fn named_rows(resolved: &[Reference]) -> ResolvedRows {
    ResolvedRows {
        query: None,
        count: resolved.len() as u64,
        named: true,
        first: resolved.iter().take(20).map(ToString::to_string).collect(),
    }
}

/// A position is meaningful only for the caller's accepted prefix. Check
/// the ordered references as well, before admitting any suffix effect.
fn chosen(
    picked: &crate::protocol::line::Picked,
    given: LineSubject,
    call: &Call<'_>,
) -> Result<Selection, Failure> {
    let invalid = || Failure::conflict("the choices do not match the accepted picker line");
    let LineSubject::References(ref named) = given else {
        return Err(invalid());
    };
    let original = call
        .reader()?
        .user_request(&picked.line)?
        .ok_or_else(invalid)?;
    if original.machine != call.invocation.machine
        || original.authorship != call.invocation.authorship
    {
        return Err(invalid());
    }
    let UserWrite::ResolveLine {
        request,
        resolved: Some(targets),
        retained: Some(mut retained),
        ..
    } = original.write
    else {
        return Err(invalid());
    };
    // A malformed stored prefix is not an accepted choice. Decoding errors
    // may quote private arguments from that prefix.
    let Ok(request) = serde_json::from_value::<command_surface::RunnableRequest>(request) else {
        return Err(invalid());
    };
    let Ok(original) = serde_json::from_value::<Rows>(request.arguments) else {
        return Err(invalid());
    };
    if !picking(&original) {
        return Err(invalid());
    }
    retained
        .choose(&targets, &picked.ordinals, named)
        .ok_or_else(invalid)?;
    Ok(Selection {
        resolved: Some(named.clone()),
        retained: Some(retained),
        given,
    })
}

pub(super) fn step_request(line: &str, index: usize) -> String {
    format!("{line}-{}", index + 1)
}

/// The stream carries each batch of reports once, before its next read.
struct Stream<'a> {
    context: &'a Arc<Context>,
    output: &'a mut dyn Write,
    progress: &'a RefCell<verbs::read::Progress>,
}
impl Stream<'_> {
    fn reports(
        &mut self,
        selection: &Selection,
        reports: &mut Vec<StepReport>,
        envelope: &mut Envelope,
    ) -> Result<(), Failure> {
        if reports.is_empty() {
            return Ok(());
        }
        let answer = Answer {
            outcome: Outcome::Ok(LineAnswer::Steps(StepsAnswer {
                resolved: summary(selection),
                steps: std::mem::take(reports),
            })),
            envelope: std::mem::take(envelope),
        };
        if let Err(error) = crate::protocol::stream::event(self.output, "steps", &answer) {
            // Only a successful emission transfers ownership of these receipts.
            let Outcome::Ok(LineAnswer::Steps(batch)) = answer.outcome else {
                unreachable!()
            };
            *reports = batch.steps;
            *envelope = answer.envelope;
            return Err(Failure::io(error));
        }
        self.progress.borrow_mut().reports_emitted();
        Ok(())
    }
    fn read(
        &mut self,
        read: &crate::protocol::steps::ReadStep,
        selection: &Selection,
        call: &Call<'_>,
    ) -> Result<StepDone, Failure> {
        if read.follow {
            let target = verbs::read::target(selection)?;
            let marks = super::follow::run(call, self.context, &target, None, self.output)?;
            return Ok(Answer::ok(StepAnswer::Followed(Box::new(marks))).into());
        }
        let answer = match verbs::study::selected(selection) {
            Some(study) => {
                verbs::study::stream(read.clone(), study, call, self.context, self.output)?
            }
            None => verbs::read::stream(
                verbs::read::request(read.clone(), selection)?,
                call,
                self.context,
                self.output,
            )?,
        };
        Ok(answer
            .map(|complete| StepAnswer::Streamed(Box::new(complete)))
            .into())
    }
}

/// A line that names something of a session or document the index does not
/// have: while stored files are not all in the index, that says nothing about
/// the archive, so the answer is `not_yet_available` with what is missing.
fn not_indexed_yet(failure: Failure, named: &[Reference], call: &Call<'_>) -> Failure {
    use polylogue_model::missing::{MissingKind, sentences};
    let indexed = |reference: &Reference| {
        matches!(
            reference,
            Reference::Document(_) | Reference::Event(_) | Reference::MessageRange { .. }
        ) || reference.session().is_some()
            || reference.message().is_some()
    };
    if !failure.is(Code::NotFound) || !named.iter().any(indexed) {
        return failure;
    }
    let Ok(reader) = call.reader() else {
        return failure;
    };
    let Ok(mut missing) = call.daemon.missing(&reader) else {
        return failure;
    };
    missing.retain(|item| {
        matches!(
            item.kind,
            MissingKind::IndexBuilding
                | MissingKind::FilesNotRead
                | MissingKind::FilesBeingCounted
                | MissingKind::FoldersBeingChecked
        )
    });
    let mut reasons = Vec::new();
    let sessions = named.iter().filter_map(Reference::session);
    if let Ok(chains) = polylogue_engine::want::pending_ranges(&reader, sessions) {
        for chain in chains {
            let input = chain.path.as_deref().map_or_else(
                || chain.input.to_owned(),
                |path| path.to_string_lossy().into_owned(),
            );
            reasons.push(format!(
                "pending candidate {input:?} chain {} bytes {}..{}",
                chain.chain, chain.parse_from, chain.stored
            ));
        }
    }
    reasons.extend(sentences(&missing));
    if reasons.is_empty() {
        return failure;
    }
    Failure::not_yet_available(format!(
        "{}: not in the index so far; {}",
        failure.error.message,
        reasons.join("; ")
    ))
}

/// Selection, step identities, failures and outcomes are handled once for
/// finite and streamed delivery. A stream only changes where read records go.
fn execute_steps(
    steps: Vec<Step>,
    selection: &Selection,
    call: &Call<'_>,
    limit: Option<&ReadLimit>,
    mut stream: Option<Stream<'_>>,
) -> Result<Answer<StepsAnswer>, Failure> {
    let mut reports = Vec::with_capacity(steps.len());
    let mut envelope = Envelope::default();
    let mut outcome = Outcome::Empty(());

    let mut resolved = visible_rows(selection, &steps);
    let mut after_write = None;
    for (index, step) in steps.into_iter().enumerate() {
        let verb = step.verb();
        if matches!(outcome, Outcome::ErrorAfter { .. }) {
            reports.push(StepReport::not_run(verb));
            continue;
        }
        let request_id = step_request(call.request_id, index);
        let access = step.access();
        let mut step_call = call.for_step(index, &request_id);
        step_call.after_write = after_write;
        let work = || {
            if let Some(limit) = limit {
                limit.check()?;
            }
            // A step's time outside its own named stages is the step's, so a
            // slow line names the verb that spent it.
            ReadLimit::set_stage(verb);
            if access == ToolAccess::Act
                && !matches!(&step, Step::Resume(resume) if resume.harness.is_none() && selection.given == LineSubject::None)
                && !step_call.reader()?.owns_line_execution(call.request_id)?
            {
                return Err(Failure::conflict(
                    "this archive did not accept the live line",
                ));
            }
            match (&mut stream, &step) {
                (Some(stream), Step::Read(read)) if read.follow || read.delivery.streams() => {
                    stream.reports(selection, &mut reports, &mut envelope)?;
                    stream
                        .read(read, selection, &step_call)
                        .and_then(StepDone::checked)
                }
                _ => sends::run(step, selection, &step_call),
            }
        };
        // Each step inherits the original line deadline. A preceding writer
        // hand-over must not remove that bound from later required reads.
        let result = match limit {
            Some(limit) => limit.scope(work),
            None => work(),
        };
        let reported = match result {
            Ok(done) => {
                verbs::merge_outcome(&mut outcome, done.outcome());
                let StepDone {
                    answer,
                    undo,
                    position,
                    named,
                } = done;
                if let Some(named) = named {
                    resolved = Some(named);
                }
                after_write = match (after_write, position) {
                    (Some(before), Some(now)) => Some(before.latest(now)),
                    (before, now) => before.or(now),
                };
                envelope.notes.extend(answer.envelope.notes);
                if !answer.envelope.next.is_empty() {
                    envelope.next = answer.envelope.next;
                }
                let reply = match answer.outcome {
                    Outcome::Ok(reply)
                    | Outcome::Empty(reply)
                    | Outcome::Degraded { value: reply, .. } => reply,
                    Outcome::Error(_) | Outcome::ErrorAfter { .. } => {
                        unreachable!("a failed step answer is its failure")
                    }
                };
                StepOutcome::Done { reply, undo }
            }
            Err(failure) => {
                let error = if access == ToolAccess::Read && failure.is(Code::DeadlineExceeded) {
                    let (error, notes) = crate::daemon::execution::describe_stop(
                        failure.error,
                        verb,
                        call.query.borrow().as_deref(),
                        call.limit,
                    );
                    envelope.notes.extend(notes);
                    error
                } else {
                    let named = selection.given.named_rows().unwrap_or_default();
                    not_indexed_yet(failure, named, call).error
                };
                // Keep the same failure on the step and the line, beside earlier reports.
                outcome = Outcome::ErrorAfter {
                    value: (),
                    error: error.clone(),
                };
                StepOutcome::Failed { error }
            }
        };
        reports.push(StepReport {
            verb: verb.into(),
            request_id: Some(request_id),
            outcome: reported,
        });
        if !matches!(outcome, Outcome::ErrorAfter { .. })
            && limit.is_none_or(|limit| limit.check().is_ok())
            && let Some(stream) = &mut stream
            && let Err(failure) = stream.reports(selection, &mut reports, &mut envelope)
        {
            // A rejected read page was never displayed. Only committed
            // effects need receipts in the final answer.
            if access == ToolAccess::Read {
                return Err(failure);
            }
            // The step completed. Stop before the next one and return
            // its undelivered receipts with the transport failure.
            outcome = Outcome::ErrorAfter {
                value: (),
                error: failure.error,
            };
        }
    }
    Ok(Answer {
        outcome: outcome.map(|()| StepsAnswer {
            resolved,
            steps: reports,
        }),
        envelope,
    })
}

/// How long a `--wait` waits: over MCP at most 50 seconds, which a model
/// can hold a call open for.
pub(super) fn listing_wait(wait: &str, channel: Channel) -> Result<Duration, Failure> {
    let millis = crate::notices::duration(wait)
        .ok_or_else(|| Failure::bad_value("--wait needs a duration such as 30s or 30m"))?;
    let duration = Duration::from_millis(millis as u64);
    Ok(if channel == Channel::Mcp {
        duration.min(Duration::from_secs(50))
    } else {
        duration
    })
}

/// Explain and execute the same projection and page size. Only execution
/// consumes a continuation or asks the ranker for scores.
fn listing_request<'a>(
    rows: &'a Rows,
    text: &'a str,
    context: Arc<Context>,
) -> crate::daemon::query::QueryRequest<'a> {
    crate::daemon::query::QueryRequest {
        page_size: rows.page_size.map(std::num::NonZeroU64::get),
        why: rows.why,
        fields: &rows.fields,
        ..crate::daemon::query::QueryRequest::new(text, context)
    }
}

/// The listing's page of rows, with the ranking the archive's settings
/// allow, and whether an empty page should wait for another read. Only
/// a terminal page hands over to the optional count.
fn rows_page<'daemon>(
    call: &Call<'daemon>,
    rows: &Rows,
    query: &str,
    fixed: Option<&[Reference]>,
    started: &mut Option<crate::daemon::query::history::StartedQuery<'daemon>>,
    discover: Option<(&str, &mut crate::protocol::line::Discovery)>,
) -> Result<polylogue_reading::execution::InvocationResult<(Answer<LineAnswer>, bool)>, Failure> {
    let reader = call.reader()?;
    let context = call.context()?;
    let reserve = if let Some((text, extra)) = discover {
        discovery::find(&reader, &context, text, call.limit, extra)?
    } else {
        None
    };
    let content = || content_page(call, rows, query, fixed, started, reader, context);
    match reserve {
        Some(at) => call
            .limit
            .until(at, content)?
            .ok_or_else(|| Failure::new(Code::DeadlineExceeded, "content search ran out of time")),
        None => content(),
    }
}

fn content_page<'daemon>(
    call: &Call<'daemon>,
    rows: &Rows,
    query: &str,
    fixed: Option<&[Reference]>,
    started: &mut Option<crate::daemon::query::history::StartedQuery<'daemon>>,
    reader: polylogue_store::Reader<'_>,
    context: Arc<Context>,
) -> Result<polylogue_reading::execution::InvocationResult<(Answer<LineAnswer>, bool)>, Failure> {
    let d = call.daemon;
    // Every missing item ends by itself, so waiting for rows always can.
    let mut missing = d.missing(&reader)?;
    crate::daemon::query::with_ranking(
        &reader,
        &d.warm,
        &d.config,
        call.invocation.allows_model_calls(),
        |ranking_identity, near| {
            let ask = crate::daemon::query::QueryRequest {
                cursor: call.cursor,
                ..listing_request(rows, query, Arc::clone(&context)).ranked(ranking_identity, near)
            };
            crate::daemon::query::listing(&reader, ask, call, fixed, started, |prepared| {
                prepared.retain_relevant_gaps(&mut missing);
                let current = missing.is_empty();
                let wait_again = rows.wait.is_some() && prepared.is_empty();
                let mut answer = if wait_again {
                    prepared.without_exact_count()?
                } else {
                    crate::daemon::handler::hand_over("optional query count")?;
                    prepared.complete_within(call.limit)?
                };
                use crate::protocol::query::{Answer as Listing, paging};
                if let Listing::Rows(page) = &mut answer.value
                    && rows.selection.as_deref().and_then(plain_search).as_deref() == Some(query)
                {
                    page.notes
                        .push("ranked by reciprocal rank fusion of relevance and recency".into());
                }
                let mut next = None;
                let mut links = Vec::new();
                let accepted = context.invocation().accepted_request();
                if let Some(accepted) = accepted {
                    let ready = |cursor: Option<&str>, toggle| {
                        let mut request = accepted.clone();
                        request.cursor = cursor.map(str::to_owned);
                        if toggle {
                            request.arguments["why"] = serde_json::Value::Bool(!rows.why);
                        }
                        d.ready_call(&request).map_err(|error| Failure { error })
                    };
                    let link = |label: &str, call: polylogue_model::read::ReadyCall| {
                        command_surface::Next {
                            label: label.to_owned(),
                            request: call.request,
                        }
                    };
                    next = answer
                        .value
                        .next()
                        .map(|cursor| ready(Some(cursor), false))
                        .transpose()?;
                    links.extend(next.clone().map(|call| link(paging::NEXT, call)));
                    // A later page goes back and to the start; `why`
                    // explains from the first page. A page that waits for
                    // rows has nothing to explain yet.
                    let continued = accepted.cursor.is_some();
                    if continued {
                        // The page before reads back at most a page, and no
                        // page holds more: from an offset within this page's
                        // length it is already the first page.
                        let mut reaches_start = false;
                        if let Listing::Rows(page) = &answer.value
                            && let Some(previous) = page.previous.as_deref()
                        {
                            reaches_start = page.offset <= page.rows.len() as u64;
                            links.push(link(paging::PREVIOUS, ready(Some(previous), false)?));
                        }
                        if !reaches_start && call.caller.channel() != Channel::Mcp {
                            links.push(link(paging::FIRST, ready(None, false)?));
                        }
                    }
                    // A model asks for `why` itself; the toggle is the
                    // terminal's and the web reader's.
                    if !wait_again && call.caller.channel() != Channel::Mcp {
                        let label = match (rows.why, continued) {
                            (true, _) => paging::UNEXPLAIN,
                            (false, false) => paging::EXPLAIN,
                            (false, true) => paging::EXPLAIN_FROM_FIRST,
                        };
                        links.push(link(label, ready(None, true)?));
                    }
                }
                let shown = match &answer.value {
                    Listing::Rows(page) => Some(page.rows.len() as u64),
                    _ => None,
                };
                let count = answer.value.count();
                let exact = answer
                    .value
                    .count_exact()
                    .unwrap_or_else(|| count.is_some() && current && !answer.value.is_incomplete());
                answer.value.set_count_exact(count.map(|_| exact));
                Ok(polylogue_reading::execution::InvocationResult {
                    value: (
                        {
                            let mut found = super::query_outcome(answer, &missing);
                            found.envelope.count = count.map(|value| command_surface::Count {
                                value,
                                lower_bound: !exact,
                            });
                            found.envelope.shown = shown;
                            found.envelope.next.extend(links);
                            found.map(|mut listing| {
                                // Only after classifying the outcome: an empty page
                                // with a continuation is not an empty selection.
                                if call.caller.channel() == Channel::Mcp
                                    && let Some(request) = accepted
                                    && request.format == command_surface::Format::Json
                                    && let Listing::Rows(page) = &mut listing
                                {
                                    // The ready calls above carry the row cursors.
                                    page.next = None;
                                    if request.cursor.is_some() {
                                        page.previous = None;
                                    }
                                }
                                LineAnswer::Listing(Box::new(listing))
                            })
                        },
                        wait_again,
                    ),
                    count,
                    exact,
                    next,
                })
            })
        },
    )
}

/// The projection of an explicit list: the one unit its references share.
/// Membership and order come from the list, never from running a query.
fn fixed_projection(references: &[Reference]) -> Result<String, Failure> {
    let unit = references
        .first()
        .and_then(polylogue_query::catalog::reference_unit)
        .ok_or_else(|| Failure::bad_request("a fixed list needs references to native rows"))?;
    if references
        .iter()
        .any(|reference| polylogue_query::catalog::reference_unit(reference) != Some(unit))
    {
        return Err(Failure::bad_request(
            "a fixed list needs references of the same unit",
        ));
    }
    Ok(unit.name().to_owned())
}

/// The selection alone: its rows, a page at a time.
fn listing(
    rows: Rows,
    given: LineSubject,
    call: &Call<'_>,
    suggestion: Option<String>,
) -> Result<Answer<LineAnswer>, Failure> {
    // An explicit population already supplies membership and order. The
    // unit only declares its projection, never a union to run as a query.
    let (query, fixed) = match &given {
        LineSubject::References(references) => {
            (fixed_projection(references)?, Some(references.as_slice()))
        }
        LineSubject::Query(text) => (text.clone(), None),
        LineSubject::Reference(reference) => (reference.selection_text(), None),
        LineSubject::None => {
            return Err(Failure::refusal(
                polylogue_model::Reason::ListingNeedsSelection {},
            ));
        }
    };
    let wait = rows
        .wait
        .as_deref()
        .map(|wait| listing_wait(wait, call.caller.channel()))
        .transpose()?;
    if fixed.is_none() {
        call.runs_query(&query);
        crate::daemon::query::prefetch_ranking(call, &query);
    }
    // Finish history only after rows_page has released its snapshot. The
    // archive writer can take time to commit the outcome even for one row.
    let mut started = None;
    let mut discovery = crate::protocol::line::Discovery::default();
    let observed = (|| {
        let Some(duration) = wait else {
            return rows_page(
                call,
                &rows,
                &query,
                fixed,
                &mut started,
                suggestion.as_deref().map(|text| (text, &mut discovery)),
            );
        };
        // Subscribe before starting the run. Rechecks only read, so two
        // waits on the history cannot wake each other indefinitely.
        let commits = super::wait::Commits::every(call.daemon);
        let until = super::wait::until(duration, commits.limit());
        loop {
            commits.check(call.daemon)?;
            let mut completed = rows_page(call, &rows, &query, fixed, &mut started, None)?;
            if !completed.value.1 {
                return Ok(completed);
            }
            if Instant::now() >= until {
                completed.value.0 = completed
                    .value
                    .0
                    .with_next("wait again", repeated(&rows, call)?);
                return Ok(completed);
            }
            commits.next(Some(until), "listing wait");
        }
    })();
    let completed = match started {
        Some(started) => started.finish(observed),
        None => observed,
    };
    discovery::finish(discovery, completed.map(|completed| completed.value.0))
}

/// How the line is read and what each step would do; nothing resolves.
fn explain(
    rows: &Rows,
    given: LineSubject,
    saved: Option<String>,
    call: &Call<'_>,
) -> Result<Answer<LineAnswer>, Failure> {
    let form = match &given {
        LineSubject::None => SelectionForm::None,
        LineSubject::Query(_) => SelectionForm::Query,
        LineSubject::Reference(Reference::Result { .. }) => SelectionForm::SavedResult,
        LineSubject::Reference(_) => SelectionForm::Reference,
        LineSubject::References(_) => SelectionForm::References,
    };
    let (plan, sessions) = match &given {
        LineSubject::Query(text) => plan(call, rows, text)?,
        LineSubject::Reference(reference)
            if polylogue_query::catalog::reference_unit(reference).is_some()
                || matches!(reference, Reference::Result { .. }) =>
        {
            plan(call, rows, &reference.selection_text())?
        }
        LineSubject::References(references)
            if references
                .iter()
                .any(|r| matches!(r, Reference::Session(_))) =>
        {
            (None, session_steps(&call.reader()?, call, references)?)
        }
        _ => (None, Vec::new()),
    };
    let selection = Selection {
        given,
        resolved: None,
        retained: None,
    };
    let steps = rows
        .steps
        .iter()
        .enumerate()
        .map(|(index, step)| {
            let request_id = step_request(call.request_id, index);
            let step_call = call.for_step(index, &request_id);
            let plain = || format!("would {} {}", step.verb(), selection.described());
            // A step that acts on rows one by one cannot look at a query's
            // rows here, which are not resolved.
            let would = if selection.given.query().is_some() && verbs::rows(step) != RowRule::Any {
                plain()
            } else {
                verbs::would(step, &selection, &step_call)
                    .unwrap_or_else(|failure| format!("{}; refused: {}", plain(), failure.message))
            };
            StepExplanation {
                verb: step.verb().into(),
                would,
                access: step.access(),
            }
        })
        .collect();
    Ok(Answer::ok(LineAnswer::Explained(LineExplanation {
        form,
        saved_query: saved,
        plan,
        steps,
        sessions,
    })))
}

/// Inspect only explicit names, even when a search has no matches yet.
fn session_steps(
    reader: &polylogue_store::Reader<'_>,
    call: &Call<'_>,
    named: &[Reference],
) -> Result<Vec<SessionSteps>, Failure> {
    let mut seen = std::collections::HashSet::new();
    let mut found = Vec::new();
    let machine = &call.invocation.machine;
    for reference in named {
        let Reference::Session(session) = reference else {
            continue;
        };
        if !seen.insert(session) {
            continue;
        }
        let steps = reader.session_steps(
            &polylogue_engine::parser_contracts(),
            session,
            |on, path| {
                use std::os::unix::ffi::OsStrExt as _;
                let path = std::path::Path::new(std::ffi::OsStr::from_bytes(path));
                (on == machine.as_str())
                    .then(|| std::fs::metadata(path).ok())
                    .flatten()
                    .filter(std::fs::Metadata::is_file)
                    .map(|file| file.len())
            },
        )?;
        found.extend(steps);
    }
    Ok(found)
}

/// The selection query's plan.
fn plan(
    call: &Call<'_>,
    rows: &Rows,
    text: &str,
) -> Result<(Option<serde_json::Value>, Vec<SessionSteps>), Failure> {
    let reader = call.reader()?;
    let context = call.context()?;
    let d = call.daemon;
    let explanation = crate::daemon::query::with_ranking(
        &reader,
        &d.warm,
        &d.config,
        call.invocation.allows_model_calls(),
        |ranking_identity, _| {
            crate::daemon::query::explain(
                &reader,
                crate::daemon::query::QueryRequest {
                    embeddings: true,
                    ranking_identity,
                    ..listing_request(rows, text, context)
                },
            )
        },
    )?;
    let plan = serde_json::json!({"subject": "query", "explanation": explanation});
    let named = polylogue_query::plan::named_references(explanation.parsed);
    Ok((Some(plan), session_steps(&reader, call, &named)?))
}

/// The latency class a line is held to, by its steps: a brief is a
/// brief; a line that names its rows (references, or none) reads them, and
/// one whose rows a query or saved name selects may search. A line with a write keeps
/// its selection's class for the reads before the write, which itself has
/// no deadline. Every class gives reads the same deadline (`deadlines`);
/// the class sets how long optional work, such as a listing's count, may
/// hold a ready page.
fn latency(rows: &Rows) -> command_surface::LatencyClass {
    use command_surface::LatencyClass;
    if rows.steps.iter().any(|step| matches!(step, Step::Brief(_))) {
        LatencyClass::Brief
    } else if rows
        .selection
        .as_deref()
        .is_some_and(|text| named_selection(text, &rows.steps).is_none())
    {
        LatencyClass::Search
    } else {
        LatencyClass::Read
    }
}

#[cfg(test)]
mod tests;
