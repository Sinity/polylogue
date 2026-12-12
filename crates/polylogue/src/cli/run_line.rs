//! Runs the same rows request as the other surfaces and delivers each reply in order.
use super::{line::*, picker};
use crate::protocol::line::{LineAnswer, StepAnswer, StepOutcome};
use command_surface::{Answer, Outcome, RunnableRequest};
use polylogue_model::Code;
use serde_json::{Value, json};
use std::{
    io::{self, IsTerminal, Read, Write},
    process::ExitCode,
    sync::Arc,
};

/// Rendering state belongs to one logical CLI line, including a picker boundary.
pub(crate) struct OutputState {
    pub offset: usize,
    pub connection: Arc<crate::client::Connection>,
    undo: Vec<String>,
    outcome: Outcome<()>,
    failed: Option<u8>,
    population: Option<Box<Answer<crate::protocol::query::Answer>>>,
}
impl Default for OutputState {
    fn default() -> Self {
        Self {
            offset: 0,
            connection: Default::default(),
            undo: vec![],
            outcome: Outcome::Empty(()),
            failed: None,
            population: None,
        }
    }
}
impl OutputState {
    fn flush_undo(&mut self) {
        for line in self.undo.drain(..) {
            eprintln!("undo: {}", polylogue_render::terminal::escape(&line));
        }
    }
    pub(crate) fn accept<T: Clone>(&mut self, answer: &Answer<T>) {
        crate::daemon::verbs::merge_outcome(&mut self.outcome, answer.outcome.clone().map(|_| ()));
    }
    pub(crate) fn exit_code(&self) -> u8 {
        Answer {
            outcome: self.outcome.clone(),
            envelope: Default::default(),
        }
        .exit_code()
    }
}
impl Drop for OutputState {
    fn drop(&mut self) {
        self.flush_undo();
    }
}

/// How the line parser read a line, in words; it needs no daemon. The
/// daemon's reading of the selection and each step's effect follow it.
pub(crate) fn explain(parsed: &ParsedLine) -> String {
    let (number, rule) = first_word_rule(&parsed.first);
    let mut text = if parsed.saved_name_shaped() {
        // The daemon holds the saved names, so it says which of the two the
        // word is; its part of the explanation names a saved query it found.
        format!("first word: {rule} unless a saved query has that name (rule 5), rule {number}\n")
    } else {
        format!("first word: {rule}, rule {number}\n")
    };
    match &parsed.selection {
        Some(SelectionWord::Text(selection)) => {
            text.push_str(&format!(
                "selection:  {}\n",
                polylogue_render::shell_quote(selection)
            ));
        }
        Some(SelectionWord::References(references)) => {
            text.push_str(&format!("selection:  {}\n", references.join(" ")));
        }
        Some(SelectionWord::Stdin) => {
            text.push_str("selection:  references read from standard input\n")
        }
        None => {}
    }
    for (index, step) in parsed.steps.iter().enumerate() {
        let mut words = vec![step.verb.to_owned()];
        if let Some(fields) = step.step.as_object() {
            for (name, value) in fields {
                if name == "verb" || value.is_null() || *value == Value::Bool(false) {
                    continue;
                }
                let option = format!("--{}", name.replace('_', "-"));
                match value {
                    Value::Bool(true) => words.push(option),
                    Value::String(text) => {
                        words.extend([option, polylogue_render::shell_quote(text)]);
                    }
                    other => words.extend([option, other.to_string()]),
                }
            }
        }
        text.push_str(&format!("step {}:     {}\n", index + 1, words.join(" ")));
    }
    let line = &parsed.line;
    let mut options: Vec<String> = [
        ("--all", line.all),
        ("--dry-run", line.dry_run),
        ("--fresh", line.fresh),
    ]
    .into_iter()
    .filter(|(_, set)| *set)
    .map(|(name, _)| name.to_owned())
    .collect();
    for (name, value) in [
        ("--deadline", &line.deadline),
        ("--request-id", &line.request_id),
        ("--wait", &line.wait),
    ] {
        if let Some(value) = value {
            options.push(format!("{name} {value}"));
        }
    }
    if !options.is_empty() {
        text.push_str(&format!("line:       {}\n", options.join(" ")));
    }
    text
}

/// The daemon's reading of a line: what each step would do, and the
/// selection's plan.
fn explained(
    explained: &crate::protocol::line::LineExplanation,
    style: command_surface::TextStyle,
) -> String {
    let mut text = String::new();
    if let Some(name) = &explained.saved_query {
        text.push_str(&format!(
            "read as:    saved query {}, rule 5\n",
            polylogue_render::terminal::escape(name)
        ));
    }
    for (index, step) in explained.steps.iter().enumerate() {
        text.push_str(&format!(
            "step {}:     would {} ({})\n",
            index + 1,
            polylogue_render::terminal::escape(&step.would),
            step.access.as_str()
        ));
    }
    if let Some(plan) = &explained.plan {
        text.push_str(&format!("plan:\n{}\n", super::print::json(plan, style)));
    }
    text
}

pub(crate) fn terminal() -> bool {
    io::stdin().is_terminal() && io::stdout().is_terminal()
}
pub(crate) fn request(parsed: &ParsedLine) -> Result<RunnableRequest, Refusal> {
    let (selection, references) = match &parsed.selection {
        Some(SelectionWord::Stdin) => {
            return Err(Refusal::new(
                Code::BadRequest,
                "standard input has not been read",
            ));
        }
        Some(SelectionWord::Text(text)) => (Some(text.clone()), vec![]),
        Some(SelectionWord::References(references)) => (None, references.clone()),
        None => (None, vec![]),
    };
    let mut arguments = json!({"selection": selection, "references": references,
        "steps": parsed.steps.iter().map(|step| step.step.clone()).collect::<Vec<_>>(),
        "page_size": parsed.listing.page_size, "fields": parsed.listing.fields,
        "wait": parsed.line.wait });
    // A flag left off stays out of the request, as it stays out of a line
    // printed from the request: the rerun a deadline offers holds only what
    // was typed.
    for (name, set) in [
        ("all", parsed.line.all),
        ("dry_run", parsed.line.dry_run),
        ("explain", parsed.line.explain),
        ("why", parsed.listing.why),
    ] {
        if set {
            arguments[name] = Value::Bool(true);
        }
    }
    let mut words = vec!["rows".into()];
    if parsed.line.json {
        words.push("--json".into());
    }
    if parsed.line.fresh {
        words.push("--fresh".into());
    }
    for (name, value) in [
        ("--deadline", &parsed.line.deadline),
        ("--request-id", &parsed.line.request_id),
        ("--cursor", &parsed.listing.cursor),
        ("--budget", &parsed.listing.budget),
    ] {
        if let Some(value) = value {
            words.extend([name.into(), value.clone()]);
        }
    }
    let mut call = crate::commands::declarations()
        .parse_cli(&words, polylogue_store::user_writes::new_request_id())
        .map_err(|e| Refusal::new(Code::BadRequest, e.message))?
        .request;
    call.arguments = arguments;
    Ok(call)
}
/// Consume only the input the parser marked, and clear that intent after reading.
pub(crate) fn read_stdin(parsed: &mut ParsedLine, input: &mut impl Read) -> io::Result<()> {
    if !matches!(parsed.selection, Some(SelectionWord::Stdin))
        && parsed.steps.iter().all(|step| step.stdin.is_none())
    {
        return Ok(());
    }
    let mut text = String::new();
    input.read_to_string(&mut text)?;
    if matches!(parsed.selection, Some(SelectionWord::Stdin)) {
        parsed.selection = Some(SelectionWord::References(
            text.lines()
                .filter(|line| !line.is_empty())
                .map(str::to_owned)
                .collect(),
        ));
    } else {
        for step in &mut parsed.steps {
            if let Some(key) = step.stdin.take() {
                step.step[&key] = Value::String(text.clone());
            }
        }
    }
    Ok(())
}
pub(crate) fn refusal(error: Refusal, client: &crate::config::Client, json: bool) -> ExitCode {
    super::fail_with(client.output, json, &error.failure(), &[])
}
fn call(
    daemon: &crate::client::Address,
    request: &RunnableRequest,
) -> Result<Answer<Value>, command_surface::Failure> {
    crate::client::call_ready(daemon, request).map_err(client_failure)
}
/// A failed exchange; an unreachable daemon is an answer with its reason.
fn client_failure(error: io::Error) -> command_surface::Failure {
    crate::protocol::failure(Code::Io, error.to_string())
}
async fn picker_call(
    daemon: &crate::client::Address,
    request: &RunnableRequest,
) -> picker::Result<Answer<Value>> {
    let (daemon, request) = (daemon.clone(), request.clone());
    tokio::task::spawn_blocking(move || crate::client::call_ready(&daemon, &request))
        .await
        .map_err(crate::daemon::Failure::internal)?
        .map_err(client_failure)
        .map_err(crate::daemon::Failure::from)
}

/// The line answer, when the answer carries one: a line that ended in a
/// failed step (`ErrorAfter`) still carries the reports of the steps that
/// completed, which are printed before the failure decides the exit.
fn decoded(answer: &Answer<Value>) -> Result<LineAnswer, command_surface::Failure> {
    if let Outcome::Error(error) = &answer.outcome {
        return Err(error.clone());
    }
    serde_json::from_value(answer.value().cloned().unwrap_or(Value::Null))
        .map_err(|error| crate::protocol::protocol_mismatch("rows", error.to_string()))
}
pub(crate) fn run(mut parsed: ParsedLine, client: &crate::config::Client) -> ExitCode {
    let json = parsed.line.json;
    if parsed.first == FirstWord::Nothing {
        return super::bare_status(&parsed.line, client);
    }
    if parsed.line.explain && !json {
        print!("{}", explain(&parsed));
    }
    if parsed.first == FirstWord::RowNumbers
        && let Err(error) = resolve_row_numbers(&mut parsed, client)
    {
        return refusal(error, client, json);
    }
    if let Err(error) = read_stdin(&mut parsed, &mut io::stdin().lock()) {
        return super::fail(client.output, json, Code::Io, &error.to_string());
    }
    let mut request = match request(&parsed) {
        Ok(request) => request,
        Err(error) => return refusal(error, client, json),
    };
    let mut output_state = OutputState::default();
    if let std::ops::ControlFlow::Break(exit) =
        choose_in_picker(&mut parsed, &mut request, client, &mut output_state)
    {
        return exit;
    }
    deliver(&parsed, &request, client, &mut output_state)
}

/// Replaces row numbers in the selection with the references of the last
/// list shown on this terminal.
fn resolve_row_numbers(
    parsed: &mut ParsedLine,
    client: &crate::config::Client,
) -> Result<(), Refusal> {
    let shown = crate::row_numbers::last_listing(&client.paths, &client.archive)
        .map_err(|error| Refusal::new(Code::BadRequest, error))?;
    let Some(SelectionWord::Text(selection)) = &parsed.selection else {
        unreachable!("row numbers are a text selection")
    };
    let references = crate::row_numbers::select(selection, &shown)
        .map_err(|error| Refusal::new(Code::BadRequest, error))?;
    if parsed
        .steps
        .iter()
        .any(|step| !matches!(step.verb, "read" | "brief" | "pick"))
        && !parsed.line.explain
    {
        let minutes = (client.clock.now().as_millisecond() - shown.shown_at).max(0) / 60_000;
        eprintln!(
            "rows of '{}' shown {minutes} min ago",
            polylogue_render::terminal::escape(&shown.selection)
        );
    }
    parsed.selection = Some(SelectionWord::References(references));
    Ok(())
}

/// Whether a read step streams: to a file or directory, as a stream or
/// bundle, or following live events.
fn streams(step: &ParsedStep) -> bool {
    step.verb == "read"
        && (matches!(step.to, Some(Destination::File(_) | Destination::Dir(_)))
            || matches!(step.step["delivery"].as_str(), Some("stream" | "bundle")))
}

/// Opens the picker for `pick` or a verb with no selection, and narrows the
/// request to the chosen rows. `Break` ends the line with its exit.
fn choose_in_picker(
    parsed: &mut ParsedLine,
    request: &mut RunnableRequest,
    client: &crate::config::Client,
    output_state: &mut OutputState,
) -> std::ops::ControlFlow<ExitCode> {
    use std::ops::ControlFlow::{Break, Continue};
    let json = parsed.line.json;
    let daemon = crate::client::Address::of(&client.paths, &client.archive);
    let resume_candidates = parsed.selection.is_none()
        && parsed
            .steps
            .first()
            .is_some_and(|step| step.verb == "resume");
    let needs_choice = parsed.selection.is_none()
        && parsed.steps.first().is_some_and(|step| {
            (step.verb == "read" && step.step["fixed_run"].is_null())
                || (resume_candidates && step.step["cursor"].is_null() && !json)
        });
    let pick = parsed.steps.iter().position(|step| step.verb == "pick");
    if (needs_choice || pick.is_some()) && !parsed.line.explain && !parsed.line.dry_run {
        let split = pick.unwrap_or(0);
        let terminal_picker = terminal()
            || (pick.is_some() && io::stdin().is_terminal() && io::stderr().is_terminal());
        let frozen = pick.is_some() && split > 0 && terminal_picker && !json;
        let mut before = request.clone();
        before.request_id = format!(
            "{}-pick-{}",
            request.request_id,
            if frozen { "prefix" } else { "listing" }
        );
        before.arguments["steps"] = if frozen {
            json!(
                parsed.steps[..split]
                    .iter()
                    .map(|step| &step.step)
                    .collect::<Vec<_>>()
            )
        } else {
            json!([])
        };
        before.arguments["return_selection"] = json!(frozen);
        if needs_choice {
            if parsed.steps[0].verb == "resume" {
                before.arguments["steps"] = json!([parsed.steps[0].step]);
            } else {
                before.arguments["selection"] = json!(format!(
                    "query:{}",
                    crate::protocol::steps::usual_read_selection(
                        parsed.steps[0].step["follow"] == true
                    )
                ));
            }
        }
        let selection = before.arguments["selection"]
            .as_str()
            .unwrap_or(if needs_choice {
                "unfinished"
            } else {
                "references"
            })
            .to_owned();
        let failed = |error: &command_surface::Failure| {
            Break(super::fail_with(client.output, json, error, &[]))
        };
        let (choices, resume_next) = if frozen {
            let streamed = parsed.steps[..split].iter().any(streams);
            let code = if streamed {
                super::write_out::line_stream(client, &before, parsed, output_state)
            } else {
                let answer = match output_state
                    .connection
                    .call(&daemon, &before)
                    .map_err(client_failure)
                {
                    Ok(answer) => answer,
                    Err(error) => return failed(&error),
                };
                // A line that ended in a failed step still prints the
                // reports of the steps before it.
                if matches!(answer.outcome, Outcome::Error(_)) {
                    return Break(super::fail_answer(client.output, json, &answer));
                }
                let line = match decoded(&answer) {
                    Ok(line) => line,
                    Err(error) => return failed(&error),
                };
                output(parsed, &line, &answer, client, output_state)
            };
            if output_state.failed.is_some() || !matches!(code, 0 | 1 | 5) {
                for step in &parsed.steps[split..] {
                    eprintln!("{} not run", step.verb);
                }
                return Break(ExitCode::from(code));
            }
            let Some(population) = output_state.population.take() else {
                return Break(super::fail(
                    client.output,
                    json,
                    Code::DaemonProtocolMismatch,
                    "the line omitted its requested population",
                ));
            };
            if let Some(error) = population.outcome.failure() {
                return failed(error);
            }
            match population
                .value()
                .ok_or_else(|| crate::protocol::protocol_mismatch("rows", "missing population"))
                .and_then(query_candidates)
            {
                Ok(page) => (page, None),
                Err(error) => return failed(&error),
            }
        } else {
            let first = match call(&daemon, &before) {
                Ok(answer) => answer,
                Err(error) => return failed(&error),
            };
            match candidates(&first) {
                Ok(page) => page,
                Err(error) => return failed(&error),
            }
        };
        let one = choices.rows.len() == 1 && choices.next.is_none();
        if (!terminal_picker || json) && !(needs_choice && one) {
            let mut refusal = Refusal::new(
                Code::Ambiguous,
                "choose references from the listing; this action needs a terminal picker",
            );
            refusal.candidates = choices
                .rows
                .iter()
                .take(if resume_candidates {
                    choices.rows.len()
                } else {
                    5
                })
                .map(|row| {
                    let line = shell_line(&[
                        row.reference.clone(),
                        parsed
                            .steps
                            .get(split + usize::from(pick.is_some()))
                            .map_or("read", |s| s.verb)
                            .into(),
                    ]);
                    if resume_candidates {
                        format!("{line}\n    {}", row.description)
                    } else {
                        line
                    }
                })
                .collect();
            if let Some(next) = &resume_next {
                refusal
                    .candidates
                    .push(crate::protocol::person_line(&next.request));
            }
            if needs_choice && !resume_candidates {
                refusal.candidates.extend([
                    "polylogue latest read".into(),
                    "polylogue SESSION read".into(),
                ]);
            }
            return Break(self::refusal(refusal, client, json));
        }
        let chosen = if one {
            vec![choices.rows[0].reference.clone()]
        } else {
            if let Some(next) = resume_next {
                before.arguments["steps"] = next.request.arguments["steps"].clone();
                before.arguments["steps"][0]
                    .as_object_mut()
                    .expect("resume arguments")
                    .remove("cursor");
            }
            let source = Arc::new(Source {
                archive: client.archive.clone(),
                paths: client.paths.clone(),
                shown_at: client.clock.now().as_millisecond(),
                selection: selection.clone(),
                request: before.clone(),
                frozen: frozen.then(|| choices.rows.clone()),
            });
            let selection = if frozen {
                picker::Selection::Ambiguous {
                    selection,
                    candidates: choices.rows,
                }
            } else {
                picker::Selection::Query(selection)
            };
            let options = picker::Options {
                selection,
                enter: parsed.steps[split + usize::from(pick.is_some())..]
                    .iter()
                    .map(|s| s.verb)
                    .collect::<Vec<_>>()
                    .join(" "),
                multiple: parsed
                    .steps
                    .first()
                    .is_none_or(|step| step.verb != "resume"),
            };
            match picker::open(source, options) {
                Ok(picker::Choice::Selected(references)) => references,
                Ok(picker::Choice::Empty) => {
                    let answer =
                        Answer::empty(Value::Null).with_note("no rows match the selection");
                    return Break(super::fail_answer(client.output, json, &answer));
                }
                Ok(picker::Choice::Cancelled) => {
                    return Break(ExitCode::from(if output_state.exit_code() == 5 {
                        5
                    } else {
                        0
                    }));
                }
                Err(error) => return failed(&error.error),
            }
        };
        let after = split + usize::from(pick.is_some());
        if after == parsed.steps.len() {
            for reference in chosen {
                println!("{reference}");
            }
            return Break(ExitCode::SUCCESS);
        }
        if resume_candidates && after == 0 {
            let step = parsed.steps[0]
                .step
                .as_object_mut()
                .expect("resume arguments");
            for option in ["cwd", "for", "page_size", "cursor"] {
                step.remove(option);
            }
        }
        request.arguments["selection"] = Value::Null;
        request.arguments["references"] = json!(chosen);
        request.arguments["steps"] = json!(
            parsed.steps[after..]
                .iter()
                .map(|step| &step.step)
                .collect::<Vec<_>>()
        );
        parsed.steps.drain(..after);
        output_state.offset = 0;
        output_state.connection = Default::default();
        request.request_id = format!("{}-pick-suffix", request.request_id);
    }
    Continue(())
}

/// Sends the line and delivers its replies: an attachment's bytes, a
/// streamed read, or one answer printed step by step.
fn deliver(
    parsed: &ParsedLine,
    request: &RunnableRequest,
    client: &crate::config::Client,
    output_state: &mut OutputState,
) -> ExitCode {
    let json = parsed.line.json;
    let daemon = crate::client::Address::of(&client.paths, &client.archive);
    if !parsed.line.dry_run
        && !parsed.line.explain
        && super::attachment::reads_attachment(request)
        && let Some(destination) = parsed
            .steps
            .first()
            .and_then(|step| step.to.as_ref())
            .filter(|destination| **destination != Destination::Stdout)
    {
        return match destination {
            Destination::File(path) => super::attachment::write_to(client, request, path, json),
            _ => super::fail(
                client.output,
                json,
                Code::BadRequest,
                "an attachment's bytes are written to a file: read --to FILE",
            ),
        };
    }
    if parsed
        .steps
        .iter()
        .any(|step| streams(step) || (step.verb == "read" && step.step["follow"] == true))
        && !parsed.line.dry_run
        && !parsed.line.explain
    {
        return ExitCode::from(super::write_out::line_stream(
            client,
            request,
            parsed,
            output_state,
        ));
    }
    let answer = match output_state
        .connection
        .call(&daemon, request)
        .map_err(client_failure)
    {
        // The grammar part of `--explain` was printed without the daemon.
        Ok(answer)
            if parsed.line.explain
                && !json
                && answer.failure().is_some_and(|failure| {
                    failure.code.as_deref() == Some(Code::NotRunning.as_str())
                }) =>
        {
            let why = answer
                .failure()
                .map_or("", |failure| failure.message.as_str());
            eprintln!(
                "note: the daemon does not answer ({why}), so the selection is not read back and the steps' effects are not shown"
            );
            return ExitCode::SUCCESS;
        }
        Ok(answer) => answer,
        Err(error) => return super::fail_with(client.output, json, &error, &[]),
    };
    if json {
        let mut stdout = io::stdout().lock();
        if let Err(error) = writeln!(
            stdout,
            "{}",
            polylogue_render::terminal::json(
                &serde_json::to_value(&answer).expect("answer serializes"),
                false
            )
        )
        .and_then(|()| stdout.flush())
        {
            return super::fail(client.output, false, Code::ReadOutput, &error.to_string());
        }
        if client.output.stdout_terminal && answer.value().is_some() {
            output_state
                .connection
                .displayed(crate::protocol::wire::Displayed::Answer);
        }
        return ExitCode::from(failed_code(&answer).unwrap_or_else(|| answer.exit_code()));
    }
    // A line that ended in a failed step (`ErrorAfter`) prints the reports
    // of the steps before it, then exits with the step's code.
    if matches!(answer.outcome, Outcome::Error(_)) {
        return super::fail_answer(client.output, json, &answer);
    }
    let line = match decoded(&answer) {
        Ok(line) => line,
        Err(error) => return super::fail_with(client.output, json, &error, &[]),
    };
    ExitCode::from(output(parsed, &line, &answer, client, output_state))
}
fn failed_code(answer: &Answer<Value>) -> Option<u8> {
    let line = decoded(answer).ok()?;
    Some(line.failed_step()?.kind.exit_code())
}
fn output(
    parsed: &ParsedLine,
    line: &LineAnswer,
    answer: &Answer<Value>,
    client: &crate::config::Client,
    state: &mut OutputState,
) -> u8 {
    state.accept(answer);
    let offset = state.offset;
    match line {
        LineAnswer::Listing(found) => {
            if let crate::protocol::query::Answer::Rows(rows) = found.as_ref() {
                remember(
                    client,
                    parsed
                        .selection
                        .as_ref()
                        .and_then(|selection| match selection {
                            SelectionWord::Text(text) => Some(text.as_str()),
                            _ => None,
                        })
                        .unwrap_or("references"),
                    rows,
                );
            }
            if let Err(error) = text_output(
                &super::print::query(found, super::style(client.output)),
                parsed.listing.to.as_ref(),
                client,
            ) {
                super::fail_with(client.output, false, &error, &[]);
                return *state.failed.get_or_insert(error.kind.exit_code());
            }
        }
        LineAnswer::Explained(explanation) => {
            print!("{}", explained(explanation, super::style(client.output)));
        }
        LineAnswer::Steps(steps) => {
            if let Some(population) = steps
                .resolved
                .as_ref()
                .and_then(|resolved| resolved.population.as_ref())
            {
                state.population = Some(population.clone());
            }
            let mut failed = None;
            let mut resume_plans = Vec::new();
            for (relative, report) in steps.steps.iter().enumerate() {
                let index = offset + relative;
                match &report.outcome {
                    StepOutcome::Failed { error } => {
                        super::fail_with(client.output, false, error, &[]);
                        failed.get_or_insert(*state.failed.get_or_insert(error.kind.exit_code()));
                    }
                    StepOutcome::NotRun => eprintln!("{} not run", report.verb),
                    StepOutcome::WouldDo { would, refusal } => {
                        println!("{}", polylogue_render::terminal::escape(would));
                        if let Some(error) = refusal {
                            super::fail_with(client.output, false, error, &[]);
                        }
                    }
                    StepOutcome::Done { reply, undo: lines } => {
                        state.undo.extend(lines.iter().cloned());
                        let to = parsed.steps.get(index).and_then(|step| step.to.as_ref());
                        let result = match reply {
                            StepAnswer::Read(page) => super::write_out::line_page(
                                client,
                                page,
                                (state.connection.clone(), index),
                                index + 1 == parsed.steps.len(),
                                to,
                                parsed
                                    .steps
                                    .get(index)
                                    .and_then(|step| step.step["format"].as_str()),
                            ),
                            StepAnswer::Streamed(_) | StepAnswer::Followed(_) => Ok(()),
                            StepAnswer::Attachment(page) => text_output(
                                &super::print::json(page, super::style(client.output)),
                                to,
                                client,
                            ),
                            StepAnswer::Brief(brief) => text_output(
                                &super::print::brief(brief, super::style(client.output)),
                                to,
                                client,
                            ),
                            StepAnswer::Resume(resume) => {
                                if terminal()
                                    && !parsed.line.dry_run
                                    && let crate::protocol::resume::Answer::Plan(plan) =
                                        resume.as_ref()
                                {
                                    resume_plans.push(plan);
                                }
                                print!(
                                    "{}",
                                    super::print::resume(resume, super::style(client.output))
                                );
                                Ok(())
                            }
                            StepAnswer::Saved(report) => {
                                eprint!(
                                    "{}",
                                    super::print::saved(report, super::style(client.output))
                                );
                                Ok(())
                            }
                            other => {
                                eprintln!(
                                    "{}",
                                    super::print::json(other, super::style(client.output))
                                );
                                Ok(())
                            }
                        };
                        if let Err(error) = result {
                            super::fail_with(client.output, false, &error, &[]);
                            failed
                                .get_or_insert(*state.failed.get_or_insert(error.kind.exit_code()));
                        }
                    }
                }
            }
            state.offset += steps.steps.len();
            state.flush_undo();
            if let Some(code) = failed {
                return code;
            }
            let count = resume_plans.len();
            for (index, plan) in resume_plans.into_iter().enumerate() {
                let code = super::run_plan(plan, client.output, index + 1 == count);
                if code != 0 {
                    return code;
                }
            }
        }
    }
    super::notes(
        &crate::protocol::notes(answer).cloned().collect::<Vec<_>>(),
        client.output,
    );
    state.exit_code()
}
fn text_output(
    text: &str,
    to: Option<&Destination>,
    client: &crate::config::Client,
) -> Result<(), command_surface::Failure> {
    match to {
        Some(Destination::File(path)) => {
            let mut file = super::staged_file::StagedFile::new(path)
                .map_err(|error| crate::protocol::failure(Code::Io, error.to_string()))?;
            file.write_all(text.as_bytes())
                .and_then(|()| file.commit().map(|_| ()))
        }
        Some(Destination::Dir(_)) => {
            return Err(crate::protocol::failure(
                Code::BadRequest,
                "a text reply needs a file destination",
            ));
        }
        Some(Destination::Pager) => through_pager(text, client),
        // On a terminal, output longer than the screen goes to the pager.
        None if client.output.stdout_terminal && longer_than_screen(text) => {
            through_pager(text, client)
        }
        _ => io::stdout().write_all(text.as_bytes()),
    }
    .map_err(|error| crate::protocol::failure(Code::Io, error.to_string()))
}

/// Writes `text` into the pager and waits for the reader to leave it.
fn through_pager(text: &str, client: &crate::config::Client) -> io::Result<()> {
    let (mut pager, mut input) = super::write_out::start_pager(client)?;
    // A pager closed before the end has shown what its reader wanted.
    match input.write_all(text.as_bytes()) {
        Err(error) if error.kind() != io::ErrorKind::BrokenPipe => return Err(error),
        _ => {}
    }
    drop(input);
    pager.wait().map(drop)
}

/// Whether `text` has more lines than the terminal shows at once.
fn longer_than_screen(text: &str) -> bool {
    let rows = crossterm::terminal::size().map_or(24, |(_, rows)| usize::from(rows.max(1)));
    text.lines().count() >= rows
}
fn remember(client: &crate::config::Client, selection: &str, rows: &crate::protocol::query::Rows) {
    let native = rows.references.as_deref().unwrap_or_default();
    let shown = crate::row_numbers::ShownRows {
        selection: selection.into(),
        shown_at: client.clock.now().as_millisecond(),
        rows: rows
            .rows
            .iter()
            .zip(native)
            .map(|(value, reference)| {
                let hits = value
                    .get("snippet")
                    .and_then(|snippet| snippet["message"].as_str())
                    .and_then(|message| polylogue_model::MessageId::parse(message).ok())
                    .map(|message| vec![polylogue_model::Reference::Message(message).to_string()])
                    .unwrap_or_default();
                crate::row_numbers::Row {
                    reference: reference.to_string(),
                    hits,
                    title: value
                        .get("title")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                }
            })
            .collect(),
    };
    crate::row_numbers::remember_listing(&client.paths, &client.archive, &shown);
}
fn candidates(
    answer: &Answer<Value>,
) -> Result<(picker::Page, Option<polylogue_model::read::ReadyCall>), command_surface::Failure> {
    let line = decoded(answer)?;
    if let Some(error) = line.failed_step() {
        return Err(error.clone());
    }
    match line {
        LineAnswer::Listing(found) => query_candidates(&found).map(|page| (page, None)),
        LineAnswer::Steps(steps) => {
            if let Some(error) = answer.failure() {
                return Err(error.clone());
            }
            for report in steps.steps {
                if let StepOutcome::Done {
                    reply: StepAnswer::Resume(resume),
                    ..
                } = report.outcome
                    && let crate::protocol::resume::Answer::Sessions(page) = *resume
                {
                    let next = page.next.as_ref().and_then(|next| {
                        next.request.arguments["steps"][0]["cursor"]
                            .as_str()
                            .map(str::to_owned)
                    });
                    return Ok((
                        picker::Page {
                            count: None,
                            next,
                            rows: page
                                .sessions
                                .iter()
                                .map(|value| picker::Candidate {
                                    reference: format!("session:{}", value.session.id),
                                    title: value.session.title.clone().unwrap_or_default(),
                                    first_prompt: String::new(),
                                    repository: String::new(),
                                    description: value.reasons.join("; "),
                                })
                                .collect(),
                        },
                        page.next,
                    ));
                }
            }
            Err(crate::protocol::failure(
                Code::BadRequest,
                "picker needs a listing",
            ))
        }
        _ => Err(crate::protocol::failure(
            Code::BadRequest,
            "picker needs a listing",
        )),
    }
}
fn query_candidates(
    found: &crate::protocol::query::Answer,
) -> Result<picker::Page, command_surface::Failure> {
    let crate::protocol::query::Answer::Rows(rows) = found else {
        return Err(crate::protocol::failure(
            Code::BadRequest,
            "pick needs native rows",
        ));
    };
    let references = rows.references.as_ref().ok_or_else(|| {
        crate::protocol::failure(Code::BadRequest, "pick needs rows with native identities")
    })?;
    if references.len() != rows.rows.len() {
        return Err(crate::protocol::protocol_mismatch(
            "rows",
            "row identities differ from the table",
        ));
    }
    Ok(picker::Page {
        count: rows.count,
        next: rows.next.clone(),
        rows: rows
            .rows
            .iter()
            .zip(references)
            .map(|(value, reference)| {
                let text = |name: &str| {
                    value
                        .get(name)
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned()
                };
                picker::Candidate {
                    reference: reference.to_string(),
                    title: text("title"),
                    first_prompt: text("first_prompt"),
                    repository: text("repo"),
                    description: text("description"),
                }
            })
            .collect(),
    })
}

struct Source {
    archive: std::path::PathBuf,
    paths: crate::config::Paths,
    shown_at: i64,
    selection: String,
    request: RunnableRequest,
    frozen: Option<Vec<picker::Candidate>>,
}
impl picker::Source for Source {
    async fn page(&self, request: picker::PageRequest) -> picker::Result<picker::Page> {
        if let Some(rows) = &self.frozen {
            if request.selection != self.selection {
                return Err(crate::daemon::Failure::bad_request(
                    "earlier steps fixed this population; use fuzzy mode to choose within it",
                ));
            }
            let mut fuzzy = request.clone();
            fuzzy.fuzzy.get_or_insert_default();
            return picker::fuzzy_page(rows.iter().cloned(), &fuzzy, picker::CANDIDATE_PAGE);
        }
        let mut call = self.request.clone();
        call.request_id = polylogue_store::user_writes::new_request_id();
        let resume =
            request.selection == self.selection && call.arguments["steps"][0]["verb"] == "resume";
        if !resume {
            call.arguments["steps"] = json!([]);
        }
        if request.selection != self.selection {
            call.arguments["selection"] = json!(request.selection);
            call.arguments["references"] = json!([]);
        }
        let daemon = crate::client::Address::of(&self.paths, &self.archive);
        if request.fuzzy.is_none() || (resume && request.fuzzy.as_deref() == Some("")) {
            if resume {
                call.arguments["steps"][0]["cursor"] = json!(request.cursor);
            } else {
                call.cursor = request.cursor;
            }
            let answer = picker_call(&daemon, &call).await?;
            return candidates(&answer)
                .map(|(page, _)| page)
                .map_err(crate::daemon::Failure::from);
        }
        let mut matched = picker::FuzzyRows::new(&request, picker::CANDIDATE_PAGE)?;
        loop {
            let answer = picker_call(&daemon, &call).await?;
            let (page, next) = candidates(&answer).map_err(crate::daemon::Failure::from)?;
            matched.extend(page.rows);
            if let Some(next) = next {
                call = next.request;
            } else if page.next.is_some() {
                call.cursor = page.next;
            } else {
                break;
            }
        }
        matched.finish()
    }
    async fn preview(&self, request: picker::PreviewRequest) -> picker::Result<String> {
        let mut call = command_surface::RunnableRequest::new(
            "rows",
            json!({"selection": request.reference, "steps": [{"verb":"read", "view":"overview", "budget":u64::from(request.width) * 4}]}),
            polylogue_store::user_writes::new_request_id(),
        );
        call.deadline = command_surface::Deadline::Milliseconds(
            u64::try_from(request.deadline.as_millis()).unwrap_or(u64::MAX),
        );
        let answer = picker_call(
            &crate::client::Address::of(&self.paths, &self.archive),
            &call,
        )
        .await?;
        match decoded(&answer).map_err(crate::daemon::Failure::from)? {
            LineAnswer::Steps(steps) => Ok(super::print::line(
                &LineAnswer::Steps(steps),
                command_surface::TextStyle::Plain,
            )),
            _ => Err(crate::daemon::Failure::from(
                crate::protocol::protocol_mismatch("rows", "preview returned no step reports"),
            )),
        }
    }
    fn act(&self, action: picker::Action, references: &[String]) -> picker::Result<()> {
        let not_built = match action {
            picker::Action::Enter => return Ok(()),
            picker::Action::Read => None,
            picker::Action::Browser => Some("pick Ctrl-o (open in the browser)"),
            picker::Action::Copy => Some("pick Ctrl-y (copy the reference)"),
        };
        if let Some(what) = not_built {
            return Err(crate::protocol::not_built(what, "terminal.md#the-picker").into());
        }
        let call = command_surface::RunnableRequest::new(
            "rows",
            json!({"references":references,"steps":[{"verb":"read"}]}),
            polylogue_store::user_writes::new_request_id(),
        );
        let answer = self::call(
            &crate::client::Address::of(&self.paths, &self.archive),
            &call,
        )
        .map_err(crate::daemon::Failure::from)?;
        print!(
            "{}",
            super::print::line(
                &decoded(&answer).map_err(crate::daemon::Failure::from)?,
                command_surface::TextStyle::Plain
            )
        );
        Ok(())
    }
    fn shown(&self, selection: &str, rows: &[picker::Candidate]) -> picker::Result<()> {
        crate::row_numbers::remember_listing(
            &self.paths,
            &self.archive,
            &crate::row_numbers::ShownRows {
                selection: selection.into(),
                shown_at: self.shown_at,
                rows: rows
                    .iter()
                    .map(|row| crate::row_numbers::Row {
                        reference: row.reference.clone(),
                        hits: vec![],
                        title: (!row.title.is_empty()).then(|| row.title.clone()),
                    })
                    .collect(),
            },
        );
        Ok(())
    }
}

/// Render one ordered stream batch at its declared step positions.
pub(crate) fn stream_steps(
    data: &str,
    parsed: &ParsedLine,
    client: &crate::config::Client,
    state: &mut OutputState,
) -> io::Result<std::ops::ControlFlow<u8, u8>> {
    let answer: Answer<Value> = serde_json::from_str(data).map_err(io::Error::other)?;
    let line = decoded(&answer).map_err(|error| io::Error::other(error.message))?;
    if !matches!(line, LineAnswer::Steps(_)) {
        return Err(io::Error::other("a steps event must contain step reports"));
    }
    let code = failed_code(&answer).unwrap_or_else(|| answer.exit_code());
    // What delivering the steps' output here ended with: a failed
    // delivery or a resumed harness's own status stops the line.
    let delivered = if parsed.line.json {
        println!(
            "{}",
            polylogue_render::terminal::json(
                &serde_json::to_value(&answer).map_err(io::Error::other)?,
                false
            )
        );
        state.accept(&answer);
        if let LineAnswer::Steps(steps) = &line {
            state.offset += steps.steps.len();
        }
        None
    } else {
        Some(output(parsed, &line, &answer, client, state))
            .filter(|code| !matches!(code, 0 | 1 | 5))
    };
    Ok(
        if let Some(code) = failed_code(&answer).or(state.failed).or(delivered) {
            std::ops::ControlFlow::Break(code)
        } else {
            std::ops::ControlFlow::Continue(if code == 5 { 5 } else { 0 })
        },
    )
}
