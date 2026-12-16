//! Runs the same rows request as the other surfaces and delivers each reply in order.
mod editor;
use super::{line::*, picker};
use crate::protocol::line::{LineAnswer, StepAnswer, StepOutcome};
use command_surface::{Answer, Outcome, RunnableRequest};
use polylogue_model::Code;
use serde::Deserialize;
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
    pub(crate) local_exit: Option<u8>,
    pub(crate) spool: Option<picker::Spool>,
}
impl Default for OutputState {
    fn default() -> Self {
        Self {
            offset: 0,
            connection: Default::default(),
            undo: vec![],
            outcome: Outcome::Empty(()),
            local_exit: None,
            spool: None,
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
        if let Some(code) = self.local_exit {
            return code;
        }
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
        // No selection would mean the usual rows, which `-` did not ask for.
        Some(SelectionWord::References(references)) if references.is_empty() => {
            return Err(Refusal::new(
                Code::BadRequest,
                "standard input names no references",
            ));
        }
        Some(SelectionWord::References(references)) => (None, references.clone()),
        None => (None, vec![]),
    };
    let rows = crate::protocol::line::Rows {
        selection,
        references,
        steps: vec![],
        page_size: parsed.listing.page_size,
        fields: parsed.listing.fields.clone(),
        wait: parsed.line.wait.clone(),
        all: parsed.line.all,
        dry_run: parsed.line.dry_run,
        explain: parsed.line.explain,
        why: parsed.listing.why,
        picked: None,
    };
    let mut arguments = serde_json::to_value(rows)
        .map_err(|error| Refusal::new(Code::BadRequest, error.to_string()))?;
    // The parser validated these steps. Retain omitted options on retries
    // rather than serializing defaults such as the read view.
    if !parsed.steps.is_empty() {
        arguments["steps"] =
            Value::Array(parsed.steps.iter().map(|step| step.step.clone()).collect());
    }
    let bad = |error: command_surface::Failure| Refusal::new(Code::BadRequest, error.message);
    Ok(RunnableRequest {
        operation: "rows".into(),
        arguments,
        request_id: parsed
            .line
            .request_id
            .clone()
            .unwrap_or_else(polylogue_store::user_writes::new_request_id),
        deadline: parsed
            .line
            .deadline
            .as_deref()
            .map(str::parse)
            .transpose()
            .map_err(bad)?
            .unwrap_or_default(),
        budget_tokens: parsed
            .listing
            .budget
            .as_deref()
            .map(str::parse)
            .transpose()
            .map_err(bad)?
            .unwrap_or_default(),
        cursor: parsed.listing.cursor.clone(),
        fresh: parsed.line.fresh,
        format: if parsed.line.json {
            command_surface::Format::Json
        } else {
            command_surface::Format::Text
        },
    })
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
    struct Cancel(Arc<crate::client::Connection>);
    impl Drop for Cancel {
        fn drop(&mut self) {
            self.0.hang_up();
        }
    }
    let cancel = Cancel(Arc::default());
    let connection = cancel.0.clone();
    tokio::task::spawn_blocking(move || connection.call(&daemon, &request))
        .await
        .map_err(crate::daemon::Failure::internal)?
        .map_err(client_failure)
        .map_err(crate::daemon::Failure::from)
}

/// The line answer, when the answer carries one: a line that ended in a
/// failed step (`ErrorAfter`) still carries the reports of the steps that
/// completed, which are printed before the failure decides the exit.
pub(crate) fn decoded(answer: &Answer<Value>) -> Result<LineAnswer, command_surface::Failure> {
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
    if terminal()
        && !json
        && !parsed.line.dry_run
        && !parsed.line.explain
        && matches!(parsed.steps.as_slice(), [step] if step.opens_editor)
    {
        return match editor::run(request, client) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => super::fail(client.output, false, Code::BadRequest, &error),
        };
    }
    let mut output_state = OutputState::default();
    if let std::ops::ControlFlow::Break(exit) =
        choose_in_picker(&mut parsed, &mut request, client, &mut output_state)
    {
        return exit;
    }
    deliver(
        &Delivery::words(&request, &parsed),
        None,
        client,
        &mut output_state,
    )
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
        let failed = |error: &command_surface::Failure| {
            Break(super::fail_with(client.output, json, error, &[]))
        };
        let durable = if pick.is_some() && terminal_picker && !json {
            match crate::protocol::line::Rows::deserialize(&request.arguments) {
                Ok(rows) => rows.access() > crate::commands::ToolAccess::Read,
                Err(error) => return failed(&crate::protocol::protocol_mismatch("rows", error)),
            }
        } else {
            false
        };
        let frozen = durable
            || (pick.is_some()
                && (split > 0 || matches!(parsed.selection, Some(SelectionWord::References(_))))
                && terminal_picker
                && !json);
        let mut before = request.clone();
        before.request_id = format!(
            "{}-pick-{}",
            request.request_id,
            if frozen { "prefix" } else { "listing" }
        );
        // The daemon accepts the whole intent, including any effects after
        // the picker, but stops execution at the choice boundary.
        if !frozen {
            before.arguments["steps"] = json!([]);
        }
        if needs_choice {
            if parsed.steps[0].verb == "resume" {
                let mut step = match crate::protocol::line::Step::deserialize(&parsed.steps[0].step)
                {
                    Ok(crate::protocol::line::Step::Resume(step)) => step,
                    _ => {
                        return failed(&crate::protocol::protocol_mismatch(
                            "rows",
                            "invalid resume step",
                        ));
                    }
                };
                let listing = step.take_listing();
                before.arguments["steps"] = json!([crate::protocol::line::Step::Resume(listing)]);
                parsed.steps[0].step = json!(crate::protocol::line::Step::Resume(step));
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
        let directory = client.paths.runtime_dir(&client.archive);
        let mut choices = if frozen {
            output_state.spool = Some(match picker::Spool::new(&directory) {
                Ok(spool) => spool,
                Err(error) => return failed(&client_failure(error)),
            });
            let delivery = Delivery::words(&before, parsed);
            let code = super::write_out::line_stream(client, &delivery, output_state);
            if output_state.local_exit.is_some()
                || output_state.outcome.failure().is_some()
                || !matches!(code, 0 | 1 | 5)
            {
                for step in &parsed.steps[split..] {
                    eprintln!("{} not run", step.verb);
                }
                return Break(ExitCode::from(code));
            }
            output_state.connection = Arc::default();
            let request = picker::PageRequest {
                selection: selection.clone(),
                fuzzy: Some(String::new()),
                cursor: None,
            };
            match output_state
                .spool
                .as_mut()
                .expect("picker spool")
                .page(&request, || false)
            {
                Ok(page) => page,
                Err(error) => return failed(&error.error),
            }
        } else {
            match call(&daemon, &before).and_then(|answer| candidates(&answer, 0)) {
                Ok(page) => page,
                Err(error) => return failed(&error),
            }
        };
        while choices.rows.is_empty() {
            let Some(picker::Cursor::Call(next, offset)) = &choices.next else {
                break;
            };
            let incomplete = choices.incomplete;
            choices = match call(&daemon, &next.request)
                .and_then(|answer| candidates(&answer, *offset))
            {
                Ok(page) => page,
                Err(error) => return failed(&error),
            };
            choices.incomplete |= incomplete;
        }
        let one = choices.singleton();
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
                    let mut suggested = request.clone();
                    suggested.cursor = None;
                    suggested.arguments["selection"] = json!(row.reference);
                    suggested
                        .arguments
                        .as_object_mut()
                        .expect("rows arguments")
                        .remove("references");
                    let after = split + usize::from(pick.is_some());
                    suggested.arguments["steps"] = json!(
                        parsed.steps[after..]
                            .iter()
                            .map(|step| &step.step)
                            .collect::<Vec<_>>()
                    );
                    let line = crate::protocol::person_line(&suggested);
                    if resume_candidates {
                        format!("{line}\n    {}", row.description)
                    } else {
                        line
                    }
                })
                .collect();
            if let Some(picker::Cursor::Call(next, _)) = &choices.next {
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
            vec![(choices.rows[0].ordinal, choices.rows[0].reference.clone())]
        } else {
            let source = Arc::new(Source {
                client: client.clone(),
                selection: selection.clone(),
                request: before.clone(),
                frozen,
                spool: Arc::new(tokio::sync::Mutex::new(output_state.spool.take())),
                gather: Arc::default(),
            });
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
            match picker::open(source, options, choices) {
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
            let mut out = io::stdout().lock();
            let written = chosen
                .into_iter()
                .try_for_each(|(_, reference)| writeln!(out, "{reference}"))
                .and_then(|()| out.flush());
            if let Err(error) = written {
                return failed(&client_failure(error));
            }
            return Break(ExitCode::from(if output_state.exit_code() == 5 {
                5
            } else {
                0
            }));
        }
        output_state.spool = None;
        let (ordinals, references): (Vec<_>, Vec<_>) = chosen.into_iter().unzip();
        if durable {
            request.arguments["picked"] = json!(crate::protocol::line::Picked {
                line: before.request_id,
                ordinals
            });
        }
        request.cursor = None;
        request.arguments["selection"] = Value::Null;
        request.arguments["references"] = json!(references);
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

impl crate::protocol::steps::ResumeStep {
    /// Without a harness cwd scopes candidates. With one it belongs only
    /// to the destination, which is never part of candidate discovery.
    pub(crate) fn take_listing(&mut self) -> Self {
        Self {
            cwd: if self.harness.is_none() {
                self.cwd.take()
            } else {
                None
            },
            for_session: self.for_session.take(),
            page_size: self.page_size.take(),
            cursor: self.cursor.take(),
            ..Self::default()
        }
    }
}

/// Only the calling process knows local destinations. A ready request
/// already has its wire arguments and never needs a reconstructed command.
pub(crate) struct Delivery<'a> {
    pub request: &'a RunnableRequest,
    pub json: bool,
    pub steps: &'a [Value],
    local: &'a [ParsedStep],
    listing: Option<&'a Destination>,
    pub may_rank: bool,
    streaming: bool,
    explained_locally: bool,
}

impl<'a> Delivery<'a> {
    fn new(request: &'a RunnableRequest, json: bool, streaming: bool) -> Self {
        Self {
            request,
            json,
            streaming,
            steps: request.arguments["steps"]
                .as_array()
                .map_or(&[], Vec::as_slice),
            local: &[],
            listing: None,
            explained_locally: false,
            may_rank: request.arguments["selection"]
                .as_str()
                .is_none_or(|text| polylogue_model::Reference::parse(text).is_err())
                && request.arguments["references"]
                    .as_array()
                    .is_none_or(Vec::is_empty),
        }
    }

    pub(crate) fn words(request: &'a RunnableRequest, parsed: &'a ParsedLine) -> Self {
        let mut delivery = Self::new(request, parsed.line.json, false);
        delivery.local = &parsed.steps[..delivery.steps.len()];
        delivery.listing = parsed.listing.to.as_ref();
        delivery.explained_locally = parsed.line.explain;
        delivery.streaming = !parsed.line.explain
            && !parsed.line.dry_run
            && delivery
                .local
                .iter()
                .any(|step| streams(step) || step.follow);
        delivery.may_rank = !matches!(
            parsed.first,
            FirstWord::Nothing
                | FirstWord::Stdin
                | FirstWord::Command
                | FirstWord::Reference
                | FirstWord::RowNumbers
        );
        delivery
    }

    /// The journal can replay an accepted picker and its confirmed suffix.
    /// Follow and JSON events may already be visible outside a committed step.
    pub(super) fn reconnect(&self) -> bool {
        !self.json
            && (!self.request.arguments["picked"].is_null()
                || self.steps.iter().any(|step| step["verb"] == "pick"))
            && !self.steps.iter().any(|step| step["follow"] == true)
            && crate::protocol::line::Rows::deserialize(&self.request.arguments).is_ok_and(|rows| {
                !rows.dry_run && !rows.explain && rows.access() > crate::commands::ToolAccess::Read
            })
    }

    pub fn destination(&self, index: usize) -> Option<&Destination> {
        self.local.get(index)?.to.as_ref()
    }
}

pub(crate) fn ready(
    request: &RunnableRequest,
    rows: crate::protocol::line::Rows,
    json: bool,
    socket: Option<&std::path::Path>,
    client: &crate::config::Client,
) -> ExitCode {
    let streaming = crate::daemon::service::line::streams(&rows);
    deliver(
        &Delivery::new(request, json, streaming),
        socket,
        client,
        &mut OutputState::default(),
    )
}

pub(crate) fn write_json(answer: &Answer<Value>) -> io::Result<()> {
    let mut stdout = io::stdout().lock();
    writeln!(
        stdout,
        "{}",
        polylogue_render::terminal::json(
            &serde_json::to_value(answer).map_err(io::Error::other)?,
            false
        )
    )?;
    stdout.flush()
}

pub(super) fn lost_connection(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::ConnectionReset
            | io::ErrorKind::UnexpectedEof
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::BrokenPipe
    )
}

fn deliver(
    delivery: &Delivery<'_>,
    socket: Option<&std::path::Path>,
    client: &crate::config::Client,
    output_state: &mut OutputState,
) -> ExitCode {
    let json = delivery.json;
    let request = delivery.request;
    if !delivery.explained_locally
        && request.arguments["dry_run"] != true
        && super::attachment::reads_attachment(request)
        && let Some(destination) = delivery
            .destination(0)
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
    if delivery.streaming {
        return ExitCode::from(super::write_out::line_stream(
            client,
            delivery,
            output_state,
        ));
    }
    let send = |connection: &crate::client::Connection| {
        let exchange = crate::client::Exchange {
            connection: Some(connection),
            ..crate::client::Exchange::new(request)
        };
        match socket {
            Some(path) => crate::client::answer_with_deadline(exchange.call(path)),
            None => {
                exchange.call_ready(&crate::client::Address::of(&client.paths, &client.archive))
            }
        }
    };
    let mut result = send(&output_state.connection);
    if delivery.reconnect()
        && match &result {
            Ok(answer) => {
                answer.failure().and_then(|error| error.code.as_deref())
                    == Some(Code::NotRunning.as_str())
            }
            Err(error) => lost_connection(error),
        }
    {
        output_state.connection = Arc::default();
        result = send(&output_state.connection);
    }
    let answer = match result.map_err(client_failure) {
        // The grammar part of `--explain` was printed without the daemon.
        Ok(answer)
            if delivery.explained_locally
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
        if let Err(error) = write_json(&answer) {
            return super::fail(client.output, false, Code::ReadOutput, &error.to_string());
        }
        if client.output.stdout_terminal && answer.value().is_some() {
            output_state
                .connection
                .displayed(crate::protocol::wire::Displayed::Answer);
        }
        return ExitCode::from(answer.exit_code());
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
    ExitCode::from(output(delivery, &line, &answer, client, output_state))
}
pub(crate) fn output(
    delivery: &Delivery<'_>,
    line: &LineAnswer,
    answer: &Answer<Value>,
    client: &crate::config::Client,
    state: &mut OutputState,
) -> u8 {
    state.accept(answer);
    let offset = state.offset;
    match line {
        LineAnswer::Listing(found) => {
            let eligible = terminal()
                && !matches!(
                    delivery.listing,
                    Some(Destination::File(_) | Destination::Dir(_))
                );
            if eligible {
                crate::row_numbers::invalidate(&client.paths, &client.archive);
            }
            let text = super::print::query(found, super::style(client.output));
            let displayed = if eligible
                && (matches!(delivery.listing, Some(Destination::Pager))
                    || (delivery.listing.is_none() && longer_than_screen(&text)))
            {
                through_pager(&text, client).map_err(client_failure)
            } else {
                text_output(&text, delivery.listing, client).map(|()| true)
            };
            let displayed = match displayed {
                Ok(displayed) => displayed,
                Err(error) => {
                    super::fail_with(client.output, false, &error, &[]);
                    return *state.local_exit.get_or_insert(error.kind.exit_code());
                }
            };
            eprint!(
                "{}",
                super::print::paging(answer, client.output.stderr_color())
            );
            if eligible
                && displayed
                && let crate::protocol::query::Answer::Rows(rows) = found.as_ref()
            {
                remember(
                    client,
                    delivery.request.arguments["selection"]
                        .as_str()
                        .unwrap_or("references"),
                    rows,
                );
            }
        }
        LineAnswer::Explained(explanation) => {
            print!("{}", explained(explanation, super::style(client.output)));
        }
        LineAnswer::Steps(steps) => {
            let mut resume_plans = Vec::new();
            for (relative, report) in steps.steps.iter().enumerate() {
                let index = offset + relative;
                match &report.outcome {
                    StepOutcome::Failed { .. } => eprintln!(
                        "{} failed",
                        polylogue_render::terminal::escape(&report.verb)
                    ),
                    StepOutcome::NotRun => eprintln!(
                        "{} not run",
                        polylogue_render::terminal::escape(&report.verb)
                    ),
                    StepOutcome::WouldDo { would, refusal } => {
                        println!("{}", polylogue_render::terminal::escape(would));
                        if let Some(error) = refusal {
                            super::fail_with(client.output, false, error, &[]);
                        }
                    }
                    StepOutcome::Done { reply, undo: lines }
                    | StepOutcome::StoppedEarly {
                        reply, undo: lines, ..
                    } => {
                        state.undo.extend(lines.iter().cloned());
                        let to = delivery.destination(index);
                        let result = match reply {
                            StepAnswer::Read(page) => super::write_out::line_page(
                                client,
                                page,
                                state,
                                index,
                                index + 1 == delivery.steps.len(),
                                to,
                                delivery
                                    .steps
                                    .get(index)
                                    .and_then(|step| step["format"].as_str()),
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
                                    && delivery.request.arguments["dry_run"] != true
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
                                eprint!(
                                    "{}",
                                    super::print::step_reply(
                                        other,
                                        &report.verb,
                                        super::style(client.output),
                                        command_surface::Via::Cli,
                                    )
                                );
                                Ok(())
                            }
                        };
                        if let Err(error) = result {
                            super::fail_with(client.output, false, &error, &[]);
                            state.local_exit.get_or_insert(error.kind.exit_code());
                        }
                    }
                }
            }
            state.offset += steps.steps.len();
            state.flush_undo();
            if answer.is_error() {
                super::fail_answer(client.output, false, answer);
                return state.exit_code();
            }
            if let Some(code) = state.local_exit {
                return code;
            }
            let count = resume_plans.len();
            for (index, plan) in resume_plans.into_iter().enumerate() {
                let code = super::run_plan(plan, client.output, index + 1 == count);
                if code != 0 {
                    state.local_exit = Some(code);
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
        Some(Destination::Pager) => through_pager(text, client).map(drop),
        // On a terminal, output longer than the screen goes to the pager.
        None if client.output.stdout_terminal && longer_than_screen(text) => {
            through_pager(text, client).map(drop)
        }
        _ => {
            let mut output = io::stdout().lock();
            output
                .write_all(text.as_bytes())
                .and_then(|()| output.flush())
        }
    }
    .map_err(|error| crate::protocol::failure(Code::Io, error.to_string()))
}

/// Writes `text` into the pager and waits for the reader to leave it.
fn through_pager(text: &str, client: &crate::config::Client) -> io::Result<bool> {
    let (mut pager, mut input) = super::write_out::start_pager(client)?;
    let written = input.write_all(text.as_bytes());
    drop(input);
    let status = pager.wait()?;
    if !status.success() {
        return Err(io::Error::other(format!("pager exited with {status}")));
    }
    match written {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::BrokenPipe => Ok(false),
        Err(error) => Err(error),
    }
}

/// Whether `text` has more lines than the terminal shows at once.
fn longer_than_screen(text: &str) -> bool {
    let rows = crossterm::terminal::size().map_or(24, |(_, rows)| usize::from(rows.max(1)));
    text.lines().count() >= rows
}
fn remember(client: &crate::config::Client, selection: &str, rows: &crate::protocol::query::Rows) {
    let shown = crate::row_numbers::ShownRows {
        selection: selection.into(),
        shown_at: client.clock.now().as_millisecond(),
        rows: rows
            .rows
            .iter()
            .enumerate()
            .map(|(index, cells)| {
                let reference = rows.references.as_ref()?.get(index)?;
                Some(crate::row_numbers::Row {
                    reference: reference.to_string(),
                    hits: rows
                        .hits
                        .get(&index.to_string())
                        .map(ToString::to_string)
                        .into_iter()
                        .collect(),
                    title: cells
                        .get("title")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                })
            })
            .collect(),
    };
    crate::row_numbers::remember_listing(&client.paths, &client.archive, &shown);
}

fn candidates(
    answer: &Answer<Value>,
    offset: usize,
) -> Result<picker::Page, command_surface::Failure> {
    if let Some(error) = answer.failure() {
        return Err(error.clone());
    }
    let incomplete = matches!(answer.outcome, Outcome::Degraded { .. });
    match decoded(answer)? {
        LineAnswer::Listing(found) => {
            let rows = found.into_rows().map_err(|failure| failure.error)?;
            let references = rows.references.as_ref().ok_or_else(|| {
                crate::protocol::failure(Code::BadRequest, "pick needs rows with native identities")
            })?;
            let next = crate::protocol::query::paging::call(
                &answer.envelope.next,
                crate::protocol::query::paging::NEXT,
            )
            .map(|request| polylogue_model::read::ReadyCall {
                request: request.clone(),
            });
            if references.len() != rows.rows.len() || next.is_some() != rows.next.is_some() {
                return Err(crate::protocol::protocol_mismatch(
                    "rows",
                    "inconsistent picker page",
                ));
            }
            let offset = usize::try_from(rows.offset)
                .map_err(|e| crate::protocol::protocol_mismatch("rows", e))?;
            let end = offset + rows.rows.len();
            Ok(picker::Page {
                count: rows.count,
                incomplete: incomplete
                    || !rows.incomplete.is_empty()
                    || rows.count_exact == Some(false)
                    || (next.is_none() && rows.count.is_some_and(|n| n != end as u64)),
                next: next.map(|call| picker::Cursor::Call(Box::new(call), end)),
                rows: rows
                    .rows
                    .iter()
                    .enumerate()
                    .map(|(index, cells)| {
                        picker::Candidate::from_row(
                            offset + index,
                            &references[index],
                            rows.hits.get(&index.to_string()),
                            cells,
                        )
                    })
                    .collect(),
            })
        }
        LineAnswer::Steps(steps) => {
            for report in steps.steps {
                if let StepOutcome::Done {
                    reply: StepAnswer::Resume(resume),
                    ..
                } = report.outcome
                    && let crate::protocol::resume::Answer::Sessions(page) = *resume
                {
                    return Ok(picker::Page {
                        count: None,
                        incomplete,
                        next: page.next.map(|call| {
                            picker::Cursor::Call(Box::new(call), offset + page.sessions.len())
                        }),
                        rows: page
                            .sessions
                            .iter()
                            .enumerate()
                            .map(|(index, session)| {
                                picker::Candidate::resume(offset + index, session)
                            })
                            .collect(),
                    });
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

struct Source {
    client: crate::config::Client,
    selection: String,
    request: RunnableRequest,
    frozen: bool,
    spool: Arc<tokio::sync::Mutex<Option<picker::Spool>>>,
    gather: Arc<crate::client::Connection>,
}

impl Drop for Source {
    fn drop(&mut self) {
        self.gather.hang_up();
    }
}

impl picker::Source for Source {
    async fn page(&self, mut request: picker::PageRequest) -> picker::Result<picker::Page> {
        use crate::daemon::Failure;
        let daemon = crate::client::Address::of(&self.client.paths, &self.client.archive);
        if self.frozen {
            if request.selection != self.selection {
                return Err(Failure::bad_request(
                    "earlier steps fixed this population; use fuzzy mode to choose within it",
                ));
            }
            request.fuzzy.get_or_insert_default();
        }
        if self.frozen
            || request.fuzzy.as_ref().is_some_and(|text| !text.is_empty())
            || matches!(request.cursor, Some(picker::Cursor::File { .. }))
            || (request.fuzzy.is_some()
                && request.cursor.is_none()
                && self.spool.try_lock().is_ok_and(|slot| slot.is_some()))
        {
            let directory = self.client.paths.runtime_dir(&self.client.archive);
            let mut slot = self.spool.clone().lock_owned().await;
            let connection = self.gather.clone();
            let mut call = self.request.clone();
            let (send, receive) = tokio::sync::oneshot::channel();
            // The gather belongs to the picker. Dropping a superseded filter
            // cancels its scan without discarding the shared transfer.
            tokio::task::spawn_blocking(move || {
                let result = (|| {
                    if slot.is_none() {
                        call.cursor = None;
                        call.request_id = polylogue_store::user_writes::new_request_id();
                        call.arguments["steps"]
                            .as_array_mut()
                            .expect("picker input")
                            .push(json!({"verb":"pick"}));
                        let mut rows = picker::Spool::new(&directory).map_err(Failure::io)?;
                        let answer = crate::client::Exchange {
                            connection: Some(&connection),
                            ..crate::client::Exchange::new(&call)
                        }
                        .stream(&daemon, |event| {
                            if event.event != "candidate" {
                                return Err(io::Error::other("unexpected picker event"));
                            }
                            rows.append(&event.data)?;
                            Ok(false)
                        })
                        .map_err(Failure::io)?
                        .ok_or_else(|| Failure::internal("picker transfer ended early"))?;
                        if let Some(error) = answer.failure() {
                            return Err(Failure::from(error.clone()));
                        }
                        if matches!(answer.outcome, Outcome::Degraded { .. }) {
                            return Err(Failure::not_yet_available("incomplete picker transfer"));
                        }
                        let LineAnswer::Steps(steps) = decoded(&answer).map_err(Failure::from)?
                        else {
                            return Err(Failure::internal("missing picker footer"));
                        };
                        rows.confirm(steps.resolved.map(|summary| summary.count))
                            .map_err(Failure::io)?;
                        connection.hang_up();
                        *slot = Some(rows);
                    }
                    slot.as_mut()
                        .expect("confirmed picker transfer")
                        .page(&request, || send.is_closed())
                })();
                // Closing the picker cancels a page still being fetched.
                send.send(result).ok();
            });
            return receive.await.map_err(Failure::internal)?;
        }
        let (mut call, mut offset) = match request.cursor {
            Some(picker::Cursor::Call(next, offset)) => (next.request, offset),
            Some(picker::Cursor::Rank(_) | picker::Cursor::File { .. }) => {
                return Err(Failure::bad_request("expected a listing call"));
            }
            None => {
                let mut call = self.request.clone();
                if request.fuzzy.is_none() && request.selection != self.selection {
                    call.cursor = None;
                    call.request_id = polylogue_store::user_writes::new_request_id();
                    call.arguments["steps"] = json!([]);
                    call.arguments["selection"] = json!(request.selection);
                    call.arguments["references"] = json!([]);
                }
                (call, 0)
            }
        };
        loop {
            let answer = picker_call(&daemon, &call).await?;
            let page = candidates(&answer, offset).map_err(Failure::from)?;
            if page.rows.is_empty()
                && let Some(picker::Cursor::Call(next, start)) = &page.next
            {
                call = next.request.clone();
                offset = *start;
                continue;
            }
            return Ok(page);
        }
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
            &crate::client::Address::of(&self.client.paths, &self.client.archive),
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
    fn judge(&self, reference: &str, action: &str) -> picker::Result<String> {
        let request = RunnableRequest::new(
            "rows",
            json!({"references":[reference],"steps":[{"verb":"judge","verdict":action}]}),
            polylogue_store::user_writes::new_request_id(),
        );
        let daemon = crate::client::Address::of(&self.client.paths, &self.client.archive);
        let answer = call(&daemon, &request)?;
        let line = decoded(&answer)?;
        if let LineAnswer::Steps(batch) = &line {
            match batch.steps.first().map(|report| &report.outcome) {
                Some(StepOutcome::Done {
                    reply: StepAnswer::Wrote(_),
                    ..
                }) => {
                    return Ok(crate::cli::print::line(
                        &line,
                        command_surface::TextStyle::Plain,
                    ));
                }
                Some(StepOutcome::Failed { error, .. }) => return Err(error.clone().into()),
                _ => {}
            }
        }
        Err(crate::daemon::Failure::internal("missing judgment reply"))
    }
    fn read(&self, reference: &str) -> picker::Result<()> {
        let request = RunnableRequest::new(
            "rows",
            json!({"references":[reference],"steps":[{"verb":"read"}]}),
            polylogue_store::user_writes::new_request_id(),
        );
        let mut state = OutputState::default();
        let answer = state
            .connection
            .call(
                &crate::client::Address::of(&self.client.paths, &self.client.archive),
                &request,
            )
            .map_err(crate::daemon::Failure::io)?;
        let line = decoded(&answer).map_err(crate::daemon::Failure::from)?;
        let LineAnswer::Steps(steps) = line else {
            return Err(crate::daemon::Failure::internal("expected a reading"));
        };
        let Some(StepOutcome::Done {
            reply: StepAnswer::Read(page),
            ..
        }) = steps.steps.first().map(|report| &report.outcome)
        else {
            return Err(answer
                .failure()
                .cloned()
                .map(crate::daemon::Failure::from)
                .unwrap_or_else(|| crate::daemon::Failure::internal("missing picker reading")));
        };
        super::write_out::line_page(
            &self.client,
            page,
            &mut state,
            0,
            true,
            Some(&Destination::Pager),
            None,
        )?;
        super::notes(
            &crate::protocol::notes(&answer).cloned().collect::<Vec<_>>(),
            self.client.output,
        );
        Ok(())
    }
    fn shown(&self, selection: &str, rows: &[picker::Candidate]) -> picker::Result<()> {
        crate::row_numbers::remember_listing(
            &self.client.paths,
            &self.client.archive,
            &crate::row_numbers::ShownRows {
                selection: selection.into(),
                shown_at: self.client.clock.now().as_millisecond(),
                rows: rows
                    .iter()
                    .map(|row| {
                        Some(crate::row_numbers::Row {
                            reference: row.reference.clone(),
                            hits: row.hit.iter().cloned().collect(),
                            title: (!row.title.is_empty()).then(|| row.title.clone()),
                        })
                    })
                    .collect(),
            },
        );
        Ok(())
    }
}

#[cfg(test)]
mod judging_tests;
