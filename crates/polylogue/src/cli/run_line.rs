//! Runs the same rows request as the other surfaces and delivers each reply in order.
mod editor;
use super::{line::*, picker};
use crate::protocol::ProductCode as _;
use crate::protocol::line::{LineAnswer, StepAnswer, StepOutcome};
use crate::protocol::{line::Rows, steps::ReadStep, verbs::Step};
use command_surface::{Answer, Deadline, Outcome, Request, RunnableRequest};
use polylogue_model::{Code, read::ReadPage};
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
pub(crate) fn explain(parsed: &Line) -> String {
    let (number, rule) = first_word_rule(&parsed.first);
    let mut text = if parsed.saved_name_shaped() {
        // The daemon holds the saved names, so it says which of the two the
        // word is; its part of the explanation names a saved query it found.
        format!("first word: {rule} unless a saved query (rule 5), rule {number}\n")
    } else {
        format!("first word: {rule}, rule {number}\n")
    };
    let rows = &parsed.request.arguments;
    if parsed.stdin == Some(Stdin::References) {
        text.push_str("selection:  references read from standard input\n");
    } else if let Some(selection) = &rows.selection {
        text.push_str(&format!(
            "selection:  {}\n",
            polylogue_render::shell_quote(selection)
        ));
    }
    for (index, (step, written)) in rows.steps.iter().zip(&parsed.written).enumerate() {
        let mut words = vec![step.verb().to_owned()];
        if let Some(fields) = written.step.as_object() {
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
    let mut options: Vec<String> = [
        ("--all", rows.all),
        ("--dry-run", rows.dry_run),
        ("--fresh", parsed.request.fresh),
    ]
    .into_iter()
    .filter(|(_, set)| *set)
    .map(|(name, _)| name.to_owned())
    .collect();
    let deadline = match parsed.request.deadline {
        Deadline::Default => None,
        Deadline::None => Some("none".to_owned()),
        Deadline::Milliseconds(milliseconds) => Some(milliseconds.to_string()),
    };
    for (name, value) in [
        ("--deadline", deadline),
        (
            "--request-id",
            parsed
                .names_request
                .then(|| parsed.request.request_id.clone()),
        ),
        ("--wait", rows.wait.clone()),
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

pub(crate) fn terminal() -> bool {
    io::stdin().is_terminal() && io::stdout().is_terminal()
}

pub(super) fn terminal_width() -> usize {
    rustix::termios::tcgetwinsize(io::stdout())
        .ok()
        .map(|size| usize::from(size.ws_col))
        .filter(|&width| width > 0)
        .unwrap_or(80)
}

/// `--program FILE` of an outside table: the daemon gets the file's name and
/// the hash of its content, never the file.
pub(crate) fn name_programs(parsed: &mut Line) -> io::Result<()> {
    let steps = &mut parsed.request.arguments.steps;
    for (step, written) in steps.iter_mut().zip(&mut parsed.written) {
        let Step::Save(save) = step else { continue };
        let Some(given) = save.program.as_deref() else {
            continue;
        };
        if given
            .parse::<polylogue_model::saved_result::Program>()
            .is_ok()
        {
            continue;
        }
        let path = std::path::Path::new(given);
        let content = std::fs::read(path)
            .map_err(|error| io::Error::new(error.kind(), format!("--program {given}: {error}")))?;
        let name = path
            .file_name()
            .map_or_else(|| given.into(), |name| name.to_string_lossy());
        let named = format!("{name}@{}", polylogue_model::BlobHash::of(&content));
        written.step["program"] = named.clone().into();
        save.program = Some(named);
    }
    Ok(())
}
/// Reads standard input where the parser marked it, once.
pub(crate) fn read_stdin(parsed: &mut Line, input: &mut impl Read) -> io::Result<()> {
    let Some(stdin) = parsed.stdin.take() else {
        return Ok(());
    };
    let mut text = String::new();
    input.read_to_string(&mut text)?;
    let rows = &mut parsed.request.arguments;
    match stdin {
        Stdin::References => {
            rows.references = text
                .lines()
                .filter(|line| !line.is_empty())
                .map(str::to_owned)
                .collect();
        }
        Stdin::Field { step, name } => {
            let written = &mut parsed.written[step].step;
            written[&name] = Value::String(text);
            rows.steps[step] = Step::deserialize(&*written).map_err(io::Error::other)?;
        }
    }
    Ok(())
}
pub(crate) fn refusal(error: Refusal, client: &crate::config::Client, json: bool) -> ExitCode {
    super::fail_with(client.output, json, &error.failure(), &[])
}
pub(super) fn call(
    daemon: &crate::client::Address,
    request: &RunnableRequest,
) -> Result<Answer<Value>, command_surface::Failure> {
    crate::client::call_ready(daemon, request).map_err(client_failure)
}
/// A failed exchange; an unreachable daemon is an answer with its reason.
fn client_failure(error: io::Error) -> command_surface::Failure {
    crate::protocol::failure(Code::Io, error.to_string())
}
/// Ends its exchange when whoever waits for it is dropped.
#[derive(Default)]
struct HangUp(Arc<crate::client::Connection>);
impl Drop for HangUp {
    fn drop(&mut self) {
        self.0.hang_up();
    }
}
async fn picker_call(
    daemon: &crate::client::Address,
    request: &RunnableRequest,
) -> picker::Result<Answer<Value>> {
    let (daemon, request) = (daemon.clone(), request.clone());
    let hang_up = HangUp::default();
    let connection = hang_up.0.clone();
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
    LineAnswer::deserialize(answer.value().unwrap_or(&Value::Null))
        .map_err(|error| crate::protocol::protocol_mismatch("rows", error.to_string()))
}

/// The reply `pick` takes from the steps of a line that did not fail.
pub(super) fn reply<T>(
    answer: Answer<Value>,
    what: &str,
    pick: impl Fn(StepAnswer) -> Option<T>,
) -> Result<T, super::Stop> {
    if answer.is_error() {
        return Err(super::Stop::Refused(Box::new(answer)));
    }
    let steps = match decoded(&answer).map_err(|failure| failure.message)? {
        LineAnswer::Steps(steps) => steps.steps,
        _ => vec![],
    };
    steps
        .into_iter()
        .find_map(|step| match step.outcome {
            StepOutcome::Done { reply, .. } => pick(reply),
            _ => None,
        })
        .ok_or_else(|| format!("the line returned no {what}").into())
}
pub(super) fn reading(answer: Answer<Value>) -> Result<ReadPage, super::Stop> {
    reply(answer, "reading", |reply| match reply {
        StepAnswer::Read(page) => Some(*page),
        _ => None,
    })
}
/// Bind the kind of local read before sending any part of the line. Publication
/// still checks the destination, but later changes must not switch protocols.
pub(super) fn resolve_read_paths(parsed: &mut Line) {
    use polylogue_model::read::ReadDelivery;
    let rows = &mut parsed.request.arguments;
    if rows.explain || rows.dry_run {
        return;
    }
    // A single attachment uses verified byte ranges, including when
    // publishing a file. The stream encoder only handles documents.
    let attachment = rows.steps.len() == 1 && rows.selects_attachment();
    for (step, written) in rows.steps.iter_mut().zip(&mut parsed.written) {
        let Step::Read(read) = step else { continue };
        if let Some(Destination::File(path)) = &mut written.to
            && path.is_dir()
        {
            written.to = Some(Destination::Dir(std::mem::take(path)));
        }
        if attachment {
            continue;
        }
        let to = written.to.as_ref().unwrap_or(&Destination::Stdout);
        read.delivery = match to {
            Destination::Dir(_) => ReadDelivery::Bundle,
            Destination::File(_) | Destination::Browser | Destination::Clipboard => {
                ReadDelivery::Stream
            }
            Destination::Stdout | Destination::Pager => match read.format.as_deref() {
                Some("csv" | "citation") => ReadDelivery::Stream,
                _ => continue,
            },
        };
        // Keep explicitly written options on the wire. Add only the local
        // delivery choices, before a picker can divide or retry this line.
        written.step["delivery"] = json!(read.delivery);
        if read.delivery == ReadDelivery::Bundle
            && !read
                .options
                .hide
                .iter()
                .chain(&read.options.show)
                .any(|word| word == "inherited")
        {
            read.options.show.push("inherited".into());
            written.step["show"] = json!(read.options.show);
        }
        if read.format.is_none() {
            read.format = Some(super::write_out::default_format(Some(to)).name().to_owned());
            written.step["format"] = json!(read.format);
        }
    }
}

pub(crate) fn run(mut parsed: Line, client: &crate::config::Client) -> ExitCode {
    let json = parsed.json();
    if parsed.first == FirstWord::Nothing {
        return super::bare_status(&parsed.request, client);
    }
    if parsed.request.arguments.explain && !json {
        print!("{}", explain(&parsed));
    }
    if parsed.first == FirstWord::RowNumbers
        && let Some(label) = parsed
            .request
            .arguments
            .selection
            .as_deref()
            .and_then(crate::row_numbers::direction)
    {
        let shown = match crate::row_numbers::last_listing(&client.paths, &client.archive) {
            Ok(shown) => shown,
            Err(error) => return super::fail(client.output, false, Code::BadRequest, &error),
        };
        let Some((request, rows)) = crate::protocol::query::paging::call(&shown.pages, label)
            .and_then(|request| {
                crate::row_numbers::listing_page(request).map(|rows| (request, rows))
            })
        else {
            return super::fail(
                client.output,
                false,
                Code::BadRequest,
                &format!("the last listing has no {label}"),
            );
        };
        return deliver(
            &Delivery::new(request, &rows, false),
            None,
            client,
            &mut OutputState::default(),
        );
    }
    if parsed.first == FirstWord::RowNumbers
        && let Err(error) = resolve_row_numbers(&mut parsed, client)
    {
        return refusal(error, client, json);
    }
    if let Err(error) =
        name_programs(&mut parsed).and_then(|()| read_stdin(&mut parsed, &mut io::stdin().lock()))
    {
        return super::fail(client.output, json, Code::Io, &error.to_string());
    }
    resolve_read_paths(&mut parsed);
    let mut request = match parsed.sent() {
        Ok(request) => request,
        Err(error) => return refusal(error, client, json),
    };
    let rows = &parsed.request.arguments;
    if terminal()
        && !json
        && !rows.dry_run
        && !rows.explain
        && matches!(rows.steps.as_slice(), [Step::Edit(edit)] if *edit == Default::default())
    {
        return match editor::run(parsed.request, client) {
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
        &Delivery::words(&request, &parsed.request.arguments, &parsed),
        None,
        client,
        &mut output_state,
    )
}

/// Replaces row numbers in the selection with the references of the last
/// list shown on this terminal.
fn resolve_row_numbers(parsed: &mut Line, client: &crate::config::Client) -> Result<(), Refusal> {
    let shown = crate::row_numbers::last_listing(&client.paths, &client.archive)
        .map_err(|error| Refusal::new(Code::BadRequest, error))?;
    let rows = &mut parsed.request.arguments;
    let selection = rows.selection.take().expect("row numbers are a selection");
    rows.references = crate::row_numbers::select(&selection, &shown)
        .map_err(|error| Refusal::new(Code::BadRequest, error))?;
    if rows
        .steps
        .iter()
        .any(|step| !matches!(step, Step::Read(_) | Step::Brief(_) | Step::Pick(_)))
        && !rows.explain
    {
        let minutes = (client.clock.now().as_millisecond() - shown.shown_at).max(0) / 60_000;
        eprintln!(
            "rows of '{}' shown {minutes} min ago",
            polylogue_render::terminal::escape(&shown.selection)
        );
    }
    Ok(())
}

/// Opens the picker for `pick` or a verb with no selection, and narrows the
/// request to the chosen rows. `Break` ends the line with its exit.
fn choose_in_picker(
    parsed: &mut Line,
    request: &mut RunnableRequest,
    client: &crate::config::Client,
    output_state: &mut OutputState,
) -> std::ops::ControlFlow<ExitCode> {
    use std::ops::ControlFlow::{Break, Continue};
    let json = parsed.json();
    let daemon = crate::client::Address::of(&client.paths, &client.archive);
    let rows = &parsed.request.arguments;
    let without_rows = rows.selection.is_none() && rows.references.is_empty();
    let first = rows.steps.first().filter(|_| without_rows);
    let resume_candidates = matches!(first, Some(Step::Resume(_)));
    let needs_choice = match first {
        Some(Step::Read(read)) => read.fixed_run.is_none(),
        Some(Step::Resume(resume)) => resume.cursor.is_none() && !json,
        _ => false,
    };
    let pick = rows
        .steps
        .iter()
        .position(|step| matches!(step, Step::Pick(_)));
    if (needs_choice || pick.is_some()) && !rows.explain && !rows.dry_run {
        let split = pick.unwrap_or(0);
        let terminal_picker = terminal()
            || (pick.is_some() && io::stdin().is_terminal() && io::stderr().is_terminal());
        let failed = |error: &command_surface::Failure| {
            Break(super::fail_with(client.output, json, error, &[]))
        };
        let after = split + usize::from(pick.is_some());
        let durable = pick.is_some()
            && terminal_picker
            && !json
            && rows.access() > crate::commands::ToolAccess::Read;
        let frozen = durable
            || (pick.is_some()
                && (split > 0 || !rows.references.is_empty())
                && terminal_picker
                && !json);
        let mut before = parsed.request.clone();
        before.request_id = format!(
            "{}-pick-{}",
            before.request_id,
            if frozen { "prefix" } else { "listing" }
        );
        // The daemon accepts the whole intent, including any effects after
        // the picker, but stops execution at the choice boundary.
        if !frozen {
            before.arguments.steps.clear();
        }
        let mut listing = false;
        if needs_choice {
            match &mut parsed.request.arguments.steps[0] {
                Step::Resume(step) => {
                    before.arguments.steps = vec![Step::Resume(step.take_listing())];
                    parsed.written[0].step = json!(Step::Resume(step.clone()));
                    listing = true;
                }
                Step::Read(read) => {
                    before.arguments.selection = Some(format!(
                        "query:{}",
                        crate::protocol::steps::usual_read_selection(read.follow)
                    ));
                }
                _ => unreachable!("only a read or a resume chooses its rows"),
            }
        }
        let before_sent = if frozen && !listing {
            parsed.sent_as(&before, 0..parsed.written.len())
        } else {
            sent(&before)
        };
        let selection = before.arguments.selection.clone().unwrap_or_else(|| {
            if needs_choice {
                "unfinished"
            } else {
                "references"
            }
            .to_owned()
        });
        let directory = client.paths.runtime_dir(&client.archive);
        let mut choices = if frozen {
            output_state.spool = Some(match picker::Spool::new(&directory) {
                Ok(spool) => spool,
                Err(error) => return failed(&client_failure(error)),
            });
            let delivery = Delivery::words(&before_sent, &before.arguments, parsed);
            let code = super::write_out::line_stream(client, &delivery, output_state);
            if output_state.local_exit.is_some()
                || output_state.outcome.failure().is_some()
                || !matches!(code, 0 | 1 | 5)
            {
                for step in &parsed.request.arguments.steps[split..] {
                    eprintln!("{} not run", step.verb());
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
            match call(&daemon, &before_sent).and_then(|answer| candidates(&answer, 0)) {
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
                    let mut suggested = parsed.request.clone();
                    suggested.cursor = None;
                    suggested.arguments.selection = Some(row.reference.clone());
                    suggested.arguments.references.clear();
                    let suggested = parsed.sent_as(&suggested, after..parsed.written.len());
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
                refusal.candidates.extend(
                    ["latest", "SESSION"]
                        .map(|target| polylogue_render::commands::shell_line([target, "read"])),
                );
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
                gather: HangUp::default(),
            });
            let options = picker::Options {
                selection,
                enter: parsed.request.arguments.steps[after..]
                    .iter()
                    .map(Step::verb)
                    .collect::<Vec<_>>()
                    .join(" "),
                multiple: !matches!(
                    parsed.request.arguments.steps.first(),
                    Some(Step::Resume(_))
                ),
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
        if after == parsed.written.len() {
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
        let rows = &mut parsed.request.arguments;
        if durable {
            rows.picked = Some(crate::protocol::line::Picked {
                line: before.request_id,
                ordinals,
            });
        }
        rows.selection = None;
        rows.references = references;
        rows.steps.drain(..after);
        parsed.written.drain(..after);
        parsed.request.cursor = None;
        parsed.request.request_id.push_str("-pick-suffix");
        *request = parsed.sent_as(&parsed.request, 0..parsed.written.len());
        output_state.offset = 0;
        output_state.connection = Default::default();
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
    pub rows: &'a Rows,
    line: Option<&'a Line>,
    pub json: bool,
    pub may_rank: bool,
    streaming: bool,
}

impl<'a> Delivery<'a> {
    fn new(request: &'a RunnableRequest, rows: &'a Rows, json: bool) -> Self {
        Self {
            request,
            rows,
            line: None,
            json,
            streaming: crate::daemon::service::line::streams(rows),
            may_rank: rows
                .selection
                .as_deref()
                .is_none_or(|text| polylogue_model::Reference::parse(text).is_err())
                && rows.references.is_empty(),
        }
    }

    pub(crate) fn words(request: &'a RunnableRequest, rows: &'a Rows, line: &'a Line) -> Self {
        let mut delivery = Self::new(request, rows, line.json());
        delivery.line = Some(line);
        delivery.may_rank = !matches!(
            line.first,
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
        let rows = self.rows;
        !self.json
            && (rows.picked.is_some()
                || rows.steps.iter().any(|step| matches!(step, Step::Pick(_))))
            && !rows
                .steps
                .iter()
                .any(|step| matches!(step, Step::Read(read) if read.follow))
            && !rows.dry_run
            && !rows.explain
            && rows.access() > crate::commands::ToolAccess::Read
    }

    /// The read at `index` of the line.
    pub fn read(&self, index: usize) -> Option<&ReadStep> {
        match self.rows.steps.get(index)? {
            Step::Read(read) => Some(read),
            _ => None,
        }
    }

    pub fn destination(&self, index: usize) -> Option<&Destination> {
        self.line?.written.get(index)?.to.as_ref()
    }

    fn listing(&self) -> Option<&Destination> {
        self.line?.to.as_ref()
    }

    /// The grammar part of `--explain` was printed without the daemon.
    fn explained_locally(&self) -> bool {
        self.line.is_some() && self.rows.explain
    }
}

pub(crate) fn ready(
    request: &RunnableRequest,
    rows: Rows,
    json: bool,
    socket: Option<&std::path::Path>,
    client: &crate::config::Client,
) -> ExitCode {
    deliver(
        &Delivery::new(request, &rows, json),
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
        polylogue_render::terminal::json(answer, false)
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
    if !delivery.explained_locally()
        && !delivery.rows.dry_run
        && matches!(delivery.rows.steps.as_slice(), [Step::Read(_)])
        && delivery.rows.selects_attachment()
        && let Some(destination) = delivery
            .destination(0)
            .filter(|destination| **destination != Destination::Stdout)
    {
        return match destination {
            Destination::File(path) => {
                super::write_out::attachment::write_to(client, request, path, json)
            }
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
    let printed;
    let sent = if json {
        request
    } else {
        printed = crate::protocol::printing(request, polylogue_render::Format::Terminal);
        &printed
    };
    let target = crate::client::Target::of(client, socket);
    let send = |connection: &crate::client::Connection| connection.exchange(sent).send(&target);
    let mut result = send(&output_state.connection);
    if delivery.reconnect()
        && match &result {
            Ok(answer) => answer
                .failure()
                .is_some_and(|failure| failure.is(Code::NotRunning)),
            Err(error) => lost_connection(error),
        }
    {
        output_state.connection = Arc::default();
        result = send(&output_state.connection);
    }
    let answer = match result.map_err(client_failure) {
        // The grammar part of `--explain` was printed without the daemon.
        Ok(answer)
            if delivery.explained_locally()
                && !json
                && answer
                    .failure()
                    .is_some_and(|failure| failure.is(Code::NotRunning)) =>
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
        let answer = match crate::actions::Target::local(client).json(answer) {
            Ok(answer) => answer,
            Err(error) => return super::fail_with(client.output, true, &error, &[]),
        };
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
        LineAnswer::Listing(_) | LineAnswer::Discovery(_) => {
            let listing = match line {
                LineAnswer::Discovery(found) => found.content.as_deref(),
                LineAnswer::Listing(found) => Some(found.as_ref()),
                _ => unreachable!(),
            };
            if let Some(format) = delivery.line.and_then(|line| line.listing_format) {
                let result = match listing {
                    Some(crate::protocol::query::Answer::Rows(rows)) => {
                        super::destination::listing(
                            rows,
                            answer,
                            client,
                            delivery.listing(),
                            format,
                        )
                        .map_err(|error| crate::protocol::failure(Code::Io, error.to_string()))
                    }
                    _ => Err(crate::protocol::failure(
                        Code::BadRequest,
                        "table export needs a row selection",
                    )),
                };
                if let Err(error) = result {
                    super::fail_with(client.output, false, &error, &[]);
                    return *state.local_exit.get_or_insert(error.kind.exit_code());
                }
                return answer.exit_code();
            }
            let eligible = terminal()
                && !matches!(
                    delivery.listing(),
                    Some(
                        Destination::File(_)
                            | Destination::Dir(_)
                            | Destination::Browser
                            | Destination::Clipboard
                    )
                );
            if eligible {
                crate::row_numbers::invalidate(&client.paths, &client.archive);
            }
            let width = eligible.then(terminal_width);
            let text = match line {
                LineAnswer::Discovery(found) => crate::print::discovery(
                    found,
                    crate::print::DiscoveryView::Cli {
                        width,
                        style: super::style(client.output),
                    },
                ),
                LineAnswer::Listing(found) => {
                    crate::print::listing(found, super::style(client.output), width)
                }
                _ => unreachable!(),
            };
            let displayed = match text_output(&text, delivery.listing(), client) {
                Ok(displayed) => displayed,
                Err(error) => {
                    super::fail_with(client.output, false, &error, &[]);
                    return *state.local_exit.get_or_insert(error.kind.exit_code());
                }
            };
            let saved = eligible
                && displayed
                && matches!(listing, Some(crate::protocol::query::Answer::Rows(rows)) if remember(
                    client, delivery.rows.selection.as_deref().unwrap_or("references"), rows, &answer.envelope.next,
                ));
            eprint!(
                "{}",
                crate::print::paging(answer, client.output.stderr_color(), saved)
            );
        }
        LineAnswer::Explained(explanation) => {
            print!(
                "{}",
                crate::print::explained(explanation, command_surface::Via::Cli)
            );
        }
        LineAnswer::Steps(steps) => {
            let mut resume_plans = Vec::new();
            for (relative, report) in steps.steps.iter().enumerate() {
                let index = offset + relative;
                match &report.outcome {
                    StepOutcome::Failed { .. } => {
                        eprint!("{}", crate::print::step_ended(&report.verb, "failed"));
                    }
                    StepOutcome::NotRun => {
                        eprint!("{}", crate::print::step_ended(&report.verb, "not run"));
                    }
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
                        let target = crate::actions::Target::local(client);
                        state
                            .undo
                            .extend(lines.iter().map(|request| target.render(request)));
                        let to = delivery.destination(index);
                        let result = match reply {
                            StepAnswer::Read(page) => super::write_out::line_page(
                                client,
                                page,
                                state,
                                index,
                                index + 1 == delivery.rows.steps.len(),
                                to,
                                delivery.read(index).and_then(|read| read.format.as_deref()),
                            ),
                            StepAnswer::Streamed(_) | StepAnswer::Followed(_) => Ok(()),
                            StepAnswer::Attachment(page) => text_output(
                                &crate::print::json(page, super::style(client.output)),
                                to,
                                client,
                            )
                            .map(drop),
                            // The rows to answer are what was asked for, not a report of a write.
                            sheet @ StepAnswer::Sheet(_) => text_output(
                                &crate::print::step_reply(
                                    sheet,
                                    &report.verb,
                                    super::style(client.output),
                                    command_surface::Via::Cli,
                                ),
                                to,
                                client,
                            )
                            .map(drop),
                            StepAnswer::Brief(brief) => {
                                let result = text_output(
                                    &crate::print::brief(brief, super::style(client.output)),
                                    to,
                                    client,
                                );
                                if result.is_ok()
                                    && brief.prepared.search_summary.is_some()
                                    && brief.prepared.next.is_some()
                                {
                                    eprint!(
                                        "{}",
                                        crate::print::paging(
                                            answer,
                                            client.output.stderr_color(),
                                            false
                                        )
                                    );
                                }
                                result.map(drop)
                            }
                            StepAnswer::Resume(resume) => {
                                if terminal()
                                    && !delivery.rows.dry_run
                                    && let crate::protocol::resume::Answer::Plan(plan) =
                                        resume.as_ref()
                                {
                                    resume_plans.push(plan);
                                }
                                print!(
                                    "{}",
                                    crate::print::resume(resume, super::style(client.output))
                                );
                                Ok(())
                            }
                            StepAnswer::Saved(report) => {
                                eprint!(
                                    "{}",
                                    crate::print::saved(report, super::style(client.output))
                                );
                                Ok(())
                            }
                            other => {
                                eprint!(
                                    "{}",
                                    crate::print::step_reply(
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
        &crate::protocol::notes(answer)
            .filter(|note| !crate::print::shows_note(line, note))
            .cloned()
            .collect::<Vec<_>>(),
        client.output,
    );
    state.exit_code()
}
/// Delivers a whole text; answers whether its reader got to the end of it.
fn text_output(
    text: &str,
    to: Option<&Destination>,
    client: &crate::config::Client,
) -> Result<bool, command_surface::Failure> {
    match to {
        Some(Destination::File(path)) => {
            let mut file = super::staged_file::StagedFile::new(path)
                .map_err(|error| crate::protocol::failure(Code::Io, error.to_string()))?;
            file.write_all(text.as_bytes())
                .and_then(|()| file.commit().map(|_| true))
        }
        Some(Destination::Dir(_)) => {
            return Err(crate::protocol::failure(
                Code::BadRequest,
                "a text reply needs a file destination",
            ));
        }
        Some(dest @ (Destination::Browser | Destination::Clipboard)) => {
            super::destination::preview(dest, io::Cursor::new(text.as_bytes()), ".txt")
                .map(|()| false)
        }
        Some(Destination::Pager) => super::paged::show(text, client, true),
        // On a terminal, output longer than the screen goes to the pager.
        None if client.output.stdout_terminal => super::paged::show(text, client, false),
        _ => {
            let mut output = io::stdout().lock();
            output
                .write_all(text.as_bytes())
                .and_then(|()| output.flush())
                .map(|()| true)
        }
    }
    .map_err(|error| crate::protocol::failure(Code::Io, error.to_string()))
}

pub(super) fn remember(
    client: &crate::config::Client,
    selection: &str,
    rows: &crate::protocol::query::Rows,
    next: &[command_surface::Next],
) -> bool {
    use crate::protocol::query::paging;
    let shown = crate::row_numbers::ShownRows {
        selection: selection.into(),
        shown_at: client.clock.now().as_millisecond(),
        pages: next
            .iter()
            .filter(|n| {
                matches!(n.label.as_str(), paging::NEXT | paging::PREVIOUS)
                    && crate::row_numbers::listing_page(&n.request).is_some()
            })
            .cloned()
            .collect(),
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
    crate::row_numbers::remember_listing(&client.paths, &client.archive, &shown)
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
            let rows = found.into_rows()?;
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
    request: Request<Rows>,
    frozen: bool,
    spool: Arc<tokio::sync::Mutex<Option<picker::Spool>>>,
    gather: HangUp,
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
            let connection = self.gather.0.clone();
            let mut call = self.request.clone();
            let (send, receive) = tokio::sync::oneshot::channel();
            // The gather belongs to the picker. Dropping a superseded filter
            // cancels its scan without discarding the shared transfer.
            tokio::task::spawn_blocking(move || {
                let result = (|| {
                    if slot.is_none() {
                        call.cursor = None;
                        call.request_id = polylogue_store::user_writes::new_request_id();
                        call.arguments.steps.push(Step::Pick(Default::default()));
                        let call = sent(&call);
                        let mut rows = picker::Spool::new(&directory).map_err(Failure::io)?;
                        let answer = connection
                            .exchange(&call)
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
                    call.arguments.steps.clear();
                    call.arguments.selection = Some(request.selection);
                    call.arguments.references.clear();
                }
                (sent(&call), 0)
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
            LineAnswer::Steps(steps) => Ok(crate::print::local_line(
                &self.client,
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
                    return Ok(crate::print::local_line(
                        &self.client,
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
        let notes: Vec<_> = crate::protocol::notes(&answer).cloned().collect();
        let page = reading(answer).map_err(|stop| {
            let answer = stop.answer(Code::Internal);
            crate::daemon::Failure::from(answer.failure().expect("a refusal").clone())
        })?;
        super::write_out::line_page(
            &self.client,
            &page,
            &mut state,
            0,
            true,
            Some(&Destination::Pager),
            None,
        )?;
        super::notes(&notes, self.client.output);
        Ok(())
    }
    fn shown(&self, selection: &str, rows: &[picker::Candidate]) -> picker::Result<()> {
        crate::row_numbers::remember_listing(
            &self.client.paths,
            &self.client.archive,
            &crate::row_numbers::ShownRows {
                selection: selection.into(),
                shown_at: self.client.clock.now().as_millisecond(),
                pages: Vec::new(),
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
