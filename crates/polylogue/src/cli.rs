//! The command line, built from the command table: a line (a selection and
//! its verbs, `cli/line.rs`) or a command, each a subcommand generated from
//! its row. Every command takes `--json` for programs and agents.

pub(crate) mod attachment;
pub(crate) mod calling_process;
pub mod changes;
pub(crate) mod completion;
pub(crate) mod follow;
pub(crate) mod line;
pub mod local;
mod paged;
pub mod picker;
pub(crate) mod run_line;
pub(crate) mod schema;
pub(crate) mod staged_file;
pub(crate) mod status_view;
pub(crate) mod stored_input;
pub(crate) mod write_out;

use crate::commands::{COMMANDS, Cli, Command, CommandRunner, GROUPS, Prepared};
use clap::ArgAction;
use clap::parser::{ArgMatches, ValueSource};
use command_surface::{
    Answer, ArgumentForm, CliArgument, ParsedCommand, RunnableRequest, TextStyle,
};
use serde::Deserialize as _;
use serde_json::Value;
use std::process::ExitCode;

fn version() -> String {
    let revision = option_env!("POLYLOGUE_REVISION").unwrap_or("unavailable");
    format!("{} (revision {revision})", env!("CARGO_PKG_VERSION"))
}

/// The clap command tree: one subcommand per table command, grouped by
/// their first word, and the bare query as the root's own arguments.
pub fn command() -> clap::Command {
    let mut root = clap::Command::new("polylogue")
        .disable_help_subcommand(true)
        .color(clap::ColorChoice::Never)
        .styles(clap::builder::Styles::plain())
        .version(version())
        .about("Search, read and measure your AI sessions");
    for option in &crate::invocation::GLOBAL_OPTIONS {
        root = root.arg(option.clap_arg());
    }
    for c in COMMANDS.iter() {
        match c.cli {
            Cli::Line => continue,
            Cli::Subcommand | Cli::Hidden => {
                let words: Vec<&str> = c.name.split(' ').collect();
                root = place(root, "", &words[..words.len() - 1], subcommand(c));
            }
        }
    }
    root.subcommand_precedence_over_arg(true)
        .arg(
            clap::Arg::new("selection")
                .value_name("SELECTION")
                .help("One quoted query or reference")
                .add(clap_complete::engine::ArgValueCompleter::new(
                    completion::Query,
                )),
        )
        // The line parser reads the verbs; this argument gives them help
        // and completion.
        .arg(
            clap::Arg::new("steps")
                .value_name("VERB")
                .num_args(0..)
                .help("Verbs that act on the selected rows, each with its words and options")
                .add(clap_complete::engine::ArgValueCompleter::new(
                    completion::Steps,
                )),
        )
}

/// Places a row's subcommand under its group words (`dev schema infer`
/// under `dev`, then `schema`), creating each group on first use; a group
/// whose rows are all hidden is hidden.
fn place(parent: clap::Command, above: &str, groups: &[&str], sub: clap::Command) -> clap::Command {
    let Some((group, below)) = groups.split_first() else {
        return parent.subcommand(sub);
    };
    let path = if above.is_empty() {
        (*group).to_owned()
    } else {
        format!("{above} {group}")
    };
    let mut parent = parent;
    if parent.find_subcommand(group).is_none() {
        let help = GROUPS
            .iter()
            .find(|g| g.name == path)
            .map_or("", |g| g.help);
        let hidden = COMMANDS
            .iter()
            .filter(|x| x.name.starts_with(&format!("{path} ")))
            .all(|x| x.cli.hidden());
        parent = parent.subcommand(
            clap::Command::new(group.to_string())
                .about(help)
                .hide(hidden)
                .subcommand_required(true)
                .arg_required_else_help(true),
        );
    }
    parent.mut_subcommand(group, |g| place(g, &path, below, sub))
}

fn subcommand(c: &Command) -> clap::Command {
    let word = c.name.rsplit(' ').next().unwrap_or(c.name);
    let mut sub = clap::Command::new(word)
        .about(c.help)
        .hide(c.cli.hidden())
        .args(row_args(c));
    if !c.examples.is_empty() {
        sub = sub.after_help(format!("Examples:\n  {}", c.examples.join("\n  ")));
    }
    sub
}

/// A row's clap arguments: help from the field's doc comment, the default
/// shown from its declared serde default.
fn row_args(c: &Command) -> Vec<clap::Arg> {
    shown_arguments(c)
        .into_iter()
        .map(|(argument, property)| {
            let mut arg = clap_arg(&argument);
            match property.and_then(|property| property.get("default")) {
                Some(Value::String(text)) if !text.is_empty() => {
                    arg = arg.default_value(text.clone());
                }
                Some(Value::Number(number)) => arg = arg.default_value(number.to_string()),
                _ => {}
            }
            if c.name == "set" && matches!(argument.spec.name.as_str(), "key" | "value") {
                arg = arg.add(clap_complete::engine::ArgValueCompleter::new(
                    completion::Setting {
                        key: argument.spec.name == "key",
                    },
                ));
            }
            arg
        })
        .collect()
}

/// A row's arguments on the command line: its declared request fields and
/// calling-process options, with the product's choice lists the input
/// schema cannot carry.
pub(crate) fn arguments_of(command: &Command) -> Vec<CliArgument> {
    shown_arguments(command)
        .into_iter()
        .map(|(argument, _)| argument)
        .collect()
}

/// Each shown argument with its input-schema property; calling-process
/// options have none.
fn shown_arguments(command: &Command) -> Vec<(CliArgument, Option<&'static Value>)> {
    let declarations = crate::commands::declarations();
    let properties = declarations
        .descriptions()
        .iter()
        .find(|description| description.spec.name == command.name)
        .and_then(|description| description.input_schema.get("properties"));
    let globals = declarations.cli_globals();
    declarations
        .cli_arguments(command.name)
        .expect("declared CLI arguments")
        .into_iter()
        .filter(|argument| {
            !globals
                .iter()
                .any(|global| global.name == argument.spec.name)
        })
        .map(|mut argument| {
            let property = properties
                .filter(|_| !argument.spec.calling_process)
                .and_then(|properties| properties.get(&argument.spec.name));
            if argument.choices.is_empty() {
                let name = argument.spec.name.as_str();
                if command.name == "start" && name == "harness" {
                    argument.choices = polylogue_model::live::channel::HARNESSES
                        .iter()
                        .filter(|harness| harness.host.is_some())
                        .map(|harness| harness.name.to_owned())
                        .collect();
                }
            }
            (argument, property)
        })
        .collect()
}

fn clap_arg(a: &CliArgument) -> clap::Arg {
    let positional = matches!(
        a.spec.form,
        ArgumentForm::Positional | ArgumentForm::Words | ArgumentForm::Rest
    );
    let mut arg = clap::Arg::new(a.spec.name.clone())
        .help(a.spec.help.clone())
        .value_name(a.spec.name.to_uppercase());
    if !positional {
        arg = arg.long(a.spec.name.replace('_', "-"));
        if let Some(short) = a.spec.short {
            arg = arg.short(short);
        }
    }
    arg = match a.spec.form {
        ArgumentForm::Flag => arg.action(ArgAction::SetTrue),
        ArgumentForm::Words | ArgumentForm::Rest => arg.num_args(1..),
        ArgumentForm::Repeated => arg.action(ArgAction::Append),
        _ => arg,
    };
    if let Some(delimiter) = a.spec.value_delimiter {
        arg = arg.value_delimiter(delimiter);
    }
    if !a.choices.is_empty() {
        arg = arg.value_parser(clap::builder::PossibleValuesParser::new(a.choices.clone()));
    }
    if a.spec.name == "query" && matches!(a.spec.form, ArgumentForm::Words | ArgumentForm::Rest) {
        arg = arg.add(clap_complete::engine::ArgValueCompleter::new(
            completion::Query,
        ));
    }
    if a.required && a.spec.form != ArgumentForm::Flag {
        arg.required_unless_present("request")
    } else {
        arg
    }
}

/// The table command the matches chose, and the matches holding its
/// arguments.
fn chosen(matches: &ArgMatches) -> Option<(&'static Command, &ArgMatches)> {
    let (word, sub) = matches.subcommand()?;
    let mut name = word.to_owned();
    let mut leaf = sub;
    while let Some((next, below)) = leaf.subcommand() {
        name = format!("{name} {next}");
        leaf = below;
    }
    crate::commands::command(&name).map(|c| (c, leaf))
}

/// Clap owns presentation, OS-valued startup options and lexical placement.
/// The shared parser alone turns the accepted words into values and an envelope.
fn parsed(c: &Command, m: &ArgMatches, words: &[String]) -> Result<ParsedCommand, String> {
    if let Some(value) = m.get_one::<String>("deadline")
        && let Some((message, _)) = line::deadline_refusal(value)
    {
        return Err(message);
    }
    if m.get_one::<String>("request").is_some()
        && arguments_of(c)
            .iter()
            .any(|argument| m.value_source(&argument.spec.name) == Some(ValueSource::CommandLine))
    {
        return Err("--request cannot be mixed with operation arguments".into());
    }
    let command = crate::commands::declarations()
        .parse_cli(words, polylogue_store::user_writes::new_request_id())
        .map_err(|failure| failure.message)?;
    if command.request.operation != c.name {
        return Err(format!("arguments do not select {}", c.name));
    }
    Ok(command)
}

/// The command and values a command line names, for tests.
#[cfg(test)]
pub fn parse(argv: &[&str]) -> Result<(&'static Command, ParsedCommand), String> {
    let matches = command()
        .try_get_matches_from(argv)
        .map_err(|e| e.to_string())?;
    let (c, m) = chosen(&matches).ok_or("no command")?;
    let words = argv[1..]
        .iter()
        .map(|word| (*word).to_owned())
        .collect::<Vec<_>>();
    Ok((c, parsed(c, m, &words)?))
}

/// The command a command line names and the request arguments it sends,
/// for tests.
#[cfg(test)]
pub fn request_arguments(
    argv: &[&str],
) -> Result<
    (
        &'static Command,
        ParsedCommand,
        serde_json::Map<String, Value>,
    ),
    String,
> {
    let (c, values) = parse(argv)?;
    let arguments = values
        .request
        .arguments
        .as_object()
        .ok_or("operation arguments must be an object")?
        .clone();
    Ok((c, values, arguments))
}

fn parse_text(error: &clap::Error, output: crate::config::OutputConfig) -> String {
    let color = if error.use_stderr() {
        output.stderr_color()
    } else {
        output.stdout_color()
    };
    polylogue_render::terminal::heading(&error.render().to_string(), color)
}

pub(crate) fn parse_error(error: clap::Error, output: crate::config::OutputConfig) -> ExitCode {
    let text = parse_text(&error, output);
    if error.use_stderr() {
        eprint!("{text}");
    } else {
        print!("{text}");
    }
    ExitCode::from(u8::try_from(error.exit_code()).expect("Clap exit code fits u8"))
}

/// The chosen command and its checked values, or the exit of their refusal.
fn command_values(
    words: &[String],
    matches: &ArgMatches,
    output: crate::config::OutputConfig,
) -> Result<(&'static Command, ParsedCommand), ExitCode> {
    let json = matches.get_flag("json");
    let Some((command, matches)) = chosen(matches) else {
        return Err(fail(
            output,
            json,
            polylogue_model::Code::BadRequest,
            "no such command",
        ));
    };
    let parsed = parsed(command, matches, words)
        .map_err(|error| fail(output, json, polylogue_model::Code::BadRequest, &error))?;
    Ok((command, parsed))
}

/// Decode one complete object. Deserializing directly into the envelope
/// also rejects duplicate fields. Serde would accept a positional array
/// for a struct, which is not the shared request format.
fn ready_request(
    payload: &str,
    mut input: impl std::io::Read,
) -> Result<RunnableRequest, crate::daemon::Failure> {
    use crate::daemon::Failure;
    let mut bytes = Vec::new();
    let bytes = if payload == "-" {
        input
            .read_to_end(&mut bytes)
            .map_err(|error| Failure::new(polylogue_model::Code::Io, error))?;
        bytes.as_slice()
    } else {
        payload.as_bytes()
    };
    if !bytes.trim_ascii_start().starts_with(b"{") {
        return Err(Failure::bad_request(
            "--request needs one JSON request object",
        ));
    }
    serde_json::from_slice(bytes).map_err(Failure::bad_request)
}

enum ReadyCall {
    Rows(crate::protocol::line::Rows),
    Command(&'static Command),
}

/// The original arguments go on the wire, including omitted options. The
/// typed line selects delivery and bounds what a continuation may do.
fn admit_ready(
    call: &RunnableRequest,
    read_only: bool,
) -> Result<ReadyCall, crate::daemon::Failure> {
    use crate::daemon::Failure;
    use crate::daemon::handler::{self, Operation as _};
    use crate::protocol::line::{Rows, Step};

    let (command, _) = handler::accept(call)?;
    if command.name == "rows" {
        let rows = Rows::deserialize(&call.arguments).map_err(Failure::bad_request)?;
        let policy = crate::daemon::service::line::Line::policy(
            &rows,
            polylogue_model::authorship::Channel::Cli,
        )?;
        handler::refused_options(command, &policy, call)?;
        if rows.steps.iter().any(|step| matches!(step, Step::Pick(_))) {
            return Err(crate::daemon::verbs::refused_pick());
        }
        // Check the requested steps even in a preview, where execution
        // would suppress both effects and streaming.
        if read_only {
            let streams = rows.steps.iter().any(
                |step| matches!(step, Step::Read(read) if read.follow || read.delivery.streams()),
            );
            if rows.access() != crate::commands::ToolAccess::Read || rows.wait.is_some() || streams
            {
                return Err(Failure::bad_request(
                    "--read-only requires finite read-only rows without wait or follow",
                ));
            }
        }
        return Ok(ReadyCall::Rows(rows));
    }
    if read_only {
        return Err(Failure::bad_request("--read-only takes only rows requests"));
    }
    if command.cli.hidden() || command.read_stdin.is_some() || command.deliver.is_some() {
        return Err(Failure::bad_request(format!(
            "{} requires its dedicated command",
            command.name
        )));
    }
    if command.name == "status" {
        let status = crate::protocol::status::Arguments::deserialize(&call.arguments)
            .map_err(Failure::bad_request)?;
        if status.watch || status.line {
            return Err(Failure::bad_request(
                "use status directly for --watch or --line",
            ));
        }
    }
    Ok(ReadyCall::Command(command))
}

pub(crate) fn run_ready(
    ready: &crate::invocation::Ready,
    json: bool,
    output: crate::config::OutputConfig,
    client: impl FnOnce() -> Result<crate::config::Client, ExitCode>,
) -> ExitCode {
    let call = match ready_request(&ready.payload, std::io::stdin().lock()) {
        Ok(call) => call,
        Err(error) => return fail_with(output, json, &error.error, &[]),
    };
    let delivery = match admit_ready(&call, ready.read_only || ready.socket.is_some()) {
        Ok(delivery) => delivery,
        Err(error) => return fail_with(output, json, &error.error, &[]),
    };
    let client = match client() {
        Ok(client) => client,
        Err(exit) => return exit,
    };
    match delivery {
        ReadyCall::Rows(rows) => {
            run_line::ready(&call, rows, json, ready.socket.as_deref(), &client)
        }
        ReadyCall::Command(command) => {
            let values = ParsedCommand {
                json,
                ..command_call(command, call)
            };
            request(command, &values, &client)
        }
    }
}

/// Runs the command a command line chose, loading only the configuration
/// it needs: none, the client's, or the whole deployment.
pub(crate) fn run_command(
    words: &[String],
    matches: &ArgMatches,
    output: crate::config::OutputConfig,
    client: impl FnOnce() -> Result<crate::config::Client, ExitCode>,
    startup: impl FnOnce() -> Result<crate::config::Startup, ExitCode>,
) -> ExitCode {
    let (command, mut values) = match command_values(words, matches, output) {
        Ok(values) => values,
        Err(exit) => return exit,
    };
    let json = values.json;
    if let Some(read_stdin) = command.read_stdin {
        match read_stdin() {
            Ok(arguments) => values.request.arguments = arguments,
            Err(failure) => return fail_with(output, json, &failure.error, &[]),
        }
    }
    match command.run {
        // The arguments are decoded before any configuration loads, so a
        // malformed command line fails even where the configuration would.
        CommandRunner::Local(local) => match local.prepare(command, &values) {
            Err(error) => fail(output, json, polylogue_model::Code::BadRequest, &error),
            Ok(Prepared::Alone(run)) => run(output, json),
            Ok(Prepared::Client(run)) => match client() {
                Ok(client) => run(&client, json),
                Err(exit) => exit,
            },
            Ok(Prepared::Deployment(run)) => match startup() {
                Ok(startup) => run(&startup, json),
                Err(exit) => exit,
            },
        },
        // Help and the other answers computed here need no configuration,
        // no archive and no daemon: they are what a person runs when the
        // configuration is broken.
        CommandRunner::Daemon(_)
            if command.answer_here.is_some()
                && command.deliver.is_none()
                && command.output.is_none() =>
        {
            answered_here(command, &values, output)
        }
        CommandRunner::Daemon(_) => match client() {
            Ok(client) => request(command, &values, &client),
            Err(exit) => exit,
        },
    }
}

/// A command answered in this process from its arguments alone.
fn answered_here(
    cmd: &'static Command,
    values: &ParsedCommand,
    policy: crate::config::OutputConfig,
) -> ExitCode {
    let call = &values.request;
    if let Err(failure) = crate::daemon::handler::policy(
        cmd,
        &call.arguments,
        polylogue_model::authorship::Channel::Cli,
    )
    .and_then(|row_policy| crate::daemon::handler::refused_options(cmd, &row_policy, call))
    {
        return fail_with(policy, values.json, &failure.error, &[]);
    }
    let answer_here = cmd.answer_here.expect("answered here");
    let answer = match answer_here(&call.arguments, call.cursor.as_deref()) {
        Ok(value) => Answer::ok(value),
        Err(failure) => Answer::error(failure.error),
    };
    show(cmd, values, answer, policy, None)
}

/// Bare `polylogue`: `status`, with the options of the line it takes
/// (`--json`, `--deadline`, `--request-id`, `--wait`).
pub(crate) fn bare_status(
    line: &command_surface::Request<crate::protocol::line::Rows>,
    client: &crate::config::Client,
) -> ExitCode {
    let command = crate::commands::command("status").expect("status is a command");
    let mut arguments = serde_json::json!({});
    if let Some(wait) = &line.arguments.wait {
        arguments["wait"] = wait.as_str().into();
    }
    let mut call = RunnableRequest::new(command.name, arguments, &line.request_id);
    call.deadline = line.deadline;
    call.format = line.format;
    request(command, &command_call(command, call), client)
}

/// A complete request as the parsed form of its command's words.
fn command_call(command: &Command, request: RunnableRequest) -> ParsedCommand {
    let spec = crate::commands::declarations()
        .spec_named(command.name)
        .expect("declared command");
    ParsedCommand {
        json: request.format == command_surface::Format::Json,
        request,
        kind: spec.kind.clone(),
        calling_process: Default::default(),
    }
}

/// Sends a daemon command's request and prints its answer.
fn request(
    cmd: &'static Command,
    values: &ParsedCommand,
    client: &crate::config::Client,
) -> ExitCode {
    let policy = client.output;
    let json = values.json;
    let call = &values.request;
    // The request is checked here as the daemon checks it, so a refusal
    // needs no daemon.
    if let Err(failure) = crate::daemon::handler::policy(
        cmd,
        &call.arguments,
        polylogue_model::authorship::Channel::Cli,
    )
    .and_then(|row_policy| crate::daemon::handler::refused_options(cmd, &row_policy, call))
    {
        return fail_with(policy, json, &failure.error, &[]);
    }
    if let Some(deliver) = cmd.deliver {
        return deliver(values, client, call);
    }
    let root = client.archive.clone();
    let answer = if let Some(answer_here) = cmd.answer_here {
        match answer_here(&call.arguments, call.cursor.as_deref()) {
            Ok(value) => Answer::ok(value),
            Err(failure) => Answer::error(failure.error),
        }
    } else {
        // `call_ready` answers a passed deadline as a deadline failure.
        match crate::client::call_ready(&crate::client::Address::of(&client.paths, &root), call) {
            Ok(r) => r,
            Err(e) => return fail(policy, json, polylogue_model::Code::Io, &e.to_string()),
        }
    };
    show(cmd, values, answer, policy, Some(client))
}

/// Prints a command's answer; `client` is needed only by a command with its
/// own output.
fn show(
    cmd: &'static Command,
    values: &ParsedCommand,
    answer: Answer<serde_json::Value>,
    policy: crate::config::OutputConfig,
    client: Option<&crate::config::Client>,
) -> ExitCode {
    let json = values.json;
    let outcome_code = answer.exit_code();
    if json && cmd.output.is_none() {
        return json_answer(&answer, policy);
    }
    if answer.is_error() {
        return fail_answer(policy, json, &answer);
    }
    // JSON passes the answer through as received; anything that reads the
    // value first checks it is the operation's declared type.
    if let Err(failure) = crate::commands::declarations().validate_answer(cmd.name, &answer) {
        let mismatch = crate::protocol::protocol_mismatch(cmd.name, failure.message);
        return fail_with(policy, json, &mismatch, &[]);
    }
    match (cmd.output, client) {
        (Some(output), Some(client)) => output(values, &answer, client, json),
        _ => {
            match crate::commands::declarations().render_text(cmd.name, &answer, style(policy)) {
                Ok(text) => print!("{text}"),
                Err(failure) => return fail_with(policy, json, &failure, &[]),
            }
            notes(
                &crate::protocol::notes(&answer).cloned().collect::<Vec<_>>(),
                policy,
            );
            if cmd.name == "import" {
                for next in &answer.envelope.next {
                    let line = match crate::commands::declarations().cli_command(&next.request) {
                        Ok(line) => line,
                        Err(failure) => return fail_with(policy, json, &failure, &[]),
                    };
                    eprint!(
                        "{}",
                        crate::print::diagnostic(&next.label, &line, None, policy.stderr_color())
                    );
                }
            }
            ExitCode::from(outcome_code)
        }
    }
}

/// Notes go to standard error, so standard output stays the value alone.
fn notes(notes: &[String], output: crate::config::OutputConfig) {
    for note in notes {
        eprint!(
            "{}",
            crate::print::diagnostic("note", note, None, output.stderr_color())
        );
    }
}

/// How text for standard output is styled under `output`.
fn style(output: crate::config::OutputConfig) -> TextStyle {
    if output.stdout_color() {
        TextStyle::Ansi
    } else {
        TextStyle::Plain
    }
}

/// `status`: the view, the whole answer with `--json`, or with `--line` the
/// one line a status bar shows (`up to date · 3 running · 1 waiting 7m ·
/// claude-code 5h 61%`). `--watch`
/// asks the daemon again every two seconds and redraws the view.
pub fn status_output(
    values: &ParsedCommand,
    answer: &Answer<Value>,
    client: &crate::config::Client,
    json: bool,
) -> ExitCode {
    let arguments = match crate::protocol::status::Arguments::deserialize(&values.request.arguments)
    {
        Ok(arguments) => arguments,
        Err(error) => {
            return fail(
                client.output,
                json,
                polylogue_model::Code::Internal,
                &error.to_string(),
            );
        }
    };
    if arguments.watch {
        return watch_status(values, &arguments, answer, client, json);
    }
    let mut status = match status_answer(answer) {
        Ok(status) => status,
        Err(error) => {
            return fail(
                client.output,
                json,
                polylogue_model::Code::Internal,
                &error.to_string(),
            );
        }
    };
    if !arguments.line {
        if json {
            return json_answer(answer, client.output);
        }
        let verification = status.verification.take();
        print!("{}", status_view(&status, client, &arguments));
        if let Some(found) = verification {
            print!(
                "{}",
                crate::print::verification(&found, style(client.output))
            );
        }
        return ExitCode::from(answer.exit_code());
    }
    let line = polylogue_render::terminal::escape(&status.headline.line);
    if json {
        println!("{}", serde_json::json!({ "line": line }));
    } else {
        println!("{line}");
    }
    ExitCode::from(answer.exit_code())
}

fn status_answer(answer: &Answer<Value>) -> serde_json::Result<crate::protocol::status::Answer> {
    let data = answer
        .value()
        .expect("output handlers receive answers with values");
    crate::protocol::status::Answer::deserialize(data)
}

/// `status` as a model reads it over MCP: the plain view without a width,
/// or with `line` its one line, its times relative to when the daemon read
/// its figures.
pub(crate) fn status_text(value: &Value, arguments: &Value) -> String {
    let (Ok(status), Ok(arguments)) = (
        crate::protocol::status::Answer::deserialize(value),
        crate::protocol::status::Arguments::deserialize(arguments),
    ) else {
        return polylogue_render::terminal::json(value, true);
    };
    if arguments.line {
        return polylogue_render::terminal::escape(&status.headline.line) + "\n";
    }
    let now_ms = match &status.figures_from {
        crate::protocol::status::FiguresFrom::Snapshot { read_at } => read_at.unix_ms(),
        crate::protocol::status::FiguresFrom::NotReadYet { .. } => {
            jiff::Timestamp::now().as_millisecond()
        }
    };
    status_view::render(
        &status,
        &status_view::View {
            style: TextStyle::Plain,
            width: usize::MAX,
            now_ms,
            zone: &jiff::tz::TimeZone::UTC,
            whole_log: arguments.log,
            details: arguments.details,
        },
    )
}

/// The status view of `status` at the terminal's width.
fn status_view(
    status: &crate::protocol::status::Answer,
    client: &crate::config::Client,
    arguments: &crate::protocol::status::Arguments,
) -> String {
    let width = if std::io::IsTerminal::is_terminal(&std::io::stdout()) {
        // A terminal that reports no size (a pseudo-terminal nobody sized)
        // uses a conventional terminal width.
        crossterm::terminal::size()
            .ok()
            .filter(|(columns, _)| *columns > 0)
            .map_or(100, |(columns, _)| usize::from(columns))
    } else {
        usize::MAX
    };
    status_view::render(
        status,
        &status_view::View {
            style: style(client.output),
            width,
            now_ms: client.clock.now().as_millisecond(),
            zone: &client.zone(),
            whole_log: arguments.log,
            details: arguments.details,
        },
    )
}

/// Redraws the status view every two seconds until interrupted. Each frame
/// is a new request; the daemon keeps nothing between them.
fn watch_status(
    values: &ParsedCommand,
    arguments: &crate::protocol::status::Arguments,
    first: &Answer<Value>,
    client: &crate::config::Client,
    json: bool,
) -> ExitCode {
    if json || style(client.output) != TextStyle::Ansi {
        return fail(
            client.output,
            json,
            polylogue_model::Code::BadRequest,
            "--watch redraws the view on a color terminal; without one, run `polylogue status` as often as needed",
        );
    }
    let daemon = crate::client::Address::of(&client.paths, &client.archive);
    let mut answer = first.clone();
    loop {
        let frame = match &answer.outcome {
            command_surface::Outcome::Error(error) => {
                crate::print::diagnostic("", &error.message, None, client.output.stdout_color())
            }
            _ => match status_answer(&answer) {
                Ok(status) => status_view(&status, client, arguments),
                Err(error) => error.to_string(),
            },
        };
        {
            use std::io::Write as _;
            let mut out = std::io::stdout().lock();
            if let Err(error) = write!(out, "\x1b[H\x1b[2J{frame}").and_then(|()| out.flush()) {
                return fail(
                    client.output,
                    json,
                    polylogue_model::Code::Io,
                    &error.to_string(),
                );
            }
        }
        std::thread::sleep(std::time::Duration::from_secs(2));
        answer = match crate::client::call_ready(&daemon, &values.request) {
            Ok(answer) => answer,
            Err(error) => {
                return fail(
                    client.output,
                    json,
                    polylogue_model::Code::Io,
                    &error.to_string(),
                );
            }
        };
    }
}

/// Reopens a session in its harness: with `replace` this process becomes
/// the harness, otherwise it waits for it. Its exit status is the
/// harness's; a session with no way to reopen it here is `refused` and a
/// harness that cannot be started is `io`.
fn run_plan(plan: &crate::resume::Plan, output: crate::config::OutputConfig, replace: bool) -> u8 {
    use std::os::unix::process::CommandExt;
    let refused = |reason: &str| {
        let message = format!(
            "{reason}; continue with context instead: {}",
            crate::print::command_line(&plan.context_assisted)
        );
        failure_status(output, polylogue_model::Code::Refused, &message)
    };
    let Some(resume) = &plan.harness_command else {
        if let Some(unsafe_id) = crate::resume::unsafe_native_id(&plan.session) {
            return refused(&unsafe_id.to_string());
        }
        return refused("this session has no harness resume");
    };
    // The harness reopens the session from its resume directory; the CLI's
    // own directory would reopen nothing or the wrong project.
    let dir = match resume.cwd.as_deref() {
        Some(dir) if std::path::Path::new(dir).is_dir() => dir,
        Some(dir) => return refused(&format!("directory_missing: {dir} does not exist here")),
        None => {
            return refused("directory_unknown: the session recorded no directory to resume in");
        }
    };
    let mut cmd = std::process::Command::new(&resume.program);
    cmd.args(&resume.args).current_dir(dir);
    let error = if replace {
        cmd.exec()
    } else {
        use std::os::unix::process::ExitStatusExt as _;
        match cmd.status() {
            // A harness killed by a signal exits as a shell reports it: 128 + signal.
            Ok(status) => {
                return status
                    .code()
                    .or_else(|| status.signal().map(|signal| 128 + signal))
                    .and_then(|code| u8::try_from(code).ok())
                    .unwrap_or(1);
            }
            Err(error) => error,
        }
    };
    failure_status(
        output,
        polylogue_model::Code::Io,
        &format!("could not run {}: {error}", resume.program),
    )
}

/// Prints a failure for a person and returns its exit status.
fn failure_status(
    output: crate::config::OutputConfig,
    code: polylogue_model::Code,
    message: &str,
) -> u8 {
    let failure = crate::protocol::failure(code, message);
    fail_with(output, false, &failure, &[]);
    failure.kind.exit_code()
}

/// A failure made here, before or instead of a daemon answer.
pub(crate) fn fail(
    output: crate::config::OutputConfig,
    json: bool,
    code: polylogue_model::Code,
    message: &str,
) -> ExitCode {
    fail_with(output, json, &crate::protocol::failure(code, message), &[])
}

/// Why output made from several replies ended early.
#[derive(Debug)]
pub(crate) enum Stop {
    /// The daemon refused one of the requests.
    Refused(Box<Answer<Value>>),
    /// What went wrong in this process.
    Local(String),
}

impl<T: ToString> From<T> for Stop {
    fn from(message: T) -> Self {
        Self::Local(message.to_string())
    }
}

impl Stop {
    /// The answer to print; a local failure has the code of its output.
    pub(crate) fn answer(self, code: polylogue_model::Code) -> Answer<Value> {
        match self {
            Self::Refused(answer) => *answer,
            Self::Local(message) => Answer::error(crate::protocol::failure(code, message)),
        }
    }
}

/// One printer for every failure: the whole answer for programs; for a
/// person, the code, the message, the corrected query and the notes.
pub(crate) fn fail_with(
    output: crate::config::OutputConfig,
    json: bool,
    failure: &command_surface::Failure,
    notes: &[String],
) -> ExitCode {
    let answer = command_surface::Answer::<Value> {
        outcome: command_surface::Outcome::Error(failure.clone()),
        envelope: command_surface::Envelope {
            notes: notes.to_vec(),
            ..Default::default()
        },
    };
    fail_answer(output, json, &answer)
}

pub(crate) fn fail_answer(
    output: crate::config::OutputConfig,
    json: bool,
    answer: &command_surface::Answer<Value>,
) -> ExitCode {
    if json {
        return json_answer(answer, output);
    }
    eprint!("{}", crate::print::failure(answer, output.stderr_color()));
    ExitCode::from(answer.exit_code())
}

fn json_answer(answer: &Answer<Value>, output: crate::config::OutputConfig) -> ExitCode {
    match run_line::write_json(answer) {
        Ok(()) => ExitCode::from(answer.exit_code()),
        Err(error) => fail(
            output,
            false,
            polylogue_model::Code::ReadOutput,
            &error.to_string(),
        ),
    }
}

#[cfg(test)]
mod tests;
