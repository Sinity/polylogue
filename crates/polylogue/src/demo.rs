//! A guided tour through everyday commands over a separate Morrow archive.

mod files;

use crate::commands::{self, LocalCall};
use crate::daemon::service;
use command_surface::RunnableRequest;
use polylogue_engine::Config;
use serde::Serialize;
use serde_json::{Value, json};
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, Instant};

const PARSER: &str = "claude-code:7f3a2c10-0002-4000-8000-000000000002";
const RESUME: &str = "claude-code:7f3a2c10-0004-4000-8000-000000000004";

#[derive(Serialize)]
struct TourStep {
    title: &'static str,
    description: &'static str,
    command: String,
    command_line: String,
    arguments: Value,
    result: Value,
    seconds: f64,
    text: String,
}

#[derive(Serialize)]
struct Tour {
    preparation_seconds: f64,
    first_query_seconds: f64,
    steps: Vec<TourStep>,
    transcript: String,
}

pub fn tour(
    arguments: crate::cli::local::arguments::Tour,
    call: &LocalCall<'_>,
) -> Result<ExitCode, ExitCode> {
    let startup = (call.startup)()?;
    let json = call.parsed.json;
    match run(Path::new(&arguments.directory), &startup) {
        Ok(tour) => {
            if json {
                println!("{}", polylogue_render::terminal::json(&tour, true));
            } else if startup.client.output.stdout_terminal {
                let transcript = Path::new(&arguments.directory).join("transcript.md");
                let preview = format!(
                    "# Morrow tour\n\nRead the ten worked examples in {}.\n\nStart the example archive in another terminal\n{}\n\nFind the date decision here\n{}",
                    transcript.display(),
                    daemon_line(),
                    tour.steps[0].command_line
                );
                println!("{}", polylogue_render::terminal::escape(&preview));
            } else {
                print!("{}", polylogue_render::terminal::escape(&tour.transcript));
            }
            Ok(ExitCode::SUCCESS)
        }
        Err(error) => Err(crate::cli::fail(
            startup.client.output,
            json,
            polylogue_model::Code::Demo,
            &error,
        )),
    }
}

fn run(directory: &Path, startup: &crate::config::Startup) -> Result<Tour, String> {
    let preparing = Instant::now();
    // Creation is exclusive: a tour never changes an existing directory.
    fs::create_dir(directory).map_err(|e| format!("create a new tour directory: {e}"))?;
    // Keep a declared short alias usable by the daemon's Unix socket.
    // Archive identity is resolved separately by its owning configuration.
    let directory = std::path::absolute(directory).map_err(|e| e.to_string())?;
    let archive = directory.join("archive");
    polylogue_render::commands::select_archive(archive.to_str().ok_or("tour path must be UTF-8")?);
    let home = directory.join("home");
    for (name, bytes) in files::FILES {
        let path = home.join(name);
        fs::create_dir_all(path.parent().ok_or("example file has no parent")?)
            .map_err(|e| e.to_string())?;
        fs::write(path, bytes).map_err(|e| e.to_string())?;
    }
    let config = Config {
        clock: startup.client.clock.clone(),
        roots: polylogue_engine::Roots::new(home),
        workers: 2,
        reader_memory_bytes: 64 << 20,
        bytes_in_flight: 64 << 20,
        machine: startup.engine.machine.clone(),
        host: startup.engine.host.clone(),
        chunk: 64 << 20,
        live_every: Duration::from_secs(2),
        capture_stall_after: polylogue_engine::STALLED_AFTER,
        replace_above: 1 << 30,
        captures: true,
    };
    let day = query_language::time::DaySetting::new(
        jiff::tz::TimeZone::UTC,
        jiff::civil::Time::constant(0, 0, 0, 0),
    )
    .map_err(|e| e.to_string())?;
    let deployment = startup
        .config
        .standalone_for_archive(archive, day)
        .map_err(|e| e.to_string())?;
    let mut runtime = service::start(
        deployment,
        config,
        polylogue_engine::Lifetime::UntilStopped,
        startup.client.programs.clone(),
        &Default::default(),
    )
    .map_err(|e| e.to_string())?;
    // Tour reads need the bundled SDK files as well as the explicit exports.
    // An import answers for its own inputs, independently of background work.
    // A loop that ended changes its status no more: look at the workers
    // each second the status has not changed.
    loop {
        let idle = runtime.daemon.status.wait_for(
            std::time::Instant::now() + Duration::from_secs(1),
            |status| status.times_idle > 0 && !status.busy,
        );
        if let Some(status) = idle {
            if !status.last_report.errors.is_empty() {
                return Err(polylogue_model::Failure::joined(&status.last_report.errors)
                    .map(|failure| failure.message)
                    .unwrap_or_default());
            }
            break;
        }
        if let Some(failure) = runtime.worker_failure() {
            return Err(failure.into());
        }
    }
    let invoke = |request: &RunnableRequest| -> Result<Value, String> {
        let mut caller = crate::operation::Caller::local(
            command_surface::Via::Cli,
            runtime.daemon.archive.stop().child(),
        );
        caller.cwd = Some(directory.clone());
        let (_, answer) =
            crate::daemon::handler::answer_collected(&runtime.daemon, request, &caller);
        crate::protocol::into_value(answer).map_err(|failure| {
            format!(
                "{}: {}: {}",
                request.operation,
                failure.code.as_deref().unwrap_or_default(),
                failure.message
            )
        })
    };
    invoke(&RunnableRequest::new(
        "import",
        json!({"paths": [
            "home/exports/chatgpt/conversations.json",
            "home/exports/claude-ai/conversations.json",
            "home/exports/polylogue/delivery.jsonl",
        ]}),
        polylogue_store::user_writes::new_request_id(),
    ))?;
    // An import answers when its files are read; their text enters the search
    // index a moment later.
    let written = runtime.daemon.writer().flush().map_err(|e| e.to_string())?;
    if let Some(failure) = polylogue_model::Failure::joined(&written.errors) {
        return Err(failure.message);
    }
    let preparation_seconds = preparing.elapsed().as_secs_f64();
    let mut steps = Vec::new();
    for (title, description, request) in walkthrough() {
        let started = Instant::now();
        let result = invoke(&request)?;
        let seconds = started.elapsed().as_secs_f64();
        let command_line = typed_line(&request);
        let text = commands::declarations()
            .render_text(
                &request.operation,
                &command_surface::Answer::ok(result.clone()),
                command_surface::TextStyle::Plain,
            )
            .map_err(|failure| failure.message)?;
        steps.push(TourStep {
            title,
            description,
            command: request.operation,
            command_line,
            arguments: request.arguments,
            result,
            seconds,
            text,
        });
    }
    let first_query_seconds = steps.first().ok_or("tour has no steps")?.seconds;
    let daemon = daemon_line();
    let mut transcript = format!(
        "# Morrow tour\n\nSynthetic work on a date parser. Preparation: {preparation_seconds:.3}s. First query: {first_query_seconds:.3}s.\n\nTo try the examples, run this in another terminal and leave it open.\n\n{daemon}\n\n"
    );
    for step in &steps {
        use std::fmt::Write;
        writeln!(
            transcript,
            "## {}\n\n{}\n\n{}\n\n{}\n",
            step.title, step.description, step.command_line, step.text
        )
        .map_err(|e| e.to_string())?;
    }
    runtime.shutdown().map_err(|e| e.to_string())?;
    fs::write(directory.join("transcript.md"), &transcript).map_err(|e| e.to_string())?;
    Ok(Tour {
        preparation_seconds,
        first_query_seconds,
        steps,
        transcript,
    })
}

fn daemon_line() -> String {
    polylogue_render::commands::in_this_archive("polylogue daemon --no-sources".into())
}

/// The line a reader types for `request`. The tour has used the request's ID
/// for its own write, so the line carries none and each run is a new request.
fn typed_line(request: &RunnableRequest) -> String {
    crate::protocol::person_line(request).replacen(
        &format!(" --request-id {} --", request.request_id),
        "",
        1,
    )
}

fn walkthrough() -> impl Iterator<Item = (&'static str, &'static str, RunnableRequest)> {
    [
        (
        "Find the date decision",
        "Search human messages for chrono. Morrow has two matches: the parser decision and a README request.",
        json!({"selection": "messages where written_by:human chrono"}),
        ),
        (
        "Read the parser session",
        "Read the session around the decision, including the assistant's account of its work.",
        json!({"selection": format!("session:{PARSER}"), "steps": [{"verb": "read", "format": "markdown"}]}),
        ),
        (
        "Check recorded tool failures",
        "Structured outcomes record two failures: cargo test exited 101 and cargo clippy exited 1. An assistant's claim is prose; the outcome comes from the tool result.",
        json!({"selection": "tool_calls where outcome:error"}),
        ),
        (
        "Follow parent and child work",
        "The parser session has a subagent and a later continuation. Include every session kind when following its children.",
        json!({"selection": format!("sessions where kind:* parent:{PARSER}")}),
        ),
        (
        "Read the continuation with its parents",
        "Inherited messages appear with the continuation when requested.",
        json!({"selection": format!("session:{RESUME}"), "steps": [{"verb": "read", "show": ["inherited"], "format": "markdown"}]}),
        ),
        (
        "Keep unknown costs visible",
        "Four top-level sessions have unknown total cost, including both Codex sessions. Recorded token observations alone do not establish complete costs.",
        json!({"selection": "sessions where cost:unknown"}),
        ),
        (
        "Inspect usage",
        "Usage and cost come from the current catalog. The historical example price table is a separate illustration; unknown figures stay unknown.",
        json!({"selection": "sessions where kind:* | measure usage"}),
        ),
        (
        "Add a decision note",
        "Write a note only in this tour's archive.",
        json!({"selection": format!("session:{PARSER}"), "steps": [{"verb": "note", "as": "decision", "text": "Use chrono for date parsing."}]}),
        ),
        (
        "Read the note",
        "Notes can be retrieved independently of the conversation.",
        json!({"selection":format!("annotations where about:\"session:{PARSER}\"")}),
        ),
        (
        "Prepare takeover context",
        "Takeover carries the session's prompts and last answer for the next reader. It names the annotation without quoting it, because another author wrote it and the operator has not accepted it; the previous step still reads it.",
        json!({"selection": format!("session:{PARSER}"), "steps": [{"verb": "brief"}]}),
        ),
    ]
    .into_iter()
    .map(|(title, description, arguments)| {
        let request = RunnableRequest::new(
            "rows",
            arguments,
            polylogue_store::user_writes::new_request_id(),
        );
        (title, description, request)
    })
}

#[cfg(test)]
mod tests;
