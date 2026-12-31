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

#[derive(Serialize)]
struct TourStep {
    title: String,
    description: String,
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
                    "# Morrow tour\n\nRead the {} worked examples in {}.\n\nStart the example archive in another terminal\n{}\n\n{}\n{}",
                    tour.steps.len(),
                    transcript.display(),
                    daemon_line(),
                    tour.steps[0].title,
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
    for example in walkthrough()? {
        let request = example.request()?;
        let command_line = example.command_line();
        let started = Instant::now();
        let result = invoke(&request)?;
        let seconds = started.elapsed().as_secs_f64();
        let text = commands::declarations()
            .render_text(
                &request.operation,
                &command_surface::Answer::ok(result.clone()),
                command_surface::TextStyle::Plain,
            )
            .map_err(|failure| failure.message)?;
        steps.push(TourStep {
            title: example.title,
            description: example.description,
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

/// The fixture supplies ordinary CLI words. Parse them once as a new
/// invocation, and print those same words with the demo archive selected.
#[derive(serde::Deserialize)]
struct Example {
    title: String,
    description: String,
    args: Vec<String>,
}

impl Example {
    fn request(&self) -> Result<RunnableRequest, String> {
        crate::cli::line::parse(&self.args, false)
            .and_then(|line| line.sent())
            .map_err(|error| format!("{}: {}", self.title, error.message))
    }

    fn command_line(&self) -> String {
        let words = self
            .args
            .iter()
            .map(|arg| polylogue_render::shell_quote(arg))
            .collect::<Vec<_>>();
        polylogue_render::commands::in_this_archive(format!("polylogue {}", words.join(" ")))
    }
}

fn walkthrough() -> Result<Vec<Example>, String> {
    serde_json::from_str(include_str!("../../../examples/morrow/tour.json"))
        .map_err(|error| format!("Morrow tour: {error}"))
}

#[cfg(test)]
mod tests;
