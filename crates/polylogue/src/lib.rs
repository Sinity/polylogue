//! The `polylogue` application: daemon, CLI, MCP server, hook command and
//! browser-extension host. Archive reads and writes go through the daemon;
//! schema diff compares explicit local artifacts. A command that needs
//! the daemon exits with code 6 when it is not running.

mod actions;
mod advisory;
mod auth;
mod brief;
mod browser;
mod cli;
mod client;
mod commands;
mod completion;
mod config;
mod corpus;
mod daemon;
mod demo;
mod embeddings;
mod explain;
mod file_names;
#[doc(hidden)]
pub mod fuzz;
mod hook;
mod hosting;
mod inbox;
mod installation;
mod invocation;
mod live_acts;
mod live_events;
mod mailbox;
mod manifest;
mod mcp;
mod notices;
mod operation;
mod print;
mod protocol;
mod resume;
mod row_numbers;
mod runtime_dir;
mod socket;
mod study;
#[cfg(test)]
mod test_answers;
#[cfg(test)]
mod test_daemon;
mod wake;
mod web;

use invocation::Shape;
use std::process::ExitCode;

/// The unit tests run under the binary's allocator (`main.rs`).
#[cfg(all(test, feature = "mimalloc"))]
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// Exit code when the daemon refuses an archive that is not in this build's
/// format (sysexits' `EX_CONFIG`). Starting again cannot
/// help, so a service manager should not restart on it (systemd:
/// `RestartPreventExitStatus=78`).
pub const EXIT_SCHEMA_REFUSED: u8 = 78;

/// Exit code when the disk failed a sync of the archive (sysexits'
/// `EX_IOERR`). Writing stops for the rest of the boot, so a service manager
/// should not restart on it (systemd: `RestartPreventExitStatus=74`).
pub const EXIT_STORAGE_FAILED: u8 = 74;

/// The whole process: what the binary's `main` runs.
pub fn main() -> ExitCode {
    // A panic no `caught` takes is one error record naming its thread, with
    // its backtrace on the journal lines after it.
    polylogue_model::install_panic_hook(|thread, panic, backtrace| {
        polylogue_store::log!(error, "thread {thread} {panic}");
        for line in backtrace.lines() {
            polylogue_store::log!(progress, "  {line}");
        }
    });
    // Before any connection opens: SQLite reads the same two variables when
    // it starts and takes its error log only before then.
    polylogue_store::write_failure::install(polylogue_store::write_failure::SqliteEnvironment {
        sqlite_tmpdir: std::env::var_os("SQLITE_TMPDIR").map(Into::into),
        tmpdir: std::env::var_os("TMPDIR").map(Into::into),
    });
    polylogue_store::timing::record_threads();
    polylogue_store::log::set_performance_enabled(
        std::env::var_os("POLYLOGUE_LOG_PERFORMANCE").as_deref() == Some(std::ffi::OsStr::new("1")),
    );
    // Any other word keeps the usual level: a mistake in a diagnostic
    // setting must not stop the daemon.
    if let Some(level) = std::env::var_os("POLYLOGUE_FLIGHT") {
        match flight_level(&level) {
            Some(level) => daemon::execution::flight::collect(level),
            None => polylogue_store::log!(
                warning,
                "POLYLOGUE_FLIGHT is off, counters, samples or triggered; recording samples"
            ),
        }
    }
    run_with_writer_profile()
}

/// What `POLYLOGUE_FLIGHT` asks the daemon to record of its requests.
fn flight_level(text: &std::ffi::OsStr) -> Option<protocol::status::Collection> {
    use protocol::status::Collection;
    Some(match text.to_str()? {
        "off" => Collection::Off,
        "counters" => Collection::Counters,
        "samples" => Collection::Samples,
        "triggered" => Collection::Triggered,
        _ => return None,
    })
}

fn run_with_writer_profile() -> ExitCode {
    let Some(path) = std::env::var_os("POLYLOGUE_WRITER_PROFILE") else {
        return run();
    };
    let path = std::path::PathBuf::from(path);
    polylogue_store::activity::enable_writer_profile();
    let (stop, until) = std::sync::mpsc::channel::<()>();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            let tmp = path.with_extension("tmp");
            loop {
                let done = !matches!(
                    until.recv_timeout(std::time::Duration::from_secs(2)),
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout)
                );
                let profile = polylogue_store::activity::writer_profile();
                let result = std::fs::File::create(&tmp).and_then(|file| {
                    let mut file = std::io::BufWriter::new(file);
                    serde_json::to_writer(&mut file, &profile)?;
                    std::io::Write::flush(&mut file)?;
                    std::fs::rename(&tmp, &path)
                });
                if let Err(error) = result {
                    eprintln!("writer profile: {error}");
                    break;
                }
                if done {
                    break;
                }
            }
        });
        let result = run();
        drop(stop);
        result
    })
}

fn run() -> ExitCode {
    let process = config::ProcessInputs::capture();
    if let Ok(paths) = config::Paths::resolve(&process.environment) {
        protocol::wire::cache_identity_in(paths.runtime);
    }
    let arguments = std::env::args_os().collect::<Vec<_>>();
    let invocation = invocation::scan(&arguments, &process.environment);
    let start = Start {
        // A harness treats a non-zero hook exit as a refusal of its tool
        // call, so a hook that cannot start says why on stderr and exits 0.
        hook: matches!(invocation.shape, Shape::Hook),
        json: invocation.json,
        output: process.output,
    };
    // Completion offers what the arguments so far select, readable or not.
    if let Some(problem) = &invocation.problem
        && !matches!(invocation.shape, Shape::Completion(_))
    {
        return start.failed(&protocol::failure(
            polylogue_model::Code::BadRequest,
            problem,
        ));
    }
    if invocation.overrides.corpus.is_some()
        && let Err(error) = corpus::check_command(&invocation.shape)
    {
        return start.failed(&error.failure());
    }
    let words = &invocation.words;
    match &invocation.shape {
        Shape::Completion(completion) => complete(&process, &invocation, completion, &arguments),
        Shape::NativeHost => {
            client_pipe_signal();
            let startup = match load_startup(&process, &invocation, &start) {
                Ok(startup) => startup,
                Err(exit) => return exit,
            };
            browser::native::run(
                &startup.engine,
                startup.config.paths.socket(&startup.config.archive),
            )
        }
        // The scan has already recognized the whole invocation. Rendering
        // the summary needs no clap tree or schemas for unrelated replies.
        // Any options or topic still go through the ordinary command parser.
        Shape::Help if words.len() == 1 => {
            client_pipe_signal();
            print!(
                "{}",
                explain::print(&explain::summary(), cli::style(process.output))
            );
            ExitCode::SUCCESS
        }
        Shape::Help | Shape::Hook | Shape::Command(_) => {
            let mut argv = vec!["polylogue".to_owned()];
            argv.extend(words.iter().cloned());
            // `--help` and `-h` as the first word are `help`.
            let name = match &invocation.shape {
                Shape::Help => {
                    argv[1] = "help".into();
                    Some("help")
                }
                Shape::Command(Some(row)) => Some(row.name),
                _ => None,
            };
            if let Some(name) = name
                && let [command @ .., flag] = words.as_slice()
                && matches!(flag.as_str(), "--help" | "-h")
                && command.iter().map(String::as_str).eq(name.split(' '))
            {
                argv.truncate(1);
                argv.extend(["help".to_owned(), name.to_owned()]);
            }
            let matches = match cli::command().try_get_matches_from(&argv) {
                Ok(matches) => matches,
                Err(error) => {
                    client_pipe_signal();
                    if start.hook {
                        return hook_startup_error(error);
                    }
                    return cli::parse_error(error, process.output);
                }
            };
            if !keeps_sigpipe_ignored(&matches) {
                client_pipe_signal();
            }
            cli::run_command(
                &argv[1..],
                &matches,
                process.output,
                || load_client(&process, &invocation, &start),
                || load_startup(&process, &invocation, &start),
                || load_hook(&process, &invocation, &start),
            )
        }
        Shape::Ready(ready) => {
            client_pipe_signal();
            cli::run_ready(ready, invocation.json, process.output, || {
                load_client(&process, &invocation, &start)
            })
        }
        Shape::Line => {
            client_pipe_signal();
            let client = match load_client(&process, &invocation, &start) {
                Ok(client) => client,
                Err(exit) => return exit,
            };
            let parsed = match cli::line::parse(words, cli::run_line::terminal()) {
                Ok(parsed) => parsed,
                Err(error) => {
                    return cli::fail_with(process.output, invocation.json, &error.failure(), &[]);
                }
            };
            cli::run_line::run(parsed, &client)
        }
    }
}

/// How a failure before any command ran is reported.
struct Start {
    hook: bool,
    json: bool,
    output: config::OutputConfig,
}

impl Start {
    /// Exits with the failure's code from the failure table; a hook exits 0.
    fn failed(&self, failure: &command_surface::Failure) -> ExitCode {
        if self.hook {
            return hook_startup_error(&failure.message);
        }
        cli::fail_with(self.output, self.json, failure, &[])
    }
}

/// The configuration of the archive or corpus the invocation selects, and the
/// process inputs it was read from.
fn configured(
    process: &config::ProcessInputs,
    invocation: &invocation::Invocation,
) -> Result<(config::Client, config::ProcessInputs), config::Error> {
    let Some((process, overrides, corpus)) = corpus::confine(process, &invocation.overrides)?
    else {
        let client = config::Client::load(process, invocation.overrides.clone())?;
        return Ok((client, process.clone()));
    };
    let mut client = config::Client::load(&process, overrides)?;
    client.paths.corpus = Some(corpus);
    Ok((client, process))
}

/// The client's configuration: paths, the archive and output settings.
fn load_client(
    process: &config::ProcessInputs,
    invocation: &invocation::Invocation,
    start: &Start,
) -> Result<config::Client, ExitCode> {
    let client = configured(process, invocation)
        .map_err(|error| start.failed(&error.failure()))?
        .0;
    if invocation.overrides.archive.is_some() {
        let path = client.archive.to_str().ok_or_else(|| {
            start.failed(&protocol::failure(
                polylogue_model::Code::BadRequest,
                "cannot print a non-UTF-8 archive path in follow-up commands",
            ))
        })?;
        polylogue_render::commands::select_archive(path);
    }
    crate::client::remember_this_process(&process.environment);
    Ok(client)
}

/// The whole deployment, for the daemon and the commands that run the
/// engine in this process.
fn load_startup(
    process: &config::ProcessInputs,
    invocation: &invocation::Invocation,
    start: &Start,
) -> Result<config::Startup, ExitCode> {
    let startup = configured(process, invocation)
        .and_then(|(client, process)| config::Startup::extend(client, &process))
        .map_err(|error| start.failed(&error.failure()))?;
    crate::client::remember_this_process(&process.environment);
    Ok(startup)
}

/// What a harness hook reads of the configuration.
fn load_hook(
    process: &config::ProcessInputs,
    invocation: &invocation::Invocation,
    start: &Start,
) -> Result<hook::Setup, ExitCode> {
    let setup = match corpus::confine(process, &invocation.overrides) {
        Ok(None) => hook::Setup::load(process, invocation.overrides.clone()),
        Ok(Some((process, overrides, corpus))) => {
            hook::Setup::load(&process, overrides).map(|mut setup| {
                setup.paths.corpus = Some(corpus);
                setup
            })
        }
        Err(error) => Err(error),
    }
    .map_err(|error| start.failed(&error.failure()))?;
    crate::client::remember_this_process(&process.environment);
    Ok(setup)
}

/// Answers a shell's completion callback.
fn complete(
    process: &config::ProcessInputs,
    invocation: &invocation::Invocation,
    completion: &invocation::Completion,
    arguments: &[std::ffi::OsString],
) -> ExitCode {
    client_pipe_signal();
    // Unfinished words complete with what the arguments so far select.
    let client = configured(process, invocation)
        .ok()
        .map(|(client, _)| client);
    cli::completion::capture(cli::completion::Context {
        arguments: completion.arguments.clone(),
        index: completion.index,
        archive: client.as_ref().map(|client| client.archive.clone()),
        paths: client.map(|client| client.paths),
        prefix: completion.prefix.clone(),
    });
    let basename = arguments
        .first()
        .and_then(|argument| std::path::Path::new(argument).file_name())
        .unwrap_or(std::ffi::OsStr::new("polylogue"));
    let bin_name = basename.to_string_lossy().into_owned();
    let name = cli::completion::function_name(&bin_name);
    clap_complete::CompleteEnv::with_factory(move || {
        cli::command().name(name.clone()).bin_name(bin_name.clone())
    })
    .complete();
    ExitCode::SUCCESS
}

/// The daemon and `polylogue internal host` write to peers that may go away, so a
/// closed pipe is an error to them, never a reason to die.
fn keeps_sigpipe_ignored(matches: &clap::ArgMatches) -> bool {
    matches!(matches.subcommand_name(), Some("daemon"))
        || matches!(matches.subcommand(), Some(("internal", internal)) if internal.subcommand_name() == Some("host"))
}

fn client_pipe_signal() {
    // SAFETY: main selects the process mode before starting worker threads.
    #[allow(unsafe_code)]
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
}

fn hook_startup_error(error: impl std::fmt::Display) -> ExitCode {
    let text = error.to_string();
    let line = text
        .lines()
        .find(|line| !line.trim().is_empty())
        .unwrap_or("");
    eprintln!("polylogue hook: {}", line.trim_start_matches("error: "));
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests;

/// Operation schemas for the generated protocol reference.
pub fn operation_table() -> serde_json::Result<String> {
    serde_json::to_string_pretty(commands::declarations().descriptions())
}
