//! Commands that run in the calling process rather than in the daemon:
//! the daemon itself, the MCP server, the hook command, the browser host,
//! setup outside the archive and completions.

use polylogue_model::JsonExt as _;
pub mod arguments;
mod instructions;
mod shell;

use super::fail;
use crate::commands::Command;
use std::process::ExitCode;

pub fn daemon(
    _: &Command,
    v: &command_surface::ParsedCommand,
    startup: &crate::config::Startup,
    json: bool,
) -> ExitCode {
    // `validate_local` has checked the arguments against their type.
    let arguments: arguments::Daemon =
        serde_json::from_value(v.request.arguments.clone()).unwrap_or_default();
    let run = crate::daemon::server::DaemonRun {
        captures: !arguments.no_sources,
        prepared_index: arguments.prepared_index,
        lifetime: if arguments.until_idle {
            polylogue_engine::Lifetime::UntilIdle
        } else {
            polylogue_engine::Lifetime::UntilStopped
        },
    };
    let served = crate::daemon::server::serve(startup, run);
    let end = DaemonEnd::of(&served, polylogue_store::storage_failure::recorded());
    if let Some(ended) = end.recorded(&served) {
        let socket = startup.config.paths.socket(&startup.config.archive);
        let path = crate::daemon::phase::path(&socket);
        if let Err(error) = crate::daemon::phase::publish(
            &path,
            crate::daemon::phase::Phase::Ended,
            None,
            None,
            Some(ended),
        ) {
            eprintln!(
                "polylogue: record how the run ended at {}: {error}",
                path.display()
            );
        }
    }
    match &served {
        Ok(None) => {}
        Ok(Some(summary)) => {
            if json {
                match serde_json::to_string(summary) {
                    Ok(text) => println!("{text}"),
                    Err(error) => eprintln!("polylogue: the run summary: {error}"),
                }
            } else {
                print!("{}", super::print::idle_summary(summary));
            }
        }
        Err(e) => eprint!(
            "{}",
            super::print::diagnostic(
                "",
                &e.to_string(),
                None,
                startup.client.output.stderr_color()
            )
        ),
    }
    if let DaemonEnd::StorageFailed(failure) = &end {
        // A run that ended without an error still says why its exit is 74.
        if served.is_ok() {
            eprint!(
                "{}",
                super::print::diagnostic(
                    "",
                    &failure.to_string(),
                    None,
                    startup.client.output.stderr_color()
                )
            );
        }
        crate::daemon::storage_stop::remember(
            &startup.config.paths,
            &startup.config.archive,
            failure,
        );
    }
    ExitCode::from(end.exit_code())
}

/// How a daemon run ended. One value decides the exit status and whether
/// the boot is remembered as failed, so no way of stopping can skip either.
#[derive(Debug, PartialEq, Eq)]
enum DaemonEnd {
    /// This process recorded a failed sync of the archive. It comes first
    /// whatever else ended the run: a stop signal that arrives with the
    /// failure must not let the next start write again in this boot.
    StorageFailed(polylogue_store::storage_failure::StorageFailure),
    /// The start was refused because an earlier process of this boot
    /// recorded a storage failure.
    StorageFailedEarlier,
    /// The archive or the embeddings are in a format this build refuses,
    /// or `sinex.toml` asks for a mode this build does not run.
    ArchiveRefused,
    /// Another process holds the archive lock, or another archive's daemon
    /// reads the sources of this state directory.
    Locked,
    /// The daemon could not start serving, for a reason the failure table
    /// classifies: an archive directory it cannot create or open is `io`.
    StartFailed(command_surface::FailureKind),
    /// A run that served and then failed.
    Failed,
    /// Stopped by a signal, with nothing to report.
    Stopped,
    /// A run until idle ended; `complete` when it met no errors, since a
    /// run that met errors did not process everything it was given.
    Idle { complete: bool },
}

impl DaemonEnd {
    fn of(
        served: &Result<Option<polylogue_engine::RunSummary>, crate::daemon::server::ServeFailure>,
        recorded: Option<polylogue_store::storage_failure::StorageFailure>,
    ) -> Self {
        use crate::daemon::server::ServeFailure;
        if let Some(failure) = recorded {
            return Self::StorageFailed(failure);
        }
        let failed = match served {
            Ok(None) => return Self::Stopped,
            Ok(Some(summary)) => {
                return Self::Idle {
                    complete: summary.work.errors.is_empty(),
                };
            }
            Err(failed) => failed,
        };
        let inner = failed.error().get_ref();
        if inner.is_some_and(|inner| inner.is::<crate::daemon::storage_stop::StorageStopped>()) {
            return Self::StorageFailedEarlier;
        }
        if inner.is_some_and(|inner| inner.is::<crate::daemon::service::ModeRefused>()) {
            return Self::ArchiveRefused;
        }
        if inner.is_some_and(|inner| inner.is::<crate::daemon::state_lock::StateInUse>()) {
            return Self::Locked;
        }
        let store = inner.and_then(|inner| inner.downcast_ref::<polylogue_store::StoreError>());
        match store {
            Some(
                polylogue_store::StoreError::NewerSchema { .. }
                | polylogue_store::StoreError::OtherFormat { .. }
                | polylogue_store::StoreError::SchemaDiffers { .. }
                | polylogue_store::StoreError::ConversionRefused { .. }
                | polylogue_store::StoreError::OtherArchive { .. }
                | polylogue_store::StoreError::EarlierLayout { .. },
            ) => return Self::ArchiveRefused,
            Some(polylogue_store::StoreError::Locked { .. }) => return Self::Locked,
            _ => {}
        }
        match failed {
            ServeFailure::Run(_) => Self::Failed,
            ServeFailure::Start(error) => Self::StartFailed(match store {
                Some(store) => crate::protocol::store_failure(store).kind,
                None => crate::protocol::failure(polylogue_model::Code::Io, error.to_string()).kind,
            }),
        }
    }

    /// How the run ended, as the next start reports it; `None` where this
    /// process must not replace what is published: another daemon runs
    /// (`Locked`), or a storage failure is kept for the boot.
    fn recorded(
        &self,
        served: &Result<Option<polylogue_engine::RunSummary>, crate::daemon::server::ServeFailure>,
    ) -> Option<crate::protocol::status::RunEnd> {
        use crate::protocol::status::RunEnd;
        let message = || {
            served
                .as_ref()
                .err()
                .map(|failed| failed.to_string())
                .unwrap_or_default()
        };
        Some(match self {
            Self::Stopped | Self::Idle { .. } => RunEnd::Clean,
            Self::ArchiveRefused => RunEnd::Refused { reason: message() },
            Self::StartFailed(kind) => RunEnd::Failed {
                kind: kind.name().into(),
                message: message(),
            },
            Self::Failed => RunEnd::Failed {
                kind: served
                    .as_ref()
                    .err()
                    .and_then(|failed| failed.error().get_ref())
                    .and_then(|inner| inner.downcast_ref::<polylogue_store::StoreError>())
                    .map_or(command_surface::FailureKind::Io, |store| {
                        crate::protocol::store_failure(store).kind
                    })
                    .name()
                    .into(),
                message: message(),
            },
            Self::Locked | Self::StorageFailed(_) | Self::StorageFailedEarlier => return None,
        })
    }

    fn exit_code(&self) -> u8 {
        match self {
            Self::StorageFailed(_) | Self::StorageFailedEarlier => crate::EXIT_STORAGE_FAILED,
            Self::ArchiveRefused => crate::EXIT_SCHEMA_REFUSED,
            Self::StartFailed(kind) => kind.exit_code(),
            Self::Stopped | Self::Idle { complete: true } => 0,
            Self::Locked | Self::Failed | Self::Idle { complete: false } => 1,
        }
    }
}

pub fn mcp(
    _: &Command,
    _: &command_surface::ParsedCommand,
    client: &crate::config::Client,
    _: bool,
) -> ExitCode {
    let target = match &client.mcp_socket {
        Some(socket) => crate::client::Target::Socket(socket.clone()),
        None => crate::client::Target::Daemon(crate::client::Address::of(
            &client.paths,
            &client.archive,
        )),
    };
    let mut relaunch = client.mcp_relaunch.clone();
    if relaunch.command.is_none() {
        relaunch.arguments = std::env::args_os().skip(1).collect();
    }
    #[cfg(not(target_os = "linux"))]
    {
        relaunch.scratch = Some(client.paths.runtime_dir(&client.archive));
    }
    match crate::mcp::serve_stdio(target, relaunch) {
        Ok(()) => ExitCode::SUCCESS,
        // Standard output carries the MCP protocol, so the failure goes to
        // standard error as text.
        Err(error) => fail(
            client.output,
            false,
            polylogue_model::Code::Io,
            &format!("mcp: {error}"),
        ),
    }
}

pub fn hook(
    _: &Command,
    v: &command_surface::ParsedCommand,
    startup: &crate::config::Startup,
    _: bool,
) -> ExitCode {
    let arguments: arguments::Hook = match serde_json::from_value(v.request.arguments.clone()) {
        Ok(arguments) => arguments,
        Err(error) => {
            // A non-zero exit would block the harness's tool call.
            eprintln!("polylogue hook: {error}");
            return ExitCode::SUCCESS;
        }
    };
    crate::hook::run(arguments.harness, &arguments.event, startup)
}

pub fn assistant_event(
    _: &Command,
    parsed: &command_surface::ParsedCommand,
    client: &crate::config::Client,
    json: bool,
) -> ExitCode {
    use polylogue_model::Code;
    use std::io::Read as _;
    let args: arguments::AssistantEvent =
        serde_json::from_value(parsed.request.arguments.clone()).expect("validated arguments");
    if !args.stdin {
        return fail(
            client.output,
            json,
            Code::BadRequest,
            "assistant-event requires --stdin",
        );
    }
    let mut bytes = Vec::new();
    let max = polylogue_sources::assistant::MAX_FRAME;
    if let Err(error) = std::io::stdin()
        .lock()
        .take((max + 1) as u64)
        .read_to_end(&mut bytes)
    {
        return fail(client.output, json, Code::Io, &error.to_string());
    }
    if bytes.len() > max {
        return fail(
            client.output,
            json,
            Code::BadRequest,
            "assistant frame exceeds 512 KiB",
        );
    }
    let arguments = match serde_json::from_slice::<polylogue_sources::assistant::Frame>(&bytes) {
        Ok(frame) => serde_json::to_value(frame).expect("assistant frame serializes"),
        Err(error) => return fail(client.output, json, Code::BadRequest, &error.to_string()),
    };
    let request = command_surface::RunnableRequest {
        operation: "internal assistant-event".into(),
        arguments,
        ..parsed.request.clone()
    };
    let daemon = crate::client::Address::of(&client.paths, &client.archive);
    match crate::client::call_ready(&daemon, &request) {
        Ok(answer) if answer.is_error() => super::fail_answer(client.output, json, &answer),
        Ok(answer) => {
            if json {
                println!(
                    "{}",
                    serde_json::to_string(&answer).expect("answer serializes")
                );
            } else if let Some(receipt) = answer.value() {
                println!("{}", receipt);
            }
            ExitCode::from(answer.exit_code())
        }
        Err(error) => fail(client.output, json, Code::Io, &error.to_string()),
    }
}

pub fn web(
    _: &Command,
    _: &command_surface::ParsedCommand,
    client: &crate::config::Client,
    json: bool,
) -> ExitCode {
    open_reader(client, json)
}

pub fn browser_host(
    _: &Command,
    _: &command_surface::ParsedCommand,
    startup: &crate::config::Startup,
    _: bool,
) -> ExitCode {
    crate::browser::native::run(
        &startup.engine,
        startup.config.paths.socket(&startup.config.archive),
    )
}

/// `dev discover ROOT`: every file the daemon's discovery walk finds with
/// ROOT as home, newest first, one line each (one JSON object with
/// `--json`). It opens no archive and needs no daemon.
pub fn discover(
    _: &Command,
    v: &command_surface::ParsedCommand,
    startup: &crate::config::Startup,
    json: bool,
) -> ExitCode {
    use std::io::Write as _;
    let output = startup.client.output;
    let arguments: arguments::Discover = match serde_json::from_value(v.request.arguments.clone()) {
        Ok(arguments) => arguments,
        Err(error) => {
            return fail(
                output,
                json,
                polylogue_model::Code::BadRequest,
                &error.to_string(),
            );
        }
    };
    let root = match std::path::Path::new(&arguments.root).canonicalize() {
        Ok(root) => root,
        Err(error) => {
            return fail(
                output,
                json,
                polylogue_model::Code::Io,
                &format!("{}: {error}", arguments.root),
            );
        }
    };
    let engine = &startup.engine;
    let config = match polylogue_engine::Config::new(
        root,
        std::collections::BTreeMap::new(),
        engine.machine.clone(),
        engine.host.clone(),
        1,
        engine.clock.clone(),
    ) {
        Ok(config) => config,
        Err(error) => {
            return fail(
                output,
                json,
                polylogue_model::Code::BadRequest,
                &error.to_string(),
            );
        }
    };
    let mut out = std::io::stdout().lock();
    for file in polylogue_engine::collect::discover(&config) {
        let line = if json {
            serde_json::to_string(&file).expect("a discovered file serializes")
        } else {
            let kind = serde_json::to_value(file.kind).expect("a file kind serializes");
            format!(
                "{}\t{}\t{}\t{}",
                kind.as_str().unwrap_or_default(),
                file.origin,
                file.bytes,
                file.path.display()
            )
        };
        if writeln!(out, "{line}").is_err() {
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}

/// Install harness hooks, browser or shell integration, or Drive authorization.
pub fn install(
    _: &Command,
    v: &command_surface::ParsedCommand,
    startup: &crate::config::Startup,
    json: bool,
) -> ExitCode {
    install_with_output(
        v,
        startup,
        json,
        &mut std::io::stdout().lock(),
        &crate::auth::Drive::default(),
    )
}

fn install_with_output(
    v: &command_surface::ParsedCommand,
    startup: &crate::config::Startup,
    json: bool,
    output: &mut dyn std::io::Write,
    drive: &crate::auth::Drive,
) -> ExitCode {
    let arguments: arguments::Install = match serde_json::from_value(v.request.arguments.clone()) {
        Ok(arguments) => arguments,
        Err(error) => {
            return fail(
                startup.client.output,
                json,
                polylogue_model::Code::BadRequest,
                &error.to_string(),
            );
        }
    };
    let target = arguments.target.as_str();
    if arguments.instructions {
        return installed(
            startup,
            json,
            instructions::install(startup, &arguments, json, output),
            polylogue_model::Code::BadRequest,
        );
    }
    if matches!(target, "zsh" | "bash" | "fish") {
        return installed(
            startup,
            json,
            shell::install(startup, &arguments, json, output),
            polylogue_model::Code::BadRequest,
        );
    }
    if target == "chrome" {
        return install_chrome(startup, &arguments, json, output);
    }
    if target == "drive" {
        return install_drive(v, startup, &arguments, json, output, drive);
    }
    let Some(harness) = crate::hook::Harness::parse(target) else {
        return fail(
            startup.client.output,
            json,
            polylogue_model::Code::BadRequest,
            &format!(
                "`{target}` is not an install target; targets are claude-code, codex, gemini-cli, hermes, chrome, zsh, bash, fish and drive"
            ),
        );
    };
    if arguments.dry_run {
        let not_built = crate::protocol::not_built(
            &format!("install {target} --dry-run"),
            "installing.md#installing",
        );
        return fail(
            startup.client.output,
            json,
            polylogue_model::Code::NotBuilt,
            &not_built.message,
        );
    }
    let path = match arguments.settings {
        Some(path) => std::path::PathBuf::from(path),
        None => match crate::hook::settings_path(harness, &startup.engine) {
            Ok(path) => path,
            Err(message) => {
                return fail(
                    startup.client.output,
                    json,
                    polylogue_model::Code::BadRequest,
                    &message,
                );
            }
        },
    };
    match crate::hook::install(
        &path,
        harness,
        || crate::hook::probe_version(harness),
        !arguments.remove,
    ) {
        Ok(()) => {
            let result = if json {
                writeln!(
                    output,
                    "{}",
                    serde_json::json!({"removed":arguments.remove,"files":[path]})
                )
            } else {
                writeln!(
                    output,
                    "{} Polylogue's hooks {} {}",
                    if arguments.remove {
                        "removed"
                    } else {
                        "installed"
                    },
                    if arguments.remove { "from" } else { "in" },
                    path.display()
                )
            };
            match result {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => fail(
                    startup.client.output,
                    json,
                    polylogue_model::Code::Io,
                    &error.to_string(),
                ),
            }
        }
        Err(error) => fail(
            startup.client.output,
            json,
            polylogue_model::Code::Io,
            &error.to_string(),
        ),
    }
}

fn install_drive(
    parsed: &command_surface::ParsedCommand,
    startup: &crate::config::Startup,
    arguments: &arguments::Install,
    json: bool,
    output: &mut dyn std::io::Write,
    drive: &crate::auth::Drive,
) -> ExitCode {
    let result = (|| -> std::io::Result<()> {
        let archive = polylogue_store::paths::HomePaths::of(&startup.config.archive);
        let state = startup.engine.state_dir();
        let path = polylogue_engine::collectors::drive::token_path(&state);
        let (client_id, client_secret) =
            if arguments.remove || path.exists() || !archive.home().exists() {
                (None, None)
            } else {
                let pool = polylogue_store::ReadPool::observe_with_budget(
                    &archive,
                    1,
                    startup
                        .engine
                        .reader_memory_per_connection()
                        .map_err(std::io::Error::other)?,
                    startup.config.price_catalog(),
                )
                .map_err(std::io::Error::other)?;
                let reader = pool.reader().map_err(std::io::Error::other)?;
                let text = |key: &str| -> std::io::Result<Option<String>> {
                    Ok(
                        match reader
                            .setting_value(key, &startup.config.identity.machine)
                            .map_err(std::io::Error::other)?
                        {
                            Some(polylogue_model::settings::Value::Text(value)) => Some(value),
                            _ => None,
                        },
                    )
                };
                (text("drive.client_id")?, text("drive.client_secret")?)
            };
        let wait = match parsed.request.deadline {
            command_surface::Deadline::Default => Some(std::time::Duration::from_secs(600)),
            command_surface::Deadline::None => None,
            command_surface::Deadline::Milliseconds(ms) => {
                Some(std::time::Duration::from_millis(ms))
            }
        };
        let report = drive.install(
            &state,
            client_id.as_deref(),
            client_secret.as_deref(),
            arguments.remove,
            arguments.dry_run,
            wait,
        )?;
        if json {
            writeln!(
                output,
                "{}",
                serde_json::to_string(&report).map_err(std::io::Error::other)?
            )?;
        } else {
            use crate::auth::Installation;
            match report {
                Installation::Authorized { path } => {
                    writeln!(output, "Drive authorized; credentials: {}", path.display())?
                }
                Installation::AuthorizationDryRun { url, scope } => {
                    writeln!(output, "Authorize {scope}:\n{url}")?
                }
                Installation::Removed { path } => writeln!(
                    output,
                    "Drive authorization revoked and {} removed",
                    path.display()
                )?,
                Installation::RemovalDryRun { path } => writeln!(
                    output,
                    "would revoke Drive authorization and remove {}",
                    path.display()
                )?,
                Installation::NotAuthorized { path } => {
                    writeln!(output, "no Drive authorization at {}", path.display())?
                }
            }
        }
        Ok(())
    })();
    installed(startup, json, result, polylogue_model::Code::BadValue)
}

/// The exit of an installation: success, or its failure, where input the
/// caller can correct is `invalid` and anything else `io`.
fn installed(
    startup: &crate::config::Startup,
    json: bool,
    result: std::io::Result<()>,
    invalid: polylogue_model::Code,
) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => fail(
            startup.client.output,
            json,
            if error.kind() == std::io::ErrorKind::InvalidInput {
                invalid
            } else {
                polylogue_model::Code::Io
            },
            &error.to_string(),
        ),
    }
}

/// The shell code that asks this binary for completions while a person types.
fn completion_script(shell: &str, program: &str) -> Result<String, String> {
    let shells = clap_complete::env::Shells::builtins();
    let completer = shells
        .completer(shell)
        .ok_or_else(|| format!("unknown shell {shell:?}"))?;
    let mut registration = Vec::new();
    let name = super::completion::function_name(program);
    completer
        .write_registration("COMPLETE", &name, program, program, &mut registration)
        .map_err(|error| error.to_string())?;
    String::from_utf8(registration)
        .map(|registration| {
            let registration = registration.replace(
                "COMPLETE=\"zsh\"",
                "_POLYLOGUE_COMPLETE_PREFIX=\"$PREFIX\" COMPLETE=\"zsh\"",
            );
            let registration = if shell == "zsh" {
                registration.replacen('\n', "\nif (( ! $+functions[compdef] )); then\n    autoload -Uz compinit && compinit\nfi\n", 1)
            } else {
                registration
            };
            format!("{registration}{}", shell::picker_script(shell, program))
        })
        .map_err(|error| error.to_string())
}

/// The action of the command table's template, which every row replaces.
pub fn no_action(
    c: &Command,
    _: &command_surface::ParsedCommand,
    output: crate::config::OutputConfig,
    json: bool,
) -> ExitCode {
    fail(
        output,
        json,
        polylogue_model::Code::Internal,
        &format!("`{}` has no action in the command table", c.name),
    )
}

/// Chrome's and Chromium's host manifest directories under `config`. An
/// existing browser config directory gets the manifest; with none, Chrome's
/// does.
pub fn host_manifest_dirs(config: &std::path::Path) -> Vec<std::path::PathBuf> {
    let dirs: Vec<_> = ["google-chrome", "chromium"]
        .iter()
        .map(|b| config.join(b))
        .filter(|d| d.is_dir())
        .collect();
    let dirs = if dirs.is_empty() {
        vec![config.join("google-chrome")]
    } else {
        dirs
    };
    dirs.into_iter()
        .map(|d| d.join("NativeMessagingHosts"))
        .collect()
}

fn install_chrome(
    startup: &crate::config::Startup,
    arguments: &arguments::Install,
    json: bool,
    output: &mut dyn std::io::Write,
) -> ExitCode {
    let remove = arguments.remove;
    let dry_run = arguments.dry_run;
    let manifest = if remove {
        None
    } else {
        let id = arguments
            .extension_id
            .as_deref()
            .unwrap_or(crate::browser::native::CHROME_EXTENSION_ID);
        if id.len() != 32 || !id.bytes().all(|byte| (b'a'..=b'p').contains(&byte)) {
            return fail(
                startup.client.output,
                json,
                polylogue_model::Code::BadRequest,
                "`--extension-id` uses the 32 letters a through p shown in chrome://extensions",
            );
        }
        let program = arguments.program.as_deref().unwrap_or("polylogue");
        let binary = match browser_program(program) {
            Ok(binary) => binary,
            Err(error) => {
                return fail(
                    startup.client.output,
                    json,
                    polylogue_model::Code::Io,
                    &error.to_string(),
                );
            }
        };
        match serde_json::to_vec_pretty(&crate::browser::native::manifest(&binary, id)) {
            Ok(bytes) => Some(bytes),
            Err(error) => {
                return fail(
                    startup.client.output,
                    json,
                    polylogue_model::Code::Io,
                    &error.to_string(),
                );
            }
        }
    };
    let result = (|| -> std::io::Result<()> {
        if dry_run && !remove {
            let manifest = manifest.as_deref().expect("an install has a manifest");
            if json {
                let files: Vec<_> = host_manifest_dirs(&startup.config.paths.config)
                    .into_iter()
                    .map(|directory| directory.join(format!("{}.json", crate::browser::HOST_NAME)))
                    .collect();
                let content: serde_json::Value =
                    serde_json::from_slice(manifest).map_err(std::io::Error::other)?;
                return writeln!(
                    output,
                    "{}",
                    serde_json::json!({"dry_run": true, "files": files, "content": content})
                );
            }
            return output.write_all(manifest);
        }
        let mut changed = Vec::new();
        let name = format!("{}.json", crate::browser::HOST_NAME);
        for directory in host_manifest_dirs(&startup.config.paths.config) {
            let path = directory.join(&name);
            let file = crate::installation::File::read(&path).map_err(|error| {
                if path.is_symlink() {
                    std::io::Error::other(format!(
                        "{error}; print the managed manifest with `polylogue install chrome --dry-run`"
                    ))
                } else {
                    error
                }
            })?;
            if remove {
                let installed = file.current().is_some_and(installed_chrome_manifest);
                if !installed && file.backup().is_none() {
                    continue;
                }
                let restored = file.current().is_some() && file.current() == file.backup();
                if file.current().is_some() && !installed && !restored {
                    return Err(std::io::Error::other(format!(
                        "{} changed after installation; its original bytes remain in {}",
                        path.display(),
                        crate::installation::backup_path(&path).display()
                    )));
                }
                if !dry_run {
                    eprintln!("uninstalling {}", path.display());
                    file.restore()?;
                }
            } else {
                eprintln!("installing {}", path.display());
                file.write(manifest.as_deref().expect("an install has a manifest"))?;
            }
            changed.push(path);
        }
        if json {
            let mut report = serde_json::json!({"removed":remove,"files":changed});
            if dry_run {
                report["dry_run"] = true.into();
            }
            writeln!(output, "{report}")?;
        } else {
            let action = match (remove, dry_run) {
                (true, true) => "would uninstall",
                (true, false) => "uninstalled",
                (false, _) => "installed",
            };
            for path in &changed {
                writeln!(output, "{action} {}", path.display())?;
            }
            if changed.is_empty() {
                writeln!(output, "nothing to remove")?;
            }
        }
        Ok(())
    })();
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => fail(
            startup.client.output,
            json,
            polylogue_model::Code::Io,
            &error.to_string(),
        ),
    }
}

fn browser_program(program: &str) -> std::io::Result<std::path::PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    use std::path::{Path, PathBuf};

    let executable = |path: &Path| {
        std::fs::metadata(path)
            .is_ok_and(|file| file.is_file() && file.permissions().mode() & 0o111 != 0)
    };
    let path = if program.contains('/') {
        let path = PathBuf::from(program);
        executable(&path).then_some(path)
    } else {
        let search_path = std::env::var_os("PATH").unwrap_or_default();
        std::env::split_paths(&search_path)
            .map(|directory| directory.join(program))
            .find(|path| executable(path))
    };
    // Keep the wrapper's path even if it is a profile symlink.
    path.map(std::path::absolute).transpose()?.ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("executable browser host `{program}` was not found; use --program to name its wrapper"),
        )
    })
}

fn installed_chrome_manifest(bytes: &[u8]) -> bool {
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(bytes) else {
        return false;
    };
    let Some(binary) = value.get("path").and_then(serde_json::Value::as_str) else {
        return false;
    };
    let Some(origins) = value
        .get("allowed_origins")
        .and_then(serde_json::Value::as_array)
    else {
        return false;
    };
    if origins.len() != 1 {
        return false;
    }
    let Some(extension) = origins[0]
        .as_str()
        .and_then(|origin| origin.strip_prefix("chrome-extension://"))
        .and_then(|origin| origin.strip_suffix('/'))
    else {
        return false;
    };
    serde_json::to_vec_pretty(&crate::browser::native::manifest(
        std::path::Path::new(binary),
        extension,
    ))
    .is_ok_and(|expected| expected == bytes)
}

/// Opens the web reader: reads the running daemon's port and token, checks
/// that the port's listener is this user's, and opens `/auth#<token>` in
/// the browser. The fragment never reaches a server log or history.
fn open_reader(client: &crate::config::Client, json: bool) -> ExitCode {
    use crate::web::access;
    let root = client.archive.clone();
    let auth = match access::reader_url(&client.paths, &root) {
        Ok(url) => url,
        Err(error) => {
            let socket = client.paths.socket(&root);
            return match crate::socket::connect(&socket) {
                Err(down) if crate::client::is_down(&down) => super::fail_with(
                    client.output,
                    json,
                    &crate::protocol::refusal(&crate::daemon::phase::not_running(&socket)),
                    &[],
                ),
                _ => fail(
                    client.output,
                    json,
                    polylogue_model::Code::ReaderUnavailable,
                    &format!("the running daemon serves no web reader ({error})"),
                ),
            };
        }
    };
    let url = auth.split("auth#").next().unwrap_or(&auth);
    let opened = std::process::Command::new("xdg-open")
        .arg(&auth)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if json {
        println!("{}", serde_json::json!({ "url": url, "opened": opened }));
    } else if opened {
        println!("opened {url}");
    } else {
        // The operator's own terminal: the sign-in link may be shown here.
        eprint!(
            "{}",
            super::print::diagnostic(
                "",
                &format!("could not start a browser; open {auth}"),
                None,
                client.output.stderr_color()
            )
        );
    }
    ExitCode::SUCCESS
}

/// `polylogue internal host`: holds a hosted agent's stdio for the daemon until the
/// agent exits (`crate::hosting`).
pub fn host(
    _: &Command,
    v: &command_surface::ParsedCommand,
    output: crate::config::OutputConfig,
    json: bool,
) -> ExitCode {
    let harness = v
        .request
        .arguments
        .str("harness")
        .map(str::to_owned)
        .unwrap_or_default();
    let session_id = v.request.arguments.str("session_id").map(str::to_owned);
    let (Some(argv), Some(protocol)) = (
        crate::hosting::agent_command(&harness, session_id.as_deref()),
        polylogue_model::live::channel::host_protocol(&harness)
            .ok()
            .and_then(crate::hosting::StdioProtocol::of),
    ) else {
        return fail(
            output,
            json,
            polylogue_model::Code::BadRequest,
            &format!("{harness} is not a harness Polylogue hosts over stdio"),
        );
    };
    let path = |name: &str| {
        v.request
            .arguments
            .get(name)
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
            .map(std::path::PathBuf::from)
    };
    let (Some(socket), Some(cwd)) = (path("socket"), path("cwd")) else {
        return fail(
            output,
            json,
            polylogue_model::Code::BadRequest,
            "host requires --socket and --cwd",
        );
    };
    let config = crate::hosting::HostConfig {
        harness,
        protocol,
        argv,
        cwd,
        socket,
        spool: path("spool"),
        session_id,
    };
    match crate::hosting::serve(&config) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => fail(output, json, polylogue_model::Code::Io, &e.to_string()),
    }
}

#[cfg(test)]
mod tests;
