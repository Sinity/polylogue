//! Commands that run in the calling process rather than in the daemon:
//! the daemon itself, the MCP server, the hook command, the browser host,
//! setup outside the archive and completions.

pub mod arguments;
mod harness;
mod instructions;
mod shell;

use super::fail;
use crate::commands::LocalCall;
use std::process::ExitCode;

pub fn daemon(arguments: arguments::Daemon, call: &LocalCall<'_>) -> Result<ExitCode, ExitCode> {
    let startup = (call.startup)()?;
    let json = call.parsed.json;
    let corpus = startup.client.paths.corpus.as_ref();
    if arguments.until_unused && corpus.is_none() {
        return Err(fail(
            call.output,
            json,
            polylogue_model::Code::BadRequest,
            "--until-unused needs --corpus",
        ));
    }
    let run = crate::daemon::server::DaemonRun {
        // A corpus reads what it is given and finds nothing by itself.
        captures: !arguments.no_sources && corpus.is_none(),
        while_used: corpus
            .filter(|_| arguments.until_unused)
            .map(|corpus| corpus.directory.clone()),
        lifetime: if arguments.until_idle {
            polylogue_engine::Lifetime::UntilIdle
        } else {
            polylogue_engine::Lifetime::UntilStopped
        },
    };
    let outcome = crate::daemon::server::serve(&startup, run);
    match &outcome.result {
        Ok(None) => {}
        Ok(Some(summary)) => {
            if json {
                match serde_json::to_string(summary) {
                    Ok(text) => println!("{text}"),
                    Err(error) => eprintln!("polylogue: the run summary: {error}"),
                }
            } else {
                print!("{}", crate::print::idle_summary(summary));
            }
        }
        Err(e) => eprint!(
            "{}",
            crate::print::diagnostic(
                "",
                &e.to_string(),
                None,
                startup.client.output.stderr_color()
            )
        ),
    }
    Ok(ExitCode::from(outcome.exit))
}

/// Records in the stopped archive that its authored writes are held.
pub fn hold_writes(
    _: crate::protocol::NoArguments,
    call: &LocalCall<'_>,
) -> Result<ExitCode, ExitCode> {
    let startup = (call.startup)()?;
    let json = call.parsed.json;
    let root = &startup.config.archive;
    polylogue_store::Archive::begin_open(root, startup.config.price_catalog())
        .and_then(|lock| lock.hold_authored_writes())
        .map_err(|error| {
            crate::cli::fail_with(
                call.output,
                json,
                &crate::protocol::store_failure(&error),
                &[],
            )
        })?;
    if json {
        println!(
            "{}",
            serde_json::json!({"archive": root, "authored_writes": "held"})
        );
    } else {
        println!(
            "{} holds authored writes from its next start; `polylogue accept-writes` ends that",
            root.display()
        );
    }
    Ok(ExitCode::SUCCESS)
}

pub fn mcp(_: crate::protocol::NoArguments, call: &LocalCall<'_>) -> Result<ExitCode, ExitCode> {
    let client = (call.client)()?;
    let target = crate::client::Target::of(&client, client.mcp_socket.as_deref());
    let mut relaunch = client.mcp_relaunch.clone();
    if relaunch.command.is_none() {
        relaunch.arguments = std::env::args_os().skip(1).collect();
    }
    #[cfg(not(target_os = "linux"))]
    {
        relaunch.scratch = Some(client.paths.runtime_dir(&client.archive));
    }
    match crate::mcp::serve_stdio(target, relaunch) {
        Ok(()) => Ok(ExitCode::SUCCESS),
        // Standard output carries the MCP protocol, so the failure goes to
        // standard error as text.
        Err(error) => Err(fail(
            client.output,
            false,
            polylogue_model::Code::Io,
            &format!("mcp: {error}"),
        )),
    }
}

pub fn hook(arguments: arguments::Hook, call: &LocalCall<'_>) -> Result<ExitCode, ExitCode> {
    let setup = (call.hook)()?;
    Ok(crate::hook::run(
        arguments.harness,
        &arguments.event,
        &setup,
    ))
}

pub(crate) fn assistant_frame() -> Result<serde_json::Value, crate::daemon::Failure> {
    use crate::daemon::Failure;
    use polylogue_sources::assistant::{Frame, MAX_FRAME};
    use std::io::Read as _;
    let mut bytes = Vec::new();
    std::io::stdin()
        .lock()
        .take((MAX_FRAME + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(Failure::io)?;
    if bytes.len() > MAX_FRAME {
        return Err(Failure::bad_request("assistant frame exceeds 512 KiB"));
    }
    let frame = serde_json::from_slice::<Frame>(&bytes).map_err(|error| {
        Failure::bad_request(format!(
            "invalid assistant frame at line {}, column {}",
            error.line(),
            error.column()
        ))
    })?;
    serde_json::to_value(frame).map_err(Failure::internal)
}

pub fn web(_: crate::protocol::NoArguments, call: &LocalCall<'_>) -> Result<ExitCode, ExitCode> {
    let client = (call.client)()?;
    let json = call.parsed.json;
    Ok(open_reader(&client, json))
}

pub fn browser_host(
    _: crate::protocol::NoArguments,
    call: &LocalCall<'_>,
) -> Result<ExitCode, ExitCode> {
    let startup = (call.startup)()?;
    Ok(crate::browser::native::run(
        &startup.engine,
        startup.config.paths.socket(&startup.config.archive),
    ))
}

pub fn pack_stopped(
    arguments: arguments::PackStopped,
    call: &LocalCall<'_>,
) -> Result<ExitCode, ExitCode> {
    let json = call.parsed.json;
    let selection = polylogue_store::pack::Selection {
        since: arguments.since,
        external_from: arguments.external_from,
        ..Default::default()
    };
    let written = polylogue_store::pack::export_stopped(
        &arguments.root,
        &arguments.file,
        &selection,
        crate::protocol::wire::revision().unwrap_or("not recorded"),
        jiff::Timestamp::now().as_millisecond(),
    )
    .map_err(|error| {
        crate::cli::fail_with(
            call.output,
            json,
            &crate::protocol::store_failure(&error),
            &[],
        )
    })?;
    let result = crate::protocol::pack::Written::new(arguments.file, written);
    let style = super::style(call.output);
    if json {
        print!("{}", crate::print::json(&result, style));
    } else {
        print!("{}", crate::print::pack(&result, style));
    }
    Ok(ExitCode::SUCCESS)
}

pub fn verify(arguments: arguments::Verify, call: &LocalCall<'_>) -> Result<ExitCode, ExitCode> {
    use std::path::Path;
    let json = call.parsed.json;
    let root = Path::new(&arguments.root);
    let against = arguments.against.as_deref().map(Path::new);
    let result = match arguments.manifest {
        None => polylogue_store::verify::restored(root, against),
        Some(path) => std::path::absolute(path)
            .map_err(polylogue_store::StoreError::from)
            .and_then(|path| {
                polylogue_store::paths::HomePaths::of(root).check_output(&path)?;
                if let Some(before) = against {
                    polylogue_store::paths::HomePaths::of(before).check_output(&path)?;
                }
                crate::manifest::write(&path, |out| {
                    polylogue_store::verify::restored_manifest(root, against, out)
                })
            }),
    }
    .map_err(|error| {
        crate::cli::fail_with(
            call.output,
            json,
            &crate::protocol::store_failure(&error),
            &[],
        )
    })?;
    if json {
        print!("{}", crate::print::json(&result, super::style(call.output)));
    } else {
        print!(
            "{}",
            crate::print::verification(&result, super::style(call.output))
        );
    }
    Ok(if result.recovery.is_some_and(|r| r.complete) {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(5)
    })
}

/// `dev discover ROOT`: every file the daemon's discovery walk finds with
/// ROOT as home, newest first, one line each (one JSON object with
/// `--json`). It opens no archive and needs no daemon.
pub fn discover(
    arguments: arguments::Discover,
    call: &LocalCall<'_>,
) -> Result<ExitCode, ExitCode> {
    let startup = (call.startup)()?;
    let json = call.parsed.json;
    use std::io::Write as _;
    let output = startup.client.output;
    let root = match std::path::Path::new(&arguments.root).canonicalize() {
        Ok(root) => root,
        Err(error) => {
            return Err(fail(
                output,
                json,
                polylogue_model::Code::Io,
                &format!("{}: {error}", arguments.root),
            ));
        }
    };
    let engine = &startup.engine;
    let config = match polylogue_engine::Config::new(
        polylogue_engine::Roots::new(root),
        engine.machine.clone(),
        engine.host.clone(),
        1,
        engine.clock.clone(),
    ) {
        Ok(config) => config,
        Err(error) => {
            return Err(fail(
                output,
                json,
                polylogue_model::Code::BadRequest,
                &error.to_string(),
            ));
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
            return Err(ExitCode::FAILURE);
        }
    }
    Ok(ExitCode::SUCCESS)
}

/// Install harness hooks, browser or shell integration, or preview them;
/// authorize Google Drive, or take the authorization back. Only Drive reads
/// the engine's state and the machine identity.
pub fn install(arguments: arguments::Install, call: &LocalCall<'_>) -> Result<ExitCode, ExitCode> {
    let json = call.parsed.json;
    let output = &mut std::io::stdout().lock();
    if arguments.harness_version.is_some()
        && (!arguments.dry_run
            || arguments.remove
            || arguments.instructions
            || crate::hook::Harness::parse(&arguments.target).is_none())
    {
        return Ok(fail(
            call.output,
            json,
            polylogue_model::Code::BadRequest,
            "--harness-version requires install HARNESS --dry-run",
        ));
    }
    if arguments.target != "drive" || arguments.instructions {
        return Ok(install_with_output(
            &arguments,
            &(call.client)()?,
            json,
            output,
        ));
    }
    let drive = crate::auth::Drive::default();
    let startup = (call.startup)()?;
    Ok(authorize_drive(
        call.parsed,
        &startup,
        &arguments,
        json,
        output,
        &drive,
    ))
}

fn install_with_output(
    arguments: &arguments::Install,
    client: &crate::config::Client,
    json: bool,
    output: &mut dyn std::io::Write,
) -> ExitCode {
    let result = match arguments.target.as_str() {
        _ if arguments.instructions => instructions::install(client, arguments, json, output),
        "zsh" | "bash" | "fish" => shell::install(client, arguments, json, output),
        "chrome" => install_chrome(client, arguments, json, output),
        target => match crate::hook::Harness::parse(target) {
            Some(harness) => harness::install(client, arguments, harness, json, output),
            None => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "`{target}` is not an install target; targets are claude-code, codex, gemini-cli, hermes, chrome, zsh, bash, fish and drive"
                ),
            )),
        },
    };
    installed_by(
        client.output,
        json,
        result,
        polylogue_model::Code::BadRequest,
    )
}

fn authorize_drive(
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
    installed(
        &startup.client,
        json,
        result,
        polylogue_model::Code::BadValue,
    )
}

/// The exit of an installation: success, or its failure, where input the
/// caller can correct is `invalid` and anything else `io`.
fn installed(
    client: &crate::config::Client,
    json: bool,
    result: std::io::Result<()>,
    invalid: polylogue_model::Code,
) -> ExitCode {
    installed_by(client.output, json, result, invalid)
}

fn installed_by(
    output: crate::config::OutputConfig,
    json: bool,
    result: std::io::Result<()>,
    invalid: polylogue_model::Code,
) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => fail(
            output,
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
    client: &crate::config::Client,
    arguments: &arguments::Install,
    json: bool,
    output: &mut dyn std::io::Write,
) -> std::io::Result<()> {
    use crate::installation::{Part, Request, Whole};
    let manifest = if arguments.remove {
        Vec::new()
    } else {
        let id = arguments
            .extension_id
            .as_deref()
            .unwrap_or(crate::browser::native::CHROME_EXTENSION_ID);
        if id.len() != 32 || !id.bytes().all(|byte| (b'a'..=b'p').contains(&byte)) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "`--extension-id` uses the 32 letters a through p shown in chrome://extensions",
            ));
        }
        let program = arguments.program.as_deref().unwrap_or("polylogue");
        let binary = browser_program(program, &client.programs)?;
        serde_json::to_vec_pretty(&crate::browser::native::manifest(&binary, id))?
    };
    let parts: Vec<Part<'_>> = host_manifest_dirs(&client.paths.config)
        .into_iter()
        .map(|directory| Part {
            path: directory.join(format!("{}.json", crate::browser::HOST_NAME)),
            role: "browser host manifest",
            content: Box::new(Whole {
                bytes: manifest.clone(),
                ours: Box::new(installed_chrome_manifest),
            }),
        })
        .collect();
    let request = Request {
        remove: arguments.remove,
        dry_run: arguments.dry_run,
        json,
        parts_alone: true,
        preview: "polylogue install chrome --dry-run".into(),
    };
    crate::installation::run(&parts, &request, output).map(|_| ())
}

fn browser_program(
    program: &str,
    programs: &[std::path::PathBuf],
) -> std::io::Result<std::path::PathBuf> {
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
        programs
            .iter()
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

/// Opens the web reader: reads the running daemon's address, checks that
/// the port's listener is this user's, and opens it in the browser. Off
/// loopback the address is the sign-in `/auth#<token>`; the fragment never
/// reaches a server log or history.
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
        // The operator's own terminal: a sign-in link may be shown here.
        eprint!(
            "{}",
            crate::print::diagnostic(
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
pub fn host(arguments: arguments::Host, call: &LocalCall<'_>) -> Result<ExitCode, ExitCode> {
    let output = call.output;
    let json = call.parsed.json;
    let arguments::Host {
        harness,
        socket,
        cwd,
        spool,
        session_id,
    } = arguments;
    let harness = match harness {
        arguments::HostHarness::ClaudeCode => "claude-code",
        arguments::HostHarness::GeminiCli => "gemini-cli",
        arguments::HostHarness::Hermes => "hermes",
    }
    .to_owned();
    let argv = match crate::hosting::agent_command(&harness, session_id.as_deref()) {
        Ok(argv) => argv,
        Err(unsafe_id) => {
            return Err(fail(
                output,
                json,
                polylogue_model::Code::BadRequest,
                &unsafe_id.to_string(),
            ));
        }
    };
    let (Some(argv), Some(protocol)) = (
        argv,
        polylogue_model::live::channel::host_protocol(&harness)
            .ok()
            .and_then(crate::hosting::StdioProtocol::of),
    ) else {
        return Err(fail(
            output,
            json,
            polylogue_model::Code::BadRequest,
            &format!("{harness} is not a harness Polylogue hosts over stdio"),
        ));
    };
    let (Some(socket), Some(cwd)) = (
        socket.map(std::path::PathBuf::from),
        cwd.map(std::path::PathBuf::from),
    ) else {
        return Err(fail(
            output,
            json,
            polylogue_model::Code::BadRequest,
            "host requires --socket and --cwd",
        ));
    };
    let config = crate::hosting::HostConfig {
        harness,
        protocol,
        argv,
        cwd,
        socket,
        spool: spool.map(std::path::PathBuf::from),
        session_id,
    };
    match crate::hosting::serve(&config) {
        Ok(()) => Ok(ExitCode::SUCCESS),
        Err(e) => Err(fail(
            output,
            json,
            polylogue_model::Code::Io,
            &e.to_string(),
        )),
    }
}

#[cfg(test)]
mod tests;
