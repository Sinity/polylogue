//! `cargo xtask run`: the checkout's daemon, standalone, in a sandbox on a
//! scratch root, until the command is stopped.
mod watch;

use devkit::process::{Process, development_lock};
use polylogue_sandbox::Sandbox;
use std::io::{BufRead, BufReader, Read, Seek, Write};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::time::Duration;
use watch::SourceWatch;

#[derive(Debug, clap::Args)]
pub struct Development {
    /// The scratch root: the sandbox's home, configuration and archive.
    /// Created when missing; an archive already there is reopened. Without
    /// it, a new directory under `$TMPDIR` that is removed at the stop.
    #[arg(long)]
    root: Option<PathBuf>,
    /// Serve with this binary (an installed one, say) instead of building
    /// the checkout's.
    #[arg(long, conflicts_with = "watch")]
    binary: Option<PathBuf>,
    /// Rebuild the daemon when the checkout's sources change, and restart it
    /// on the new build; a failed build keeps the running one.
    #[arg(long)]
    watch: bool,
}

/// How often to check the daemon when waiting for a source event or build.
const POLL_INTERVAL: Duration = Duration::from_millis(100);

pub fn execute(options: Development) -> Result<(), String> {
    let checkout = std::fs::canonicalize(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
        .map_err(|e| e.to_string())?;
    // One development daemon per checkout builds and runs its binary.
    let _lock = match options.binary {
        Some(_) => None,
        None => Some(development_lock(&checkout)?),
    };
    let scratch;
    let root = match &options.root {
        Some(root) => root.clone(),
        None => {
            scratch = tempfile::Builder::new()
                .prefix("polylogue-run-")
                .tempdir()
                .map_err(|e| format!("scratch root: {e}"))?;
            scratch.path().to_owned()
        }
    };
    let sandbox = Sandbox::new(&root).map_err(|e| format!("sandbox: {e}"))?;
    let archive = sandbox.root().join("archive");
    sandbox
        .create_directories()
        .and_then(|()| sandbox.write_deployment(&archive))
        .map_err(|e| format!("sandbox {}: {e}", sandbox.root().display()))?;
    // Register before building. An edit made during startup is still pending
    // when the first daemon starts serving.
    let watching = if options.watch {
        let mut sources = SourceWatch::new(&checkout, sandbox.root())?;
        let observed = sources.fingerprint()?;
        Some((sources, observed))
    } else {
        None
    };
    let mut binary = match options.binary {
        Some(binary) => std::path::absolute(binary).map_err(|e| e.to_string())?,
        None => {
            let output = build_command(&checkout)
                .output()
                .map_err(|e| format!("cargo build: {e}"))?;
            artifact(output.status, &output.stdout)?.path
        }
    };
    let cli = sandbox.root().join("polylogue");
    write_cli(&cli, &sandbox, &binary)?;
    let (mut daemon, served) = start(&sandbox, &binary)?;
    let deployment = sandbox.deployment();
    let configured = std::fs::read_to_string(&deployment).unwrap_or_default();
    for line in archive_lines(&archive, &served, &deployment, &configured) {
        println!("{line}");
    }
    println!(
        "home: {} (the daemon finds sessions written here)",
        sandbox.home().display()
    );
    println!("cli: {}", cli.display());
    std::io::stdout().flush().map_err(|e| e.to_string())?;
    let Some((mut sources, mut observed)) = watching else {
        return stopped(daemon.wait()?);
    };
    loop {
        if let Some(status) = daemon.poll()? {
            return stopped(status);
        }
        if !sources.changed(POLL_INTERVAL)? {
            continue;
        }
        // Coalesce editor saves. Changes that arrive during the scan or build
        // stay queued for the next comparison.
        std::thread::sleep(POLL_INTERVAL);
        sources.take_pending();
        let current = match sources.fingerprint() {
            Ok(current) => current,
            Err(error) => {
                eprintln!("could not read changed sources: {error}");
                continue;
            }
        };
        if current == observed {
            continue;
        }
        observed = current;
        match rebuild(&checkout, sandbox.root(), &mut daemon) {
            Ok(Some(artifact)) if !artifact.fresh || artifact.path != binary => {
                if let Some(status) = daemon.poll()? {
                    return stopped(status);
                }
                daemon.stop()?;
                binary = artifact.path;
                write_cli(&cli, &sandbox, &binary)?;
                daemon = start(&sandbox, &binary)?.0;
            }
            Ok(_) => {}
            Err(error) => {
                eprintln!("the rebuild failed; the daemon keeps its build: {error}");
            }
        }
    }
}

/// Build the shipped executable before the lab drops access to the toolchain.
pub(crate) fn release_binary(checkout: &Path) -> Result<PathBuf, String> {
    let output = build_command(checkout)
        .arg("--release")
        .output()
        .map_err(|e| format!("cargo build: {e}"))?;
    Ok(artifact(output.status, &output.stdout)?.path)
}

fn build_command(checkout: &Path) -> Command {
    let mut command = devkit::cargo_command();
    command
        .current_dir(checkout)
        .args([
            "build",
            "--locked",
            "-p",
            "polylogue",
            "--bin",
            "polylogue",
            "--message-format",
            "json-render-diagnostics",
        ])
        .stderr(Stdio::inherit());
    command
}

/// Cargo's output goes to an unlinked file so it cannot block on the runner
/// reading it. Dropping the owned build also stops its group if the daemon ends.
fn rebuild(
    checkout: &Path,
    scratch: &Path,
    daemon: &mut Process,
) -> Result<Option<Artifact>, String> {
    let mut log = tempfile::tempfile_in(scratch).map_err(|e| format!("cargo build output: {e}"))?;
    let mut command = build_command(checkout);
    command.stdout(log.try_clone().map_err(|e| e.to_string())?);
    let mut build = Process::start(&mut command)?;
    loop {
        if daemon.poll()?.is_some() {
            return Ok(None);
        }
        if let Some(status) = build.poll()? {
            let mut output = Vec::new();
            log.rewind()
                .and_then(|()| log.read_to_end(&mut output))
                .map_err(|e| format!("cargo build output: {e}"))?;
            return artifact(status, &output).map(Some);
        }
        std::thread::sleep(POLL_INTERVAL);
    }
}

struct Artifact {
    path: PathBuf,
    fresh: bool,
}

/// The executable Cargo chose and whether it reused the previous build.
fn artifact(status: ExitStatus, output: &[u8]) -> Result<Artifact, String> {
    if !status.success() {
        return Err(format!("cargo build: {status}"));
    }
    output
        .split(|byte| *byte == b'\n')
        .filter_map(|line| serde_json::from_slice::<serde_json::Value>(line).ok())
        .filter(|message| {
            message["reason"] == "compiler-artifact" && message["target"]["name"] == "polylogue"
        })
        .find_map(|message| {
            Some(Artifact {
                path: PathBuf::from(message["executable"].as_str()?),
                fresh: message["fresh"].as_bool()?,
            })
        })
        .ok_or_else(|| "cargo build named no polylogue executable".to_owned())
}

/// The archive the daemon says it serves, from its line
/// `serving ARCHIVE on SOCKET`. The socket is under the sandbox's runtime
/// directory, which ends the archive's path even when that path holds " on ".
fn served_archive(line: &str, runtime: &Path) -> Option<PathBuf> {
    let (_, rest) = line.split_once("polylogue: serving ")?;
    let archive = match rest.split_once(&format!(" on {}", runtime.display())) {
        Some((archive, _)) => archive,
        None => rest.rsplit_once(" on ")?.0,
    };
    Some(PathBuf::from(archive))
}

/// The value a deployment file gives its top-level `archive` key, as it is
/// written there. Top-level keys come before the first table.
fn named_archive(configured: &str) -> Option<&str> {
    configured
        .lines()
        .map(str::trim)
        .take_while(|line| !line.starts_with('['))
        .find_map(|line| {
            let value = line
                .strip_prefix("archive")?
                .trim_start()
                .strip_prefix('=')?;
            Some(value.trim())
        })
}

/// What the banner says about the archive: the one the daemon serves. When
/// that is not the root's own archive, why, and how to serve the root's. A
/// deployment file already in the root is kept as it was written, so an
/// edited one can send the daemon elsewhere.
fn archive_lines(
    intended: &Path,
    served: &Path,
    deployment: &Path,
    configured: &str,
) -> Vec<String> {
    let mut lines = vec![format!("archive: {}", served.display())];
    if served != intended {
        let names = match named_archive(configured) {
            Some(named) => format!("names {named} as its archive"),
            None => "names no archive, so the daemon uses its default location".to_owned(),
        };
        lines.push(format!(
            "note: this is not the root's own archive, {}. {} was already there, is kept as written, and {names}. To serve the root's archive, set `archive = \"{}\"` in that file.",
            intended.display(),
            deployment.display(),
            intended.display()
        ));
    }
    lines
}

/// Starts the daemon in the sandbox and returns it with the archive it
/// serves, once it serves its socket and has started or declined its web
/// reader, which it reports next.
fn start(sandbox: &Sandbox, binary: &Path) -> Result<(Process, PathBuf), String> {
    let (reader, writer) = std::io::pipe().map_err(|e| e.to_string())?;
    let mut command = Command::new(binary);
    sandbox
        .apply(&mut command)
        .current_dir(sandbox.root())
        .arg("daemon")
        .stdin(Stdio::null())
        .stderr(writer);
    polylogue_sandbox::die_with_parent(&mut command);
    let mut daemon = Process::start(&mut command)?;
    // The daemon holds the only write end; its exit ends the lines below.
    drop(command);
    let mut lines = BufReader::new(reader).lines();
    let mut serving = None;
    for line in lines.by_ref() {
        let line = line.map_err(|e| format!("daemon output: {e}"))?;
        eprintln!("{line}");
        if serving.is_none() {
            serving = served_archive(&line, &sandbox.runtime());
        }
        if let Some(archive) = &serving
            && line.contains("polylogue: web reader ")
        {
            let archive = archive.clone();
            println!("daemon: {}", daemon.id());
            if line.contains("polylogue: web reader on ") {
                println!("web reader: http://{}/", sandbox.listen());
            }
            std::thread::spawn(move || {
                for line in lines.map_while(Result::ok) {
                    eprintln!("{line}");
                }
            });
            return Ok((daemon, archive));
        }
    }
    Err(format!(
        "the daemon stopped before serving: {}",
        daemon.wait()?
    ))
}

/// The daemon ends only when stopped or failed. Stopping the command stops
/// the daemon with its signal, and with SIGKILL when it outlasts its grace.
fn stopped(status: ExitStatus) -> Result<(), String> {
    use std::os::unix::process::ExitStatusExt;
    println!("daemon stopped: {status}");
    let stop = [libc::SIGINT, libc::SIGTERM, libc::SIGKILL];
    if status.success() || status.signal().is_some_and(|signal| stop.contains(&signal)) {
        Ok(())
    } else {
        Err(format!("the daemon failed: {status}"))
    }
}

/// A script that runs `binary` as a CLI of this sandbox's daemon, with the
/// sandbox's environment and nothing of its caller's.
fn write_cli(path: &Path, sandbox: &Sandbox, binary: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    let mut script = b"#!/bin/sh\nexec env -i".to_vec();
    for (name, value) in sandbox.environment() {
        script.push(b' ');
        script.extend(quoted(&[name.as_bytes(), b"=", value.as_bytes()].concat()));
    }
    script.push(b' ');
    script.extend(quoted(binary.as_os_str().as_bytes()));
    script.extend_from_slice(b" \"$@\"\n");
    std::fs::write(path, script)
        .and_then(|()| std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)))
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// `text` as one single-quoted shell word.
fn quoted(text: &[u8]) -> Vec<u8> {
    let mut word = vec![b'\''];
    for &byte in text {
        if byte == b'\'' {
            word.extend_from_slice(b"'\\''");
        } else {
            word.push(byte);
        }
    }
    word.push(b'\'');
    word
}

#[cfg(test)]
mod tests;
