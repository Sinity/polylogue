//! Imports the running vendor server's Markdown without decoding conversation files.
use polylogue_model::{BlobHash, Json};
use serde::{Deserialize, Serialize};
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

mod http;

const SERVICE: &str = "exa.language_server_pb.LanguageServerService";

struct Server {
    pid: u64,
    port: u16,
    token: String,
    timeout: Duration,
}

/// How long one request to the vendor server may take, connection included.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);

impl Server {
    fn new(pid: u64, port: u16, token: String) -> Self {
        Self::with_timeout(pid, port, token, REQUEST_TIMEOUT)
    }

    fn with_timeout(pid: u64, port: u16, token: String, timeout: Duration) -> Self {
        Self {
            pid,
            port,
            token,
            timeout,
        }
    }

    /// One call; a stop ends it at once with [`ConversionError::Stopped`].
    fn post(&self, method: &str, value: Json, stop: &AtomicBool) -> Result<Json, ConversionError> {
        let body = serde_json::to_vec(&value).map_err(|e| e.to_string())?;
        let bytes = http::post(
            self.port,
            &format!("/{SERVICE}/{method}"),
            &[
                ("Content-Type", "application/json"),
                ("x-codeium-csrf-token", &self.token),
            ],
            &body,
            self.timeout,
            stop,
        )
        .map_err(|e| match e {
            http::Error::Stopped => ConversionError::Stopped,
            http::Error::Unavailable(e) => {
                ConversionError::ServerUnavailable(format!("{method}: {e}"))
            }
            http::Error::Refused(e) => ConversionError::NotConverted(format!("{method}: {e}")),
        })?;
        let value: Json = serde_json::from_slice(&bytes).map_err(|e| format!("{method}: {e}"))?;
        if !value.is_object() {
            return Err(format!("{method}: expected an object").into());
        }
        Ok(value)
    }
}

// Discovery identifies the running process; its command line supplies the
// CSRF token. Credentials never enter the spool or an error message.
fn discover(root: &Path, processes: &Path) -> Vec<Server> {
    let Ok(entries) = fs::read_dir(root.join("daemon")) else {
        return Vec::new();
    };
    let mut paths: Vec<_> = entries.filter_map(Result::ok).map(|e| e.path()).collect();
    paths.sort();
    paths
        .into_iter()
        .filter_map(|path| {
            let name = path.file_name()?.to_str()?;
            if !name.starts_with("ls_") || !name.ends_with(".json") {
                return None;
            }
            let value: Json = serde_json::from_slice(&fs::read(path).ok()?).ok()?;
            let port = u16::try_from(value["httpPort"].as_u64()?)
                .ok()
                .filter(|p| *p != 0)?;
            let pid = value["pid"].as_u64()?;
            let bytes = fs::read(processes.join(pid.to_string()).join("cmdline")).ok()?;
            let args: Vec<_> = bytes
                .split(|b| *b == 0)
                .filter_map(|b| std::str::from_utf8(b).ok())
                .collect();
            if !Path::new(args.first()?)
                .file_name()?
                .to_str()?
                .starts_with("language_server")
            {
                return None;
            }
            let token = csrf_token(&args)?.to_owned();
            Some(Server::new(pid, port, token))
        })
        .collect()
}

/// The token after `-csrf_token` (or `--csrf_token`) on a command line.
fn csrf_token<'a>(args: &[&'a str]) -> Option<&'a str> {
    flag(args, "csrf_token").filter(|token| !token.is_empty())
}

/// The value of `-name value`, `--name value`, `-name=value` or
/// `--name=value`.
fn flag<'a>(args: &[&'a str], name: &str) -> Option<&'a str> {
    args.iter().enumerate().find_map(|(i, arg)| {
        let bare = arg.trim_start_matches('-');
        if arg.starts_with('-') && bare == name {
            args.get(i + 1).copied()
        } else if arg.starts_with('-') {
            bare.strip_prefix(name)?.strip_prefix('=')
        } else {
            None
        }
    })
}

/// Language servers the IDE runs without a `daemon/ls_*.json` file: by
/// default the IDE starts its server tied to its own window (not
/// `--persistent_mode`), which writes no discovery file. Each is the
/// process whose command line runs `language_server*` for the data folder
/// `data_dir` (`--app_data_dir antigravity-ide` for the installed IDE; a
/// server reads only its own folder's conversations), with its token and
/// the TCP ports it listens on at the loopback address; which of them
/// answers HTTP is found by asking ([`answering`]).
fn running(processes: &Path, known: &[u64], data_dir: &str) -> Vec<(u64, String, Vec<u16>)> {
    let Ok(entries) = fs::read_dir(processes) else {
        return Vec::new();
    };
    let mut found: Vec<_> = entries
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let pid: u64 = entry.file_name().to_str()?.parse().ok()?;
            if known.contains(&pid) {
                return None;
            }
            let bytes = fs::read(entry.path().join("cmdline")).ok()?;
            let args: Vec<_> = bytes
                .split(|b| *b == 0)
                .filter_map(|b| std::str::from_utf8(b).ok())
                .collect();
            let program = Path::new(args.first()?).file_name()?.to_str()?;
            if !program.starts_with("language_server")
                || flag(&args, "app_data_dir") != Some(data_dir)
            {
                return None;
            }
            let token = csrf_token(&args)?.to_owned();
            let ports = listening_ports(&entry.path());
            (!ports.is_empty()).then_some((pid, token, ports))
        })
        .collect();
    found.sort();
    found
}

/// The loopback TCP ports a process listens on: its socket descriptors
/// matched against its network namespace's listening sockets.
fn listening_ports(process: &Path) -> Vec<u16> {
    let sockets: std::collections::HashSet<String> = fs::read_dir(process.join("fd"))
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter_map(|fd| {
            let target = fs::read_link(fd.path()).ok()?;
            let inode = target
                .to_str()?
                .strip_prefix("socket:[")?
                .strip_suffix(']')?;
            Some(inode.to_owned())
        })
        .collect();
    let mut ports = Vec::new();
    for (table, loopback) in [
        ("tcp", "0100007F"),
        ("tcp6", "00000000000000000000000001000000"),
    ] {
        let Ok(text) = fs::read_to_string(process.join("net").join(table)) else {
            continue;
        };
        for line in text.lines().skip(1) {
            let fields: Vec<_> = line.split_whitespace().collect();
            let (Some(local), Some(state), Some(inode)) =
                (fields.get(1), fields.get(3), fields.get(9))
            else {
                continue;
            };
            let Some((address, port)) = local.split_once(':') else {
                continue;
            };
            if *state == "0A"
                && address == loopback
                && sockets.contains(*inode)
                && let Ok(port) = u16::from_str_radix(port, 16)
            {
                ports.push(port);
            }
        }
    }
    ports.sort_unstable();
    ports.dedup();
    ports
}

/// The port of each running server that answers the conversation listing
/// over HTTP; its other ports (TLS, the editor protocol) do not.
fn answering(candidates: Vec<(u64, String, Vec<u16>)>, stop: &AtomicBool) -> Vec<Server> {
    candidates
        .into_iter()
        .filter_map(|(pid, token, ports)| {
            ports.into_iter().find_map(|port| {
                let probe = Server::with_timeout(pid, port, token.clone(), Duration::from_secs(5));
                probe
                    .post(
                        "SearchConversations",
                        serde_json::json!({"query":"","limit":1}),
                        stop,
                    )
                    .ok()
                    .filter(listing)
                    .map(|_| Server::new(pid, port, token.clone()))
            })
        })
        .collect()
}

pub(crate) const COLLECTOR: super::Collector = super::Collector {
    advance: None,
    sync: |paths, stop| sync(&paths.home, &paths.spool, stop),
};

/// Each data folder's conversations go to a server of that folder: a
/// server reads only the conversations of its own `--app_data_dir`.
fn sync(home: &Path, spool: &Path, stop: &AtomicBool) -> Vec<String> {
    let processes = Path::new("/proc");
    let mut errors = Vec::new();
    for data_dir in polylogue_sources::antigravity::DATA_DIRS {
        let root = home.join(".gemini").join(data_dir);
        let mut paths = Vec::new();
        if let Err(e) = conversation_files(&root.join("conversations"), &mut paths) {
            errors.push(format!("Antigravity conversation files not converted: {e}"));
            continue;
        }
        if paths.is_empty() {
            continue;
        }
        let mut servers = discover(&root, processes);
        // A server the IDE ties to its window writes no discovery file; it
        // is looked for only while some conversation still waits.
        let waiting = paths
            .iter()
            .any(|path| FileState::read(path).is_ok_and(|state| !converted(path, spool, state)));
        if waiting {
            let known: Vec<u64> = servers.iter().map(|server| server.pid).collect();
            servers.extend(answering(running(processes, &known, data_dir), stop));
        }
        errors.extend(sync_paths(&paths, spool, &servers, stop));
    }
    errors
}

/// Whether a reply is the conversation listing: an object whose `results`
/// is a list, or absent when there are none (the server leaves an empty
/// `results` out).
fn listing(value: &Json) -> bool {
    value.is_object() && (value.get("results").is_none() || value["results"].is_array())
}

/// The data folder a conversation file lies in (`antigravity-ide` for
/// `~/.gemini/antigravity-ide/conversations/<id>.pb`).
fn data_dir(path: &Path) -> Option<&str> {
    path.ancestors()
        .find(|dir| dir.file_name().is_some_and(|name| name == "conversations"))?
        .parent()?
        .file_name()?
        .to_str()
}

fn conversation_files(dir: &Path, paths: &mut Vec<PathBuf>) -> std::io::Result<()> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    for entry in entries {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            conversation_files(&entry.path(), paths)?;
        } else if entry.path().extension().is_some_and(|e| e == "pb") {
            paths.push(entry.path());
        }
    }
    paths.sort();
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct FileState {
    size: u64,
    modified_seconds: i64,
    modified_nanoseconds: i64,
}

impl FileState {
    fn read(path: &Path) -> Result<Self, String> {
        let metadata = fs::metadata(path).map_err(|e| e.to_string())?;
        Ok(Self {
            size: metadata.len(),
            modified_seconds: metadata.mtime(),
            modified_nanoseconds: metadata.mtime_nsec(),
        })
    }
}

#[derive(Debug)]
enum ConversionError {
    /// The collector's stop ended the request; nothing about the
    /// conversation is learned or recorded.
    Stopped,
    ServerUnavailable(String),
    NotConverted(String),
}

impl ConversionError {
    fn text(&self) -> &str {
        match self {
            Self::Stopped => "stopped",
            Self::ServerUnavailable(text) | Self::NotConverted(text) => text,
        }
    }
}

impl From<String> for ConversionError {
    fn from(text: String) -> Self {
        Self::NotConverted(text)
    }
}

impl From<&str> for ConversionError {
    fn from(text: &str) -> Self {
        Self::NotConverted(text.into())
    }
}

#[derive(Deserialize)]
struct ConversionState {
    #[serde(rename = "conversationFile")]
    file: FileState,
    status: String,
    server_pid: Option<u64>,
}

fn conversion_state(path: &Path, spool: &Path) -> Option<ConversionState> {
    fs::read(destination(path, spool).with_extension("conversion-state.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
}

fn already_not_converted(path: &Path, spool: &Path, state: FileState, pid: u64) -> bool {
    conversion_state(path, spool).is_some_and(|previous| {
        previous.file == state
            && previous.status == "not_converted"
            && previous.server_pid == Some(pid)
    })
}

fn sync_paths(
    paths: &[PathBuf],
    spool: &Path,
    servers: &[Server],
    stop: &AtomicBool,
) -> Vec<String> {
    let mut errors = Vec::new();
    let mut pending = Vec::new();
    let mut counts = std::collections::HashMap::new();
    for path in paths {
        *counts.entry(path.file_stem()).or_insert(0) += 1;
    }
    for path in paths {
        if stop.load(Ordering::Relaxed) {
            return errors;
        }
        let state = match FileState::read(path) {
            Ok(state) => state,
            Err(e) => {
                errors.push(format!(
                    "Antigravity conversation file {} not converted: {e}",
                    path.display()
                ));
                continue;
            }
        };
        if counts[&path.file_stem()] > 1 {
            errors.push(format!(
                "Antigravity conversation file {} not converted: duplicate conversation identity",
                path.display()
            ));
            continue;
        }
        if !converted(path, spool, state) {
            pending.push((path, state));
        }
    }
    if pending.is_empty() {
        return errors;
    }
    let mut selected = None;
    let mut refusal = None;
    for server in servers {
        if stop.load(Ordering::Relaxed) {
            return errors;
        }
        if pending
            .iter()
            .all(|(path, state)| already_not_converted(path, spool, *state, server.pid))
        {
            continue;
        }
        match server.post(
            "SearchConversations",
            serde_json::json!({"query":"","limit":paths.len()}),
            stop,
        ) {
            Ok(value) if listing(&value) => {
                selected = Some((server, value));
                break;
            }
            Err(ConversionError::Stopped) => return errors,
            Err(ConversionError::ServerUnavailable(error)) => {
                for (path, state) in pending {
                    record_status(
                        path,
                        spool,
                        state,
                        Some(server.pid),
                        "server_unavailable",
                        Some(&error),
                        &mut errors,
                    );
                }
                return errors;
            }
            Err(ConversionError::NotConverted(error)) => refusal = Some(error),
            Ok(_) => refusal = Some("unrecognized SearchConversations response".into()),
        }
    }
    let Some((server, listing)) = selected else {
        // A refusal remains useful while the same server process is present.
        for (path, state) in pending {
            if !servers
                .iter()
                .any(|server| already_not_converted(path, spool, state, server.pid))
            {
                record_status(
                    path,
                    spool,
                    state,
                    None,
                    "server_unavailable",
                    refusal.as_deref(),
                    &mut errors,
                );
            }
        }
        return errors;
    };
    let mut unavailable: Option<String> = None;
    for (path, state) in pending {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        if let Some(error) = &unavailable {
            record_status(
                path,
                spool,
                state,
                Some(server.pid),
                "server_unavailable",
                Some(error),
                &mut errors,
            );
            continue;
        }
        if already_not_converted(path, spool, state, server.pid) {
            continue;
        }
        let result = convert(server, &listing, path, spool, state, stop);
        let status = match &result {
            Err(ConversionError::Stopped) => break,
            Ok(()) => "converted",
            Err(ConversionError::ServerUnavailable(_)) => "server_unavailable",
            Err(ConversionError::NotConverted(_)) => "not_converted",
        };
        record_status(
            path,
            spool,
            state,
            Some(server.pid),
            status,
            result.as_ref().err().map(|e| e.text()),
            &mut errors,
        );
        if let Err(error) = result {
            errors.push(format!(
                "Antigravity conversation file {} not converted: {}",
                path.display(),
                error.text()
            ));
            if let ConversionError::ServerUnavailable(error) = error {
                unavailable = Some(error);
            }
        }
    }
    errors
}

fn record_status(
    path: &Path,
    spool: &Path,
    state: FileState,
    pid: Option<u64>,
    status: &str,
    error: Option<&str>,
    errors: &mut Vec<String>,
) {
    if let Err(e) = write_conversion_state(path, spool, state, pid, status, error) {
        errors.push(format!(
            "Antigravity conversion state {}: {e}",
            path.display()
        ));
    }
}

fn destination(path: &Path, spool: &Path) -> PathBuf {
    spool.join(format!(
        "{}.json",
        BlobHash::of(path.as_os_str().as_encoded_bytes())
    ))
}

fn converted(path: &Path, spool: &Path, state: FileState) -> bool {
    // Conversion state stays small even when the Markdown export is large.
    destination(path, spool).exists()
        && conversion_state(path, spool)
            .is_some_and(|previous| previous.file == state && previous.status == "converted")
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<(), String> {
    let bytes = serde_json::to_vec(value).map_err(|e| e.to_string())?;
    if fs::read(path).ok().as_deref() == Some(bytes.as_slice()) {
        return Ok(());
    }
    fs::create_dir_all(path.parent().ok_or("missing spool directory")?)
        .map_err(|e| e.to_string())?;
    crate::atomic_write::write_atomic(path, &bytes, None).map_err(|e| e.to_string())
}

fn write_conversion_state(
    path: &Path,
    spool: &Path,
    state: FileState,
    pid: Option<u64>,
    status: &str,
    error: Option<&str>,
) -> Result<(), String> {
    let id = path
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or("invalid conversation file name")?;
    let value = serde_json::json!({
        "source":"antigravity_conversion", "cascadeId":id,
        "conversationFile":state, "server_pid":pid, "status":status, "error":error,
        "dataDir": data_dir(path),
    });
    write_json(
        &destination(path, spool).with_extension("conversion-state.json"),
        &value,
    )
}

fn convert(
    server: &Server,
    listing: &Json,
    path: &Path,
    spool: &Path,
    state: FileState,
    stop: &AtomicBool,
) -> Result<(), ConversionError> {
    let id = path
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or("invalid conversation file name")?;
    let value = server.post(
        "ConvertTrajectoryToMarkdown",
        serde_json::json!({"conversationId":id}),
        stop,
    )?;
    let markdown = value["markdown"].as_str().ok_or("missing Markdown")?;
    let mut in_section = false;
    let mut content = false;
    for line in markdown.lines() {
        if matches!(line.trim_end(), "### User Input" | "### Planner Response") {
            in_section = true;
        } else if in_section && !line.trim().is_empty() {
            content = true;
        }
    }
    if !content {
        return Err("empty or partial conversation export".into());
    }
    if state != FileState::read(path)? {
        return Err("conversation file changed during conversion".into());
    }
    let mut export = serde_json::json!({"source":"antigravity_language_server","cascadeId":id,"markdown":markdown,"conversationFile":state});
    if let Some(summary) = listing["results"]
        .as_array()
        .and_then(|rows| rows.iter().find(|v| v["cascadeId"] == id))
    {
        for key in ["title", "workspaceName", "snippet", "lastModifiedTime"] {
            if let Some(value) = summary.get(key) {
                export[key] = value.clone();
            }
        }
    }
    // The conversion state is written only after the export, so an interrupted write retries.
    write_json(&destination(path, spool), &export)?;
    Ok(())
}

#[cfg(test)]
mod tests;
