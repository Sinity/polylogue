//! The binary's one deployment/environment boundary. Grammar-only entry points
//! use ProcessInputs; loading deployment files happens after those early exits.
//! Every client loads a `Client` (paths, the archive, output settings);
//! only the daemon and the commands that run the engine in the calling
//! process extend it into a `Startup` (identity, the token and TLS files,
//! `sinex.toml`, `notices.toml`).
pub mod notices;
use polylogue_model::WallClock;
use query_language::time::DaySetting;
use serde::Deserialize;
use signal_delivery::outlets::Outlets;
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::{OsStr, OsString},
    io::IsTerminal,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("configuration {0}")]
    Invalid(String),
    #[error("{}: {source}", path.display())]
    File {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("Sinex owns the logical day in primary mode")]
    SinexDay,
    /// The corpus an invocation names cannot be used.
    #[error("{message}")]
    Corpus {
        code: polylogue_model::Code,
        message: String,
    },
    #[error("the current directory is unavailable")]
    WorkingDirectory,
}
impl Error {
    /// The failure a start-up that met this error leaves with: an
    /// unreadable file or working directory is `io`, a value the
    /// configuration cannot take is `bad_value`.
    pub fn failure(&self) -> command_surface::Failure {
        let code = match self {
            Self::Corpus { code, .. } => *code,
            Self::File { .. } | Self::WorkingDirectory => polylogue_model::Code::Io,
            Self::Invalid(_) | Self::SinexDay => polylogue_model::Code::BadValue,
        };
        crate::protocol::failure(code, self.to_string())
    }
}
#[derive(Clone)]
pub struct EnvSnapshot {
    values: BTreeMap<String, OsString>,
}
impl std::fmt::Debug for EnvSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EnvSnapshot")
            .field("keys", &self.values.keys().collect::<Vec<_>>())
            .finish()
    }
}
/// Every variable the program reads, besides the providers' own roots. A
/// name asked for and not listed here would always read as unset.
const NAMES: &[&str] = &[
    "HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
    "XDG_CACHE_HOME",
    "XDG_RUNTIME_DIR",
    #[cfg(target_os = "macos")]
    "TMPDIR",
    "POLYLOGUE_LISTEN",
    "POLYLOGUE_MCP_SOCKET",
    "POLYLOGUE_MCP_COMMAND",
    "POLYLOGUE_MCP_HANDOFF",
    "POLYLOGUE_MCP_RELAUNCHED",
    "PATH",
    "POLYLOGUE_AUTH_TOKEN_FILE",
    "POLYLOGUE_TLS_CERT",
    "POLYLOGUE_TLS_KEY",
    "PAGER",
    "VISUAL",
    "EDITOR",
    "ZDOTDIR",
    "NO_COLOR",
    "TERM",
    "NOTIFY_SOCKET",
    "WATCHDOG_USEC",
    "WATCHDOG_PID",
    "COMPLETE",
    "_CLAP_COMPLETE_INDEX",
    "_POLYLOGUE_COMPLETE_PREFIX",
    "CLAUDE_CODE_SESSION_ID",
    "CLAUDE_PID",
    "CLAUDECODE",
    "CODEX_THREAD_ID",
    "CODEX_TOOL_CALL_ID",
    "HERMES_SESSION_ID",
    "GEMINI_CLI",
    "HERMES_HOME",
    "KITTY_PID",
    "KITTY_WINDOW_ID",
    "POLYLOGUE_HOOK_CONTEXT",
    "DBUS_SESSION_BUS_ADDRESS",
    "VOYAGE_API_KEY",
];
impl EnvSnapshot {
    pub fn capture() -> Self {
        let mut names: BTreeSet<&str> = NAMES.iter().copied().collect();
        names.extend(
            polylogue_sources::origin::variable_roots()
                .into_iter()
                .map(|(variable, _)| variable),
        );
        Self::from_values(
            names
                .into_iter()
                .filter_map(|name| std::env::var_os(name).map(|value| (name.to_string(), value))),
        )
    }
    pub fn from_values(values: impl IntoIterator<Item = (String, OsString)>) -> Self {
        Self {
            values: values.into_iter().collect(),
        }
    }
    pub fn get_os(&self, key: &str) -> Option<&OsStr> {
        debug_assert!(
            NAMES.contains(&key)
                || polylogue_sources::origin::variable_roots()
                    .iter()
                    .any(|(variable, _)| *variable == key),
            "{key} is read but never captured"
        );
        self.values.get(key).map(OsString::as_os_str)
    }
    pub fn text(&self, key: &str) -> Result<Option<&str>, Error> {
        self.get_os(key)
            .map(|value| {
                value
                    .to_str()
                    .ok_or_else(|| Error::Invalid(format!("{key} is not UTF-8")))
            })
            .transpose()
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutputConfig {
    pub stdout_terminal: bool,
    pub stderr_terminal: bool,
    no_color: bool,
}
impl OutputConfig {
    pub fn new(
        stdout_terminal: bool,
        stderr_terminal: bool,
        no_color: bool,
        term: Option<&str>,
    ) -> Self {
        Self {
            stdout_terminal,
            stderr_terminal,
            no_color: no_color || term == Some("dumb"),
        }
    }
    pub fn stdout_color(self) -> bool {
        self.stdout_terminal && !self.no_color
    }
    pub fn stderr_color(self) -> bool {
        self.stderr_terminal && !self.no_color
    }
}
#[derive(Debug, Clone)]
pub struct Identity {
    pub machine: String,
    pub host: String,
}
#[derive(Debug, Clone)]
pub struct ProcessInputs {
    pub environment: EnvSnapshot,
    pub output: OutputConfig,
    pub clock: WallClock,
    pub identity: Option<Identity>,
    pub allowance: polylogue_engine::resources::ProcessAllowance,
    pub cwd: Option<PathBuf>,
}
impl ProcessInputs {
    pub fn capture() -> Self {
        let environment = EnvSnapshot::capture();
        let allowance = polylogue_engine::resources::ProcessAllowance::capture();
        let output = OutputConfig::new(
            std::io::stdout().is_terminal(),
            std::io::stderr().is_terminal(),
            environment.get_os("NO_COLOR").is_some(),
            environment.get_os("TERM").and_then(OsStr::to_str),
        );
        Self {
            environment,
            output,
            clock: WallClock::new(jiff::Timestamp::now),
            identity: None,
            allowance,
            cwd: std::env::current_dir().ok(),
        }
    }
}
#[derive(Debug, Clone)]
pub struct Paths {
    pub home: PathBuf,
    pub config: PathBuf,
    pub data: PathBuf,
    pub state: PathBuf,
    pub cache: PathBuf,
    pub runtime: PathBuf,
    /// The corpus whose directory holds all the others but `runtime`, when
    /// the invocation selects one.
    pub corpus: Option<crate::corpus::Corpus>,
}
impl Paths {
    pub fn resolve(env: &EnvSnapshot) -> Result<Self, Error> {
        let home = env
            .get_os("HOME")
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
            .ok_or_else(|| Error::Invalid("HOME must be an absolute path".into()))?;
        let xdg = |name, fallback: &str| -> Result<PathBuf, Error> {
            // An empty value counts as unset (XDG base directory spec).
            let value = env
                .get_os(name)
                .filter(|value| !value.is_empty())
                .map_or_else(|| home.join(fallback), PathBuf::from);
            if !value.is_absolute() {
                return Err(Error::Invalid(format!("{name} must be an absolute path")));
            }
            Ok(value)
        };
        let config = xdg("XDG_CONFIG_HOME", ".config")?;
        let data = xdg("XDG_DATA_HOME", ".local/share")?;
        let state = xdg("XDG_STATE_HOME", ".local/state")?;
        let default_runtime = state.join("runtime");
        // The login session's temporary directory is usually shorter than a
        // home-derived path and survives through sibling client invocations.
        #[cfg(target_os = "macos")]
        let default_runtime = env
            .get_os("TMPDIR")
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
            .unwrap_or(default_runtime);
        let cache = xdg("XDG_CACHE_HOME", ".cache")?;
        let runtime = env
            .get_os("XDG_RUNTIME_DIR")
            .map_or(default_runtime, PathBuf::from);
        if !runtime.is_absolute() {
            return Err(Error::Invalid("XDG_RUNTIME_DIR must be absolute".into()));
        }
        Ok(Self {
            home,
            config,
            data,
            state,
            cache,
            runtime,
            corpus: None,
        })
    }
    fn deployment_file(&self) -> PathBuf {
        self.config.join("polylogue/polylogue.toml")
    }
    /// Pending inputs remain under the same path key even while the daemon is stopped.
    fn archive_state_home(&self, archive: &Path) -> PathBuf {
        let key = crate::runtime_dir::archive_key(archive);
        self.state
            .join("polylogue-archives/by-path")
            .join(key.to_hex().as_str())
    }
    pub fn runtime_dir(&self, archive: &Path) -> PathBuf {
        self.runtime
            .join("polylogue")
            .join(crate::runtime_dir::archive_path_hash(archive))
    }
    /// The socket the archive's daemon answers on, in its runtime directory.
    pub fn socket(&self, archive: &Path) -> PathBuf {
        self.runtime_dir(archive).join("daemon.sock")
    }
    /// Rebuildable Git roots, scoped to the working tree whose HEAD was read.
    pub fn git_roots(&self, repository: &Path) -> PathBuf {
        let key = blake3::hash(repository.as_os_str().as_encoded_bytes());
        self.cache
            .join("polylogue")
            .join("git-roots")
            .join(format!("{}.json", &key.to_hex()[..32]))
    }
}
#[derive(Clone)]
pub struct HttpConfig {
    /// Where the web reader listens; `None` when it is turned off.
    pub listen: Option<SocketAddr>,
    pub token: Option<BearerToken>,
    /// The certificate and key the listener serves TLS with, on any bind;
    /// required off loopback.
    pub tls: Option<TlsFiles>,
}
/// The two PEM files of the web listener's TLS: the certificate chain
/// and its private key. The listener rereads them when either changes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TlsFiles {
    pub cert: PathBuf,
    pub key: PathBuf,
}
#[derive(Clone)]
pub struct BearerToken(String);
impl BearerToken {
    pub fn expose(&self) -> &str {
        &self.0
    }
}
impl std::fmt::Debug for BearerToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BearerToken([redacted])")
    }
}
#[derive(Clone)]
pub struct Config {
    pub paths: Paths,
    pub archive: PathBuf,
    pub http: HttpConfig,
    pub identity: Identity,
    pub requests: polylogue_model::user::RequestMetadata,
    pub notices: Outlets,
    /// Effective deployment catalog, or the diagnostic shown in status when
    /// an invalid `prices.toml` causes fallback to the built-in catalog.
    pub prices: Result<Arc<polylogue_model::Catalog>, String>,
    pub notification_bus_address: Option<String>,
    pub embedding_credentials: crate::embeddings::Credentials,
    /// Whether the daemon runs the background embedding fill. A fixture
    /// daemon takes its turns from the test instead.
    pub embeds_in_background: bool,
    standalone_day: Option<DaySetting>,
}
impl Config {
    pub(crate) fn price_catalog(&self) -> Arc<polylogue_model::Catalog> {
        self.prices
            .as_ref()
            .map(Arc::clone)
            .unwrap_or_else(|_| polylogue_model::Catalog::builtin_shared())
    }

    pub fn standalone_day(&self) -> Result<&DaySetting, Error> {
        self.standalone_day.as_ref().ok_or(Error::SinexDay)
    }
    /// A separate synthetic archive receives its own explicit day and no
    /// deployment outlets or paid credentials from the operator's archive.
    pub fn standalone_for_archive(
        &self,
        archive: PathBuf,
        day: DaySetting,
    ) -> Result<Arc<Self>, Error> {
        if !archive.is_absolute() {
            return Err(Error::Invalid(
                "the standalone archive path must be absolute".into(),
            ));
        }
        let mut config = self.clone();
        config.archive = archive;
        config.standalone_day = Some(day);
        config.http = HttpConfig {
            listen: Some(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0)),
            token: None,
            tls: None,
        };
        config.notices = Outlets::default();
        config.notification_bus_address = None;
        config.embedding_credentials = crate::embeddings::Credentials::new(None);
        Ok(Arc::new(config))
    }
}
/// What every client invocation loads: where the archive and the
/// per-user directories are, and how output is shown.
#[derive(Debug, Clone)]
pub struct Client {
    pub roots: polylogue_engine::Roots,
    /// The directories a harness program is looked up in, in order: the
    /// `PATH` the process was started with. A fixture names none, so no
    /// installed harness is run.
    pub programs: Vec<PathBuf>,
    pub paths: Paths,
    pub archive: PathBuf,
    pub(crate) mcp_socket: Option<PathBuf>,
    /// How `polylogue mcp` relaunches itself (its arguments are set by the
    /// command).
    pub(crate) mcp_relaunch: mcp_relaunch::Relaunch,
    pub clock: WallClock,
    pub output: OutputConfig,
    /// The pager a terminal read is shown through: `$PAGER`, else `less -FRX`.
    pub pager: String,
    pub editor: Option<String>,
    /// Zsh reads its startup files here when ZDOTDIR is set.
    pub zsh_directory: PathBuf,
    /// The deployment's logical day, or why it cannot be resolved; a
    /// standalone daemon refuses to start without it.
    day: Result<DaySetting, String>,
    deployment: DeploymentFile,
}
impl Client {
    /// The zone a client shows times in: the logical day's, or UTC when
    /// the deployment names none that resolves.
    pub fn zone(&self) -> jiff::tz::TimeZone {
        self.day
            .as_ref()
            .map_or(jiff::tz::TimeZone::UTC, |day| day.zone().clone())
    }
}
/// The parts of the loaded deployment file only `Startup::extend` reads.
#[derive(Debug, Clone)]
struct DeploymentFile {
    overrides: Overrides,
    cwd: PathBuf,
    /// The directory of `polylogue.toml`, against which its relative paths
    /// and its neighbouring files resolve.
    base: PathBuf,
    http: HttpFile,
}
/// A client's configuration extended with what only the daemon and the
/// commands that run the engine here need.
pub struct Startup {
    pub client: Client,
    pub config: Arc<Config>,
    pub engine: polylogue_engine::Config,
    /// Why `sinex.toml` keeps the daemon from starting, if it does.
    pub mode_refusal: Option<crate::daemon::service::ModeRefused>,
    pub(crate) lifecycle: crate::daemon::lifecycle::Inputs,
}
#[derive(Debug, Clone, Default)]
pub struct Overrides {
    pub config_file: Option<PathBuf>,
    pub archive: Option<PathBuf>,
    pub listen: Option<Listen>,
    pub auth_token_file: Option<PathBuf>,
    pub tls_cert: Option<PathBuf>,
    pub tls_key: Option<PathBuf>,
    pub state_home: Option<PathBuf>,
    /// The corpus as the invocation names it.
    pub corpus: Option<OsString>,
}
impl Overrides {
    pub fn config_path(&self, paths: &Paths, cwd: &Path) -> PathBuf {
        self.config_file
            .as_ref()
            .map(|path| absolute(path.clone(), cwd))
            .unwrap_or_else(|| paths.deployment_file())
    }
}
#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileConfig {
    archive: Option<PathBuf>,
    /// The directory Polylogue's state directory is under, in place of
    /// `$XDG_STATE_HOME`.
    state_home: Option<PathBuf>,
    cloud: Option<CloudFile>,
    http: Option<HttpFile>,
    day: Option<DayFile>,
}
/// Where another program leaves what it retrieved of coding sessions that
/// run at a provider.
#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct CloudFile {
    /// `hosted-session/1` files.
    sessions: Option<PathBuf>,
    /// The providers' own records, each with a description beside it.
    snapshots: Option<PathBuf>,
}
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct HttpFile {
    listen: Option<Listen>,
    auth_token_file: Option<PathBuf>,
    tls_cert: Option<PathBuf>,
    tls_key: Option<PathBuf>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DayFile {
    /// An IANA zone; the host's named zone when absent.
    zone: Option<String>,
    /// When a logical day starts; 04:00 when absent.
    start: Option<jiff::civil::Time>,
}
/// Creates `directory` (an archive's runtime directory) readable only by
/// this user, as the daemon and its clients both may first.
pub(crate) fn create_private_dir(directory: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(directory)?;
    std::fs::set_permissions(directory, std::fs::Permissions::from_mode(0o700))
}

/// A top-level string setting of a tool's TOML configuration file; `None`
/// when the file, or the key, is absent or the file is not TOML.
fn tool_setting(file: &Path, key: &str) -> Option<String> {
    let text = std::fs::read_to_string(file).ok()?;
    let table = toml::from_str::<toml::Table>(&text).ok()?;
    table.get(key)?.as_str().map(str::to_owned)
}

/// The web reader's listen setting: an address, or `off` for no web reader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Listen {
    Off,
    At(SocketAddr),
}
impl std::str::FromStr for Listen {
    type Err = std::net::AddrParseError;
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text {
            "off" => Ok(Self::Off),
            address => address.parse().map(Self::At),
        }
    }
}
impl<'de> Deserialize<'de> for Listen {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        text.parse().map_err(serde::de::Error::custom)
    }
}

/// Why the daemon refuses a listen address off loopback without both a
/// token and TLS.
pub const OFF_LOOPBACK: &str = "a non-loopback listen address requires an authentication token file (auth_token_file) and a TLS certificate and key (tls_cert and tls_key, PEM files); on a tailnet, `tailscale cert <name>` writes the two files";

fn absolute(path: PathBuf, base: &Path) -> PathBuf {
    use std::path::Component;
    let joined = if path.is_absolute() {
        path
    } else {
        base.join(path)
    };
    let mut resolved = PathBuf::new();
    for component in joined.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                resolved.pop();
            }
            _ => resolved.push(component.as_os_str()),
        }
    }
    resolved
}
fn optional_file(path: &Path) -> Result<Option<String>, Error> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(Some(text)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(source) => Err(Error::File {
            path: path.into(),
            source,
        }),
    }
}
fn deployment_file(
    paths: &Paths,
    overrides: &Overrides,
    cwd: &Path,
) -> Result<(PathBuf, FileConfig), Error> {
    let path = overrides.config_path(paths, cwd);
    // A file the caller names must exist; only the conventional file is
    // optional.
    let text = if overrides.config_file.is_some() {
        std::fs::read_to_string(&path)
            .map(Some)
            .map_err(|source| Error::File {
                path: path.clone(),
                source,
            })?
    } else {
        optional_file(&path)?
    };
    let file = text
        .map(|text| {
            toml::from_str(&text)
                .map_err(|error| Error::Invalid(format!("{}: {error}", path.display())))
        })
        .transpose()?
        .unwrap_or_default();
    Ok((path, file))
}
impl Client {
    /// Loads the configuration: the deployment file, then the flags, then
    /// the environment where it is meaningful. Tool roots can also depend on the
    /// tools' own configuration files.
    pub fn load(process: &ProcessInputs, overrides: Overrides) -> Result<Self, Error> {
        let (mut client, DayFile { zone, start }) = Self::without_day(process, overrides)?;
        let start = start.unwrap_or(jiff::civil::Time::constant(4, 0, 0, 0));
        client.day = match zone {
            Some(zone) => jiff::tz::TimeZone::get(&zone)
                .map_err(|error| error.to_string())
                .and_then(|zone| DaySetting::new(zone, start).map_err(|error| error.to_string())),
            None => DaySetting::system(start).map_err(|error| error.to_string()),
        };
        Ok(client)
    }

    /// [`Client::load`] before the logical day, which the caller resolves:
    /// finding a zone reads every directory of the zone database.
    fn without_day(
        process: &ProcessInputs,
        overrides: Overrides,
    ) -> Result<(Self, DayFile), Error> {
        let cwd = process.cwd.clone().ok_or(Error::WorkingDirectory)?;
        let paths = Paths::resolve(&process.environment)?;
        let (config_file, file) = deployment_file(&paths, &overrides, &cwd)?;
        let base = config_file
            .parent()
            .ok_or_else(|| Error::Invalid("configuration path has no parent".into()))?
            .to_owned();
        let deployed_archive = file
            .archive
            .map(|path| absolute(path, &base))
            .unwrap_or_else(|| paths.data.join("polylogue"));
        let archive = overrides.archive.as_ref().map_or_else(
            || deployed_archive.clone(),
            |path| absolute(path.clone(), &cwd),
        );
        let state_home = overrides
            .state_home
            .as_ref()
            .map(|path| absolute(path.clone(), &cwd))
            .or_else(|| {
                let resolved = polylogue_store::paths::HomePaths::resolved_root;
                // A deployment's capture state follows the archive it names.
                if archive != deployed_archive && resolved(&archive) != resolved(&deployed_archive)
                {
                    return None;
                }
                file.state_home
                    .map(|path| absolute(path, &base))
                    .or_else(|| {
                        (config_file == absolute(paths.deployment_file(), &cwd))
                            .then(|| paths.state.clone())
                    })
            });
        let mcp_socket = if overrides.archive.is_none() && overrides.config_file.is_none() {
            process
                .environment
                .get_os("POLYLOGUE_MCP_SOCKET")
                .filter(|path| !path.is_empty())
                .map(PathBuf::from)
                .map(|path| {
                    if path.is_absolute() && path.file_name().is_some() {
                        Ok(path)
                    } else {
                        Err(Error::Invalid(
                            "POLYLOGUE_MCP_SOCKET must be an absolute socket path".into(),
                        ))
                    }
                })
                .transpose()?
        } else {
            None
        };
        let day_file = file.day.unwrap_or(DayFile {
            zone: None,
            start: None,
        });
        let state_root = polylogue_sources::origin::Root::STATE;
        let state_variable = state_root.env.expect("the state root has a variable");
        let mut tool_dirs: BTreeMap<String, PathBuf> = polylogue_sources::origin::variable_roots()
            .into_iter()
            .filter(|(_, root)| *root != state_root)
            .filter_map(|(name, _)| {
                process
                    .environment
                    .get_os(name)
                    .map(|value| (name.to_string(), absolute(value.into(), &cwd)))
            })
            .collect();
        // Roots a tool's own configuration file moves (Codex's
        // `sqlite_home`), resolved as the tool resolves them.
        for setting in polylogue_sources::origin::ROOT_SETTINGS {
            let Some(variable) = setting.root.env else {
                continue;
            };
            let dir = setting.resolve(&paths.home, &tool_dirs, tool_setting);
            tool_dirs.insert(variable.to_string(), dir);
        }
        let state_home = state_home.unwrap_or_else(|| paths.archive_state_home(&archive));
        // The file's own word, then the variable, then a directory below the
        // state directory this archive uses.
        let mut named = BTreeSet::new();
        let cloud = file.cloud.unwrap_or_default();
        for (root, configured, default) in [
            (
                polylogue_sources::cloud_session::ROOT,
                cloud.sessions,
                "sessions",
            ),
            (
                polylogue_sources::cloud_snapshot::ROOT,
                cloud.snapshots,
                "snapshots",
            ),
        ] {
            let variable = root.env.expect("a setting has a variable");
            if let Some(path) = configured {
                tool_dirs.insert(variable.to_owned(), absolute(path, &base));
            }
            match tool_dirs.get(variable) {
                Some(directory) => {
                    named.insert(directory.clone());
                }
                None => {
                    let state = state_home.join(polylogue_sources::origin::STATE_DIR);
                    tool_dirs.insert(variable.to_owned(), state.join("cloud").join(default));
                }
            }
        }
        tool_dirs.insert(state_variable.to_owned(), state_home);
        let client = Self {
            roots: polylogue_engine::Roots {
                home: paths.home.clone(),
                tool_dirs,
                named,
            },
            programs: process
                .environment
                .get_os("PATH")
                .map(|path| std::env::split_paths(path).collect())
                .unwrap_or_default(),
            zsh_directory: process
                .environment
                .get_os("ZDOTDIR")
                .map(|path| absolute(path.into(), &cwd))
                .unwrap_or_else(|| paths.home.clone()),
            paths,
            archive,
            mcp_socket,
            mcp_relaunch: crate::mcp::relaunch(&process.environment, &overrides),
            clock: process.clock.clone(),
            output: process.output,
            editor: process
                .environment
                .text("VISUAL")?
                .filter(|s| !s.trim().is_empty())
                .or(process
                    .environment
                    .text("EDITOR")?
                    .filter(|s| !s.trim().is_empty()))
                .map(str::to_owned),
            pager: process
                .environment
                .text("PAGER")?
                .filter(|pager| !pager.trim().is_empty())
                .unwrap_or("less -FRX")
                .to_owned(),
            day: Err("the logical day was not read".into()),
            deployment: DeploymentFile {
                overrides,
                cwd,
                base,
                http: file.http.unwrap_or_default(),
            },
        };
        Ok((client, day_file))
    }
}

impl crate::hook::Setup {
    /// Loads what a hook reads: the deployment file for the archive and the
    /// state directory, and nothing the daemon alone needs.
    pub fn load(process: &ProcessInputs, overrides: Overrides) -> Result<Self, Error> {
        let (client, _) = Client::without_day(process, overrides)?;
        let host = match &process.identity {
            Some(identity) => identity.host.clone(),
            None => host_identity()?.host,
        };
        Ok(Self {
            paths: client.paths,
            archive: client.archive,
            roots: client.roots,
            host,
            clock: client.clock,
            inputs: crate::hook::Inputs {
                capture_only: process
                    .environment
                    .get_os("POLYLOGUE_HOOK_CONTEXT")
                    .is_some_and(|value| value == "off"),
                kitty_pid: process
                    .environment
                    .get_os("KITTY_PID")
                    .and_then(OsStr::to_str)
                    .and_then(|value| value.parse::<u32>().ok())
                    .filter(|pid| *pid > 0),
                kitty_window: process
                    .environment
                    .get_os("KITTY_WINDOW_ID")
                    .and_then(OsStr::to_str)
                    .filter(|value| !value.is_empty())
                    .map(str::to_string),
            },
        })
    }
}
#[cfg(not(target_os = "macos"))]
fn host_identity() -> Result<Identity, Error> {
    let read_line = |path: &str| -> Result<String, Error> {
        let value = std::fs::read_to_string(path).map_err(|source| Error::File {
            path: path.into(),
            source,
        })?;
        if value.trim().is_empty() {
            return Err(Error::Invalid(format!("identity file {path} is empty")));
        }
        Ok(value.trim().into())
    };
    Ok(Identity {
        machine: read_line("/etc/machine-id")?,
        host: read_line("/proc/sys/kernel/hostname")?,
    })
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
fn host_identity() -> Result<Identity, Error> {
    let mut bytes = [0; 16];
    let timeout = libc::timespec {
        tv_sec: 1,
        tv_nsec: 0,
    };
    // SAFETY: gethostuuid receives a writable 16-byte UUID buffer and a valid timeout.
    if unsafe { libc::gethostuuid(bytes.as_mut_ptr(), &timeout) } != 0 {
        return Err(Error::Invalid(format!(
            "cannot read the machine UUID: {}",
            std::io::Error::last_os_error()
        )));
    }
    let machine = uuid::Uuid::from_bytes(bytes);
    if machine.is_nil() {
        return Err(Error::Invalid("the machine UUID is empty".into()));
    }
    let mut hostname = [0_u8; 256];
    // SAFETY: The output pointer is writable for the supplied 256-byte length.
    if unsafe { libc::gethostname(hostname.as_mut_ptr().cast(), hostname.len()) } != 0 {
        return Err(Error::Invalid(format!(
            "cannot read the hostname: {}",
            std::io::Error::last_os_error()
        )));
    }
    let host = std::ffi::CStr::from_bytes_until_nul(&hostname)
        .ok()
        .and_then(|name| name.to_str().ok())
        .filter(|name| !name.trim().is_empty())
        .ok_or_else(|| Error::Invalid("the hostname is empty or invalid UTF-8".into()))?;
    Ok(Identity {
        machine: machine.simple().to_string(),
        host: host.into(),
    })
}

impl Startup {
    /// Adds what only the daemon and the commands that run the engine in
    /// this process need: the machine identity, the HTTP listener and its
    /// token, the archive mode from `sinex.toml` and the outlets in
    /// `notices.toml`.
    pub fn extend(client: Client, process: &ProcessInputs) -> Result<Self, Error> {
        let identity = process
            .identity
            .clone()
            .map(Ok)
            .unwrap_or_else(host_identity)?;
        let workers = process
            .allowance
            .worker_limit(None)
            .ok_or_else(|| Error::Invalid("the process CPU allowance is unavailable".into()))?;
        let DeploymentFile {
            overrides,
            cwd,
            base,
            http,
        } = client.deployment.clone();
        let listen = process
            .environment
            .text("POLYLOGUE_LISTEN")?
            .map(|text| {
                text.parse::<Listen>()
                    .map_err(|error| Error::Invalid(format!("POLYLOGUE_LISTEN: {error}")))
            })
            .transpose()?
            .or(overrides.listen)
            .or(http.listen)
            .unwrap_or(Listen::At(SocketAddr::new(
                IpAddr::V4(Ipv4Addr::LOCALHOST),
                8765,
            )));
        let listen = match listen {
            Listen::Off => None,
            Listen::At(address) => Some(address),
        };
        // A file setting: the environment, then the flag (both against the
        // working directory), then the deployment file (against its folder).
        let file_setting = |variable: &str, flag: Option<PathBuf>, file: Option<PathBuf>| {
            process
                .environment
                .get_os(variable)
                .map(|path| absolute(path.into(), &cwd))
                .or_else(|| flag.map(|path| absolute(path, &cwd)))
                .or_else(|| file.map(|path| absolute(path, &base)))
        };
        let token_file = file_setting(
            "POLYLOGUE_AUTH_TOKEN_FILE",
            overrides.auth_token_file,
            http.auth_token_file,
        );
        let tls = match (
            file_setting("POLYLOGUE_TLS_CERT", overrides.tls_cert, http.tls_cert),
            file_setting("POLYLOGUE_TLS_KEY", overrides.tls_key, http.tls_key),
        ) {
            (Some(cert), Some(key)) => Some(TlsFiles { cert, key }),
            (None, None) => None,
            (Some(_), None) => {
                return Err(Error::Invalid(
                    "tls_cert is set without tls_key; the web listener needs both PEM files or neither".into(),
                ));
            }
            (None, Some(_)) => {
                return Err(Error::Invalid(
                    "tls_key is set without tls_cert; the web listener needs both PEM files or neither".into(),
                ));
            }
        };
        let token = token_file
            .map(|path| {
                let value = std::fs::read_to_string(&path).map_err(|source| Error::File {
                    path: path.clone(),
                    source,
                })?;
                let value = value.trim_end();
                if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_graphic()) {
                    return Err(Error::Invalid(format!(
                        "authentication token file {} must contain one nonempty ASCII bearer token",
                        path.display()
                    )));
                }
                Ok(BearerToken(value.into()))
            })
            .transpose()?;
        if listen.is_some_and(|listen| !listen.ip().is_loopback())
            && (token.is_none() || tls.is_none())
        {
            return Err(Error::Invalid(OFF_LOOPBACK.into()));
        }
        if let Some(files) = &tls {
            crate::web::tls::Pair::load(files).map_err(Error::Invalid)?;
        }
        let mode_path = if overrides.config_file.is_some() {
            base.join("sinex.toml")
        } else {
            client.archive.join("sinex.toml")
        };
        let mode_refusal = mode_refusal(&mode_path);
        let standalone = mode_refusal.is_none();
        let notices = if client.paths.corpus.is_some() {
            Outlets::default()
        } else {
            notices::read(&base.join("notices.toml"))?
        };
        let prices = read_prices(&base.join("prices.toml"));
        let notification_bus_address = process
            .environment
            .text("DBUS_SESSION_BUS_ADDRESS")?
            .map(str::to_string);
        let engine = polylogue_engine::Config::new(
            client.roots.clone(),
            identity.machine.clone(),
            identity.host.clone(),
            workers,
            process.clock.clone(),
        )
        .map_err(|error| Error::Invalid(error.to_string()))?
        .fit_workers_to_readers();
        let config = Arc::new(Config {
            paths: client.paths.clone(),
            archive: client.archive.clone(),
            http: HttpConfig { listen, token, tls },
            requests: polylogue_model::user::RequestMetadata::new(
                identity.machine.clone(),
                process.clock.clone(),
            ),
            identity,
            notices,
            prices,
            notification_bus_address,
            embedding_credentials: crate::embeddings::Credentials::new(
                process
                    .environment
                    .text("VOYAGE_API_KEY")?
                    .map(str::to_string),
            ),
            embeds_in_background: client.paths.corpus.is_none(),
            standalone_day: standalone
                .then(|| client.day.clone().map_err(Error::Invalid))
                .transpose()?,
        });
        Ok(Self {
            config,
            engine,
            mode_refusal,
            lifecycle: crate::daemon::lifecycle::Inputs::from_environment(
                &process.environment,
                std::process::id(),
            )?,
            client,
        })
    }
}
/// A fixture archive's runtime root, beside the archive and derived from
/// its path alone, so a test that holds only the archive finds its daemon
/// ([`crate::client::Address::for_test`]).
#[cfg(test)]
pub(crate) fn test_runtime(archive: &Path) -> PathBuf {
    let mut name = archive.file_name().unwrap_or_default().to_os_string();
    name.push(".runtime");
    archive.with_file_name(name)
}
#[cfg(test)]
impl Config {
    /// A fixture configuration from explicit engine inputs. It never captures
    /// environment, opens deployment files or connects a notification bus.
    pub(crate) fn for_test(engine: &polylogue_engine::Config, archive: &Path) -> Arc<Self> {
        assert!(engine.roots.home.is_absolute() && archive.is_absolute());
        let paths = Paths {
            home: engine.roots.home.clone(),
            config: engine.roots.home.join(".config"),
            data: engine.roots.home.join(".local/share"),
            state: engine.roots.home.join(".local/state"),
            cache: engine.roots.home.join(".cache"),
            runtime: test_runtime(archive),
            corpus: None,
        };
        Arc::new(Self {
            paths,
            archive: archive.into(),
            http: HttpConfig {
                listen: Some(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0)),
                token: None,
                tls: None,
            },
            identity: Identity {
                machine: engine.machine.clone(),
                host: engine.host.clone(),
            },
            requests: polylogue_model::user::RequestMetadata::new(
                engine.machine.clone(),
                engine.clock.clone(),
            ),
            notices: Outlets::default(),
            prices: Ok(polylogue_model::Catalog::builtin_shared()),
            notification_bus_address: None,
            embedding_credentials: crate::embeddings::Credentials::new(None),
            embeds_in_background: false,
            standalone_day: Some(
                DaySetting::new(
                    jiff::tz::TimeZone::UTC,
                    jiff::civil::Time::constant(4, 0, 0, 0),
                )
                .expect("named fixture day"),
            ),
        })
    }
}
#[cfg(test)]
impl Client {
    /// The client part of `Config::for_test`'s fixture.
    pub(crate) fn for_test(config: &Config, engine: &polylogue_engine::Config) -> Self {
        Self {
            paths: config.paths.clone(),
            archive: config.archive.clone(),
            mcp_socket: None,
            mcp_relaunch: mcp_relaunch::Relaunch::default(),
            roots: engine.roots.clone(),
            programs: Vec::new(),
            clock: engine.clock.clone(),
            output: OutputConfig::new(false, false, true, None),
            pager: "cat".into(),
            editor: None,
            zsh_directory: config.paths.home.clone(),
            day: Ok(config
                .standalone_day
                .clone()
                .expect("fixture configurations are standalone")),
            deployment: DeploymentFile {
                overrides: Overrides::default(),
                cwd: config.paths.home.clone(),
                base: config.paths.config.join("polylogue"),
                http: HttpFile::default(),
            },
        }
    }
}
#[cfg(test)]
impl Startup {
    pub(crate) fn for_test(engine: polylogue_engine::Config, archive: &Path) -> Self {
        let config = Config::for_test(&engine, archive);
        Self {
            client: Client::for_test(&config, &engine),
            config,
            engine,
            mode_refusal: None,
            lifecycle: crate::daemon::lifecycle::Inputs::from_environment(
                &EnvSnapshot::from_values([]),
                0,
            )
            .expect("empty service environment"),
        }
    }
}

/// Why `sinex.toml` keeps the daemon from starting: it cannot be read, or
/// it names a mode other than standalone. Primary mode is not built in this
/// version (`docs/primary-mode.md`); the start refuses rather than run in
/// another mode. No file is standalone.
pub(crate) fn mode_refusal(path: &Path) -> Option<crate::daemon::service::ModeRefused> {
    #[derive(Deserialize)]
    struct Header {
        mode: String,
    }
    let problem = match optional_file(path) {
        Ok(None) => return None,
        Ok(Some(text)) => match toml::from_str::<Header>(&text) {
            Ok(header) if header.mode == "standalone" => return None,
            Ok(header) if header.mode == "primary" => {
                "it sets mode = \"primary\", which this version cannot run; remove the file or set mode = \"standalone\"".to_owned()
            }
            Ok(header) => format!("unknown archive mode {:?}", header.mode),
            Err(error) => error.to_string(),
        },
        Err(error) => error.to_string(),
    };
    Some(crate::daemon::service::ModeRefused {
        path: path.into(),
        problem,
    })
}

/// The user's price overrides in `prices.toml` (`docs/measures.md`, The
/// price catalog): a `[models.NAME]` table, or `[[models.NAME]]` tables
/// with `effective` days, holding a catalog row's rates; each replaces the
/// built-in row of that model and effective day or adds one. No file is no
/// override.
pub(crate) fn price_overrides(path: &Path) -> Result<Option<polylogue_model::Catalog>, String> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Overrides {
        models: BTreeMap<String, polylogue_model::price::Rows>,
    }
    let text = optional_file(path).map_err(|error| error.to_string())?;
    let Some(text) = text else {
        return Ok(None);
    };
    let overrides = toml::from_str::<Overrides>(&text)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(Some(
        polylogue_model::Catalog::builtin().with_overrides(overrides.models),
    ))
}

/// Resolve the deployment's prices and retain any validation diagnostic.
fn read_prices(path: &Path) -> Result<Arc<polylogue_model::Catalog>, String> {
    price_overrides(path)
        .map(|catalog| catalog.map_or_else(polylogue_model::Catalog::builtin_shared, Arc::new))
        .inspect_err(|error| {
            polylogue_store::log!(
                warning,
                "price overrides refused, built-in prices stay in force: {error}"
            );
        })
}

#[cfg(test)]
impl crate::hook::Setup {
    pub(crate) fn for_test(engine: &polylogue_engine::Config, archive: &Path) -> Self {
        Self {
            paths: Config::for_test(engine, archive).paths.clone(),
            archive: archive.into(),
            roots: engine.roots.clone(),
            host: engine.host.clone(),
            clock: engine.clock.clone(),
            inputs: crate::hook::Inputs {
                capture_only: false,
                kitty_pid: None,
                kitty_window: None,
            },
        }
    }
}

#[cfg(test)]
mod tests;
