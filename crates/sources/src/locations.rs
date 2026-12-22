//! The files tools write beside their transcripts, and files that are account
//! state or program data. Paths are relative to the tool's own home.
use crate::Root;
use polylogue_model::SessionId;
use std::path::{Component, Path, PathBuf};

pub struct Tool {
    pub name: &'static str,
    pub root: Root,
    pub locations: &'static [Location],
    pub ignored: &'static [(&'static str, &'static str)],
    /// A directory of the home whose subdirectories are each a full home of
    /// the tool (Hermes profiles).
    pub profiles: Option<&'static str>,
    /// Other directories the tool's own configuration can put some of its
    /// files in (Codex's SQLite home), walked with the same ignored list
    /// so the tool's files there are classified as they are in its home.
    pub other_roots: &'static [Root],
    /// Whether a git working tree inside the home is the user's own project
    /// rather than the tool's data.
    pub user_projects: bool,
    /// The origin of the tool's compressed (`.zst`) files.
    pub compressed: Option<&'static str>,
}

polylogue_model::stored_names! {
    /// What a side file is: a file a tool keeps beside its sessions that is
    /// stored but not read as a session. Stored in the index's `side_file`
    /// table and shown by `status`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
    pub enum SideKind {
        /// A tool output too long for the transcript.
        ToolOutput => "tool output",
        /// A file's content before an edit, or a checkpoint of the tree.
        FileHistory => "file history",
        TodoList => "todo list",
        /// One task of a task list.
        Task => "task",
        Plan => "plan",
        /// What the tool remembers across sessions.
        Memory => "memory",
        /// A subagent's or session's description beside its transcript.
        AgentMetadata => "agent metadata",
        /// A background or scheduled job's state.
        BackgroundJob => "background job",
        /// A workflow run's snapshot.
        Workflow => "workflow",
        WorkflowScript => "workflow script",
        /// The tool's own list of a project's sessions.
        SessionIndex => "session index",
        /// A run on another machine and how it was started.
        RemoteRun => "remote run",
        Paste => "paste",
        Team => "team",
        UsageData => "usage data",
        HistorySummary => "history summary",
        /// The shell environment a session's commands ran in.
        ShellSnapshot => "shell snapshot",
        /// Which process runs which session now.
        LiveState => "live session state",
        DebugLog => "debug log",
        McpLog => "MCP server log",
        /// The prompts typed, across sessions.
        PromptHistory => "prompt history",
        /// A session file of a layout no reader reads.
        SessionFile => "session file",
        /// A rollout compressed by the tool.
        CompressedRollout => "compressed rollout",
        Attachment => "attachment",
        Suggestion => "suggestion",
        /// A file the agent wrote for its conversation (task lists, plans,
        /// walkthroughs).
        AgentArtifact => "agent artifact",
        Annotation => "annotation",
        Knowledge => "knowledge",
        Settings => "settings",
        /// The tool's own state between runs.
        ToolState => "tool state",
        Database => "database",
        /// A request the tool sent to a model, written out whole.
        RequestDump => "request dump",
        Trace => "trace",
        /// Standing instructions the tool reads at every start.
        Instructions => "instructions",
        /// A local file a session's records refer to, captured beside them.
        LocalFile => "attached local file",
        /// An image, audio file or page an export carries beside its
        /// conversations.
        ExportAsset => "export attachment",
        /// Raw bytes fetched for a specific revision of an AI Studio prompt.
        DriveAttachment => "Drive attachment",
    }
}

/// A side file's kind and the session its path names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SideFile {
    /// The tool whose file it is (`claude-code`), or the origin when the
    /// file is no one tool's (`export-file`).
    pub tool: &'static str,
    pub kind: SideKind,
    pub session: Option<SessionId>,
}

impl SideFile {
    pub const fn unlinked(tool: &'static str, kind: SideKind) -> Self {
        Self {
            tool,
            kind,
            session: None,
        }
    }
}

/// A place a tool keeps files, relative to its home, and what they are.
#[derive(Debug, Clone, Copy)]
pub struct Location {
    /// A glob of path components: `*` within one, `**` for any number.
    pub pattern: &'static str,
    pub kind: SideKind,
    /// A literal file the harness also reads in a working tree.
    pub in_repository: bool,
    /// The origin whose session the files belong to and the component of
    /// the path that names it, when the path names one.
    pub session: Option<(&'static str, SessionIn)>,
}

/// Which component of a path relative to the tool's home names a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionIn {
    /// The directory at this position (counted from 0).
    Directory(usize),
    /// The directory at this position, after the prefix the tool writes
    /// before the ID (`session-<id>`).
    PrefixedDirectory(usize, &'static str),
    /// The file name up to its first `.`, when the file is at this position.
    FileStem(usize),
}

const fn at(pattern: &'static str, kind: SideKind) -> Location {
    Location {
        pattern,
        kind,
        in_repository: false,
        session: None,
    }
}

const fn instruction(name: &'static str) -> Location {
    Location {
        in_repository: true,
        ..at(name, SideKind::Instructions)
    }
}

impl Location {
    const fn session_directory(self, origin: &'static str, position: usize) -> Self {
        Self {
            session: Some((origin, SessionIn::Directory(position))),
            ..self
        }
    }

    const fn session_file(self, origin: &'static str, position: usize) -> Self {
        Self {
            session: Some((origin, SessionIn::FileStem(position))),
            ..self
        }
    }

    /// The session `relative` (a path under the home, as components) names.
    fn session_of(&self, relative: &[&str]) -> Option<SessionId> {
        let (origin, at) = self.session?;
        let native = match at {
            SessionIn::Directory(n) if n + 1 < relative.len() => relative[n],
            SessionIn::PrefixedDirectory(n, prefix) if n + 1 < relative.len() => {
                relative[n].strip_prefix(prefix)?
            }
            SessionIn::FileStem(n) if n + 1 == relative.len() => {
                relative[n].split('.').next().unwrap_or_default()
            }
            _ => return None,
        };
        crate::document::session_id(origin, native)
    }
}

/// The side file an input of `origin` at `path` is, from the origin's
/// declaration; `None` when the origin's files are not side files or the
/// path is no place the origin declares.
pub fn side_file(origin: &str, path: &str) -> Option<SideFile> {
    (crate::origin::by_name(origin)?.side_file?)(Path::new(path))
}

/// The pattern a file no location or ignored entry names is counted under,
/// from its path relative to the walked root: its top directory and its
/// extension (`plugins/**/*.js`, `*.txt`, `cache/**/*`), so a changed
/// location or file name shows as its own row. A top directory with a digit
/// in its name (a date, an ID) is `*`, which keeps the rows few.
pub fn unrecognized_pattern(relative: &Path) -> String {
    let names: Vec<_> = relative
        .components()
        .filter_map(|part| match part {
            Component::Normal(name) => Some(name.to_string_lossy()),
            _ => None,
        })
        .collect();
    let file = match names.last().and_then(|name| {
        name.rsplit_once('.')
            .map(|(stem, ext)| (stem.is_empty(), ext.to_owned()))
    }) {
        Some((false, extension)) => format!("*.{extension}"),
        _ => "*".to_owned(),
    };
    match names.as_slice() {
        [] | [_] => file,
        [top, ..] if top.chars().any(|c| c.is_ascii_digit()) => format!("*/**/{file}"),
        [top, ..] => format!("{top}/**/{file}"),
    }
}

/// A file found at one of [`TOOLS`]' locations, from its full path. The
/// home is where the path's start ends in the tool's default home (or one
/// of its profiles); otherwise prefer a literal repository instruction
/// before inferring a relocated home from the longest matching path.
pub fn tool_side_file(path: &Path) -> Option<SideFile> {
    let names: Vec<&str> = path
        .components()
        .filter_map(|part| match part {
            Component::Normal(name) => name.to_str(),
            _ => None,
        })
        .collect();
    let mut best: Option<((u8, isize), &Tool, &Location, usize)> = None;
    for start in 0..names.len() {
        let relative: PathBuf = names[start..].iter().collect();
        let matched = Matched::of(&relative);
        for tool in TOOLS {
            let Some(location) = tool
                .locations
                .iter()
                .find(|location| matched.location(location.pattern))
            else {
                continue;
            };
            let rank = if tool.is_home(&names[..start]) {
                (0, -(start as isize))
            } else if location.in_repository {
                (1, start as isize)
            } else {
                (2, start as isize)
            };
            if best.as_ref().is_none_or(|(known, ..)| rank < *known) {
                best = Some((rank, tool, location, start));
            }
        }
    }
    let (_, tool, location, start) = best?;
    Some(SideFile {
        tool: tool.name,
        kind: location.kind,
        session: location.session_of(&names[start..]),
    })
}

/// A file of the `claude-code-side` origin, its kind and session named by
/// the reader's own rule for where it lies ([`crate::claude_code::side`]).
pub(crate) fn claude_code_side_file(path: &Path) -> Option<SideFile> {
    use crate::claude_code::side::SideFileKind;
    let (kind, session) = match SideFileKind::from_path(path)? {
        SideFileKind::Todos { session, .. } => (SideKind::TodoList, Some(session)),
        SideFileKind::Task { session } => (SideKind::Task, Some(session)),
        SideFileKind::Meta { session, .. } => (SideKind::AgentMetadata, session),
        SideFileKind::JobState | SideFileKind::JobTimeline => (SideKind::BackgroundJob, None),
        SideFileKind::FileSnapshot { session, .. } => (SideKind::FileHistory, Some(session)),
        SideFileKind::ToolResult { session, .. } => (SideKind::ToolOutput, Some(session)),
        SideFileKind::Plan => (SideKind::Plan, None),
        SideFileKind::Memory => (SideKind::Memory, None),
    };
    Some(SideFile {
        tool: crate::claude_code::ORIGIN,
        kind,
        session: session
            .and_then(|native| crate::document::session_id(crate::claude_code::ORIGIN, &native)),
    })
}

impl Tool {
    /// Whether `start` ends in the tool's default home or one of its
    /// profiles.
    fn is_home(&self, start: &[&str]) -> bool {
        let home: Vec<&str> = self.root.default.split('/').collect();
        start.ends_with(&home)
            || self.profiles.is_some_and(|profiles| {
                start.len() >= home.len() + 2
                    && start[start.len() - 2] == profiles
                    && start[..start.len() - 2].ends_with(&home)
            })
    }
}

/// Every declared path pattern (the origins' locations and the tools'
/// locations and ignored lists), compiled once into one set. A pattern is a
/// glob over the whole path below its root: `*` within one component, `**`
/// across any number of them.
struct Declared {
    set: globset::GlobSet,
    index: std::collections::HashMap<&'static str, usize>,
}

static DECLARED: std::sync::LazyLock<Declared> = std::sync::LazyLock::new(|| {
    let tools = TOOLS.iter().chain([&OWN_STATE]).flat_map(|tool| {
        tool.locations
            .iter()
            .map(|location| location.pattern)
            .chain(tool.ignored.iter().map(|(pattern, _)| *pattern))
    });
    let mut index = std::collections::HashMap::new();
    let mut set = globset::GlobSetBuilder::new();
    for pattern in crate::ORIGINS
        .iter()
        .flat_map(|origin| origin.locations.iter().copied())
        .chain(tools)
    {
        let next = index.len();
        if let std::collections::hash_map::Entry::Vacant(slot) = index.entry(pattern) {
            set.add(
                globset::GlobBuilder::new(pattern)
                    .literal_separator(true)
                    .build()
                    .unwrap_or_else(|error| panic!("declared pattern {pattern}: {error}")),
            );
            slot.insert(next);
        }
    }
    Declared {
        set: set.build().expect("declared patterns"),
        index,
    }
});

/// The declared patterns one path matches, the path taken below a root.
pub struct Matched<'p> {
    relative: &'p Path,
    patterns: Vec<usize>,
}

impl<'p> Matched<'p> {
    pub fn of(relative: &'p Path) -> Self {
        Self {
            relative,
            patterns: DECLARED.set.matches(relative),
        }
    }

    /// The path, below its root.
    pub fn relative(&self) -> &'p Path {
        self.relative
    }

    /// Whether the declared `pattern` matches the whole path, never a
    /// suffix guessed from another tool's directory.
    pub fn path(&self, pattern: &str) -> bool {
        let id = DECLARED
            .index
            .get(pattern)
            .unwrap_or_else(|| panic!("{pattern} is not a declared pattern"));
        self.patterns.binary_search(id).is_ok()
    }

    /// Whether the declared location `pattern` matches the path. A
    /// location enters a hidden directory only where it names it: a `*` or
    /// `**` does not reach into `.cache/`, `.system_generated/` names it.
    pub fn location(&self, pattern: &str) -> bool {
        self.path(pattern) && names_its_hidden_directories(self.relative, pattern)
    }
}

/// Whether every hidden directory on `relative` (a component starting with
/// `.` above the file) is a component `pattern` writes out.
fn names_its_hidden_directories(relative: &Path, pattern: &str) -> bool {
    let mut directories = relative.components().rev().skip(1);
    directories.all(|directory| {
        let name = directory.as_os_str().as_encoded_bytes();
        !name.starts_with(b".") || pattern.split('/').any(|segment| segment.as_bytes() == name)
    })
}

/// Whether `path` ends in the layout `pattern` (a declared pattern)
/// describes below a directory that ends in `root` (components, possibly
/// none): a pattern's own `**` matches any number of components.
pub fn ends_in(path: &Path, root: &str, pattern: &str) -> bool {
    let root = Path::new(root);
    let components: Vec<_> = path.components().collect();
    (0..components.len()).any(|start| {
        let (above, below) = components.split_at(start);
        let above: PathBuf = above.iter().collect();
        above.ends_with(root) && Matched::of(&below.iter().collect::<PathBuf>()).path(pattern)
    })
}

pub const HERMES_ROOT: Root = Root {
    env: Some("HERMES_HOME"),
    default: ".hermes",
};

/// Both Antigravity homes hold the same kinds of program and account files.
const ANTIGRAVITY_IGNORED: &[(&str, &str)] = &[
    ("**/*-wal", "database sidecar"),
    ("**/*-shm", "database sidecar"),
    ("**/*-journal", "database sidecar"),
    ("oauth_token", "secret or account state"),
    ("bin/**", "program files"),
    ("builtin/**", "program files"),
    ("cache/**", "cache"),
    ("updater/**", "program files"),
    ("crashes/**", "diagnostics"),
    ("log/**", "diagnostics"),
    ("*.lock", "tool lock"),
];

/// What the Antigravity IDE keeps under its data folder.
const ANTIGRAVITY_IDE_LOCATIONS: &[Location] = &[
    at("conversations/*.pb", SideKind::SessionFile),
    at("brain/*/.system_generated/**", SideKind::SessionFile).session_directory("antigravity", 1),
    at("brain/**", SideKind::AgentArtifact).session_directory("antigravity", 1),
    at("annotations/*.pbtxt", SideKind::Annotation),
    at("implicit/**", SideKind::Memory),
    at("code_tracker/**", SideKind::FileHistory),
    at("knowledge/**", SideKind::Knowledge),
    at("user_settings.pb", SideKind::Settings),
];

/// Polylogue's own state directory ([`crate::origin::STATE_DIR`] under
/// [`Root::STATE`]), walked because the spool origins' locations lie in
/// it: what Polylogue keeps there beside the spools, and what an earlier
/// Polylogue left there, named one by one so that a spool whose file name
/// no location knows is still counted as unrecognized. Its patterns are
/// relative to the state directory itself.
pub static OWN_STATE: Tool = Tool {
    name: "polylogue",
    profiles: None,
    other_roots: &[],
    user_projects: false,
    compressed: None,
    root: crate::origin::Root::STATE,
    locations: &[],
    ignored: &[
        ("daemon.lock", "the daemon's lock"),
        (
            "browser-capture/*/*.lock",
            "the browser host's capture lock",
        ),
        ("drive/token.json", "the Drive collector's credential"),
        (
            "drive/ai-studio/.pending/**",
            "the Drive collector's unpublished revisions",
        ),
        (
            "drive/ai-studio/.revisions.json",
            "the Drive collector's cursor",
        ),
        ("hooks/.writers/**", "an earlier Polylogue's hook writers"),
        ("index.sqlite", "an earlier Polylogue's index"),
        ("runs.json", "an earlier Polylogue's run log"),
        ("state.json", "an earlier Polylogue's state"),
        ("last-source.json", "an earlier Polylogue's state"),
        ("token.json", "an earlier Polylogue's Drive credential"),
        (
            "drive_token.json",
            "an earlier Polylogue's Drive credential",
        ),
        (
            "browser-capture-receiver-token",
            "an earlier Polylogue's browser receiver credential",
        ),
        ("agent-events/**", "an earlier Polylogue's agent event log"),
        (
            "backup-attestations/**",
            "an earlier Polylogue's backup keys",
        ),
        ("mcp-call-log/**", "an earlier Polylogue's MCP call log"),
        ("devtools/**", "an earlier Polylogue's diagnostics"),
        (
            "raw-session-search/**",
            "an earlier Polylogue's search cache",
        ),
        ("rollback/**", "an earlier Polylogue's rollback copies"),
        (
            "verification/**",
            "an earlier Polylogue's verification runs",
        ),
    ],
};

pub static TOOLS: &[Tool] = &[
    Tool {
        name: "claude-code",
        profiles: None,
        other_roots: &[],
        user_projects: true,
        compressed: None,
        root: crate::claude_code::ROOT,
        locations: &[
            at("*.meta.json", SideKind::AgentMetadata),
            at("tool-results/**", SideKind::ToolOutput),
            instruction("CLAUDE.md"),
            at("memory/**", SideKind::Memory),
            at("todos/**", SideKind::TodoList),
            at("tasks/**", SideKind::Task).session_directory("claude-code", 1),
            at("plans/**", SideKind::Plan),
            at("file-history/**", SideKind::FileHistory).session_directory("claude-code", 1),
            at("jobs/**", SideKind::BackgroundJob),
            at("projects/*/*/workflows/*.json", SideKind::Workflow)
                .session_directory("claude-code", 2),
            at("workflows/scripts/*.js", SideKind::WorkflowScript),
            at("projects/*/sessions-index.json", SideKind::SessionIndex),
            at("projects/*/bridge-pointer.json", SideKind::RemoteRun),
            at(
                "projects/*/*/remote-agents/*.meta.json",
                SideKind::RemoteRun,
            )
            .session_directory("claude-code", 2),
            at("paste-cache/*.txt", SideKind::Paste),
            at("teams/**/*.json", SideKind::Team),
            at("usage-data/**", SideKind::UsageData),
            at("history-summaries/*.md", SideKind::HistorySummary),
            at("shell-snapshots/*.sh", SideKind::ShellSnapshot),
            at("sessions/*.json", SideKind::LiveState),
            at("debug/**", SideKind::DebugLog).session_file("claude-code", 1),
            at("mcp-logs/**", SideKind::McpLog),
        ],
        ignored: &[
            ("**/*-wal", "database sidecar"),
            ("**/*-shm", "database sidecar"),
            ("**/*-journal", "database sidecar"),
            (".credentials.json", "secret or account state"),
            (".claude.json", "secret or account state"),
            ("mcp-needs-auth-cache.json", "secret or account state"),
            ("plugins/**", "program files"),
            ("skills/**", "program files"),
            ("agents/**", "program files"),
            ("hooks/**", "program files"),
            ("statsig/**", "cache"),
            ("telemetry/**", "cache"),
            ("cache/**", "cache"),
            ("ccusage/**", "derived pile"),
            ("stats-cache.json", "derived pile"),
            ("backups/**", "backup"),
            ("chrome/**", "program files"),
            ("ide/**", "program files"),
        ],
    },
    Tool {
        name: "codex",
        profiles: None,
        other_roots: &[crate::codex::database::ROOT],
        user_projects: false,
        compressed: Some("codex-compressed"),
        root: crate::codex::ROOT,
        locations: &[
            at(
                "sessions/**/rollout-*.jsonl.zst",
                SideKind::CompressedRollout,
            ),
            at("archived_sessions/**", SideKind::SessionFile),
            instruction("AGENTS.md"),
            instruction("AGENTS.override.md"),
            at("memories/**/*.md", SideKind::Memory),
            at("attachments/**", SideKind::Attachment),
            at("shell_snapshots/**", SideKind::ShellSnapshot),
            at("ambient-suggestions/**", SideKind::Suggestion),
        ],
        ignored: &[
            ("**/*-wal", "database sidecar"),
            ("**/*-shm", "database sidecar"),
            ("**/*-journal", "database sidecar"),
            ("auth.json", "secret or account state"),
            ("logs_*.sqlite*", "diagnostic log"),
            ("log/**", "diagnostic log"),
            ("sqlite/codex-dev.db*", "developer database"),
            ("worktrees/**", "program files"),
            ("packages/**", "program files"),
            ("plugins/**", "program files"),
            ("vendor_imports/**", "program files"),
            ("skills/**", "program files"),
            ("cache/**", "cache"),
            ("tmp/**", "cache"),
            (".tmp/**", "cache"),
            ("memories/.git/**", "git metadata"),
            ("config.toml", "configuration"),
            ("config.json", "configuration"),
            ("*.tar", "backup archive"),
            ("*.tgz", "backup archive"),
            ("*.tar.gz", "backup archive"),
            ("*.tar.zst", "backup archive"),
            ("*.lock", "tool lock"),
            (".locks/**", "tool lock"),
        ],
    },
    Tool {
        name: "gemini-cli",
        profiles: None,
        other_roots: &[],
        user_projects: false,
        compressed: None,
        root: Root {
            env: None,
            default: ".gemini",
        },
        locations: &[
            instruction("GEMINI.md"),
            at("tmp/*/chats/session-*.json", SideKind::SessionFile),
            at("tmp/*/chats/session-*.jsonl", SideKind::SessionFile),
            at("tmp/*/chats/*/*.json", SideKind::SessionFile),
            at("tmp/*/chats/*/*.jsonl", SideKind::SessionFile),
            Location {
                session: Some(("gemini-cli", SessionIn::PrefixedDirectory(3, "session-"))),
                ..at("tmp/*/tool-outputs/session-*/*", SideKind::ToolOutput)
            },
            at("tmp/*/logs.json", SideKind::PromptHistory),
            at("history/**", SideKind::FileHistory),
            at("history/*/.git/refs/**", SideKind::FileHistory),
            at("history/*/.git/objects/**", SideKind::FileHistory),
            at("history/*/.git/HEAD", SideKind::FileHistory),
            at("history/*/.git/packed-refs", SideKind::FileHistory),
        ],
        ignored: &[
            ("**/*-wal", "database sidecar"),
            ("**/*-shm", "database sidecar"),
            ("**/*-journal", "database sidecar"),
            ("oauth_creds.json", "secret or account state"),
            ("google_accounts.json", "secret or account state"),
            ("settings.json", "configuration"),
            ("skills/**", "program files"),
            ("**/*.partial", "incomplete write"),
        ],
    },
    Tool {
        name: "antigravity",
        profiles: None,
        other_roots: &[],
        user_projects: false,
        compressed: None,
        root: Root {
            env: None,
            default: ".gemini/antigravity",
        },
        locations: ANTIGRAVITY_IDE_LOCATIONS,
        ignored: ANTIGRAVITY_IGNORED,
    },
    // The IDE as it installs since its rename keeps the same layout under
    // its own data folder (`--app_data_dir antigravity-ide`); the earlier
    // app's folder stays with what it wrote.
    Tool {
        name: "antigravity-ide",
        profiles: None,
        other_roots: &[],
        user_projects: false,
        compressed: None,
        root: Root {
            env: None,
            default: ".gemini/antigravity-ide",
        },
        locations: ANTIGRAVITY_IDE_LOCATIONS,
        ignored: ANTIGRAVITY_IGNORED,
    },
    Tool {
        name: "antigravity-cli",
        profiles: None,
        other_roots: &[],
        user_projects: false,
        compressed: None,
        root: Root {
            env: None,
            default: ".gemini/antigravity-cli",
        },
        locations: &[
            at("conversations/*.db", SideKind::SessionFile),
            at("history.jsonl", SideKind::PromptHistory),
            at("brain/*/.system_generated/**", SideKind::SessionFile)
                .session_directory("antigravity", 1),
            at("brain/**", SideKind::AgentArtifact).session_directory("antigravity", 1),
            at("annotations/**", SideKind::Annotation),
            at("implicit/**", SideKind::Memory),
            at("knowledge/**", SideKind::Knowledge),
            at("jetski_state.pbtxt", SideKind::ToolState),
        ],
        ignored: ANTIGRAVITY_IGNORED,
    },
    Tool {
        name: "hermes",
        profiles: Some("profiles"),
        other_roots: &[],
        user_projects: false,
        compressed: None,
        root: HERMES_ROOT,
        locations: &[
            at("state.db", SideKind::Database),
            at("verification_evidence.db", SideKind::Database),
            at("sessions/session_*.json", SideKind::SessionFile),
            at("sessions/saved/*.json", SideKind::SessionFile),
            at("sessions/request_dump_*.json", SideKind::RequestDump),
            at("observability/nemo-relay/atif/*.json", SideKind::Trace),
            at("observability/nemo-relay/atof/*.jsonl", SideKind::Trace),
            at("observability/nemo-relay/usage.json", SideKind::UsageData),
            at("pastes/**", SideKind::Paste),
            at(".hermes_history", SideKind::PromptHistory),
            at("memories/**", SideKind::Memory),
            at("checkpoints/**", SideKind::FileHistory),
            at("cron/**", SideKind::BackgroundJob),
            at("SOUL.md", SideKind::Instructions),
            at("config.yaml", SideKind::Settings),
        ],
        ignored: &[
            ("**/*-wal", "database sidecar"),
            ("**/*-shm", "database sidecar"),
            ("**/*-journal", "database sidecar"),
            (".env", "secret or account state"),
            ("auth*", "secret or account state"),
            ("hermes-agent/**", "program files"),
            ("bin/**", "program files"),
            ("skills/**", "program files"),
            ("cache/**", "cache"),
            ("logs/**", "diagnostics"),
            ("sandboxes/**", "program files"),
            ("processes.json", "live process state"),
        ],
    },
    Tool {
        name: "grok-cli",
        profiles: None,
        other_roots: &[],
        user_projects: false,
        compressed: None,
        root: Root {
            env: None,
            default: ".grok",
        },
        locations: &[
            at("sessions/*/prompt_history.jsonl", SideKind::PromptHistory),
            at("sessions/*/*/terminal/*.log", SideKind::ToolOutput)
                .session_directory("grok-cli", 2),
            at("sessions/*/*/**", SideKind::SessionFile).session_directory("grok-cli", 2),
            at("memory-v2/**", SideKind::Memory),
            at("memtrace/**", SideKind::Memory),
            at("worktrees.db", SideKind::Database),
        ],
        ignored: &[
            ("**/*-wal", "database sidecar"),
            ("**/*-shm", "database sidecar"),
            ("**/*-journal", "database sidecar"),
            ("auth*", "secret or account state"),
            ("bin/**", "program files"),
            ("plugins/**", "program files"),
            ("cache/**", "cache"),
            ("docs/**", "program files"),
            ("*.lock", "tool lock"),
        ],
    },
    // `logs.db` itself is the `llm` origin's location; this entry holds the
    // home's ignored list.
    Tool {
        name: "llm",
        profiles: None,
        other_roots: &[],
        user_projects: false,
        compressed: None,
        root: Root {
            env: None,
            default: ".config/io.datasette.llm",
        },
        locations: &[],
        ignored: &[("logs.db-*", "database sidecar")],
    },
    // The capture files are the `direct-llm-api` origin's location; this
    // entry holds the capture writer's own files.
    Tool {
        name: "sinnix-llm",
        profiles: None,
        other_roots: &[],
        user_projects: false,
        compressed: None,
        root: crate::direct_llm_api::ROOT,
        locations: &[],
        ignored: &[
            ("*-index.jsonl", "the capture writer's index"),
            ("*.hw", "the capture writer's index"),
            ("*.seq", "the capture writer's sequence counter"),
            ("*.lock", "the capture writer's lock"),
        ],
    },
    Tool {
        name: "antigravity-state",
        profiles: None,
        other_roots: &[],
        user_projects: false,
        compressed: None,
        root: Root {
            env: None,
            default: ".config/Antigravity/User",
        },
        locations: &[
            at("globalStorage/state.vscdb", SideKind::ToolState),
            at("workspaceStorage/*/state.vscdb", SideKind::ToolState),
        ],
        ignored: &[],
    },
];

#[cfg(test)]
mod tests;
