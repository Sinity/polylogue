//! Where work happened, from what sources record: the directories a tool
//! call names, and the identity of a repository. A source's record of what
//! a directory was is a [`DirectoryStatement`]; the store composes the
//! statements over time and never reads a disk for them.

use crate::command::{
    Invocation, Line, PipelineCommand, effective_commands, effective_stages, parse,
};
use crate::{Timestamp, ToolAction};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Version of the rules that find call directories and assign them to responses.
pub const VERSION: i64 = 2;

/// One record of what a directory was: at an instant, over a period, or at
/// a time the source does not give.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DirectoryStatement {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<Timestamp>,
    /// The last time the same was seen again; `at` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub until: Option<Timestamp>,
    pub was: DirectoryWas,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DirectoryWas {
    /// The directory holds a checkout's `.git`.
    Checkout {
        #[serde(flatten)]
        repository: RepositoryIdentity,
        /// The repository's main checkout, when this is a linked worktree.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        main: Option<String>,
    },
    /// The directory is in a checkout whose own directory is not recorded.
    /// A source that names a branch but no repository says this with an
    /// empty identity.
    Inside {
        #[serde(flatten)]
        repository: RepositoryIdentity,
        /// The repository's main checkout, when the source names it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        main: Option<String>,
    },
    /// Neither the directory nor any above it holds a `.git`.
    Outside,
}

impl DirectoryStatement {
    /// A source's record that it ran in a checkout of `repository`.
    pub fn inside(path: &str, at: Option<Timestamp>, repository: RepositoryIdentity) -> Self {
        Self {
            path: path.to_owned(),
            at,
            until: None,
            was: DirectoryWas::Inside {
                repository,
                main: None,
            },
        }
    }
}

/// What names a repository: its remote, or its root commits without one.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepositoryIdentity {
    /// The remote's URL as recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub root_commits: Vec<String>,
}

impl RepositoryIdentity {
    pub fn of_remote(remote: &str) -> Self {
        Self {
            remote: Some(remote.to_owned()),
            root_commits: Vec::new(),
        }
    }

    /// The first root commit in sorted order: a stable member of the set.
    pub fn root(&self) -> Option<&str> {
        self.root_commits.iter().map(String::as_str).min()
    }

    /// The normalised remote, or `root:HASH`. An empty repository, with
    /// neither, has no identity.
    pub fn key(&self) -> Option<String> {
        self.remote
            .as_deref()
            .and_then(normalize_remote)
            .or_else(|| self.root().map(|root| format!("root:{root}")))
    }
}

/// A remote without its transport, user, port and `.git`, in lower case, so
/// `git@host:owner/name.git` and `https://host/owner/name` are one.
pub fn normalize_remote(remote: &str) -> Option<String> {
    let remote = remote.trim();
    let rest = match remote.split_once("://") {
        Some((_, rest)) => {
            let (host, path) = rest.split_once('/').unwrap_or((rest, ""));
            let host = host.rsplit_once('@').map_or(host, |(_, host)| host);
            let host = host.split_once(':').map_or(host, |(host, _)| host);
            format!("{host}/{path}")
        }
        // `user@host:path`; a colon after a slash belongs to a local path.
        None => match remote.split_once(':') {
            Some((host, path)) if !host.contains('/') => {
                let host = host.rsplit_once('@').map_or(host, |(_, host)| host);
                format!("{host}/{}", path.trim_start_matches('/'))
            }
            _ => remote.to_owned(),
        },
    };
    let rest = rest.trim_end_matches('/');
    let rest = rest.strip_suffix(".git").unwrap_or(rest);
    let rest = rest.trim_end_matches('/').to_lowercase();
    (!rest.is_empty()).then_some(rest)
}

/// The working directory a shell call's own arguments give.
pub fn stated_directory(action: ToolAction, input: &crate::Json) -> Option<&str> {
    if action != ToolAction::Shell {
        return None;
    }
    ["workdir", "cwd", "working_directory"]
        .iter()
        .find_map(|key| input.get(key)?.as_str())
        .filter(|directory| directory.starts_with('/'))
}

/// The directories one tool call names.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CallDirectories {
    /// Where the call ran or what it changed: its own working directory, a
    /// `cd` or `git -C`, the directory of a file it wrote.
    pub worked: BTreeSet<String>,
    /// Directories whose files a file tool only read or searched.
    pub mentioned: BTreeSet<String>,
    /// Directories of absolute paths among a command's arguments: what the
    /// command did there is not known.
    pub arguments: BTreeSet<String>,
}

impl CallDirectories {
    pub fn all(self) -> BTreeSet<String> {
        let mut all = self.worked;
        all.extend(self.mentioned);
        all.extend(self.arguments);
        all
    }
}

/// The directories a call names. `directory` is the working directory the
/// call itself gives, never the session's: a call that gives none and
/// names none says nothing about where it worked. Relative paths count only
/// from a `directory` or an earlier `cd`.
pub fn call_directories(
    action: ToolAction,
    directory: Option<&str>,
    path: Option<&str>,
    command: Option<&str>,
) -> CallDirectories {
    directories(
        action,
        directory,
        path,
        &command.map(stages).unwrap_or_default(),
    )
}

/// Directory attribution when a call's command is shared with other readers.
pub fn invocation_directories(
    action: ToolAction,
    directory: Option<&str>,
    path: Option<&str>,
    command: Option<&Invocation>,
) -> CallDirectories {
    let script;
    let stages = match command {
        Some(call) if call.script() => {
            script = script_stages(call.source());
            &script[..]
        }
        Some(call) => call.effective(),
        None => &[],
    };
    directories(action, directory, path, stages)
}

fn directories(
    action: ToolAction,
    directory: Option<&str>,
    path: Option<&str>,
    stages: &[PipelineCommand],
) -> CallDirectories {
    let mut found = CallDirectories::default();
    let base = directory.and_then(|directory| resolve(None, directory));
    if let Some(path) = path.and_then(|path| resolve(base.as_deref(), path)) {
        let place = match action {
            ToolAction::Search => file_or_directory(&path),
            _ => parent(&path),
        };
        match action {
            ToolAction::FileEdit | ToolAction::FileWrite => add(&mut found.worked, place),
            _ => add(&mut found.mentioned, place),
        }
    }
    let mut at = base.clone();
    let mut moved = false;
    for stage in stages {
        match stage.program.as_str() {
            "cd" | "pushd" => {
                let target = stage.args.iter().find(|arg| !arg.starts_with('-'));
                // A target that cannot be resolved leaves the place unknown.
                at = target.and_then(|target| resolve(at.as_deref(), target));
                moved |= at.is_some();
                add(&mut found.worked, at.as_deref());
            }
            "git" => {
                let mut args = stage.args.iter();
                let mut within = at.clone();
                while let Some(arg) = args.next() {
                    if arg == "-C" {
                        within = args.next().and_then(|dir| resolve(within.as_deref(), dir));
                        moved |= within.is_some();
                        add(&mut found.worked, within.as_deref());
                    } else {
                        mention(&mut found, arg);
                    }
                }
            }
            program => {
                let mut args = stage.args.as_slice();
                if TEXT_PROGRAMS.contains(&program) {
                    continue;
                }
                if PATTERN_PROGRAMS.contains(&program)
                    && let Some(first) = args.iter().position(|arg| !arg.starts_with('-'))
                {
                    // The first operand is a pattern or a script.
                    args = &args[first + 1..];
                }
                for arg in args {
                    mention(&mut found, arg);
                }
            }
        }
    }
    // `cd` elsewhere overrides the directory the call started in.
    if !moved {
        add(&mut found.worked, base.as_deref());
    }
    found.mentioned = &found.mentioned - &found.worked;
    found.arguments = &(&found.arguments - &found.worked) - &found.mentioned;
    found
}

/// The directories a command names for Git: where it starts, every `cd` and
/// every `git -C`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GitDirectories {
    /// Absolute paths in the order the command names them, each once.
    pub named: Vec<String>,
    /// Git runs in a directory the command's text does not give: a variable,
    /// a substitution, `--git-dir`.
    pub unresolved: bool,
}

/// The directories `command`, started in `cwd`, names for Git. This reads
/// names only: whether anything happened in one is for its own log to say.
pub fn git_directories(cwd: Option<&str>, command: &str) -> GitDirectories {
    let mut found = GitDirectories::default();
    let mut at = cwd.and_then(|cwd| resolve(None, cwd));
    let mut name = |directory: &Option<String>| {
        if let Some(directory) = directory
            && !found.named.contains(directory)
        {
            found.named.push(directory.clone());
        }
    };
    name(&at);
    let mut unresolved = false;
    for stage in lines_of(command) {
        match stage.program.as_str() {
            "cd" | "pushd" => {
                let target = stage.args.iter().find(|arg| !arg.starts_with('-'));
                at = target.and_then(|target| resolve(at.as_deref(), target));
                name(&at);
            }
            "popd" => at = None,
            "git" => {
                let mut within = at.clone();
                let mut args = stage.args.iter();
                while let Some(arg) = args.next().filter(|arg| arg.starts_with('-')) {
                    match arg.as_str() {
                        "-C" => {
                            within = args.next().and_then(|dir| resolve(within.as_deref(), dir));
                        }
                        "-c" | "--namespace" => _ = args.next(),
                        _ if arg.starts_with("--git-dir") || arg.starts_with("--work-tree") => {
                            within = None;
                            break;
                        }
                        _ => {}
                    }
                }
                unresolved |= within.is_none();
                name(&within);
            }
            _ => {}
        }
    }
    found.unresolved = unresolved;
    found
}

/// The stages of a command, those of a script's lines included. Heredoc
/// bodies are data and are left out.
fn lines_of(command: &str) -> Vec<PipelineCommand> {
    if let line @ Line::Stages(_) = parse(command) {
        return effective_stages(line);
    }
    let command = without_heredocs(command);
    if let line @ Line::Stages(_) = parse(&command) {
        return effective_stages(line);
    }
    command
        .split(['\n', ';'])
        .map(|line| {
            let mut line = line.trim();
            while let Some(rest) = ["do ", "then ", "else ", "{", "("]
                .iter()
                .find_map(|word| line.strip_prefix(word))
            {
                line = rest.trim_start();
            }
            line.trim_end_matches([')', '}', ' '])
        })
        .flat_map(effective_commands)
        .collect()
}

/// A command without its heredocs: neither the bodies nor the redirections.
/// One whose end is missing is left as it is.
fn without_heredocs(command: &str) -> String {
    let mut out = String::new();
    let mut lines = command.lines();
    while let Some(line) = lines.next() {
        let Some((before, rest)) = line.split_once("<<").filter(|(_, r)| !r.starts_with('<'))
        else {
            out.push_str(line);
            out.push('\n');
            continue;
        };
        let word = rest.trim_start_matches('-').trim_start();
        let end = word
            .find(|c: char| c.is_whitespace() || ";|&)<>".contains(c))
            .unwrap_or(word.len());
        let delimiter = word[..end].trim_matches(['\'', '"', '\\']);
        let mut body = lines.clone();
        if !delimiter.is_empty() && body.any(|line| line.trim_start_matches('\t') == delimiter) {
            lines = body;
            out.push_str(before);
            out.push_str(&word[end..]);
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }
    out
}

/// Programs whose arguments that start with `/` are not file paths.
const TEXT_PROGRAMS: &[&str] = &["echo", "printf", "gh", "curl"];
/// Programs whose first operand is a pattern or a script.
const PATTERN_PROGRAMS: &[&str] = &[
    "grep", "egrep", "fgrep", "rg", "ag", "sed", "awk", "gawk", "perl", "jq",
];

/// The command's stages. A loop or a heredoc has no stages as a whole, so
/// its lines before the first heredoc body are read one by one.
fn stages(command: &str) -> Vec<PipelineCommand> {
    match parse(command) {
        line @ Line::Stages(_) => effective_stages(line),
        Line::Script => script_stages(command),
    }
}

fn script_stages(command: &str) -> Vec<PipelineCommand> {
    command
        .split("<<")
        .next()
        .unwrap_or("")
        .split(['\n', ';'])
        .map(|line| {
            let line = line.trim_start();
            ["do ", "then ", "else ", "{ ", "( "]
                .iter()
                .find_map(|word| line.strip_prefix(word))
                .unwrap_or(line)
        })
        .flat_map(effective_commands)
        .collect()
}

fn mention(found: &mut CallDirectories, arg: &str) {
    let word = match arg.split_once('=') {
        Some((option, value)) if option.starts_with('-') => value,
        _ => arg,
    };
    if !word.starts_with('/') || word.starts_with("//") {
        return;
    }
    // A pattern names the directory above its first wildcard.
    let named = match word.find(['*', '?', '[', '{', '$', '`']) {
        Some(at) => &word[..word[..at].rfind('/').unwrap_or(0)],
        None => word,
    };
    // One component (`/x`) is as often a pattern or a URL path as a file.
    if named.trim_matches('/').contains('/')
        && !named.contains(['\n', '|', '<', '>', '(', ')', '"', '\'', ',', '\\'])
        && let Some(path) = resolve(None, named)
    {
        add(&mut found.arguments, file_or_directory(&path));
    }
}

fn add<S: AsRef<str>>(to: &mut BTreeSet<String>, directory: Option<S>) {
    if let Some(directory) = directory
        && states_place(directory.as_ref())
    {
        to.insert(directory.as_ref().to_owned());
    }
}

/// An absolute path with `.` and `..` taken out, from `base` when relative.
fn resolve(base: Option<&str>, path: &str) -> Option<String> {
    if path.is_empty() || path.contains(['$', '`', '\n', '\0']) || path.starts_with('~') {
        return None;
    }
    let joined = match path.starts_with('/') {
        true => path.to_owned(),
        false => format!("{}/{path}", base?),
    };
    let mut parts: Vec<&str> = Vec::new();
    for part in joined.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            part => parts.push(part),
        }
    }
    Some(format!("/{}", parts.join("/")))
}

fn parent(path: &str) -> Option<&str> {
    match path.rfind('/') {
        Some(0) => Some("/"),
        Some(at) => Some(&path[..at]),
        None => None,
    }
}

/// The directory a path names when the source does not say whether it is a
/// file: a last part with an extension is taken for a file.
fn file_or_directory(path: &str) -> Option<&str> {
    let name = path.rsplit('/').next().unwrap_or("");
    if name.trim_start_matches('.').contains('.') {
        parent(path)
    } else {
        Some(path)
    }
}

/// Whether work in `directory` says what was worked on. Temporary
/// directories, the system's own and a harness's session files do not.
pub fn states_place(directory: &str) -> bool {
    const NOT_PLACES: &[&str] = &[
        "/tmp",
        "/var/tmp",
        "/private/tmp",
        "/var/folders",
        "/private/var/folders",
        "/dev",
        "/proc",
        "/sys",
        "/run",
        "/usr",
        "/bin",
        "/sbin",
        "/lib",
        "/lib64",
        "/nix",
    ];
    let under = |root: &&str| {
        directory
            .strip_prefix(*root)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
    };
    if directory == "/" || !directory.starts_with('/') || NOT_PLACES.iter().any(under) {
        return false;
    }
    let mut parts = directory.split('/').peekable();
    while let Some(part) = parts.next() {
        // Claude Code's scratch root is `claude-UID` under the temporary
        // directory, wherever the host puts that.
        if part
            .strip_prefix("claude-")
            .is_some_and(|uid| !uid.is_empty() && uid.bytes().all(|b| b.is_ascii_digit()))
        {
            return false;
        }
        let kept = match part {
            ".claude" | "claude" => "projects",
            ".codex" | "codex" => "sessions",
            _ => continue,
        };
        if parts.peek() == Some(&kept) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests;
