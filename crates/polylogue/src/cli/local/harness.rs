//! Wiring Polylogue into a harness: its hook entries, its MCP server and the
//! skill file. Every write goes through the installation file owner, which
//! keeps the original bytes beside the file; `--dry-run` computes the same
//! bytes and writes nothing.
use crate::{config::Startup, hook::Harness, installation::File};
use serde_json::{Value, json};
use std::{
    io,
    path::{Path, PathBuf},
};

/// What a file holds of Polylogue's.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Hooks,
    Mcp,
    /// Gemini CLI keeps both in its `settings.json`.
    HooksAndMcp,
    Skill,
    /// Hermes's `config.yaml`: printed to merge, never edited.
    Config,
}
impl Role {
    fn name(self) -> &'static str {
        match self {
            Self::Hooks => "hooks",
            Self::Mcp => "MCP server",
            Self::HooksAndMcp => "hooks and MCP server",
            Self::Skill => "skill",
            Self::Config => "hooks and MCP server to merge",
        }
    }
}

struct Target {
    path: PathBuf,
    role: Role,
}

/// The MCP server entry: the stdio command the harness starts.
fn mcp_entry(harness: Harness) -> Value {
    match harness {
        Harness::ClaudeCode => json!({"type": "stdio", "command": "polylogue", "args": ["mcp"]}),
        _ => json!({"command": "polylogue", "args": ["mcp"]}),
    }
}

const SKILL_HEADER: &str = "---\nname: polylogue\n";

/// The skill file: a short always-loaded description, then `help --all`.
fn skill() -> String {
    format!(
        "{SKILL_HEADER}description: Search, read, measure and annotate the archive of past AI sessions with Polylogue; use it for what earlier sessions decided, ran, changed, failed or cost.\n---\n\n{}",
        crate::explain::text()
    )
}

const CODEX_OPEN: &str = "# polylogue";
const CODEX_CLOSE: &str = "# /polylogue";
const CODEX_TABLE: &str = "[mcp_servers.polylogue]";

fn codex_block() -> String {
    let entry = mcp_entry(Harness::Codex);
    format!(
        "{CODEX_OPEN}\n{CODEX_TABLE}\ncommand = {}\nargs = {}\n{CODEX_CLOSE}\n",
        entry["command"], entry["args"]
    )
}

fn targets(startup: &Startup, harness: Harness, settings: Option<&str>) -> io::Result<Vec<Target>> {
    let engine = &startup.engine;
    let invalid = |message: String| io::Error::new(io::ErrorKind::InvalidInput, message);
    let hooks = || -> io::Result<PathBuf> {
        match settings {
            Some(path) => Ok(PathBuf::from(path)),
            None => crate::hook::settings_path(harness, engine).map_err(invalid),
        }
    };
    let skill_in = |root: PathBuf| Target {
        path: root.join("skills/polylogue/SKILL.md"),
        role: Role::Skill,
    };
    Ok(match harness {
        Harness::ClaudeCode => {
            let root = engine.root(polylogue_sources::claude_code::ROOT);
            // Claude Code keeps its user MCP servers in `.claude.json`: in
            // CLAUDE_CONFIG_DIR when set, otherwise in the home directory.
            let servers = if engine.tool_dirs.contains_key("CLAUDE_CONFIG_DIR") {
                root.join(".claude.json")
            } else {
                engine.home.join(".claude.json")
            };
            vec![
                Target {
                    path: hooks()?,
                    role: Role::Hooks,
                },
                Target {
                    path: servers,
                    role: Role::Mcp,
                },
                skill_in(root),
            ]
        }
        Harness::Codex => {
            let root = engine.root(polylogue_sources::codex::ROOT);
            vec![
                Target {
                    path: hooks()?,
                    role: Role::Hooks,
                },
                Target {
                    path: root.join("config.toml"),
                    role: Role::Mcp,
                },
                skill_in(root),
            ]
        }
        Harness::GeminiCli => vec![
            Target {
                path: hooks()?,
                role: Role::HooksAndMcp,
            },
            skill_in(engine.home.join(".gemini")),
        ],
        Harness::Hermes => {
            let root = engine.root(polylogue_sources::locations::HERMES_ROOT);
            vec![
                Target {
                    path: crate::hook::hermes_config_path(engine),
                    role: Role::Config,
                },
                skill_in(root),
            ]
        }
    })
}

/// A skill directory that is a symlink belongs to whatever manages it.
fn refuse_managed_directory(path: &Path) -> io::Result<()> {
    for directory in path.ancestors().skip(1).take(2) {
        if directory.is_symlink() {
            return Err(io::Error::other(format!(
                "{} is a symlink to a managed directory; print the skill with `polylogue install HARNESS --dry-run` and add it to its source",
                directory.display()
            )));
        }
    }
    Ok(())
}

fn text(bytes: Option<&[u8]>) -> io::Result<Option<&str>> {
    bytes
        .map(std::str::from_utf8)
        .transpose()
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
}

/// The bytes `target` holds after the change, from its `current` bytes. A
/// removal from a file Polylogue never touched returns them unchanged.
fn changed(
    target: &Target,
    harness: Harness,
    current: Option<&[u8]>,
    version: &dyn Fn() -> Option<crate::hook::HarnessVersion>,
    install: bool,
) -> io::Result<Option<Vec<u8>>> {
    let mcp = |text: &str| crate::hook::mcp::edit(text, &mcp_entry(harness), install);
    Ok(match target.role {
        Role::Hooks | Role::HooksAndMcp if install => {
            let hooks = crate::hook::installed(text(current)?, harness, version)?;
            Some(
                if target.role == Role::HooksAndMcp {
                    mcp(&hooks)?
                } else {
                    hooks
                }
                .into_bytes(),
            )
        }
        // Removal of hooks alone is the hook installer's own (it restores
        // the original bytes when the file is still what it wrote); the
        // settings are still checked here, so malformed ones are refused
        // before any file is written.
        Role::Hooks => {
            if let Some(text) = text(current)? {
                crate::hook::removed(text, harness)?;
            }
            current.map(<[u8]>::to_vec)
        }
        Role::HooksAndMcp => text(current)?
            .map(|text| crate::hook::removed(&mcp(text)?, harness))
            .transpose()?
            .map(String::into_bytes),
        Role::Mcp if harness == Harness::Codex && current.is_none() && !install => None,
        Role::Mcp if harness == Harness::Codex => {
            let current = current.unwrap_or_default();
            let outside = crate::installation::edit_marked_block(
                current,
                CODEX_OPEN,
                CODEX_CLOSE,
                "",
                true,
                "MCP server",
            )?;
            if String::from_utf8_lossy(&outside)
                .lines()
                .any(|line| line.trim() == CODEX_TABLE)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "{} already declares {CODEX_TABLE} outside Polylogue's block",
                        target.path.display()
                    ),
                ));
            }
            Some(if install {
                crate::installation::edit_marked_block(
                    current,
                    CODEX_OPEN,
                    CODEX_CLOSE,
                    &codex_block(),
                    false,
                    "MCP server",
                )?
            } else {
                outside
            })
        }
        Role::Mcp => match text(current)? {
            Some(text) => Some(mcp(text)?.into_bytes()),
            None if install => Some(mcp("{}\n")?.into_bytes()),
            None => None,
        },
        Role::Skill if install => Some(skill().into_bytes()),
        Role::Skill => current
            .filter(|current| !current.starts_with(SKILL_HEADER.as_bytes()))
            .map(<[u8]>::to_vec),
        Role::Config => Some(crate::hook::hermes_config(&mcp_entry(harness)).into_bytes()),
    })
}

/// What a file holds when it is a symlink a deployment manages, or missing:
/// the preview then shows Polylogue's part alone, for the file's source.
fn previewed_current(path: &Path) -> io::Result<Option<Vec<u8>>> {
    if path.is_symlink() {
        return Ok(None);
    }
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

pub(super) fn install(
    startup: &Startup,
    arguments: &super::arguments::Install,
    harness: Harness,
    json: bool,
    output: &mut dyn io::Write,
) -> io::Result<()> {
    let install = !arguments.remove;
    let targets = targets(startup, harness, arguments.settings.as_deref())?;
    // The harness runs at most once, and only for settings that are valid.
    let probed = std::cell::OnceCell::new();
    let version = || {
        probed
            .get_or_init(|| crate::hook::probe_version(harness, &startup.config.programs))
            .clone()
    };
    if arguments.dry_run && install {
        let mut files = Vec::new();
        for target in &targets {
            let current = previewed_current(&target.path)?;
            let bytes = changed(target, harness, current.as_deref(), &version, true)?
                .expect("an install writes every target");
            files.push((target, String::from_utf8(bytes).map_err(io::Error::other)?));
        }
        if json {
            let files: Vec<Value> = files
                .iter()
                .map(|(target, content)| {
                    json!({"path": target.path, "role": target.role.name(), "content": content})
                })
                .collect();
            return writeln!(output, "{}", json!({"dry_run": true, "files": files}));
        }
        for (target, content) in files {
            writeln!(
                output,
                "# {} ({})",
                target.path.display(),
                target.role.name()
            )?;
            output.write_all(content.as_bytes())?;
            if !content.ends_with('\n') {
                writeln!(output)?;
            }
        }
        return Ok(());
    }
    if harness == Harness::Hermes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            crate::hook::settings_path(harness, &startup.engine)
                .expect_err("Hermes has no settings file Polylogue edits"),
        ));
    }
    // Read and compute every change before the first write, so a refused
    // file leaves the others untouched.
    let mut planned = Vec::new();
    for target in &targets {
        if target.role == Role::Skill {
            refuse_managed_directory(&target.path)?;
        }
        let file = File::read(&target.path).map_err(|error| {
            if target.path.is_symlink() {
                io::Error::new(
                    error.kind(),
                    format!(
                        "{error}; print Polylogue's part with `polylogue install {} --dry-run`",
                        arguments.target
                    ),
                )
            } else {
                error
            }
        })?;
        let bytes = changed(target, harness, file.current(), &version, install)?;
        planned.push((target, file, bytes));
    }
    let mut touched = Vec::new();
    for (target, file, bytes) in planned {
        let affected = if target.role == Role::Hooks && !install {
            file.backup().is_some()
                || bytes.as_deref() != file.current()
                || text(file.current())?.is_some_and(|text| {
                    crate::hook::removed(text, harness).is_ok_and(|removed| removed != text)
                })
        } else {
            bytes.as_deref() != file.current() || (!install && file.backup().is_some())
        };
        if !affected {
            continue;
        }
        touched.push(target);
        if arguments.dry_run {
            continue;
        }
        if target.role == Role::Hooks {
            crate::hook::install(&target.path, harness, version, install)?;
            continue;
        }
        match bytes {
            Some(bytes) if install => {
                file.write(&bytes)?;
            }
            // A removal gives back the original bytes once nothing else changed.
            Some(bytes) if file.backup() != Some(bytes.as_slice()) => {
                let emptied = bytes.is_empty()
                    || serde_json::from_slice::<Value>(&bytes).is_ok_and(|value| {
                        value.as_object().is_some_and(|object| object.is_empty())
                    });
                if emptied && file.backup().is_none() {
                    file.restore()?;
                } else if file.backup().is_none() {
                    file.replace(&bytes)?;
                } else {
                    file.write(&bytes)?;
                }
            }
            _ => {
                file.restore()?;
                if target.role == Role::Skill
                    && let Some(directory) = target.path.parent()
                {
                    // Never remove sibling files or a restored original skill.
                    if let Err(error) = std::fs::remove_dir(directory)
                        && !matches!(
                            error.kind(),
                            io::ErrorKind::NotFound | io::ErrorKind::DirectoryNotEmpty
                        )
                    {
                        return Err(error);
                    }
                }
            }
        }
    }
    let paths: Vec<&Path> = touched.iter().map(|target| target.path.as_path()).collect();
    if json {
        let mut report = json!({"removed": arguments.remove, "files": paths});
        if arguments.dry_run {
            report["dry_run"] = true.into();
        }
        return writeln!(output, "{report}");
    }
    for target in &touched {
        writeln!(
            output,
            "{} Polylogue's {} {} {}",
            match (install, arguments.dry_run) {
                (false, true) => "would remove",
                (false, false) => "removed",
                (true, _) => "installed",
            },
            target.role.name(),
            if install { "in" } else { "from" },
            target.path.display()
        )?;
    }
    if touched.is_empty() {
        writeln!(
            output,
            "{}",
            if install {
                "already installed"
            } else {
                "nothing to remove"
            }
        )?;
    }
    Ok(())
}
