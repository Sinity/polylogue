//! Wiring Polylogue into a harness: its hook entries, its MCP server and the
//! skill file.
use crate::{
    config::Client,
    hook::{Harness, Settings},
    installation::{Block, Content, Part, Request, Whole},
};
use serde_json::{Value, json};
use std::{
    io,
    path::{Path, PathBuf},
};

const SKILL: &str = "skill";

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

/// The MCP server's table in Codex's `config.toml`, refused where the file
/// declares one of its own.
struct CodexServer {
    block: Block,
    path: PathBuf,
}

impl CodexServer {
    fn new(path: PathBuf) -> Self {
        let entry = mcp_entry(Harness::Codex);
        let text = format!(
            "{CODEX_OPEN}\n{CODEX_TABLE}\ncommand = {}\nargs = {}\n{CODEX_CLOSE}\n",
            entry["command"], entry["args"]
        );
        let block = Block {
            open: CODEX_OPEN.into(),
            close: CODEX_CLOSE.into(),
            text,
            what: "MCP server",
        };
        Self { block, path }
    }
}

impl Content for CodexServer {
    fn installed(&self, current: Option<&[u8]>) -> io::Result<Vec<u8>> {
        self.without(current.unwrap_or_default())?;
        self.block.installed(current)
    }

    fn without(&self, current: &[u8]) -> io::Result<Option<Vec<u8>>> {
        let outside = self.block.without(current)?;
        if String::from_utf8_lossy(outside.as_deref().unwrap_or_default())
            .lines()
            .any(|line| line.trim() == CODEX_TABLE)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "{} already declares {CODEX_TABLE} outside Polylogue's block",
                    self.path.display()
                ),
            ));
        }
        Ok(outside)
    }
}

fn parts<'a>(
    roots: &polylogue_engine::Roots,
    harness: Harness,
    settings: Option<&str>,
    version: &'a dyn Fn() -> Option<crate::hook::HarnessVersion>,
) -> io::Result<Vec<Part<'a>>> {
    let hooks = |server: Option<Value>| -> io::Result<Part<'a>> {
        Ok(Part {
            path: match settings {
                Some(path) => PathBuf::from(path),
                None => crate::hook::settings_path(harness, roots)
                    .map_err(|message| io::Error::new(io::ErrorKind::InvalidInput, message))?,
            },
            role: if server.is_some() {
                "hooks and MCP server"
            } else {
                "hooks"
            },
            content: Box::new(Settings {
                harness,
                hooks: Some(version),
                server,
            }),
        })
    };
    let skill_in = |root: PathBuf| Part {
        path: root.join("skills/polylogue/SKILL.md"),
        role: SKILL,
        content: Box::new(Whole {
            bytes: skill().into_bytes(),
            ours: Box::new(|current| current.starts_with(SKILL_HEADER.as_bytes())),
        }),
    };
    Ok(match harness {
        Harness::ClaudeCode => {
            let root = roots.root(polylogue_sources::claude_code::ROOT);
            // Claude Code keeps its user MCP servers in `.claude.json`: in
            // CLAUDE_CONFIG_DIR when set, otherwise in the home directory.
            let servers = if roots.tool_dirs.contains_key("CLAUDE_CONFIG_DIR") {
                root.join(".claude.json")
            } else {
                roots.home.join(".claude.json")
            };
            let server = Part {
                path: servers,
                role: "MCP server",
                content: Box::new(Settings {
                    harness,
                    hooks: None,
                    server: Some(mcp_entry(harness)),
                }),
            };
            vec![hooks(None)?, server, skill_in(root)]
        }
        Harness::Codex => {
            let root = roots.root(polylogue_sources::codex::ROOT);
            let path = root.join("config.toml");
            let server = Part {
                path: path.clone(),
                role: "MCP server",
                content: Box::new(CodexServer::new(path)),
            };
            vec![hooks(None)?, server, skill_in(root)]
        }
        Harness::GeminiCli => vec![
            hooks(Some(mcp_entry(harness)))?,
            skill_in(roots.home.join(".gemini")),
        ],
        Harness::Hermes => {
            let root = roots.root(polylogue_sources::locations::HERMES_ROOT);
            // Printed to merge, never written: `install` refuses it.
            let config = Part {
                path: crate::hook::hermes_config_path(roots),
                role: "hooks and MCP server to merge",
                content: Box::new(Whole {
                    bytes: crate::hook::hermes_config(&mcp_entry(harness), version().as_ref())
                        .into_bytes(),
                    ours: Box::new(|_| false),
                }),
            };
            vec![config, skill_in(root)]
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

pub(super) fn install(
    client: &Client,
    arguments: &super::arguments::Install,
    harness: Harness,
    json: bool,
    output: &mut dyn io::Write,
) -> io::Result<()> {
    if harness == Harness::Hermes && (arguments.remove || !arguments.dry_run) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            crate::hook::settings_path(harness, &client.roots)
                .expect_err("Hermes has no settings file Polylogue edits"),
        ));
    }
    // The harness runs at most once, and only for settings that are valid.
    let probed = std::cell::OnceCell::new();
    if let Some(text) = &arguments.harness_version {
        let version = crate::hook::HarnessVersion::parse(text)
            .filter(|_| text.split_whitespace().count() == 1)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "expected a dotted harness version",
                )
            })?;
        probed.set(Some(version)).expect("not probed yet");
    }
    let version = || {
        probed
            .get_or_init(|| crate::hook::probe_version(harness, &client.programs))
            .clone()
    };
    let parts = parts(
        &client.roots,
        harness,
        arguments.settings.as_deref(),
        &version,
    )?;
    let request = Request {
        remove: arguments.remove,
        dry_run: arguments.dry_run,
        json,
        parts_alone: false,
        preview: format!("polylogue install {} --dry-run", arguments.target),
    };
    if arguments.remove || !arguments.dry_run {
        for part in parts.iter().filter(|part| part.role == SKILL) {
            refuse_managed_directory(&part.path)?;
        }
    }
    let changed = crate::installation::run(&parts, &request, output)?;
    if arguments.remove && !arguments.dry_run {
        // The skill's directory, unless it holds sibling files or a
        // restored original skill.
        for directory in changed
            .iter()
            .filter(|part| part.role == SKILL)
            .filter_map(|part| part.path.parent())
        {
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
    Ok(())
}
