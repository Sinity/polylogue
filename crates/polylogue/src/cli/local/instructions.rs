//! The MCP card in each supported harness's global instructions file.
use crate::{
    config::Client,
    hook::{Harness, Settings},
    installation::{Block, Part, Request},
};
use std::{io, path::PathBuf};

const OPEN: &str = "<!-- polylogue -->";
const CLOSE: &str = "<!-- /polylogue -->";

fn block() -> String {
    let card = crate::explain::card();
    format!(
        "{OPEN}\n{card}{}{CLOSE}\n",
        if card.ends_with('\n') { "" } else { "\n" }
    )
}

pub(super) fn install(
    client: &Client,
    arguments: &super::arguments::Install,
    json: bool,
    output: &mut dyn io::Write,
) -> io::Result<()> {
    let harness = Harness::parse(&arguments.target).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "--instructions supports claude-code, codex and gemini-cli",
        )
    })?;
    let filename = match harness {
        Harness::ClaudeCode => "CLAUDE.md",
        Harness::Codex => "AGENTS.md",
        Harness::GeminiCli => "GEMINI.md",
        Harness::Hermes => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Hermes reads its hooks from config.yaml; --instructions has no supported global instructions file for Hermes",
            ));
        }
    };
    // The hook owner already resolves the harness's configured home. A settings
    // override changes only the settings file, never its global instructions.
    let default_settings = crate::hook::settings_path(harness, &client.roots)
        .map_err(|message| io::Error::new(io::ErrorKind::InvalidInput, message))?;
    let path = default_settings.with_file_name(filename);
    let settings = arguments
        .settings
        .as_ref()
        .map_or(default_settings, PathBuf::from);
    let version = || crate::hook::probe_version(harness, &client.programs);
    let parts = [
        Part {
            path,
            role: "instructions",
            content: Box::new(Block {
                open: OPEN.into(),
                close: CLOSE.into(),
                text: block(),
                what: "instructions",
            }),
        },
        Part {
            path: settings,
            role: "hooks",
            content: Box::new(Settings {
                harness,
                hooks: Some(&version),
                server: None,
            }),
        },
    ];
    let request = Request {
        remove: arguments.remove,
        dry_run: arguments.dry_run,
        json,
        parts_alone: true,
        preview: format!(
            "polylogue install {} --instructions --dry-run",
            arguments.target
        ),
    };
    crate::installation::run(&parts, &request, output).map(|_| ())
}
