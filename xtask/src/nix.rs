//! The flake checks that cover the Nix modules and settings, selected from the
//! same diff as the Rust tests.

use devkit::Run;
use std::process::Command;

/// The cheap flake checks: formatting, settings rendering and module evaluation.
const CHECKS: [&str; 3] = ["nix-fmt", "settings", "modules"];

/// Whether a changed file can alter what those checks evaluate.
pub(crate) fn is_nix_input(file: &str) -> bool {
    file.starts_with("nix/") || matches!(file, "flake.nix" | "flake.lock")
}

pub(crate) fn check(run: &mut Run) -> devkit::Result {
    let mut build = Command::new("nix");
    build.current_dir(&run.root).args(["build", "--no-link"]);
    build.args(
        CHECKS
            .iter()
            .map(|name| format!(".#checks.x86_64-linux.{name}")),
    );
    run.command("nix checks", &mut build)
}
