//! The flake's quick checks and the Rust build's Nix-only change filter.

use devkit::Run;
use std::process::Command;

/// Files whose changes require only the Nix checks of `xtask check`.
pub(crate) fn is_nix_source(file: &str) -> bool {
    file.starts_with("nix/") || matches!(file, "flake.nix" | "flake.lock")
}

pub(crate) fn check(run: &mut Run) -> devkit::Result {
    let mut build = Command::new("nix");
    build
        .current_dir(&run.root)
        .args(["build", "--no-link", ".#checks.x86_64-linux.quick"]);
    run.command("nix checks", &mut build)
}
