//! Isolated homes and child processes for tests and `cargo xtask run`.
//! Launching a process requires no archive or engine.
mod sandbox;

#[cfg(target_os = "linux")]
pub use devkit::daemon::ProcessExit;
pub use devkit::daemon::{Daemon, die_with_parent};
pub use sandbox::{HARNESS_PROGRAMS, Sandbox};

/// Workspace scratch visible outside the fixture mount. Use it for
/// filesystem recovery tests and build trees used by a compiler server.
pub fn disk_scratch() -> std::path::PathBuf {
    std::env::var_os("TEST_DURABLE_TMPDIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
}
