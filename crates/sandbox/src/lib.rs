//! Isolated homes and child processes for tests and `cargo xtask run`.
//! Launching a process requires no archive or engine.
mod process;
mod sandbox;

#[cfg(target_os = "linux")]
pub use process::ProcessExit;
pub use process::{die_with_parent, spawn_daemon};
pub use sandbox::{HARNESS_PROGRAMS, Sandbox};

/// Workspace scratch visible outside the fixture mount. Use it for
/// filesystem recovery tests and build trees used by a compiler server.
pub fn disk_scratch() -> std::path::PathBuf {
    std::env::var_os("TEST_DURABLE_TMPDIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
}
