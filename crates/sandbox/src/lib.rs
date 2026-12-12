//! Isolated homes and child processes for tests and `cargo xtask run`.
//! Launching a process requires no archive or engine.
mod process;
mod sandbox;

#[cfg(target_os = "linux")]
pub use process::ProcessExit;
pub use process::{die_with_parent, spawn_daemon};
pub use sandbox::Sandbox;
