//! Test archives built from real files through the real import path, so every
//! test reads an archive the parsers and the writer built, never one
//! written row by row.
//!
//! - `Morrow`: the synthetic example archive in `examples/morrow/`.
//! - `ClaudeHome`: an empty home with one Claude Code project directory,
//!   for tests that write their own session lines
//!   (`claude_user`, `claude_assistant`).
//! - `FileCase`: files and the answer a reader gets, checked however the
//!   files arrive (`schedule`).
//! - [`cases`]: such cases kept as data files, read when they run.
//! - [`cloud`]: what a program leaves that retrieves cloud sessions.
//! - [`daemon`]: the shipped `polylogue` binary driven as a black box, for
//!   the end-to-end tests and the benchmark harness alike.

pub mod activity;
#[cfg(feature = "archive")]
pub mod authored;
#[cfg(feature = "archive")]
mod bundle;
#[cfg(feature = "archive")]
pub mod cases;
#[cfg(feature = "archive")]
mod claude_home;
pub mod cloud;
#[cfg(feature = "archive")]
pub mod codex;
pub mod daemon;
#[cfg(feature = "archive")]
mod file_case;
#[cfg(feature = "archive")]
mod morrow;
#[cfg(feature = "archive")]
pub mod read;
#[cfg(feature = "archive")]
pub mod schedule;
#[cfg(feature = "archive")]
pub mod view;

pub use activity::{Activity, File, Transcript};
#[cfg(feature = "archive")]
pub use bundle::{
    assert_references_hold, every_session, index_differences, search_index, session_bundle,
    set_index_aside,
};
#[cfg(feature = "archive")]
pub use claude_home::{
    ClaudeHome, claude_assistant, claude_file, claude_user, delete_index, install_empty_index,
};
#[cfg(feature = "archive")]
pub use file_case::{FileCase, Schedules, check};
#[cfg(feature = "archive")]
pub use morrow::{Morrow, MorrowSet, morrow_dir, session, short};
#[cfg(feature = "archive")]
pub use view::View;
