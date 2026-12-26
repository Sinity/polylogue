//! Test archives built from real files through the real import path, so every
//! test reads an archive the parsers and the writer built, never one
//! written row by row.
//!
//! - [`Morrow`]: the synthetic example archive in `examples/morrow/`.
//! - [`ClaudeHome`]: an empty home with one Claude Code project directory,
//!   for tests that write their own session lines
//!   ([`claude_user`], [`claude_assistant`]).
//! - [`FileCase`]: files and the answer a reader gets, checked however the
//!   files arrive ([`schedule`]).
//! - [`daemon`]: the shipped `polylogue` binary driven as a black box, for
//!   the end-to-end tests and the benchmark harness alike.

pub mod activity;
mod bundle;
mod claude_home;
pub mod codex;
pub mod daemon;
mod file_case;
mod morrow;
pub mod read;
pub mod schedule;
pub mod view;

pub use activity::{Activity, File, Transcript};
pub use bundle::{
    assert_references_hold, every_session, index_differences, search_index, session_bundle,
    set_index_aside,
};
pub use claude_home::{
    ClaudeHome, claude_assistant, claude_file, claude_user, delete_index, install_empty_index,
};
pub use file_case::{FileCase, Schedules, check};
pub use morrow::{Morrow, MorrowSet, morrow_dir, session, short};
pub use view::View;
