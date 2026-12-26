//! The browser extension's side of Polylogue: the capture spool and the
//! requests the extension sends through its native messaging host,
//! `polylogue internal browser-host`. Chrome starts the host only for the extension
//! IDs its manifest names, so no token or pairing is needed. The host
//! writes captures into the spool, which the daemon ingests like any
//! location, and asks the daemon everything else over its Unix socket.
//!
//! Chat actions (Polylogue asking the extension to start or reply to a
//! conversation in a chat web page) are off by default: the archive setting
//! `browser.actions` must be `on`. Setting it to anything else stops every
//! claim. Only the operator queues them, through the CLI, MCP or the reader.
//! Import jobs (the extension capturing a web chat's older conversations)
//! are started the same way and run while the extension is open.

pub mod actions;
mod captures;
pub mod import_job;
pub mod native;

use polylogue_engine::Config;
use polylogue_sources::browser_capture::capture_log_path;
use std::fs;
use std::path::PathBuf;

fn invalid(problem: impl ToString) -> crate::daemon::Failure {
    crate::daemon::Failure::refusal(polylogue_model::Reason::NativeMessageInvalid {
        problem: problem.to_string(),
    })
}

/// The native messaging host's registered name.
pub const HOST_NAME: &str = "com.polylogue.browser_capture";

/// Where the extension's captures go and how to reach the daemon.
pub struct BrowserHost {
    /// `<state>/browser-capture`: one capture log per conversation.
    pub spool: PathBuf,
    /// The daemon's socket.
    pub socket: PathBuf,
}

impl BrowserHost {
    /// The spool in Polylogue's state directory as the daemon's loop sees
    /// it (`config`), and the archive daemon's `socket`.
    pub fn at(config: &Config, socket: PathBuf) -> std::io::Result<Self> {
        let spool = config.spool_dir(polylogue_sources::browser_capture::ORIGIN);
        fs::create_dir_all(&spool)?;
        Ok(Self { spool, socket })
    }

    /// The capture log of one provider conversation.
    pub fn capture_log(&self, provider: &str, conversation: &str) -> PathBuf {
        self.spool.join(capture_log_path(provider, conversation))
    }
}

#[cfg(test)]
mod tests;
