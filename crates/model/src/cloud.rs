//! Coding sessions that run at a provider, as `hosted-session/1` lines
//! record them (docs/capture.md, cloud sessions).
//!
//! The program that launches, adopts and follows such sessions keeps their
//! live state in a store of its own and writes one line for each session,
//! which holds everything the store knew at that moment. [`Line`] reads one.
//! [`CloudSession::of`] makes one session of all its lines, in whatever
//! order they arrived, and [`CloudSession::counted`] says what its usage
//! receipts add up to.
//!
//! A line states what its writer observed. A field it leaves out stays
//! unknown and keeps the writer's reason; a value two lines state
//! differently is a [`Conflict`], and neither stands.
//!
//! What was said in a session is in the provider's own record of it. A
//! program can retrieve that record and leave a [`Snapshot`] beside it, a
//! description in the format `hosted-snapshot/1`.

mod join;
mod line;
mod receipt;
mod snapshot;
mod submission;
pub mod thread;

pub use join::{CloudSession, Conflict, Store};
pub use line::{
    Activity, Base, Change, Checks, CloudTime, Delivery, Gaps, LaunchedBy, Line, ProviderRef,
    PullRequest, Turn,
};
pub use receipt::{Counted, HostedUsage, Measured, Receipt, ReportedAmount, Scope, Unpriceable};
pub use snapshot::{
    CLOUD_RECORD_EVENT, CLOUD_SNAPSHOT_EVENT, Completeness, Extent, IN_PROGRESS, OpenTurn,
    RecordFile, Retrieval, SNAPSHOT_SCHEMA, SNAPSHOT_SCHEMA_NAME, Snapshot,
};
pub use submission::{SUBMISSION_SCHEMA, Submission, is_submission, submission};

use crate::{Precision, SessionId, SourceTime, Timestamp, is_uuid, session_url, session_url_of};

/// The event kind that holds one line as written.
pub const CLOUD_SESSION_EVENT: &str = "cloud_session";
/// The schema [`Line`] reads.
pub const SCHEMA: &str = "hosted-session/1";
/// How the name of every version of the schema starts.
pub const SCHEMA_NAME: &str = "hosted-session/";

/// The reasons a line gives for a value it does not have that also decide
/// something here. Any other reason is kept as written.
pub mod gap {
    /// The provider says nothing about it.
    pub const NOT_REPORTED: &str = "not_reported";
    /// The provider sent zeros where it reports no counts.
    pub const ZERO_PLACEHOLDER: &str = "zero_placeholder";
    /// Something was sent that is not a value of the field.
    pub const MALFORMED: &str = "malformed";
}

stored_names! {
    /// The company at which a cloud session runs.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum Provider {
        Claude => "claude",
        Codex => "codex",
    }
}

impl Provider {
    /// The session a provider's own ID names, or `None` for text that is not
    /// one of its session IDs. A Codex cloud thread has the ID its rollouts
    /// have. A hosted Claude session has the ID of its page, which is not the
    /// ID any copy of its transcript has.
    pub fn session(self, id: &str) -> Option<SessionId> {
        let id = match self {
            Self::Codex => is_uuid(id).then(|| format!("codex:{}", id.to_ascii_lowercase()))?,
            Self::Claude => format!("claude-code:{}", page_id(&session_url_of(id)?)),
        };
        SessionId::parse(&id).ok()
    }

    /// What the provider calls the session `id` names here, when it is one
    /// that can run there.
    pub fn of(id: &SessionId) -> Option<(Self, &str)> {
        let native = id.native().as_str();
        match id.origin().as_str() {
            "codex" => is_uuid(native).then_some((Self::Codex, native)),
            "claude-code" => session_url_of(native).map(|_| (Self::Claude, native)),
            _ => None,
        }
    }
}

/// What Claude Code writes into each record it copied out of a cloud session,
/// and the attribute of the messages those records are.
pub const COPIED_OUT: &str = "remoteSourced";

/// The name under which a transcript states what the client copied out of a
/// cloud session into the local session `local`. The cloud session claims it.
pub fn copied_part(local: &str) -> String {
    format!("{local}~cloud")
}

/// The Claude session whose page `url` is the address of.
pub fn session_of_page(url: &str) -> Option<SessionId> {
    Provider::Claude.session(page_id(&session_url(url)?))
}

/// When a Codex thread was made, which its ID says: a version 7 UUID begins
/// with the millisecond it was made in. The ID of a Claude session says
/// nothing of the kind.
pub fn created(id: &SessionId) -> Option<SourceTime> {
    let (Provider::Codex, thread) = Provider::of(id)? else {
        return None;
    };
    let digits: String = thread.split('-').collect();
    let (ms, rest) = digits.split_at(12);
    let made = i64::from_str_radix(ms, 16)
        .ok()
        .and_then(Timestamp::from_unix_ms)?;
    rest.starts_with('7')
        .then_some(SourceTime::intrinsic(made, Precision::Instant))
}

/// The last part of a page's address: the session's ID.
fn page_id(url: &str) -> &str {
    url.rsplit('/').next().unwrap_or(url)
}

#[cfg(test)]
mod tests;
