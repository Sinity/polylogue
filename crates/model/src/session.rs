use crate::{SessionId, Timestamp};
use serde::{Deserialize, Serialize};

stored_names! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub enum SessionKind {
        /// A conversation or agent run the operator started.
        #[default]
        Main => "main",
        /// A session another session spawned (a Claude Code subagent).
        Subagent => "subagent",
        /// A side conversation kept inside its parent's file.
        Sidechain => "sidechain",
        /// The model call that compacted another session's history (a Claude
        /// Code `agent-acompact` file): the summarize prompt and the summary.
        Compaction => "compaction",
        /// The model call that suggests the operator's next prompt (a Claude
        /// Code `agent-aprompt_suggestion` file, opened by the suggestion-mode
        /// prompt). It is not part of the operator's work.
        Suggestion => "suggestion",
    }
}

stored_names! {
    /// Where a title came from, highest precedence first.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    pub enum TitleSource {
        /// The operator renamed it.
        Custom => "custom",
        /// The tool generated it.
        Generated => "generated",
        /// The tool's summary line.
        Summary => "summary",
        /// The agent's name, for a spawned session.
        AgentName => "agent_name",
        /// The imported file's name, used when no recorded title is available.
        FileName => "file_name",
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Title {
    pub text: String,
    pub source: TitleSource,
}

/// A session's own facts. Counts and times derived from its messages live
/// in the index, not here.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Session {
    pub id: SessionId,
    pub kind: SessionKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<Title>,
    /// When a capture observed this title, independent of message activity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title_observed_at: Option<Timestamp>,
    /// Working directories in the order the session used them. A later
    /// correction from the tool (Claude Code `relocated`) is appended.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cwd: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_branch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_commit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_provider: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    /// Version of the tool that wrote the session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started: Option<Timestamp>,
    #[serde(default = "crate::time::unknown_quality")]
    pub started_quality: crate::TimeQuality,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_precision: Option<crate::Precision>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_until: Option<Timestamp>,
    /// How the harness ran the session, when not interactively (Claude
    /// Code `bg` for a background session).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    /// The IDs a copy of this session is named by where the copy carries no
    /// native ID: an AI Studio prompt read from Drive names the content key
    /// a Takeout or downloaded copy of it would have (docs/capture.md, AI
    /// Studio through Drive). Sorted, without repeats.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<SessionId>,
    /// The source states that it no longer holds the session: the Drive
    /// collector's listing keeps a prompt deleted, trashed or moved out of
    /// its folder marked `removed`. The newest chain of the stating input
    /// decides (docs/archive.md, no deletion).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub gone: bool,
}

source_time!(
    Session,
    started,
    started_quality,
    started_precision,
    started_until
);

impl Session {
    pub fn new(id: SessionId, kind: SessionKind) -> Self {
        Self {
            id,
            kind,
            title: None,
            title_observed_at: None,
            cwd: Vec::new(),
            git_branch: None,
            git_commit: None,
            model_provider: None,
            instructions: None,
            tool_version: None,
            started: None,
            started_quality: crate::TimeQuality::Unknown,
            started_precision: None,
            started_until: None,
            mode: None,
            aliases: Vec::new(),
            gone: false,
        }
    }

    /// Keeps the title with the highest-precedence source; ties go to the
    /// later one.
    pub fn offer_title(&mut self, text: &str, source: TitleSource) {
        self.offer_title_at(text, source, None);
    }

    fn offer_title_at(&mut self, text: &str, source: TitleSource, observed_at: Option<Timestamp>) {
        if text.trim().is_empty() {
            return;
        }
        if self.title.as_ref().is_none_or(|t| {
            source < t.source || (source == t.source && observed_at >= self.title_observed_at)
        }) {
            self.title_observed_at = observed_at;
            self.title = Some(Title {
                text: text.to_owned(),
                source,
            });
        }
    }

    /// Records a working directory unless it is already the latest one.
    pub fn offer_cwd(&mut self, dir: &str) {
        if !dir.is_empty() && self.cwd.last().map(String::as_str) != Some(dir) {
            self.cwd.push(dir.to_owned());
        }
    }

    /// Keeps the earliest stated start together with its original accuracy.
    /// Equal starts keep the first one.
    pub fn offer_start(&mut self, at: crate::SourceTime) -> bool {
        let earlier = self.started.is_none_or(|current| at.timestamp() < current);
        if earlier {
            self.set_time(Some(at));
        }
        earlier
    }

    /// Merges facts another input (or a later step of the same input) holds
    /// about this session. Idempotent: merging the same
    /// facts twice changes nothing, because a parser resends a session's
    /// facts in full after every step. The kind first recorded stays; the
    /// title goes by precedence; working directories keep their order;
    /// branch and tool version take the newer value; the earliest start wins
    /// with its complete time accuracy. Equal starts keep the first one.
    pub fn merge(&mut self, other: &Session) {
        if let Some(t) = &other.title {
            self.offer_title_at(&t.text, t.source, other.title_observed_at);
        }
        if other.cwd.starts_with(&self.cwd) {
            self.cwd.clone_from(&other.cwd);
        } else if other.cwd.len() > 1 && other.cwd.first() == self.cwd.last() {
            // Moves that continue from where this ended.
            self.cwd.extend(other.cwd[1..].iter().cloned());
        } else if !self.cwd.starts_with(&other.cwd) {
            for dir in &other.cwd {
                if !self.cwd.contains(dir) {
                    self.cwd.push(dir.clone());
                }
            }
        }
        if other.git_branch.is_some() {
            self.git_branch.clone_from(&other.git_branch);
        }
        if other.git_commit.is_some() {
            self.git_commit.clone_from(&other.git_commit);
        }
        if other.model_provider.is_some() {
            self.model_provider.clone_from(&other.model_provider);
        }
        if other.instructions.is_some() {
            self.instructions.clone_from(&other.instructions);
        }
        if other.tool_version.is_some() {
            self.tool_version.clone_from(&other.tool_version);
        }
        if let Some(at) = other.started
            && self.started.is_none_or(|current| at < current)
        {
            self.started = Some(at);
            self.started_quality = other.started_quality;
            self.started_precision = other.started_precision;
            self.started_until = other.started_until;
        }
        if other.mode.is_some() {
            self.mode.clone_from(&other.mode);
        }
        for alias in &other.aliases {
            if let Err(at) = self.aliases.binary_search(alias) {
                self.aliases.insert(at, alias.clone());
            }
        }
        // The later statement is the source's current one.
        self.gone = other.gone;
    }
}

/// The event kind of a harness's statement that its session has a page of its
/// own at a provider: `{"url": …}`.
pub const SESSION_URL_EVENT: &str = "session_url";

/// The page of a Claude Code session, `https://claude.ai/code/session_ID`, in
/// the one form it is stored in. The ID is the page's own: which session has
/// the page is for that session's transcript to say.
pub fn session_url(text: &str) -> Option<String> {
    let address = text.split(['?', '#']).next()?;
    let address = address.strip_suffix('/').unwrap_or(address);
    let id = address.strip_prefix("https://claude.ai/code/session_")?;
    (!id.is_empty() && id.bytes().all(|b| b.is_ascii_alphanumeric())).then(|| address.to_owned())
}

/// The page a written address names: as [`session_url`] reads it, or with the
/// ID as a cloud session's environment spells it (`cse_ID`), which names the
/// same page. No transcript is known to state that spelling.
pub fn session_url_reference(text: &str) -> Option<String> {
    session_url(text).or_else(|| {
        let id = text.strip_prefix("https://claude.ai/code/cse_")?;
        session_url(&format!("https://claude.ai/code/session_{id}"))
    })
}

/// The page of the Claude Code session whose own ID is `id`, in either
/// spelling: `session_ID` or `cse_ID`.
pub fn session_url_of(id: &str) -> Option<String> {
    let own = id
        .strip_prefix("session_")
        .or_else(|| id.strip_prefix("cse_"))?;
    session_url(&format!("https://claude.ai/code/session_{own}")).filter(|url| url.ends_with(own))
}

#[cfg(test)]
mod tests;
