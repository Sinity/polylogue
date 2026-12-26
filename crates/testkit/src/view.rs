//! What Polylogue shows of an archive's sessions, as a plain value a test
//! compares for equality: [`Activity::expected`](crate::Activity::expected)
//! writes it from the docs, [`View::stored`] reads it from an archive
//! through the public reader and query text.

use crate::ClaudeHome;
use polylogue_model::{Block, CallOutcome, LinkKind, PromptKind, Role, SessionId, SessionKind};

#[derive(Debug, Clone, PartialEq)]
pub struct View {
    /// Every physical session, by ID.
    pub sessions: Vec<SessionView>,
    /// Every link between sessions, each once, by parent, child and kind.
    pub links: Vec<LinkView>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SessionView {
    pub id: String,
    pub kind: SessionKind,
    pub cwd: Vec<String>,
    /// The messages stored in this session, in session order.
    pub messages: Vec<MessageView>,
    /// The IDs of the messages a read of the session shows with the history
    /// it copied from other sessions (`Reader::messages` with parents).
    pub read: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MessageView {
    pub id: String,
    pub role: Role,
    /// Milliseconds since the Unix epoch.
    pub at: Option<i64>,
    pub parent: Option<String>,
    /// The summary at a compaction boundary.
    pub compaction_summary: bool,
    pub blocks: Vec<BlockView>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum BlockView {
    Text(String),
    Thinking(String),
    /// A call with the outcome its stored result relation gives it.
    Call {
        id: String,
        tool: String,
        command: Option<String>,
        outcome: Option<CallOutcome>,
    },
    Result {
        call: String,
        error: bool,
        output: String,
    },
    /// A block of a kind the view does not describe, by its kind.
    Other(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct LinkView {
    pub kind: LinkKind,
    pub parent: String,
    pub child: String,
    pub copies_prefix: bool,
}

impl View {
    /// The view of `home`'s archive.
    pub fn stored(home: &ClaudeHome) -> Self {
        home.read(|reader| {
            let ids: Vec<SessionId> = reader
                .query("SELECT id FROM session ORDER BY id", &[])?
                .iter()
                .map(|row| {
                    SessionId::parse(row["id"].as_str().expect("an ID")).expect("a session ID")
                })
                .collect();
            let mut sessions = Vec::new();
            let mut links = Vec::new();
            for id in &ids {
                let session = reader
                    .session(id)?
                    .ok_or_else(|| polylogue_store::StoreError::NotFound(id.to_string()))?;
                let mut messages = Vec::new();
                for message in reader.messages(id, false)? {
                    let mut outcomes = reader.tool_outcomes(&message.id)?.into_iter();
                    let blocks = message
                        .blocks
                        .iter()
                        .map(|block| match block {
                            Block::Text { text } => BlockView::Text(text.clone()),
                            Block::Thinking { text, .. } => {
                                BlockView::Thinking(text.clone().unwrap_or_default())
                            }
                            Block::ToolCall {
                                call_id,
                                tool,
                                command,
                                ..
                            } => BlockView::Call {
                                id: call_id.clone().unwrap_or_default(),
                                tool: tool.clone().unwrap_or_default(),
                                command: command.clone(),
                                outcome: outcomes.next().map(|(_, outcome)| outcome),
                            },
                            Block::ToolResult {
                                call_id,
                                outcome,
                                output,
                                ..
                            } => BlockView::Result {
                                call: call_id.clone().unwrap_or_default(),
                                error: outcome.stored() == CallOutcome::Error,
                                output: output.clone().unwrap_or_default(),
                            },
                            other => BlockView::Other(other.kind().as_str().to_owned()),
                        })
                        .collect();
                    messages.push(MessageView {
                        id: message.id.to_string(),
                        role: message.role,
                        at: message.at.map(|at| at.unix_ms()),
                        parent: message.parent.as_ref().map(ToString::to_string),
                        compaction_summary: message.prompt_kind
                            == Some(PromptKind::CompactionSummary),
                        blocks,
                    });
                }
                let read = reader
                    .messages(id, true)?
                    .iter()
                    .map(|message| message.id.to_string())
                    .collect();
                for link in reader.links(id)? {
                    links.push(LinkView {
                        kind: link.kind,
                        parent: link.parent.to_string(),
                        child: link.child.to_string(),
                        copies_prefix: link.copies_prefix,
                    });
                }
                sessions.push(SessionView {
                    id: id.to_string(),
                    kind: session.kind,
                    cwd: session.cwd,
                    messages,
                    read,
                });
            }
            Ok(Self::sorted(sessions, links))
        })
    }

    /// Sessions by ID and links by parent, child and kind, each link once.
    pub fn sorted(mut sessions: Vec<SessionView>, mut links: Vec<LinkView>) -> Self {
        sessions.sort_by(|a, b| a.id.cmp(&b.id));
        let key = |l: &LinkView| {
            (
                l.parent.clone(),
                l.child.clone(),
                l.kind.as_str(),
                l.copies_prefix,
            )
        };
        links.sort_by_key(key);
        links.dedup_by_key(|l| key(l));
        Self { sessions, links }
    }
}

/// Source facts for one rollout. A fork reads copied answers but owns
/// only the ones it produced. Usage belongs to the original session.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RolloutView {
    pub session: String,
    pub own: Vec<(String, String)>,
    pub inherited: Vec<String>,
    pub usage: Vec<(u64, u64)>,
    pub kept: Vec<Vec<String>>,
}

impl RolloutView {
    pub fn check(&self, home: &ClaudeHome, view: &View) {
        let session = view
            .sessions
            .iter()
            .find(|s| s.id == self.session)
            .expect("rollout");
        let answers: Vec<_> = session
            .messages
            .iter()
            .filter_map(|m| match m.blocks.as_slice() {
                [BlockView::Text(text)] if m.role == Role::Assistant => {
                    Some((m.id.clone(), text.clone()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(answers, self.own, "answers in {}", self.session);
        let read: Vec<_> = session
            .read
            .iter()
            .filter(|id| id.starts_with("codex:a-"))
            .collect();
        assert_eq!(
            read,
            self.inherited
                .iter()
                .chain(self.own.iter().map(|(id, _)| id))
                .collect::<Vec<_>>(),
            "history in {}",
            self.session
        );
        let events = home.read(|r| r.events(&SessionId::parse(&self.session).unwrap()));
        let mut usage = Vec::new();
        let mut kept = Vec::new();
        for event in events {
            match event.kind.as_str() {
                "usage_report" => {
                    let report: polylogue_model::UsageReport =
                        serde_json::from_value(event.data).unwrap();
                    usage.push((report.usage.input.unwrap(), report.usage.output.unwrap()));
                }
                "compaction" => {
                    let boundary: polylogue_model::CompactionBoundary =
                        serde_json::from_value(event.data).unwrap();
                    kept.push(
                        boundary
                            .kept
                            .iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>(),
                    );
                }
                _ => {}
            }
        }
        assert_eq!(usage, self.usage, "usage in {}", self.session);
        assert_eq!(kept, self.kept);
    }
}
