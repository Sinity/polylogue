//! One `hosted-session/1` line, read leniently: names and words this build
//! does not know are kept or passed over, and a value that is not what the
//! schema says is missing, with the reason `malformed`.

use super::receipt::{Receipt, ReportedAmount};
use super::{Provider, SCHEMA, gap};
use crate::{Json, JsonExt as _, SessionId, Timestamp};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Why each value a line does not have is missing, by the field's name with
/// its parents' (`times.ended`).
pub type Gaps = BTreeMap<String, String>;

/// Everything one store knew of one session when it wrote the line.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Line {
    pub provider: Provider,
    pub session: SessionId,
    /// The writer's store, by its random name. Several stores can know one
    /// session, and none replaces another.
    pub store: String,
    /// Grows with every change to this session in this store.
    pub revision: u64,
    /// When the session last changed in the store, by the writer's clock.
    pub as_of: Option<Timestamp>,
    /// `launched` by this store, or `adopted` after another client made it.
    pub origin: Option<String>,
    pub created: Option<CloudTime>,
    /// The operator's own short name for the project.
    pub project: Option<String>,
    /// `OWNER/NAME` at GitHub.
    pub repository: Option<String>,
    pub base: Option<Base>,
    /// The turns submitted through this store, oldest first. The session can
    /// have others.
    pub turns: Vec<Turn>,
    pub activity: Option<Activity>,
    pub deliveries: Vec<Delivery>,
    pub gaps: Gaps,
}

/// A time and whose clock gave it: the writer's (`local`), the provider's
/// (`provider`), or the one inside a session ID (`session_id`).
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct CloudTime {
    pub at: Timestamp,
    pub source: Option<String>,
}

/// What the session was started from.
#[derive(
    Debug,
    Clone,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
pub struct Base {
    pub branch: Option<String>,
    pub commit: Option<String>,
}

/// One submitted message and what became of it.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct Turn {
    /// The writer's own ID of the submission, one in every store.
    pub id: String,
    /// `task` or `follow_up`.
    pub kind: Option<String>,
    /// `accepted`, or `uncertain` when no answer to the submission came.
    pub submission: Option<String>,
    /// `completed` when the turn ended without an error, which does not say
    /// that the task succeeded, or `failed`.
    pub outcome: Option<String>,
    pub requested: Option<CloudTime>,
    pub accepted: Option<CloudTime>,
    pub started: Option<CloudTime>,
    pub ended: Option<CloudTime>,
    pub requested_model: Option<String>,
    /// The model the provider says ran. A request says nothing about it.
    pub observed_model: Option<String>,
    pub requested_effort: Option<String>,
    pub observed_effort: Option<String>,
    pub launched_by: Option<LaunchedBy>,
    /// The provider's own ID of the turn, or of a message or request of it.
    pub provider_ref: Option<ProviderRef>,
    pub usage: Option<Receipt>,
    pub amounts: Vec<ReportedAmount>,
    #[serde(default, skip_serializing_if = "Gaps::is_empty")]
    pub gaps: Gaps,
}

/// The agent session on the writer's machine that submitted a turn.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct LaunchedBy {
    pub harness: String,
    pub session_id: String,
}

impl LaunchedBy {
    /// The session it names, for a harness whose session IDs are read.
    pub fn session(&self) -> Option<SessionId> {
        let origin = match self.harness.as_str() {
            "claude" => "claude-code",
            "codex" => "codex",
            _ => return None,
        };
        SessionId::parse(&format!("{origin}:{}", self.session_id)).ok()
    }
}

/// What the provider calls a turn, or a part of it, inside the session. It
/// links the two and does not say that both measure the same work.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct ProviderRef {
    /// `turn`, `message` or `request`.
    pub kind: String,
    pub id: String,
}

/// What the session was doing when somebody looked. It is history as soon as
/// it is written, never the state now.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct Activity {
    pub state: String,
    pub reason: Option<String>,
    pub observed: Option<CloudTime>,
    pub source: Option<String>,
}

/// A branch the session's work goes to.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct Delivery {
    pub branch: String,
    /// Who said that the branch is this session's: the launch `request` or
    /// the `operator`.
    pub claimed_by: Option<String>,
    /// The branch's commit before the session worked on it.
    pub before: Option<String>,
    /// The commit `observed` found, null when the branch was not there.
    pub head: Option<String>,
    pub changed: Option<bool>,
    /// When somebody last looked. Without it nothing says what is there.
    pub observed: Option<CloudTime>,
    /// The last commit that was found changed, which outlives the branch.
    pub last_change: Option<Change>,
    pub pull_request: Option<PullRequest>,
    pub checks: Option<Checks>,
}

#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct Change {
    pub head: String,
    pub observed: Option<CloudTime>,
}

#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct PullRequest {
    pub number: u64,
    /// `open`, `closed` or `merged`.
    pub state: Option<String>,
}

/// The checks of exactly one commit.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct Checks {
    pub commit: String,
    /// `passing`, `failing`, `pending` or `none`.
    pub state: String,
    pub observed: Option<CloudTime>,
}

impl Line {
    /// Reads a line of [`SCHEMA`]. Without a session, a store and a revision
    /// nothing says what the line is about or what it replaces.
    pub fn read(line: &Json) -> Result<Self, &'static str> {
        if line.str("schema") != Some(SCHEMA) {
            return Err("a line of another schema");
        }
        let provider = line
            .str("provider")
            .and_then(Provider::from_name)
            .ok_or("an unknown provider")?;
        let session = line
            .str("session_id")
            .and_then(|id| provider.session(id))
            .ok_or("a session ID that is not one of the provider's")?;
        let store = line.text("store").ok_or("no store named")?.to_owned();
        let revision = line.u64("revision").ok_or("no revision")?;
        let mut fields = Fields::of(line);
        Ok(Self {
            provider,
            session,
            store,
            revision,
            as_of: fields.read("as_of", |at| Timestamp::parse_rfc3339(at.as_str()?)),
            origin: fields.text("origin"),
            created: fields.time("created"),
            project: fields.text("project"),
            repository: fields.read("repository", repository),
            base: fields.read("base", |base| {
                let mut base = Fields::of(base);
                let read = Base {
                    branch: base.text("branch"),
                    commit: base.commit("commit"),
                };
                (read != Base::default()).then_some(read)
            }),
            turns: fields.list("turns", Turn::read),
            activity: fields.read("activity", |activity| {
                let mut activity = Fields::of(activity);
                Some(Activity {
                    state: activity.text("state")?,
                    reason: activity.text("reason"),
                    observed: activity.time("observed"),
                    source: activity.text("source"),
                })
            }),
            deliveries: fields.list("deliveries", Delivery::read),
            gaps: fields.gaps,
        })
    }

    /// The session's repository as places are keyed: `github.com/owner/name`.
    pub fn repository_key(&self) -> Option<String> {
        crate::place::normalize_remote(&format!("github.com/{}", self.repository.as_ref()?))
    }
}

/// `OWNER/NAME`, each a name GitHub allows.
fn repository(value: &Json) -> Option<String> {
    let text = value.as_str()?;
    let (owner, name) = text.split_once('/')?;
    let named = |part: &str| {
        !part.is_empty()
            && part
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-._".contains(&b))
    };
    (named(owner) && named(name)).then(|| text.to_owned())
}

impl Turn {
    fn read(turn: &Json) -> Option<Self> {
        let mut fields = Fields::of(turn);
        let read = Self {
            id: turn.text("id")?.to_owned(),
            kind: fields.text("kind"),
            submission: fields.text("submission"),
            outcome: fields.text("outcome"),
            requested: fields.time("times.requested"),
            accepted: fields.time("times.accepted"),
            started: fields.time("times.started"),
            ended: fields.time("times.ended"),
            requested_model: fields.text("model.requested"),
            observed_model: fields.text("model.observed"),
            requested_effort: fields.text("effort.requested"),
            observed_effort: fields.text("effort.observed"),
            launched_by: fields.read("launched_by", |by| {
                Some(LaunchedBy {
                    harness: by.text("harness")?.to_owned(),
                    session_id: by.text("session_id")?.to_owned(),
                })
            }),
            provider_ref: fields.read("provider_ref", |reference| {
                Some(ProviderRef {
                    kind: reference.text("kind")?.to_owned(),
                    id: reference.text("id")?.to_owned(),
                })
            }),
            usage: fields.receipt("usage"),
            amounts: fields.list("amounts", ReportedAmount::read),
            gaps: fields.gaps,
        };
        Some(read.without_placeholder_amounts())
    }

    /// When the turn was: its end, else the nearest time before it that is
    /// known.
    pub fn at(&self) -> Option<&CloudTime> {
        [&self.ended, &self.started, &self.accepted, &self.requested]
            .into_iter()
            .find_map(Option::as_ref)
    }
}

impl Delivery {
    fn read(delivery: &Json) -> Option<Self> {
        let mut fields = Fields::of(delivery);
        Some(Self {
            branch: delivery.text("branch")?.to_owned(),
            claimed_by: fields.text("claimed_by"),
            before: fields.commit("before"),
            head: fields.commit("head"),
            changed: fields.read("changed", Json::as_bool),
            observed: fields.time("observed"),
            last_change: fields.read("last_change", |change| {
                let mut change = Fields::of(change);
                Some(Change {
                    head: change.commit("head")?,
                    observed: change.time("observed"),
                })
            }),
            pull_request: fields.read("pull_request", |pull| {
                Some(PullRequest {
                    number: pull.u64("number").filter(|number| *number > 0)?,
                    state: pull.text("state").map(str::to_owned),
                })
            }),
            checks: fields.read("checks", |checks| {
                let mut checks = Fields::of(checks);
                Some(Checks {
                    commit: checks.commit("commit")?,
                    state: checks.text("state")?,
                    observed: checks.time("observed"),
                })
            }),
        })
    }
}

/// Reads an object's fields and keeps why those it lacks are missing: the
/// writer's reasons, and `malformed` for a value that is not one of the
/// field's.
pub(super) struct Fields<'j> {
    object: &'j Json,
    pub(super) gaps: Gaps,
}

impl<'j> Fields<'j> {
    pub(super) fn of(object: &'j Json) -> Self {
        let gaps = object.object("gaps").into_iter().flatten();
        Self {
            object,
            gaps: gaps
                .filter_map(|(field, reason)| Some((field.clone(), reason.as_str()?.to_owned())))
                .collect(),
        }
    }

    /// The value at `path`, whose parts are nested names.
    pub(super) fn read<T>(
        &mut self,
        path: &str,
        read: impl FnOnce(&Json) -> Option<T>,
    ) -> Option<T> {
        let value = path
            .split('.')
            .try_fold(self.object, |object, name| object.get(name))
            .filter(|value| !value.is_null())?;
        let read = read(value);
        if read.is_none() {
            self.malformed(path);
        }
        read
    }

    pub(super) fn malformed(&mut self, path: &str) {
        self.gaps.insert(path.to_owned(), gap::MALFORMED.to_owned());
    }

    pub(super) fn text(&mut self, path: &str) -> Option<String> {
        self.read(path, |value| {
            value
                .as_str()
                .filter(|text| !text.is_empty())
                .map(str::to_owned)
        })
    }

    fn commit(&mut self, path: &str) -> Option<String> {
        self.read(path, |value| {
            let hash = value.as_str()?;
            (matches!(hash.len(), 40 | 64) && hash.bytes().all(|b| b.is_ascii_hexdigit()))
                .then(|| hash.to_ascii_lowercase())
        })
    }

    fn time(&mut self, path: &str) -> Option<CloudTime> {
        self.read(path, |time| {
            Some(CloudTime {
                at: Timestamp::parse_rfc3339(time.str("at")?)?,
                source: time.text("source").map(str::to_owned),
            })
        })
    }

    /// The readable elements of a list. One that is not is missing, which
    /// leaves the list incomplete.
    fn list<T>(&mut self, path: &str, read: impl Fn(&Json) -> Option<T>) -> Vec<T> {
        let Some(elements) = self.read(path, |list| list.as_array().cloned()) else {
            return Vec::new();
        };
        let read: Vec<Option<T>> = elements.iter().map(read).collect();
        if read.iter().any(Option::is_none) {
            self.malformed(path);
        }
        read.into_iter().flatten().collect()
    }

    fn receipt(&mut self, path: &str) -> Option<Receipt> {
        let usage = self.read(path, |usage| usage.is_object().then(|| usage.clone()))?;
        Receipt::read(&usage, path, &mut self.gaps)
    }
}
