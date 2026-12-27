//! Standalone ATIF trajectories (Agent Trajectory Interchange Format, the
//! JSON document Harbor and other agent harnesses write): one document is one
//! agent run and becomes a session, each step a message, and each step's
//! observation the message with its tool results.
//!
//! A trajectory is named by its `trajectory_id`, else by its `session_id`,
//! else by its content. `session_id` names a run that several documents may
//! share, so a message is named by what it says: continuations add to the
//! run and a step copied into one is the step it copies. A trajectory
//! embedded in another is that session's subagent, and its ID is unique only
//! inside the document that holds it, so its name starts with the parent's.
//!
//! Paths a trajectory names (images, audio, other trajectory files) stay text
//! and are never opened. A Hermes home's own trajectory files belong to
//! [`crate::hermes`].

pub(crate) mod step;

use crate::content_ids;
use crate::document::{Head, Kind, ShapeKey, Sink, first_key, session_id};
use crate::export::{self, ExportParser, ExportState, Input, ItemSink, ScanError, ScanStats};
use crate::fields::ExpectedType as T;
use crate::fields::{Fields, Rule, attributes};
use crate::parse::{Output, Parse, ParseStep};
use crate::time::{SourceTime, rfc3339};
use crate::{RecordOutcome, Records};
use polylogue_model::{
    Block, Event, IdKind, Json, JsonExt, Link, LinkKind, Message, PromptKind, Role, Session,
    SessionId, SessionKind, ToolAction, Usage,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const ORIGIN: &str = "atif";
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("atif", 1);

/// The last minor version of format 1 whose fields this reader knows.
const NEWEST_MINOR: u32 = 8;

pub fn recognize(_path: &Path, head: &Head<'_>) -> bool {
    match head.shape {
        Some(_) => {
            head.top() == Some(Kind::Object)
                && head.holds(ShapeKey::SchemaVersion, Kind::String)
                && head.holds(ShapeKey::Agent, Kind::Object)
                && head.holds(ShapeKey::Steps, Kind::Array)
        }
        None => states_version(head.bytes),
    }
}

/// Whether a document opens with an ATIF `schema_version`.
pub(crate) fn states_version(head: &[u8]) -> bool {
    first_key(head) == Some("schema_version")
        && head
            .iter()
            .position(|byte| *byte == b':')
            .is_some_and(|at| head[at + 1..].trim_ascii_start().starts_with(b"\"ATIF-v"))
}

pub fn open(_path: &Path) -> Option<Parse> {
    Some(Parse::Export(Box::new(Atif::default())))
}

static TRAJECTORY: Fields = Fields::new(
    "trajectory",
    &[
        ("schema_version", Rule::Read(T::String)),
        ("session_id", Rule::Read(T::String)),
        ("trajectory_id", Rule::Read(T::String)),
        (
            "agent",
            Rule::ReadWhole("the agent, in the trajectory's event"),
        ),
        ("notes", Rule::ReadWhole("in the trajectory's event")),
        (
            "final_metrics",
            Rule::ReadWhole("in the trajectory's event"),
        ),
        (
            "continued_trajectory_ref",
            Rule::ReadWhole("in the trajectory's event; the file is not opened"),
        ),
        ("extra", Rule::ReadWhole("in the trajectory's event")),
    ],
);

/// The trajectory's own facts, which its event keeps as written.
const STATED: &[&str] = &[
    "schema_version",
    "session_id",
    "trajectory_id",
    "agent",
    "notes",
    "final_metrics",
    "continued_trajectory_ref",
    "extra",
];

const TOKEN_DETAIL: Rule = Rule::Excluded("per-token training data, kept in the stored file");

static STEP: Fields = Fields::new(
    "step",
    &[
        ("step_id", Rule::Kept("the step's number in its trajectory")),
        ("timestamp", Rule::Read(T::String)),
        ("source", Rule::Read(T::String)),
        ("model_name", Rule::Read(T::String)),
        ("reasoning_effort", Rule::Read(T::StringOrNumber)),
        (
            "message",
            Rule::ReadWhole("the step's text and media references"),
        ),
        ("reasoning_content", Rule::Read(T::String)),
        ("tool_calls", Rule::ReadWhole("the step's tool calls")),
        ("observation", Rule::ReadWhole("the step's tool results")),
        ("metrics.prompt_tokens", Rule::Read(T::Number)),
        ("metrics.completion_tokens", Rule::Read(T::Number)),
        ("metrics.cached_tokens", Rule::Read(T::Number)),
        ("metrics.cost_usd", Rule::Read(T::Number)),
        ("metrics.prompt_token_ids", TOKEN_DETAIL),
        ("metrics.completion_token_ids", TOKEN_DETAIL),
        ("metrics.logprobs", TOKEN_DETAIL),
        ("metrics.extra", Rule::Kept("the harness's own counts")),
        (
            "llm_call_count",
            Rule::Kept("how many model calls the step covers"),
        ),
        (
            "is_copied_context",
            Rule::Kept("the step repeats one of an earlier trajectory"),
        ),
        ("extra", Rule::Kept("the harness's own fields")),
    ],
);

#[derive(Default)]
struct Atif {
    trajectories: BTreeMap<u64, Trajectory>,
    /// The trajectory each step belongs to, in the order of the steps.
    owners: std::collections::VecDeque<u64>,
}

struct Trajectory {
    range: (u64, u64),
    parent: Option<u64>,
    fields: Json,
    /// The hash of the steps, which names a trajectory with no ID.
    steps: blake3::Hasher,
    started: Option<SourceTime>,
    /// The call that names each embedded trajectory it delegated to.
    delegated: BTreeMap<String, Option<String>>,
    session: Result<SessionId, &'static str>,
}

/// What the scan learns of one trajectory's steps.
#[derive(Default)]
struct Steps {
    hash: blake3::Hasher,
    started: Option<SourceTime>,
    delegated: BTreeMap<String, Option<String>>,
}

impl Steps {
    fn add(&mut self, raw: &[u8]) -> Option<i64> {
        self.hash.update(&(raw.len() as u64).to_le_bytes());
        self.hash.update(raw);
        let step: Json = serde_json::from_slice(raw).ok()?;
        for result in results(&step) {
            for named in result
                .array("subagent_trajectory_ref")
                .into_iter()
                .flatten()
            {
                if let Some(id) = named.text("trajectory_id") {
                    self.delegated
                        .entry(id.to_owned())
                        .or_insert_with(|| result.text("source_call_id").map(str::to_owned));
                }
            }
        }
        let at = step.get("timestamp").and_then(rfc3339)?;
        if self
            .started
            .is_none_or(|before| at.unix_ms() < before.unix_ms())
        {
            self.started = Some(at);
        }
        Some(at.unix_ms())
    }
}

fn results(step: &Json) -> impl Iterator<Item = &Json> {
    step.get("observation")
        .and_then(|observation| observation.array("results"))
        .into_iter()
        .flatten()
}

impl ExportParser for Atif {
    fn scan(
        &mut self,
        _input: &str,
        reader: &mut dyn Input,
        sink: &mut dyn ItemSink,
    ) -> Result<ScanStats, ScanError> {
        use export::FieldShape::{Array, Objects};
        *self = Self::default();
        let mut steps = BTreeMap::<u64, Steps>::new();
        let owners = &mut self.owners;
        let (objects, stats) = export::scan_objects(
            reader,
            false,
            &[("steps", Array), ("subagent_trajectories", Objects)],
            STATED,
            |owner, _, _, range, raw| {
                let raw = raw.get().as_bytes();
                let order = export::ItemOrder {
                    sort: (owners.len() as u64).to_be_bytes().to_vec(),
                    newest_at: steps.entry(owner).or_default().add(raw),
                    replace: None,
                };
                owners.push_back(owner);
                sink.push(range, order, raw)
            },
        )?;
        for object in objects {
            let steps = steps.remove(&object.start).unwrap_or_default();
            self.trajectories.insert(
                object.start,
                Trajectory {
                    range: (object.start, object.end),
                    parent: object.parent,
                    fields: object.fields,
                    steps: steps.hash,
                    started: steps.started,
                    delegated: steps.delegated,
                    session: Err("not named yet"),
                },
            );
        }
        self.name();
        Ok(stats)
    }

    fn begin(&mut self, length: u64, _: Option<&[u8]>) -> Result<Option<ParseStep>, String> {
        let mut records = Records::default();
        let mut output = Output::default();
        for trajectory in self.trajectories.values() {
            records.fields("trajectory", &trajectory.fields, &TRAJECTORY);
            let id = match &trajectory.session {
                Ok(id) => id,
                Err(reason) => {
                    records.record("trajectory", &RecordOutcome::unreadable(*reason));
                    continue;
                }
            };
            self.state(trajectory, id, &mut output);
            records.record("trajectory", &RecordOutcome::Used);
        }
        Ok(Some(ParseStep::whole(
            output,
            records.finish().map_err(|error| error.to_string())?,
            length,
        )))
    }

    fn item(
        &mut self,
        bytes: &[u8],
        sink: &mut Sink<'_>,
        state: &mut dyn ExportState,
    ) -> Result<(), String> {
        let owner = self
            .owners
            .pop_front()
            .ok_or("a step without its trajectory")?;
        let trajectory = &self.trajectories[&owner];
        let session = match &trajectory.session {
            Ok(session) => session,
            Err(reason) => {
                sink.records
                    .record("step", &RecordOutcome::unreadable(*reason));
                return Ok(());
            }
        };
        let step: Json = serde_json::from_slice(bytes).map_err(|error| error.to_string())?;
        sink.records.fields("step", &step, &STEP);
        let role = match step.str("source") {
            Some("user") => Role::User,
            Some("system") => Role::System,
            Some("agent") => Role::Assistant,
            _ => {
                sink.records.record(
                    "step",
                    &RecordOutcome::unreadable("a step from neither system, user nor agent"),
                );
                return Ok(());
            }
        };
        let (blocks, limits) = step::blocks(&step, action);
        let (results, said): (Vec<_>, Vec<_>) = blocks
            .into_iter()
            .partition(|block| matches!(block, Block::ToolResult { .. }));
        let at = step.get("timestamp").and_then(rfc3339);
        let mut parent = state.last_message(session)?;
        let mut last = None;
        for (role, mut blocks, answers) in [(role, said, false), (Role::User, results, true)] {
            if answers && blocks.is_empty() {
                continue;
            }
            let position = sink.source().start;
            let id = content_ids::named_blocks(session, role, &mut blocks, position)
                .ok_or("a step whose message cannot be named")?;
            let mut message = Message::new(id.clone(), session.clone(), role, at);
            message.parent = parent.replace(id.clone());
            message.blocks = blocks;
            if answers {
                message.prompt_kind = Some(PromptKind::Harness);
            } else {
                describe(&mut message, &step, &trajectory.fields);
            }
            sink.push_message(IdKind::Content, message);
            last = Some(id);
        }
        if let Some(last) = last {
            state.set_last_message(session, &last)?;
        }
        if !limits.is_empty() {
            sink.push_event(Event::new(
                Some(session.clone()),
                "atif_step_diagnostic",
                at,
                serde_json::json!({ "step_id": step.get("step_id"), "reasons": limits }),
            ));
        }
        sink.records.record("step", &RecordOutcome::Used);
        Ok(())
    }
}

impl Atif {
    /// Names every trajectory. A parent starts before what it embeds, so its
    /// name is known by the time an embedded trajectory needs it.
    fn name(&mut self) {
        let mut named = BTreeSet::new();
        let starts: Vec<u64> = self.trajectories.keys().copied().collect();
        for start in starts {
            let trajectory = &self.trajectories[&start];
            let parent = trajectory
                .parent
                .and_then(|parent| self.trajectories.get(&parent));
            let session = trajectory.native(parent).and_then(|native| {
                let id = session_id(ORIGIN, &native).ok_or("an unusable trajectory ID")?;
                if named.insert(native) {
                    Ok(id)
                } else {
                    Err("two embedded trajectories share a trajectory_id")
                }
            });
            self.trajectories
                .get_mut(&start)
                .expect("the trajectory was just read")
                .session = session;
        }
    }

    fn state(&self, trajectory: &Trajectory, id: &SessionId, output: &mut Output) {
        let parent = trajectory
            .parent
            .and_then(|parent| self.trajectories.get(&parent));
        let kind = if parent.is_some() {
            SessionKind::Subagent
        } else {
            SessionKind::Main
        };
        let mut session = Session::new(id.clone(), kind);
        session.tool_version = trajectory.fields["agent"]
            .text("version")
            .map(str::to_owned);
        if let Some(at) = trajectory.started {
            session.offer_start(at);
        }
        output.sessions.push(session);
        if let Some((parent, Ok(above))) = parent.map(|parent| (parent, &parent.session)) {
            let own = trajectory.fields.text("trajectory_id").unwrap_or_default();
            let mut link = Link::new(
                LinkKind::Spawn,
                above.clone(),
                id.clone(),
                "subagent_trajectories",
            );
            link.call_id = parent.delegated.get(own).cloned().flatten();
            output.links.push(link);
        }
        let mut stated = trajectory.fields.clone();
        if let Some(fields) = stated.as_object_mut() {
            fields.retain(|name, value| STATED.contains(&name.as_str()) && !value.is_null());
        }
        output.push_event(Event {
            range: Some(trajectory.range),
            ..Event::new(
                Some(id.clone()),
                "atif_trajectory",
                trajectory.started,
                stated,
            )
        });
    }
}

impl Trajectory {
    fn native(&self, parent: Option<&Trajectory>) -> Result<String, &'static str> {
        let minor = self
            .fields
            .str("schema_version")
            .and_then(|version| version.strip_prefix("ATIF-v1."))
            .and_then(|minor| minor.parse::<u32>().ok());
        if minor.is_none_or(|minor| minor > NEWEST_MINOR) {
            return Err("an ATIF version this reader does not know; the file is kept");
        }
        if !self.fields.get("agent").is_some_and(Json::is_object) {
            return Err("an ATIF trajectory without its agent");
        }
        let own = self.fields.text("trajectory_id");
        if self.parent.is_some() {
            let parent = parent
                .and_then(|parent| parent.session.as_ref().ok())
                .ok_or("embedded in a trajectory that could not be read")?;
            let own = own.ok_or("an embedded ATIF trajectory without a trajectory_id")?;
            return Ok(format!("{}/{own}", parent.native().as_str()));
        }
        Ok(match own.or_else(|| self.fields.text("session_id")) {
            Some(id) => id.to_owned(),
            None => format!("~{}", &self.steps.finalize().to_hex()[..16]),
        })
    }
}

/// What a step says of its message beyond the content.
fn describe(message: &mut Message, step: &Json, trajectory: &Json) {
    message.attrs = attributes(step, &STEP);
    message.attrs.retain(|_, value| !value.is_null());
    if message.role != Role::Assistant {
        return;
    }
    // A step without a model call is the harness's own dispatch.
    if step.u64("llm_call_count") == Some(0) {
        message.prompt_kind = Some(PromptKind::Harness);
        return;
    }
    message.model = step
        .text("model_name")
        .or_else(|| trajectory["agent"].text("model_name"))
        .map(str::to_owned);
    message.production.effort = match step.get("reasoning_effort") {
        Some(Json::String(effort)) => Some(effort.clone()),
        Some(Json::Number(effort)) => Some(effort.to_string()),
        _ => None,
    };
    // A copied step's tokens were spent in the trajectory it comes from.
    if step.bool("is_copied_context") == Some(true) {
        return;
    }
    let Some(metrics) = step.get("metrics") else {
        return;
    };
    let prompt = metrics.u64("prompt_tokens");
    let cached = metrics.u64("cached_tokens");
    message.usage = Usage {
        input: Usage::uncached_input(prompt, cached),
        input_including_cache: prompt,
        cached_input: cached,
        output: metrics.u64("completion_tokens"),
        ..Usage::default()
    };
    message.reported_cost_usd = metrics.get("cost_usd").and_then(Json::as_number).cloned();
}

/// What a tool does, by the names the harnesses that write ATIF give theirs.
fn action(tool: &str) -> ToolAction {
    let shared = match tool {
        "bash" | "bash_command" | "execute_bash" | "run_shell_command" => ToolAction::Shell,
        "str_replace_editor" | "str_replace_based_edit_tool" => ToolAction::FileEdit,
        "execute_ipython_cell" => ToolAction::Code,
        _ => crate::claude_code::blocks::action(tool),
    };
    [crate::codex::action, crate::hermes::action]
        .into_iter()
        .fold(shared, |known, named| match known {
            ToolAction::Other => named(tool),
            known => known,
        })
}

#[cfg(test)]
mod tests;
