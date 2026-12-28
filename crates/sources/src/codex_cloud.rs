//! Codex Cloud tasks from ChatGPT's codex.json. Task and turn IDs are the
//! provider's task_e_ namespace, separate from local Codex rollouts.
use crate::RecordOutcome;
use crate::document::{Sink, message_id, session_id};
use crate::export::{ExportParser, ExportState};
use crate::fields::{ExpectedType as T, Fields, KnownKinds, Rule};
use crate::parse::Parse;
use polylogue_model::JsonExt;
use polylogue_model::{
    Block, Event, Json, Message, PromptKind, Role, Session, SessionKind, TitleSource,
};
use std::path::Path;

/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("codex-cloud", 2);

pub const ORIGIN: &str = "codex-cloud";

/// Read whole, a task (one object, or an array's first) has its `id` and
/// its `turns`, and no conversation `mapping`.
pub fn recognize(path: &Path, head: &crate::document::Head<'_>) -> bool {
    use crate::document::{Kind, ShapeKey};
    path.file_name().is_some_and(|name| name == EXPORT)
        && matches!(head.top(), Some(Kind::Array | Kind::Object))
        && (head.shape.is_none()
            || (head.holds(ShapeKey::Id, Kind::String)
                && head.holds(ShapeKey::Turns, Kind::Array)
                && !head.has(ShapeKey::Mapping)))
}

/// The file a ChatGPT export keeps Codex Cloud tasks in.
pub(crate) const EXPORT: &str = "codex.json";
pub fn open(_: &Path) -> Option<Parse> {
    Some(Parse::Export(Box::new(Cloud)))
}
pub(crate) struct Cloud;

const ITEM_FACT: &str = "the item's block";
const ITEM_FILES: &str = "the item's block states its size; the value stays in the stored bytes";

/// What an item states beside `content`: the pull request or review comment
/// a run was given, and the pull request it wrote.
const ITEM_FACTS: [&str; 9] = [
    "title",
    "body",
    "base_ref",
    "head_ref",
    "path",
    "side",
    "line",
    "pr_title",
    "pr_message",
];
/// The changes and file bodies of an item.
const ITEM_BODIES: [&str; 3] = ["output_diff", "pre_apply_patch", "files"];

static FIELDS: Fields = Fields::new(
    "task",
    &[
        ("id", Rule::Read(T::String)),
        ("title", Rule::Read(T::String)),
        ("archived", Rule::Kept("task archive state")),
        ("turns", Rule::Read(T::Array)),
        ("turns[]", Rule::Read(T::Object)),
        ("turns[].id", Rule::Read(T::String)),
        ("turns[].role", Rule::Read(T::String)),
        ("turns[].previous_turn_id", Rule::Read(T::String)),
        (
            "turns[].custom_instructions",
            Rule::ReadWhole("instructions supplied to the cloud run"),
        ),
        (
            "turns[].branch",
            Rule::ReadWhole("Codex Cloud run metadata"),
        ),
        (
            "turns[].branch_name",
            Rule::ReadWhole("Codex Cloud run metadata"),
        ),
        (
            "turns[].external_pull_request_id",
            Rule::ReadWhole("Codex Cloud pull request reference"),
        ),
        (
            "turns[].pull_request_status",
            Rule::ReadWhole("Codex Cloud run metadata"),
        ),
        (
            "turns[].turn_status",
            Rule::ReadWhole("Codex Cloud run metadata"),
        ),
        ("turns[].input_items", Rule::Read(T::Array)),
        ("turns[].input_items[]", Rule::Read(T::Object)),
        ("turns[].input_items[].type", Rule::Read(T::String)),
        ("turns[].input_items[].role", Rule::Read(T::String)),
        ("turns[].input_items[].content", Rule::Read(T::Array)),
        ("turns[].input_items[].content[]", Rule::Read(T::Object)),
        (
            "turns[].input_items[].content[].content_type",
            Rule::Read(T::String),
        ),
        (
            "turns[].input_items[].content[].text",
            Rule::Read(T::String),
        ),
        ("turns[].input_items[].title", Rule::ReadWhole(ITEM_FACT)),
        ("turns[].input_items[].body", Rule::ReadWhole(ITEM_FACT)),
        ("turns[].input_items[].base_ref", Rule::ReadWhole(ITEM_FACT)),
        ("turns[].input_items[].head_ref", Rule::ReadWhole(ITEM_FACT)),
        ("turns[].input_items[].path", Rule::ReadWhole(ITEM_FACT)),
        ("turns[].input_items[].side", Rule::ReadWhole(ITEM_FACT)),
        ("turns[].input_items[].line", Rule::ReadWhole(ITEM_FACT)),
        ("turns[].output_items", Rule::Read(T::Array)),
        ("turns[].output_items[]", Rule::Read(T::Object)),
        ("turns[].output_items[].type", Rule::Read(T::String)),
        ("turns[].output_items[].role", Rule::Read(T::String)),
        ("turns[].output_items[].content", Rule::Read(T::Array)),
        ("turns[].output_items[].content[]", Rule::Read(T::Object)),
        (
            "turns[].output_items[].pr_title",
            Rule::ReadWhole(ITEM_FACT),
        ),
        (
            "turns[].output_items[].pr_message",
            Rule::ReadWhole(ITEM_FACT),
        ),
        (
            "turns[].output_items[].output_diff",
            Rule::ReadWhole(ITEM_FILES),
        ),
        (
            "turns[].output_items[].pre_apply_patch",
            Rule::ReadWhole(ITEM_FILES),
        ),
        ("turns[].output_items[].files", Rule::ReadWhole(ITEM_FILES)),
        (
            "turns[].output_items[].content[].content_type",
            Rule::Read(T::String),
        ),
        (
            "turns[].output_items[].content[].text",
            Rule::Read(T::String),
        ),
        (
            "turns[].output_items[].content[].path",
            Rule::Read(T::String),
        ),
        (
            "turns[].output_items[].content[].line_range_start",
            Rule::Read(T::Number),
        ),
        (
            "turns[].output_items[].content[].line_range_end",
            Rule::Read(T::Number),
        ),
    ],
)
.shape(
    &[],
    &[
        KnownKinds {
            path: "turns[].role",
            values: &["user", "assistant"],
        },
        KnownKinds {
            path: "turns[].output_items[].content[].content_type",
            values: &["text", "repo_file_citation"],
        },
        KnownKinds {
            path: "turns[].input_items[].content[].content_type",
            values: &["text"],
        },
    ],
);

pub(crate) fn task_shape(task: &Json) -> bool {
    task.get("mapping").is_none()
        && task.text("id").is_some_and(|id| id.starts_with("task_e_"))
        && task.array("turns").is_some_and(|turns| {
            !turns.is_empty()
                && turns.iter().all(|turn| {
                    turn.text("id").is_some()
                        && matches!(turn.text("role"), Some("user" | "assistant"))
                })
        })
}

impl ExportParser for Cloud {
    fn scan(
        &mut self,
        _input: &str,
        reader: &mut dyn crate::export::Input,
        items: &mut dyn crate::export::ItemSink,
    ) -> Result<crate::export::ScanStats, crate::export::ScanError> {
        crate::export::scan_array_or_object(reader, |range, raw| {
            items.push(range, Default::default(), raw.get().as_bytes())
        })
    }

    fn item(
        &mut self,
        bytes: &[u8],
        sink: &mut Sink<'_>,
        _: &mut dyn ExportState,
    ) -> Result<(), String> {
        let value: Json = serde_json::from_slice(bytes).map_err(|error| error.to_string())?;
        if !task_shape(&value) {
            sink.records
                .record("task", &RecordOutcome::unreadable("not a Codex Cloud task"));
            return Ok(());
        }
        task(&value, sink)
    }
}

/// The rows of one task, whose shape [`task_shape`] has accepted: from an
/// export, or from a browser capture's provider JSON.
pub(crate) fn task(task: &Json, sink: &mut Sink<'_>) -> Result<(), String> {
    sink.records.fields("task", task, &FIELDS);
    let native = task.text("id").expect("validated task ID");
    let Some(sid) = session_id(ORIGIN, native) else {
        sink.records
            .record("task", &RecordOutcome::unreadable("unusable task ID"));
        return Ok(());
    };
    let mut session = Session::new(sid.clone(), SessionKind::Main);
    if let Some(title) = task.text("title") {
        session.offer_title(title, TitleSource::Generated);
    }
    for turn in task["turns"].as_array().expect("validated turns") {
        let role = if turn["role"] == "user" {
            Role::User
        } else {
            Role::Assistant
        };
        let id = message_id(ORIGIN, turn.text("id").expect("validated turn ID"))
            .ok_or("unusable turn ID")?;
        let parent = turn
            .text("previous_turn_id")
            .and_then(|id| message_id(ORIGIN, id));
        let (own, other) = if role == Role::User {
            ("input_items", "output_items")
        } else {
            ("output_items", "input_items")
        };
        let mut blocks = Vec::new();
        for item in turn.array(own).into_iter().flatten() {
            item_blocks(item, turn.str("role"), own, &mut blocks);
        }
        if let Some(instructions) = turn.text("custom_instructions") {
            session.instructions = Some(instructions.into());
        }
        if let Some(branch) = turn.text("branch").or_else(|| turn.text("branch_name")) {
            session.git_branch = Some(branch.into());
        }
        let mut attrs = turn.as_object().cloned().unwrap_or_default();
        for field in ["id", "role", "previous_turn_id", own] {
            attrs.remove(field);
        }
        // Items of the other direction are not what this turn says.
        if let Some(items) = attrs.get_mut(other) {
            *items = size(items);
        }
        if let Some(Json::String(value)) = attrs.get("external_pull_request_id")
            && matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "none" | "null" | ""
            )
        {
            attrs.remove("external_pull_request_id");
        }
        sink.push_message(
            polylogue_model::IdKind::Native,
            Message {
                parent,
                prompt_kind: (role == Role::User).then_some(PromptKind::Prose),
                blocks,
                attrs,
                ..Message::new(id, sid.clone(), role, None)
            },
        );
    }
    let mut metadata = task.as_object().cloned().unwrap_or_default();
    for field in ["id", "title", "turns"] {
        metadata.remove(field);
    }
    if !metadata.is_empty() {
        sink.push_event(Event::new(
            Some(sid.clone()),
            "codex_cloud_task",
            None,
            Json::Object(metadata),
        ));
    }
    sink.out.sessions.push(session);
    sink.records.record("task", &RecordOutcome::Used);
    Ok(())
}

/// The blocks of one item, in its order: its content parts, then what it
/// states beside them. Only the turn's own text is prose. A pull request's
/// or a review comment's text is not the prompt, and one the run wrote is not
/// its answer, so those are facts of an [`Block::Other`].
fn item_blocks(item: &Json, turn_role: Option<&str>, field: &str, blocks: &mut Vec<Block>) {
    let speaker = item
        .text("role")
        .filter(|role| turn_role.is_some_and(|turn| turn != *role));
    let content = item.array("content");
    for part in content.into_iter().flatten() {
        let kind = part.text("content_type");
        blocks.push(match (kind, part.str("text")) {
            (Some("text"), Some(text)) if speaker.is_none() => Block::Text { text: text.into() },
            _ => {
                let mut data = part.clone();
                if let (Some(speaker), Some(data)) = (speaker, data.as_object_mut()) {
                    data.insert("role".into(), speaker.into());
                }
                Block::Other {
                    type_name: kind.unwrap_or("cloud_content").into(),
                    data,
                }
            }
        });
    }
    let stated = |name: &str| item.get(name).filter(|value| !value.is_null());
    let mut data = serde_json::Map::new();
    for name in ITEM_FACTS {
        if let Some(value) = stated(name) {
            let value = if value.is_array() || value.is_object() {
                size(value)
            } else {
                value.clone()
            };
            data.insert(name.into(), value);
        }
    }
    for name in ITEM_BODIES {
        if let Some(value) = stated(name) {
            data.insert(name.into(), size(value));
        }
    }
    if content.is_none()
        && let Some(value) = stated("content")
    {
        data.insert("content".into(), size(value));
    }
    // An item without content leaves a block even when it states nothing
    // this reader knows.
    if data.is_empty() && content.is_some() {
        return;
    }
    if let Some(speaker) = speaker {
        data.insert("role".into(), speaker.into());
    }
    blocks.push(Block::Other {
        type_name: item
            .text("type")
            .filter(|kind| *kind != "message")
            .unwrap_or(if field == "input_items" {
                "cloud_input_item"
            } else {
                "cloud_output_item"
            })
            .into(),
        data: Json::Object(data),
    });
}

/// How much a value holds, for one left in the stored bytes.
fn size(value: &Json) -> Json {
    match value {
        Json::String(text) => serde_json::json!({ "characters": text.chars().count() }),
        Json::Array(items) => serde_json::json!({ "items": items.len() }),
        Json::Object(fields) => serde_json::json!({ "fields": fields.len() }),
        scalar => scalar.clone(),
    }
}

#[cfg(test)]
mod tests;
