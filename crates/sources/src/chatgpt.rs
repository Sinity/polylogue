//! ChatGPT conversations: the export's `conversations.json` (newer exports
//! shard it as `conversations-NNN.json`), and the same conversation JSON a
//! browser capture carries (see `browser_capture`).
//!
//! A conversation is a tree (`mapping`): an edited prompt or a regenerated
//! answer is a sibling branch. Every branch is kept, each message pointing
//! at its parent; `current_node` names the leaf the operator last saw and
//! becomes an `active_leaf` event. Messages are ordered by their creation
//! time, then by their place in the tree (a walk through `children`).
//!
//! Tool use is spread over messages: an assistant message addressed to a
//! tool (`recipient` other than `all`) is the call; the `role: tool`
//! messages after it are its results. Later results of one call hang off
//! the earlier result, so a result's call is found by skipping tool
//! ancestors. Images and files the export stores
//! separately are referred to by their asset pointer and file ID.

use crate::document::first_byte;
use polylogue_model::JsonExt;
/// The part of the parsers this module versions: raise its number when a
/// change here changes the rows a parser yields.
pub const PART: crate::origin::ParserPart = crate::origin::ParserPart::new("chatgpt", 12);
pub const EXPORT_PART: crate::origin::ParserPart =
    crate::origin::ParserPart::new("chatgpt-export", 3);
pub(crate) const EXPORT_CHANGE: crate::origin::NarrowChange = crate::origin::NarrowChange {
    part: EXPORT_PART,
    from: &[2],
    retry_unreadable: true,
    prompt: None,
    fields: &[],
};

use crate::fields::ExpectedType as T;
pub mod assets;
pub mod library;

use crate::RecordOutcome;
use crate::document::{Sink, message_id, session_id, time_of};
use crate::fields::{Fields, Rule};
use crate::parse::Parse;
use polylogue_model::{
    Attachment, AttachmentDirection, Block, CopyMode, CopyObservation, CopyRun, ErrorReason, Event,
    Json, Link, LinkKind, Message, PromptKind, Role, Session, SessionKind, TitleSource, ToolAction,
    ToolOutcome, UnknownReason,
};
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub const ORIGIN: &str = "chatgpt";

/// `conversations.json` or a shard `conversations-NNN.json`, holding an
/// array of ChatGPT conversations. claude.ai's export uses the same name;
/// its conversations start with `uuid`, ChatGPT's never do.
///
/// One conversation alone, in the conversation API's shape (`mapping`,
/// `current_node`, `conversation_id`), is recognized whatever the file is
/// named, once the whole document is read.
pub fn recognize(path: &Path, head: &crate::document::Head<'_>) -> bool {
    use crate::document::{Kind, ShapeKey};
    if head.shape.is_some()
        && (head.holds(ShapeKey::Mapping, Kind::Object)
            || (head.holds(ShapeKey::AllMappingNodes, Kind::Array)
                && head.holds(ShapeKey::AllMessages, Kind::Array)))
        && head.has(ShapeKey::CurrentNode)
        && head.holds(ShapeKey::ConversationId, Kind::String)
    {
        return true;
    }
    let head = head.bytes;
    let named = path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(crate::origin::conversations_name);
    if !named || first_byte(head) != Some(b'[') {
        return false;
    }
    match crate::document::first_key(head) {
        Some(key) => CONVERSATION_KEYS.contains(&key),
        // An empty array, or a first key past the bytes read.
        None => true,
    }
}

/// Keys a ChatGPT conversation object starts with, across export versions.
const CONVERSATION_KEYS: &[&str] = &[
    "title",
    "conversation_id",
    "id",
    "create_time",
    "update_time",
    "mapping",
    "current_node",
    "gizmo_id",
    "conversation_template_id",
];

pub fn open(_: &Path) -> Option<Parse> {
    Some(Parse::Export(Box::new(Export)))
}

/// The export's conversation array.
pub struct Export;

fn activity_at(raw: &[u8]) -> Option<i64> {
    // The conversation's update or create time, else the newest
    // time of a message in its mapping, as the messages read it.
    #[derive(serde::Deserialize)]
    struct Timed {
        create_time: Option<Json>,
    }
    #[derive(serde::Deserialize)]
    struct Node {
        message: Option<Timed>,
    }
    #[derive(serde::Deserialize)]
    struct Header {
        update_time: Option<Json>,
        create_time: Option<Json>,
        #[serde(default)]
        mapping: std::collections::HashMap<String, Node>,
        #[serde(default)]
        all_messages: Vec<Timed>,
    }
    let header = serde_json::from_slice::<Header>(raw).ok()?;
    let at = header
        .update_time
        .as_ref()
        .and_then(crate::time::epoch_seconds);
    at.or_else(|| {
        header
            .create_time
            .as_ref()
            .and_then(crate::time::epoch_seconds)
    })
    .map(crate::time::SourceTime::unix_ms)
    .or_else(|| {
        header
            .mapping
            .values()
            .filter_map(|node| node.message.as_ref()?.create_time.as_ref())
            .chain(
                header
                    .all_messages
                    .iter()
                    .filter_map(|m| m.create_time.as_ref()),
            )
            .filter_map(time_of)
            .map(crate::time::SourceTime::unix_ms)
            .max()
    })
}

fn order_key(raw: &serde_json::value::RawValue) -> Vec<u8> {
    #[derive(serde::Deserialize)]
    struct Header {
        create_time: Option<Json>,
    }
    // Unrelated fields deserialize as IgnoredAny, including the mapping.
    let time = serde_json::from_str::<Header>(raw.get())
        .ok()
        .and_then(|h| h.create_time)
        .and_then(|v| v.as_f64());
    crate::export::number_order(time)
}

impl crate::export::ExportParser for Export {
    fn scan(
        &mut self,
        _: &str,
        reader: &mut dyn crate::export::Input,
        item: &mut dyn crate::export::ItemSink,
    ) -> Result<crate::export::ScanStats, crate::export::ScanError> {
        crate::export::scan_array_or_object(reader, |range, raw| {
            item.push(
                range,
                crate::export::ItemOrder {
                    sort: order_key(raw),
                    newest_at: activity_at(raw.get().as_bytes()),
                    replace: None,
                },
                raw.get().as_bytes(),
            )
        })
    }

    fn item(
        &mut self,
        bytes: &[u8],
        sink: &mut Sink<'_>,
        first_sessions: &mut dyn crate::export::ExportState,
    ) -> Result<(), String> {
        let mut value: Json = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        if value.get("mapping").is_none()
            && value.get("all_mapping_nodes").is_some()
            && native_mapping(&mut value).is_none()
        {
            sink.records.record(
                "conversation",
                &RecordOutcome::unreadable("incomplete or inconsistent native export"),
            );
            return Ok(());
        }
        conversation_with_sessions(&value, sink, Some(first_sessions))
    }
}

/// The v2 transcript and the node previews are lossy projections. Join
/// the native messages to their nodes once, including inactive branches.
fn native_mapping(value: &mut Json) -> Option<()> {
    #[derive(serde::Deserialize)]
    struct Node {
        node_id: String,
        parent_node_id: Option<String>,
        provider_id: Option<String>,
        has_message: bool,
    }

    if value.text("schema")? != "sinnix-chatgpt-conversation-v2"
        || value.text("fidelity")? != "native"
        || value["provenance"].text("source")? != "chatgpt_backend_api"
        || value["provenance"]["complete"] != true
    {
        return None;
    }
    let obj = value.as_object_mut()?;
    obj.remove("messages");
    let nodes: Vec<Node> = serde_json::from_value(obj.remove("all_mapping_nodes")?).ok()?;
    let Json::Array(messages) = obj.remove("all_messages")? else {
        return None;
    };
    if obj.get("mapping_node_count")?.as_u64()? != nodes.len() as u64
        || obj.get("all_message_count")?.as_u64()? != messages.len() as u64
    {
        return None;
    }

    let mut by_node = HashMap::new();
    for mut message in messages {
        let fields = message.as_object_mut()?;
        let id = fields.remove("node_id")?;
        let children = fields.remove("children_node_ids")?;
        children.as_array()?;
        let parent = fields.remove("parent_node_id")?;
        let provider = fields.remove("provider_id")?;
        if provider.as_str()?.is_empty() {
            return None;
        }
        fields.insert("id".into(), provider);
        if by_node
            .insert(id.as_str()?.to_owned(), (parent, children, message))
            .is_some()
        {
            return None;
        }
    }

    let mut mapping = serde_json::Map::new();
    for node in nodes {
        let id = node.node_id;
        let mut entry = serde_json::json!({"id": id, "parent": node.parent_node_id});
        if node.has_message {
            let (parent, children, message) = by_node.remove(&id)?;
            if entry["parent"] != parent
                || message["id"].as_str()? != node.provider_id.as_deref().unwrap_or(&id)
            {
                return None;
            }
            entry["children"] = children;
            entry["message"] = message;
        }
        if id.is_empty() || mapping.insert(id, entry).is_some() {
            return None;
        }
    }
    if !by_node.is_empty()
        || mapping.iter().any(|(id, node)| {
            node["parent"]
                .as_str()
                .is_some_and(|parent| !mapping.contains_key(parent))
                || node.array("children").is_some_and(|children| {
                    children.iter().any(|child| {
                        child
                            .as_str()
                            .and_then(|key| mapping.get(key))
                            .and_then(|entry| entry["parent"].as_str())
                            != Some(id.as_str())
                    })
                })
        })
    {
        return None;
    }
    let current = obj.get("current_node")?;
    if !current.is_null() && !mapping.contains_key(current.as_str()?) {
        return None;
    }
    obj.insert("mapping".into(), Json::Object(mapping));
    Some(())
}

/// A mapping node's own fields.
static NODE_FIELDS: Fields = Fields::new(
    "node",
    &[
        ("id", Rule::Read(T::String)),
        ("message", Rule::Read(T::Object)),
        ("parent", Rule::Read(T::String)),
        (
            "children",
            Rule::Excluded("the parent links carry the same tree"),
        ),
    ],
);

/// A message's fields. `metadata` holds dozens of provider keys (search
/// results, citations, task state); it is kept whole in the stored export
/// and read where it says something about the message (model, finish,
/// attachments, hidden prompts).
static MESSAGE_FIELDS: Fields = Fields::new(
    "message",
    &[
        ("id", Rule::Read(T::String)),
        ("author", Rule::Read(T::Object)),
        ("author.role", Rule::Read(T::String)),
        ("author.name", Rule::Read(T::String)),
        ("author.metadata", Rule::Kept("tool display details")),
        ("create_time", Rule::Read(T::StringOrNumber)),
        (
            "update_time",
            Rule::Excluded("edit time; the creation time orders messages"),
        ),
        ("content", Rule::Read(T::Object)),
        ("content.content_type", Rule::Read(T::String)),
        ("content.parts[]", Rule::Read(T::StringOrObject)),
        ("content.parts[].content_type", Rule::Read(T::String)),
        ("content.parts[].asset_pointer", Rule::Read(T::String)),
        ("content.parts[].mime_type", Rule::Read(T::String)),
        ("content.parts[].size_bytes", Rule::Read(T::Number)),
        ("content.parts[].text", Rule::Read(T::String)),
        ("content.text", Rule::Read(T::String)),
        ("content.content", Rule::Read(T::String)),
        ("content.screenshot", Rule::Read(T::Object)),
        ("content.screenshot.asset_pointer", Rule::Read(T::String)),
        ("content.screenshot.mime_type", Rule::Read(T::String)),
        ("content.screenshot.size_bytes", Rule::Read(T::Number)),
        ("content.url", Rule::Read(T::String)),
        ("content.title", Rule::Read(T::String)),
        ("content.domain", Rule::Read(T::String)),
        ("content.snippet", Rule::Read(T::String)),
        ("content.result", Rule::Read(T::String)),
        ("content.tether_id", Rule::Read(T::StringOrNumber)),
        ("content.ref_id", Rule::Read(T::String)),
        ("content.language", Rule::Read(T::String)),
        ("content.thoughts", Rule::Read(T::Array)),
        ("content.thoughts[].summary", Rule::Read(T::String)),
        ("content.thoughts[].content", Rule::Read(T::String)),
        ("content.model_set_context", Rule::Read(T::String)),
        ("content.user_profile", Rule::Read(T::String)),
        ("content.user_instructions", Rule::Read(T::String)),
        ("status", Rule::Read(T::String)),
        (
            "end_turn",
            Rule::Excluded("turn boundaries follow from the roles"),
        ),
        ("weight", Rule::Kept("message attrs weight")),
        ("metadata", Rule::Kept("provider metadata in message attrs")),
        ("metadata.async_task_id", Rule::Read(T::String)),
        ("metadata.async_task_title", Rule::Read(T::String)),
        ("metadata.async_task_type", Rule::Read(T::String)),
        (
            "metadata.async_task_original_message_id",
            Rule::Read(T::String),
        ),
        ("metadata.async_task_conversation_id", Rule::Read(T::String)),
        ("metadata.async_task_created_at", Rule::Read(T::String)),
        (
            "metadata.is_async_task_result_message",
            Rule::Read(T::Boolean),
        ),
        ("recipient", Rule::Read(T::String)),
        ("channel", Rule::Kept("message attrs channel")),
    ],
)
.shape(
    &[],
    &[
        crate::fields::KnownKinds {
            path: "author.role",
            values: &["user", "assistant", "system", "tool"],
        },
        crate::fields::KnownKinds {
            path: "content.content_type",
            values: &[
                "text",
                "multimodal_text",
                "thoughts",
                "reasoning_recap",
                "user_editable_context",
                "code",
                "execution_output",
                "tether_quote",
                "tether_browsing_display",
                "sonic_webpage",
            ],
        },
    ],
);

static CONVERSATION_FIELDS: Fields = Fields::new(
    "conversation",
    &[
        ("", Rule::Kept("conversation settings event")),
        ("id", Rule::Read(T::String)),
        ("conversation_id", Rule::Read(T::String)),
        ("title", Rule::Read(T::String)),
        ("gizmo_id", Rule::Read(T::String)),
        ("conversation_template_id", Rule::Read(T::String)),
        ("create_time", Rule::Read(T::StringOrNumber)),
        ("update_time", Rule::Read(T::StringOrNumber)),
        ("mapping", Rule::Read(T::Object)),
    ],
);

/// One conversation object: its session, messages and events. Shared by
/// the export and by browser captures of the same conversation, so both
/// arrivals produce the same IDs and unite.
pub(crate) fn conversation(conv: &Json, sink: &mut Sink<'_>) {
    // A browser frame contains one conversation. Only a package can
    // provide evidence of a copy from a different session.
    conversation_with_sessions(conv, sink, None).expect("no export state in a capture");
}

fn conversation_with_sessions(
    conv: &Json,
    sink: &mut Sink<'_>,
    mut first_sessions: Option<&mut dyn crate::export::ExportState>,
) -> Result<(), String> {
    let Some(obj) = conv.as_object() else {
        sink.records
            .record("conversation", &RecordOutcome::unreadable("not an object"));
        return Ok(());
    };
    if obj.is_empty() {
        sink.records.record(
            "conversation",
            &RecordOutcome::skipped("empty object in the export"),
        );
        return Ok(());
    }
    let Some(native) = conv.text("conversation_id").or_else(|| conv.text("id")) else {
        sink.records.record(
            "conversation",
            &RecordOutcome::unreadable("no conversation ID"),
        );
        return Ok(());
    };
    let Some(sid) = session_id(ORIGIN, native) else {
        sink.records.record(
            "conversation",
            &RecordOutcome::unreadable("unusable conversation ID"),
        );
        return Ok(());
    };
    let Some(mapping) = conv.object("mapping") else {
        sink.records
            .record("conversation", &RecordOutcome::unreadable("no mapping"));
        return Ok(());
    };

    let mut session = Session::new(sid.clone(), SessionKind::Main);
    if let Some(title) = conv.text("title") {
        session.offer_title(title, TitleSource::Generated);
    }
    if let Some(at) = conv.get("create_time").and_then(time_of) {
        session.offer_start(at);
    }
    sink.out.sessions.push(session);
    sink.records.record("conversation", &RecordOutcome::Used);

    // The conversation's own settings (custom GPT, archive and star state,
    // memory scope) are kept whole as one event.
    let settings: serde_json::Map<String, Json> = obj
        .iter()
        .filter(|(k, _)| k.as_str() != "mapping")
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    for (kind, data) in [
        ("conversation_settings", Json::Object(settings)),
        ("conversation_facts", conversation_facts(conv, native)),
    ] {
        sink.push_event(Event::new(
            Some(sid.clone()),
            kind,
            conv.get("update_time").and_then(time_of),
            data,
        ));
    }

    sink.records.fields(
        "conversation",
        &crate::fields::header(conv, &["mapping"]),
        &CONVERSATION_FIELDS,
    );
    let tree = Tree::new(mapping);
    let default_model = conv.text("default_model_slug");
    let mut rows = Vec::new();
    for (index, (node_id, node)) in tree.walk().into_iter().enumerate() {
        sink.records.fields(
            "node",
            &crate::fields::header(node, &["message"]),
            &NODE_FIELDS,
        );
        let Some(msg) = node.get("message").filter(|m| !m.is_null()) else {
            continue; // The root and other empty nodes hold no record.
        };
        let kind = message_kind(msg);
        sink.records.fields(kind, msg, &MESSAGE_FIELDS);
        let m = match message(&sid, node_id, msg, &tree, default_model) {
            Ok(m) => m,
            Err(outcome) => {
                sink.records.record(kind, &outcome);
                continue;
            }
        };
        if let Some(answer) = tree.streamed_tail_of(node_id, msg, &m.blocks) {
            // The node stands for the answer whose end it repeats, for any
            // child or leaf that names it.
            if let Some(target) = message_id(ORIGIN, answer) {
                sink.push_alias(m.id, Some(target));
            }
            sink.records.record(
                kind,
                &RecordOutcome::skipped("a hidden copy of the end of the answer before it"),
            );
            continue;
        }
        // The same parse as the stored time, so a string time
        // orders a message where it is stored.
        let time = m.at.map_or(i128::MIN, |time| time.unix_ns());
        for cited in cited_conversations(msg) {
            if cited != sid {
                sink.out.links.push(Link {
                    reason: Some(polylogue_model::ReferenceReason::Mention),
                    branch_point: Some(m.id.clone()),
                    ..Link::new(
                        LinkKind::Reference,
                        sid.clone(),
                        cited,
                        "a citation of the conversation's page",
                    )
                });
            }
        }
        rows.push((time, index, m));
        sink.records.record(kind, &RecordOutcome::Used);
    }
    // A message without a time keeps its place in the tree among its
    // neighbours: it takes the time of the message before it.
    let mut last = i128::MIN;
    for row in &mut rows {
        if row.0 == i128::MIN {
            row.0 = last;
        } else {
            last = row.0;
        }
    }
    rows.sort_by_key(|row| (row.0, row.1));
    // Retain the package's copy observations as well as every conversation's
    // statement. A copied node still has its own bytes and parent in this graph.
    let mut branch = None;
    for (position, (_, _, message)) in rows.into_iter().enumerate() {
        if let Some(state) = first_sessions.as_deref_mut()
            && let Some(first_session) =
                state.claim_native_id(message.id.native().as_str(), &sid)?
            && first_session != sid
        {
            sink.out.copies.push(CopyObservation::Member {
                run: CopyRun {
                    parent: first_session.clone(),
                    child: sid.clone(),
                    mode: CopyMode::Listed,
                    source: None,
                },
                message: message.id.clone(),
                position: [sink.source().start, position as u64],
                agreeing_blocks: None,
            });
            branch = Some((first_session, message.id.clone()));
        }
        sink.push_message(polylogue_model::IdKind::Native, message);
    }
    if let Some((parent, at)) = branch {
        sink.out.links.push(Link {
            copies_prefix: true,
            branch_point: Some(at),
            ..Link::new(
                LinkKind::Fork,
                parent,
                sid.clone(),
                "message IDs repeated from the parent conversation",
            )
        });
    }

    if let Some(leaf) = conv
        .text("current_node")
        .and_then(|n| tree.nearest_message(n))
        && let Some(id) = message_id(ORIGIN, leaf)
    {
        sink.push_event(Event {
            after: Some(id),
            ..Event::new(
                Some(sid),
                "active_leaf",
                conv.get("update_time").and_then(time_of),
                Json::Null,
            )
        });
    }
    Ok(())
}

/// The mapping as a tree of node IDs, for parents and the calls that tool results answer.
struct Tree<'a> {
    nodes: &'a serde_json::Map<String, Json>,
    repeated_names: HashMap<&'a str, String>,
}

impl<'a> Tree<'a> {
    fn new(nodes: &'a serde_json::Map<String, Json>) -> Self {
        let mut counts = HashMap::<&str, usize>::new();
        for (key, node) in nodes {
            if let Some(native) = Self::source_message_name(key, node) {
                *counts.entry(native).or_default() += 1;
            }
        }
        let repeated_names = nodes
            .iter()
            .filter_map(|(key, node)| {
                let native = Self::source_message_name(key, node)?;
                if counts[native] == 1 {
                    return None;
                }
                // The mapping key distinguishes occurrences even when a
                // provider message ID is shared by both ends of a link.
                let mut name = format!("node:{}:{native}:{key}", native.len());
                while counts.contains_key(name.as_str()) {
                    name.insert_str(0, "node:");
                }
                Some((key.as_str(), name))
            })
            .collect();
        Self {
            nodes,
            repeated_names,
        }
    }

    /// The name of the message a node holds. A message with an author role
    /// this reader does not map is refused, so like an empty node it holds
    /// none: links through it reach the nearest message above it. A message
    /// without a body still names one that another statement may hold.
    fn source_message_name(key: &'a str, node: &'a Json) -> Option<&'a str> {
        let message = node.get("message").filter(|message| !message.is_null())?;
        message
            .get("author")
            .and_then(|author| author.str("role"))
            .and_then(author_role)?;
        Some(message.text("id").unwrap_or(key))
    }

    fn parent(&self, node: &str) -> Option<&'a str> {
        self.nodes.get(node)?.str("parent")
    }

    /// Follow each root's children in their listed order. Roots, and
    /// nodes no walk reaches, follow by ID regardless of JSON key order.
    fn walk(&self) -> Vec<(&'a str, &'a Json)> {
        let mut nodes: Vec<_> = self
            .nodes
            .iter()
            .map(|(key, node)| (key.as_str(), node))
            .collect();
        nodes.sort_unstable_by_key(|&(key, _)| key);
        let mut seen = HashSet::with_capacity(nodes.len());
        let mut ordered = Vec::with_capacity(nodes.len());
        let mut stack = Vec::new();
        for &(key, root) in &nodes {
            if root
                .str("parent")
                .is_some_and(|p| self.nodes.contains_key(p))
            {
                continue;
            }
            stack.push((key, root));
            while let Some((key, node)) = stack.pop() {
                if !seen.insert(key) {
                    continue;
                }
                ordered.push((key, node));
                if let Some(children) = node.array("children") {
                    stack.extend(children.iter().rev().filter_map(|child| {
                        let key = child.as_str()?;
                        Some((key, self.nodes.get(key)?))
                    }));
                }
            }
        }
        ordered.extend(nodes.into_iter().filter(|(key, _)| !seen.contains(key)));
        ordered
    }

    /// The same name for a node's message and every link to it.
    fn message_native(&self, node: &str) -> Option<&str> {
        if let Some(name) = self.repeated_names.get(node) {
            return Some(name);
        }
        let (key, value) = self.nodes.get_key_value(node)?;
        Self::source_message_name(key, value)
    }

    fn author_role(&self, node: &str) -> Option<&'a str> {
        self.nodes
            .get(node)?
            .get("message")?
            .get("author")?
            .str("role")
    }

    /// The answer a node repeats the end of, when it is a copy ChatGPT writes
    /// while it streams a long answer: an assistant message on the `final`
    /// channel, hidden from the conversation, below the answer it copies, the
    /// nearest visible assistant message on the `final` channel above it in
    /// the same turn exchange. Its only content is the repeated text, or
    /// an empty placeholder while streaming. Once finished the copy is its
    /// child; while it streams, the copy can hang, still empty, below the
    /// answer's later steps (tool calls, a reasoning summary), and the
    /// answer moves below them when it finishes. Later captures of the
    /// conversation no longer hold the copy.
    fn streamed_tail_of(&self, node: &str, copy: &Json, blocks: &[Block]) -> Option<&str> {
        let message = |n: &str| self.nodes.get(n)?.get("message").filter(|m| !m.is_null());
        fn exchange_of(m: &Json) -> Option<&str> {
            m.get("metadata")?.text("turn_exchange_id")
        }
        let hidden = |m: &Json| {
            m.get("metadata")
                .and_then(|meta| meta.bool("is_visually_hidden_from_conversation"))
                == Some(true)
        };
        let final_answer = |m: &Json| {
            m.get("author").and_then(|author| author.str("role")) == Some("assistant")
                && m.str("channel") == Some("final")
                && matches!(m.str("recipient"), None | Some("" | "all"))
                && message_kind(m) == "text"
        };
        if !final_answer(copy) || !hidden(copy) {
            return None;
        }
        let tail = match blocks {
            [Block::Text { text }] => text,
            [] if copy.str("status") == Some("in_progress") => "",
            _ => return None,
        };
        let exchange = exchange_of(copy)?;
        let mut seen = HashSet::from([node]);
        let mut at = self.parent(node);
        while let Some(n) = at {
            if !seen.insert(n) {
                return None;
            }
            if let Some(m) = message(n) {
                if exchange_of(m) != Some(exchange) {
                    return None;
                }
                if final_answer(m) && !hidden(m) {
                    return self.message_native(n).filter(|_| {
                        tail.is_empty()
                            || m.get("content")
                                .and_then(content_text)
                                .is_some_and(|text| text.ends_with(tail))
                    });
                }
            }
            at = self.parent(n);
        }
        None
    }

    /// The nearest node at or above `node` that holds a message.
    fn nearest_message(&self, node: &str) -> Option<&str> {
        let mut seen = HashSet::new();
        let mut at = Some(node);
        while let Some(n) = at {
            if let Some(id) = self.message_native(n) {
                return Some(id);
            }
            if !seen.insert(n) {
                return None;
            }
            at = self.parent(n);
        }
        None
    }

    /// The message a node's parent link points at, skipping empty nodes.
    fn parent_message(&self, node: &str) -> Option<&str> {
        self.nearest_message(self.parent(node)?)
    }

    /// The call a `role: tool` node answers: the first ancestor that is
    /// not itself a tool message, when that message is a tool call (it
    /// addresses a recipient). Several results of one call chain off each
    /// other, and all of them answer the same call. A result above which
    /// stands a message that made no call answers no known call.
    fn answered_call(&self, node: &str) -> Option<&str> {
        let mut seen = HashSet::new();
        let mut at = self.parent(node);
        while let Some(n) = at {
            if self.author_role(n) != Some("tool")
                && let Some(name) = self.message_native(n)
            {
                let calls = self.author_role(n) != Some("user")
                    && self.nodes[n]
                        .get("message")
                        .and_then(|m| m.str("recipient"))
                        .is_some_and(|r| !r.is_empty() && r != "all");
                return calls.then_some(name);
            }
            if !seen.insert(n) {
                return None;
            }
            at = self.parent(n);
        }
        None
    }
}

/// The author a message's role names. Tool output is written by the
/// harness in the conversation's name, as in Claude Code: a user-side
/// message. `None` for a role this reader does not know, which is refused.
fn author_role(name: &str) -> Option<Role> {
    match name {
        "user" | "tool" => Some(Role::User),
        "assistant" => Some(Role::Assistant),
        "system" => Some(Role::System),
        _ => None,
    }
}

fn message_kind(msg: &Json) -> &str {
    msg.get("content")
        .and_then(|content| content.str("content_type"))
        .unwrap_or("?")
}

fn message(
    sid: &polylogue_model::SessionId,
    node_id: &str,
    msg: &Json,
    tree: &Tree<'_>,
    default_model: Option<&str>,
) -> Result<Message, RecordOutcome> {
    let content = msg
        .get("content")
        .filter(|c| c.is_object())
        .ok_or_else(|| RecordOutcome::unreadable("no content object"))?;
    let role_name = msg
        .get("author")
        .and_then(|author| author.str("role"))
        .ok_or_else(|| RecordOutcome::unreadable("no author role"))?;
    let meta = msg.get("metadata").unwrap_or(&Json::Null);
    let recipient = msg.text("recipient").filter(|r| *r != "all");

    let role = author_role(role_name)
        .ok_or_else(|| RecordOutcome::unreadable(format!("unknown role {role_name}")))?;
    let prompt_kind = match role_name {
        "user" => {
            let hidden = meta.bool("is_visually_hidden_from_conversation") == Some(true)
                || meta.bool("is_user_system_message") == Some(true);
            Some(if hidden {
                PromptKind::Harness
            } else {
                PromptKind::Prose
            })
        }
        "tool" => Some(PromptKind::Harness),
        _ => None,
    };
    let native = tree
        .message_native(node_id)
        .ok_or_else(|| RecordOutcome::unreadable("no message ID"))?;
    let id = message_id(ORIGIN, native).ok_or_else(|| RecordOutcome::unreadable("unusable ID"))?;
    let direction = if role == Role::Assistant || role_name == "tool" {
        AttachmentDirection::Output
    } else {
        AttachmentDirection::Input
    };

    let mut blocks = if role_name == "tool" {
        let call_id = tree.answered_call(node_id).map(str::to_owned);
        vec![tool_result(content, msg, meta, call_id, direction)]
    } else if let Some(tool) = recipient {
        vec![tool_call(native, tool, content)]
    } else {
        content_blocks(content, direction)
    };
    blocks.extend(metadata_attachments(meta, direction));
    if role == Role::Assistant && recipient.is_none() {
        let linked = sandbox_files(native, &blocks);
        blocks.extend(linked);
    }
    if role_name == "tool" && blocks.len() > 1 {
        // Files a tool produced belong to its result.
        let extra: Vec<Block> = blocks.drain(1..).collect();
        if let Block::ToolResult { attachments, .. } = &mut blocks[0] {
            attachments.extend(extra.into_iter().filter_map(|b| match b {
                Block::Image(a) | Block::File(a) => Some(a),
                _ => None,
            }));
        }
    }

    for key in [
        "citations",
        "content_references",
        "search_result_groups",
        "canvas",
        "search_queries",
        "selected_sources",
        "image_results",
        "async_tasks",
        "_cite_metadata",
    ] {
        if let Some(data) = meta.get(key).filter(|value| {
            !value.is_null()
                && !value.as_array().is_some_and(Vec::is_empty)
                && !value.as_object().is_some_and(serde_json::Map::is_empty)
        }) {
            blocks.push(Block::Other {
                type_name: key.into(),
                data: data.clone(),
            });
        }
    }

    if let Some(task) = async_task(meta) {
        blocks.push(task);
    }
    blocks.extend(widgets(content, meta));

    // The model that answered, else the message's default, else the
    // conversation's.
    let model = meta.text("model_slug").map(str::to_owned).or_else(|| {
        (role == Role::Assistant && recipient.is_none())
            .then(|| {
                meta.text("default_model_slug")
                    .map(str::to_owned)
                    .or(default_model.map(str::to_owned))
            })
            .flatten()
    });
    Ok(Message {
        parent: tree
            .parent_message(node_id)
            .and_then(|p| message_id(ORIGIN, p)),
        model,
        prompt_kind,
        blocks,
        stop_reason: meta
            .get("finish_details")
            .and_then(|details| details.str("type"))
            .map(str::to_owned),
        duration_ms: meta
            .get("finished_duration_sec")
            .and_then(Json::as_f64)
            .filter(|s| s.is_finite() && *s >= 0.0)
            .map(|s| (s * 1000.0).round())
            // u64::MAX rounds to 2^64 as f64, so that boundary is exclusive.
            .filter(|ms| ms.is_finite() && *ms < u64::MAX as f64)
            .map(|ms| ms as u64),
        attrs: crate::fields::attributes(msg, &MESSAGE_FIELDS),
        production: production(meta),
        ..Message::new(
            id,
            sid.clone(),
            role,
            msg.get("create_time").and_then(time_of),
        )
    })
}

fn conversation_facts(conv: &Json, native: &str) -> Json {
    let mut facts = serde_json::Map::new();
    let gizmo = conv.text("gizmo_id");
    let web_url = if let Some(gizmo) = gizmo {
        let kind = if gizmo.starts_with("g-p-") {
            "project"
        } else {
            "gpt"
        };
        facts.insert(kind.into(), Json::String(gizmo.into()));
        format!("https://chatgpt.com/g/{gizmo}/c/{native}")
    } else {
        format!("https://chatgpt.com/c/{native}")
    };
    facts.insert("web_url".into(), Json::String(web_url));
    if let Some(template) = conv.text("conversation_template_id") {
        facts.insert("template".into(), Json::String(template.into()));
    }
    Json::Object(facts)
}

/// The charts, diagrams, writing and small apps an answer embeds, as its
/// references supply them: data to read, never code to run. A widget has a
/// place in the text only where the text there is what the reference says
/// it replaces; otherwise it belongs to the message as a whole.
fn widgets(content: &Json, meta: &Json) -> Vec<Block> {
    let text = content_text(content).unwrap_or_default();
    meta.array("content_references")
        .into_iter()
        .flatten()
        .filter(|reference| reference.str("type") == Some("client_defined_widget"))
        .filter_map(|reference| {
            let mut data: serde_json::Map<String, Json> = reference
                .as_object()?
                .iter()
                .filter(|(key, value)| {
                    !value.is_null()
                        && !matches!(
                            key.as_str(),
                            "type" | "matched_text" | "start_idx" | "end_idx"
                        )
                })
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect();
            // The provider counts characters.
            let place = || {
                let (start, end) = (reference.u64("start_idx")?, reference.u64("end_idx")?);
                let length = usize::try_from(end.checked_sub(start)?).ok()?;
                let there: String = text
                    .chars()
                    .skip(usize::try_from(start).ok()?)
                    .take(length)
                    .collect();
                (length > 0 && reference.str("matched_text") == Some(there.as_str()))
                    .then(|| serde_json::json!([start, end]))
            };
            if let Some(place) = place() {
                data.insert("characters".into(), place);
            }
            Some(Block::Other {
                type_name: "widget".into(),
                data: Json::Object(data),
            })
        })
        .collect()
}

/// The conversations a message's references cite, by their page's address.
fn cited_conversations(msg: &Json) -> Vec<polylogue_model::SessionId> {
    let mut cited = Vec::new();
    let references = msg
        .get("metadata")
        .and_then(|meta| meta.array("content_references"));
    for reference in references.into_iter().flatten() {
        let items = reference.array("items").into_iter().flatten();
        for url in std::iter::once(reference)
            .chain(items)
            .filter_map(|item| item.str("url"))
        {
            let page = url
                .strip_prefix("https://chatgpt.com/")
                .or_else(|| url.strip_prefix("https://chat.openai.com/"));
            let native = page.and_then(|page| {
                let mut parts = page.split(['/', '?', '#']);
                parts.by_ref().find(|part| *part == "c")?;
                parts.next().filter(|id| !id.is_empty())
            });
            if let Some(session) = native.and_then(|id| session_id(ORIGIN, id))
                && !cited.contains(&session)
            {
                cited.push(session);
            }
        }
    }
    cited
}

/// An asynchronous task's facts on the message that started it or carries
/// its result. The kind is only what the source states, so an untyped
/// result stays untyped; the originating request is named by its message ID
/// even when that message is not in this input.
fn async_task(meta: &Json) -> Option<Block> {
    let mut data = serde_json::Map::new();
    for (name, key) in [
        ("id", "async_task_id"),
        ("title", "async_task_title"),
        ("kind", "async_task_type"),
    ] {
        if let Some(value) = meta.text(key) {
            data.insert(name.into(), Json::String(value.into()));
        }
    }
    if let Some(request) = meta
        .str("async_task_original_message_id")
        .and_then(|native| message_id(ORIGIN, native))
    {
        data.insert("request".into(), Json::String(request.to_string()));
    }
    for (name, key) in [
        ("conversation", "async_task_conversation_id"),
        ("created_at", "async_task_created_at"),
    ] {
        if let Some(value) = meta.text(key) {
            data.insert(name.into(), Json::String(value.into()));
        }
    }
    if meta
        .get("is_async_task_result_message")
        .and_then(Json::as_bool)
        == Some(true)
    {
        data.insert("result".into(), Json::Bool(true));
    }
    if data.is_empty() {
        return None;
    }
    Some(Block::Other {
        type_name: "async_task".into(),
        data: Json::Object(data),
    })
}

/// Browsing content uses the same fields in a message and in a tool result.
/// `title`, `text` and `source_id` name the first nonempty of their source
/// fields; every other nonempty source field is kept under its own name, so
/// a domain beside a title or a snippet beside the text is not lost. The
/// tether ID is usually a number and is kept as its decimal text.
fn web_result(kind: &str, content: &Json) -> Option<Json> {
    if !matches!(
        kind,
        "tether_quote" | "tether_browsing_display" | "sonic_webpage"
    ) {
        return None;
    }
    let field = |key: &str| match content.get(key) {
        Some(Json::String(value)) if !value.is_empty() => Some(value.clone()),
        Some(Json::Number(value)) => Some(value.to_string()),
        _ => None,
    };
    let mut data = serde_json::Map::new();
    data.insert("content_type".into(), Json::String(kind.into()));
    for (name, keys) in [
        ("url", &["url"][..]),
        ("title", &["title", "domain"][..]),
        ("text", &["text", "snippet", "result"][..]),
        ("source_id", &["tether_id", "ref_id"][..]),
    ] {
        let mut named = false;
        for key in keys {
            let Some(value) = field(key) else { continue };
            let name = if named { *key } else { name };
            named = true;
            data.insert(name.into(), Json::String(value));
        }
    }
    Some(Json::Object(data))
}

/// The request settings ChatGPT recorded beside a response.
fn production(meta: &Json) -> polylogue_model::Production {
    let answered = meta.text("model_slug");
    polylogue_model::Production {
        effort: meta.text("thinking_effort").map(str::to_owned),
        requested_model: meta
            .text("requested_model_slug")
            .filter(|r| Some(*r) != answered)
            .map(str::to_owned),
        request: meta.text("request_id").map(str::to_owned),
        ..Default::default()
    }
}

/// Text of a content object, for the content types that carry one.
fn content_text(content: &Json) -> Option<String> {
    if let Some(parts) = content.array("parts") {
        let text: Vec<&str> = parts.iter().filter_map(Json::as_str).collect();
        let joined = text.join("\n");
        return (!joined.is_empty()).then_some(joined);
    }
    for key in ["text", "result", "content"] {
        if let Some(t) = content.text(key) {
            return Some(t.to_owned());
        }
    }
    None
}

fn content_type(content: &Json) -> &str {
    content.str("content_type").unwrap_or("")
}

/// The blocks of a message that is neither a tool call nor a result.
fn content_blocks(content: &Json, direction: AttachmentDirection) -> Vec<Block> {
    let kind = content_type(content);
    if let Some(data) = web_result(kind, content) {
        return vec![Block::Other {
            type_name: "web_result".into(),
            data,
        }];
    }
    let mut blocks = Vec::new();
    match kind {
        "text" => {
            if let Some(text) = content_text(content) {
                blocks.push(Block::Text { text });
            }
        }
        "multimodal_text" => {
            for part in content.array("parts").into_iter().flatten() {
                if let Some(text) = part.as_str() {
                    if !text.is_empty() {
                        blocks.push(Block::Text {
                            text: text.to_owned(),
                        });
                    }
                    continue;
                }
                blocks.push(part_block(part, direction));
            }
            blocks.extend(generated_images(content).map(|data| Block::Other {
                type_name: "image_generation".into(),
                data,
            }));
        }
        "thoughts" => {
            let thoughts = content.array("thoughts");
            if thoughts.is_none()
                && let Some(text) = content_text(content)
            {
                // Some exports write the reasoning as plain parts.
                blocks.push(Block::Thinking {
                    summary: None,
                    text: Some(text),
                    signature: None,
                    redacted: false,
                });
            }
            // Each thought is its content under a short summary heading.
            for thought in thoughts.into_iter().flatten() {
                let field = |key| thought.text(key).map(str::to_owned);
                blocks.push(Block::Thinking {
                    summary: field("summary"),
                    text: field("content"),
                    signature: None,
                    redacted: false,
                });
            }
        }
        "reasoning_recap" => {
            if let Some(text) = content_text(content) {
                blocks.push(Block::Thinking {
                    summary: None,
                    text: Some(text),
                    signature: None,
                    redacted: false,
                });
            }
        }
        "user_editable_context" | "model_editable_context" => {
            // Custom instructions, and what the model keeps about the user
            // and the repository, sent as hidden system messages.
            let keys: &[&str] = if kind == "user_editable_context" {
                &["user_profile", "user_instructions"]
            } else {
                &[
                    "model_set_context",
                    "repository",
                    "repo_summary",
                    "structured_context",
                ]
            };
            let parts: Vec<String> = keys
                .iter()
                .filter_map(|k| content.text(k).map(str::to_owned))
                .collect();
            if !parts.is_empty() {
                blocks.push(Block::Text {
                    text: parts.join("\n\n"),
                });
            }
        }
        other => blocks.push(Block::Other {
            type_name: other.to_owned(),
            data: content.clone(),
        }),
    }
    blocks
}

/// One non-text part of a multimodal message.
fn part_block(part: &Json, direction: AttachmentDirection) -> Block {
    let kind = part.str("content_type").unwrap_or("");
    match kind {
        // A media part whose pointer is missing names no file to attach.
        k if k.ends_with("asset_pointer") && part.get("asset_pointer").is_none() => Block::Other {
            type_name: kind.to_owned(),
            data: part.clone(),
        },
        "image_asset_pointer" => Block::Image(asset(part, direction)),
        "audio_transcription" => match part.text("text").map(str::to_owned) {
            Some(text) => Block::Text { text },
            None => Block::Other {
                type_name: kind.to_owned(),
                data: part.clone(),
            },
        },
        k if k.ends_with("asset_pointer") => Block::File(asset(part, direction)),
        _ => Block::Other {
            type_name: kind.to_owned(),
            data: part.clone(),
        },
    }
}

/// How each generated image of a message was made (the prompt, size and
/// seed the image tool recorded), by the image's file ID.
fn generated_images(content: &Json) -> Option<Json> {
    let images: Vec<Json> = content
        .array("parts")
        .into_iter()
        .flatten()
        .filter_map(|part| {
            let meta = part.get("metadata")?;
            let mut image = serde_json::Map::new();
            for key in ["dalle", "generation"] {
                if let Some(made) = meta
                    .get(key)
                    .filter(|v| v.as_object().is_some_and(|made| !made.is_empty()))
                {
                    image.insert(key.into(), made.clone());
                }
            }
            if image.is_empty() {
                return None;
            }
            if let Some(file) = pointer_id(part) {
                image.insert("source_id".into(), file.into());
            }
            Some(Json::Object(image))
        })
        .collect();
    (!images.is_empty()).then(|| Json::Array(images))
}

/// The file ID a pointer ends in.
fn pointer_id(part: &Json) -> Option<&str> {
    part.text("asset_pointer")?.rsplit('/').next()
}

/// A file the export stores apart, by its pointer (`file-service://…`,
/// `sediment://…`). The pointer's last segment is the file ID the
/// export's asset files are named by.
fn asset(part: &Json, direction: AttachmentDirection) -> Attachment {
    let pointer = part.text("asset_pointer").map(str::to_owned);
    let source_id = pointer_id(part).map(str::to_owned);
    Attachment {
        name: None,
        media_type: part.text("mime_type").map(str::to_owned),
        size: part.u64("size_bytes"),
        stated_size: None,
        blob: None,
        failure: None,
        url: pointer,
        source_id,
        direction,
    }
}

/// Files listed in a message's metadata: uploads, and charts the code tool
/// made (`ada_visualizations`).
fn metadata_attachments(meta: &Json, direction: AttachmentDirection) -> Vec<Block> {
    let mut out = Vec::new();
    for a in meta.array("attachments").into_iter().flatten() {
        let attachment = Attachment {
            name: a.text("name").map(str::to_owned),
            media_type: a
                .text("mime_type")
                .map(str::to_owned)
                .or_else(|| a.text("mimeType").map(str::to_owned)),
            size: a.u64("size"),
            stated_size: None,
            blob: None,
            failure: None,
            url: None,
            source_id: a.text("id").map(str::to_owned),
            direction,
        };
        out.push(attachment.into_block());
    }
    for v in meta.array("ada_visualizations").into_iter().flatten() {
        if let Some(id) = v.text("file_id").map(str::to_owned) {
            out.push(Block::File(Attachment {
                name: v.text("title").map(str::to_owned),
                source_id: Some(id),
                direction: AttachmentDirection::Output,
                ..Attachment::default()
            }));
        }
    }
    out
}

/// Files the code interpreter wrote that an answer links in its text
/// (`sandbox:/mnt/data/report.md`), in order, each once. The answer names
/// them only by the link and they expire with the sandbox, so each is a file
/// block for capture to fetch: named by the path's last part, with the link
/// as its URL and the message and link as its source ID, since the
/// provider's download takes both. A link to a directory names no file.
fn sandbox_files(native: &str, blocks: &[Block]) -> Vec<Block> {
    let mut links: Vec<&str> = Vec::new();
    for block in blocks {
        let Block::Text { text } = block else {
            continue;
        };
        for (_, found) in sandbox_links(text) {
            if !found.ends_with('/') && !links.contains(&found) {
                links.push(found);
            }
        }
    }
    links
        .into_iter()
        .map(|link| {
            Block::File(Attachment {
                name: link.rsplit('/').next().map(str::to_owned),
                url: Some(link.to_owned()),
                source_id: Some(format!("{native}:{link}")),
                direction: AttachmentDirection::Output,
                ..Attachment::default()
            })
        })
        .collect()
}

/// The sandbox links in `text` (`sandbox:/mnt/data/report.md`), each with
/// its byte position: a link ends at whitespace or closing markup, without
/// prose punctuation after it.
pub(crate) fn sandbox_links(text: &str) -> impl Iterator<Item = (usize, &str)> {
    const LINK: &str = "sandbox:/mnt/data/";
    let mut from = 0;
    std::iter::from_fn(move || {
        let at = from + text[from..].find(LINK)?;
        let link = &text[at..];
        let end = link
            .find(|c: char| c.is_whitespace() || matches!(c, ')' | ']' | '"' | '\'' | '<' | '>'))
            .unwrap_or(link.len());
        let found = link[..end].trim_end_matches(['.', ',', ';', ':', '!', '?', '*', '`']);
        from = at + end.max(LINK.len());
        Some((at, found))
    })
}

/// What a ChatGPT tool does, by the recipient name a message is addressed
/// to.
fn action(tool: &str) -> ToolAction {
    match tool {
        "python" => ToolAction::Code,
        t if t.ends_with(".exec") => ToolAction::Code,
        "file_search" | "myfiles_browser" => ToolAction::Search,
        "canmore.create_textdoc" => ToolAction::FileWrite,
        "canmore.update_textdoc" => ToolAction::FileEdit,
        t if t == "web" || t.starts_with("web.") || t.starts_with("browser") => ToolAction::Web,
        _ => ToolAction::Other,
    }
}

/// An assistant message addressed to a tool. The message is the call; its
/// own ID is the call ID its results point back to.
fn tool_call(native: &str, tool: &str, content: &Json) -> Block {
    let text = content_text(content);
    let input = match content_type(content) {
        // A tool's arguments are often JSON written as text.
        "text" => text
            .as_deref()
            .and_then(|t| serde_json::from_str::<Json>(t).ok())
            .filter(Json::is_object)
            .or_else(|| text.clone().map(Json::String))
            .unwrap_or(Json::Null),
        "code" => text.clone().map(Json::String).unwrap_or(Json::Null),
        _ => content.clone(),
    };
    let action = action(tool);
    Block::ToolCall {
        written_text: None,
        run_by_script: false,
        call_id: Some(native.to_owned()),
        tool: Some(tool.to_owned()),
        action,
        input,
        // A code tool's input is the code it runs.
        command: (action == ToolAction::Code).then_some(text).flatten(),
        path: None,
    }
}

/// A `role: tool` message: one result of the call it answers.
fn tool_result(
    content: &Json,
    msg: &Json,
    meta: &Json,
    call_id: Option<String>,
    direction: AttachmentDirection,
) -> Block {
    let kind = content_type(content);
    let mut attachments = Vec::new();
    if let Some(shot) = content.get("screenshot").filter(|s| s.is_object()) {
        attachments.push(asset(shot, direction));
    }
    // Each part decoded once, in order: text parts (strings and
    // transcripts) make the output, media parts its attachments, and a part
    // neither holds keeps the content as the result's data.
    let mut texts: Vec<String> = Vec::new();
    let mut unrepresented = false;
    for part in content.array("parts").into_iter().flatten() {
        match part {
            Json::String(text) => texts.push(text.clone()),
            part if part.is_object() => match part_block(part, direction) {
                Block::Image(a) | Block::File(a) => attachments.push(a),
                Block::Text { text } => texts.push(text),
                _ => unrepresented = true,
            },
            _ => unrepresented = true,
        }
    }
    let browsing = web_result(kind, content);
    let output = match &browsing {
        Some(data) => data.str("text").map(str::to_owned),
        None if content.array("parts").is_some() => {
            let joined = texts.join("\n");
            (!joined.is_empty()).then_some(joined)
        }
        // The page a screenshot shows. A desktop has neither field.
        None if kind == "computer_output" => {
            let page: Vec<&str> = ["title", "url"]
                .iter()
                .filter_map(|key| content.get("state")?.text(key))
                .collect();
            (!page.is_empty()).then(|| page.join("\n"))
        }
        None => content_text(content),
    };
    let data = browsing.or_else(|| match kind {
        "text" | "execution_output" | "multimodal_text" if !unrepresented => {
            generated_images(content)
                .map(|images| serde_json::json!({ "image_generation": images }))
        }
        _ => Some(content.clone()),
    });
    Block::ToolResult {
        reported_duration_ms: None,
        call_id,
        outcome: outcome(kind, msg, meta),
        output,
        data,
        attachments,
        output_file: None,
    }
}

/// How a tool result ended: an error content type, a failed code run, or a
/// message the tool left unfinished.
fn outcome(kind: &str, msg: &Json, meta: &Json) -> ToolOutcome {
    if kind == "system_error" {
        return ToolOutcome::Error { reason: None };
    }
    if let Some(status) = meta
        .pointer("/aggregate_result/status")
        .and_then(Json::as_str)
    {
        if status == "success" {
            return ToolOutcome::Ok;
        }
        if status.contains("exception") || status.contains("fail") || status.contains("error") {
            return ToolOutcome::Error { reason: None };
        }
        if status.contains("timeout") || status.contains("timed_out") {
            return ToolOutcome::Error {
                reason: Some(ErrorReason::TimedOut),
            };
        }
    }
    match msg.text("status") {
        Some("finished_successfully") => ToolOutcome::Ok,
        Some("in_progress") => ToolOutcome::NoResult,
        Some("finished_partial_completion" | "interrupted" | "cancelled" | "canceled") => {
            ToolOutcome::Error {
                reason: Some(ErrorReason::Interrupted),
            }
        }
        _ => ToolOutcome::Unknown {
            reason: UnknownReason::StatusFieldUnreadable,
        },
    }
}

#[cfg(test)]
mod tests;
