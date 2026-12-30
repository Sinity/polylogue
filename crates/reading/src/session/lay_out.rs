//! Laying out a composed reading: the lines that open it, each entry's
//! items through the record projection, and what the reading adds around
//! them (`continues` lines, cards, turn dividers, the context meter, stored
//! bytes for the raw view).
use super::compose::{ComposedSession, Runs};
use super::entries::PageEntry;
use super::still_wanted;
use crate::{Error, ReadRequest, ReadServices};
use crate::{layout_facts, output};
use crate::{operation::Context, records::SelectedRecord};
use polylogue_model::{SessionId, bundle::Record, read::*};
use polylogue_store::items::ItemLookup;
use polylogue_store::requests::{
    DigestMatch, History, RecordedRequest, RequestAttribution, RequestMatch, ShapeEvidence,
};
use polylogue_store::{Reader, assets::AttachmentExport};
use std::collections::HashSet;

/// The first page begins with the read session's card and what the reading leaves out: an inherited
/// prefix shown as one line, link problems, messages it states that other
/// sessions show, and for the context view what
/// was not recorded and what the newest boundary removed.
pub(super) fn lead_items(
    composed: &ComposedSession,
    runs: &Runs,
    options: &ReadOptions,
    target: &str,
    card: ReadItem,
    inherited: u64,
    elsewhere: &ShownElsewhere,
) -> Vec<ReadItem> {
    let mut out = vec![card];
    let source = Source::record(target);
    for issue in &composed.issues {
        out.push(ReadItem {
            source: source.clone(),
            kind: ItemKind::LinkIssue {
                issue: issue.clone(),
            },
        });
    }
    if composed.unstored_copy {
        out.push(ReadItem {
            source: source.clone(),
            kind: ItemKind::Indicator {
                time: None,
                indicator: IndicatorKind::Continues,
                text: "(repeated from a session not in the archive, counted as own)".into(),
                expand: None,
            },
        });
    }
    if !options.inherited()
        && options.view != View::Context
        && let Some(parent) = composed.parts.iter().rev().find(|part| part.inherited)
    {
        out.push(ReadItem {
            source: source.clone(),
            kind: ItemKind::Indicator {
                time: None,
                indicator: IndicatorKind::Continues,
                text: format!(
                    "continues {} ({inherited} earlier messages; --show inherited to show)",
                    parent.session
                ),
                expand: None,
            },
        });
    }
    if let Some(text) = elsewhere.sentence() {
        out.push(ReadItem {
            source: source.clone(),
            kind: ItemKind::Indicator {
                time: None,
                indicator: IndicatorKind::Continues,
                text,
                expand: None,
            },
        });
    }
    if let Some((complete, reason)) = &runs.context {
        // A difference shows only what left and entered.
        if runs.left.is_none() {
            match &runs.request {
                Some((source, RequestAttribution::Missing { request_ref })) => {
                    let reason = format!(
                        "response names request {request_ref}, which is missing from this session"
                    );
                    out.push(request_omission(
                        source.clone(),
                        ValueState::Unavailable {
                            reason: "request record missing".into(),
                        },
                        reason,
                    ));
                }
                Some((source, RequestAttribution::OriginalUnavailable)) => {
                    out.push(request_omission(
                        source.clone(),
                        ValueState::Unavailable {
                            reason: "original record unavailable".into(),
                        },
                        "the original provider record could not be read".into(),
                    ));
                }
                Some((source, RequestAttribution::ConflictingParts(conflicting))) => {
                    out.push(request_omission(
                        source.clone(),
                        ValueState::Unknown { reason: None },
                        format!(
                            "response parts name different requests ({}, {})",
                            conflicting[0], conflicting[1]
                        ),
                    ));
                }
                Some((
                    source,
                    RequestAttribution::Conflict {
                        request_ref,
                        conflicting,
                    },
                )) => {
                    let subject = request_ref.as_ref().map_or_else(
                        || "requests tied at the latest recorded time".into(),
                        |id| format!("records naming request {id}"),
                    );
                    let reason = format!(
                        "conflicting {subject} ({}, {})",
                        conflicting[0], conflicting[1]
                    );
                    out.push(request_omission(
                        source.clone(),
                        ValueState::Unknown { reason: None },
                        reason,
                    ));
                }
                Some((_, RequestAttribution::Recorded(request))) => {
                    out.extend(request_items(request))
                }
                attribution => out.push(request_omission(
                    attribution
                        .as_ref()
                        .map_or(&source, |(source, _)| source)
                        .clone(),
                    ValueState::NotRecorded,
                    "not recorded for this context".into(),
                )),
            }
        }
        let count = runs.removed_messages;
        if count > 0 {
            out.push(ReadItem {
                source: source.clone(),
                kind: ItemKind::Omission {
                    count: ValueState::known(count),
                    unit: if count == 1 { "message" } else { "messages" }.into(),
                    why: "removed from context".into(),
                    continue_call: None,
                },
            });
        }
        if !complete {
            out.push(ReadItem {
                source,
                kind: ItemKind::Omission {
                    count: ValueState::Unknown {
                        reason: reason.clone(),
                    },
                    unit: "context".into(),
                    why: reason
                        .clone()
                        .unwrap_or_else(|| "context is incomplete".into()),
                    continue_call: None,
                },
            });
        }
    }
    out
}

/// A difference identifies a removed message once. If only a block was
/// cleared, an excerpt from the retained prose would describe the wrong thing.
pub(super) fn removed(reader: &Reader<'_>, source: &Source) -> Result<ReadItem, Error> {
    let (unit, detail) = if let Some(id) = &source.message {
        let (message, selection) = reader
            .message_with_block_selection(id)?
            .ok_or_else(|| Error::not_found(format!("no message {id}")))?;
        let time = message
            .at
            .map_or_else(|| "time unknown".into(), |at| at.to_string());
        let speaker = polylogue_model::WrittenBy::of(&message).as_str();
        let text = selection
            .block_ordinals
            .iter()
            .zip(&message.blocks)
            .find_map(|(n, block)| match block {
                polylogue_model::Block::Text { text }
                    if source.block.is_none_or(|which| which == *n) =>
                {
                    Some(text.as_str())
                }
                _ => None,
            });
        let excerpt = text.map_or_else(
            || "no prose".into(),
            |text| {
                let mut chars = text.chars();
                let mut preview: String = chars.by_ref().take(96).collect();
                if chars.next().is_some() {
                    preview.push('…');
                }
                preview.split_whitespace().collect::<Vec<_>>().join(" ")
            },
        );
        (
            if source.block.is_some() {
                "message with removed content"
            } else {
                "message"
            },
            format!("{speaker} · {time} · {excerpt}"),
        )
    } else {
        ("event", "recorded event".into())
    };
    Ok(ReadItem {
        source: source.clone(),
        kind: ItemKind::Omission {
            count: ValueState::known(1),
            unit: unit.into(),
            why: format!(
                "left the context between the two places · {detail} · {}",
                source.reference
            ),
            continue_call: None,
        },
    })
}

fn request_omission(source: Source, count: ValueState<u64>, why: String) -> ReadItem {
    ReadItem {
        source,
        kind: ItemKind::Omission {
            count,
            unit: "system prompt, tool definitions".into(),
            why,
            continue_call: None,
        },
    }
}

/// The request attributed to this context:
/// the request's parameters, then the system prompt and tool definitions of
/// the shape it names, or what of them is missing.
fn request_items(recorded: &RecordedRequest) -> Vec<ReadItem> {
    let request = &recorded.request.event.data;
    let text = |value: &serde_json::Value| value.as_str().map(str::to_owned);
    let params = &request["params"];
    let mut facts = Vec::new();
    for (name, value) in [
        ("model", text(&params["model"])),
        (
            "max_tokens",
            params["max_tokens"].as_u64().map(|n| n.to_string()),
        ),
        ("thinking", text(&params["thinking"]["type"])),
        ("effort", text(&params["output_config"]["effort"])),
    ] {
        if let Some(value) = value {
            facts.push(format!("{name} {value}"));
        }
    }
    let harness =
        text(&request["version"]).map_or_else(String::new, |v| format!(" by harness version {v}"));
    let label = match recorded.attribution {
        RequestMatch::Reference => format!(
            "Recorded request {}",
            request["id"].as_str().unwrap_or_default()
        ),
        RequestMatch::Time => "Candidate request inferred from recorded time".into(),
    };
    let mut out = vec![ReadItem {
        source: Source::record(&recorded.request.reference),
        kind: ItemKind::Text {
            text: format!(
                "{label}{harness}: {}",
                if facts.is_empty() {
                    "no parameters".into()
                } else {
                    facts.join(", ")
                }
            ),
        },
    }];
    match &recorded.history {
        History::Unavailable(reason) => out.push(ReadItem {
            source: Source::record(&recorded.request.reference),
            kind: ItemKind::Omission {
                count: ValueState::Unavailable {
                    reason: reason.to_string(),
                },
                unit: "request messages".into(),
                why: reason.to_string(),
                continue_call: None,
            },
        }),
        History::Reconstructed {
            messages,
            digest,
            instructions,
        } => {
            let status = match digest {
                DigestMatch::Matches => {
                    "Recorded request digest matches the reconstructed context."
                }
                DigestMatch::Differs => {
                    "Recorded request digest differs from the reconstructed context."
                }
                DigestMatch::Absent => "No request digest was recorded.",
            };
            out.push(ReadItem {
                source: Source::record(&recorded.request.reference),
                kind: ItemKind::Text {
                    text: status.into(),
                },
            });
            for file in instructions {
                use polylogue_store::requests::InstructionRevision;
                let evidence = match &file.revision {
                    InstructionRevision::Unknown => "no matching captured revision".to_owned(),
                    InstructionRevision::Ambiguous => {
                        "multiple matching captured revisions".to_owned()
                    }
                    InstructionRevision::Exact {
                        input,
                        number,
                        chain,
                    } => format!("matches input {input}, revision {number}, chain {chain}"),
                };
                out.push(ReadItem{
                    source:Source::record(&file.reference),
                    kind:ItemKind::Text{text:format!("Included in the recorded request: {} ({}), {evidence}. Model use is unknown.",file.path,file.scope)},
                });
            }
            for (index, message) in messages.iter().enumerate() {
                let role = message.message["role"].as_str().unwrap_or("unknown");
                let content = &message.message["content"];
                let text = content
                    .as_str()
                    .map_or_else(|| content.to_string(), str::to_owned);
                out.push(ReadItem {
                    source: Source::record(&message.reference),
                    kind: ItemKind::Text {
                        text: format!("Request message {} ({role}): {text}", index + 1),
                    },
                });
            }
        }
    }
    let hash = request["shapeHash"].as_str();
    let (source, count, why) = match &recorded.shape {
        ShapeEvidence::Missing => (
            Source::record(&recorded.request.reference),
            ValueState::NotRecorded,
            hash.map_or_else(
                || "the request does not name a shape".into(),
                |hash| {
                    format!("the request names shape {hash}, which is missing from this session")
                },
            ),
        ),
        ShapeEvidence::Conflict(conflicting) => {
            let why = format!(
                "conflicting records for shape {} ({}, {})",
                hash.unwrap_or_default(),
                conflicting[0],
                conflicting[1]
            );
            (
                Source::record(&recorded.request.reference),
                ValueState::Unknown { reason: None },
                why,
            )
        }
        ShapeEvidence::Recorded(shape) if !shape.event.data["shape"].is_object() => {
            let why = format!(
                "shape {} is recorded without a readable payload",
                hash.unwrap_or_default()
            );
            (
                Source::record(&shape.reference),
                ValueState::Unavailable {
                    reason: "shape payload unreadable".into(),
                },
                why,
            )
        }
        ShapeEvidence::Recorded(shape) => {
            out.extend(shape_items(shape));
            return out;
        }
    };
    out.push(request_omission(source, count, why));
    out
}

fn shape_items(shape: &polylogue_model::bundle::InputEventRecord) -> [ReadItem; 2] {
    let source = Source::record(&shape.reference);
    let shape_data = &shape.event.data["shape"];
    let text = |value: &serde_json::Value| value.as_str().map(str::to_owned);
    let system: Vec<String> = match &shape_data["system"] {
        serde_json::Value::String(text) => vec![text.clone()],
        serde_json::Value::Array(blocks) => blocks
            .iter()
            .filter_map(|block| text(&block["text"]))
            .collect(),
        _ => Vec::new(),
    };
    let tools: Vec<String> = shape_data["tools"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|tool| text(&tool["name"]).unwrap_or_else(|| "(unnamed)".into()))
        .collect();
    [
        ReadItem {
            source: source.clone(),
            kind: ItemKind::Text {
                text: if system.is_empty() {
                    "System prompt: none in the recorded request".into()
                } else {
                    format!("System prompt:\n\n{}", system.join("\n\n"))
                },
            },
        },
        ReadItem {
            source,
            kind: ItemKind::Text {
                text: if shape_data.get("tools").is_none() {
                    "Tool definitions: not recorded".into()
                } else if !shape_data["tools"].is_array() {
                    "Tool definitions: unreadable".into()
                } else if tools.is_empty() {
                    "Tool definitions: none in the recorded request".into()
                } else {
                    format!(
                        "Tool definitions ({}): {}; {} holds each in full",
                        tools.len(),
                        tools.join(", "),
                        shape.reference
                    )
                },
            },
        },
    ]
}

/// The card for a fork or a spawned session: a delegation card for a
/// spawn, a session card for a fork, each with the call that reads it in
/// the reading's view.
fn card(
    services: &impl ReadServices,
    reader: &Reader<'_>,
    relation: &str,
    child: &SessionId,
    call: Option<&IndexEntry>,
    view: View,
    operation: &Context,
) -> Result<ReadItem, Error> {
    let reference = format!("session:{child}");
    let open = services.continuation(
        &ReadRequest::new(
            reference.clone(),
            ReadOptions {
                view,
                ..ReadOptions::default()
            },
        ),
        None,
        operation,
        command_surface::Deadline::Default,
    )?;
    let kind = if relation == "spawn" {
        let objective = call
            .and_then(|entry| entry.target.clone())
            .map_or(ValueState::NotRecorded, ValueState::known);
        Card::Delegation {
            card: Box::new(DelegationCard {
                child: reference.clone(),
                objective,
                result: ValueState::Unknown {
                    reason: Some(format!("read {reference}")),
                },
                duration_ms: ValueState::Unknown { reason: None },
                cost: ValueState::Unknown { reason: None },
                retries: Vec::new(),
                result_use: ValueState::Unknown { reason: None },
                open: Some(open),
            }),
        }
    } else {
        match reader.session(child)? {
            Some(session) => Card::Session {
                annotations: Vec::new(),
                session: Box::new(session),
                lineage_complete: ValueState::NotApplicable,
                open: Some(Box::new(open)),
            },
            None => Card::Fields {
                title: format!("{relation} {reference} (not in the archive)"),
                figures: Vec::new(),
            },
        }
    };
    Ok(ReadItem {
        source: Source::record(reference),
        kind: ItemKind::Card {
            card: Box::new(kind),
        },
    })
}

/// The entry an item belongs to, from its source.
fn item_key(item: &ReadItem) -> Option<EntryKey> {
    match (&item.source.message, item.source.block) {
        (Some(message), block) => Some(EntryKey::Message {
            message: message.clone(),
            block,
        }),
        (None, _) => {
            match polylogue_model::Reference::parse(&item.source.reference) {
                Ok(polylogue_model::Reference::Event(event)) => Some(EntryKey::Event { event }),
                // A line beside a message (a collapsed harness message's
                // indicator) belongs to that message's header.
                Ok(polylogue_model::Reference::Message(message)) => {
                    Some(EntryKey::header(&message))
                }
                _ => None,
            }
        }
    }
}

/// Keep only the current source body while traversing its indexed entries.
/// Page and stream layout share this cache; neither retains the reading's bodies.
pub(super) struct PreparedRecord {
    key: EntryKey,
    part: usize,
    record: Option<ReadRecord>,
    attachments: Option<AttachmentExport>,
    items: std::collections::HashMap<EntryKey, Vec<ReadItem>>,
}

pub(super) struct LaidOut {
    pub items: Vec<ReadItem>,
    pub has_payload: bool,
    pub original: Option<(ReadRecord, Option<AttachmentExport>)>,
}

/// A context may present a summary before earlier kept messages, and an
/// inline child can split one message across parts. Membership depends on
/// the union of physical ranges, independent of presentation order.
pub(super) struct Membership(Vec<(i64, u64, u64)>);

impl Membership {
    pub(super) fn new(composed: &ComposedSession, runs: &Runs) -> Self {
        let mut spans: Vec<_> = runs
            .spans
            .iter()
            .filter(|(_, start, end)| start < end)
            .map(|&(part, start, end)| (composed.indexes[part].pk, start as u64, end as u64))
            .collect();
        spans.sort_unstable();
        spans.dedup_by(|next, prev| {
            if next.0 == prev.0 && next.1 <= prev.2 {
                prev.2 = prev.2.max(next.2);
                true
            } else {
                false
            }
        });
        Self(spans)
    }

    fn contains(&self, pk: i64, seq: u64) -> bool {
        let at = self
            .0
            .partition_point(|&(owner, _, end)| (owner, end) <= (pk, seq));
        self.0
            .get(at)
            .is_some_and(|&(owner, start, _)| owner == pk && start <= seq)
    }

    fn selected(&self, reader: &Reader<'_>, key: &EntryKey) -> Result<bool, Error> {
        for spans in self.0.chunk_by(|a, b| a.0 == b.0) {
            let pk = spans[0].0;
            if let Some(seq) = reader.item_place(pk, key)?
                && self.contains(pk, seq)
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn blocks(
        &self,
        reader: &Reader<'_>,
        pk: i64,
        message: &polylogue_model::MessageId,
    ) -> Result<HashSet<u64>, Error> {
        let mut blocks = HashSet::new();
        reader.visit_message_blocks(pk, message, |seq, ordinal| {
            if self.contains(pk, seq) {
                blocks.insert(ordinal);
            }
            std::ops::ControlFlow::<()>::Continue(())
        })?;
        Ok(blocks)
    }
}

/// Lay out indexed entries in order through the same record projection. Streams
/// retain original frames beside their first entry; pages transfer the items.
pub(super) fn project(
    cut: &super::SessionCut<'_>,
    services: &impl ReadServices,
    entry: &PageEntry,
    at: polylogue_model::Timestamp,
    cache: &mut Option<PreparedRecord>,
    originals: bool,
) -> Result<LaidOut, Error> {
    let reader = cut.shown.reader;
    let composed = &cut.reading.composed;
    let reading = &cut.reading.membership;
    let options = cut.reading.layout_options();
    let alternates = &cut.reading.request.alternates;
    let bounded = cut.reading.request.start.uses_seen();
    let mut laid = LaidOut {
        items: Vec::new(),
        has_payload: false,
        original: None,
    };
    // Pages receive the stored bytes in `decorate`. A raw stream also
    // carries the corresponding portable source records.
    if options.view == View::Raw && !originals {
        return Ok(laid);
    }
    let ready_attachment = |at: &crate::AttachmentPlace| services.attachment_call(reader, at);
    let mut footer = ReadFooter::default();

    still_wanted(reader)?;
    if options.view == View::Changes
        && entry.entry.kind == EntryKind::Event
        && !entry
            .entry
            .event_kind
            .as_deref()
            .is_some_and(|kind| kind.starts_with(polylogue_model::live::HOOK_PREFIX))
    {
        return Ok(laid);
    }
    let transcript = matches!(options.view, View::Transcript | View::Context);
    let event_kind = entry.entry.event_kind.as_deref();
    // What the file of a retrieved record turned out to be is told with its
    // retrieval.
    if transcript && event_kind == Some(polylogue_model::cloud::CLOUD_RECORD_EVENT) {
        return Ok(laid);
    }
    let inherited = composed.parts[entry.part].inherited;
    let key = match &entry.entry.key {
        EntryKey::Message { message, .. } => EntryKey::header(message),
        key => key.clone(),
    };
    if cache
        .as_ref()
        .is_none_or(|cached| cached.key != key || cached.part != entry.part)
    {
        // The next projection can itself be a wide message. Release the
        // previous record and any unshown items before loading it.
        *cache = None;
        let (record, mut facts) = match &key {
            EntryKey::Message { message, .. } => crate::records::message(reader, message, None)?,
            EntryKey::Event { event } => (
                Record::Event(reader.event_record(event)?.ok_or_else(|| {
                    Error::stale_cursor(format!("event {event} is no longer in this session"))
                })?),
                LayoutFacts::default(),
            ),
        };
        if transcript && let Record::Event(row) = &record {
            let index = &composed.indexes[entry.part];
            match layout_facts::retrieval_notes(&row.event, &index.retrieved) {
                Some(notes) => facts.notes = notes,
                None => return Ok(laid),
            }
            if let EntryKey::Event { event } = &key {
                if index.gaps.begins_at.as_ref() == Some(event) {
                    facts.notes.push(layout_facts::BEGINS_HERE.into());
                } else if index.gaps.after_missing.contains(event) {
                    facts.notes.push(layout_facts::AFTER_MISSING.into());
                }
            }
        }
        let mut items: std::collections::HashMap<EntryKey, Vec<ReadItem>> = Default::default();
        let mut attachments = None;
        let record = if options.view == View::Raw {
            let mut raw = ReadRecord::Original {
                record: Box::new(record),
                parts: Vec::new(),
            };
            attachments = output::attachments(reader, &mut raw)?;
            Some(raw)
        } else {
            facts.inherited = inherited && matches!(&key, EntryKey::Message { .. });
            // A copied message can have a different standing in its child.
            if let Some(branch) = &composed.parts[entry.part].inherited_branch {
                facts.branch = branch.clone();
            } else if let Some(active) = entry.entry.active_path {
                facts.branch = Some(active).into();
            }
            if let EntryKey::Message { message, .. } = &key {
                let index = &composed.indexes[entry.part];
                if index.gaps.after_missing.contains(&message.to_string()) {
                    facts.notes.push(layout_facts::AFTER_MISSING.into());
                }
                if index.holding.contains(message) {
                    facts.notes.push(layout_facts::HOLDS_SUBMISSION.into());
                }
            }
            layout_facts::present(reader, &record, &mut facts, options, alternates)?;
            let membership = match &key {
                EntryKey::Message { message, .. } if options.view == View::Context || bounded => {
                    Some((
                        message,
                        reading.blocks(reader, composed.indexes[entry.part].pk, message)?,
                    ))
                }
                _ => None,
            };
            let selected = |source: &Source| -> Result<bool, Error> {
                let Some(message) = &source.message else {
                    return Ok(false);
                };
                if let Some((owner, blocks)) = &membership
                    && *owner == message
                    && let Some(block) = source.block
                {
                    return Ok(blocks.contains(&block));
                }
                let key = EntryKey::Message {
                    message: message.clone(),
                    block: source.block,
                };
                reading.selected(reader, &key)
            };
            project_layout(
                reader,
                record,
                facts,
                options,
                at,
                &selected,
                bounded,
                &ready_attachment,
                originals.then_some(&mut attachments),
                &mut footer,
                &mut |item| {
                    if let Some(key) = item_key(&item) {
                        items.entry(key).or_default().push(item);
                    }
                },
            )?
        };
        *cache = Some(PreparedRecord {
            key,
            part: entry.part,
            record,
            attachments,
            items,
        });
    }
    let cached = cache.as_mut().expect("the entry's source was prepared");
    if originals {
        laid.original = cached
            .record
            .take()
            .map(|record| (record, cached.attachments.take()));
    }
    laid.items = cached.items.remove(&entry.entry.key).unwrap_or_default();
    laid.has_payload = !laid.items.is_empty();
    Ok(laid)
}

/// What a reading adds around laid-out entries: `continues` lines and
/// cards from composition, turn dividers, the context meter on model
/// headers, and for the raw view each record's stored bytes.
pub(super) fn decorate(
    cut: &super::SessionCut<'_>,
    services: &impl ReadServices,
    entry: &PageEntry,
    items: &mut Vec<ReadItem>,
    operation: &Context,
) -> Result<(), Error> {
    let reader = cut.shown.reader;
    let composed = &cut.reading.composed;
    let options = cut.reading.layout_options();
    let human_prompt = |entry: &IndexEntry| {
        entry.kind == EntryKind::Header
            && entry.written_by == polylogue_model::WrittenBy::Human
            && entry.prompt_kind == Some(polylogue_model::PromptKind::Prose)
    };
    let (ahead, after) = place_cards(cut, services, entry, operation)?;
    let PageEntry {
        part,
        seq: at,
        entry,
        ..
    } = entry;
    let (part, at) = (*part, *at);
    let mut before: Vec<ReadItem> = composed.before.get(&entry.key).cloned().unwrap_or_default();
    if options.turns() && human_prompt(entry) {
        let (number, calls) = turn(reader, composed, part, at)?;
        before.push(ReadItem {
            source: Source::record(entry.key.reference()),
            kind: ItemKind::Indicator {
                time: None,
                indicator: IndicatorKind::Turn,
                text: format!("turn {number} · {calls} calls"),
                expand: None,
            },
        });
    }
    if options.context_meter()
        && entry.written_by == polylogue_model::WrittenBy::Model
        && items
            .iter()
            .any(|item| matches!(item.kind, ItemKind::MessageHeader { .. }))
    {
        let meter = context_meter(reader, composed, part, at, entry)?;
        for item in items.iter_mut() {
            if let ItemKind::MessageHeader { header } = &mut item.kind {
                header.context = Some(match meter {
                    ContextMeter::Reported(tokens) => ValueState::known(tokens),
                    ContextMeter::Estimated(tokens) => ValueState::Inferred { value: tokens },
                    ContextMeter::Unknown => ValueState::Unknown {
                        reason: Some("no usage recorded".into()),
                    },
                });
            }
        }
    }
    if options.view == View::Raw {
        let record = match &entry.key {
            EntryKey::Message {
                message,
                block: None,
            } => Some((
                polylogue_store::items::RecordTable::Message,
                message.to_string(),
            )),
            EntryKey::Event { event } => {
                Some((polylogue_store::items::RecordTable::Event, event.clone()))
            }
            _ => None,
        };
        if let Some((table, id)) = record {
            let stored = reader.stored_record(table, &id)?.ok_or_else(|| {
                Error::not_yet_available(format!("{} has no stored record", entry.key.reference()))
            })?;
            let media_type = if stored.bytes.first() == Some(&b'{') {
                "application/json"
            } else {
                "application/octet-stream"
            };
            items.push(ReadItem {
                source: Source::record(entry.key.reference()),
                kind: ItemKind::Raw {
                    record: Box::new(RawRecord {
                        reference: entry.key.reference(),
                        input: stored.input,
                        media_type: media_type.into(),
                        bytes: stored.bytes,
                        document_source: None,
                    }),
                },
            });
        }
    }
    let mut joined = before;
    joined.extend(ahead);
    joined.append(items);
    joined.extend(after);
    *items = joined;
    Ok(())
}

/// The number of the turn a prompt opens, and the calls up to the next
/// prompt. Turns are counted over the composed reading within each part's
/// bounds; an inline spawned session numbers its own turns. The calls run
/// across the pieces of a part split at a spawning call.
fn turn(
    reader: &Reader<'_>,
    composed: &ComposedSession,
    part: usize,
    at: usize,
) -> Result<(u64, u64), Error> {
    let bounds = &composed.parts[part];
    let same = composed.same_context(part);
    let mut earlier = 0;
    for (index, other) in composed.parts[..part].iter().enumerate() {
        if same(other) {
            earlier += composed.count(
                reader,
                index,
                (other.start, other.end),
                EntryClass::is_prompt,
            )?;
        }
    }
    let number =
        earlier + composed.count(reader, part, (bounds.start, at), EntryClass::is_prompt)? + 1;
    let mut ranges = vec![(part, at + 1, bounds.end)];
    for (offset, other) in composed.parts[part + 1..].iter().enumerate() {
        if other.session == bounds.session {
            ranges.push((part + 1 + offset, other.start, other.end));
        }
    }
    let mut calls = 0;
    for (index, start, end) in ranges {
        if start >= end {
            continue;
        }
        let next = reader.item_find(
            composed.indexes[index].pk,
            ItemLookup::Prompt,
            start as u64..end as u64,
            true,
        )?;
        let end = next.map_or(end, |next| next as usize);
        calls += composed.count(reader, index, (start, end), EntryClass::is_call)?;
        if next.is_some() {
            break;
        }
    }
    Ok((number, calls))
}

/// The context meter of a model message: the provider-reported input of its
/// response, or else the estimate of every entry in context at it (since
/// the newest compaction, less the results a later microcompaction
/// removed), from the stored running sums.
fn context_meter(
    reader: &Reader<'_>,
    composed: &ComposedSession,
    part: usize,
    at: usize,
    entry: &IndexEntry,
) -> Result<ContextMeter, Error> {
    if let Some(tokens) = entry.context_tokens {
        return Ok(ContextMeter::Reported(tokens));
    }
    let same = composed.same_context(part);
    let mut ranges: Vec<(usize, usize, usize)> = composed
        .parts
        .iter()
        .enumerate()
        .take(part + 1)
        .filter(|(_, other)| same(other))
        .map(|(index, other)| {
            let end = if index == part {
                (at + 1).min(other.end)
            } else {
                other.end
            };
            (index, other.start, end)
        })
        .filter(|(_, start, end)| start < end)
        .collect();
    for which in (0..ranges.len()).rev() {
        let (index, start, end) = ranges[which];
        if let Some(boundary) = reader.item_find(
            composed.indexes[index].pk,
            ItemLookup::Compaction,
            start as u64..end as u64,
            false,
        )? {
            ranges.drain(..which);
            ranges[0].1 = boundary as usize + 1;
            break;
        }
    }
    let mut estimate: u64 = 0;
    for &(index, start, end) in &ranges {
        if start < end {
            estimate += composed
                .counts_at(reader, index, end)?
                .since(&composed.counts_at(reader, index, start)?)
                .tokens_full;
        }
    }
    // A microcompaction removes the results it names that came before it.
    let mut removed: HashSet<(usize, u64)> = HashSet::new();
    for &(index, start, end) in &ranges {
        if start >= end {
            continue;
        }
        let pk = composed.indexes[index].pk;
        for micro in
            reader.item_find_all(pk, ItemLookup::Microcompaction, start as u64..end as u64)?
        {
            let Some(cleared) = composed.entry(reader, index, micro as usize)? else {
                continue;
            };
            for call in &cleared.cleared {
                for &(other, other_start, other_end) in &ranges {
                    for stored in reader.item_calls(composed.indexes[other].pk, call)? {
                        let place = (other, stored.seq as usize);
                        if stored.entry.kind == EntryKind::Result
                            && (other_start..other_end).contains(&place.1)
                            && place < (index, micro as usize)
                            && removed.insert((other, stored.seq))
                        {
                            estimate = estimate.saturating_sub(stored.entry.tokens_full);
                        }
                    }
                }
            }
        }
    }
    Ok(if estimate == 0 {
        ContextMeter::Unknown
    } else {
        ContextMeter::Estimated(estimate)
    })
}

/// A card on a hidden spawning call travels before the next visible entry.
fn place_cards(
    cut: &super::SessionCut<'_>,
    services: &impl ReadServices,
    entry: &PageEntry,
    operation: &Context,
) -> Result<(Vec<ReadItem>, Vec<ReadItem>), Error> {
    let shown = &cut.shown;
    let reader = shown.reader;
    let composed = &cut.reading.composed;
    let options = cut.reading.layout_options();
    let mut placed = (Vec::new(), Vec::new());
    if composed.after.is_empty() {
        return Ok(placed);
    }
    // Only the edge of a fetched window can need a separate lookup.
    let previous = match entry.previous {
        Some(place) => Some(place),
        None => shown.last_before(entry.place())?.map(|entry| entry.place()),
    };
    for (part, card_slot) in composed.cards_through(previous, entry.place()) {
        let place = (part, card_slot.seq);
        // A spawned session's card shows its spawning call's objective.
        let call = if card_slot.kind == "spawn" {
            composed.entry(reader, place.0, place.1)?
        } else {
            None
        };
        let card = card(
            services,
            reader,
            &card_slot.kind,
            &card_slot.child,
            call.as_ref(),
            options.view,
            operation,
        )?;
        if entry.place() == place {
            placed.1.push(card);
        } else {
            placed.0.push(card);
        }
    }
    Ok(placed)
}

#[allow(clippy::too_many_arguments)]
fn project_layout(
    reader: &Reader<'_>,
    record: Record,
    facts: LayoutFacts,
    options: &ReadOptions,
    at: polylogue_model::Timestamp,
    selected: &dyn Fn(&Source) -> Result<bool, Error>,
    bounded: bool,
    ready_attachment: &crate::attachment_facts::ReadyAttachment<'_>,
    attachments: Option<&mut Option<AttachmentExport>>,
    footer: &mut ReadFooter,
    out: &mut dyn FnMut(ReadItem),
) -> Result<Option<ReadRecord>, Error> {
    // A context reading's entries were chosen from the index as members, so
    // each one laid out is selected; what it leaves out is said once, in
    // the reading's first lines.
    let mut record = record;
    // The index owns block membership. Preserve source ordinals and identity
    // while excluding evicted blocks from the original frame as well as layout.
    if (options.view == View::Context || bounded)
        && let Record::Message(row) = &mut record
    {
        let mut blocks = Vec::new();
        let mut ordinals = Vec::new();
        for (block, ordinal) in std::mem::take(&mut row.message.blocks)
            .into_iter()
            .zip(std::mem::take(&mut row.block_ordinals))
        {
            if selected(&Source::block(
                &row.message.id,
                &row.owner,
                ordinal,
                facts.inherited,
            ))? {
                blocks.push(block);
                ordinals.push(ordinal);
            }
        }
        row.message.blocks = blocks;
        row.block_ordinals = ordinals;
        row.injections
            .retain(|item| row.block_ordinals.binary_search(&item.block).is_ok());
    }
    let mut facts = facts;
    if options.view == View::Transcript
        && let Record::Message(row) = &record
        && let Some(card) = submitted_paste(reader, &row.message)?
    {
        facts.cards.push(card);
    }
    if options.view == View::Changes
        && let Record::Event(row) = &record
    {
        // Keep each observation at its event, never on an adjacent message
        // whose relationship to the hook the harness did not establish.
        if let Some(value) = polylogue_model::live::hook_repository_state(&row.event.data) {
            facts.cards.push(Card::Fields {
                title: format!("Repository at {}", row.event.kind),
                figures: vec![Figure {
                    name: "repository".into(),
                    value,
                    unit: None,
                }],
            });
        }
    }
    if options.annotations() {
        layout_facts::annotate(reader, &record, &mut facts, at, options.annotation_at())?;
    }
    let Some(mut record) = output::project(
        SelectedRecord::Original(Box::new(record)),
        options,
        &facts,
        false,
        footer,
    )?
    else {
        return Ok(None);
    };
    let attachments = if let Some(out) = attachments {
        *out = output::attachments(reader, &mut record)?;
        out.as_ref()
    } else {
        None
    };
    let layout = layout_facts::Layout {
        attachments,
        options,
        facts: &facts,
        selected,
        ready_attachment,
        per_item_source: true,
        backwards: false,
        page_start: None,
    };
    layout_facts::visit_parts(reader, &record, &layout, |item, _| {
        out(item);
        Ok(true)
    })?;
    Ok(Some(record))
}

/// Keep the submitted prompt separate from the transcript block. The
/// latter is exactly what the harness recorded, including its placeholder.
fn submitted_paste(
    reader: &Reader<'_>,
    message: &polylogue_model::Message,
) -> Result<Option<Card>, Error> {
    use polylogue_model::{Block, PromptKind, Role};
    if message.session.origin().as_str() != "claude-code"
        || message.role != Role::User
        || message.prompt_kind != Some(PromptKind::Prose)
        || !message
            .blocks
            .iter()
            .any(|block| matches!(block, Block::Text { text } if text.contains("[Pasted text #")))
    {
        return Ok(None);
    }
    let Some(id) = message
        .attrs
        .get("prompt_id")
        .and_then(|id| id.as_str())
        .filter(|id| !id.is_empty())
    else {
        return Ok(None);
    };
    let Some(hook) = reader.submitted_prompt(&message.session, id)? else {
        return Ok(None);
    };
    let Some(prompt) = hook
        .event
        .data
        .get("prompt")
        .and_then(|value| value.as_str())
        .filter(|text| !text.is_empty())
    else {
        return Ok(None);
    };
    Ok(Some(Card::Fields {
        title: "Prompt submitted before paste substitution".into(),
        figures: vec![
            Figure {
                name: "prompt".into(),
                value: ValueState::known(serde_json::json!(prompt)),
                unit: None,
            },
            Figure {
                name: "hook".into(),
                value: ValueState::known(serde_json::json!(hook.reference)),
                unit: None,
            },
            Figure {
                name: "sources".into(),
                value: ValueState::known(serde_json::json!(hook.identity.sources)),
                unit: None,
            },
        ],
    }))
}

#[cfg(test)]
mod tests;
