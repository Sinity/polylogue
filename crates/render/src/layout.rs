//! Relationships are supplied by the service, never inferred from order.
use polylogue_model::{Block, ErrorReason, ToolOutcome, WrittenBy, bundle::Record, read::*};
use serde_json::{Value, json};

/// One record's items, collected. Input must be the result of `project_record`.
pub fn layout_record(
    record: &Record,
    options: &ReadOptions,
    facts: &LayoutFacts,
) -> Result<Vec<ReadPart>, ReadError> {
    let mut parts = Vec::new();
    visit_record(record, options, facts, |item| {
        parts.push(ReadPart::Item(item));
        true
    })?;
    Ok(parts)
}
/// Lay out one original block supplied by the service, including an
/// off-page tool pair. The caller releases each pair after its callback ends.
pub fn visit_source_block(
    block: &SourceBlock,
    options: &ReadOptions,
    facts: &LayoutFacts,
    mut visit: impl FnMut(ReadItem) -> bool,
) -> Result<(), ReadError> {
    options.validate()?;
    let ordinal = block
        .source
        .block
        .ok_or_else(|| ReadError::invalid("source block needs its original ordinal"))?;
    block_items(
        &block.block,
        block.source.clone(),
        ordinal,
        options,
        facts,
        &mut visit,
    )?;
    Ok(())
}

/// Document root content before any blocks are decoded. Relationship
/// indicators belong to the caller; this does not construct a partial Document.
pub fn visit_document_root(
    reference: &str,
    options: &ReadOptions,
    facts: &LayoutFacts,
    mut visit: impl FnMut(ReadItem) -> bool,
) -> Result<(), ReadError> {
    options.validate()?;
    polylogue_model::read::document_view(options.view, reference)?;
    if options.view == View::Raw {
        return visit_raw(reference, facts, &mut visit);
    }
    root_text(&Source::record(reference), options, facts, &mut visit)?;
    Ok(())
}
/// The raw view: the original input bytes the service prepared.
fn visit_raw(
    reference: &str,
    facts: &LayoutFacts,
    visit: &mut impl FnMut(ReadItem) -> bool,
) -> Result<(), ReadError> {
    if facts.raw.is_empty() {
        return Err(ReadError::MissingPreparedData {
            view: View::Raw,
            facts: "original input bytes".into(),
            reference: reference.into(),
        });
    }
    for raw in &facts.raw {
        if !visit(ReadItem {
            source: Source::record(&raw.reference),
            kind: ItemKind::Raw {
                record: Box::new(raw.clone()),
            },
        }) {
            break;
        }
    }
    Ok(())
}
/// A session's card from its header facts.
fn session_card(
    row: &polylogue_model::bundle::SessionRecord,
    source: Source,
    facts: &LayoutFacts,
) -> ReadItem {
    ReadItem {
        source,
        kind: ItemKind::Card {
            card: Box::new(Card::Session {
                annotations: facts.annotations.clone(),
                session: Box::new(row.session.clone()),
                lineage_complete: facts.lineage_complete.clone(),
                open: None,
            }),
        },
    }
}
/// Visit one projected source record. Returning false stops layout without
/// visiting another block. There is no archive-sized collection or recursion.
pub(crate) fn visit_record(
    record: &Record,
    options: &ReadOptions,
    facts: &LayoutFacts,
    mut visit: impl FnMut(ReadItem) -> bool,
) -> Result<(), ReadError> {
    options.validate()?;
    if matches!(record, Record::TextFragment(_)) {
        return Err(ReadError::invalid("text fragment records are import-only"));
    }
    let reference = record.reference().unwrap_or("manifest");
    let source = Source::record(reference);
    if options.view == View::Raw {
        return visit_raw(reference, facts, &mut visit);
    }
    if !visit_before(&source, facts, &mut visit) {
        return Ok(());
    }
    let continues = match options.view {
        View::Overview => {
            if let Record::Session(row) = record {
                visit(session_card(row, source, facts));
            }
            return Ok(());
        }
        View::Live => {
            if facts.cards.is_empty() {
                return Err(ReadError::MissingPreparedData {
                    view: options.view,
                    facts: "live observation".into(),
                    reference: reference.into(),
                });
            }
            return Ok(());
        }
        View::Tree => {
            if let Record::Link(row) = record {
                visit(link_edge(row, source));
            }
            return Ok(());
        }
        _ => visit_content(record, source, options, facts, &mut visit)?,
    };
    if continues {
        for indicator in &facts.after {
            if !visit(indicator_item(indicator)) {
                break;
            }
        }
    }
    Ok(())
}
/// What comes before a record's content: the indicators placed before it,
/// what its context did not record or removed, and its prepared cards.
/// False when the visitor stopped.
fn visit_before(
    source: &Source,
    facts: &LayoutFacts,
    visit: &mut impl FnMut(ReadItem) -> bool,
) -> bool {
    for indicator in &facts.before {
        if !visit(indicator_item(indicator)) {
            return false;
        }
    }
    if let Some(context) = &facts.context {
        for reference in &context.not_recorded {
            if !visit(ReadItem {
                source: source.clone(),
                kind: ItemKind::Omission {
                    count: ValueState::NotRecorded,
                    unit: reference.clone(),
                    why: "not recorded in context".into(),
                    continue_call: None,
                },
            }) {
                return false;
            }
        }
        for reference in &context.evicted {
            if !visit(ReadItem {
                source: Source::record(reference),
                kind: ItemKind::Omission {
                    count: ValueState::known(1),
                    unit: "record".into(),
                    why: "removed from context".into(),
                    continue_call: None,
                },
            }) {
                return false;
            }
        }
        if !context.complete
            && !visit(ReadItem {
                source: source.clone(),
                kind: ItemKind::Omission {
                    count: ValueState::Unknown {
                        reason: context.reason.clone(),
                    },
                    unit: "context".into(),
                    why: context
                        .reason
                        .clone()
                        .unwrap_or_else(|| "context is incomplete".into()),
                    continue_call: None,
                },
            })
        {
            return false;
        }
    }
    for card in &facts.cards {
        if !visit(ReadItem {
            source: source.clone(),
            kind: ItemKind::Card {
                card: Box::new(card.clone()),
            },
        }) {
            return false;
        }
    }
    true
}
/// A message: its header, its text, then its blocks, with runs of empty
/// thinking blocks folded into one. False when the visitor stopped or the
/// message ends its record's layout.
fn visit_message(
    row: &polylogue_model::bundle::MessageRecord,
    source: Source,
    options: &ReadOptions,
    facts: &LayoutFacts,
    visit: &mut impl FnMut(ReadItem) -> bool,
) -> Result<bool, ReadError> {
    row.validate()
        .map_err(|e| ReadError::invalid(e.to_string()))?;
    let message = &row.message;
    let by = WrittenBy::of(message);
    let author = match by {
        WrittenBy::Human => {
            ValueState::known(if options.neutral_names { "user" } else { "you" }.into())
        }
        WrittenBy::Model => ValueState::known("model".into()),
        WrittenBy::Harness => {
            let label = format!("[{}]", message.session.origin());
            ValueState::known(
                if message.prompt_kind == Some(polylogue_model::PromptKind::CompactionSummary) {
                    format!("{label} compaction summary")
                } else {
                    label
                },
            )
        }
        WrittenBy::Tool => ValueState::known("[tool]".into()),
        WrittenBy::Unknown => ValueState::Unknown {
            reason: Some("author not established by source".into()),
        },
    };
    let mark = row
        .block_ordinals
        .iter()
        .zip(&message.blocks)
        .find_map(|(ordinal, block)| {
            let source = Source::block(&message.id, &message.session, *ordinal, facts.inherited);
            if matches!(block, Block::ToolCall { .. } | Block::ToolResult { .. })
                && let Some(pair) = facts.tool_pairs.get(ordinal)
            {
                if pair.emit_at != source.reference || options.tools() != Expansion::Full {
                    return None;
                }
                return pair
                    .result
                    .as_ref()
                    .filter(|result| presentation_text_visible(&result.block, options))
                    .and_then(|result| facts.alternates.mark_for(&result.source, options))
                    .cloned();
            }
            if !presentation_text_visible(block, options) {
                return None;
            }
            facts.alternates.mark_for(&source, options).cloned()
        })
        .or_else(|| {
            if by == WrittenBy::Harness && options.harness() != Expansion::Full {
                return None;
            }
            facts.alternates.mark_for(&source, options).cloned()
        });
    if !visit(ReadItem {
        source: source.clone(),
        kind: ItemKind::MessageHeader {
            header: Box::new(MessageHeader {
                time: TimeValue {
                    at: message.at,
                    evidence: message.time_accuracy(),
                },
                author,
                model: message
                    .model
                    .clone()
                    .map(ValueState::known)
                    .unwrap_or(ValueState::NotRecorded),
                annotations: if options.annotations() {
                    facts.annotations.clone()
                } else {
                    vec![]
                },
                alternate: mark,
                inherited: facts.inherited,
                branch: facts.branch.clone(),
                context: None,
            }),
        },
    }) {
        return Ok(false);
    }
    if (by != WrittenBy::Harness || options.harness() == Expansion::Full)
        && !root_text(&source, options, facts, visit)?
    {
        return Ok(false);
    }
    if by == WrittenBy::Harness && options.harness() == Expansion::Collapsed {
        let text = message
            .blocks
            .iter()
            .filter_map(Block::text)
            .next()
            .unwrap_or_default();
        visit(ReadItem {
            source,
            kind: ItemKind::Indicator {
                indicator: IndicatorKind::Harness,
                text: text
                    .lines()
                    .next()
                    .unwrap_or_default()
                    .chars()
                    .take(80)
                    .collect(),
                expand: facts.expand_inherited.clone().map(Box::new),
            },
        });
        // A collapsed harness message ends its record's layout.
        return Ok(false);
    }
    let envelope = AgentEnvelope::of(&message.blocks);
    let mut absent: Option<(Source, u64)> = None;
    for (index, (ordinal, block)) in row.block_ordinals.iter().zip(&message.blocks).enumerate() {
        let source = Source::block(&message.id, &message.session, *ordinal, facts.inherited);
        if let Some(envelope) = &envelope {
            if index == 0 {
                if !visit(ReadItem {
                    source,
                    kind: ItemKind::Indicator {
                        indicator: IndicatorKind::Harness,
                        text: envelope.heading(),
                        expand: None,
                    },
                }) {
                    return Ok(false);
                }
                continue;
            }
            if let Some(frame) = envelope.frame.as_ref().filter(|frame| frame.at == index) {
                if let Some(payload) = frame.payload
                    && !block_items(
                        &Block::Text {
                            text: payload.to_owned(),
                        },
                        source,
                        *ordinal,
                        options,
                        facts,
                        visit,
                    )?
                {
                    return Ok(false);
                }
                continue;
            }
        }
        let empty = matches!(
            block,
            Block::Thinking {
                text: None,
                summary: None,
                signature: None,
                redacted: false
            }
        ) || matches!(block,Block::Thinking {text:Some(text),summary:None,signature:None,redacted:false} if text.is_empty());
        if empty && options.thinking() != Expansion::None {
            if let Some((first, count)) = &mut absent
                && first.block.is_some_and(|first| first + *count == *ordinal)
            {
                *count += 1;
                continue;
            }
            if let Some((source, blocks)) = absent.take()
                && !visit(absent_thinking(source, blocks))
            {
                return Ok(false);
            }
            absent = Some((source, 1));
            continue;
        }
        if let Some((source, blocks)) = absent.take()
            && !visit(absent_thinking(source, blocks))
        {
            return Ok(false);
        }
        if !block_items(block, source, *ordinal, options, facts, visit)? {
            return Ok(false);
        }
    }
    if let Some((source, blocks)) = absent
        && !visit(absent_thinking(source, blocks))
    {
        return Ok(false);
    }
    Ok(true)
}
/// A message between Codex agents or threads: its first block names the
/// author and recipient. Between agents of one thread tree a text block
/// frames the rest; the frame is the harness's routing, shown once as a
/// heading.
struct AgentEnvelope<'a> {
    from: &'a str,
    to: &'a str,
    frame: Option<AgentFrame<'a>>,
}

/// `Message Type: …`, `Task name: …`, `Sender: …` and `Payload:` lines. Only
/// a payload that is present is shown as text (an encrypted body follows as
/// its own block).
struct AgentFrame<'a> {
    kind: &'a str,
    task: &'a str,
    sender: &'a str,
    /// The index of the framing text block.
    at: usize,
    payload: Option<&'a str>,
}

impl<'a> AgentFrame<'a> {
    fn of(at: usize, block: &'a Block) -> Option<Self> {
        let Block::Text { text } = block else {
            return None;
        };
        let rest = text.strip_prefix("Message Type: ")?;
        let (kind, rest) = rest.split_once('\n')?;
        let (task, rest) = rest.strip_prefix("Task name: ")?.split_once('\n')?;
        let (sender, rest) = rest.strip_prefix("Sender: ")?.split_once('\n')?;
        let payload = rest.strip_prefix("Payload:")?;
        let payload = payload.strip_prefix('\n').unwrap_or(payload);
        Some(Self {
            kind,
            task,
            sender,
            at,
            payload: (!payload.trim().is_empty()).then_some(payload),
        })
    }
}

impl<'a> AgentEnvelope<'a> {
    fn of(blocks: &'a [Block]) -> Option<Self> {
        let Some(Block::Other { type_name, data }) = blocks.first() else {
            return None;
        };
        if type_name != "agent_message" {
            return None;
        }
        let frame = blocks
            .iter()
            .enumerate()
            .skip(1)
            .find_map(|(at, block)| AgentFrame::of(at, block));
        let named = |field: &str| data.get(field).and_then(Value::as_str);
        Some(Self {
            from: named("author").or(frame.as_ref().map(|frame| frame.sender))?,
            to: named("recipient").or(frame.as_ref().map(|frame| frame.task))?,
            frame,
        })
    }

    fn heading(&self) -> String {
        match &self.frame {
            Some(frame) => format!(
                "agent message {} from {} to {}",
                frame.kind, frame.sender, frame.task
            ),
            None => format!("agent message from {} to {}", self.from, self.to),
        }
    }
}

/// A record's content in the views that show content. False when the
/// visitor stopped, and then the indicators placed after it are not visited.
fn visit_content(
    record: &Record,
    source: Source,
    options: &ReadOptions,
    facts: &LayoutFacts,
    visit: &mut impl FnMut(ReadItem) -> bool,
) -> Result<bool, ReadError> {
    let item = match record {
        Record::Message(row) => return visit_message(row, source, options, facts, visit),
        Record::Document(row) => {
            let mut continuing = true;
            visit_document_root(&row.reference, options, facts, |item| {
                continuing = visit(item);
                continuing
            })?;
            if !continuing {
                return Ok(false);
            }
            for (ordinal, block) in row.document.blocks.iter().enumerate() {
                let source = Source {
                    reference: row.reference.clone(),
                    block: Some(ordinal as u64),
                    ..source.clone()
                };
                if !block_items(block, source, ordinal as u64, options, facts, visit)? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        Record::Session(row) if options.view != View::Changes => {
            let accepted = visit(session_card(row, source.clone(), facts));
            return Ok(accepted && root_text(&source, options, facts, visit)?);
        }
        Record::Event(row) if options.view != View::Changes => {
            let kind = match event_indicator(&row.event) {
                Some((indicator, text)) => ItemKind::Indicator {
                    indicator,
                    text,
                    expand: None,
                },
                None => ItemKind::Other {
                    type_name: row.event.kind.clone(),
                    data: json!({"event":row.event,"identity":row.identity}),
                },
            };
            ReadItem { source, kind }
        }
        Record::Annotation(row) if options.annotations() => ReadItem {
            source,
            kind: ItemKind::Other {
                type_name: "annotation".into(),
                data: annotation_data(json!({"record":row}), facts),
            },
        },
        Record::Authored(row) if options.annotations() => ReadItem {
            source,
            kind: ItemKind::Other {
                type_name: "authored".into(),
                data: annotation_data(json!({"record":row,"selection":facts.authored}), facts),
            },
        },
        _ => return Ok(true),
    };
    Ok(visit(item))
}
fn link_edge(row: &polylogue_model::bundle::LinkRecord, source: Source) -> ReadItem {
    ReadItem {
        source,
        kind: ItemKind::Card {
            card: Box::new(Card::LinkEdge {
                from: format!("session:{}", row.link.parent),
                to: format!("session:{}", row.link.child),
                relation: row.link.kind.as_str().into(),
                reason: row.link.reason.map(|reason| reason.as_str().into()),
                branch_point: row
                    .link
                    .branch_point
                    .as_ref()
                    .map(|at| polylogue_model::message_reference(&at.to_string())),
                spawning_call: row.link.call_id.clone(),
                copies_prefix: row.link.copies_prefix,
                cross_link: false,
            }),
        },
    }
}
fn indicator_item(indicator: &PreparedIndicator) -> ReadItem {
    ReadItem {
        source: indicator.source.clone(),
        kind: ItemKind::Indicator {
            indicator: indicator.kind,
            text: indicator.text.clone(),
            expand: indicator.expand.clone().map(Box::new),
        },
    }
}
fn block_items(
    block: &Block,
    source: Source,
    ordinal: u64,
    options: &ReadOptions,
    facts: &LayoutFacts,
    visit: &mut impl FnMut(ReadItem) -> bool,
) -> Result<bool, ReadError> {
    if !options.view.block_kinds().contains(&block.kind()) {
        return Ok(true);
    }
    if !facts.tool_pairs.contains_key(&ordinal)
        && presentation_text_visible(block, options)
        && !alternate_indicator(&source, options, facts, visit)
    {
        return Ok(false);
    }
    let presented = presentation_block(block, &source, options, facts)?;
    let block = presented.as_ref();
    let kind = match block {
        Block::Text { text } => ItemKind::Text { text: text.clone() },
        Block::Thinking {
            text,
            summary,
            redacted,
            signature,
        } => {
            if options.thinking() == Expansion::None {
                return Ok(true);
            }
            // The reasoning when it was kept, else its summary.
            let content = match (text, summary) {
                (Some(text), _) if options.thinking() == Expansion::Full => {
                    ThinkingContent::Text { text: text.clone() }
                }
                (None, Some(summary)) if options.thinking() == Expansion::Full => {
                    ThinkingContent::Summary {
                        text: summary.clone(),
                    }
                }
                (Some(_), _) => ThinkingContent::Collapsed,
                (None, Some(_)) => ThinkingContent::CollapsedSummary,
                (None, None) if *redacted => ThinkingContent::Redacted,
                (None, None) if signature.is_some() => ThinkingContent::Encrypted,
                (None, None) => ThinkingContent::Absent { blocks: 1 },
            };
            ItemKind::Thinking {
                words: text
                    .as_ref()
                    .or(summary.as_ref())
                    .map(|text| ValueState::known(text.split_whitespace().count() as u64))
                    .unwrap_or_default(),
                content,
            }
        }
        Block::ToolCall { .. } | Block::ToolResult { .. } => {
            if options.tools() == Expansion::None {
                return Ok(true);
            }
            if let Some(pair) = facts.tool_pairs.get(&ordinal) {
                pair.validate()?;
                if pair.emit_at != source.reference {
                    return Ok(true);
                }
                let result = pair
                    .result
                    .as_ref()
                    .map(|result| presentation_block(&result.block, &result.source, options, facts))
                    .transpose()?;
                if options.tools() == Expansion::Full
                    && let Some(result) = &pair.result
                    && !alternate_indicator(&result.source, options, facts, visit)
                {
                    return Ok(false);
                }
                let mut call = call_item(
                    &pair.call.block,
                    result.as_deref(),
                    options.tools() == Expansion::Full,
                    pair.running,
                );
                if !matches!(pair.duration_ms, ValueState::Unknown { .. }) {
                    call.duration_ms = pair.duration_ms.clone();
                }
                call.error_line = pair.error_line.clone().or(call.error_line);
                call.child = pair.child.clone().map(Box::new);
                call.edit = pair.edit.clone();
                call.output_file = pair.output_file.clone();
                call.result_source = pair.result.as_ref().map(|r| r.source.clone());
                excerpt_output(
                    &mut call,
                    options.output_lines(),
                    facts.output_calls.get(&ordinal),
                );
                if !visit(ReadItem {
                    source: pair.call.source.clone(),
                    kind: ItemKind::Call {
                        call: Box::new(call),
                    },
                }) {
                    return Ok(false);
                }
                if let Some(result) = &pair.result {
                    return result_extras(&result.block, &result.source, options, facts, visit);
                }
                return Ok(true);
            }
            let mut call = match block {
                Block::ToolCall { .. } => {
                    call_item(block, None, options.tools() == Expansion::Full, false)
                }
                _ => call_item(
                    &Block::ToolCall {
                        written_text: None,
                        call_id: None,
                        tool: None,
                        action: Default::default(),
                        input: Value::Null,
                        command: None,
                        path: None,
                        run_by_script: false,
                    },
                    Some(block),
                    options.tools() == Expansion::Full,
                    false,
                ),
            };
            call.orphan = matches!(block, Block::ToolResult { .. });
            if call.orphan {
                // No call was recorded, so there is no input to show.
                call.input = None;
            }
            excerpt_output(
                &mut call,
                options.output_lines(),
                facts.output_calls.get(&ordinal),
            );
            if !visit(ReadItem {
                source: source.clone(),
                kind: ItemKind::Call {
                    call: Box::new(call),
                },
            }) {
                return Ok(false);
            }
            return result_extras(block, &source, options, facts, visit);
        }
        Block::Image(attachment) | Block::File(attachment) => {
            attachment_kind(attachment, &source, 0, facts)?
        }
        // The ciphertext stays in the stored record and is no reading.
        Block::Encrypted { .. } => ItemKind::Omission {
            count: ValueState::known(1),
            unit: "message body".into(),
            why: "encrypted by the harness".into(),
            continue_call: None,
        },
        Block::Other { type_name, data } => ItemKind::Other {
            type_name: type_name.clone(),
            data: data.clone(),
        },
    };
    Ok(visit(ReadItem { source, kind }))
}
fn attachment_kind(
    attachment: &polylogue_model::Attachment,
    source: &Source,
    index: usize,
    facts: &LayoutFacts,
) -> Result<ItemKind, ReadError> {
    let prepared = facts
        .attachments
        .get(&source.reference)
        .and_then(|blocks| source.block.and_then(|ordinal| blocks.get(&ordinal)))
        .and_then(|attachments| attachments.get(index));
    let inline_bytes = prepared.and_then(|prepared| prepared.inline_bytes.clone());
    let verified_hash = prepared.and_then(|prepared| prepared.verified_hash);
    if attachment
        .blob
        .zip(verified_hash)
        .is_some_and(|(source, verified)| source != verified)
    {
        return Err(ReadError::invalid(
            "verified attachment hash disagrees with its stored blob hash",
        ));
    }
    if let Some(bytes) = &inline_bytes
        && attachment.blob.or(verified_hash) != Some(polylogue_model::BlobHash::of(bytes))
    {
        return Err(ReadError::invalid(
            "attachment inline bytes do not match the stored or verified content hash",
        ));
    }
    Ok(ItemKind::Attachment {
        attachment: Box::new(attachment.clone()),
        supplied_by: prepared.map(|p| p.supplied_by.clone()).unwrap_or_default(),
        availability: prepared.map(|p| p.availability.clone()).unwrap_or_default(),
        link: prepared.and_then(|p| p.link.clone()),
        inline_bytes,
        verified_hash,
        open: prepared.and_then(|p| p.open.clone()),
    })
}

fn result_extras(
    block: &Block,
    source: &Source,
    options: &ReadOptions,
    facts: &LayoutFacts,
    visit: &mut impl FnMut(ReadItem) -> bool,
) -> Result<bool, ReadError> {
    if let Block::ToolResult {
        data, attachments, ..
    } = block
    {
        if options.tools() == Expansion::Full
            && let Some(data) = data
            && !visit(ReadItem {
                source: source.clone(),
                kind: ItemKind::Other {
                    type_name: "tool result data".into(),
                    data: data.clone(),
                },
            })
        {
            return Ok(false);
        }
        for (index, attachment) in attachments.iter().enumerate() {
            if !visit(ReadItem {
                source: source.clone(),
                kind: attachment_kind(attachment, source, index, facts)?,
            }) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}
fn call_item(call: &Block, result: Option<&Block>, full: bool, running: bool) -> CallItem {
    let Block::ToolCall {
        call_id,
        tool,
        action,
        input,
        command,
        path,
        ..
    } = call
    else {
        unreachable!("validated call")
    };
    let target = command.clone().or_else(|| path.clone()).or_else(|| {
        input
            .as_object()
            .and_then(|o| o.values().find_map(Value::as_str).map(str::to_owned))
    });
    let (outcome, exit, duration_ms, output) = match result {
        Some(Block::ToolResult {
            outcome,
            reported_duration_ms,
            output,
            ..
        }) => {
            let (state, exit) = match outcome {
                ToolOutcome::Ok => (ValueState::known("ok".into()), None),
                ToolOutcome::Error { reason } => (
                    ValueState::known("error".into()),
                    match reason {
                        Some(ErrorReason::ExitCode(code)) => Some(*code),
                        _ => None,
                    },
                ),
                ToolOutcome::NoResult => (
                    ValueState::Unknown {
                        reason: Some("no result recorded".into()),
                    },
                    None,
                ),
                ToolOutcome::Unknown { reason } => (
                    ValueState::Unknown {
                        reason: Some(reason.describe().into()),
                    },
                    None,
                ),
            };
            (
                state,
                exit,
                reported_duration_ms
                    .map(ValueState::known)
                    .unwrap_or_default(),
                if full { output.clone() } else { None },
            )
        }
        _ => (
            if running {
                ValueState::Pending
            } else {
                ValueState::Unknown {
                    reason: Some("no result recorded".into()),
                }
            },
            None,
            ValueState::default(),
            None,
        ),
    };
    CallItem {
        orphan: false,
        call_id: call_id.clone().or_else(|| match result {
            Some(Block::ToolResult { call_id, .. }) => call_id.clone(),
            _ => None,
        }),
        tool: tool.clone().map(ValueState::known).unwrap_or_default(),
        target: target.map(ValueState::known).unwrap_or_default(),
        action: *action,
        outcome,
        exit,
        duration_ms,
        error_line: match result {
            Some(Block::ToolResult {
                outcome:
                    ToolOutcome::Error {
                        reason: Some(reason),
                    },
                ..
            }) => Some(match reason {
                ErrorReason::ExitCode(0) => "exit 0 but marked error".into(),
                ErrorReason::ExitCode(code) => format!("exit {code}"),
                ErrorReason::Denied(reason) => format!("denied ({reason})"),
                ErrorReason::Interrupted => "interrupted".into(),
                ErrorReason::TimedOut => "timed out".into(),
            }),
            _ => None,
        },
        input: full.then(|| input.clone()),
        output,
        output_excerpt: None,
        output_file: None,
        result_source: None,
        child: None,
        edit: None,
    }
}

/// Kept lines and each long line's kept ends remain substrings of the original.
/// Every omitted interval names original Unicode offsets and counts.
fn excerpt_output(call: &mut CallItem, lines: u64, open: Option<&ReadyCall>) {
    if lines == 0 {
        return;
    }
    let Some(output) = &call.output else { return };
    let source_lines: Vec<&str> = output.split_inclusive('\n').collect();
    let n = usize::try_from(lines).unwrap_or(usize::MAX);
    let trim_lines = n < source_lines.len().div_ceil(2);
    let mut parts = Vec::new();
    let mut offset = 0u64;
    let mut omitted = false;
    for (index, line) in source_lines.iter().enumerate() {
        let count = line.chars().count() as u64;
        if trim_lines && index >= n && index < source_lines.len() - n {
            match parts.last_mut() {
                Some(OutputPart::Omission {
                    lines,
                    characters,
                    until,
                    ..
                }) => {
                    *lines += 1;
                    *characters += count;
                    *until += count;
                }
                _ => parts.push(OutputPart::Omission {
                    lines: 1,
                    characters: count,
                    from: offset,
                    until: offset + count,
                }),
            }
            omitted = true;
            offset += count;
            continue;
        }
        let content_characters = line.strip_suffix('\n').unwrap_or(line).chars().count();
        if content_characters > 4000 {
            let from = line
                .char_indices()
                .nth(2000)
                .map(|(i, _)| i)
                .expect("long line");
            let tail = line
                .char_indices()
                .rev()
                .nth(1999)
                .map(|(i, _)| i)
                .expect("long line");
            let before = &line[..from];
            let middle = &line[from..tail];
            let after = &line[tail..];
            let first = before.chars().count() as u64;
            let missing = middle.chars().count() as u64;
            append_output_text(&mut parts, before, offset, offset + first);
            parts.push(OutputPart::Omission {
                lines: 0,
                characters: missing,
                from: offset + first,
                until: offset + first + missing,
            });
            append_output_text(&mut parts, after, offset + first + missing, offset + count);
            omitted = true;
        } else {
            append_output_text(&mut parts, line, offset, offset + count);
        }
        offset += count;
    }
    if omitted {
        call.output_excerpt = Some(OutputExcerpt {
            parts,
            open: open.cloned(),
        });
        call.output = None;
    }
}
fn append_output_text(parts: &mut Vec<OutputPart>, text: &str, from: u64, until: u64) {
    if let Some(OutputPart::Text {
        text: previous,
        until: end,
        ..
    }) = parts.last_mut()
    {
        previous.push_str(text);
        *end = until;
    } else {
        parts.push(OutputPart::Text {
            text: text.into(),
            from,
            until,
        });
    }
}

fn absent_thinking(source: Source, blocks: u64) -> ReadItem {
    ReadItem {
        source,
        kind: ItemKind::Thinking {
            words: ValueState::NotRecorded,
            content: ThinkingContent::Absent { blocks },
        },
    }
}

/// Whether a text body is visible after the view filter. Record membership,
/// harness authorship and branch visibility remain decided by the view filter.
fn presentation_text_visible(block: &Block, options: &ReadOptions) -> bool {
    options.text_kind_visible(block.kind())
        && matches!(
            block,
            Block::Text { .. }
                | Block::Thinking { text: Some(_), .. }
                | Block::ToolResult {
                    output: Some(_),
                    ..
                }
        )
}
/// Keep a mapped body together in the same text item so the pager still
/// sees one source and can split an arbitrarily long translation.
fn beside(original: &str, alternate: &str) -> String {
    let mut table = String::from("| Original | Alternate |\n| --- | --- |");
    let mut left = original.split('\n');
    let mut right = alternate.split('\n');
    let cell = |text: &str| {
        text.replace('\\', "\\\\")
            .replace('|', "\\|")
            .replace('\r', "&#13;")
    };
    loop {
        let pair = (left.next(), right.next());
        if pair == (None, None) {
            break;
        }
        table.push_str("\n| ");
        table.push_str(&cell(pair.0.unwrap_or_default()));
        table.push_str(" | ");
        table.push_str(&cell(pair.1.unwrap_or_default()));
        table.push_str(" |");
    }
    table
}

fn presentation_block<'a>(
    block: &'a Block,
    source: &Source,
    options: &ReadOptions,
    facts: &LayoutFacts,
) -> Result<std::borrow::Cow<'a, Block>, ReadError> {
    use std::borrow::Cow;
    if !presentation_text_visible(block, options) {
        return Ok(Cow::Borrowed(block));
    }
    let text = match block {
        Block::Text { text }
        | Block::Thinking {
            text: Some(text), ..
        }
        | Block::ToolResult {
            output: Some(text), ..
        } => text,
        _ => return Ok(Cow::Borrowed(block)),
    };
    match facts.alternates.apply(source, text, options)? {
        Cow::Borrowed(_) => Ok(Cow::Borrowed(block)),
        Cow::Owned(replacement) => {
            let text = if options.beside {
                beside(text, &replacement)
            } else {
                replacement
            };
            let mut presented = block.clone();
            match &mut presented {
                Block::Text { text: field }
                | Block::Thinking {
                    text: Some(field), ..
                }
                | Block::ToolResult {
                    output: Some(field),
                    ..
                } => *field = text,
                _ => unreachable!("text body kind is unchanged"),
            }
            Ok(Cow::Owned(presented))
        }
    }
}
fn alternate_indicator(
    source: &Source,
    options: &ReadOptions,
    facts: &LayoutFacts,
    visit: &mut impl FnMut(ReadItem) -> bool,
) -> bool {
    let mut shown = std::collections::BTreeSet::new();
    for (original, alternate) in facts.alternates.for_source(source) {
        if !shown.insert(original) || !alternate.is_active(options) {
            continue;
        }
        if !visit(ReadItem {
            source: source.clone(),
            kind: ItemKind::Indicator {
                indicator: IndicatorKind::Alternate,
                text: format!(
                    "[alternate {} · {} · {}{}{}]",
                    alternate.mark.key,
                    alternate
                        .relations
                        .iter()
                        .map(|relation| relation.as_str())
                        .collect::<Vec<_>>()
                        .join(", "),
                    alternate.mark.reference,
                    if alternate
                        .relations
                        .contains(&polylogue_model::AlternateRelation::Omits)
                        && alternate
                            .relations
                            .iter()
                            .any(|relation| *relation != polylogue_model::AlternateRelation::Omits)
                    {
                        " · partly omitted"
                    } else {
                        ""
                    },
                    if alternate.mark.stale {
                        " · alternate of an earlier text"
                    } else {
                        ""
                    }
                ),
                expand: alternate.mark.show_original.clone().map(Box::new),
            },
        }) {
            return false;
        }
    }
    true
}

/// The service supplies this placeholder only after checking that the source
/// text is accessible and empty. It represents no stored block and never
/// resolves source access.
fn root_text(
    source: &Source,
    options: &ReadOptions,
    facts: &LayoutFacts,
    visit: &mut impl FnMut(ReadItem) -> bool,
) -> Result<bool, ReadError> {
    if !options
        .view
        .block_kinds()
        .contains(&polylogue_model::BlockKind::Text)
    {
        return Ok(true);
    }
    let text = facts.alternates.apply(source, "", options)?;
    if matches!(text, std::borrow::Cow::Borrowed(_)) {
        return Ok(true);
    }
    if !alternate_indicator(source, options, facts, visit) {
        return Ok(false);
    }
    Ok(visit(ReadItem {
        source: source.clone(),
        kind: ItemKind::Text {
            text: text.into_owned(),
        },
    }))
}

/// Context boundaries and other in-place events read as one line at their
/// position; figures the source did not record say so.
pub(crate) fn event_indicator(event: &polylogue_model::Event) -> Option<(IndicatorKind, String)> {
    let tokens = crate::measures::tokens;
    match event.kind.as_str() {
        "compaction" => {
            let boundary: polylogue_model::CompactionBoundary =
                serde_json::from_value(event.data.clone()).ok()?;
            let before = boundary.pre_tokens;
            let after = boundary.post_tokens;
            let trigger = boundary.trigger;
            let figures = match (before, after) {
                (Some(before), Some(after)) => {
                    format!("{} → {} tokens", tokens(before), tokens(after))
                }
                (Some(before), None) => format!("{} tokens before", tokens(before)),
                (None, Some(after)) => format!("{} tokens after", tokens(after)),
                _ => "tokens not recorded".into(),
            };
            let mut text = format!("compacted ({figures})");
            if let Some(trigger) = trigger {
                text.push_str(" · ");
                text.push_str(&trigger);
            }
            text.push_str(&match boundary.evicted.as_deref() {
                None => " · removed messages not recorded".to_owned(),
                Some([]) => " · no messages removed".to_owned(),
                Some([_]) => " · 1 message removed".to_owned(),
                Some(removed) => format!(" · {} messages removed", removed.len()),
            });
            Some((IndicatorKind::Compacted, text))
        }
        "microcompaction" => {
            let boundary: polylogue_model::MicrocompactionBoundary =
                serde_json::from_value(event.data.clone()).ok()?;
            let saved = boundary.tokens_saved;
            // An empty list means the harness named none, not that none were removed.
            let removed = match boundary.removed_calls.len() {
                0 => String::new(),
                count => format!("{count} "),
            };
            Some((
                IndicatorKind::Microcompacted,
                match saved {
                    Some(saved) => format!(
                        "{removed}tool results removed from context (−{} tokens)",
                        tokens(saved)
                    ),
                    None => format!("{removed}tool results removed from context"),
                },
            ))
        }
        _ => None,
    }
}

fn annotation_data(mut data: serde_json::Value, facts: &LayoutFacts) -> serde_json::Value {
    if !facts.methods.is_empty() {
        data["methods"] = json!(facts.methods);
    }
    if !facts.resolutions.is_empty() {
        data["resolutions"] = json!(facts.resolutions);
        data["calibration_count"] = json!(
            facts
                .resolutions
                .values()
                .filter(|r| matches!(
                    r,
                    polylogue_model::read::ForecastResolution::Eligible { .. }
                ))
                .count()
        );
    }
    if !facts.rubric_progress.is_empty() {
        data["rubric_progress"] = json!(facts.rubric_progress);
    }
    if !facts.registrations.is_empty() {
        data["registrations"] = json!(facts.registrations);
    }
    if !facts.checks.is_empty() {
        data["checks"] = json!(facts.checks);
    }
    data
}
