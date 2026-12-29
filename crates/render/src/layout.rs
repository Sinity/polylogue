//! Relationships are supplied by the service, never inferred from order.
use polylogue_model::cloud::{CLOUD_SNAPSHOT_EVENT, Snapshot};
use polylogue_model::{
    Block, ErrorReason, JsonExt as _, ToolOutcome, WrittenBy, bundle::Record, read::*,
};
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
    match options.view {
        View::Overview => {
            if let Record::Session(row) = record {
                visit(session_card(row, source, facts));
            }
        }
        View::Live => {
            if facts.cards.is_empty() {
                return Err(ReadError::MissingPreparedData {
                    view: options.view,
                    facts: "live observation".into(),
                    reference: reference.into(),
                });
            }
        }
        View::Tree => {
            if let Record::Link(row) = record {
                visit(link_edge(row, source));
            }
        }
        _ => {
            visit_content(record, source, options, facts, &mut visit)?;
        }
    }
    Ok(())
}
/// The prepared cards before a record's content. False when the visitor
/// stopped.
fn visit_before(
    source: &Source,
    facts: &LayoutFacts,
    visit: &mut impl FnMut(ReadItem) -> bool,
) -> bool {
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
                    .filter(|result| visible_text(&result.block, options).is_some())
                    .and_then(|result| facts.alternates.mark_for(&result.source, options))
                    .cloned();
            }
            visible_text(block, options)?;
            facts.alternates.mark_for(&source, options).cloned()
        })
        .or_else(|| {
            if by == WrittenBy::Harness && options.harness() != Expansion::Full {
                return None;
            }
            facts.alternates.mark_for(&source, options).cloned()
        });
    if !visit(ReadItem {
        source: Source {
            message: Some(message.id.clone()),
            source_session: Some(message.session.clone()),
            ..source.clone()
        },
        kind: ItemKind::MessageHeader {
            header: Box::new(MessageHeader {
                role: message.role,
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
    for note in &facts.notes {
        if !visit(ReadItem {
            source: source.clone(),
            kind: ItemKind::Indicator {
                time: None,
                indicator: IndicatorKind::Harness,
                text: note.clone(),
                expand: None,
            },
        }) {
            return Ok(false);
        }
    }
    // What a record leaves out takes one line itself, and has no text that
    // could stand for it.
    let collapsed = by == WrittenBy::Harness
        && options.harness() == Expansion::Collapsed
        && (message.blocks.is_empty()
            || message
                .blocks
                .iter()
                .any(|block| block.omission().is_none()));
    if (by != WrittenBy::Harness || options.harness() == Expansion::Full)
        && !root_text(&source, options, facts, visit)?
    {
        return Ok(false);
    }
    if collapsed {
        let text = message
            .blocks
            .iter()
            .filter_map(Block::text)
            .next()
            .unwrap_or_default();
        visit(ReadItem {
            source,
            kind: ItemKind::Indicator {
                time: None,
                indicator: IndicatorKind::Harness,
                text: text
                    .lines()
                    .next()
                    .unwrap_or_default()
                    .chars()
                    .take(80)
                    .collect(),
                expand: None,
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
                        time: None,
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
                        Source {
                            text_start: Some(frame.payload_start),
                            ..source
                        },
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
    payload_start: u64,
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
            payload_start: (text.len() - payload.len()) as u64,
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
            let kind = match event_indicator(&row.event, &facts.notes) {
                Some((indicator, text)) => ItemKind::Indicator {
                    time: Some(TimeValue {
                        at: row.event.at,
                        evidence: row.event.time_accuracy(),
                    }),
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
fn block_items(
    block: &Block,
    mut source: Source,
    ordinal: u64,
    options: &ReadOptions,
    facts: &LayoutFacts,
    visit: &mut impl FnMut(ReadItem) -> bool,
) -> Result<bool, ReadError> {
    if matches!(
        options.view,
        View::Dialogue | View::Transcript | View::Context
    ) {
        let mut links = provider_citations(block).peekable();
        if links.peek().is_some() {
            for (title, url) in links {
                if !visit(ReadItem {
                    source: source.clone(),
                    kind: ItemKind::ProviderCitation {
                        title: title.map(str::to_owned),
                        url: url.into(),
                    },
                }) {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
    }
    if !options.view.block_kinds().contains(&block.kind()) {
        return Ok(true);
    }
    if !facts.tool_pairs.contains_key(&ordinal)
        && visible_text(block, options).is_some()
        && !alternate_indicator(&source, options, facts, visit)
    {
        return Ok(false);
    }
    let replacement = alternate_text(block, &source, options, facts)?;
    let kind = match block {
        Block::Text { text } => {
            source.text_start = (source.message.is_some() && replacement.is_none())
                .then_some(source.text_start.unwrap_or(0));
            ItemKind::Text {
                text: replacement.unwrap_or_else(|| text.clone()),
            }
        }
        Block::Thinking {
            text,
            summary,
            redacted,
            signature,
        } => {
            if options.thinking() == Expansion::None {
                return Ok(true);
            }
            let words = replacement
                .as_ref()
                .or(text.as_ref())
                .or(summary.as_ref())
                .map(|text| ValueState::known(text.split_whitespace().count() as u64))
                .unwrap_or_default();
            // The reasoning when it was kept, else its summary.
            let content = match (text, summary) {
                (Some(text), _) if options.thinking() == Expansion::Full => ThinkingContent::Text {
                    text: replacement.unwrap_or_else(|| text.clone()),
                },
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
            ItemKind::Thinking { words, content }
        }
        Block::ToolCall { .. } | Block::ToolResult { .. } => {
            if options.tools() == Expansion::None {
                return Ok(true);
            }
            let pair = facts.tool_pairs.get(&ordinal);
            let (call, result, replacement) = if let Some(pair) = pair {
                pair.validate()?;
                if pair.emit_at != source.reference {
                    return Ok(true);
                }
                let result = pair.result.as_ref().map(|r| (&r.block, &r.source));
                let replacement = if let Some((block, source)) = result {
                    let replacement = alternate_text(block, source, options, facts)?;
                    if options.tools() == Expansion::Full
                        && !alternate_indicator(source, options, facts, visit)
                    {
                        return Ok(false);
                    }
                    replacement
                } else {
                    None
                };
                (Some(&pair.call.block), result, replacement)
            } else if matches!(block, Block::ToolCall { .. }) {
                (Some(block), None, None)
            } else {
                (None, Some((block, &source)), replacement)
            };
            let mut call = call_item(call, result.map(|(block, _)| block), replacement, options);
            if let Some(pair) = pair {
                if let Some(outcome) = &pair.outcome {
                    (call.outcome, call.exit) = outcome_state(outcome);
                    call.error_line = failure_text(outcome);
                }
                if !matches!(pair.duration_ms, ValueState::Unknown { .. }) {
                    call.duration_ms = pair.duration_ms.clone();
                }
                call.error_line = pair.error_line.clone().or(call.error_line);
                call.output_file = pair.output_file.clone();
                call.result_source = pair.result.as_ref().map(|r| r.source.clone());
            }
            if !visit(ReadItem {
                source: pair.map_or(&source, |p| &p.call.source).clone(),
                kind: ItemKind::Call {
                    call: Box::new(call),
                },
            }) {
                return Ok(false);
            }
            return match result {
                Some((block, source)) => result_extras(block, source, options, visit),
                None => Ok(true),
            };
        }
        Block::Image(attachment) | Block::File(attachment) => attachment_item(attachment),
        // The ciphertext stays in the stored record and is no reading.
        Block::Encrypted { .. } => ItemKind::Omission {
            count: ValueState::known(1),
            unit: "message body".into(),
            why: "encrypted by the harness".into(),
            continue_call: None,
        },
        Block::Other { type_name, data } if type_name == polylogue_model::OMITTED_TEXT => {
            ItemKind::Omission {
                count: data["characters"]
                    .as_u64()
                    .map(ValueState::known)
                    .unwrap_or_default(),
                unit: "characters of text".into(),
                why: "left out by the source".into(),
                continue_call: None,
            }
        }
        Block::Other { type_name, data } => match block.omission() {
            Some((what, why)) => ItemKind::Omission {
                count: ValueState::known(1),
                unit: what.into(),
                why: why.into(),
                continue_call: None,
            },
            None => ItemKind::Other {
                type_name: type_name.clone(),
                data: data.clone(),
            },
        },
    };
    Ok(visit(ReadItem { source, kind }))
}
fn attachment_item(attachment: &polylogue_model::Attachment) -> ItemKind {
    ItemKind::Attachment {
        attachment: Box::new(attachment.clone()),
        supplied_by: Default::default(),
        availability: Default::default(),
        link: None,
        inline_bytes: None,
        verified_hash: None,
        open: None,
    }
}

fn result_extras(
    block: &Block,
    source: &Source,
    options: &ReadOptions,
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
        for attachment in attachments {
            if !visit(ReadItem {
                source: source.clone(),
                kind: attachment_item(attachment),
            }) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}
fn call_item(
    call: Option<&Block>,
    result: Option<&Block>,
    replacement: Option<String>,
    options: &ReadOptions,
) -> CallItem {
    let full = options.tools() == Expansion::Full;
    let (call_id, tool, action, input, target) = match call {
        Some(Block::ToolCall {
            call_id,
            tool,
            action,
            input,
            command,
            path,
            ..
        }) => {
            let target = command
                .as_deref()
                .or(path.as_deref())
                .or_else(|| input.as_object()?.values().find_map(Value::as_str));
            (
                call_id.clone(),
                tool.clone(),
                *action,
                full.then(|| input.clone()),
                target.map(str::to_owned),
            )
        }
        None => Default::default(),
        _ => unreachable!("validated call"),
    };
    let (outcome, exit, duration_ms, output) = match result {
        Some(Block::ToolResult {
            outcome,
            reported_duration_ms,
            output,
            ..
        }) => {
            let (state, exit) = outcome_state(outcome);
            (
                state,
                exit,
                reported_duration_ms
                    .map(ValueState::known)
                    .unwrap_or_default(),
                if full { output.as_deref() } else { None },
            )
        }
        _ => (
            ValueState::Unknown {
                reason: Some("no result recorded".into()),
            },
            None,
            ValueState::default(),
            None,
        ),
    };
    let output = replacement
        .map(std::borrow::Cow::Owned)
        .or_else(|| output.map(std::borrow::Cow::Borrowed));
    let output_excerpt = output
        .as_deref()
        .and_then(|text| excerpt_output(text, options.output_lines()));
    CallItem {
        orphan: call.is_none(),
        call_id: call_id.or_else(|| match result {
            Some(Block::ToolResult { call_id, .. }) => call_id.clone(),
            _ => None,
        }),
        tool: tool.map(ValueState::known).unwrap_or_default(),
        target: target.map(ValueState::known).unwrap_or_default(),
        action,
        outcome,
        exit,
        duration_ms,
        error_line: match result {
            Some(Block::ToolResult { outcome, .. }) => failure_text(outcome),
            _ => None,
        },
        input,
        output: output
            .filter(|_| output_excerpt.is_none())
            .map(std::borrow::Cow::into_owned),
        output_excerpt,
        output_file: None,
        result_source: None,
        child: None,
        edit: None,
    }
}

/// An outcome as a call line shows it, with the exit code it states.
fn outcome_state(outcome: &ToolOutcome) -> (ValueState<String>, Option<i64>) {
    let unknown = |reason: &str| ValueState::Unknown {
        reason: Some(reason.into()),
    };
    match outcome {
        ToolOutcome::Ok => (ValueState::known("ok".into()), None),
        ToolOutcome::ExitZero => (ValueState::known("ok".into()), Some(0)),
        ToolOutcome::Error { reason } => (
            ValueState::known("error".into()),
            match reason {
                Some(ErrorReason::ExitCode(code)) => Some(*code),
                _ => None,
            },
        ),
        ToolOutcome::NoResult => (unknown("no result recorded"), None),
        ToolOutcome::Unknown { reason } => (unknown(reason.describe()), None),
    }
}

/// What an outcome itself says of a failure.
fn failure_text(outcome: &ToolOutcome) -> Option<String> {
    let ToolOutcome::Error {
        reason: Some(reason),
    } = outcome
    else {
        return None;
    };
    Some(match reason {
        ErrorReason::ExitCode(0) => "exit 0 but marked error".into(),
        ErrorReason::ExitCode(code) => format!("exit {code}"),
        ErrorReason::Denied(reason) => format!("denied ({reason})"),
        ErrorReason::Interrupted => "interrupted".into(),
        ErrorReason::TimedOut => "timed out".into(),
    })
}

/// Kept lines and each long line's kept ends remain substrings of the original.
/// Every omitted interval names original Unicode offsets and counts.
fn excerpt_output(output: &str, lines: u64) -> Option<OutputExcerpt> {
    if lines == 0 {
        return None;
    }
    let n = usize::try_from(lines).unwrap_or(usize::MAX);
    let mut lines = output.split_inclusive('\n');
    let head: usize = lines.by_ref().take(n).map(str::len).sum();
    let tail: usize = lines.rev().take(n).map(str::len).sum();
    let end = output.len() - tail;

    // Copy each retained span once, only when we encounter a gap.
    let mut parts = Vec::new();
    let mut start = 0;
    let mut offset = 0;
    let mut omit = |from: usize, until: usize, lines| {
        let kept = &output[start..from];
        let at = offset + kept.chars().count() as u64;
        if !kept.is_empty() {
            parts.push(OutputPart::Text {
                text: kept.into(),
                from: offset,
                until: at,
            });
        }
        let characters = output[from..until].chars().count() as u64;
        offset = at + characters;
        parts.push(OutputPart::Omission {
            lines,
            characters,
            from: at,
            until: offset,
        });
        start = until;
    };
    for (mut pos, section) in [(0, &output[..head]), (end, &output[end..])] {
        if pos == end && head < end {
            omit(
                head,
                end,
                output[head..end].bytes().filter(|&b| b == b'\n').count() as u64,
            );
        }
        for line in section.split_inclusive('\n') {
            let content = line.strip_suffix('\n').unwrap_or(line);
            if content.len() > 4000 && content.chars().nth(4000).is_some() {
                let from = line.char_indices().nth(2000).expect("long line").0;
                let until = line.char_indices().rev().nth(1999).expect("long line").0;
                omit(pos + from, pos + until, 0);
            }
            pos += line.len();
        }
    }
    if parts.is_empty() {
        return None;
    }
    let rest = &output[start..];
    parts.push(OutputPart::Text {
        text: rest.into(),
        from: offset,
        until: offset + rest.chars().count() as u64,
    });
    Some(OutputExcerpt { parts, open: None })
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
fn visible_text<'a>(block: &'a Block, options: &ReadOptions) -> Option<&'a str> {
    if !options.text_kind_visible(block.kind()) {
        return None;
    }
    match block {
        Block::Text { text }
        | Block::Thinking {
            text: Some(text), ..
        }
        | Block::ToolResult {
            output: Some(text), ..
        } => Some(text),
        _ => None,
    }
}
/// Keep a mapped body together in the same text item so the pager still
/// sees one source and can split an arbitrarily long translation.
fn beside(original: &str, alternate: &str) -> String {
    let mut table = String::from("| Original | Alternate |\n| --- | --- |");
    let mut left = original.split('\n');
    let mut right = alternate.split('\n');
    let cell = |table: &mut String, text: &str| {
        for c in text.chars() {
            match c {
                '\\' => table.push_str("\\\\"),
                '|' => table.push_str("\\|"),
                '\r' => table.push_str("&#13;"),
                _ => table.push(c),
            }
        }
    };
    loop {
        let pair = (left.next(), right.next());
        if pair == (None, None) {
            break;
        }
        table.push_str("\n| ");
        cell(&mut table, pair.0.unwrap_or_default());
        table.push_str(" | ");
        cell(&mut table, pair.1.unwrap_or_default());
        table.push_str(" |");
    }
    table
}

fn alternate_text(
    block: &Block,
    source: &Source,
    options: &ReadOptions,
    facts: &LayoutFacts,
) -> Result<Option<String>, ReadError> {
    let Some(text) = visible_text(block, options) else {
        return Ok(None);
    };
    match facts.alternates.apply(source, text, options)? {
        std::borrow::Cow::Borrowed(_) => Ok(None),
        std::borrow::Cow::Owned(replacement) if options.beside => {
            Ok(Some(beside(text, &replacement)))
        }
        std::borrow::Cow::Owned(replacement) => Ok(Some(replacement)),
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
                time: None,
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

/// Context boundaries, the turns of an agent's work and other in-place
/// events read as one line at their position; figures the source did not
/// record say so. `notes` is what other rows say of the event.
pub(crate) fn event_indicator(
    event: &polylogue_model::Event,
    notes: &[String],
) -> Option<(IndicatorKind, String)> {
    let tokens = crate::measures::tokens;
    let data = &event.data;
    match event.kind.as_str() {
        "task_started" | "turn_started" => Some((IndicatorKind::Turn, "turn started".into())),
        "task_complete" => {
            let mut text = match data.text("error") {
                Some(_) => "turn failed".to_owned(),
                None => format!("turn {}", data.text("status").unwrap_or("completed")),
            };
            text.push_str(&turn_details(data, data.text("error")));
            Some((IndicatorKind::Turn, text))
        }
        "turn_aborted" => {
            let reason = data
                .text("reason")
                .filter(|reason| *reason != "interrupted");
            Some((
                IndicatorKind::Turn,
                format!("turn interrupted{}", turn_details(data, reason)),
            ))
        }
        CLOUD_SNAPSHOT_EVENT => {
            let (_, record) = Snapshot::of_event(data)?;
            let mut text = "record retrieved".to_owned();
            if let Some(client) = &record.client {
                text.push_str(&format!(" with {client}"));
            }
            if record.running == Some(true) {
                text.push_str(" · the session was still running");
            }
            if record.disconnected == Some(true) {
                text.push_str(" · the connection was lost");
            }
            text.push_str(&format!(" · {}", record.completeness.describe()));
            Some((IndicatorKind::Harness, noted(text, notes)))
        }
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
            Some((IndicatorKind::Compacted, noted(text, notes)))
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

fn noted(mut text: String, notes: &[String]) -> String {
    for note in notes {
        text.push_str(&format!(" · {note}"));
    }
    text
}

/// How long a turn took, and the first line of what else is said of its end.
fn turn_details(data: &Value, said: Option<&str>) -> String {
    let mut text = String::new();
    if let Some(ms) = data.u64("duration_ms") {
        text.push_str(&format!(
            " · {}",
            crate::duration(ms, crate::DurationUnit::Second)
        ));
    }
    if let Some(line) = said.and_then(|said| said.lines().next()) {
        text.push_str(&format!(" · {}", crate::encode::cut_target(line)));
    }
    text
}

fn annotation_data(mut data: serde_json::Value, facts: &LayoutFacts) -> serde_json::Value {
    if !facts.concurrent_roots.is_empty() {
        data["concurrent_roots"] = json!(facts.concurrent_roots);
    }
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
    if !facts.registrations.is_empty() {
        data["registrations"] = json!(facts.registrations);
    }
    if !facts.checks.is_empty() {
        data["checks"] = json!(facts.checks);
    }
    data
}
