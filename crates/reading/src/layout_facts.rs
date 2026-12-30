//! Indexed tool relationships enrich layout one pair at a time. Stored
//! records remain unchanged; offsets describe the existing emitted item order.
use super::Error;
use polylogue_model::annotation::AnnotationKind;
use polylogue_model::cloud::Submission;
use polylogue_model::{Block, MessageId, is_harness_message, read::*};
use polylogue_store::Reader;
use polylogue_store::cloud::{DecodedCall, RetrievedRecord};
use std::ops::ControlFlow;

/// Said by a reading that `--at` was asked of and whose transcript it does
/// not select.
pub(super) const TODAY: &str =
    "The transcript is today's. Only annotations follow the time asked for.";

pub(super) fn annotation_notice(options: &ReadOptions) -> Option<String> {
    match options.annotation_at()? {
        AnnotationAt::Position(_) => Some(format!(
            "Annotations as of {}; expiry uses this read's clock.",
            options.at.as_ref()?
        )),
        AnnotationAt::Time(at) => Some(format!(
            "Annotations as of {at}, by authored time; approximate across machines. Unknown authored times are omitted. Expiry uses this time."
        )),
    }
}

/// Incoming links belong to the addressed source. Do not copy the linked
/// notes' bodies into its reading, or reveal later links in an earlier view.
pub(super) fn backlinks(
    reader: &Reader<'_>,
    reference: Option<&polylogue_model::Reference>,
    options: &ReadOptions,
    operation: &crate::operation::Context,
) -> Result<Vec<ReferencedBy>, Error> {
    use polylogue_model::annotation::LinkRole;
    let mut links = Vec::new();
    let Some(reference) = reference.filter(|_| options.annotations() && options.view != View::Raw)
    else {
        return Ok(links);
    };
    let bound = options.annotation_at();
    let at = match bound {
        Some(AnnotationAt::Time(time)) => time,
        _ => operation.invocation().at,
    };
    for role in [LinkRole::Cites, LinkRole::Mentions, LinkRole::Embeds] {
        let flow = reader.visit_annotation_references_linked_at(
            reference,
            &[role],
            bound,
            |revision| {
                if reader.annotation_is_unexpired(&revision, at)? {
                    links.push(ReferencedBy {
                        reference: polylogue_model::Reference::Annotation(revision).to_string(),
                        role: role.as_str().into(),
                        open: None,
                    });
                }
                Ok(ControlFlow::Continue(()))
            },
        )?;
        require_complete(flow)?;
    }
    Ok(links)
}

/// Current visible annotations share their target’s pinned reader.
pub(super) fn annotations(
    reader: &Reader<'_>,
    reference: &polylogue_model::Reference,
    at: polylogue_model::Timestamp,
    bound: Option<AnnotationAt>,
) -> Result<Vec<AnnotationMark>, Error> {
    let at = match bound {
        Some(AnnotationAt::Time(at)) => at,
        _ => at,
    };
    let mut annotations = Vec::new();
    let mut visit = |revision: polylogue_model::RevisionReference| {
        // Both visitors select current revisions before loading their bodies.
        if let Some(annotation) = reader.annotation(&revision)? {
            let fact = annotation.fact;
            // Mail to a session is not a mark on it. A session that others
            // write to holds hundreds of letters, each already in its
            // transcript where it arrived.
            let mail = fact.kind == AnnotationKind::Message
                && matches!(reference, polylogue_model::Reference::Session(_));
            if !mail && fact.valid_until.is_none_or(|until| until > at) {
                annotations.push(AnnotationMark {
                    concurrent_root: reader
                        .is_concurrent_head_at(&fact.root, &fact.id, bound)?
                        .then_some(fact.root),
                    reference: polylogue_model::Reference::Annotation(revision).to_string(),
                    key: fact.key,
                    author: fact.author,
                    kind: fact.kind.as_str().into(),
                    value: fact.value.unwrap_or(serde_json::Value::Null),
                    open: None,
                });
            }
        }
        Ok(ControlFlow::Continue(()))
    };
    let flow = if let polylogue_model::Reference::Message(message) = reference {
        reader.visit_message_annotation_references_at(message, bound, &mut visit)?
    } else {
        reader.visit_annotation_references_linked_at(
            reference,
            &[polylogue_model::annotation::LinkRole::About],
            bound,
            &mut visit,
        )?
    };
    require_complete(flow)?;
    Ok(annotations)
}

fn require_complete(flow: ControlFlow<()>) -> Result<(), Error> {
    if flow.is_break() {
        return Err(Error::internal(
            "annotation traversal stopped before the last reference",
        ));
    }
    Ok(())
}

pub(super) fn annotate(
    reader: &Reader<'_>,
    record: &polylogue_model::bundle::Record,
    facts: &mut LayoutFacts,
    at: polylogue_model::Timestamp,
    bound: Option<AnnotationAt>,
) -> Result<(), Error> {
    if matches!(
        record,
        polylogue_model::bundle::Record::Session(_) | polylogue_model::bundle::Record::Message(_)
    ) {
        let reference = polylogue_model::Reference::parse(
            record.reference().expect("selected record has a reference"),
        )
        .map_err(Error::internal)?;
        facts.annotations = annotations(reader, &reference, at, bound)?;
    }
    Ok(())
}

pub(super) struct Layout<'a> {
    pub attachments: Option<&'a polylogue_store::assets::AttachmentExport>,
    pub options: &'a ReadOptions,
    pub facts: &'a LayoutFacts,
    pub selected: &'a dyn Fn(&Source) -> Result<bool, Error>,
    pub ready_attachment: &'a super::attachment_facts::ReadyAttachment<'a>,
    /// Indexed session entries transfer each item at its own source address.
    /// A paired call keeps its output text, while result extras stay at the result.
    pub per_item_source: bool,
    pub backwards: bool,
    pub page_start: Option<u64>,
}
/// A stored tool pair no longer reads as the page saw it: the cursor names
/// the session whose rows changed.
fn session_changed(source: &Source) -> Error {
    match &source.source_session {
        Some(session) => Error::stale_cursor(format!(
            "session {session} changed since this page was issued"
        )),
        None => Error::stale_cursor("a session changed since this page was issued"),
    }
}
struct Segment {
    item: ReadItem,
    pair: Option<PairAt>,
    start: u64,
    count: u64,
    attachment_index: Option<u64>,
}
struct PairAt {
    message: MessageId,
    block: u64,
    /// The indexed call falls outside the reading. Show the pair at its
    /// selected result, keeping the rest of that result at its own position.
    at_result: bool,
}
use crate::still_wanted;
fn visible(reader: &Reader<'_>, source: &Source, options: &ReadOptions) -> Result<bool, Error> {
    let (Some(message), Some(session)) = (&source.message, &source.source_session) else {
        return Err(Error::internal(
            "a stored tool call has no message identity",
        ));
    };
    still_wanted(reader)?;
    let selected = reader
        .select_messages(session, false)?
        .for_blocks(&[], false);
    let Some(from) = selected.locate(message)? else {
        return Ok(false);
    };
    let mut shown = false;
    selected.visit(from, |message| {
        let harness = is_harness_message(message.role, message.prompt_kind);
        shown = options
            .view
            .keeps_message_metadata(message.role, message.prompt_kind)
            && (!harness || options.harness() != Expansion::None);
        ControlFlow::Break(())
    })?;
    Ok(shown)
}
fn segments(
    reader: &Reader<'_>,
    record: &ReadRecord,
    layout: &Layout<'_>,
) -> Result<Vec<Segment>, Error> {
    // These parts contain only the current source record's own fields.
    // Remote counterpart bodies are never collected here.
    let base = if let Some(record) = record.record() {
        polylogue_render::layout_record(record, layout.options, layout.facts)
            .map_err(Error::from)?
    } else {
        record.parts().to_vec()
    };
    let mut segments = Vec::new();
    let mut offset = 0u64;
    // The record whose remaining items the call's pair already presents.
    let mut folded_record = None;
    let mut attachment_indices = std::collections::BTreeMap::<String, u64>::new();
    for part in base {
        let ReadPart::Item(mut item) = part else {
            continue;
        };
        // The portable record retains its hashed source header. Presentation
        // follows the fields credited by composition in this same snapshot.
        if let ItemKind::MessageHeader { header } = &mut item.kind
            && let Some(polylogue_model::bundle::Record::Message(row)) = record.record()
            && let Some((time, model)) =
                reader.message_header(&row.message.id, row.source_version)?
        {
            header.time = time;
            header.model = model
                .map(ValueState::known)
                .unwrap_or(ValueState::NotRecorded);
        }
        if folded_record.as_ref() == Some(&item.source.reference) {
            continue;
        }
        folded_record = None;
        let mut pair_at = None;
        let mut count = 1u64;
        if matches!(item.kind, ItemKind::Call { .. })
            && let (Some(message), Some(ordinal)) = (&item.source.message, item.source.block)
        {
            still_wanted(reader)?;
            if let Some((call, result)) = reader.message_tool_pair_sources(message, ordinal)?
                && (call.reference == item.source.reference
                    || visible(reader, &call, layout.options)?)
            {
                let other_call = call.reference != item.source.reference;
                let at_result = layout.per_item_source && other_call;
                if at_result {
                    if (layout.selected)(&call)? {
                        // The selected call owns the paired output. Only the
                        // typed data and attachments remain at this result.
                        if layout.options.tools() != Expansion::Full {
                            folded_record = Some(item.source.reference.clone());
                        }
                        continue;
                    }
                } else {
                    folded_record = Some(item.source.reference.clone());
                    if other_call && (layout.selected)(&call)? {
                        continue;
                    }
                }
                pair_at = Some(PairAt {
                    message: message.clone(),
                    block: ordinal,
                    at_result,
                });
                if !layout.per_item_source
                    && layout.options.tools() == Expansion::Full
                    && let Some(result) = &result
                    && (layout.options.view != View::Context || (layout.selected)(result)?)
                {
                    let (data, attachments) = reader
                        .message_tool_pair_result_shape(message, ordinal)?
                        .ok_or_else(|| session_changed(&item.source))?;
                    count = count
                        .checked_add(u64::from(data))
                        .and_then(|value| value.checked_add(attachments))
                        .ok_or_else(|| {
                            Error::internal("a tool call has more than 2^64 layout items")
                        })?;
                }
            }
        }
        let attachment_index = if matches!(item.kind, ItemKind::Attachment { .. }) {
            let index = attachment_indices
                .entry(item.source.reference.clone())
                .or_default();
            let current = *index;
            *index = index
                .checked_add(1)
                .ok_or_else(|| Error::internal("a record has more than 2^64 attachments"))?;
            Some(current)
        } else {
            None
        };
        segments.push(Segment {
            item,
            pair: pair_at,
            start: offset,
            count,
            attachment_index,
        });
        offset = offset
            .checked_add(count)
            .ok_or_else(|| Error::internal("a record has more than 2^64 layout items"))?;
    }
    Ok(segments)
}
/// Puts the whole output of a result that names its file in the place of
/// the part the transcript holds. A result with another version of its text
/// keeps the text that version was written for.
fn read_whole_output(
    reader: &Reader<'_>,
    pair: &mut ToolPair,
    layout: &Layout<'_>,
) -> Result<(), Error> {
    let Some(result) = &mut pair.result else {
        return Ok(());
    };
    if let Block::ToolResult {
        output,
        output_file: Some(file),
        ..
    } = &mut result.block
        && layout
            .facts
            .alternates
            .mark_for(&result.source, layout.options)
            .is_none()
        && let Some(bytes) = reader.output_file(file)?
    {
        pair.output_file = Some(OutputFileRead {
            name: file.name.clone(),
            size: bytes.len() as u64,
        });
        *output = Some(String::from_utf8_lossy(&bytes).into_owned());
    }
    Ok(())
}
fn pair_parts(
    reader: &Reader<'_>,
    segment: &Segment,
    layout: &Layout<'_>,
    mut visit: impl FnMut(ReadItem, Option<u64>) -> Result<bool, Error>,
) -> Result<bool, Error> {
    let Some(at) = &segment.pair else {
        return visit(segment.item.clone(), segment.attachment_index);
    };
    still_wanted(reader)?;
    let pair = match (layout.options.tools() == Expansion::Full, at.at_result) {
        (true, true) => reader.message_tool_pair_result(&at.message, at.block),
        (true, false) => reader.message_tool_pair(&at.message, at.block),
        (false, _) => reader.message_tool_pair_header(&at.message, at.block),
    }?;
    let mut pair = pair.ok_or_else(|| session_changed(&segment.item.source))?;
    if layout.options.view == View::Context {
        if let Some(result) = &pair.result
            && !(layout.selected)(&result.source)?
        {
            pair.result = None;
        }
        pair.as_answered();
    }
    pair.call.source.inherited = layout.facts.inherited;
    if let Some(result) = &mut pair.result {
        result.source.inherited = layout.facts.inherited;
    }
    if layout.options.tools() == Expansion::Full {
        read_whole_output(reader, &mut pair, layout)?;
    }
    let source = if pair.call.source.reference == segment.item.source.reference {
        pair.call.clone()
    } else {
        pair.result
            .as_ref()
            .filter(|result| result.source.reference == segment.item.source.reference)
            .cloned()
            .ok_or_else(|| session_changed(&segment.item.source))?
    };
    pair.emit_at = source.source.reference.clone();
    let original = source
        .source
        .block
        .ok_or_else(|| Error::internal("a stored tool call has no original block number"))?;
    let mut detail = layout.facts.clone();
    detail.tool_pairs.clear();
    detail.tool_pairs.insert(original, pair);
    let mut failure = None;
    let mut continuing = true;
    let mut attachment_index = 0u64;
    polylogue_render::visit_source_block(&source, layout.options, &detail, |mut item| {
        if at.at_result {
            let ItemKind::Call { call } = &mut item.kind else {
                // The original result supplies its other items below.
                return true;
            };
            item.source = source.source.clone();
            call.input = None;
        } else if layout.per_item_source && item.source.reference != segment.item.source.reference {
            return true;
        } else if item.source.reference == segment.item.source.reference
            && let ItemKind::Call { call: selected } = &segment.item.kind
            && let ItemKind::Call { call } = &mut item.kind
        {
            // The selected call already supplied this display target;
            // collapsed remote facts deliberately leaves its input unread.
            call.target = selected.target.clone();
        }
        let index = if matches!(item.kind, ItemKind::Attachment { .. }) {
            let index = attachment_index;
            attachment_index += 1;
            Some(index)
        } else {
            None
        };
        let result = still_wanted(reader).and_then(|()| visit(item, index));
        match result {
            Ok(keep) => {
                continuing = keep;
                keep
            }
            Err(error) => {
                failure = Some(error);
                false
            }
        }
    })
    .map_err(Error::from)?;
    if let Some(error) = failure {
        return Err(error);
    }
    Ok(continuing)
}
pub(super) fn visit_parts(
    reader: &Reader<'_>,
    record: &ReadRecord,
    layout: &Layout<'_>,
    mut visit: impl FnMut(ReadItem, u64) -> Result<bool, Error>,
) -> Result<bool, Error> {
    still_wanted(reader)?;
    let segments = segments(reader, record, layout)?;
    if layout.backwards {
        for segment in segments.iter().rev() {
            if layout.page_start.is_some_and(|start| segment.start > start) {
                continue;
            }
            // At most one pair's parts are held for descending delivery. Counts
            // of earlier pairs came from headers, never their remote payloads.
            let mut parts = Vec::new();
            pair_parts(reader, segment, layout, |item, attachment_index| {
                parts.push((item, attachment_index));
                Ok(true)
            })?;
            if parts.len() as u64 != segment.count {
                return Err(session_changed(&segment.item.source));
            }
            for (index, (item, attachment_index)) in parts.into_iter().enumerate().rev() {
                let ordinal = segment.start + index as u64;
                if layout.page_start.is_some_and(|start| ordinal > start) {
                    continue;
                }
                let item = attachment_item(reader, record, item, attachment_index, layout)?;
                if !visit(item, ordinal)? {
                    return Ok(false);
                }
            }
        }
    } else {
        for segment in &segments {
            if layout
                .page_start
                .is_some_and(|start| segment.start + segment.count <= start)
            {
                continue;
            }
            let mut offset = 0u64;
            let keep = pair_parts(reader, segment, layout, |item, attachment_index| {
                let ordinal = segment.start + offset;
                offset += 1;
                if layout.page_start.is_some_and(|start| ordinal < start) {
                    return Ok(true);
                }
                let item = attachment_item(reader, record, item, attachment_index, layout)?;
                visit(item, ordinal)
            })?;
            if !keep {
                return Ok(false);
            }
            if offset != segment.count {
                return Err(session_changed(&segment.item.source));
            }
        }
    }
    Ok(true)
}

fn attachment_item(
    reader: &Reader<'_>,
    record: &ReadRecord,
    item: ReadItem,
    index: Option<u64>,
    layout: &Layout<'_>,
) -> Result<ReadItem, Error> {
    if let Some(index) = index {
        use super::attachment_facts::Evidence;
        let evidence = match record.record() {
            Some(polylogue_model::bundle::Record::Message(row))
                if item.source.message.as_ref() == Some(&row.message.id)
                    && item
                        .source
                        .block
                        .is_some_and(|block| row.block_ordinals.binary_search(&block).is_ok()) =>
            {
                Some(match layout.attachments {
                    Some(export) => Evidence::Stream(export),
                    None => Evidence::Page(row),
                })
            }
            _ => None,
        };
        super::attachment_facts::prepare(reader, item, index, evidence, layout.ready_attachment)
    } else {
        Ok(item)
    }
}

/// What the compaction says that every copy of a cloud session begins with.
pub(super) const BEGINS_HERE: &str = "nothing from before it is here";

/// What a message or a compaction of a cloud session says when no copy has
/// the record that it says it follows.
pub(super) const AFTER_MISSING: &str = "the record before it is not here";

/// What a prompt says that holds more than a message sent to the session.
pub(super) const HOLDS_SUBMISSION: &str =
    "holds, within it, a message that was sent to the session and acknowledged";

/// What a call decoded from an entry nobody could name says of itself.
fn decoded_call_note(place: DecodedCall) -> &'static str {
    match place {
        DecodedCall::InPlace => {
            "decoded from an entry of the history: its fields are inferred, not supplied by the provider"
        }
        DecodedCall::WithoutHistory => {
            "decoded, its fields inferred, not supplied by the provider; \
             the history it was decoded from is not here, so it stands at its own time"
        }
        DecodedCall::WithoutEntry => {
            "decoded, its fields inferred, not supplied by the provider; \
             the history has no such entry where it was decoded from, so it stands at its own time"
        }
    }
}

/// What a transcript says of an event beside the event's own data. `None`
/// for the retrieval of a cloud session that is not the last of its history:
/// what one of them lacked at its end a later one shows, and the head of the
/// reading tells of them all.
pub(super) fn retrieval_notes(
    event: &polylogue_model::Event,
    retrieved: &[RetrievedRecord],
) -> Option<Vec<String>> {
    if event.kind != polylogue_model::cloud::CLOUD_SNAPSHOT_EVENT {
        return Some(Vec::new());
    }
    let (name, description) = polylogue_model::cloud::Snapshot::of_event(&event.data)?;
    let last = retrieved.iter().rfind(|record| record.is_history())?;
    (last.name == name).then(|| {
        let running = last.is_running() && description.running != Some(true);
        Vec::from_iter(running.then(|| "the session was still running".to_owned()))
    })
}

/// Resolve the mapped bodies of this message at the same position as its
/// originals. Only the parts of a displayed body are materialized together.
pub(super) fn present(
    reader: &Reader<'_>,
    record: &polylogue_model::bundle::Record,
    facts: &mut LayoutFacts,
    options: &ReadOptions,
    keys: &[String],
) -> Result<(), Error> {
    use polylogue_model::{AlternateRelation, Reference, RevisionReference, bundle::Record};
    let Record::Message(row) = record else {
        return Ok(());
    };
    if options.view == View::Raw {
        return Ok(());
    }
    if let Some(place) = reader.decoded_call(&row.message.session, &row.message.id)? {
        facts.notes.push(decoded_call_note(place).into());
    }
    if let Some(submission) = Submission::of(&row.message) {
        facts.notes.push(submission.describe());
    }
    if keys.is_empty() {
        return Ok(());
    }
    let message = Reference::Message(row.message.id.clone());
    let named = options.alternate.is_some();
    let mut selected = reader.reading_alternate(&message, keys, named)?;
    if selected.is_none() {
        selected = reader.reading_alternate(&Reference::Session(row.owner.clone()), keys, named)?;
    }
    let Some((alternate, source_stale)) = selected else {
        return Ok(());
    };
    let revision = Reference::Alternate {
        revision: RevisionReference::exact(alternate.root.clone(), alternate.id.clone()),
        part: None,
    }
    .to_string();
    let mut targets = vec![message];
    targets.extend(row.block_ordinals.iter().map(|&n| Reference::Block {
        message: row.message.id.clone(),
        n,
    }));
    for original in targets {
        let parts = reader.alternate_parts_for(&alternate.id, &original.to_string())?;
        if parts.is_empty() {
            continue;
        }
        let hash = reader.reference_hash(&original)?;
        let stale = source_stale || parts.iter().any(|p| Some(p.of_hash) != hash);
        if stale && !named {
            continue;
        }
        let mut alignment = Vec::new();
        if matches!(original, Reference::Message(_)) {
            for (block, &n) in row.message.blocks.iter().zip(&row.block_ordinals) {
                if let Some(body) = polylogue_model::text_body(block)
                    .map_err(|e| Error::conflict(format!("alternate source unavailable: {e:?}")))?
                {
                    alignment.push(TextAlignment {
                        source: Source::block(&row.message.id, &row.owner, n, facts.inherited),
                        start: 0,
                        end: body.len() as u64,
                    });
                }
            }
            if alignment.is_empty() {
                continue;
            }
        }
        let text = parts
            .iter()
            .filter(|p| p.relation != AlternateRelation::Omits)
            .map(|p| p.body.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        let mark = AlternateMark {
            key: alternate.key(),
            reference: revision.clone(),
            original: original.to_string(),
            stale,
            show_original: None,
        };
        facts.alternates.insert(
            original,
            AlternateText {
                mark,
                alignment,
                text,
                relations: parts.iter().map(|p| p.relation).collect(),
            },
        )?;
    }
    Ok(())
}
