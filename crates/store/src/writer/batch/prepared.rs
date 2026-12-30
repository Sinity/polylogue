use super::*;
use crate::encoding::PreparedEvent;
use crate::writer::session_rows::MeasuredBlocks;
use polylogue_model::{
    Alias, BackgroundUpdate, CopyObservation, DocumentId, FinishState, IdKind, MessageAttributes,
    MessageId, Route,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Only the intact callback can become a prepared part. Its controls stay
/// immutable through both the queue and the private replacement spool.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct PreparedPart {
    control: PartControl,
    pub(crate) rows: PreparedRows,
}

impl std::ops::Deref for PreparedPart {
    type Target = PartControl;
    fn deref(&self) -> &PartControl {
        &self.control
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct PreparedRows {
    pub sessions: Vec<Session>,
    pub messages: Vec<(MessageFacts, PreparedMessage)>,
    pub documents: Vec<(DocumentFacts, PreparedDocument)>,
    pub events: Vec<(EventFacts, PreparedEvent)>,
    pub links: Vec<Link>,
    pub aliases: Vec<Alias>,
    pub copies: Vec<CopyObservation>,
    pub background: Vec<BackgroundUpdate>,
    pub directories: Vec<polylogue_model::DirectoryStatement>,
    pub attachment_faults: BTreeMap<String, u64>,
    /// Used records whose projected values cannot fit in a SQLite cell.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub refused: BTreeMap<String, u64>,
    // Already compressed. The spool writes each frame once, outside JSON.
    #[serde(skip)]
    pub texts: crate::text_rows::PreparedTexts,
    #[serde(skip)]
    pub content: crate::content::Groups,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct MessageFacts {
    pub offset: u64,
    pub end: u64,
    pub id: MessageId,
    pub session: SessionId,
    pub parent: Option<MessageId>,
    pub at: Option<Timestamp>,
    pub response: Option<String>,
    pub id_kind: IdKind,
    pub content_name: Option<String>,
    pub attributes: MessageAttributes,
    #[serde(skip)]
    pub(in crate::writer) projection: Option<Box<MeasuredBlocks>>,
    page_text: bool,
    native_finish: FinishState,
    export_finish: FinishState,
}

impl MessageFacts {
    pub fn session(&self) -> &SessionId {
        self.attributes.owner.as_ref().unwrap_or(&self.session)
    }

    pub fn route(&self, input: Route) -> Route {
        if self.page_text {
            Route::PageText
        } else {
            input
        }
    }

    pub fn completion(&self, route: Route) -> FinishState {
        match route {
            Route::PageText | Route::Export | Route::Recorded => self.export_finish,
            _ => self.native_finish,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct DocumentFacts {
    pub id: DocumentId,
    pub offset: u64,
    pub end: u64,
    pub source_time: Option<Timestamp>,
    pub source_sequence: Option<u64>,
    pub source_revision: Option<u64>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct EventFacts {
    pub session: Option<SessionId>,
    pub after: Option<MessageId>,
    pub range: Option<(u64, u64)>,
    pub kind: String,
    pub time: crate::encoding::TimeColumns,
    pub imported: Option<polylogue_model::bundle::ImportedEventIdentity>,
    pub id: Option<String>,
}

impl PreparedRows {
    /// The sessions the rows state something of.
    pub(in crate::writer) fn stated_sessions(&self) -> BTreeSet<String> {
        let sessions = self.sessions.iter().map(|session| &session.id);
        let messages = self.messages.iter().map(|(message, _)| message.session());
        let events = self
            .events
            .iter()
            .filter_map(|(event, _)| event.session.as_ref());
        let named: BTreeSet<&SessionId> = sessions.chain(messages).chain(events).collect();
        named.into_iter().map(ToString::to_string).collect()
    }

    /// A sparse merge needs the actual selected blocks, including their
    /// dictionary texts. Stored-field markers stay local to the supplier.
    pub(in crate::writer) fn message_value(&self, index: usize) -> Result<Message> {
        let (_, prepared) = &self.messages[index];
        let bytes = self.content.read(prepared.content)?;
        let mut message = crate::encoding::read_message_content(&bytes, true)?.0;
        for (block, hash) in message.blocks.iter_mut().zip(&prepared.texts) {
            if let Some(hash) = hash {
                let entry = self
                    .texts
                    .get(hash)
                    .ok_or_else(|| StoreError::internal("a prepared block has no text"))?;
                let (start, length) = entry.text.place()?;
                crate::encoding::restore_text(
                    block,
                    crate::content::text(&entry.group.body, start, length)?,
                );
            }
        }
        Ok(message)
    }
}

/// A document, an export delivery and a capture can cite the same bytes
/// for unrelated items. Only a line's range identifies a record to leave
/// out. Keep the original in the archive and count the line once even if
/// several messages in it cannot be projected.
fn refuse_wide_lines(
    control: &PartControl,
    output: &mut Output,
    limit: usize,
) -> Result<BTreeMap<String, u64>> {
    let mut refused = BTreeMap::new();
    if control.order_from.is_some()
        || control.delivery.is_some()
        || control.repeats_whole_conversations
        || control.parsed_upto.saturating_sub(control.start) <= limit as u64
    {
        return Ok(refused);
    }
    let mut oversized = BTreeMap::new();
    for row in &output.messages {
        // A large attachment or a line of many small values is still valid.
        let id = &row.message.id;
        let id_bytes = id.origin().as_str().len() + 1 + id.native().as_str().len();
        if let Some(size) = row
            .message
            .blocks
            .iter()
            .filter_map(block_text)
            .chain(row.response.as_deref())
            .map(str::len)
            .chain([id_bytes])
            .find(|&n| n > limit)
        {
            // A continuation can also restate a message from an earlier step.
            // Its earlier record cannot be charged to this step.
            if row.offset < control.start || row.end > control.parsed_upto || row.offset >= row.end
            {
                return Err(StoreError::ValueTooLong);
            }
            oversized.insert((row.offset, row.end), size);
        }
    }
    if oversized.is_empty() {
        return Ok(refused);
    }
    if oversized.len() as u64 > control.counts.used.values().sum::<u64>() {
        return Err(StoreError::ValueTooLong);
    }
    let keep = |range| !oversized.contains_key(&range);
    output.messages.retain(|row| keep((row.offset, row.end)));
    output.aliases.retain(|row| keep((row.offset, row.end)));
    output.documents.retain(|row| keep((row.offset, row.end)));
    output.events.retain(|row| row.event.range.is_none_or(keep));
    for size in oversized.into_values() {
        let reason = format!("message: {size}-byte value exceeds SQLite's {limit}-byte cell limit");
        *refused.entry(reason).or_default() += 1;
    }
    Ok(refused)
}

impl ParsePart {
    // The bundled SQLite's SQLITE_LIMIT_LENGTH, checked against a connection
    // in the writer tests. Preparation runs before the writer takes the rows.
    pub(in crate::writer) const CELL_BYTES: usize = 1_000_000_000;

    #[cfg(test)]
    pub(crate) fn prepare(self) -> Result<PreparedPart> {
        self.prepare_with_budget(crate::memory::PREPARED_VALUES)
    }

    /// `remaining` bounds the measured blocks the part keeps for
    /// composition. They are a stripped copy of parsed rows that the parse
    /// queue already bounds, so a part may keep as much as its batch can.
    pub(in crate::writer) fn prepare_with_budget(self, remaining: usize) -> Result<PreparedPart> {
        self.prepare_for_cells(remaining, Self::CELL_BYTES)
    }

    pub(in crate::writer) fn prepare_for_cells(
        self,
        mut remaining: usize,
        cell_bytes: usize,
    ) -> Result<PreparedPart> {
        self.counts.check()?;
        let Self {
            control,
            mut output,
        } = self;
        if control.failure.is_some() && (output != Output::default() || control.resume.is_some()) {
            return Err(StoreError::internal(
                "a failed parse cannot carry facts or a completion checkpoint",
            ));
        }
        if !output.blobs.is_empty() {
            return Err(StoreError::internal(
                "decoded bytes must be stored before their chain parse",
            ));
        }
        for row in &output.messages {
            if row
                .attributes
                .order
                .is_some_and(|order| i64::try_from(order).is_err())
            {
                return Err(StoreError::Internal(
                    "invalid imported message order".into(),
                ));
            }
        }
        let refused = refuse_wide_lines(&control, &mut output, cell_bytes)?;
        for row in &output.events {
            if let Some(identity) = &row.imported {
                if row.event.session.is_none() && row.event.after.is_some() {
                    return Err(StoreError::Internal(
                        "an imported input event cannot follow a message".into(),
                    ));
                }
                identity.validate().map_err(crate::StoreError::internal)?;
            }
            if let Some(id) = &row.id
                && (id.is_empty()
                    || row
                        .imported
                        .as_ref()
                        .is_some_and(|identity| &identity.id != id))
            {
                return Err(StoreError::Internal(
                    "event identity does not match its imported identity".into(),
                ));
            }
        }
        for copy in &output.copies {
            use polylogue_model::{CopyMode, CopyObservation};
            let run = match copy {
                CopyObservation::Source { run, .. } => run,
                CopyObservation::Member {
                    run,
                    agreeing_blocks,
                    ..
                } => {
                    if agreeing_blocks.is_some() && run.mode != CopyMode::Restated {
                        return Err(StoreError::Internal(
                            "only a restatement carries block agreement".into(),
                        ));
                    }
                    run
                }
            };
            if run.source.as_ref().is_some_and(|source| {
                source.input.is_empty() || source.chain < 1 || source.parse_version.is_empty()
            }) {
                return Err(StoreError::Internal(
                    "copy observation names no source parse".into(),
                ));
            }
        }

        let texts = crate::text_rows::PreparedTexts::pack(
            output
                .messages
                .iter()
                .flat_map(|r| &r.message.blocks)
                .chain(output.documents.iter().flat_map(|r| &r.document.blocks))
                .filter_map(block_text),
        )?;
        let mut content = crate::content::Packer::default();
        let mut attachment_faults = BTreeMap::new();
        for failure in output
            .messages
            .iter()
            .flat_map(|row| &row.message.blocks)
            .chain(output.documents.iter().flat_map(|row| &row.document.blocks))
            .flat_map(polylogue_model::Block::attachments)
            .filter_map(|attachment| attachment.failure)
        {
            *attachment_faults
                .entry(failure.describe().to_owned())
                .or_default() += 1;
        }
        let mut messages = Vec::with_capacity(output.messages.len());
        for mut row in output.messages {
            let content_name = crate::chain_names::unnumbered_message_id(&row).map(str::to_owned);
            let stored = &row.attributes.stored_fields;
            let mut packed = match &row.attributes.block_selection {
                Some(selection) => {
                    PreparedMessage::projected(&mut row.message, selection, stored, &mut content)?
                }
                None => PreparedMessage::new(&mut row.message, stored, &mut content)?,
            };
            super::super::hook_fields::validate(&row, &packed)?;
            let mut message = row.message;
            let blocks = std::mem::take(&mut message.blocks);
            let projection = MeasuredBlocks::prepare(
                blocks,
                &message,
                &mut packed,
                !stored.is_empty(),
                &mut remaining,
            );
            messages.push((
                MessageFacts {
                    native_finish: FinishState::of(&message, Route::Live),
                    export_finish: FinishState::of(&message, Route::Export),
                    id: message.id,
                    session: message.session,
                    parent: message.parent,
                    at: message.at,
                    offset: row.offset,
                    end: row.end,
                    response: row.response,
                    id_kind: row.id_kind,
                    content_name,
                    projection,
                    attributes: row.attributes,
                    page_text: row.page_text,
                },
                packed,
            ));
        }
        let mut documents = Vec::with_capacity(output.documents.len());
        if !output.documents.is_empty() {
            let mut packer = crate::encoding::RowPacker::new()?;
            for row in output.documents {
                let doc = row.document;
                let packed = packer.pack_document(&doc)?;
                documents.push((
                    DocumentFacts {
                        id: doc.id,
                        source_time: doc.source_time,
                        source_revision: doc.source_revision,
                        source_sequence: doc.source_sequence,
                        offset: row.offset,
                        end: row.end,
                    },
                    packed,
                ));
            }
        }
        let mut events = Vec::with_capacity(output.events.len());
        for row in output.events {
            let mut event = row.event;
            let packed = PreparedEvent::new(&mut event, &row.stored_fields, &mut content)?;
            let time = crate::encoding::TimeColumns::of(event.at, event.time_accuracy());
            events.push((
                EventFacts {
                    session: event.session,
                    after: event.after,
                    range: event.range,
                    kind: event.kind,
                    time,
                    id: row.id,
                    imported: row.imported,
                },
                packed,
            ));
        }
        Ok(PreparedPart {
            control,
            rows: PreparedRows {
                sessions: output.sessions,
                messages,
                documents,
                events,
                links: output.links,
                copies: output.copies,
                aliases: output.aliases,
                background: output.background,
                directories: output.directories,
                texts,
                content: content.finish()?,
                attachment_faults,
                refused,
            },
        })
    }
}

impl PreparedPart {
    pub(in crate::writer) fn message_position(&self, index: usize) -> Result<Option<i64>> {
        let order = match self.rows.messages[index].0.attributes.order {
            Some(order) => Some(order),
            None => match self.order_from {
                Some(from) => Some(from.checked_add(index as u64).ok_or_else(|| {
                    StoreError::Internal("message reading order overflow".into())
                })?),
                None => self.repeats_whole_conversations.then_some(index as u64),
            },
        };
        order
            .map(|order| {
                crate::ResultExt::or_internal(
                    i64::try_from(order),
                    "message reading order is outside the stored integer range",
                )
            })
            .transpose()
    }
}

/// Events about their input, not a session, among some parts' events. Such
/// an event is its input's record: it has the record's byte range and
/// follows no message.
#[derive(Clone, Copy, Default)]
pub(crate) struct InputEvents {
    any: bool,
    /// One has no record range or follows a message.
    misplaced: bool,
}

impl InputEvents {
    pub(crate) fn add(&mut self, other: Self) {
        self.any |= other.any;
        self.misplaced |= other.misplaced;
    }

    pub(crate) fn check(self, input: &str) -> Result<()> {
        if self.any && input.is_empty() {
            return Err(StoreError::Internal(
                "an input event needs its input identity".into(),
            ));
        }
        if self.misplaced {
            return Err(StoreError::Internal(
                "an input event needs its record range and cannot follow a message".into(),
            ));
        }
        Ok(())
    }
}

impl PreparedPart {
    /// The events about their input that this part holds. An identity the
    /// source supplies is kept as given and is not counted.
    pub(crate) fn input_events(&self) -> InputEvents {
        let mut found = InputEvents::default();
        for (event, _) in &self.rows.events {
            if event.session.is_some() || event.id.is_some() || event.imported.is_some() {
                continue;
            }
            found.any = true;
            found.misplaced |=
                event.after.is_some() || !event.range.is_some_and(|(start, end)| start < end);
        }
        found
    }

    /// Leaves out the messages and events, which the index holds as stated
    /// here, and the content only they name.
    pub(crate) fn leave_stored_rows(&mut self) {
        self.rows.messages = Vec::new();
        self.rows.events = Vec::new();
        if self.rows.documents.is_empty() {
            self.rows.content = Default::default();
            self.rows.texts = Default::default();
        }
    }

    /// Event identities are derived once from the complete parse. Portable
    /// imports keep the IDs they were given.
    pub fn event_identities(&self, input: &str, chain: i64) -> Result<Vec<String>> {
        let mut occurrences = std::collections::BTreeMap::<(u64, u64), u64>::new();
        self.rows
            .events
            .iter()
            .map(|(event, packed)| {
                let occurrence = if event.session.is_none() {
                    let next = occurrences
                        .entry(event.range.unwrap_or_default())
                        .or_default();
                    let current = *next;
                    *next = next.checked_add(1).ok_or_else(|| {
                        StoreError::Internal(
                            "event occurrence is outside the stored integer range".into(),
                        )
                    })?;
                    current
                } else {
                    0
                };
                if let Some(id) = &event.id {
                    return Ok(id.clone());
                }
                if let Some(identity) = &event.imported {
                    return Ok(identity.id.clone());
                }
                super::super::parses::event_id(input, chain, event, &packed.content_id, occurrence)
            })
            .collect()
    }
}
