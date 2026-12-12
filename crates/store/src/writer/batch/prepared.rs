use super::*;

/// Packed rows stay with their original message and are committed together,
/// before the parsed structured payloads are dropped.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct PreparedRows {
    pub(crate) messages: Vec<PreparedMessage>,
    pub(in crate::writer) documents: Vec<PreparedDocument>,
    pub(in crate::writer) texts: crate::text_rows::PreparedTexts,
    pub(in crate::writer) events: Vec<crate::encoding::PreparedEvent>,
    /// The groups holding the messages' and events' content.
    pub(in crate::writer) content: crate::content::Groups,
    pub(in crate::writer) released: bool,
}

impl PreparedRows {
    /// Prepares message `index` again from `message`, in a group after the
    /// step's others.
    pub(in crate::writer) fn repack_message(
        &mut self,
        index: usize,
        message: &mut Message,
        stored: &[polylogue_model::StoredField],
    ) -> Result<()> {
        let mut packer = crate::content::Packer::continuing(std::mem::take(&mut self.content));
        let prepared = PreparedMessage::new(message, stored, &mut packer);
        self.content = packer.finish()?;
        self.messages[index] = prepared?;
        Ok(())
    }

    /// A prepared message's content read back, its texts still moved out.
    pub(in crate::writer) fn message_value(&self, index: usize) -> Result<Message> {
        let prepared = self
            .messages
            .get(index)
            .ok_or_else(|| StoreError::Invalid("no such prepared message".into()))?;
        let bytes = self.content.read(prepared.content)?;
        Ok(crate::encoding::read_message_content(&bytes, true)?.0)
    }

    /// A prepared event's data.
    pub(in crate::writer) fn event_data(&self, index: usize) -> Result<Json> {
        let prepared = self
            .events
            .get(index)
            .ok_or_else(|| StoreError::Invalid("no such prepared event".into()))?;
        let bytes = self.content.read(prepared.content)?;
        crate::encoding::read_json(&bytes[prepared.fields_length as usize..])
    }
}

impl PreparedRows {
    pub(in crate::writer) fn validate(&self, output: &Output) -> Result<()> {
        crate::writer::fragment::validate(output)?;
        if !self.released {
            return Err(StoreError::Invalid("parse rows were not prepared".into()));
        }
        for row in &output.messages {
            if let Some(block_selection) = &row.attributes.block_selection {
                block_selection.validate(row.message.blocks.len())?;
            }
            if row
                .attributes
                .order
                .is_some_and(|order| i64::try_from(order).is_err())
            {
                return Err(StoreError::Invalid("invalid imported message order".into()));
            }
        }
        for row in &output.events {
            if let Some(identity) = &row.imported {
                if row.event.session.is_none() && row.event.after.is_some() {
                    return Err(StoreError::Invalid(
                        "an imported input event cannot follow a message".into(),
                    ));
                }
                identity.validate().map_err(crate::StoreError::invalid)?;
            }
            if let Some(id) = &row.id
                && (id.is_empty()
                    || row
                        .imported
                        .as_ref()
                        .is_some_and(|identity| &identity.id != id))
            {
                return Err(StoreError::Invalid(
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
                        return Err(StoreError::Invalid(
                            "only a restatement carries block agreement".into(),
                        ));
                    }
                    run
                }
            };
            if run.source.as_ref().is_some_and(|source| {
                source.input.is_empty() || source.chain < 1 || source.parse_version.is_empty()
            }) {
                return Err(StoreError::Invalid(
                    "copy observation names no source parse".into(),
                ));
            }
        }
        if self.messages.len() != output.messages.len()
            || self.documents.len() != output.documents.len()
            || self
                .documents
                .iter()
                .zip(&output.documents)
                .any(|(p, r)| p.id != r.document.id || p.blocks.len() != r.document.blocks.len())
            || self.events.len() != output.events.len()
            || self.messages.iter().zip(&output.messages).any(|(p, r)| {
                p.id != r.message.id
                    || p.texts.len() != r.message.blocks.len()
                    || p.pieces.len() != r.message.blocks.len()
            })
        {
            return Err(StoreError::Invalid(
                "prepared rows no longer match their parsed records".into(),
            ));
        }
        for (prepared, row) in self.messages.iter().zip(&output.messages) {
            match &row.attributes.block_selection {
                Some(block_selection) if block_selection.source_version.0 != prepared.hash => {
                    return Err(polylogue_model::bundle::BundleError::SourceVersionMismatch.into());
                }
                Some(block_selection) if block_selection != &prepared.selection() => {
                    return Err(polylogue_model::bundle::BundleError::BlockSelectionConflict.into());
                }
                None if !prepared.has_all_blocks() => {
                    return Err(polylogue_model::bundle::BundleError::InvalidBlockSelection.into());
                }
                _ => {}
            }
        }
        super::super::hook_fields::validate(output, &self.messages)?;
        Ok(())
    }
}

impl ParsePart {
    /// Packs complete rows off the writer thread. A second call keeps the
    /// original hashes and payloads, which parsed values no longer contain.
    pub fn prepare(&mut self) {
        if self.prepared.released {
            return;
        }
        let Ok(mut packer) = crate::encoding::RowPacker::new() else {
            return;
        };
        // Messages and events lay their content into the step's groups in
        // the order the step states them.
        let mut content = crate::content::Packer::default();
        let Ok(messages) = self
            .output
            .messages
            .iter_mut()
            .map(|r| {
                let stored = &r.attributes.stored_fields;
                match &r.attributes.block_selection {
                    Some(block_selection) => PreparedMessage::projected(
                        &mut r.message,
                        block_selection,
                        stored,
                        &mut content,
                    ),
                    None => PreparedMessage::new(&mut r.message, stored, &mut content),
                }
            })
            .collect::<Result<Vec<_>>>()
        else {
            return;
        };
        let Ok(documents) = self
            .output
            .documents
            .iter()
            .map(|r| packer.pack_document(&r.document))
            .collect::<Result<Vec<_>>>()
        else {
            return;
        };
        let Ok(events) = self
            .output
            .events
            .iter_mut()
            .map(|row| {
                crate::encoding::PreparedEvent::new(
                    &mut row.event,
                    &row.stored_fields,
                    &mut content,
                )
            })
            .collect::<Result<Vec<_>>>()
        else {
            return;
        };
        let Ok(content) = content.finish() else {
            return;
        };
        let Ok(texts) = crate::text_rows::PreparedTexts::pack(
            self.output
                .messages
                .iter()
                .map(|r| r.message.blocks.as_slice())
                .chain(
                    self.output
                        .documents
                        .iter()
                        .map(|r| r.document.blocks.as_slice()),
                )
                .flatten()
                .filter_map(block_text),
        ) else {
            return;
        };
        self.prepared = PreparedRows {
            messages,
            documents,
            texts,
            events,
            content,
            released: true,
        };
        for blocks in self
            .output
            .messages
            .iter_mut()
            .map(|r| r.message.blocks.as_mut_slice())
            .chain(
                self.output
                    .documents
                    .iter_mut()
                    .map(|r| r.document.blocks.as_mut_slice()),
            )
        {
            for block in blocks {
                match block {
                    Block::ToolCall { input, .. } => *input = Json::Null,
                    Block::ToolResult { data, .. } => *data = None,
                    Block::Other { data, .. } => *data = Json::Null,
                    _ => {}
                }
            }
        }
        for row in &mut self.output.documents {
            row.document.metadata = Json::Null;
        }
        // An event whose data holds a value left in the stored bytes keeps
        // its data: the index has only the value's place, and a producer of
        // complete rows needs the value ([`Self::complete_output`]).
        for row in &mut self.output.events {
            if row.stored_fields.is_empty() {
                row.event.data = Json::Null;
            }
        }
    }
}
impl ParsePart {
    /// Takes the next part of a chain parsed whole into a sink (a
    /// replacement or a rebuild worker): its values are complete and its
    /// decoded bytes already stored; the chain's first part replaces the
    /// earlier parse. Packs its rows.
    pub(crate) fn start_chain_part(&mut self, first: bool) -> Result<()> {
        if self.prepared != PreparedRows::default() {
            return Err(StoreError::Invalid(
                "a chain parse needs complete parsed values".into(),
            ));
        }
        if !self.output.blobs.is_empty() {
            return Err(StoreError::Invalid(
                "decoded bytes must be stored before their chain parse".into(),
            ));
        }
        self.counts.check()?;
        self.reset = first;
        self.prepare();
        Ok(())
    }

    pub(in crate::writer) fn message_position(&self, index: usize) -> Result<Option<i64>> {
        let order =
            match self.output.messages[index].attributes.order {
                Some(order) => Some(order),
                None => match self.order_from {
                    Some(from) => Some(from.checked_add(index as u64).ok_or_else(|| {
                        StoreError::Invalid("message reading order overflow".into())
                    })?),
                    None => self.repeats_whole_conversations.then_some(index as u64),
                },
            };
        order
            .map(|order| {
                i64::try_from(order).map_err(|_| {
                    StoreError::Invalid(
                        "message reading order is outside the stored integer range".into(),
                    )
                })
            })
            .transpose()
    }
}

impl ParsePart {
    /// Restores complete domain rows from the worker's codecs.
    pub fn complete_output(&self) -> Result<Output> {
        self.prepared.validate(&self.output)?;
        let mut output = self.output.clone();
        for (index, row) in output.messages.iter_mut().enumerate() {
            let stored = self.prepared.message_value(index)?;
            crate::writer::attachments::restore_values(&mut row.message.blocks, &stored.blocks)?;
        }
        for (row, prepared) in output.documents.iter_mut().zip(&self.prepared.documents) {
            let mut blocks = std::mem::take(&mut row.document.blocks);
            crate::writer::attachments::restore_packed(&mut blocks, prepared)?;
            row.document = crate::encoding::unpack_json(&prepared.fields)?;
            row.document.blocks = blocks;
        }
        for (index, row) in output.events.iter_mut().enumerate() {
            if row.stored_fields.is_empty() {
                row.event.data = self.prepared.event_data(index)?;
            }
        }
        Ok(output)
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
            return Err(StoreError::Invalid(
                "an input event needs its input identity".into(),
            ));
        }
        if self.misplaced {
            return Err(StoreError::Invalid(
                "an input event needs its record range and cannot follow a message".into(),
            ));
        }
        Ok(())
    }
}

impl ParsePart {
    /// The events about their input that this part holds. An identity the
    /// source supplies is kept as given and is not counted.
    pub(crate) fn input_events(&self) -> InputEvents {
        let mut found = InputEvents::default();
        for row in &self.output.events {
            let event = &row.event;
            if (event.session.is_some() && !row.record_identity)
                || row.id.is_some()
                || row.imported.is_some()
            {
                continue;
            }
            found.any = true;
            found.misplaced |=
                event.after.is_some() || !event.range.is_some_and(|(start, end)| start < end);
        }
        found
    }

    /// Event identities are derived once from the complete parse. Portable
    /// imports keep the IDs they were given.
    pub fn event_identities(&self, input: &str, chain: i64) -> Result<Vec<String>> {
        self.prepared.validate(&self.output)?;
        let mut occurrences = std::collections::BTreeMap::<(u64, u64), u64>::new();
        self.output
            .events
            .iter()
            .zip(&self.prepared.events)
            .map(|(row, packed)| {
                let event = &row.event;
                let occurrence = if event.session.is_none() || row.record_identity {
                    let next = occurrences
                        .entry(event.range.unwrap_or_default())
                        .or_default();
                    let current = *next;
                    *next = next.checked_add(1).ok_or_else(|| {
                        StoreError::Invalid(
                            "event occurrence is outside the stored integer range".into(),
                        )
                    })?;
                    current
                } else {
                    0
                };
                if let Some(id) = &row.id {
                    return Ok(id.clone());
                }
                if let Some(identity) = &row.imported {
                    return Ok(identity.id.clone());
                }
                super::super::parses::event_id(
                    input,
                    chain,
                    event,
                    &packed.content_id,
                    occurrence,
                    row.record_identity,
                )
            })
            .collect()
    }
}
