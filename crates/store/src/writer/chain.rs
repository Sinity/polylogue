//! Parsed parses wait on disk before their single replacement transaction.
use super::*;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};

/// Independently compressed parser steps bound memory before one replacement transaction.
pub struct Replacement {
    checkpoint: Option<ParseCheckpoint>,
    file: Option<BufWriter<std::fs::File>>,
    path: tempfile::TempPath,
    first: bool,
    pub(crate) decoded: Vec<crate::staging::PreparedBytes>,
    /// The chain this replacement ends into, for [`Self::end`].
    target: Option<Target>,
    /// What its parts say, noted as each is pushed: the writer checks a
    /// replacement and learns which stored bytes it names without reading
    /// its parts back.
    facts: PartFacts,
}

/// What the parts of a replacement say of it as a whole.
#[derive(Default)]
struct PartFacts {
    parse_version: Option<String>,
    several_versions: bool,
    failed: bool,
    /// Some part is not an export's delivery.
    local_parts: bool,
    rows: usize,
    /// Whether the last part read to the end of its bytes, and to where.
    last: Option<(bool, u64)>,
    /// The stored bytes its attachments name.
    blobs: std::collections::BTreeSet<BlobHash>,
    /// The events about their input that it holds.
    input_events: crate::writer::batch::InputEvents,
}

/// Where a replacement goes when it ends, and who hears its commit.
struct Target {
    writer: WriterSender,
    input: InputKey,
    chain: i64,
    length: u64,
    reply: std::sync::mpsc::SyncSender<Result<u64>>,
}

impl Replacement {
    /// A replacement staged in the system's temporary directory, for
    /// tests.
    #[cfg(test)]
    pub(crate) fn new() -> Result<Self> {
        Self::staged(tempfile::NamedTempFile::new()?)
    }

    fn staged(file: tempfile::NamedTempFile) -> Result<Self> {
        let (file, path) = file.into_parts();
        Ok(Self {
            file: Some(BufWriter::new(file)),
            path,
            first: true,
            decoded: Vec::new(),
            target: None,
            checkpoint: None,
            facts: PartFacts::default(),
        })
    }

    /// A replacement of chain `chain` of `input`, stored to `length`, that
    /// its [`Self::end`] queues to `writer`; the receiver answers once
    /// its transaction committed.
    pub fn of(
        writer: &WriterSender,
        input: InputKey,
        chain: i64,
        length: u64,
    ) -> Result<(Self, std::sync::mpsc::Receiver<Result<u64>>)> {
        let (reply, wait) = std::sync::mpsc::sync_channel(1);
        // Staged beside the archive, on its disk: the system's temporary
        // directory may be memory, and a staged chain can be gigabytes.
        let mut replacement = Self::staged(tempfile::NamedTempFile::new_in(
            writer.index.location.staging_dir(),
        )?)?;
        replacement.target = Some(Target {
            writer: writer.clone(),
            input,
            chain,
            length,
            reply,
        });
        Ok((replacement, wait))
    }
    /// Replace only the generation and parse this scan was planned from.
    pub fn continuing(mut self, checkpoint: ParseCheckpoint) -> Self {
        self.checkpoint = Some(checkpoint);
        self
    }

    pub fn push(&mut self, step: &mut ParsePart) -> Result<()> {
        step.start_chain_part(self.first)?;
        write_append(
            self.file.as_mut().ok_or_else(|| {
                StoreError::Invalid("a completed parse cannot be extended".into())
            })?,
            step,
        )?;
        self.first = false;
        let facts = &mut self.facts;
        facts.several_versions |= facts
            .parse_version
            .as_ref()
            .is_some_and(|version| version != &step.parse_version);
        facts
            .parse_version
            .get_or_insert_with(|| step.parse_version.clone());
        facts.failed |= step.failure.is_some();
        facts.local_parts |= step.delivery.is_none();
        facts.rows = facts.rows.saturating_add(super::part_weight(step));
        facts.last = Some((step.at_end, step.parsed_upto));
        facts.input_events.add(step.input_events());
        for block in step
            .output
            .messages
            .iter()
            .flat_map(|row| &row.message.blocks)
            .chain(
                step.output
                    .documents
                    .iter()
                    .flat_map(|row| &row.document.blocks),
            )
        {
            facts.blobs.extend(
                block
                    .attachments()
                    .iter()
                    .filter_map(|attachment| attachment.blob),
            );
        }
        Ok(())
    }
    pub fn finish(&mut self) -> Result<()> {
        if let Some(file) = self.file.take() {
            drop(file.into_inner().map_err(|error| error.into_error())?);
        }
        Ok(())
    }
    pub fn decoded(&mut self, files: Vec<crate::staging::PreparedBytes>) {
        self.decoded.extend(files);
    }

    pub(super) fn weight(&self) -> usize {
        self.facts.rows.saturating_add(1)
    }

    /// Complete parse steps are read without resolving local cache keys first.
    #[cfg(test)]
    pub(crate) fn visit_source(
        &mut self,
        mut apply: impl FnMut(&ParsePart) -> Result<()>,
    ) -> Result<()> {
        self.finish()?;
        let mut input = BufReader::new(std::fs::File::open(&self.path)?);
        while let Some(step) = read_append(&mut input)? {
            apply(&step)?;
        }
        Ok(())
    }

    /// A replacement names a valid chain and holds a parse whose events
    /// name their records.
    pub(crate) fn check(&mut self, input: &str, chain: i64) -> Result<()> {
        if chain < 1 {
            return Err(StoreError::Invalid(
                "a parse must name a valid input chain".into(),
            ));
        }
        if self.first {
            return Err(StoreError::Invalid(
                "a chain replacement has no parse".into(),
            ));
        }
        self.facts.input_events.check(input)
    }
}

/// Writes the compressed step metadata followed by the content and text
/// frames the parser has already compressed.
fn write_append(file: &mut BufWriter<std::fs::File>, step: &ParsePart) -> Result<()> {
    let start = file.stream_position()?;
    file.write_all(&0u64.to_le_bytes())?;
    let mut encoder = zstd::stream::write::Encoder::new(&mut *file, 1)?;
    serde_json::to_writer(
        &mut encoder,
        &(
            step,
            &step.prepared.messages,
            &step.prepared.documents,
            &step.prepared.events,
            step.prepared.texts.locations().collect::<Vec<_>>(),
            step.prepared.released,
        ),
    )?;
    encoder.finish()?;
    let end = file.stream_position()?;
    file.seek(SeekFrom::Start(start))?;
    file.write_all(&(end - start - 8).to_le_bytes())?;
    file.seek(SeekFrom::Start(end))?;
    write_groups(file, step.prepared.content.as_slice())?;
    write_groups(file, step.prepared.texts.groups())?;
    Ok(())
}

fn read_append(reader: &mut BufReader<std::fs::File>) -> Result<Option<ParsePart>> {
    let mut size = [0u8; 8];
    let read = reader.read(&mut size[..1])?;
    if read == 0 {
        return Ok(None);
    }
    reader.read_exact(&mut size[1..])?;
    let size = u64::from_le_bytes(size);
    let StoredAppend(mut step, messages, documents, events, texts, released) = {
        let mut decoder = zstd::stream::read::Decoder::new(reader.take(size))?;
        let mut bytes = Vec::new();
        decoder.read_to_end(&mut bytes)?;
        crate::encoding::read_json(&bytes)?
    };
    step.prepared = batch::PreparedRows {
        messages,
        documents,
        events,
        content: read_groups(reader)?.into(),
        texts: crate::text_rows::PreparedTexts::from_staged(texts, read_groups(reader)?)?,
        released,
    };
    Ok(Some(step))
}

#[derive(serde::Deserialize)]
struct StoredAppend(
    ParsePart,
    Vec<PreparedMessage>,
    Vec<PreparedDocument>,
    Vec<crate::encoding::PreparedEvent>,
    Vec<([u8; 32], crate::text_rows::PreparedText)>,
    bool,
);

fn write_groups(file: &mut impl Write, groups: &[crate::content::Group]) -> Result<()> {
    file.write_all(&(groups.len() as u64).to_le_bytes())?;
    for group in groups {
        file.write_all(&group.hash)?;
        file.write_all(&(group.body.len() as u64).to_le_bytes())?;
        file.write_all(&group.body)?;
    }
    Ok(())
}

fn read_groups(file: &mut impl Read) -> Result<Vec<crate::content::Group>> {
    let mut count = [0; 8];
    file.read_exact(&mut count)?;
    let mut groups = Vec::new();
    for _ in 0..u64::from_le_bytes(count) {
        let mut hash = [0; 32];
        let mut length = [0; 8];
        file.read_exact(&mut hash)?;
        file.read_exact(&mut length)?;
        let length = u64::from_le_bytes(length);
        let mut body = Vec::new();
        file.take(length).read_to_end(&mut body)?;
        if body.len() as u64 != length {
            return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof).into());
        }
        groups.push(crate::content::Group { hash, body });
    }
    Ok(groups)
}
impl IndexWriterThread {
    pub(crate) fn replace_chain(
        &mut self,
        input: InputKey,
        chain: i64,
        length: u64,
        mut replacement: Replacement,
    ) -> Result<u64> {
        let exists: bool = self.archive_reads.exists(
            "SELECT EXISTS(SELECT 1 FROM inputs.revision WHERE input=?1 AND chain=?2 AND length>=?3)",
            params![input.id, chain, length as i64],
        )?;
        if !exists {
            return Err(StoreError::Invalid(
                "a chain replacement must name stored bytes".into(),
            ));
        }
        if !replacement.decoded.is_empty() {
            return Err(StoreError::internal(
                "a replacement's decoded bytes are stored before its rows reach the index writer",
            ));
        }
        replacement.finish()?;
        let facts = &replacement.facts;
        if facts.several_versions {
            return Err(StoreError::Invalid(
                "one replacement has several parse versions".into(),
            ));
        }
        // The last part read through the end of the stored bytes (a suffix
        // past it is a record still being written), or the parser could
        // not go on.
        let complete = facts.last.is_some_and(|(at_end, _)| at_end) || facts.failed;
        if facts.local_parts && !complete {
            return Err(StoreError::Invalid(
                "a chain replacement with non-export steps must read its stored bytes to their end"
                    .into(),
            ));
        }
        let refused_or_failed = facts.failed;
        if refused_or_failed {
            let written = self.replace_index(input, chain, length, replacement)?;
            if let Some(batch) = &mut self.batch {
                batch.cancellable = false;
            }
            Ok(written)
        } else {
            self.until_stopped(|inner| inner.replace_index(input, chain, length, replacement))?
                .ok_or(StoreError::Stopped)
        }
    }

    pub(crate) fn replace_index(
        &mut self,
        input: InputKey,
        chain: i64,
        length: u64,
        replacement: Replacement,
    ) -> Result<u64> {
        if let Some(checkpoint) = &replacement.checkpoint {
            checkpoint.check_state(&self.index)?;
            checkpoint.check(
                self,
                &input,
                chain,
                length,
                replacement
                    .facts
                    .parse_version
                    .as_deref()
                    .unwrap_or_default(),
            )?;
        }
        // Only export deliveries can already have been applied. A byte
        // replacement is read once, in the transaction that consumes it.
        if !replacement.first && !replacement.facts.local_parts {
            let mut reader = BufReader::new(std::fs::File::open(&replacement.path)?);
            let mut all_applied = true;
            while let Some(step) = read_append(&mut reader)? {
                if !self.export_applied(&input.id, chain, length, &step)? {
                    all_applied = false;
                    break;
                }
            }
            if all_applied {
                if let Some(checkpoint) = &replacement.checkpoint {
                    checkpoint.check_source(&self.archive_reads)?;
                }
                return Ok(0);
            }
        }
        // A replacement reads its chain whole: its sessions wait for nothing.
        self.commit_parse_rows(
            &[input.id.as_str()],
            Some(&input.id),
            super::Settling::default(),
            |tx, archive, changes, prices, touched| {
                if let Some(checkpoint) = &replacement.checkpoint {
                    checkpoint.check_source(archive)?;
                }
                changes.observed(super::activity_time(tx, archive, &input.id)?);
                write_parse(
                    tx,
                    ParseWrite {
                        inputs: archive,
                        changes,
                        prices,
                    },
                    &input,
                    chain,
                    length,
                    &replacement,
                    touched,
                )
            },
        )
    }
}

/// What a chain's parse is written with.
pub(crate) struct ParseWrite<'a> {
    /// Answers which attachment bytes the archive holds.
    pub inputs: &'a Connection,
    pub changes: &'a crate::change_summary::ChangeSummary,
    pub prices: &'a crate::archive::Prices,
}

impl Replacement {
    /// The chain's next part, in byte order from its first byte.
    pub fn part(&mut self, mut part: ParsePart) -> Result<()> {
        self.push(&mut part)
    }

    /// The chain's parts are all given: the replacement is queued for its
    /// one index transaction. One dropped without this discards what it
    /// was given: nothing of it reaches the index.
    pub fn end(mut self) -> Result<()> {
        let Target {
            writer,
            input,
            chain,
            length,
            reply,
        } = self.target.take().ok_or_else(|| {
            StoreError::internal("a replacement made without its chain cannot end")
        })?;
        writer.send_chain(input, chain, length, self, reply)
    }
}

/// A chain's steps written in order into the parse tables of an index.
pub(crate) struct ChainAppends {
    batch: Batch,
    chain: i64,
    /// Attachment references name only bytes the archive holds, as of the
    /// transaction the steps are written in.
    known: HashMap<BlobHash, Option<u64>>,
    first: bool,
}

impl ChainAppends {
    pub(crate) fn new(input: &InputKey, chain: i64, length: u64) -> Self {
        Self {
            batch: Batch {
                input: input.clone(),
                change: Change::Reparse { chain },
                observation: None,
                continues: false,
                new_blob: None,
                blobs: Vec::new(),
                length,
                parse: Vec::new(),
                capture_read: None,
                release: Default::default(),
            },
            chain,
            known: HashMap::new(),
            first: true,
        }
    }

    /// Notes the bytes `step` names before any step is written, so every
    /// step is written against the same view of the archive.
    pub(crate) fn remember(&mut self, w: &ParseWrite<'_>, step: &ParsePart) -> Result<()> {
        attachments::remember(step, w.inputs, &HashMap::new(), &mut self.known)
    }

    /// Writes the next step, which resets the chain's parse when it is the
    /// first.
    pub(crate) fn write(
        &mut self,
        tx: &Connection,
        w: &ParseWrite<'_>,
        step: &mut ParsePart,
        touched: &mut super::parses::ChangedNames,
    ) -> Result<()> {
        if self.first && !step.reset {
            return Err(StoreError::Invalid(
                "a chain replacement must start at its first record".into(),
            ));
        }
        if !self.first && step.reset {
            return Err(StoreError::Invalid(
                "a chain replacement resets twice".into(),
            ));
        }
        self.remember(w, step)?;
        attachments::normalize_known(step, &self.known)?;
        let mode = if step.delivery.is_some() {
            rows::AppendMode::Step
        } else if self.first {
            rows::AppendMode::ReplacementStart
        } else {
            rows::AppendMode::ReplacementPart
        };
        self.first = false;
        let source_commit = crate::source::parse_commit(
            w.inputs,
            &self.batch.input.id,
            self.chain,
            step.parsed_upto,
        )?;
        rows::write_append(
            tx,
            &self.batch,
            step,
            rows::AppendWrite {
                chain: self.chain,
                source_commit: &source_commit,
                inputs: w.inputs,
                mode,
                changes: w.changes,
                prices: w.prices,
            },
            touched,
        )
        .map(drop)
    }

    pub(crate) fn finish(&self) -> Result<()> {
        if self.first {
            return Err(StoreError::Invalid(
                "a chain replacement has no parse".into(),
            ));
        }
        Ok(())
    }
}

/// Writes a chain's parse, step by step from its first record, into the
/// reading tables of `tx`'s index, recording what it states in `touched`.
fn write_parse(
    tx: &Connection,
    w: ParseWrite<'_>,
    input: &InputKey,
    chain: i64,
    length: u64,
    replacement: &Replacement,
    touched: &mut super::parses::ChangedNames,
) -> Result<()> {
    let mut steps = ChainAppends::new(input, chain, length);
    // Whether the archive holds the bytes the parts name is noted before any
    // part is written, so every part is written against the same view of
    // the archive.
    attachments::remember_hashes(
        replacement.facts.blobs.iter().copied(),
        w.inputs,
        &mut steps.known,
    )?;
    let mut reader = BufReader::new(std::fs::File::open(&replacement.path)?);
    while let Some(mut step) = read_append(&mut reader)? {
        steps.write(tx, &w, &mut step, touched)?;
    }
    steps.finish()
}
