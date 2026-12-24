//! Prepared callbacks wait on disk before their single replacement transaction.
use super::*;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};

/// Independently compressed parser steps bound memory before one replacement transaction.
pub struct Replacement {
    checkpoint: Option<ParseCheckpoint>,
    file: Option<BufWriter<std::fs::File>>,
    path: tempfile::TempPath,
    snapshot: attachments::Snapshot,
    pub(crate) decoded: Vec<crate::staging::PreparedBytes>,
    /// The chain this replacement ends into, for [`Self::end`].
    target: Option<Target>,
    /// What its parts say, noted as each is pushed: the writer checks a
    /// replacement and learns which stored bytes it names without reading
    /// its parts back.
    facts: PartFacts,
    sidecar: Option<crate::assets::ParsedSidecar>,
    /// Finds the parts whose messages and events the chain states already.
    comparison: Option<super::compare::Comparison>,
    /// What the comparison found the chain to state, once all parts are in.
    compared: Option<super::statements::Restated>,
}

/// What the parts of a replacement say of it as a whole.
#[derive(Default)]
struct PartFacts {
    parse_version: Option<String>,
    several_versions: bool,
    failed: bool,
    /// Some part is not an export's delivery.
    local_parts: bool,
    /// The first part starts the chain's parse again (not a delivery).
    starts_again: bool,
    rows: usize,
    /// Whether the last part read to the end of its bytes.
    at_end: bool,
    parts: u64,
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
    #[cfg(any(test, feature = "fixture"))]
    pub(crate) fn new() -> Result<Self> {
        Self::staged(tempfile::NamedTempFile::new()?)
    }

    fn staged(file: tempfile::NamedTempFile) -> Result<Self> {
        let (file, path) = file.into_parts();
        Ok(Self {
            file: Some(BufWriter::new(file)),
            path,
            snapshot: Default::default(),
            decoded: Vec::new(),
            target: None,
            checkpoint: None,
            facts: PartFacts::default(),
            sidecar: None,
            comparison: None,
            compared: None,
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

    /// A sidecar occupies the same on-disk replacement and publication
    /// wait as other whole parses, without changing the transcript state.
    pub fn parse_sidecar(
        &mut self,
        role: crate::assets::Sidecar,
        blobs: Arc<crate::blobs::Blobs>,
    ) -> Result<Option<String>> {
        if self.facts.parts != 0 || self.sidecar.is_some() || self.checkpoint.is_some() {
            return Err(StoreError::invalid("a sidecar needs its own parse"));
        }
        let target = self
            .target
            .as_ref()
            .or_internal("a sidecar needs a receiving input")?;
        let archive = &target.writer.index.location;
        let stored = archive.open_chain(&target.input.id, target.chain, target.length)?;
        let file = self
            .file
            .as_mut()
            .or_internal("a completed parse cannot be extended")?;
        let parsed = role.parse(
            &target.input.id,
            target.length,
            &stored,
            blobs,
            archive,
            file,
        )?;
        self.facts.rows = parsed.rows;
        let error = parsed.error.clone();
        self.sidecar = Some(parsed);
        Ok(error)
    }

    pub fn push(&mut self, mut step: ParsePart) -> Result<()> {
        if self.sidecar.is_some() {
            return Err(StoreError::invalid(
                "a sidecar cannot contain transcript rows",
            ));
        }
        if self.facts.failed {
            return Err(StoreError::invalid(
                "a chain cannot continue past its failed part",
            ));
        }
        let first = self.facts.parts == 0;
        if step.delivery.is_none() {
            step.reset = first;
        } else if step.reset != first {
            return Err(StoreError::invalid(
                "an export replacement must reset exactly on its first callback",
            ));
        }
        let writer = self.target.as_ref().map(|target| &target.writer);
        // Replacement callbacks publish from disk. Only the packed value
        // survives, so skip the queue's in-memory block measurements.
        let mut step = step.prepare_with_budget(|hash| self.snapshot.available(writer, hash), 0)?;
        let input_events = step.input_events();
        // An export's delivery names the rows of its item.
        if first
            && step.delivery.is_none()
            && let Some((target, checkpoint)) = self.target.as_ref().zip(self.checkpoint.as_ref())
        {
            self.comparison = super::compare::Comparison::of(
                &target.writer,
                &target.input,
                target.chain,
                checkpoint,
            )?;
        }
        if let Some(comparison) = &mut self.comparison {
            comparison.part(&mut step)?;
        }
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| StoreError::invalid("a completed parse cannot be extended"))?;
        write_append(file, self.facts.parts, &step)?;
        let facts = &mut self.facts;
        facts.several_versions |= facts
            .parse_version
            .as_ref()
            .is_some_and(|version| version != &step.parse_version);
        facts
            .parse_version
            .get_or_insert_with(|| step.parse_version.clone());
        facts.failed = step.failure.is_some();
        if facts.parts == 0 {
            facts.starts_again = step.reset && step.delivery.is_none();
        }
        facts.local_parts |= step.delivery.is_none();
        facts.rows = facts.rows.saturating_add(super::part_weight(&step));
        facts.at_end = step.at_end;
        facts.input_events.add(input_events);
        facts.parts += 1;
        Ok(())
    }
    pub fn finish(&mut self) -> Result<()> {
        self.snapshot = Default::default();
        if let Some(comparison) = self.comparison.take() {
            self.compared = Some(comparison.finish());
        }
        if let Some(file) = self.file.take() {
            drop(file.into_inner().map_err(|error| error.into_error())?);
        }
        Ok(())
    }
    pub fn decoded(&mut self, files: Vec<crate::staging::PreparedBytes>) {
        self.snapshot.pending(&files);
        self.decoded.extend(files);
    }

    pub(super) fn weight(&self) -> usize {
        self.facts.rows.saturating_add(1)
    }

    /// Consume exactly the frames written, including the last callback.
    /// A missing whole frame must fail just like a short read within one.
    pub(super) fn read_parts(
        &self,
        mut visit: impl FnMut(&PreparedPart) -> Result<bool>,
    ) -> Result<bool> {
        let mut input = BufReader::new(std::fs::File::open(&self.path)?);
        for ordinal in 0..self.facts.parts {
            if !visit(&read_append(&mut input, ordinal)?)? {
                return Ok(false);
            }
        }
        if input.read(&mut [0])? != 0 {
            return Err(StoreError::invalid(
                "unexpected bytes after the replacement's last part",
            ));
        }
        Ok(true)
    }

    /// A replacement names a valid chain and holds a parse whose events
    /// name their records.
    pub(crate) fn check(&self, input: &str, chain: i64) -> Result<()> {
        if chain < 1 {
            return Err(StoreError::Invalid(
                "a parse must name a valid input chain".into(),
            ));
        }
        if self.facts.parts == 0 && self.sidecar.is_none() {
            return Err(StoreError::invalid("a chain replacement has no parse"));
        }
        self.facts.input_events.check(input)
    }
}

/// Writes the compressed step metadata followed by the content and text
/// frames the parser has already compressed.
fn write_append(
    file: &mut BufWriter<std::fs::File>,
    ordinal: u64,
    step: &PreparedPart,
) -> Result<()> {
    let groups = step.rows.content.as_slice();
    let texts = step.rows.texts.groups();
    let frames = |groups: &[crate::content::Group]| {
        groups
            .iter()
            .map(|group| (group.hash, group.body.len() as u64))
            .collect::<Vec<_>>()
    };
    let start = file.stream_position()?;
    file.write_all(&0u64.to_le_bytes())?;
    let mut encoder = zstd::stream::write::Encoder::new(&mut *file, 1)?;
    encoder.include_checksum(true)?;
    serde_json::to_writer(
        &mut encoder,
        &(
            ordinal,
            step,
            step.rows.texts.locations().collect::<Vec<_>>(),
            frames(groups),
            frames(texts),
        ),
    )?;
    encoder.finish()?;
    let end = file.stream_position()?;
    file.seek(SeekFrom::Start(start))?;
    file.write_all(&(end - start - 8).to_le_bytes())?;
    file.seek(SeekFrom::Start(end))?;
    for group in groups.iter().chain(texts) {
        file.write_all(&group.body)?;
    }
    Ok(())
}

/// The checksummed metadata binds each payload length and digest to its
/// ordinal, so a corrupt size cannot consume the rest of a long spool.
#[derive(serde::Deserialize)]
struct StoredAppend(
    u64,
    PreparedPart,
    Vec<([u8; 32], crate::text_rows::PreparedText)>,
    Vec<([u8; 32], u64)>,
    Vec<([u8; 32], u64)>,
);

fn read_append(reader: &mut impl Read, ordinal: u64) -> Result<PreparedPart> {
    let mut size = [0u8; 8];
    reader.read_exact(&mut size)?;
    let StoredAppend(stored, mut step, texts, content, groups) = {
        let mut decoder = zstd::stream::read::Decoder::new(reader.take(u64::from_le_bytes(size)))?;
        let mut bytes = Vec::new();
        decoder.read_to_end(&mut bytes)?;
        crate::encoding::read_json(&bytes)?
    };
    if stored != ordinal || step.reset != (ordinal == 0) {
        return Err(StoreError::invalid("out-of-order replacement part"));
    }
    step.rows.content = read_groups(reader, content)?.into();
    step.rows.texts =
        crate::text_rows::PreparedTexts::from_staged(texts, read_groups(reader, groups)?)?;
    Ok(step)
}

fn read_groups(
    file: &mut impl Read,
    frames: Vec<([u8; 32], u64)>,
) -> Result<Vec<crate::content::Group>> {
    let mut groups = Vec::with_capacity(frames.len());
    for (hash, length) in frames {
        let mut body = Vec::new();
        file.take(length).read_to_end(&mut body)?;
        if body.len() as u64 != length {
            return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof).into());
        }
        if blake3::hash(&body).as_bytes() != &hash {
            return Err(StoreError::invalid("corrupt replacement content group"));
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
        let complete = facts.at_end || facts.failed;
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
        mut replacement: Replacement,
    ) -> Result<u64> {
        let mut compared = replacement.compared.take();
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
        if let Some(sidecar) = &replacement.sidecar {
            return self.commit_parse_rows(
                &[input.id.as_str()],
                Some(&input.id),
                super::Settling::default(),
                |_, _| Ok(()),
                |tx, _, _, _| sidecar.apply(tx, &input.id, chain, length, &replacement.path),
            );
        }
        // Only export deliveries can already have been applied. A byte
        // replacement is read once, in the transaction that consumes it.
        if !replacement.facts.local_parts
            && replacement.read_parts(|step| self.export_applied(&input.id, chain, length, step))?
        {
            if let Some(checkpoint) = &replacement.checkpoint {
                checkpoint.check_source(&self.archive_reads)?;
            }
            return Ok(0);
        }
        // A replacement reads its chain whole: its sessions wait for nothing.
        // Its parts stream from a file, so only what needs no part is
        // checked before the unit writes.
        let starts_again = replacement.facts.starts_again;
        let checkpoint = replacement.checkpoint.as_ref();
        let preflight = |tx: &Connection, archive: &Connection| {
            if let Some(checkpoint) = checkpoint {
                checkpoint.check_source(archive)?;
            }
            if starts_again
                && crate::parse_state::state_of_input(tx, &input.id, chain)?.seen_to() > length
            {
                return Err(StoreError::SourceChanged(
                    "a longer reading of this chain committed before its replacement",
                ));
            }
            Ok(())
        };
        self.commit_parse_rows(
            &[input.id.as_str()],
            Some(&input.id),
            super::Settling::default(),
            preflight,
            |tx, archive, changes, touched| {
                if let Some(checkpoint) = &replacement.checkpoint {
                    checkpoint.check_source(archive)?;
                }
                changes.observed(super::activity_time(tx, archive, &input.id)?);
                let batch = Batch {
                    input: input.clone(),
                    change: Change::Reparse { chain },
                    length,
                    observation: None,
                    continues: false,
                    new_blob: None,
                    blobs: Vec::new(),
                    parse: Vec::new(),
                    capture_read: None,
                    release: Default::default(),
                };
                let mut committed = None;
                replacement.read_parts(|step| {
                    let mode = if step.delivery.is_some() {
                        rows::AppendMode::Step
                    } else if step.reset {
                        rows::AppendMode::ReplacementStart
                    } else {
                        rows::AppendMode::ReplacementPart
                    };
                    let source_commit = crate::source::parse_commit(
                        archive,
                        &input.id,
                        chain,
                        step.parsed_upto,
                        committed.take(),
                    )?;
                    rows::write_append(
                        tx,
                        &batch,
                        step,
                        rows::AppendWrite {
                            chain,
                            source_commit: &source_commit,
                            inputs: archive,
                            mode,
                            changes,
                            compared: compared.take(),
                        },
                        touched,
                    )?;
                    committed = Some(source_commit);
                    Ok(true)
                })?;
                Ok(())
            },
        )
    }
}

impl Replacement {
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
        // The comparison's connection closes here, not on the writer's thread.
        self.finish()?;
        writer.send_chain(input, chain, length, self, reply)
    }
}

#[cfg(test)]
mod tests;
