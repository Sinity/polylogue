//! Local-image references in session files are read when observed. Recorded directories
//! alone resolve relative paths; coverage facts survive with the captured bytes.
//! A referenced file that exists but cannot be read is tried again a few
//! times by later scans, only while its path still names the same file.
use crate::*;
use polylogue_model::{Failure, Json};
use polylogue_sources::origin::LocalReferences;
use std::io::{BufRead, Seek, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::sync::Mutex;
use std::time::Instant;

/// How many times an unreadable referenced file is read again before it
/// is given up. Each wait is four times the one before, from
/// [`crate::retry::RETRY_AFTER`]: about an hour and a half in all.
pub(crate) const ATTEMPTS: u32 = 4;

/// Referenced files that existed and could not be read when their line
/// was captured. Like every retry ([`crate::retry`]) they are held in
/// memory: after a restart the manifest's `unreadable` record, with its
/// reason, is the answer, and a later file at the path is never taken for
/// the one the line named.
#[derive(Clone, Default)]
pub(crate) struct Waiting(Arc<Mutex<WaitingFiles>>);

#[derive(Default)]
struct WaitingFiles {
    pending: Vec<Pending>,
    /// Given up since capture last took them, for its report.
    given_up: Vec<Failure>,
}

/// One line's reference to a file that could not be read.
struct Pending {
    path: PathBuf,
    transcript: String,
    /// The line's manifest record, as it was first written.
    record: Json,
    /// The file the line named: its device and inode then.
    identity: (u64, u64),
    attempts: u32,
    at: Instant,
    failure: Failure,
}

impl Waiting {
    /// What is waiting to be read again, for `status`.
    pub(crate) fn failures(&self) -> Vec<Failure> {
        let waiting = self.0.lock().expect("waiting references");
        waiting.pending.iter().map(|p| p.failure.clone()).collect()
    }

    /// The references given up since the last call.
    pub(crate) fn take_given_up(&self) -> Vec<Failure> {
        std::mem::take(&mut self.0.lock().expect("waiting references").given_up)
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.0.lock().unwrap().pending.len()
    }

    /// Makes every waiting reference due now.
    #[cfg(test)]
    pub(crate) fn due_now(&self) {
        let now = Instant::now();
        for pending in &mut self.0.lock().unwrap().pending {
            pending.at = now;
        }
    }

    fn wait(&self, pending: Pending) {
        self.0
            .lock()
            .expect("waiting references")
            .pending
            .push(pending);
    }

    fn take_due(&self, now: Instant) -> Vec<Pending> {
        let mut waiting = self.0.lock().expect("waiting references");
        let (due, later) = std::mem::take(&mut waiting.pending)
            .into_iter()
            .partition(|p| p.at <= now);
        waiting.pending = later;
        due
    }
}

/// The device and inode of the file at `path`, following a link as the
/// read does.
fn identity(path: &Path) -> Option<(u64, u64)> {
    std::fs::metadata(path).ok().map(|m| (m.dev(), m.ino()))
}

/// Why a referenced file could not be read, in words that depend only on
/// the kind of failure, so a manifest's bytes (its identity) do not change
/// with an operating system's message.
fn unreadable_reason(error: &EngineError) -> String {
    match error {
        EngineError::Io(io) => format!("I/O error: {}", io.kind()),
        EngineError::Store(polylogue_store::StoreError::Io(io)) => {
            format!("I/O error: {}", io.kind())
        }
        other => other.to_string(),
    }
}

/// Whether a record refers to a local file by a relative path.
fn has_relative_reference(references: LocalReferences, value: &Json) -> std::io::Result<bool> {
    let mut relative = false;
    (references.each)(value, &mut |raw| {
        relative |= !Path::new(raw.strip_prefix("file://").unwrap_or(raw)).is_absolute();
        Ok(())
    })?;
    Ok(relative)
}

/// The working directory the last record before `start` recorded: read
/// backwards from `start` in windows, whole lines only.
fn directory_before(
    references: LocalReferences,
    stored: &polylogue_store::blobs::StoredChain,
    blobs: &polylogue_store::blobs::Blobs,
    start: u64,
) -> Result<Option<PathBuf>, EngineError> {
    const WINDOW: u64 = 1 << 16;
    let ranges = stored.ranges(blobs);
    let mut end = start;
    let mut carry = Vec::new();
    while end > 0 {
        let from = end.saturating_sub(WINDOW);
        let mut bytes = ranges.read(from, end)?;
        bytes.extend_from_slice(&carry);
        // The first piece may be the end of a line that began earlier.
        let first_line_end = if from == 0 {
            0
        } else {
            match bytes.iter().position(|b| *b == b'\n') {
                Some(at) => at + 1,
                None => {
                    carry = bytes;
                    end = from;
                    continue;
                }
            }
        };
        for line in bytes[first_line_end..].split(|b| *b == b'\n').rev() {
            if let Ok(value) = serde_json::from_slice::<Json>(line)
                && let Some(cwd) = (references.directory)(&value)
            {
                return Ok(Some(PathBuf::from(cwd)));
            }
        }
        carry = bytes[..first_line_end].to_vec();
        end = from;
    }
    Ok(None)
}

/// What a capture needs to collect the local files that the records of the
/// bytes it is about to commit name. The files are collected before those
/// bytes' commit is handed to the writer, so a crash between the two
/// repeats both and committed bytes never wait for their references.
#[derive(Clone)]
pub(crate) struct ReferenceCapture {
    references: LocalReferences,
    config: Config,
    waiting: Waiting,
}

/// What collecting a range's local files read and stored.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ReferenceCounts {
    pub read: u64,
    pub stored: u64,
}

impl ReferenceCapture {
    /// The collection for an origin whose records name local files.
    pub(crate) fn of(origin: &OriginSpec, config: &Config, waiting: &Waiting) -> Option<Self> {
        Some(Self {
            references: origin.local_references?,
            config: config.clone(),
            waiting: waiting.clone(),
        })
    }

    /// Collects the local files named by the records of chain `chain` of
    /// `input` that `new` holds from byte `from` on, before those bytes are
    /// committed. A record cut at `from` is finished from the chain's
    /// committed bytes, and a relative reference before any directory in
    /// `new` resolves against the directory recorded before `from`.
    pub(crate) fn collect(
        &self,
        context: &crate::pool::Context,
        input: &str,
        chain: Option<i64>,
        from: u64,
        new: impl std::io::Read,
        counts: &mut ReferenceCounts,
    ) -> Result<(), EngineError> {
        let stored = match chain {
            Some(chain) if from > 0 => Some(context.archive.open_chain(input, chain, from)?),
            _ => None,
        };
        // The bytes of the record the committed chain ends inside.
        let mut start = from;
        let mut carry = Vec::new();
        if let Some(stored) = &stored {
            let ranges = stored.ranges(&context.blobs);
            while start > 0 {
                let window = start.saturating_sub(1 << 16);
                let mut bytes = ranges.read(window, start)?;
                bytes.extend_from_slice(&carry);
                match bytes[..(start - window) as usize]
                    .iter()
                    .rposition(|&byte| byte == b'\n')
                {
                    Some(at) => {
                        carry = bytes.split_off(at + 1);
                        start = window + at as u64 + 1;
                        break;
                    }
                    None => {
                        carry = bytes;
                        start = window;
                    }
                }
            }
        }
        self.collect_from(
            context,
            input,
            stored.as_ref(),
            start,
            std::io::Read::chain(carry.as_slice(), new),
            counts,
        )
    }

    /// Scan from a known record boundary, consulting the compared chain
    /// only when a relative path needs a directory from an earlier record.
    pub(crate) fn collect_from(
        &self,
        context: &crate::pool::Context,
        input: &str,
        stored: Option<&polylogue_store::blobs::StoredChain>,
        start: u64,
        records: impl std::io::Read,
        counts: &mut ReferenceCounts,
    ) -> Result<(), EngineError> {
        let blobs = &context.blobs;
        let references = self.references;
        let mut before = || match stored {
            Some(stored) => directory_before(references, stored, blobs, start),
            None => Ok(None),
        };
        Collector::new(self, context).scan(
            std::io::BufReader::new(records),
            start,
            &mut before,
            input,
            counts,
        )
    }
}

/// The archive and its inputs writer for one scan.
pub(crate) struct Collector<'a> {
    capture: &'a ReferenceCapture,
    archive: &'a Archive,
    writer: &'a polylogue_store::archive::writer::ArchiveSender,
}

impl<'a> Collector<'a> {
    pub(crate) fn new(capture: &'a ReferenceCapture, context: &'a crate::pool::Context) -> Self {
        Self {
            capture,
            archive: &context.archive,
            writer: &context.originals,
        }
    }

    fn store(
        &self,
        prepared: polylogue_store::staging::PreparedBytes,
        batch: polylogue_store::Batch,
    ) -> Result<polylogue_store::staging::StoredInput, EngineError> {
        let item = polylogue_store::staging::PreparedBatch::new(batch, vec![prepared]);
        Ok(self
            .writer
            .commit_group(vec![item])?
            .outcome
            .pop()
            .ok_or_else(|| EngineError::internal("local file commit returned no input"))??)
    }

    /// Reads the records of `source`, which starts at byte `start` of
    /// `transcript`, collects the local files they name and stores the
    /// manifest of what was found.
    pub(crate) fn scan(
        &mut self,
        mut source: impl BufRead,
        start: u64,
        directory_before: &mut dyn FnMut() -> Result<Option<PathBuf>, EngineError>,
        transcript: &str,
        counts: &mut ReferenceCounts,
    ) -> Result<(), EngineError> {
        self.read_waiting_again()?;
        let references = self.capture.references;
        let mut manifest = None;
        let mut directory: Option<PathBuf> = None;
        // The directory recorded before `start`, looked up only when a
        // relative reference needs it.
        let mut looked_before = start == 0;
        let mut line = Vec::new();
        let mut offset = start;
        while source.read_until(b'\n', &mut line)? > 0 {
            if let Ok(value) = serde_json::from_slice::<Json>(&line) {
                if let Some(cwd) = (references.directory)(&value) {
                    // A relative recorded cwd is insufficient to resolve a ref.
                    directory = Some(PathBuf::from(cwd));
                }
                let relative = has_relative_reference(references, &value)?;
                if relative && directory.is_none() && !looked_before {
                    looked_before = true;
                    directory = directory_before()?;
                }
                (references.each)(&value, &mut |raw| {
                    let path = PathBuf::from(raw.strip_prefix("file://").unwrap_or(raw));
                    let resolved = if path.is_absolute() {
                        Some(path)
                    } else {
                        directory
                            .as_ref()
                            .filter(|p| p.is_absolute())
                            .map(|p| p.join(path))
                    };
                    let mut record = serde_json::json!({"type":"polylogue.local_reference","transcript":transcript,"source_start":offset,"source_end":offset+line.len() as u64,"reference":raw,"cwd":directory.as_ref().map(|p|p.to_string_lossy()),"path":resolved.as_ref().map(|p|p.to_string_lossy())});
                    if let Some(path) = resolved {
                        self.observe_local_file(&path, &mut record, counts);
                        self.wait_if_unreadable(&path, transcript, &record);
                    } else {
                        record["status"] = "unresolved".into();
                        record["reason"] = "relative reference has no recorded absolute cwd".into();
                    }
                    if manifest.is_none() {
                        manifest = Some(tempfile::tempfile_in(self.archive.staging_dir())?);
                    }
                    let output = manifest
                        .as_mut()
                        .expect("opened for the first local reference");
                    serde_json::to_writer(&mut *output, &record)?;
                    output.write_all(b"\n")?;
                    Ok(())
                })?;
            }
            offset += line.len() as u64;
            line.clear();
        }
        match manifest {
            Some(file) => self.store_reference_manifest(file, transcript),
            None => Ok(()),
        }
    }

    fn observe_local_file(&mut self, path: &Path, record: &mut Json, counts: &mut ReferenceCounts) {
        match self.capture_local_file(path, counts) {
            Ok(Some(hash)) => {
                record["status"] = "collected".into();
                record["input"] = hash.into();
            }
            Ok(None) => record["status"] = "missing".into(),
            Err(error) => {
                record["status"] = "unreadable".into();
                record["reason"] = unreadable_reason(&error).into();
            }
        }
    }

    /// A reference recorded unreadable waits to be read again while its
    /// path names a file whose identity is known.
    fn wait_if_unreadable(&self, path: &Path, transcript: &str, record: &Json) {
        if record["status"] != "unreadable" {
            return;
        }
        let Some(identity) = identity(path) else {
            return;
        };
        self.capture.waiting.wait(Pending {
            path: path.to_path_buf(),
            transcript: transcript.to_owned(),
            record: record.clone(),
            identity,
            attempts: 0,
            at: Instant::now() + crate::retry::RETRY_AFTER,
            failure: Failure::stated(
                path.display(),
                polylogue_model::Cause::Environment,
                polylogue_model::Code::Io,
                format!(
                    "a local file {transcript} names could not be read ({}); it is read again",
                    record["reason"].as_str().unwrap_or_default()
                ),
            ),
        });
    }

    /// Reads again the waiting references whose time has come. The file
    /// read is the one the line named only when the path still holds the
    /// same device and inode: a file that is gone is missing, and another
    /// file at the path is never attributed to the line. Each outcome is a
    /// new manifest record for the line, beside the first.
    fn read_waiting_again(&mut self) -> Result<(), EngineError> {
        let due = self.capture.waiting.take_due(Instant::now());
        if due.is_empty() {
            return Ok(());
        }
        let mut outcomes: BTreeMap<String, Vec<Json>> = BTreeMap::new();
        for mut pending in due {
            let mut record = pending.record.clone();
            record["attempt"] = (pending.attempts + 1).into();
            match identity(&pending.path) {
                None if !pending.path.exists() => {
                    record["status"] = "missing".into();
                    record["reason"] = "the unreadable file is gone".into();
                }
                Some(now) if now != pending.identity => {
                    record["status"] = "replaced".into();
                    record["reason"] = "the path now holds another file".into();
                }
                _ => {
                    let mut counts = ReferenceCounts::default();
                    match self.capture_local_file(&pending.path, &mut counts) {
                        Ok(Some(hash)) if identity(&pending.path) == Some(pending.identity) => {
                            record["status"] = "collected".into();
                            record["input"] = hash.into();
                        }
                        Ok(_) => {
                            record["status"] = "replaced".into();
                            record["reason"] = "the path now holds another file".into();
                        }
                        Err(error) => {
                            pending.attempts += 1;
                            if pending.attempts < ATTEMPTS {
                                pending.at = Instant::now()
                                    + crate::retry::RETRY_AFTER * 4u32.pow(pending.attempts);
                                self.capture.waiting.wait(pending);
                            } else {
                                let given_up = Failure::stated(
                                    pending.path.display(),
                                    polylogue_model::Cause::Environment,
                                    polylogue_model::Code::Io,
                                    format!(
                                        "a local file {} names could not be read after {ATTEMPTS} attempts: {}",
                                        pending.transcript,
                                        unreadable_reason(&error)
                                    ),
                                );
                                self.capture
                                    .waiting
                                    .0
                                    .lock()
                                    .expect("waiting references")
                                    .given_up
                                    .push(given_up);
                            }
                            continue;
                        }
                    }
                }
            }
            outcomes.entry(pending.transcript).or_default().push(record);
        }
        for (transcript, records) in outcomes {
            let mut manifest = tempfile::tempfile_in(self.archive.staging_dir())?;
            for record in records {
                serde_json::to_writer(&mut manifest, &record).map_err(std::io::Error::from)?;
                manifest.write_all(b"\n")?;
            }
            self.store_reference_manifest(manifest, &transcript)?;
        }
        Ok(())
    }

    fn store_reference_manifest(
        &mut self,
        mut manifest: std::fs::File,
        transcript: &str,
    ) -> Result<(), EngineError> {
        manifest.rewind()?;
        let prepared = self.archive.prepare_bytes(&mut manifest)?;
        let mut batch = crate::capture::batch(
            InputKey {
                id: prepared.hash().to_string(),
                format: polylogue_sources::origin::TOOL_CONTEXT.into(),
                route: polylogue_model::Route::Copy,
            },
            Change::First,
            prepared.len(),
        );
        batch.observation = Some(self.capture.config.observation(
            Path::new(&format!("codex-local-references/{transcript}.jsonl")),
            None,
        ));
        self.store(prepared, batch)?;
        Ok(())
    }

    pub(crate) fn capture_local_file(
        &mut self,
        path: &Path,
        counts: &mut ReferenceCounts,
    ) -> Result<Option<String>, EngineError> {
        let origin =
            polylogue_sources::origin::by_name("codex-local-file").expect("declared origin");
        let context = crate::source_read::SourceReadContext::of(
            &self.capture.config,
            path,
            origin.name,
            polylogue_store::source_read::ReadRoute::NativeCapture,
        );
        // A FIFO can block during open, before metadata can reject it. Check
        // the opened descriptor so replacing the path cannot bypass the check.
        let mut file = match std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(path)
        {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let before = file.metadata()?;
        if !before.is_file() {
            return Err(
                polylogue_store::StoreError::Failed(polylogue_model::Failure::stated(
                    "",
                    polylogue_model::Cause::Environment,
                    polylogue_model::Code::Io,
                    "local reference is not a regular file",
                ))
                .into(),
            );
        }
        let facts = FileFacts::of(&before);
        let prepared = self.archive.prepare_expected(&mut file, facts.size)?;
        crate::read::check_source(&file, path, facts)?;
        if facts.size != prepared.len() {
            return Err(polylogue_store::StoreError::SourceChanged(
                "local file changed during capture",
            )
            .into());
        }
        counts.read += prepared.len();
        let mut batch = crate::capture::batch(
            InputKey {
                id: prepared.hash().to_string(),
                format: origin.name.into(),
                route: polylogue_model::Route::Copy,
            },
            Change::First,
            prepared.len(),
        );
        batch.observation = Some(self.capture.config.observation(path, Some(facts)));
        batch.capture_read = Some(context.finish(
            polylogue_store::source_read::RawRange {
                start: 0,
                end: prepared.len(),
            },
            prepared.hash(),
        ));
        // The receiving transaction checks the content identity and
        // records the observed path even when it already has the bytes.
        let stored = self.store(prepared, batch)?;
        if !stored.already_stored {
            counts.stored += stored.length;
        }
        Ok(Some(stored.input))
    }
}

#[cfg(test)]
mod tests;
