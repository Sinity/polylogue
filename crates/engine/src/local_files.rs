//! Local-image references in session files are read when observed. Recorded directories
//! alone resolve relative paths; coverage facts survive with the captured bytes.
use crate::*;
use polylogue_model::Json;
use polylogue_sources::origin::LocalReferences;
use std::io::{BufRead, Seek, Write};
use std::os::unix::fs::OpenOptionsExt;

/// Whether a record refers to a local file by a relative path.
fn has_relative_reference(references: LocalReferences, value: &Json) -> bool {
    let mut relative = false;
    let _ = (references.each)(value, &mut |raw| {
        relative |= !Path::new(raw.strip_prefix("file://").unwrap_or(raw)).is_absolute();
        Ok(())
    });
    relative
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
}

/// What collecting a range's local files read and stored.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ReferenceCounts {
    pub read: u64,
    pub stored: u64,
}

impl ReferenceCapture {
    /// The collection for an origin whose records name local files.
    pub(crate) fn of(origin: &OriginSpec, config: &Config) -> Option<Self> {
        Some(Self {
            references: origin.local_references?,
            config: config.clone(),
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

/// One scan's collection: the archive, the serving writer and a reader of
/// which inputs the archive already holds.
pub(crate) struct Collector<'a> {
    capture: &'a ReferenceCapture,
    archive: &'a Archive,
    writer: polylogue_store::WriterSender,
    read_memory: u64,
    reads: Option<ReadPool>,
}

impl<'a> Collector<'a> {
    pub(crate) fn new(capture: &'a ReferenceCapture, context: &'a crate::pool::Context) -> Self {
        Self {
            capture,
            archive: &context.archive,
            writer: context.writer(),
            read_memory: context.read_memory,
            reads: None,
        }
    }

    /// Whether the archive holds input `id`.
    fn holds(&mut self, id: &str) -> Result<bool, EngineError> {
        if self.reads.is_none() {
            self.reads = Some(self.writer.read_pool(1, self.read_memory)?);
        }
        let reads = self.reads.as_ref().expect("opened above");
        Ok(reads.reader()?.latest_chain(id)?.is_some())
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
                let relative = has_relative_reference(references, &value);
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
                record["reason"] = error.to_string().into();
            }
        }
    }

    fn store_reference_manifest(
        &mut self,
        mut manifest: std::fs::File,
        transcript: &str,
    ) -> Result<(), EngineError> {
        manifest.rewind()?;
        let prepared = self.archive.prepare_bytes(&mut manifest)?;
        let hash = prepared.hash();
        let id = hash.to_string();
        if !self.holds(&id)? {
            let origin =
                polylogue_sources::origin::by_name(polylogue_sources::origin::TOOL_CONTEXT)
                    .expect("declared origin");
            let observation = crate::capture::observation(
                &self.capture.config,
                Path::new(&format!("codex-local-references/{transcript}.jsonl")),
                None,
            );
            let batch = polylogue_store::Batch {
                input: InputKey {
                    id,
                    format: origin.name.into(),
                    route: polylogue_model::Route::Copy,
                },
                change: Change::First,
                observation: Some(observation),
                continues: false,
                new_blob: Some(polylogue_store::NewBlob::whole(
                    prepared.hash(),
                    prepared.len(),
                )),
                blobs: Vec::new(),
                length: prepared.len(),
                // A local file is kept, not parsed: it has no parse state.
                parse: Vec::new(),
                capture_read: None,
                release: Default::default(),
            };
            self.writer
                .store_group(vec![polylogue_store::staging::PreparedBatch {
                    batch,
                    files: vec![prepared],
                }])?
                .pop()
                .expect("coverage result")?;
        }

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
        let prepared = self.archive.prepare_bytes(&mut file)?;
        if facts != FileFacts::of(&file.metadata()?) || facts.size != prepared.len() {
            return Err(polylogue_store::StoreError::SourceChanged(
                "local file changed during capture",
            )
            .into());
        }
        let id = prepared.hash().to_string();
        counts.read += prepared.len();
        let exists = self.holds(&id)?;
        let observation = crate::capture::observation(&self.capture.config, path, Some(facts));
        let source_read = context.finish(
            polylogue_store::source_read::RawRange {
                start: 0,
                end: prepared.len(),
            },
            prepared.hash(),
        );
        let batch = polylogue_store::Batch {
            input: InputKey {
                id: id.clone(),
                format: origin.name.into(),
                route: polylogue_model::Route::Copy,
            },
            change: if exists {
                Change::Unchanged
            } else {
                Change::First
            },
            observation: Some(observation),
            continues: false,
            new_blob: None,
            blobs: Vec::new(),
            length: prepared.len(),
            parse: Vec::new(),
            capture_read: Some(source_read),
            release: Default::default(),
        };
        if !exists {
            counts.stored += prepared.len();
        }
        // Equal content may have another observed source path.
        if exists {
            self.writer
                .store_group(vec![polylogue_store::staging::PreparedBatch {
                    batch,
                    files: Vec::new(),
                }])?
                .pop()
                .expect("one local result")?;
        } else {
            self.writer.store_bytes(prepared, batch)?;
        }
        Ok(Some(id))
    }
}

#[cfg(test)]
mod tests;
