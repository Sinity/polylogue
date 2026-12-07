//! Local-image references in session files are read when observed. Recorded directories
//! alone resolve relative paths; coverage facts survive with the captured bytes.
use crate::capture::Capture;
use crate::*;
use polylogue_model::Json;
use polylogue_sources::origin::LocalReferences;
use std::io::{BufRead, Seek, Write};
use std::os::unix::fs::OpenOptionsExt;

/// What a scan of a transcript's local references recorded: nothing, or
/// the manifest stored under `hash`, with whether some paths were not
/// collected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LocalFileScan {
    Empty,
    Manifest {
        hash: polylogue_model::BlobHash,
        retry: bool,
    },
}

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
    let mut end = start;
    let mut carry = Vec::new();
    while end > 0 {
        let from = end.saturating_sub(WINDOW);
        let mut bytes = stored.read_range(blobs, from, end)?;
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

impl Capture {
    /// Reopens a local observation whose original bytes committed before
    /// the reference capture could finish.
    pub(crate) fn resume_local_file_capture(
        &mut self,
        report: &mut Report,
    ) -> Result<(), EngineError> {
        let inputs: std::collections::BTreeSet<_> = self
            .locations
            .values()
            .filter(|state| state.origin.local_references.is_some())
            .map(|state| state.input_id.clone())
            .collect();
        let through = self.reads.reader()?.projected_archive_position()?.inputs;
        let inputs: Vec<&str> = inputs.iter().map(String::as_str).collect();
        for batch in inputs.chunks(128) {
            self.archive.stop().check()?;
            let pending = self.reads.reader()?.pending_chains_for(
                batch,
                crate::parser_versions(),
                through,
            )?;
            for chain in pending {
                if !chain.current || chain.imported {
                    continue;
                }
                let Some(origin) = polylogue_sources::origin::by_name(&chain.format) else {
                    continue;
                };
                if chain
                    .state
                    .version()
                    .is_some_and(|version| version != origin.parse_version())
                {
                    continue;
                }
                let Some(references) = origin.local_references else {
                    continue;
                };
                self.capture_chain_references(
                    references,
                    &chain.input,
                    chain.chain,
                    chain.parse_from,
                    chain.stored,
                    report,
                )?;
            }
        }
        Ok(())
    }

    pub(crate) fn capture_referenced_files(
        &mut self,
        origin: &'static OriginSpec,
        path: &Path,
        input: &str,
        chain: i64,
        captured: std::ops::Range<u64>,
        report: &mut Report,
    ) {
        let Some(references) = origin.local_references else {
            return;
        };
        if captured.is_empty() {
            return;
        }
        // The failure is about the file whose bytes name them: it ends
        // when a later range's references are stored, or with the file.
        let step = crate::capture::About::References(path.to_path_buf());
        match self.capture_chain_references(
            references,
            input,
            chain,
            captured.start,
            captured.end,
            report,
        ) {
            Ok(_) => self.retries.ended(&step),
            Err(error) => {
                let failure =
                    polylogue_model::Failure::new(input, &error).doing("capture local references");
                report.errors.push(failure.clone());
                self.retries.failed(step, failure, None);
            }
        }
    }

    fn capture_chain_references(
        &mut self,
        references: LocalReferences,
        input: &str,
        chain: i64,
        from: u64,
        size: u64,
        report: &mut Report,
    ) -> Result<Option<LocalFileScan>, EngineError> {
        let stored = self.reads.reader()?.stored_chain(input, chain, size)?;
        // The previous acquisition may have ended inside a record. Finish
        // that record with the newly captured bytes.
        let mut start = from.min(size);
        while start > 0 {
            let window = start.saturating_sub(1 << 16);
            let bytes = stored.read_range(&self.blobs, window, start)?;
            if let Some(at) = bytes.iter().rposition(|&byte| byte == b'\n') {
                start = window + at as u64 + 1;
                break;
            }
            start = window;
        }
        let blobs = Arc::clone(&self.blobs);
        let mut before = || directory_before(references, &stored, &blobs, start);
        self.capture_local_files(
            std::io::BufReader::new(stored.reader_from(Arc::clone(&self.blobs), start)?),
            references,
            start,
            &mut before,
            input,
            report,
        )
        .map(Some)
    }

    pub(crate) fn capture_local_files(
        &mut self,
        mut source: impl BufRead,
        references: LocalReferences,
        start: u64,
        directory_before: &mut dyn FnMut() -> Result<Option<PathBuf>, EngineError>,
        transcript: &str,
        report: &mut Report,
    ) -> Result<LocalFileScan, EngineError> {
        let mut manifest = None;
        let mut directory: Option<PathBuf> = None;
        // The directory recorded before `start`, looked up only when a
        // relative reference needs it.
        let mut looked_before = start == 0;
        let mut line = Vec::new();
        let mut offset = start;
        let mut retry = false;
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
                        self.observe_local_file(&path, &mut record, report);
                        retry |= record["status"] != "collected";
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
            Some(file) => self.store_reference_manifest(file, transcript, retry),
            None => Ok(LocalFileScan::Empty),
        }
    }

    fn observe_local_file(&mut self, path: &Path, record: &mut Json, report: &mut Report) {
        match self.capture_local_file(path, report) {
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
        retry: bool,
    ) -> Result<LocalFileScan, EngineError> {
        manifest.rewind()?;
        let prepared = self.archive.prepare_bytes(&mut manifest)?;
        let hash = prepared.hash();
        let id = hash.to_string();
        if self.reads.reader()?.latest_chain(&id)?.is_none() {
            let origin =
                polylogue_sources::origin::by_name(polylogue_sources::origin::TOOL_CONTEXT)
                    .expect("declared origin");
            let observation = self.observation(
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

        Ok(LocalFileScan::Manifest { hash, retry })
    }

    fn capture_local_file(
        &mut self,
        path: &Path,
        report: &mut Report,
    ) -> Result<Option<String>, EngineError> {
        let origin =
            polylogue_sources::origin::by_name("codex-local-file").expect("declared origin");
        let context = self.source_read_context(path, origin.name);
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
        report.bytes_read += prepared.len();
        let exists = self.reads.reader()?.latest_chain(&id)?.is_some();
        let observation = self.observation(path, Some(facts));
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
            report.bytes_stored += prepared.len();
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
