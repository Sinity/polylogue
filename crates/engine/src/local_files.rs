//! Local-image references in session files are read when observed. Recorded directories
//! alone resolve relative paths; coverage facts survive with the captured bytes.
use crate::*;
use polylogue_model::Json;
use polylogue_sources::origin::LocalReferences;
use polylogue_store::index::rebuild::LocalFileScan;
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

impl Engine {
    /// Source positions cannot advance before attachment observations. This
    /// plan path also resumes a capture interrupted after byte commit.
    pub(crate) fn observe_local_references(
        &mut self,
        plan: &crate::plan::Plan,
        pass: &mut Pass,
        saved: Option<LocalFileScan>,
    ) -> Result<Option<LocalFileScan>, EngineError> {
        // A loop without sources reads no file outside the archive, a
        // referenced image included.
        let Some(references) = plan.origin.local_references else {
            return Ok(None);
        };
        if !self.config.reads_sources || plan.input.route.is_imported() {
            return Ok(None);
        }
        let Change::Reparse { chain } = plan.change else {
            return Ok(None);
        };
        if let Some(saved) = saved {
            match saved {
                LocalFileScan::Empty => return Ok(Some(saved)),
                LocalFileScan::Manifest { hash, retry } => {
                    let id = hash.to_string();
                    let progress = self.reads.reader()?.latest_chain(&id)?;
                    if let Some(progress) = progress {
                        if retry {
                            let chain = self.reads.reader()?.stored_chain(
                                &id,
                                progress.chain,
                                progress.stored,
                            )?;
                            let input =
                                std::io::BufReader::new(chain.reader(Arc::clone(&self.blobs)));
                            self.retry_local_files(input, &plan.input.id, pass)?;
                        }
                        return Ok(Some(saved));
                    }
                    // A restored archive may end before the observation manifest.
                }
            }
        }
        let stored = self
            .reads
            .reader()
            .and_then(|reader| reader.stored_chain(&plan.input.id, chain, plan.size))?;
        // Only the records this reading parses are looked at: an append's
        // records, or every record when the reading starts again.
        let start = plan.parse_pos.min(plan.size);
        let blobs = Arc::clone(&self.blobs);
        let mut before = || directory_before(references, &stored, &blobs, start);
        if start == 0 {
            return self
                .capture_local_files(
                    std::io::BufReader::new(stored.reader(Arc::clone(&self.blobs))),
                    references,
                    0,
                    &mut before,
                    &plan.input.id,
                    pass,
                )
                .map(Some);
        }
        let appended = stored.read_range(&self.blobs, start, plan.size)?;
        self.capture_local_files(
            std::io::Cursor::new(appended),
            references,
            start,
            &mut before,
            &plan.input.id,
            pass,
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
        pass: &mut Pass,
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
                        self.observe_local_file(&path, &mut record, pass);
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

    fn observe_local_file(&mut self, path: &Path, record: &mut Json, pass: &mut Pass) {
        match self.capture_local_file(path, pass) {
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

    /// Collected bytes already belong to the archive. Retry paths whose bytes
    /// were missing without opening the original transcript or collected files.
    fn retry_local_files(
        &mut self,
        input: impl BufRead,
        transcript: &str,
        pass: &mut Pass,
    ) -> Result<(), EngineError> {
        let mut updates = tempfile::tempfile_in(self.archive.staging_dir())?;
        let mut changed = false;
        let mut retry = false;
        for line in input.lines() {
            let line = line?;
            let mut record: Json = serde_json::from_str(&line).map_err(std::io::Error::from)?;
            if matches!(record["status"].as_str(), Some("missing" | "unreadable")) {
                let path = record["path"]
                    .as_str()
                    .ok_or_else(|| {
                        EngineError::internal(
                            "local reference manifest is missing its recorded path",
                        )
                    })?
                    .to_owned();
                let old = record.clone();
                if let Some(object) = record.as_object_mut() {
                    object.remove("reason");
                }
                self.observe_local_file(Path::new(&path), &mut record, pass);
                changed |= record != old;
                retry |= record["status"] != "collected";
            }
            serde_json::to_writer(&mut updates, &record).map_err(std::io::Error::from)?;
            updates.write_all(b"\n")?;
        }
        if changed {
            self.store_reference_manifest(updates, transcript, retry)?;
        }
        Ok(())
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
        pass: &mut Pass,
    ) -> Result<Option<String>, EngineError> {
        let origin =
            polylogue_sources::origin::by_name("codex-local-file").expect("declared origin");
        let context = self.source_read_context(
            path,
            origin.name,
            polylogue_store::capture_read::ReadRoute::NativeCapture,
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
        pass.bytes_read += prepared.len();
        let exists = self.reads.reader()?.latest_chain(&id)?.is_some();
        let observation = self.observation(path, Some(facts));
        let source_read = context.finish(
            polylogue_store::capture_read::RawRange {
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
            pass.bytes_stored += prepared.len();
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
