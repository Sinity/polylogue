//! Tool-database reads run independently of file discovery and parsing.
//! Only the writer's bounded byte queue applies backpressure to a reader.
use crate::capture::{Capture, Location};
use crate::*;
use polylogue_store::activity;
use polylogue_store::staging::{PreparedBatch, StoredInput};
use polylogue_store::tool_databases::{DatabaseError, DatabaseReader};
use std::sync::mpsc::{TryRecvError, channel, sync_channel};
use std::thread::JoinHandle;

pub(super) struct DatabaseInput {
    pub path: PathBuf,
    pub input: InputKey,
    pub observation: Observation,
    pub source_read: crate::source_read::SourceReadContext,
}
#[derive(Default)]
pub(super) struct DatabaseCaptureResult {
    pub finished: bool,
    /// What failed, each about the database it failed for.
    pub errors: Vec<polylogue_model::Failure>,
    /// The databases this read looked at.
    looked_at: Vec<PathBuf>,
    pub changed: bool,
    pub inputs_seen: u64,
    pub bytes_stored: u64,
    stored: Vec<StoredDatabase>,
}
struct StoredDatabase {
    path: PathBuf,
    input: StoredInput,
    bytes: u64,
}
struct Worker {
    thread: JoinHandle<()>,
    result: Receiver<(DatabaseReader, DatabaseCaptureResult)>,
    progress: Receiver<StoredDatabase>,
    stop: Arc<std::sync::atomic::AtomicBool>,
}
/// The reader keeps what it compared each database with in the serving
/// index; a new serving index starts with a new one.
#[derive(Default)]
pub(super) struct Databases {
    reader: Option<DatabaseReader>,
    worker: Option<Worker>,
}
impl Databases {
    pub fn pending(&self) -> bool {
        self.worker.is_some()
    }
    pub fn needs_check(&self, path: &Path) -> bool {
        self.reader
            .as_ref()
            .is_none_or(|reader| reader.needs_check(path))
    }
    pub fn start(
        &mut self,
        inputs: Vec<DatabaseInput>,
        archive: Archive,
        writer: polylogue_store::WriterSender,
        wake: Option<crossbeam_channel::Sender<LoopMsg>>,
    ) -> Result<(), EngineError> {
        if self.pending() || inputs.is_empty() {
            return Ok(());
        }
        let mut reader = self.reader.take().unwrap_or_default();
        let (tx, result) = sync_channel(1);
        let (notify, progress) = channel();
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        reader.stop_when(Arc::clone(&stop));
        let cancelled = Arc::clone(&stop);
        let thread = polylogue_model::spawn_named("polylogue-databases", move || {
            let mut completed = DatabaseCaptureResult::default();
            let mut pending = Vec::new();
            for source in &inputs {
                if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                let _doing = activity::doing_on(
                    "reading a tool database",
                    source.path.display().to_string(),
                );
                completed.looked_at.push(source.path.clone());
                if let Err(error) =
                    reader.recall(&source.path, &archive, &source.input, &source.observation)
                {
                    completed.errors.push(
                        polylogue_model::Failure::new(source.path.display(), &error)
                            .doing("read database"),
                    );
                    continue;
                }
                let Some(due) = reader.observe(&source.path) else {
                    continue;
                };
                completed.inputs_seen += 1;
                let mut queue = match InputWriter::new(&archive, &writer, source) {
                    Ok(queue) => queue,
                    Err(error) => {
                        completed.errors.push(
                            polylogue_model::Failure::new(source.path.display(), &error)
                                .doing("read database"),
                        );
                        continue;
                    }
                };
                let observation = Observation {
                    seen_at_ms: source.source_read.clock.now_ms(),
                    ..source.observation.clone()
                };
                let outcome = polylogue_model::caught(|| {
                    reader.read(
                        &source.path,
                        &archive,
                        &source.input,
                        &observation,
                        due,
                        |bytes, observation| queue.append(bytes, observation),
                    )
                });
                match outcome {
                    Ok(Ok(report)) => {
                        completed.changed = true;
                        if let Err(error) = queue.enqueue_staged(report.snapshot) {
                            reader.forget(&source.path);
                            completed.errors.push(
                                polylogue_model::Failure::new(source.path.display(), &error)
                                    .doing("stage database"),
                            );
                            continue;
                        }
                    }
                    Ok(Err(error)) => {
                        reader.forget(&source.path);
                        completed.changed = true;
                        completed.errors.push(
                            polylogue_model::Failure::new(source.path.display(), &error)
                                .doing("read database"),
                        );
                        continue;
                    }
                    Err(panic) => {
                        completed.changed = true;
                        completed.errors.push(
                            polylogue_model::Failure::new(source.path.display(), &panic)
                                .doing("read database"),
                        );
                        reader = DatabaseReader::default();
                        reader.stop_when(Arc::clone(&cancelled));
                        continue;
                    }
                }
                // Another source can be read while these groups commit.
                pending.push((source, queue));
            }
            for (source, mut queue) in pending {
                let _doing = activity::doing_on(
                    "committing a tool database",
                    source.path.display().to_string(),
                );
                match queue.finish() {
                    Ok(Some(stored)) => {
                        if notify.send(stored).is_ok()
                            && let Some(wake) = &wake
                        {
                            let _ = wake.send(LoopMsg::Changed);
                        }
                    }
                    Ok(None) => {}
                    Err(error) => {
                        reader.forget(&source.path);
                        completed.changed = true;
                        completed.errors.push(
                            polylogue_model::Failure::new(source.path.display(), &error)
                                .doing("write database"),
                        );
                    }
                }
            }
            let _ = tx.send((reader, completed));
            if let Some(wake) = wake {
                let _ = wake.send(LoopMsg::Changed);
            }
        })?;
        self.worker = Some(Worker {
            thread,
            result,
            progress,
            stop,
        });
        Ok(())
    }
    pub fn completed(&mut self, wait: bool) -> DatabaseCaptureResult {
        let Some(worker) = &self.worker else {
            return DatabaseCaptureResult::default();
        };
        let result = if wait {
            worker.result.recv().map_err(|_| TryRecvError::Disconnected)
        } else {
            worker.result.try_recv()
        };
        // The last stored database is sent before the worker reports
        // completion.
        let stored: Vec<_> = worker.progress.try_iter().collect();
        let bytes_stored = stored.iter().map(|database| database.bytes).sum();
        let changed = !stored.is_empty();
        let mut completed = match result {
            Ok((reader, completed)) => {
                let worker = self.worker.take().expect("active worker");
                let _ = worker.thread.join();
                self.reader = Some(reader);
                DatabaseCaptureResult {
                    finished: true,
                    changed: changed || completed.changed,
                    ..completed
                }
            }
            Err(TryRecvError::Empty) => DatabaseCaptureResult {
                changed,
                ..DatabaseCaptureResult::default()
            },
            Err(TryRecvError::Disconnected) => {
                let worker = self.worker.take().expect("active worker");
                let _ = worker.thread.join();
                DatabaseCaptureResult {
                    finished: true,
                    errors: vec![polylogue_model::Failure::bug(
                        "tool databases",
                        "the database worker ended before its reply",
                    )],
                    changed: true,
                    ..DatabaseCaptureResult::default()
                }
            }
        };
        completed.bytes_stored = bytes_stored;
        completed.stored = stored;
        completed
    }
}
impl Drop for Databases {
    fn drop(&mut self) {
        if let Some(worker) = &self.worker {
            worker
                .stop
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        self.completed(true);
    }
}

type Acknowledgment = Receiver<Vec<polylogue_store::Result<polylogue_store::writer::Committed>>>;
struct InputWriter<'a> {
    archive: &'a Archive,
    writer: &'a polylogue_store::WriterSender,
    source: &'a DatabaseInput,
    length: u64,
    exists: bool,
    staged: Vec<PreparedBatch>,
    acknowledgment: Option<Acknowledgment>,
    bytes: u64,
}
impl<'a> InputWriter<'a> {
    fn new(
        archive: &'a Archive,
        writer: &'a polylogue_store::WriterSender,
        source: &'a DatabaseInput,
    ) -> Result<Self, DatabaseError> {
        let reads = ReadPool::open(archive)?;
        let reader = reads.reader()?;
        let progress = reader.latest_chain(&source.input.id)?;
        let out = Self {
            archive,
            writer,
            source,
            length: progress.as_ref().map_or(0, |p| p.stored),
            exists: progress.is_some(),
            staged: Vec::new(),
            acknowledgment: None,
            bytes: 0,
        };
        Ok(out)
    }
    fn append(&mut self, bytes: Vec<u8>, observation: &Observation) -> Result<(), DatabaseError> {
        let size = bytes.len() as u64;
        self.length += size;
        let (new_blob, files) = if bytes.is_empty() {
            (None, Vec::new())
        } else {
            let (blob, file) =
                polylogue_store::timing::time(polylogue_store::timing::TimedStage::Store, || {
                    self.archive.prepare_blob(&bytes)
                })?;
            (Some(blob), file.into_iter().collect())
        };
        let source_read = new_blob.as_ref().map(|blob| {
            self.source.source_read.finish(
                polylogue_store::source_read::RawRange {
                    start: self.length - size,
                    end: self.length,
                },
                blob.hash,
            )
        });
        let change = if !self.exists {
            Change::First
        } else if size > 0 {
            Change::Appended {
                from: self.length - size,
            }
        } else {
            Change::Unchanged
        };
        let mut batch = crate::capture::batch(self.source.input.clone(), change, self.length);
        batch.observation = Some(observation.clone());
        batch.continues = !self.staged.is_empty();
        batch.new_blob = new_blob;
        batch.capture_read = source_read;
        self.exists = true;
        // Only closed encodings and small batch metadata survive a callback;
        // no provider payload or open body descriptor accumulates in memory.
        self.staged.push(PreparedBatch { batch, files });
        self.bytes += size;
        activity::progressed();
        Ok(())
    }
    fn enqueue_staged(
        &mut self,
        snapshot: Option<polylogue_store::source_read::DatabaseSnapshotToken>,
    ) -> Result<(), DatabaseError> {
        if self.staged.is_empty() {
            return Ok(());
        }
        let snapshot = snapshot.ok_or_else(|| {
            polylogue_store::StoreError::internal("database sample has no consistent-read token")
        })?;
        let start = self.staged.iter().find_map(|part| {
            part.batch
                .capture_read
                .as_ref()
                .map(|source_read| source_read.range.start)
        });
        if let Some(start) = start {
            let window = polylogue_store::source_read::RawRange {
                start,
                end: self.length,
            };
            for part in &mut self.staged {
                if let Some(source_read) = &mut part.batch.capture_read {
                    source_read.file_state =
                        Some(polylogue_store::source_read::SourceFileState::Database {
                            stream: polylogue_store::source_read::RawStream {
                                source: source_read.source.clone(),
                                input: part.batch.input.clone(),
                                role: polylogue_store::source_read::RawStreamRole::DatabaseDump,
                            },
                            snapshot: snapshot.clone(),
                            window,
                        });
                    source_read.raw_total =
                        (source_read.range.end == window.end).then_some(window.end);
                }
            }
        }
        // The read transaction has completed before the group is written.
        self.acknowledgment = Some(self.writer.enqueue_group(
            std::mem::take(&mut self.staged),
            polylogue_store::writer::Waits::Sender,
        )?);
        Ok(())
    }
    fn finish(&mut self) -> Result<Option<StoredDatabase>, DatabaseError> {
        let Some(ack) = self.acknowledgment.take() else {
            return Ok(None);
        };
        let results = ack
            .recv()
            .map_err(|_| polylogue_store::StoreError::WriterGone)?;
        let mut input = None;
        for result in results {
            input = Some(result?.stored);
        }
        let input = input.ok_or_else(|| {
            polylogue_store::StoreError::internal("a database commit returned no input")
        })?;
        Ok(Some(StoredDatabase {
            path: self.source.path.clone(),
            input,
            bytes: self.bytes,
        }))
    }
}

impl Capture {
    /// The stored input ID of a database file, or its location ID before
    /// the first capture.
    pub(crate) fn database_input_id(&self, path: &Path, origin: &OriginSpec) -> String {
        self.locations
            .get(path)
            .filter(|known| known.origin.name == origin.name)
            .map(|known| known.input_id.clone())
            .unwrap_or_else(|| self.location_id(path))
    }

    /// Takes what the database worker committed: each database's location
    /// takes the chain and length the archive now holds.
    fn take_database_capture(&mut self, mut completed: DatabaseCaptureResult, report: &mut Report) {
        if completed.finished || completed.changed {
            activity::progressed();
        }
        report.inputs_seen += completed.inputs_seen;
        report.bytes_stored += completed.bytes_stored;
        // A database's failure is kept under its path, and ends when a
        // read of it works or it is gone; the worker's own under its name.
        if completed.finished {
            self.works("tool databases");
        }
        for path in std::mem::take(&mut completed.looked_at) {
            self.works(path);
        }
        for error in completed.errors {
            let about = if Path::new(&error.subject).is_absolute() {
                crate::capture::About::File(PathBuf::from(&error.subject))
            } else {
                crate::capture::About::Step(error.subject.clone())
            };
            self.failed(about, error, report);
        }
        for StoredDatabase { path, input, .. } in completed.stored {
            let Some(&origin) = self.databases.get(&path) else {
                continue;
            };
            self.locations.insert(
                path,
                Location {
                    chain: Some(input.chain),
                    stored: input.length,
                    ..Location::new(input.input, origin)
                },
            );
        }
    }

    /// Whether the index is behind the stored rows of the database at
    /// `path`. A database is read again only after the parse of its last
    /// read: the comparison a read starts from commits with that parse.
    fn parse_pending(&self, path: &Path) -> Result<bool, EngineError> {
        let Some(known) = self.locations.get(path) else {
            return Ok(false);
        };
        if !has_parse(known.origin) || known.stored == 0 {
            return Ok(false);
        }
        let Some(latest) = self.reads.reader()?.latest_chain(&known.input_id)? else {
            return Ok(false);
        };
        let need = polylogue_model::chain::parse_need(
            &latest.state,
            &polylogue_model::chain::ChainFacts {
                stored: latest.stored,
                parser: Some(known.origin.parse_version()),
                finished: latest.imported || known.origin.route.is_imported(),
            },
        );
        Ok(!matches!(need, polylogue_model::chain::ParseNeed::No))
    }

    /// Takes what the tool-database reader committed, and the reader
    /// itself once it has ended.
    pub(super) fn take_database_results(&mut self, report: &mut Report) {
        let completed = self.captures.completed(false);
        self.take_database_capture(completed, report);
    }

    /// Notes the tool databases among `found`, takes what the worker
    /// committed, and starts a read of the databases that changed: when
    /// `force`d or a database is new, and otherwise every `live_every`.
    pub(super) fn capture_databases(
        &mut self,
        found: &[collect::FoundFile],
        force: bool,
        report: &mut Report,
    ) -> Result<(), EngineError> {
        let mut new_database = false;
        for f in found.iter().filter(|f| f.origin.is_row_dump(&f.path)) {
            new_database |= self.databases.insert(f.path.clone(), f.origin).is_none();
        }
        self.take_database_results(report);
        let due = force
            || new_database
            || self
                .capture_checked
                .is_none_or(|at| at.elapsed() >= self.config.live_every);
        if !due || self.captures.pending() || self.databases.is_empty() {
            return Ok(());
        }
        self.capture_checked = Some(Instant::now());
        self.deferred_database = false;
        let mut sources = Vec::new();
        for (path, origin) in &self.databases {
            if !self.captures.needs_check(path) {
                continue;
            }
            if self.parse_pending(path)? {
                self.deferred_database = true;
            } else {
                sources.push((path.clone(), *origin));
            }
        }
        // Each path is one consistent snapshot. File modification time
        // cannot order database activity (especially in WAL mode).
        let databases = collect::interleave_origins(sources, |(_, origin)| origin.name)
            .into_iter()
            .map(|(path, origin)| DatabaseInput {
                input: InputKey {
                    id: self.database_input_id(&path, origin),
                    format: origin.name.into(),
                    route: polylogue_model::Route::Live,
                },
                observation: self.observation(&path, None),
                source_read: self.source_read_context(&path, origin.name),
                path,
            })
            .collect();
        self.captures.start(
            databases,
            self.archive.clone(),
            self.writer.clone(),
            self.wake.clone(),
        )
    }
}

#[cfg(test)]
mod tests;
