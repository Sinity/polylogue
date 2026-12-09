//! Rollouts share recorded identities across locations and encodings. Decoding
//! streams into compressed preparation; no plaintext transcript is staged.
use crate::capture::{Capture, Location};
use crate::*;
use polylogue_sources::origin::{InputIdentity, RecordedId};
use polylogue_store::staging::{PreparedBatch, PreparedBytes};
use std::io::{BufRead, BufReader, Read, Seek};

/// A file named by the ID it states rather than by its place (a Codex
/// rollout, plain or compressed), with how it states it. The origin's
/// other files are locations.
pub(crate) fn provider_id(
    found: &collect::FoundFile,
) -> Option<polylogue_sources::origin::ProviderId> {
    match found.origin.input_identity {
        polylogue_sources::InputIdentity::ProviderId(id)
            if is_compressed(found) || (id.named)(&found.path) =>
        {
            Some(id)
        }
        _ => None,
    }
}

pub(crate) fn is_rollout(found: &collect::FoundFile) -> bool {
    provider_id(found).is_some()
}

const UNIDENTIFIED_ROLLOUT: &str = "codex:unidentified-rollout:";

fn rollout_input(
    recorded: RecordedId,
    machine: &str,
    path: &Path,
    compressed: bool,
) -> Option<String> {
    match recorded {
        RecordedId::Named(id) => Some(InputIdentity::provider_named(&id, machine)),
        RecordedId::Incomplete => None,
        RecordedId::Unrecognized => {
            let location = if compressed {
                location_id(machine, &path.with_extension(""))
            } else {
                location_id(machine, path)
            };
            Some(format!("{UNIDENTIFIED_ROLLOUT}{location}"))
        }
    }
}

/// The stored input name records that the provider did not identify it.
/// It still means the same thing when a rebuild reads the chain alone.
pub(crate) fn rollout_refusal(input: &InputKey) -> Option<&'static str> {
    input
        .id
        .starts_with(UNIDENTIFIED_ROLLOUT)
        .then_some("first complete Codex rollout record does not name a session")
}

fn is_compressed(found: &collect::FoundFile) -> bool {
    found.origin.compressed_form_of.is_some()
}

/// The origin whose parser reads a found file: its own, or for a compressed
/// file the origin it is a compressed form of.
pub(crate) fn read_as(found: &'static OriginSpec) -> &'static OriginSpec {
    found
        .compressed_form_of
        .and_then(polylogue_sources::origin::by_name)
        .unwrap_or(found)
}

pub(crate) fn decoded(
    source: &std::fs::File,
    compressed: bool,
) -> std::io::Result<Box<dyn BufRead>> {
    let mut file = source.try_clone()?;
    file.rewind()?;
    if compressed {
        Ok(Box::new(BufReader::new(zstd::stream::read::Decoder::new(
            file,
        )?)))
    } else {
        Ok(Box::new(BufReader::new(file)))
    }
}

/// Reads until `buffer` is full or the stream ends; how many bytes it read.
fn read_up_to(stream: &mut impl Read, buffer: &mut [u8]) -> std::io::Result<usize> {
    let mut held = 0;
    while held < buffer.len() {
        match stream.read(&mut buffer[held..]) {
            Ok(0) => break,
            Ok(n) => held += n,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(held)
}

fn matching_revision(
    reader: &polylogue_store::Reader<'_>,
    blobs: &Arc<polylogue_store::blobs::Blobs>,
    input: &str,
    source: &std::fs::File,
    compressed: bool,
) -> polylogue_store::Result<Option<polylogue_store::read::RevisionPoint>> {
    let mut stream = decoded(source, compressed)?;
    let mut hash = blake3::Hasher::new();
    let mut length = 0u64;
    let mut buffer = [0; 65536];
    loop {
        let n = stream.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
        length += n as u64;
    }
    let expected = hash.finalize();
    let mut found = None;
    reader.visit_revisions_at_length(input, length, |point| {
        let chain = reader.stored_chain(input, point.chain, point.length)?;
        let mut stream = chain.reader(Arc::clone(blobs));
        let mut actual = blake3::Hasher::new();
        loop {
            let n = stream.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            actual.update(&buffer[..n]);
        }
        let matches = actual.finalize() == expected;
        if matches {
            found = Some(point);
        }
        Ok(matches)
    })?;
    Ok(found)
}

/// What capture decides for a found rollout: nothing, or a capture of its
/// bytes for a worker to run.
pub(crate) enum RolloutStep {
    Unchanged,
    Capture(Box<RolloutCapture>),
}

/// The writer's answer to a stored group.
type GroupReply = Receiver<Vec<polylogue_store::Result<polylogue_store::writer::Committed>>>;

struct RolloutReply {
    receiver: GroupReply,
    queued_at: std::time::Instant,
}

/// A rollout capture prepared on the thread that hands out work, holding
/// everything the capture needs from the engine, so a parse worker prepares
/// the bytes and hands them to the writer while parsing goes on
/// ([`RolloutCapture::run`]).
pub(crate) struct RolloutCapture {
    pub(crate) path: PathBuf,
    /// The input named by the rollout or, when it names none, by its location.
    pub(crate) input: String,
    pub(crate) found_origin: &'static OriginSpec,
    pub(crate) facts: FileFacts,
    context: crate::source_read::SourceReadContext,
    observation: Observation,
    /// The local files the rollout's new records name are collected
    /// before its bytes are handed to the writer.
    references: Option<crate::local_files::ReferenceCapture>,
}

/// What a worker's rollout capture did, for the feeder to record.
pub(crate) struct CapturedRollout {
    pub(crate) path: PathBuf,
    pub(crate) input: String,
    pub(crate) times: crate::CaptureTimes,
    found_origin: &'static OriginSpec,
    facts: FileFacts,
    /// None when the file changed before or while it was read: nothing was
    /// stored, and the capture is prepared again from the new file facts.
    outcome: Result<Option<RolloutCaptureState>, EngineError>,
    /// The writer's answer for the group the capture handed it.
    reply: Option<RolloutReply>,
}

struct RolloutCaptureState {
    added: u64,
    /// Bytes of the file read to capture it.
    read: u64,
    /// What collecting the local files its new records name read and stored.
    collected: crate::local_files::ReferenceCounts,
}

impl CapturedRollout {
    /// Waits for the writer's answer to the stored group: off the thread
    /// that hands out work.
    pub(crate) fn answered(&mut self) {
        let Some(reply) = self.reply.take() else {
            return;
        };
        let outcomes = reply.receiver.recv();
        self.times.write_ack_seconds = reply.queued_at.elapsed().as_secs_f64();
        let outcomes = match outcomes {
            Ok(outcomes) => outcomes,
            Err(_) => {
                self.outcome = Err(polylogue_store::StoreError::WriterGone.into());
                return;
            }
        };
        for outcome in outcomes {
            if let Err(error) = outcome {
                self.outcome = Err(error.into());
                return;
            }
        }
    }
}

impl RolloutCapture {
    /// Prepares the rollout's bytes (and a compressed file's own bytes) and
    /// hands them to the writer as one group. Runs on a parse worker, which
    /// goes on to other work while the writer stores them.
    pub(crate) fn run(self, context: &crate::pool::Context) -> CapturedRollout {
        let (archive, blobs) = (&context.archive, &context.blobs);
        let (writer, read_memory) = (context, context.read_memory);
        let (path, input, facts) = (self.path.clone(), self.input.clone(), self.facts);
        let found_origin = self.found_origin;
        let mut capture = crate::CaptureTimes::default();
        let started = std::time::Instant::now();
        let stored =
            polylogue_store::timing::time(polylogue_store::timing::TimedStage::Store, || {
                let compressed = self.found_origin.compressed_form_of.is_some();
                // A live plain rollout can grow again while its committed
                // prefix is read. Pin one version before expensive comparison
                // when the source and staging mount can share its blocks.
                let sample = if compressed {
                    None
                } else {
                    read::FrozenFile::sample(&self.path, self.facts, &archive.staging_dir())?
                };
                let first = self.store(
                    archive,
                    blobs,
                    writer,
                    read_memory,
                    sample.as_ref(),
                    &mut capture,
                )?;
                if first.is_some() || compressed || sample.is_some() {
                    return Ok(first);
                }
                let frozen =
                    read::freeze_after_growth(&self.path, self.facts, &archive.staging_dir())?;
                match frozen {
                    Some(frozen) => self.store(
                        archive,
                        blobs,
                        writer,
                        read_memory,
                        Some(&frozen),
                        &mut capture,
                    ),
                    None => Ok(None),
                }
            });
        capture.worker_seconds = started.elapsed().as_secs_f64();
        let (outcome, reply) = match stored {
            Ok(Some((captured, reply))) => (Ok(Some(captured)), Some(reply)),
            Ok(None) => (Ok(None), None),
            Err(error) => (Err(error), None),
        };
        CapturedRollout {
            path,
            input,
            times: capture,
            found_origin,
            facts,
            outcome,
            reply,
        }
    }

    fn store(
        &self,
        archive: &polylogue_store::Archive,
        blobs: &Arc<polylogue_store::blobs::Blobs>,
        serving: &crate::pool::Context,
        read_memory: u64,
        frozen: Option<&read::FrozenFile>,
        work: &mut crate::CaptureTimes,
    ) -> Result<Option<(RolloutCaptureState, RolloutReply)>, EngineError> {
        let path = &self.path;
        let id = &self.input;
        let found_origin = self.found_origin;
        let facts = self.facts;
        let context = &self.context;
        let mut observation = self.observation.clone();
        let origin = read_as(found_origin);
        let compressed = found_origin.compressed_form_of.is_some();
        let reads = serving.writer().read_pool(1, read_memory)?;
        let (mut source, observed) = match frozen {
            Some(frozen) => {
                let source = frozen.open()?;
                let InputIdentity::ProviderId(provider) = found_origin.input_identity else {
                    unreachable!("a captured rollout has a provider ID");
                };
                let recorded = (provider.read)(&mut decoded(&source, false)?)?;
                if rollout_input(recorded, &observation.machine, path, false).as_ref() != Some(id) {
                    return Ok(None);
                }
                (source, frozen.observed.clone())
            }
            None => {
                let source = std::fs::File::open(path)?;
                let metadata = source.metadata()?;
                if FileFacts::of(&metadata) != facts {
                    return Ok(None);
                }
                (source, read::file_snapshot(&metadata)?)
            }
        };
        // The compressed file is recorded as the container of its decoded
        // bytes, by its hash and length; its own bytes are not stored.
        let original = if compressed {
            let mut hasher = blake3::Hasher::new();
            let length = std::io::copy(&mut source, &mut hasher)?;
            Some((
                polylogue_model::BlobHash(*hasher.finalize().as_bytes()),
                length,
            ))
        } else {
            None
        };
        // A read holds the index file against the writer's commits, so each
        // read ends before the file's bytes are compared or prepared.
        let (previous, chain) = {
            let reader = reads.reader()?;
            let previous = reader.latest_stored_chain(id)?;
            let chain = match &previous {
                Some(previous) => Some(reader.stored_chain(id, previous.chain, previous.stored)?),
                _ => None,
            };
            (previous, chain)
        };
        let mut stream = decoded(&source, compressed)?;
        let mut same = false;
        let mut appended = false;
        let mut historical = None;
        // The copy ends inside the stored chain and every byte it holds is
        // the chain's byte at its place: how many bytes it holds.
        let mut shorter = None;
        if let Some(chain) = chain {
            let compared =
                compare_rollout_prefix(chain.reader(Arc::clone(blobs)), &mut stream, path, work)?;
            if compared == RolloutPrefix::Matches {
                same = stream.fill_buf()?.is_empty();
                appended = !same;
            } else {
                if let RolloutPrefix::Shorter(length) = compared {
                    shorter = (length > 0).then_some(length);
                }
                // A copy ending where a stored revision ends is that
                // revision seen again; one ending between revisions is the
                // chain seen back holding a prefix.
                historical = matching_revision(&reads.reader()?, blobs, id, &source, compressed)?;
                if historical.is_some() {
                    shorter = None;
                }
                stream = decoded(&source, compressed)?;
            }
        }
        // Equal decoded content still has a body that was read. Keep its
        // encoding through the immutable Accepted/Unresolved outcome.
        // A shorter copy stores no bytes: the chain holds them already.
        let prepared = match shorter {
            Some(_) => None,
            None => Some(archive.prepare_bytes(if same || historical.is_some() {
                decoded(&source, compressed)?
            } else {
                stream
            })?),
        };
        if frozen.is_none()
            && (FileFacts::of(&source.metadata()?) != facts
                || std::fs::metadata(path).map(|m| FileFacts::of(&m))? != facts)
        {
            return Ok(None);
        }
        let length = if let Some(held) = shorter {
            held
        } else if let Some(point) = historical {
            point.length
        } else if same {
            previous.as_ref().expect("same stored input").stored
        } else {
            prepared.as_ref().expect("new bytes").len()
                + if appended {
                    previous.as_ref().expect("prefix").stored
                } else {
                    0
                }
        };
        let added = if same || historical.is_some() || shorter.is_some() {
            0
        } else {
            prepared.as_ref().expect("new bytes").len()
        };
        let mut collected = crate::local_files::ReferenceCounts::default();
        if let Some(references) = &self.references
            && added > 0
        {
            let from = match (&previous, appended) {
                (Some(previous), true) => previous.stored,
                _ => 0,
            };
            references.collect(
                serving,
                id,
                previous.as_ref().map(|previous| previous.chain),
                from,
                prepared.as_ref().expect("new bytes").reader()?,
                &mut collected,
            )?;
        }
        let mut group = Vec::new();
        if let Some((container, container_length)) = original {
            observation.container = Some(polylogue_store::InContainer {
                container,
                format: "zstd".into(),
                container_length,
                member_count: 1,
                position: 0,
                kind: "file".into(),
                path_bytes: path
                    .with_extension("")
                    .file_name()
                    .unwrap_or_default()
                    .as_encoded_bytes()
                    .to_vec(),
                stored_length: Some(container_length),
                checksum: None,
                modified_at: i64::try_from(facts.mtime_ns / 1_000_000).ok(),
                within: None,
                directories: Vec::new(),
            });
        }
        let change = if shorter.is_some() {
            // Every byte the copy holds is the stored chain's byte at its
            // place: the chain seen back, as a shorter plain file is.
            Change::Shorter {
                chain: previous.as_ref().expect("a stored chain").chain,
            }
        } else if let Some(point) = historical {
            Change::Observed {
                revision: point.number,
                chain: point.chain,
            }
        } else if same {
            Change::Unchanged
        } else if appended {
            Change::Appended {
                from: previous.as_ref().expect("prefix").stored,
            }
        } else if previous.is_some() {
            Change::Rewritten
        } else {
            Change::First
        };
        let role = if compressed {
            polylogue_store::source_read::RawStreamRole::DecodedMember {
                codec: "zstd".into(),
                member_index: 0,
                path_bytes: observation
                    .container
                    .as_ref()
                    .expect("decoded member")
                    .path_bytes
                    .clone(),
            }
        } else {
            polylogue_store::source_read::RawStreamRole::ProviderBytes
        };
        group.push(Capture::rollout_batch(
            change,
            observation,
            prepared,
            context,
            context.observed_file(
                crate::parse::input_key(id.clone(), origin, false),
                observed.clone(),
                role,
                polylogue_store::source_read::RawRange {
                    start: 0,
                    end: length,
                },
            ),
        ));
        let queued_at = std::time::Instant::now();
        // The writer of the index that serves now, taken where the bytes
        // are handed over: the comparison above can take minutes, and an
        // index selected meanwhile has another writer.
        let writer = serving.writer();
        polylogue_store::fault::check("capture.writer_taken", &path.to_string_lossy())?;
        let reply = writer.enqueue_group(group, polylogue_store::writer::Waits::Sender)?;
        Ok(Some((
            RolloutCaptureState {
                added,
                read: facts.size,
                collected,
            },
            RolloutReply {
                receiver: reply,
                queued_at,
            },
        )))
    }
}

#[derive(PartialEq, Eq)]
enum RolloutPrefix {
    Matches,
    Shorter(u64),
    Different,
}

/// Compare through the latest stored prefix, or the end of a shorter copy.
fn compare_rollout_prefix(
    mut stored: impl Read,
    source: &mut impl Read,
    path: &std::path::Path,
    work: &mut crate::CaptureTimes,
) -> std::io::Result<RolloutPrefix> {
    let _doing = polylogue_store::activity::doing_on(
        "comparing a source prefix",
        path.display().to_string(),
    );
    let started = std::time::Instant::now();
    let mut left = [0; 65536];
    let mut right = [0; 65536];
    let mut compared = 0;
    let result = (|| {
        loop {
            let n = stored.read(&mut left)?;
            if n == 0 {
                return Ok(RolloutPrefix::Matches);
            }
            let held = read_up_to(source, &mut right[..n])?;
            work.prefix_bytes += held as u64;
            if left[..held] != right[..held] {
                return Ok(RolloutPrefix::Different);
            }
            compared += held as u64;
            if held < n {
                return Ok(RolloutPrefix::Shorter(compared));
            }
        }
    })();
    work.prefix_seconds += started.elapsed().as_secs_f64();
    result
}

impl Capture {
    /// Decides what a found rollout needs: nothing when its facts are the
    /// archive's, else a [`RolloutCapture`] for a worker, which compares
    /// its bytes with the stored chain.
    pub(crate) fn rollout_step(
        &mut self,
        found: &collect::FoundFile,
        facts: FileFacts,
    ) -> Result<RolloutStep, EngineError> {
        let path = &found.path;
        let origin = read_as(found.origin);
        let compressed = is_compressed(found);
        let mut context = self.source_read_context(path, origin.name);
        context.facts = Some(facts);
        if self
            .locations
            .get(path)
            .is_some_and(|s| s.facts == Some(facts))
        {
            return Ok(RolloutStep::Unchanged);
        }
        // A rollout with an incomplete first record is tried again when it
        // grows. Keep complete files without a provider ID at their location.
        let source = std::fs::File::open(path)?;
        let read_id = provider_id(found).expect("a rollout states its ID").read;
        let recorded = read_id(&mut decoded(&source, compressed)?)?;
        let Some(input) = rollout_input(recorded, &self.config.machine, path, compressed) else {
            return Ok(RolloutStep::Unchanged);
        };
        Ok(RolloutStep::Capture(Box::new(RolloutCapture {
            path: path.clone(),
            input,
            found_origin: found.origin,
            facts,
            context,
            observation: self.observation(path, Some(facts)),
            references: crate::local_files::ReferenceCapture::of(origin, &self.config),
        })))
    }

    /// A rollout's capture ended: the location takes what the archive
    /// now holds of its input, and local files the captured range names
    /// are captured.
    pub(crate) fn stored_rollout(&mut self, captured: CapturedRollout, report: &mut Report) {
        let CapturedRollout {
            path,
            input: id,
            times,
            found_origin,
            facts,
            outcome,
            reply,
        } = captured;
        debug_assert!(reply.is_none(), "a capture is recorded once answered");
        self.ended(&id);
        report.file_capture.add(times);
        let failing = PathBuf::from(&path);
        let failed = |error: &EngineError| {
            polylogue_model::Failure::new(path.display(), error).doing("capture")
        };
        let stored = outcome.and_then(|stored| match stored {
            Some(stored) => {
                let latest = self
                    .reads
                    .reader()?
                    .latest_stored_chain(&id)?
                    .ok_or_else(|| {
                        EngineError::internal("captured rollout input has no current revision")
                    })?;
                Ok(Some((stored, latest)))
            }
            None => Ok(None),
        });
        let (stored, latest) = match stored {
            Ok(Some(stored)) => stored,
            // The file changed before or while it was read, or the archive
            // was busy: nothing was stored, and it is looked at again.
            Ok(None) => return self.look_again(path),
            Err(error)
                if error.source_changed()
                    || polylogue_model::HasCause::cause(&error).retryable() =>
            {
                return self.look_again(path);
            }
            Err(error) => {
                let failure = failed(&error);
                return self.failed(failing, failure, report);
            }
        };
        self.works(&failing);
        report.bytes_read += stored.read + stored.collected.read;
        report.bytes_stored += stored.added + stored.collected.stored;
        let origin = read_as(found_origin);
        self.locations.insert(
            path,
            Location {
                facts: Some(facts),
                stored: latest.stored,
                chain: Some(latest.chain),
                ..Location::new(id, origin)
            },
        );
    }

    fn rollout_batch(
        change: Change,
        observation: Observation,
        bytes: Option<PreparedBytes>,
        context: &crate::source_read::SourceReadContext,
        file_state: polylogue_store::source_read::SourceFileState,
    ) -> PreparedBatch {
        let input = file_state.stream().input.clone();
        let length = file_state.window().end;
        let body_only = matches!(change, Change::Unchanged | Change::Observed { .. });
        let source_read = bytes.as_ref().map(|bytes| {
            context.finish_observed(
                polylogue_store::source_read::RawRange {
                    start: length - bytes.len(),
                    end: length,
                },
                bytes.hash(),
                file_state,
            )
        });
        let mut batch = crate::capture::batch(input, change, length);
        batch.observation = Some(observation);
        let blob = bytes
            .as_ref()
            .map(|bytes| polylogue_store::NewBlob::whole(bytes.hash(), bytes.len()));
        if body_only {
            batch.blobs = blob.into_iter().collect();
        } else {
            batch.new_blob = blob;
        }
        batch.capture_read = source_read;
        PreparedBatch {
            batch,
            files: bytes.into_iter().collect(),
        }
    }
}
#[cfg(test)]
mod tests;
