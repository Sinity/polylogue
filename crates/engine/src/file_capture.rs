//! Capturing one version of a source file: what of it the archive already
//! holds, then the bytes it does not. Its only writes are archive facts.

use crate::read::{self, Prefix, Source};
use crate::{CaptureTimes, EngineError, compressed, pool};
use polylogue_sources::origin::ProviderId;
use polylogue_sources::{Arrival, OriginSpec, Parse, Support};
use polylogue_store::blobs::StoredChain;
use polylogue_store::read::RevisionPoint;
use polylogue_store::staging::{Op, PreparedBody, Store};
use polylogue_store::{FileFacts, InFlight, InputKey, Observation, ReadPool, StoreError};
use std::io::{BufRead, Read as _};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// A comparison of more bytes than this is long work, and a file of more is
/// cloned before it is read, where the file system can share its bytes: a
/// longer read is the likelier to meet a write.
pub(crate) const LONG_READ_BYTES: u64 = 4 << 20;

/// How a file names its input, which decides what bytes the archive
/// already holds of that input mean for it.
#[derive(Clone, Copy)]
pub(crate) enum Named {
    /// By its place: the input's newest revision is what the file held when
    /// it was last seen.
    Location {
        /// It was seen here before, and not seen gone since.
        seen: bool,
        /// Each version is a whole document, which never extends another.
        document: bool,
    },
    /// By the ID its provider wrote in it: copies of one input can lie at
    /// several places, and one can hold an older revision.
    Provider(ProviderId),
}

/// Why the end of a file's stored bytes is enough to take new bytes for an
/// append.
#[derive(Clone, Copy)]
pub(crate) struct EndOnly {
    /// The chain this location's bytes were last stored in.
    pub chain: i64,
    /// How many of them were compared the last time all were. `None` for a
    /// file only Polylogue appends to, which owes no whole comparison.
    pub compared: Option<u64>,
}

pub(crate) struct FileCapture {
    pub path: PathBuf,
    pub input: InputKey,
    pub origin: &'static OriginSpec,
    pub named: Named,
    /// The file grew since it was seen, and only the end of what is stored
    /// of it is to be compared. `None` once all of it is.
    pub end_only: Option<EndOnly>,
    /// Its bytes are decoded as they are read, and it is recorded as their
    /// container.
    pub compressed: bool,
    pub facts: FileFacts,
    /// The file is being written now: its commit is not held for others.
    pub at_once: bool,
    pub observation: Observation,
    /// How many of its bytes the archive was last known to hold.
    pub held: u64,
    pub chunk: u64,
    pub framing: Framing,
    /// For an origin whose records name local files: they are collected
    /// from each range before its commit.
    pub references: Option<crate::local_files::ReferenceCapture>,
}

/// How a file's new bytes are committed: range by range, whole from
/// memory, or whole as a stream.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Framing {
    Ranges,
    Document,
    Stream,
}

impl Framing {
    pub(crate) fn of(origin: &OriginSpec, path: &std::path::Path) -> Self {
        if origin.native_document(path).is_some() {
            return Self::Document;
        }
        match (origin.open)(path) {
            Some(Parse::Export(_)) => Self::Stream,
            // A received attachment needs one complete observation. A
            // range continuation extends the revision, but leaves the
            // original observation at its first committed prefix.
            None if origin.arrival == Arrival::Spool && origin.support == Support::Kept => {
                Self::Stream
            }
            Some(parser) if parser.is_document() => Self::Document,
            _ => Self::Ranges,
        }
    }
}

impl FileCapture {
    /// Bytes the archive may lack, as last known.
    fn missing(&self) -> u64 {
        self.facts.size - self.held.min(self.facts.size)
    }

    fn long_comparison(&self) -> bool {
        self.end_only.is_none() && self.held.min(self.facts.size) > LONG_READ_BYTES
    }

    /// Whether one of its parts is long: that part cannot be interrupted.
    pub(crate) fn one_long_part(&self) -> bool {
        self.long_comparison() || (self.framing != Framing::Ranges && self.holds_worker())
    }

    /// It may keep a worker occupied even when the memory budget would
    /// admit it as a small file.
    pub(crate) fn holds_worker(&self) -> bool {
        self.framing == Framing::Stream || self.missing() > self.chunk || self.long_comparison()
    }

    fn open(&self, archive: &polylogue_store::Archive, again: bool) -> std::io::Result<Source> {
        let staging = archive.staging_dir();
        let reads = match self.end_only {
            Some(_) => self.missing(),
            None => self.facts.size,
        };
        let clone = (again || reads > LONG_READ_BYTES).then_some(staging.as_path());
        Source::open(&self.path, self.facts, self.compressed, clone)
    }
}

/// What the archive holds of a file's bytes.
enum Held {
    /// Nothing that says anything of them.
    Nothing,
    /// The newest revision, exactly.
    Newest,
    /// The newest revision, and more follows it. The last record boundary
    /// in it is at `after_newline`, when the comparison read that far.
    Beginning { after_newline: Option<u64> },
    /// All of them, inside the newest revision's longer chain.
    Within(u64),
    /// An earlier revision, exactly.
    Earlier(RevisionPoint),
}

/// Where the file's next bytes go.
struct Next {
    /// They extend the newest revision; else they replace it.
    appended: bool,
    from: u64,
}

/// An append can be offered under the previous ID. Only the worker's
/// sample decides whether it belongs there. A header can also be incomplete.
pub(crate) enum FileOutcome<T> {
    Stored(T),
    Redirect(Option<String>),
}

pub(crate) struct CapturedFile {
    pub file: FileCapture,
    /// Bytes read from the file, and from the local files it names.
    pub read: u64,
    pub stored: u64,
    pub times: CaptureTimes,
    /// The input's newest revision, once the archive answered for any of
    /// the file's bytes.
    pub reached: Option<RevisionPoint>,
    /// When the writer confirmed an end-only append. A delayed capture
    /// loop must not start the idle interval again when it takes the reply.
    pub provisional_at: Option<Instant>,
    pub result: Result<FileOutcome<()>, EngineError>,
    /// The answer to the last write.
    reply: Option<CaptureWrite>,
}

struct CaptureWrite {
    queued: Instant,
    reply: std::sync::mpsc::Receiver<polylogue_store::archive::writer::StoredGroup>,
    /// The input's newest revision, when the write adds none.
    newest: Option<RevisionPoint>,
}

impl CaptureWrite {
    fn answer(
        self,
        stored: &mut u64,
        times: &mut CaptureTimes,
    ) -> Result<RevisionPoint, EngineError> {
        let committed = self
            .reply
            .recv()
            .map_err(|std::sync::mpsc::RecvError| StoreError::WriterGone)?
            .one()?
            .outcome;
        times.write_ack_seconds += self.queued.elapsed().as_secs_f64();
        *stored += committed.bytes_written;
        if let Some(newest) = self.newest {
            return Ok(newest);
        }
        Ok(RevisionPoint {
            number: committed.revision,
            chain: committed.chain,
            length: committed.length,
        })
    }
}

/// A file's capture as work done in parts: the first compares the file with
/// what is stored, and each commits at most one range.
pub(crate) struct FileWork {
    file: FileCapture,
    queued: Instant,
    began: Option<Instant>,
    /// The version of the file being read, and where its next bytes go,
    /// once compared.
    source: Option<Source>,
    next: Option<Next>,
    /// The input's newest revision, as compared or as last committed.
    head: Option<RevisionPoint>,
    /// Where the first range this work committed starts.
    start: Option<u64>,
    read: u64,
    stored: u64,
    collected: crate::local_files::ReferenceCounts,
    times: CaptureTimes,
    reached: Option<RevisionPoint>,
    /// How it ended: the last range's write, or what failed.
    result: Option<Result<FileOutcome<CaptureWrite>, EngineError>>,
    /// Who is given what it did; none for a test that runs it itself.
    captured: Option<Box<dyn FnOnce(CapturedFile) + Send>>,
}

impl FileWork {
    pub(crate) fn new(file: FileCapture) -> Self {
        Self {
            file,
            queued: Instant::now(),
            began: None,
            source: None,
            next: None,
            head: None,
            start: None,
            read: 0,
            stored: 0,
            collected: Default::default(),
            times: CaptureTimes::default(),
            reached: None,
            result: None,
            captured: None,
        }
    }

    /// The work with `captured` given what it did, after the writer's
    /// answer to its last range.
    pub(crate) fn giving(
        file: FileCapture,
        captured: impl FnOnce(CapturedFile) + Send + 'static,
    ) -> Self {
        Self {
            captured: Some(Box::new(captured)),
            ..Self::new(file)
        }
    }

    pub(crate) fn finish(self, cut: Option<pool::Cut>) -> CapturedFile {
        let result = match (self.result, cut) {
            (Some(result), _) => result,
            (None, Some(pool::Cut::Panicked(message))) => Err(EngineError::internal(format!(
                "storing the file panicked: {message}"
            ))),
            (None, _) => Err(EngineError::Stopped),
        };
        let (result, reply) = match result {
            Ok(FileOutcome::Stored(reply)) => (Ok(FileOutcome::Stored(())), Some(reply)),
            Ok(FileOutcome::Redirect(id)) => (Ok(FileOutcome::Redirect(id)), None),
            Err(error) => (Err(error), None),
        };
        let mut times = self.times;
        times.worker_seconds = self
            .began
            .map_or(0.0, |began| began.elapsed().as_secs_f64());
        CapturedFile {
            file: self.file,
            read: self.read + self.collected.read,
            stored: self.stored + self.collected.stored,
            times,
            reached: self.reached,
            provisional_at: None,
            result,
            reply,
        }
    }

    /// Reads and commits the file's next range, comparing the file first
    /// when it is not compared yet. The last write is returned for the
    /// reply thread to await; an earlier range is answered here, so the
    /// next is read from where the archive's copy then ends.
    fn step(
        &mut self,
        context: &pool::Context,
        hand: &pool::Hand<'_>,
        again: bool,
    ) -> Result<Option<FileOutcome<CaptureWrite>>, EngineError> {
        context.archive.stop().check()?;
        let mut source = match self.source.take() {
            Some(source) => source,
            None => {
                self.next = None;
                self.file.open(&context.archive, again)?
            }
        };
        let write = if self.next.is_some() {
            self.range(context, hand, &source)?
        } else {
            if let (Named::Provider(id), false) = (self.file.named, self.file.compressed) {
                // The version opened can be a later one than named the input.
                let recorded = (id.read)(&mut source.stream()?)?;
                let machine = &self.file.observation.machine;
                let named = compressed::rollout_input(recorded, machine, &self.file.path, false);
                if named.as_ref() != Some(&self.file.input.id) {
                    if self.file.end_only.is_some() {
                        source.check()?;
                        return Ok(Some(FileOutcome::Redirect(named)));
                    }
                    return Err(StoreError::SourceChanged("the file names another input").into());
                }
                // Do not hold a live sample open across archive reads. The
                // retry pins the file instead, including when a mismatch
                // takes us outside this bounded window.
                if !again && self.file.end_only.is_some() {
                    source.keep_append(self.file.held, self.file.references.is_some())?;
                }
            }
            let counted = pool::Work::bytes(self);
            match self.compare_and_place(context, &source)? {
                Some(last) => Some(last),
                // More is left to read than this part was counted for.
                None if pool::Work::bytes(self) > counted => None,
                None => self.range(context, hand, &source)?,
            }
        };
        self.source = Some(source);
        Ok(write.map(FileOutcome::Stored))
    }

    /// Finds what the archive holds of the file, and with it where its new
    /// bytes go. A file with none, and one stored as a stream, is
    /// committed here.
    fn compare_and_place(
        &mut self,
        context: &pool::Context,
        source: &Source,
    ) -> Result<Option<CaptureWrite>, EngineError> {
        let container = self.container(source)?;
        let mut chain;
        let archive = &context.archive;
        (self.head, chain) = if self.file.end_only.is_some() {
            archive.open_latest_tail(&self.file.input.id, read::OWNED_APPEND_TAIL_BYTES)?
        } else {
            archive.open_latest_comparison(&self.file.input.id)?
        }
        .unzip();
        let mut stream = source.stream()?;
        let held = match (self.head, &mut chain) {
            (Some(head), Some(chain)) => {
                let _doing: polylogue_store::activity::ActivityGuard =
                    polylogue_store::activity::doing_on(
                        "comparing a source prefix",
                        self.file.path.display().to_string(),
                    );
                let started = Instant::now();
                let held = self.compare(context, source, head, chain, &mut stream);
                self.times.prefix_seconds += started.elapsed().as_secs_f64();
                chain.release();
                source.check()?;
                held?
            }
            _ => {
                source.needs_whole_file()?;
                Held::Nothing
            }
        };
        if self.start.is_some()
            && (!matches!(held, Held::Beginning { .. }) || self.reached != self.head)
        {
            return Err(StoreError::SourceChanged(
                "the file no longer begins with the bytes stored of it",
            )
            .into());
        }
        let op = match held {
            Held::Newest => {
                let over = self.head.expect("compared");
                Op::Seen {
                    over,
                    point: over,
                    compared: true,
                }
            }
            Held::Earlier(point) => {
                let over = self.head.expect("compared");
                Op::Seen {
                    over,
                    point,
                    compared: true,
                }
            }
            Held::Within(length) => {
                let over = self.head.expect("compared");
                Op::Prefix { over, length }
            }
            Held::Beginning { after_newline } => {
                self.file.at_once = true;
                let next = Next {
                    appended: true,
                    from: self.head.expect("compared").length,
                };
                let compared = after_newline.zip(chain);
                return self.place(context, source, next, stream, compared, container);
            }
            Held::Nothing => {
                let next = Next {
                    appended: false,
                    from: 0,
                };
                return self.place(context, source, next, source.stream()?, None, container);
            }
        };
        // The archive holds every byte.
        let seen = Some(self.observation(container));
        self.enqueue(context, op, seen, InFlight::default(), self.head)
            .map(Some)
    }

    /// Takes where the file's new bytes go. A stream is stored here, whole;
    /// `stream` is at its first new byte.
    fn place(
        &mut self,
        context: &pool::Context,
        source: &Source,
        next: Next,
        stream: Box<dyn BufRead + '_>,
        compared: Option<(u64, StoredChain)>,
        container: Option<polylogue_store::InContainer>,
    ) -> Result<Option<CaptureWrite>, EngineError> {
        if self.file.framing != Framing::Stream {
            self.next = Some(next);
            return Ok(None);
        }
        use polylogue_store::timing::{TimedStage, time};
        let body = time(TimedStage::Store, || {
            if self.file.compressed {
                // Packed length says nothing about the decoded suffix.
                return context.archive.prepare_append(stream, None);
            }
            let length = source.length - next.from;
            let bytes = source.bytes(next.from);
            context.archive.prepare_append(bytes, Some(length))
        })?;
        source.check()?;
        let length = next.from + body.len();
        if !self.file.compressed && length != source.length {
            return Err(StoreError::SourceChanged("source ended while it was stored").into());
        }
        self.read += body.len();
        if let Some(references) = &self.file.references {
            // The comparison already saw the last record boundary. Only a
            // record split by the append needs any stored bytes again.
            let (start, chain) = compared.unwrap_or_default();
            let chain = chain.covering_from(start)?;
            let carry = chain.reader_from(Arc::clone(&context.blobs), start)?;
            references.collect_from(
                context,
                &self.file.input.id,
                Some(&chain),
                start,
                carry.chain(body.reader()),
                &mut self.collected,
            )?;
        }
        let op = self.op(next.appended, body);
        let seen = Some(self.observation(container));
        self.enqueue(context, op, seen, InFlight::default(), None)
            .map(Some)
    }

    /// The bytes after the newest revision, or in place of it.
    fn op(&self, appended: bool, body: PreparedBody) -> Op {
        match self.head {
            Some(to) if appended => Op::Append {
                to,
                body,
                end_only: self.file.end_only.and_then(|end| end.compared),
            },
            over => {
                let first = match self.file.named {
                    Named::Location { seen, .. } => !seen,
                    Named::Provider(_) => over.is_none(),
                };
                Op::Replace { over, first, body }
            }
        }
    }

    /// Reads and commits the next range of a file whose place is known.
    fn range(
        &mut self,
        context: &pool::Context,
        hand: &pool::Hand<'_>,
        source: &Source,
    ) -> Result<Option<CaptureWrite>, EngineError> {
        use polylogue_store::timing::{TimedStage, time};
        let next = self.next.as_ref().expect("a compared file");
        let (appended, from, total) = (next.appended, next.from, source.length);
        let end = match self.file.framing {
            Framing::Ranges => total.min(from.saturating_add(self.file.chunk)),
            Framing::Document | Framing::Stream => total,
        };
        let started = Instant::now();
        let bytes = source.range(from, end)?;
        self.times.range_read_seconds += started.elapsed().as_secs_f64();
        self.read += bytes.len() as u64;
        if let Some(references) = &self.file.references {
            references.collect(
                context,
                &self.file.input.id,
                self.head.filter(|_| from > 0).map(|head| head.chain),
                from,
                bytes.as_slice(),
                &mut self.collected,
            )?;
        }
        let whole = self.file.framing == Framing::Document && from == 0;
        let body = time(TimedStage::Store, || {
            if whole {
                context.archive.prepare_chunked(bytes.as_slice())
            } else {
                context
                    .archive
                    .prepare_append(bytes.as_slice(), Some(end - from))
            }
        })?;
        let seen = Some(self.observation(None));
        let release = if end == total {
            pool::hold(hand, end - from)
        } else {
            InFlight::default()
        };
        let op = self.op(appended, body);
        let write = self.enqueue(context, op, seen, release, None)?;
        if end == total {
            return Ok(Some(write));
        }
        let reached = write.answer(&mut self.stored, &mut self.times)?;
        self.start.get_or_insert(from);
        self.reached = Some(reached);
        self.head = Some(reached);
        self.next = Some(Next {
            appended: true,
            from: reached.length,
        });
        Ok(None)
    }

    /// Compares the file with the input's newest chain, leaving `stream`
    /// at the first byte past it.
    fn compare(
        &mut self,
        context: &pool::Context,
        source: &Source,
        head: RevisionPoint,
        chain: &mut StoredChain,
        stream: &mut Box<dyn BufRead + '_>,
    ) -> Result<Held, EngineError> {
        let blobs = &context.blobs;
        let known = self
            .reached
            .map_or(self.file.held, |reached| reached.length);
        if let Some(end) = self.file.end_only
            // Another copy of the input can have stored more of it since.
            && (head.chain, head.length) == (end.chain, known)
            && (1..source.length).contains(&head.length)
            && let Some(held) = self.compare_tail(context, source, chain)?
        {
            return Ok(held);
        }
        self.file.end_only = None;
        source.needs_whole_file()?;
        *chain = chain.covering_from(0)?;
        let (compared, document) = match self.file.named {
            Named::Location { document, .. } => {
                let present = read::check_present(blobs);
                let compared =
                    read::compare_stream(stream, chain, blobs, &mut self.times, present)?;
                (compared, document)
            }
            Named::Provider(_) => {
                let encoded = blobs.check_encoded();
                let before = self.times.prefix_bytes;
                let compared = read::compare_stream(stream, chain, blobs, &mut self.times, encoded);
                self.times.provider_prefix_bytes += self.times.prefix_bytes - before;
                (compared?, false)
            }
        };
        let provider = matches!(self.file.named, Named::Provider(_));
        Ok(match compared {
            Prefix::Matches { .. } if stream.fill_buf()?.is_empty() => Held::Newest,
            _ if document => Held::Nothing,
            Prefix::Matches { after_newline } => Held::Beginning {
                after_newline: Some(after_newline),
            },
            Prefix::Unavailable(error) if provider => return Err(error.into()),
            Prefix::Unavailable(_) => Held::Nothing,
            Prefix::Shorter(_) | Prefix::Different if provider => {
                // An exact earlier revision says more than a prefix that
                // ends between revisions.
                let reads = ReadPool::with_budget(&context.archive, 1, context.read_memory)?;
                let earlier = compressed::matching_revision(
                    &reads.reader()?,
                    blobs,
                    &self.file.input.id,
                    source.stream()?,
                )?;
                match (earlier, compared) {
                    (Some(point), _) => Held::Earlier(point),
                    (None, Prefix::Shorter(length)) => Held::Within(length),
                    (None, _) => Held::Nothing,
                }
            }
            Prefix::Shorter(length) => Held::Within(length),
            Prefix::Different => Held::Nothing,
        })
    }

    /// Whether the file has the last stored bytes at their place, and the
    /// archive can read them.
    fn compare_tail(
        &mut self,
        context: &pool::Context,
        source: &Source,
        chain: &StoredChain,
    ) -> Result<Option<Held>, EngineError> {
        let length = chain.length.min(read::OWNED_APPEND_TAIL_BYTES);
        let from = chain.length - length;
        let mut stored = Vec::new();
        let read = chain
            .reader_from(Arc::clone(&context.blobs), from)
            .map_err(std::io::Error::other)
            .and_then(|mut tail| tail.read_to_end(&mut stored));
        if read.is_err() || stored.len() as u64 != length {
            return Ok(None);
        }
        let mut now = Vec::new();
        source.bytes(from).take(length).read_to_end(&mut now)?;
        self.times.prefix_bytes += length;
        self.times.prefix_stored_bytes += length;
        if matches!(self.file.named, Named::Provider(_)) {
            self.times.provider_prefix_bytes += length;
        }
        if now != stored {
            return Ok(None);
        }
        // A complete last record normally ends inside the bytes already
        // compared. Only a longer partial record needs an earlier read.
        let after_newline =
            if self.file.framing == Framing::Stream && self.file.references.is_some() {
                Some(if let Some(last) = now.iter().rposition(|&b| b == b'\n') {
                    from + last as u64 + 1
                } else {
                    let (after, read) = source.after_last_newline(from)?;
                    self.times.prefix_bytes += read;
                    after
                })
            } else {
                None
            };
        Ok(Some(Held::Beginning { after_newline }))
    }

    /// The compressed file as the container of its decoded bytes, by its
    /// hash and length; its own bytes are not stored.
    fn container(
        &mut self,
        source: &Source,
    ) -> Result<Option<polylogue_store::InContainer>, EngineError> {
        if !self.file.compressed {
            return Ok(None);
        }
        let (container, length) = polylogue_model::BlobHash::of_reader(source.bytes(0))?;
        Ok(Some(polylogue_store::InContainer {
            container,
            format: "zstd".into(),
            container_length: length,
            member_count: 1,
            position: 0,
            kind: "file".into(),
            path_bytes: self.member_path(),
            stored_length: Some(length),
            checksum: None,
            modified_at: i64::try_from(self.file.facts.mtime_ns / 1_000_000).ok(),
            within: None,
            directories: Vec::new(),
        }))
    }

    fn member_path(&self) -> Vec<u8> {
        let decoded = self.file.path.with_extension("");
        let name = decoded.file_name().unwrap_or_default();
        name.as_encoded_bytes().to_vec()
    }

    fn observation(&self, container: Option<polylogue_store::InContainer>) -> Observation {
        Observation {
            container,
            ..self.file.observation.clone()
        }
    }

    /// Hands a commit to the archive's writer, which refuses it when the
    /// input's newest revision is no longer the one compared.
    fn enqueue(
        &self,
        context: &pool::Context,
        op: Op,
        seen: Option<Observation>,
        release: InFlight,
        newest: Option<RevisionPoint>,
    ) -> Result<CaptureWrite, EngineError> {
        let step = Store {
            input: self.file.input.clone(),
            op,
            seen,
            release,
        };
        let queued = Instant::now();
        let path = self.file.path.to_string_lossy();
        polylogue_store::fault::check("capture.writer_taken", &path)?;
        let reply = context
            .originals
            .enqueue_originals(vec![vec![step]], self.file.at_once)?;
        Ok(CaptureWrite {
            queued,
            reply,
            newest,
        })
    }
}

impl pool::Work<pool::Context> for FileWork {
    /// One range at a time. A stream goes to its staged file as it is read.
    fn bytes(&self) -> u64 {
        let missing = match &self.next {
            Some(next) => self.file.facts.size - next.from,
            None => self.file.missing(),
        };
        match self.file.framing {
            Framing::Stream => 0,
            Framing::Document => missing,
            Framing::Ranges => self.file.chunk.min(missing),
        }
    }

    fn part(&mut self, context: &pool::Context, hand: &pool::Hand<'_>) -> bool {
        if self.began.is_none() {
            self.began = Some(Instant::now());
            self.times.worker_queue_seconds = self.queued.elapsed().as_secs_f64();
        }
        let mut step = self.step(context, hand, false);
        if let Err(error) = &step
            && error.source_changed()
        {
            // It may only have grown: its version now is compared afresh,
            // from what the archive holds now.
            step = self.step(context, hand, true);
        }
        match step {
            // The range committed: what is stored stands, and the next is
            // another part.
            Ok(None) => true,
            Ok(Some(last)) => {
                self.result = Some(Ok(last));
                false
            }
            Err(error) => {
                self.result = Some(Err(error));
                false
            }
        }
    }

    fn end(mut self: Box<Self>, cut: Option<pool::Cut>) -> pool::Reply {
        let captured = self.captured.take();
        let mut stored = self.finish(cut);
        Box::new(move || {
            stored.answered();
            if let Some(captured) = captured {
                captured(stored);
            }
        })
    }
}

impl CapturedFile {
    // The pool's reply thread takes the last write's answer, so the worker
    // can prepare another file.
    pub(crate) fn answered(&mut self) {
        if let Some(reply) = self.reply.take() {
            self.result = reply
                .answer(&mut self.stored, &mut self.times)
                .map(|reached| {
                    if let Some(end) = self.file.end_only
                        && end.compared.is_some()
                        && end.chain == reached.chain
                        && reached.length > self.file.held
                    {
                        self.provisional_at = Some(Instant::now());
                    }
                    self.reached = Some(reached);
                    FileOutcome::Stored(())
                });
        }
    }
}

#[cfg(test)]
impl FileCapture {
    /// Compares the file and commits it, range by range, on the caller's
    /// thread, up to the writer's answer.
    pub(crate) fn run(self, context: &pool::Context, pool: &Arc<pool::Shared>) -> CapturedFile {
        use pool::Work as _;
        let mut work = FileWork::new(self);
        let hand = pool::Hand::new(pool, 0);
        while work.part(context, &hand) {}
        let mut captured = work.finish(None);
        captured.answered();
        captured
    }
}
