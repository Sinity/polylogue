//! Parsing a pending chain: the one way stored bytes become index rows. A
//! worker is given a chain pinned at its stored length and what the
//! index's state says of it ([`Pending`]); a file that grew, catch-up, a
//! re-parse under a new parser version and the rebuild of an index all run
//! this one function. It reads the chain part by part (a document whole, an
//! export by its scan), settles the names that belong to the chain, and
//! writes either parts that extend the parse where the index's state ends,
//! or the whole chain staged for one transaction when it is re-parsed.
//!
//! The index writer commits a part only where its state of the chain ends.
//! A part read from an earlier state is refused and changes nothing; that
//! is not a failure, and the chain, still pending by its state, is judged
//! again ([`End::Refused`]).

use crate::chain_names::{self, Names};
use crate::import::exports;
use crate::pool::{Context, Cut, Hand, Kind, Rank, Reply, Task, Work};
use crate::{EngineError, has_parse, read};
use polylogue_model::{ChainFailure, HasCause as _, Json};
use polylogue_sources::chain_names::SettleError;
use polylogue_sources::{OriginSpec, Parse};
use polylogue_store::archive::writer::HookInterpretation;
use polylogue_store::blobs::StoredChain;
use polylogue_store::read::PendingChain;
use polylogue_store::staging::PreparedBytes;
use polylogue_store::timing::{TimedStage, add, time};
use polylogue_store::writer::{
    ParseCheckpoint, PublicationOutcome, Replacement, Waits, WriterSender,
};
use polylogue_store::{Batch, Change, InFlight, InputKey, ParsePart};
use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::Receiver;

/// A chain an index is behind, from one read of the archive's facts about
/// it and the index's state of it.
pub(crate) struct Pending {
    pub input: InputKey,
    pub origin: &'static OriginSpec,
    version: String,
    hook: HookInterpretation,
    /// The recorded path selects the parser for the stored bytes.
    pub path: Option<PathBuf>,
    pub chain: i64,
    /// The stored length this parse reads to.
    pub stored: u64,
    /// Where the index's parse of the chain ends, or 0 to read it whole.
    pub from: u64,
    /// The chain has a parse, which reading it from its first byte
    /// replaces in one transaction.
    pub reparse: bool,
    /// The input came by import: it never grows.
    pub finished: bool,
    /// The walk found it. A chain the archive committed while catch-up
    /// ran is not: somebody may wait to read it, and its parts commit at
    /// once.
    pub walked: bool,
    /// The input's latest activity, in Unix ms, as the workers rank it:
    /// never later than when Polylogue last read bytes of the input.
    pub active_at: Option<i64>,
    /// Its parser scans an export.
    export: bool,
    /// Where the index's state of the chain stands, whatever is read.
    state_at: u64,
    checkpoint: Option<ParseCheckpoint>,
    /// What the parser carried at `from`, when the parse goes on there.
    resume: Option<Json>,
    /// The bytes its first part holds in memory.
    first_bytes: u64,
    /// A document larger than a part: read whole, in one part that cannot
    /// be interrupted.
    long: bool,
}

impl Pending {
    /// The work for a pending chain, read `chunk` bytes at a part; `None`
    /// for an origin without a parse.
    pub(crate) fn of(pending: PendingChain, walked: bool, chunk: u64) -> Option<Self> {
        let origin =
            polylogue_sources::origin::by_name(&pending.format).filter(|o| has_parse(o))?;
        let parser = pending.path.as_ref().and_then(|path| (origin.open)(path));
        let from = if parser.as_ref().is_some_and(Parse::reads_in_order) {
            pending.parse_from
        } else {
            0
        };
        let export = matches!(parser, Some(Parse::Export(_)));
        let whole = parser.as_ref().is_some_and(Parse::is_document);
        let version = pending.hook.version(&origin.parse_version()).into_owned();
        let reparse = from == 0 && has_rows(&pending.state, &version);
        let left = pending.stored - from;
        Some(Self {
            input: input_key(pending.input, origin, pending.imported),
            origin,
            version,
            hook: pending.hook,
            reparse,
            // A document is read whole. A parse that keeps what its parts
            // made (an export its scan, a re-parse what it has staged)
            // counts whole from its first part until a writer has committed
            // what it made. Anything else holds one part.
            first_bytes: if whole || export || reparse {
                left
            } else {
                left.min(chunk)
            },
            export,
            state_at: pending.state.parsed_to(),
            checkpoint: None,
            resume: None,
            path: pending.path,
            chain: pending.chain,
            stored: pending.stored,
            from,
            finished: pending.imported,
            walked,
            active_at: pending.observed_at,
            long: whole && left > chunk,
        })
    }

    /// Whether its parse keeps what its parts made until its end: an
    /// export its scan, a re-parse the parts it stages for its one
    /// transaction. Such a parse is not set aside once begun.
    pub(crate) fn keeps(&self) -> bool {
        self.export || self.reparse
    }

    /// Where the chain's parse stands among the workers' tasks.
    pub(crate) fn rank(&self) -> Rank {
        Rank::Parse {
            walked: self.walked,
            activity: std::cmp::Reverse(self.active_at),
        }
    }

    pub(crate) fn plan(&mut self, reader: &polylogue_store::Reader<'_>) -> Result<(), EngineError> {
        self.checkpoint =
            Some(reader.parse_checkpoint(&self.input, self.chain, self.stored, &self.version)?);
        Ok(())
    }

    fn checkpoint(&self) -> &ParseCheckpoint {
        self.checkpoint.as_ref().expect("planned before dispatch")
    }

    pub(crate) fn receipt(&self) -> Option<&polylogue_store::writer::Receipt> {
        self.checkpoint.as_ref().and_then(ParseCheckpoint::receipt)
    }

    /// Takes what the parser carried from the chain's committed state, for
    /// a parse that goes on from it. False when that state is not the one
    /// this chain was read as pending from.
    pub(crate) fn go_on_from(
        &mut self,
        reads: &polylogue_store::ReadPool,
    ) -> Result<bool, EngineError> {
        let reader = reads.reader()?;
        if self.checkpoint.is_none() {
            self.plan(&reader)?;
        } else if !self.checkpoint().current(&reader)? {
            return Ok(false);
        }
        // The opening walk selects historical hook evidence at its
        // cutoff. A newer selection may already be in the reader.
        if self.walked
            && self.chain == 1
            && reader.hook_parse_version(
                &self.input.id,
                self.chain,
                &self.origin.parse_version(),
            )? != self.version
        {
            return Ok(false);
        }
        if self.from == 0 {
            return Ok(true);
        }
        let state = reader.chain_state(&self.input.id, self.chain)?;
        let resume = state.resume().filter(|_| {
            state.parsed_to() == self.from && state.version() == Some(self.version.as_str())
        });
        self.resume = resume.map(|resume| resume.0.clone().unwrap_or(Json::Null));
        Ok(self.resume.is_some())
    }

    /// What a failure of this chain is reported against.
    pub(crate) fn subject(&self) -> Cow<'_, str> {
        match &self.path {
            Some(path) => path.to_string_lossy(),
            None => (&self.input.id).into(),
        }
    }

    fn path(&self) -> &std::path::Path {
        self.path.as_deref().unwrap_or(std::path::Path::new(""))
    }

    /// Why this build cannot read the stored bytes at all, when it cannot.
    fn refusal(&self) -> Option<String> {
        let Some(path) = &self.path else {
            return Some("the stored input has no recorded path".into());
        };
        crate::compressed::rollout_refusal(&self.input)
            .map(str::to_owned)
            .or_else(|| unread_path(self.origin, path))
    }

    fn parser(&self) -> Option<Parse> {
        let path = self.path();
        match &self.hook {
            HookInterpretation::Original => {
                return polylogue_sources::hook_spool::open_archived(
                    path,
                    true,
                    Default::default(),
                );
            }
            HookInterpretation::Carrier { excluded, .. } => {
                return polylogue_sources::hook_spool::open_archived(
                    path,
                    false,
                    Arc::clone(excluded),
                );
            }
            HookInterpretation::Ordinary => {}
        }
        (self.origin.open)(path).or_else(|| {
            self.origin
                .is_row_dump(path)
                .then(polylogue_sources::row_dump::open)
        })
    }

    /// How the chain's parse shares the workers.
    pub(crate) fn kind(&self) -> Kind {
        Kind::of_parse(self.export, self.walked, self.long)
    }

    /// The task that parses this chain into `writer`'s index and gives
    /// what it did to `parsed`.
    pub(crate) fn task(
        self,
        writer: WriterSender,
        parsed: crossbeam_channel::Sender<Outcome>,
    ) -> Task {
        let lost = {
            let (parsed, input, chain) = (parsed.clone(), self.input.id.clone(), self.chain);
            let subject = self.subject().into_owned();
            move |panic| {
                let _ = parsed.send(Outcome::Lost {
                    input,
                    chain,
                    subject,
                    panic,
                });
            }
        };
        Task {
            kind: self.kind(),
            rank: self.rank(),
            // A document is one part, and an export begins with its scan.
            // An export keeps its scan, and a re-parse the parts it has
            // staged, to the end: neither is set aside once begun.
            long: self.long || self.keeps(),
            keeps: self.keeps(),
            doing: ("parsing a chain", self.subject().into_owned()),
            work: Box::new(ParseTask {
                parse: ChainParse::new(self, writer, None),
                parsed,
            }),
            lost: Box::new(lost),
        }
    }
}

/// What catch-up is given for a chain it handed to the workers.
pub(crate) enum Outcome {
    Parsed(Box<Parsed>),
    /// Ending the parse panicked: nothing is known of what it did, and
    /// the chain is judged again.
    Lost {
        input: String,
        chain: i64,
        subject: String,
        panic: String,
    },
}

/// How a parse ended.
#[derive(Debug)]
pub(crate) enum End {
    /// Read to the chain's stored length, or to a last record still being
    /// written.
    Done,
    /// The stop request ended it between parts: what it handed over
    /// stands, and the chain is still pending.
    Stopped,
    /// The index's state of the chain is not the one this parse was read
    /// from: the writer refused the part, nothing was changed, and the
    /// chain is judged again.
    Refused,
    /// Names were evicted. Resume from the durable checkpoint after this
    /// admission publishes, without keeping the worker or source reader.
    Yielded,
    /// These bytes cannot be read under this parser version; `recorded`
    /// when that is now the chain's state.
    Content {
        failure: ChainFailure,
        recorded: bool,
    },
    /// Reading, parsing or writing failed for another cause: still pending.
    Failed(EngineError),
}

/// What parsing one pending chain did.
pub(crate) struct Parsed {
    pub chain: Pending,
    pub end: End,
    /// Stored bytes read.
    pub bytes_read: u64,
    /// Messages a re-parse wrote.
    pub messages: u64,
    /// The writer's answer to the last hand-over, taken off the worker.
    answer: Option<Answer>,
    /// Where the last hand-over's parts began, and the writer they went
    /// to: a refusal of them for their content is recorded there.
    last_from: Option<u64>,
    writer: WriterSender,
}

type Parts = Receiver<polylogue_store::Result<ParseCheckpoint>>;

enum Answer {
    Parts(Parts),
    Reparsed(Receiver<polylogue_store::Result<u64>>),
}

impl Parsed {
    /// The scheduler never waits on a terminal reply. The synchronous
    /// parser used by tests can take that same reply on its own thread.
    pub(crate) fn advance(&mut self, wait: bool) -> bool {
        use std::sync::mpsc::TryRecvError;
        fn receive<T>(
            rx: &Receiver<polylogue_store::Result<T>>,
            wait: bool,
        ) -> Option<polylogue_store::Result<T>> {
            if wait {
                return Some(
                    rx.recv()
                        .unwrap_or(Err(polylogue_store::StoreError::WriterGone)),
                );
            }
            match rx.try_recv() {
                Ok(reply) => Some(reply),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => {
                    Some(Err(polylogue_store::StoreError::WriterGone))
                }
            }
        }
        loop {
            if let Some(answer) = self.answer.as_ref() {
                let result = match answer {
                    Answer::Parts(rx) => receive(rx, wait).map(|result| {
                        result.map(|checkpoint| self.chain.checkpoint = Some(checkpoint))
                    }),
                    Answer::Reparsed(rx) => receive(rx, wait)
                        .map(|result| result.map(|messages| self.messages += messages)),
                };
                let Some(result) = result else { return false };
                self.answer = None;
                if let Err(error) = result {
                    if let End::Content {
                        recorded: true,
                        failure,
                    } = &self.end
                        && matches!(error.cause(), polylogue_model::Cause::Content)
                    {
                        // A refusal of the diagnosis itself leaves the
                        // chain due. Never try to record it recursively.
                        self.last_from = None;
                        self.end = End::Content {
                            failure: failure.clone(),
                            recorded: false,
                        };
                        return true;
                    }
                    self.end = refused(error);
                }
            }
            let End::Content {
                failure,
                recorded: false,
            } = &self.end
            else {
                return true;
            };
            let Some(at) = self.last_from.take() else {
                return true;
            };
            if self.chain.stored == 0 {
                return true;
            }
            // A refused group changed nothing. Any diagnosis needs the
            // same checkpoint, including its speculative predecessor.
            let queued = if self.chain.reparse {
                replace_with_failure(&self.writer, &self.chain, failure.clone())
                    .map(Answer::Reparsed)
            } else {
                let waits = if self.chain.walked {
                    Waits::Nobody
                } else {
                    Waits::Reader
                };
                record_failure(&self.writer, &self.chain, at, failure.clone(), waits)
                    .map(Answer::Parts)
            };
            match queued {
                Ok(answer) => {
                    self.answer = Some(answer);
                    self.end = End::Content {
                        failure: failure.clone(),
                        recorded: true,
                    };
                }
                Err(error) => {
                    self.end = refused(error);
                    return true;
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn answered(&mut self) {
        assert!(self.advance(true));
    }
}

/// The writer's refusal of what was handed to it.
struct Refusal(polylogue_store::StoreError);

/// Waits for parts handed over and reports the writer's refusal of them.
fn admitted(answer: Parts, chain: &mut Pending) -> Result<(), Refusal> {
    let checkpoint = answer
        .recv()
        .map_err(|_| Refusal(polylogue_store::StoreError::WriterGone))?
        .map_err(Refusal)?;
    chain.checkpoint = Some(checkpoint);
    Ok(())
}

fn refused(error: polylogue_store::StoreError) -> End {
    use polylogue_model::{Cause, Code};
    if error.code() == Code::Stale || matches!(error, polylogue_store::StoreError::SourceChanged(_))
    {
        End::Refused
    } else if error.cause() == Cause::Stopping {
        End::Stopped
    } else if error.cause() == Cause::Content {
        End::Content {
            failure: ChainFailure::malformed(format!("the writer refused its rows: {error}")),
            recorded: false,
        }
    } else {
        End::Failed(error.into())
    }
}

impl From<Refusal> for Ended {
    fn from(Refusal(error): Refusal) -> Self {
        Self(refused(error))
    }
}

/// An early end of the parse, by `?`.
struct Ended(End);

impl<E: Into<EngineError>> From<E> for Ended {
    fn from(error: E) -> Self {
        Self(match error.into() {
            EngineError::Chain(failure) => End::Content {
                failure,
                recorded: false,
            },
            error if error.cause() == polylogue_model::Cause::Stopping => End::Stopped,
            error => End::Failed(error),
        })
    }
}

/// How a chain's parts are written.
enum Write {
    /// Parts that extend the parse where the index's state ends, each
    /// hand-over answered before the next is made: a refusal is known
    /// before a later part, which would go on from it, is handed over.
    Extend {
        writer: WriterSender,
        last: Option<Parts>,
    },
    /// The whole chain staged for one transaction that replaces its parse.
    Reparse {
        staged: Box<Replacement>,
        committed: Receiver<polylogue_store::Result<u64>>,
    },
}

/// Rows parsed and not yet handed over.
#[derive(Default)]
struct Rows {
    files: Vec<PreparedBytes>,
    parts: Vec<ParsePart>,
}

impl Rows {
    fn prepare_attachments(
        &mut self,
        context: &Context,
        output: &mut polylogue_model::Output,
    ) -> Result<(), Ended> {
        for blob in std::mem::take(&mut output.blobs) {
            let file = time(TimedStage::Store, || {
                context.archive.prepare_bytes(blob.bytes.as_slice())
            })?;
            if file.hash() != blob.hash || file.len() != blob.size {
                return Err(EngineError::Chain(ChainFailure::bytes_differ()).into());
            }
            self.files.push(file);
        }
        Ok(())
    }
}

impl Write {
    fn hand(&mut self, chain: &mut Pending, mut rows: Rows, charge: InFlight) -> Result<(), Ended> {
        match self {
            Self::Extend { writer, last } => {
                if let Some(answer) = last.take() {
                    admitted(answer, chain)?;
                }
                for part in &mut rows.parts {
                    time(TimedStage::Store, || part.prepare());
                }
                let mut batch = batch(chain);
                batch.parse = rows.parts;
                batch.release = charge;
                let waits = if chain.export {
                    Waits::Sender
                } else if chain.walked {
                    Waits::Nobody
                } else {
                    Waits::Reader
                };
                *last = Some(writer.enqueue_parse(
                    batch,
                    rows.files,
                    waits,
                    chain.checkpoint().clone(),
                )?);
            }
            Self::Reparse { staged, .. } => {
                // These are independent attachments. Only the replacement
                // itself needs a chain check and an index transaction.
                staged.decoded(rows.files);
                for part in rows.parts {
                    time(TimedStage::Store, || staged.part(part))?;
                }
                // The staged parts are on disk.
                drop(charge);
            }
        }
        Ok(())
    }
}

/// Where a parse stands.
#[derive(Default)]
struct Reached {
    bytes_read: u64,
    /// Where the next part begins: the index's state ends here once what
    /// was handed over is written.
    at: u64,
    /// Where the last hand-over's parts began.
    last_from: u64,
}

/// The parse of one pending chain, done part by part: between two parts
/// it holds what the next goes on from (the parser's state, the chain's
/// names, a re-parse's staged parts, an export's scanned items) and no
/// worker. A test may supply the export parser in place of the origin's.
pub(crate) struct ChainParse<'p> {
    chain: Pending,
    writer: WriterSender,
    reached: Reached,
    write: Option<Write>,
    /// How it ended, when a part ended it before its stored length.
    ended: Option<End>,
    /// What its parts go on from, once the first has begun.
    reading: Option<Reading>,
    export_parser: Option<&'p mut dyn polylogue_sources::export::ExportParser>,
}

enum Reading {
    Records(Box<Records>),
    Export(Box<Export>),
}

/// A chain read record by record, in ranges.
struct Records {
    stored: StoredChain,
    state: Option<Json>,
    /// The rows settled so far, which later records name. A parse set
    /// aside may let go of them; its next part opens them again over the
    /// chain's committed rows.
    names: Option<Names>,
    /// The open reader, kept from part to part while the parse runs on:
    /// read forward, a chain decodes each blob once.
    source: Option<read::ImportedBlobReader>,
    /// The most one part reads; a document is one part.
    chunk: u64,
    /// The range the next part reads: longer than `chunk` after a record
    /// that did not fit.
    span: u64,
    read_to: u64,
}

/// An export, scanned whole by its first part and then delivered item by
/// item.
struct Export {
    stored: StoredChain,
    /// The origin's parser, which keeps what the scan told it.
    parser: Option<Box<dyn polylogue_sources::export::ExportParser>>,
    scan: Option<exports::ExportScan>,
    rows: Rows,
    covered: u64,
    stage: polylogue_store::activity::StageHandle,
    items: polylogue_store::activity::StageHandle,
}

impl<'p> ChainParse<'p> {
    pub(crate) fn new(
        chain: Pending,
        writer: WriterSender,
        export_parser: Option<&'p mut dyn polylogue_sources::export::ExportParser>,
    ) -> Self {
        Self {
            reached: Reached {
                at: chain.from,
                ..Reached::default()
            },
            chain,
            writer,
            write: None,
            ended: None,
            reading: None,
            export_parser,
        }
    }

    /// The bytes its next part holds while it runs.
    pub(crate) fn bytes(&self) -> u64 {
        match &self.reading {
            None => self.chain.first_bytes,
            Some(Reading::Records(_)) if self.chain.reparse => self.chain.first_bytes,
            Some(Reading::Records(records)) => {
                (self.chain.stored.saturating_sub(self.reached.at)).min(records.span)
            }
            Some(Reading::Export(_)) => self.chain.first_bytes,
        }
    }

    /// Reads and hands over its next part. True when another part
    /// follows; false when the chain is read to its stored length or to a
    /// last record still being written, or the parse ended early.
    pub(crate) fn part(&mut self, context: &Context, hand: &Hand<'_>) -> bool {
        match polylogue_model::caught(|| self.next_part(context, hand)) {
            Ok(Ok(more)) => more,
            Ok(Err(Ended(end))) => {
                self.ended = Some(end);
                false
            }
            Err(panic) => {
                self.ended = Some(End::Content {
                    failure: ChainFailure::from(panic),
                    recorded: false,
                });
                false
            }
        }
    }

    /// The bytes it keeps between two parts if it is set aside now: the
    /// rows a parse that extends what the index holds has settled. A
    /// re-parse and an export's parse are never set aside.
    pub(crate) fn kept_aside(&self) -> u64 {
        match &self.reading {
            Some(Reading::Records(records)) if matches!(self.write, Some(Write::Extend { .. })) => {
                records.names.as_ref().map_or(0, Names::held_bytes)
            }
            _ => 0,
        }
    }

    /// Closes the reader it keeps between parts: a parse that waits holds
    /// no decoded blob. Unless `keep`, it lets go of the rows it settled
    /// too, and its next part reads them from the chain's committed rows.
    pub(crate) fn set_aside(&mut self, keep: bool) {
        if let Some(Reading::Records(records)) = &mut self.reading {
            records.source = None;
            records.read_to = self.reached.at;
            if !keep && matches!(self.write, Some(Write::Extend { .. })) {
                records.names = None;
            }
        }
    }

    fn next_part(&mut self, context: &Context, hand: &Hand<'_>) -> Result<bool, Ended> {
        context.archive.stop().check()?;
        if self.reading.is_none() {
            self.begin(context)?;
        }
        let Self {
            chain,
            reached,
            write,
            reading,
            export_parser,
            ..
        } = self;
        let write = write.as_mut().expect("set when the parse began");
        match reading.as_mut().expect("set when the parse began") {
            Reading::Records(records) => records.part(chain, context, hand, reached, write),
            Reading::Export(export) => {
                let mut own = export.parser.take();
                let parser = match export_parser {
                    Some(parser) => &mut **parser,
                    None => &mut **own.as_mut().expect("the origin's export parser"),
                };
                let more = export.part(chain, context, parser, reached, write);
                export.parser = own;
                more
            }
        }
    }

    /// What every part goes on from: how the parts are written, the names
    /// and parser state at the offset the parse starts from, and the
    /// stored chain.
    fn begin(&mut self, context: &Context) -> Result<(), Ended> {
        let chain = &self.chain;
        let writer = &self.writer;
        self.write = Some(Write::Extend {
            writer: writer.clone(),
            last: None,
        });
        if let Some(reason) = chain.refusal() {
            // Stored bytes this build's parser does not read (an earlier
            // build captured them): refused with the reason. A chain that
            // has a parse of another parser version, or rows, has it
            // replaced by the refusal, which is then of this version; the
            // writer takes no record that goes on from another version's
            // state. Otherwise the refusal stands where the state does.
            if chain.reparse {
                let (staged, committed) =
                    Replacement::of(writer, chain.input.clone(), chain.chain, chain.stored)?;
                self.write = Some(Write::Reparse {
                    staged: Box::new(staged.continuing(chain.checkpoint().clone())),
                    committed,
                });
                self.reached.at = 0;
            } else {
                self.reached.at = chain.state_at;
            }
            return Err(Ended(End::Content {
                failure: ChainFailure::refused(reason),
                recorded: false,
            }));
        }
        let state = chain.resume.clone();
        let mut names = None;
        if self.reached.at > 0 {
            // The parser goes on from what the chain's parse committed,
            // and its names from the rows that parse holds.
            names = chain_names::open(
                writer,
                &chain.input.id,
                chain.chain,
                &chain.version,
                self.reached.at,
            )?;
            if state.is_none() || names.is_none() {
                return Err(Ended(End::Refused));
            }
        }
        if chain.reparse {
            let (staged, committed) =
                Replacement::of(writer, chain.input.clone(), chain.chain, chain.stored)?;
            self.write = Some(Write::Reparse {
                staged: Box::new(staged.continuing(chain.checkpoint().clone())),
                committed,
            });
            polylogue_store::fault::check("reparse.prepare", &chain.input.id)?;
        }
        if let Some(Parse::Export(parser)) = (chain.origin.open)(chain.path()) {
            let stored =
                context
                    .archive
                    .stored_chain(&chain.input.id, chain.chain, chain.stored)?;
            let stage = polylogue_store::activity::StageHandle::start(
                polylogue_model::missing::stages::IMPORT,
            )
            .unit(polylogue_store::activity::Unit::Bytes);
            stage.subject(chain.subject().to_string());
            stage.total(chain.stored);
            let items = stage
                .child("items")
                .unit(polylogue_store::activity::Unit::Records);
            self.reading = Some(Reading::Export(Box::new(Export {
                stored,
                parser: Some(parser),
                scan: None,
                rows: Rows::default(),
                covered: 0,
                stage,
                items,
            })));
            return Ok(());
        }
        let names = match names {
            Some(names) => names,
            None => chain_names::open(writer, &chain.input.id, chain.chain, "", 0)?
                .expect("a parse from the first byte has no earlier rows"),
        };
        let whole = chain.parser().as_ref().is_some_and(Parse::is_document);
        let chunk = if whole { u64::MAX } else { context.chunk };
        let stored = context
            .archive
            .open_chain(&chain.input.id, chain.chain, chain.stored)?;
        // A complete single blob is opened directly, bypassing the chain cursor.
        if self.reached.at == chain.stored
            || (self.reached.at == 0 && stored.single_file_blob().is_some())
        {
            stored.release();
        }
        self.reading = Some(Reading::Records(Box::new(Records {
            stored,
            state,
            names: Some(names),
            source: None,
            chunk,
            span: chunk,
            read_to: self.reached.at,
        })));
        Ok(())
    }

    /// Ends the parse, after its last part or cut short: the last
    /// hand-over is settled, a failure of the chain's bytes is recorded as
    /// its state, and a re-parse that read to its end is queued for its
    /// one transaction.
    pub(crate) fn finish(self, cut: Option<Cut>) -> Parsed {
        let Self {
            mut chain,
            writer,
            mut reached,
            write,
            ended,
            ..
        } = self;
        let mut end = match (ended, cut) {
            (Some(end), _) => end,
            (None, None) => End::Done,
            (None, Some(Cut::Stopped)) => End::Stopped,
            (None, Some(Cut::Panicked(message))) => End::Content {
                failure: ChainFailure::malformed(format!("its parse panicked: {message}")),
                recorded: false,
            },
        };
        let mut answer = None;
        match write {
            Some(Write::Extend { last, .. }) => {
                // Record a parser failure only after its predecessor has
                // been admitted. Neither a worker nor the reply thread
                // waits for this last hand-over.
                if matches!(end, End::Content { .. }) {
                    reached.last_from = reached.at;
                }
                answer = last.map(Answer::Parts);
            }
            // A re-parse ends with its last part or with the failure of
            // its bytes, which is then the chain's state. One that ended
            // any other way is dropped: nothing of it reaches the index,
            // and the parse the chain has stands.
            Some(Write::Reparse {
                mut staged,
                committed,
            }) if matches!(end, End::Done | End::Content { .. }) => {
                let staged = time(TimedStage::Store, || {
                    if let End::Content { failure, .. } = &end {
                        staged.part(failed(chain.version.clone(), reached.at, failure.clone()))?;
                    }
                    staged.end()
                });
                match staged {
                    Ok(()) => {
                        if let End::Content { recorded, .. } = &mut end {
                            *recorded = true;
                        }
                        answer = Some(Answer::Reparsed(committed));
                    }
                    Err(error) => end = refused(error),
                }
            }
            _ => {}
        }
        // The scheduler needs just the hand-over identity and result.
        chain.resume = None;
        chain.hook = HookInterpretation::Ordinary;
        Parsed {
            chain,
            end,
            bytes_read: reached.bytes_read,
            messages: 0,
            answer,
            last_from: Some(reached.last_from),
            writer,
        }
    }
}

impl Records {
    /// Opens the rows the chain's parse settled where it stands, after it
    /// let go of them: over the rows its hand-overs committed. Where the
    /// index's state of the chain does not stand there yet, the parse ends
    /// as refused and the chain is judged again from that state.
    fn names_at(
        &mut self,
        chain: &mut Pending,
        reached: &Reached,
        write: &mut Write,
    ) -> Result<(), Ended> {
        if self.names.is_some() {
            return Ok(());
        }
        let Write::Extend { writer, last } = write else {
            unreachable!("only a parse that extends lets go of its names");
        };
        if last.is_some()
            || chain.receipt().is_some_and(|receipt| {
                !matches!(receipt.outcome(), Some(PublicationOutcome::Visible))
            })
        {
            return Err(Ended(End::Yielded));
        }
        let names = chain_names::open(
            writer,
            &chain.input.id,
            chain.chain,
            &chain.version,
            reached.at,
        )?;
        self.names = Some(names.ok_or(Ended(End::Refused))?);
        Ok(())
    }

    /// One part of the chain's records. A range that ends at the stored
    /// length is the last: what is left after its last complete record is
    /// a record still being written, which the same part finds out.
    fn part(
        &mut self,
        chain: &mut Pending,
        context: &Context,
        hand: &Hand<'_>,
        reached: &mut Reached,
        write: &mut Write,
    ) -> Result<bool, Ended> {
        let stop = context.archive.stop();
        let parser = chain.parser();
        self.names_at(chain, reached, write)?;
        while reached.at < chain.stored {
            stop.check()?;
            let from = reached.at;
            let end = chain.stored.min(from.saturating_add(self.span));
            // Each part handed over is counted until the writer is done
            // with it. A re-parse is counted whole, as the task it is.
            let held = match write {
                Write::Extend { .. } => crate::pool::hold(hand, end - from),
                Write::Reparse { .. } => InFlight::default(),
            };
            let started = std::time::Instant::now();
            if self.source.is_none() {
                self.source = Some(read::ImportedBlobReader::from_chain(
                    self.stored.clone(),
                    Arc::clone(&context.blobs),
                    from,
                ));
            }
            let source = self.source.as_mut().expect("opened above");
            // Read forward, the start of a record the last range cut is
            // kept and not read again.
            let fresh = end.saturating_sub(self.read_to.max(from));
            self.read_to = self.read_to.max(end);
            let bytes = source.read_range(from, end)?;
            add(TimedStage::Read, started.elapsed());
            reached.bytes_read += fresh;
            let range = Range {
                from,
                end,
                at_end: end == chain.stored,
            };
            let (rows, parsed_to) = read_part(
                chain,
                context,
                parser.as_ref(),
                bytes,
                &range,
                &mut self.state,
                self.names.as_mut().expect("opened above"),
            )?;
            source.consume(parsed_to);
            if !rows.parts.is_empty() {
                write.hand(chain, rows, held)?;
                reached.last_from = from;
            }
            if parsed_to > from {
                reached.at = parsed_to;
                self.span = self.chunk;
                if !range.at_end {
                    // Another range follows.
                    return Ok(true);
                }
            } else if !range.at_end {
                // The record at `from` is longer than the range: the next
                // part reads a longer one.
                self.span = (end - from).saturating_mul(2);
                return Ok(true);
            } else {
                // A last record still being written.
                break;
            }
        }
        Ok(false)
    }
}

impl Export {
    /// The export's next delivery: its first part scans the stored
    /// export, and each part hands over the items that cover a part's
    /// bytes of it. Each delivery commits with the export's position,
    /// which the store keeps, before the next is handed over, so a later
    /// parse goes on after the last committed one.
    fn part(
        &mut self,
        chain: &mut Pending,
        context: &Context,
        parser: &mut dyn polylogue_sources::export::ExportParser,
        reached: &mut Reached,
        write: &mut Write,
    ) -> Result<bool, Ended> {
        if self.scan.is_none() {
            self.scan = Some(exports::ExportScan::of(
                chain,
                &self.stored,
                parser,
                &context.blobs,
            )?);
        }
        let scan = self.scan.as_mut().expect("scanned above");
        let whole = matches!(write, Write::Reparse { .. });
        while let Some(mut item) = scan.next(parser)? {
            self.rows.prepare_attachments(context, &mut item.output)?;
            let done = item.done;
            self.covered += item.source_bytes();
            self.stage.add(item.source_bytes());
            self.items.add(1);
            let (part, position) = item.into_parse(chain)?;
            self.rows.parts.push(part);
            scan.delivered(position)?;
            if whole || done || self.covered >= context.chunk {
                polylogue_store::fault::check("export.delivery", &chain.input.id)?;
                self.covered = 0;
                write.hand(chain, std::mem::take(&mut self.rows), InFlight::default())?;
                if !done {
                    return Ok(true);
                }
            }
        }
        // A refused container's one part is not a completed delivery.
        if !self.rows.parts.is_empty() {
            write.hand(chain, std::mem::take(&mut self.rows), InFlight::default())?;
        }
        let read = scan.read();
        reached.bytes_read += if chain.origin.is_row_dump(chain.path()) {
            read.max(chain.stored)
        } else {
            read
        };
        Ok(false)
    }
}

/// Brings `writer`'s index to `chain` on the caller's thread, part after
/// part. A test may supply the export parser in place of the origin's.
#[cfg(test)]
pub(crate) fn parse(
    chain: Pending,
    context: &Context,
    writer: &WriterSender,
    pool: &Arc<crate::pool::Shared>,
    export_parser: Option<&mut dyn polylogue_sources::export::ExportParser>,
) -> Parsed {
    let mut parse = ChainParse::new(chain, writer.clone(), export_parser);
    let hand = Hand::new(pool, 0);
    while parse.part(context, &hand) {}
    parse.finish(None)
}

/// A chain's parse as the pool's task.
struct ParseTask {
    parse: ChainParse<'static>,
    parsed: crossbeam_channel::Sender<Outcome>,
}

impl Work<Context> for ParseTask {
    fn bytes(&self) -> u64 {
        self.parse.bytes()
    }

    fn part(&mut self, context: &Context, hand: &Hand<'_>) -> bool {
        self.parse.part(context, hand)
    }

    fn kept_aside(&self) -> u64 {
        self.parse.kept_aside()
    }

    fn set_aside(&mut self, keep: bool) {
        self.parse.set_aside(keep);
    }

    fn end(self: Box<Self>, cut: Option<Cut>) -> Reply {
        let Self { parse, parsed } = *self;
        let done = parse.finish(cut);
        Box::new(move || {
            let _ = parsed.send(Outcome::Parsed(Box::new(done)));
        })
    }
}

struct Range {
    from: u64,
    end: u64,
    at_end: bool,
}

/// Parses one stored range of a chain into parts; the offset after its
/// last complete record.
fn read_part(
    chain: &Pending,
    context: &Context,
    parser: Option<&Parse>,
    bytes: &[u8],
    range: &Range,
    state: &mut Option<Json>,
    names: &mut Names,
) -> Result<(Rows, u64), Ended> {
    let finished = chain.finished && range.at_end;
    let mut out = Rows::default();
    let Some(parser) = parser else {
        // A row-dump origin's file that is not a row dump: its bytes are
        // kept, and its parse holds no records.
        let mut part = ParsePart::new(
            Default::default(),
            Default::default(),
            range.from..range.end,
            range.at_end,
        );
        part.parse_version = chain.version.clone();
        out.parts.push(part);
        return Ok((out, range.end));
    };
    polylogue_store::fault::check("parse", &chain.subject())?;
    let started = std::time::Instant::now();
    let steps = parser.steps(state.as_ref(), bytes, range.from, finished);
    add(TimedStage::Parse, started.elapsed());
    let (steps, carried) = steps
        .map_err(ChainFailure::from)
        .map_err(EngineError::Chain)?;
    let mut parsed_to = range.from;
    for mut step in steps {
        context.archive.stop().check()?;
        if step.consumed == step.start && !range.at_end {
            continue;
        }
        out.prepare_attachments(context, &mut step.output)?;
        parsed_to = range.from + step.consumed;
        // Names that belong to the chain are settled from its rows; a
        // record restating whole conversations starts from none.
        let settled = if step.repeats_whole_conversations {
            polylogue_sources::chain_names::settle(
                &mut step.output,
                &mut polylogue_sources::chain_names::NoEarlierRows,
            )
            .map(|_| ())
            .map_err(|error| SettleError::Content(error.problem()))
        } else {
            names.settle_from(&mut step.output, range.from + step.start)
        };
        match settled {
            Ok(()) => {}
            Err(SettleError::Content(problem)) => {
                return Err(EngineError::Chain(ChainFailure::malformed(problem)).into());
            }
            Err(SettleError::Lookup(error)) => return Err(error.into()),
        }
        let mut part = ParsePart::new(
            step.output,
            step.counts,
            range.from + step.start..range.from + step.consumed,
            range.at_end,
        );
        part.order_from = parser.is_document().then_some(0);
        part.repeats_whole_conversations = step.repeats_whole_conversations;
        part.parse_version = chain.version.clone();
        out.parts.push(part);
    }
    *state = Some(carried);
    // A finished input never grows, so nothing goes on from its end.
    if !finished && let Some(last) = out.parts.last_mut() {
        last.resume = Some(polylogue_model::chain::ParserState(
            state.clone().filter(|state| !state.is_null()),
        ));
    }
    Ok((out, parsed_to))
}

/// A batch of parts of `chain`'s stored bytes, with no rows yet.
fn batch(chain: &Pending) -> Batch {
    Batch {
        input: chain.input.clone(),
        change: Change::Reparse { chain: chain.chain },
        observation: None,
        continues: false,
        new_blob: None,
        blobs: Vec::new(),
        length: chain.stored,
        parse: Vec::new(),
        capture_read: None,
        release: InFlight::default(),
    }
}

/// The key of input `id` read by `origin`; an imported input takes the
/// origin's imported route.
pub(crate) fn input_key(id: impl Into<String>, origin: &OriginSpec, imported: bool) -> InputKey {
    InputKey {
        id: id.into(),
        format: origin.name.into(),
        route: if imported {
            origin.route.imported()
        } else {
            origin.route
        },
    }
}

/// A parsed origin whose parser does not read the recorded path.
fn unread_path(origin: &OriginSpec, path: &std::path::Path) -> Option<String> {
    (origin.support == polylogue_sources::Support::Parsed && (origin.open)(path).is_none()).then(
        || {
            format!(
                "no {} parser reads the recorded path {}",
                origin.name,
                path.display()
            )
        },
    )
}

/// Whether a chain's state holds rows that reading it from its first byte
/// replaces. A parse at the current version that holds no complete record
/// yet (a first line still being written) has none: reading from the first
/// byte goes on from it, where its state already stands.
fn has_rows<Resume>(state: &polylogue_model::chain::ChainState<Resume>, expected: &str) -> bool {
    use polylogue_model::chain::ChainState;
    match state {
        ChainState::Unparsed => false,
        ChainState::Parsed {
            version,
            parsed_to: 0,
            ..
        } => version != expected,
        _ => true,
    }
}

/// Records `failure` as the state of `chain`, at `at`, where its parse
/// ends: these bytes under this parser version fail until either changes.
fn record_failure(
    writer: &WriterSender,
    chain: &Pending,
    at: u64,
    failure: ChainFailure,
    waits: Waits,
) -> polylogue_store::Result<Parts> {
    let mut batch = batch(chain);
    let mut part = failed(chain.version.clone(), at, failure);
    part.prepare();
    batch.parse = vec![part];
    writer.enqueue_parse(batch, Vec::new(), waits, chain.checkpoint().clone())
}

/// Records `failure` as the state of a chain that is parsed again, in
/// place of the parse it has: a replacement of the failure alone.
fn replace_with_failure(
    writer: &WriterSender,
    chain: &Pending,
    failure: ChainFailure,
) -> polylogue_store::Result<Receiver<polylogue_store::Result<u64>>> {
    let (staged, committed) =
        Replacement::of(writer, chain.input.clone(), chain.chain, chain.stored)?;
    let mut staged = staged.continuing(chain.checkpoint().clone());
    staged.part(failed(chain.version.clone(), 0, failure))?;
    staged.end()?;
    Ok(committed)
}

/// The record of a parse that failed at `at`: no rows, and the chain's
/// parse stays where it was.
pub(crate) fn failed_part(origin: &OriginSpec, at: u64, failure: ChainFailure) -> ParsePart {
    let mut part = failed(origin.parse_version(), at, failure);
    part.prepare();
    part
}

/// [`failed_part`] before its rows are packed, as a re-parse takes it.
fn failed(version: String, at: u64, failure: ChainFailure) -> ParsePart {
    let mut part = ParsePart::failed(at..at, failure);
    part.reset = false;
    part.parse_version = version;
    part
}

#[cfg(test)]
mod tests;
